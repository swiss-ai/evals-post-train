"""BrowseComp-Plus (scripts/inspect_ai/tasks/browsecomp_plus.py): the judge's verdict and the calibration error as the
authors' evaluate_run.py computes them, and the episode rules through inspect_ai's own eval() with mockllm and a fixed
retriever."""

import asyncio
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

import httpx
import openai
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageAssistant, ContentReasoning, ContentText, ModelOutput, ModelUsage, get_model
from inspect_ai.model._openai import openai_chat_message
from inspect_ai.tool import ToolCall
from inspect_ai.scorer import CORRECT, INCORRECT

from scripts.inspect_ai import search_agent as agent
from scripts.inspect_ai.tasks import browsecomp_plus as bcp

HITS = [{"docid": "1", "score": 0.5, "snippet": "a"}, {"docid": "2", "score": 0.4, "snippet": "b"}]


class VerdictTests(unittest.TestCase):
    def test_the_authors_formats(self):
        cases = [
            ("**correct:** yes\n**confidence:** 85%", (True, 85.0)),
            ("**correct**: No\n**confidence**: 30", (False, 30.0)),
            ("extracted_final_answer: x\ncorrect: yes\nconfidence: 120%", (True, 100.0)),
            ("extracted_final_answer: x\nreasoning: unclear", (None, None)),
        ]
        for text, expected in cases:
            self.assertEqual(agent.verdict(text), expected, text)


def _eval(episodes: list[list[ModelOutput]], grades: list[str]):
    """Questions through the task's solver and scorer, one episode and one grade each; returns the metrics and the
    samples' scores."""
    samples = [
        Sample(id=str(i), input="q", target="X", metadata={"question": "q", "evidence": ["1", "3"]})
        for i in range(len(episodes))
    ]
    task = Task(dataset=samples, solver=bcp.search_agent("http://unused"), scorer=bcp.judge())
    model = get_model("mockllm/m", custom_outputs=[o for episode in episodes for o in episode])
    grader = get_model("mockllm/grader", custom_outputs=[ModelOutput.from_content("mockllm", g) for g in grades])
    with mock.patch.object(bcp, "_search", mock.AsyncMock(return_value=HITS)), tempfile.TemporaryDirectory() as logs:
        log = inspect_eval(
            task, model=model, model_roles={"grader": grader}, display="none", log_dir=logs, max_samples=1
        )[0]
        return log.results.scores[0].metrics, [s.scores["judge"] for s in log.samples]


def _reply(text: str = "Exact Answer: X") -> list[ModelOutput]:
    return [ModelOutput.from_content("mockllm", text)]


def _call(prompt: int | None = None) -> ModelOutput:
    """A search call; with `prompt`, the server's count of its prompt (and 50 tokens of reply)."""
    output = ModelOutput.for_tool_call("mockllm", "search", {"query": "x"})
    if prompt is not None:
        output.usage = ModelUsage(input_tokens=prompt, output_tokens=50)
    return output


class ReplayTests(unittest.TestCase):
    def test_an_earlier_turn_goes_back_as_the_model_wrote_it(self):
        # Inspect's own conversion sends a turn without text back as "\n", which some models lengthen turn by turn
        call = ToolCall(id="c1", function="search", arguments={"query": "x"})
        for text in ("", "Let me search."):
            message = ChatMessageAssistant(
                content=[ContentReasoning(reasoning="r", internal="reasoning"), ContentText(text=text)], tool_calls=[call]
            )
            self.assertEqual(asyncio.run(openai_chat_message(message))["content"], text)


class CalibrationErrorTests(unittest.TestCase):
    def test_the_last_bin_is_left_out_as_in_the_authors_code(self):
        # The first bin of 100 is off by 1 (confidence 0, all correct); the last, also off by 1, does not count
        grades = ["correct: yes\nconfidence: 0"] * 100 + ["correct: no\nconfidence: 100"] * 100
        metrics, _ = _eval([_reply()] * 200, grades)
        self.assertAlmostEqual(metrics["calibration_error"].value, 0.707107, places=5)

    def test_fewer_than_200_judged_answers_give_0(self):
        metrics, _ = _eval([_reply()] * 199, ["correct: yes\nconfidence: 0"] * 199)
        self.assertEqual(metrics["calibration_error"].value, 0.0)


def _episode(outputs: list[ModelOutput], grade: str = "correct: yes\nconfidence: 90"):
    """One question through the task's solver and scorer; returns its Score."""
    return _eval([outputs], [grade])[1][0]


class EpisodeTests(unittest.TestCase):
    def test_a_reply_after_searches_is_judged(self):
        score = _episode([_call(), _call(), *_reply("Exact Answer: X\nConfidence: 90%")])
        self.assertEqual(score.value, CORRECT)
        self.assertEqual(score.metadata, {"recall": 0.5, "search_calls": 2, "judged": True, "confidence": 90.0})

    def test_an_episode_without_a_final_reply_is_wrong_and_not_judged(self):
        score = _episode([_call()] * bcp.MAX_CALLS + _reply())
        self.assertEqual(score.value, INCORRECT)
        self.assertEqual(score.metadata["search_calls"], bcp.MAX_CALLS)
        self.assertFalse(score.metadata["judged"])

    def test_an_empty_reply_is_wrong_and_not_judged(self):
        score = _episode(_reply(""))
        self.assertEqual((score.value, score.metadata["judged"]), (INCORRECT, False))

    def test_a_reply_longer_than_the_judges_context_is_wrong_and_not_judged(self):
        grader = get_model("mockllm/grader")
        response = httpx.Response(400, request=httpx.Request("POST", "http://judge/v1/chat/completions"))
        refusal = "Input length (50000) exceeds model's maximum context length (40960)."
        grader.api.generate = mock.AsyncMock(
            side_effect=openai.BadRequestError(refusal, response=response, body=None)
        )
        score = _sample(_reply(), grader).scores["judge"]
        self.assertEqual((score.value, score.metadata["judged"]), (INCORRECT, False))


def _sample(outputs: list[ModelOutput], grader=None):
    """One question through the task; returns its logged sample."""
    task = Task(
        dataset=[Sample(id="0", input="q", target="X", metadata={"question": "q", "evidence": ["1"]})],
        solver=bcp.search_agent("http://unused"),
        scorer=bcp.judge(),
    )
    grader = grader or get_model("mockllm/grader", custom_outputs=[ModelOutput.from_content("mockllm", "correct: yes")])
    with mock.patch.object(bcp, "_search", mock.AsyncMock(return_value=HITS)), tempfile.TemporaryDirectory() as logs:
        log = inspect_eval(
            task, model=get_model("mockllm/m", custom_outputs=outputs), model_roles={"grader": grader},
            display="none", log_dir=logs,
        )[0]
        return log.samples[0]


def _sent(sample) -> list[int]:
    """How many messages each call of the model under test was sent."""
    return [len(e.input) for e in sample.events if e.event == "model" and e.model == "mockllm/m"]


class ContextTests(unittest.TestCase):
    def test_the_model_sees_the_question_and_the_newest_rounds(self):
        # Context 1000: before the 4th call the next prompt is estimated as 700 + 50 + 300 > 750, so the oldest rounds
        # of 300 tokens leave the model's view until it is at most 500: both the 1st and the 2nd. The transcript keeps them
        reply = ModelOutput.from_content("mockllm", "Exact Answer: X")
        reply.usage = ModelUsage(input_tokens=760, output_tokens=10)
        with mock.patch.object(agent, "_served_context", mock.AsyncMock(return_value=1000)):
            sample = _sample([_call(100), _call(400), _call(700), reply])
        self.assertEqual(_sent(sample), [1, 3, 5, 3])
        self.assertEqual(sample.scores["judge"].metadata["search_calls"], 3)

    def test_a_refused_call_goes_again_without_the_oldest_round(self):
        real = agent.get_model
        refused = []

        class Refusing:
            def __init__(self):
                self.model = real()
                self.api = self.model.api

            async def generate(self, input, tools, config=None):
                if len(input) == 5 and not refused:
                    refused.append(True)
                    raise RuntimeError("This model's maximum context length is 1000 tokens.")
                return await self.model.generate(input, tools, config=config)

        def get(*args, **kwargs):
            return real(*args, **kwargs) if args or kwargs else Refusing()

        with mock.patch.object(agent, "get_model", side_effect=get):
            sample = _sample([_call(), _call(), _call(), *_reply()])
        self.assertEqual(_sent(sample), [1, 3, 3, 5])
        self.assertEqual(sample.scores["judge"].metadata["search_calls"], 3)

    def test_a_reply_the_server_cannot_parse_ends_the_question(self):
        # vLLM answers 500 when its parser cannot read a reply; Inspect's openai-api provider retries a 500
        real = agent.get_model
        attempts = []

        def get(*args, **kwargs):
            model = real(*args, **kwargs)
            if args or kwargs:
                return model
            api_generate = model.api.generate

            async def generate(*a, **kw):
                attempts.append(True)
                if len(attempts) == 2:
                    response = httpx.Response(500, request=httpx.Request("POST", "http://vllm/v1/chat/completions"))
                    raise openai.InternalServerError("Internal Server Error", response=response, body=None)
                return await api_generate(*a, **kw)

            model.api.generate = generate
            model.api.should_retry = lambda ex: True
            return model

        with mock.patch.object(agent, "get_model", side_effect=get):
            sample = _sample([_call(), _call(), *_reply()])
        score = sample.scores["judge"]
        self.assertEqual(len(attempts), 2)
        self.assertEqual((score.value, score.metadata["search_calls"], score.metadata["judged"]), (INCORRECT, 1, False))

    def test_a_500_of_a_server_that_is_not_healthy_stops_the_run(self):
        real = agent.get_model

        def get(*args, **kwargs):
            model = real(*args, **kwargs)
            if args or kwargs:
                return model

            async def generate(*a, **kw):
                response = httpx.Response(500, request=httpx.Request("POST", "http://vllm/v1/chat/completions"))
                raise openai.InternalServerError("Internal Server Error", response=response, body=None)

            model.api.generate = generate
            return model

        with (
            mock.patch.object(agent, "get_model", side_effect=get),
            mock.patch.object(agent, "_healthy", mock.AsyncMock(return_value=False)),
        ):
            sample = _sample(_reply())
        self.assertIn("Internal Server Error", sample.error.message)

    def test_the_health_check_asks_the_root_of_the_server(self):
        paths, status = [], [200, 503]

        class Server(BaseHTTPRequestHandler):
            def do_GET(self):
                paths.append(self.path)
                self.send_response(status[len(paths) - 1])
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        model = mock.Mock()
        model.api.base_url = f"http://127.0.0.1:{server.server_port}/v1"
        self.assertEqual([asyncio.run(agent._healthy(model)) for _ in status], [True, False])
        server.shutdown()
        self.assertEqual(paths, ["/health", "/health"])


class RetrieverTests(unittest.TestCase):
    def test_a_query_the_retriever_refuses_reaches_the_model_as_an_error(self):
        bodies = []

        class Retriever(BaseHTTPRequestHandler):
            def do_POST(self):
                bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                hits = [{"docid": "1", "score": 9.5}]
                status, body = (400, {"error": "too many clauses"}) if len(bodies) == 1 else (200, hits)
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Retriever)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        task = Task(
            dataset=[Sample(id="0", input="q", target="X", metadata={"question": "q", "evidence": ["1"]})],
            solver=bcp.search_agent(f"http://127.0.0.1:{server.server_port}"),
            scorer=bcp.judge(),
        )
        grader = get_model("mockllm/grader", custom_outputs=[ModelOutput.from_content("mockllm", "correct: yes")])
        model = get_model("mockllm/m", custom_outputs=[_call(), _call(), *_reply()])
        with (
            mock.patch.object(bcp, "_corpus"),
            mock.patch.object(bcp, "_snippet", side_effect=lambda docid: f"text of {docid}"),
            tempfile.TemporaryDirectory() as logs,
        ):
            log = inspect_eval(task, model=model, model_roles={"grader": grader}, display="none", log_dir=logs)[0]
            sample = log.samples[0]
        server.shutdown()
        results = [m for m in sample.messages if m.role == "tool"]
        self.assertEqual(bodies, [{"query": "x", "k": 5}] * 2)
        self.assertIn("too many clauses", results[0].error.message)
        self.assertEqual(json.loads(results[1].text), [{"docid": "1", "score": 9.5, "snippet": "text of 1"}])
        metadata = sample.scores["judge"].metadata
        self.assertEqual((metadata["search_calls"], metadata["recall"]), (1, 1.0))

    def test_the_task_reads_retriever_url_from_the_environment_when_omitted(self):
        questions = [Sample(id="0", input="q", target="X", metadata={"question": "q", "evidence": ["1"]})]
        with (
            mock.patch.object(bcp, "_dataset", return_value=questions),
            mock.patch.object(bcp, "search_agent", wraps=bcp.search_agent) as agent_fn,
            mock.patch.dict("os.environ", {"BROWSECOMP_RETRIEVER_URL": "http://bm25:8001"}, clear=False),
        ):
            bcp.browsecomp_plus()
        self.assertEqual(agent_fn.call_args.args, ("http://bm25:8001",))
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(ValueError, "BROWSECOMP_RETRIEVER_URL"):
                bcp.browsecomp_plus()


if __name__ == "__main__":
    unittest.main()
