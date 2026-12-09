"""BrowseComp with search (scripts/inspect_ai/tasks/browsecomp_search.py): what the tools show the model, Tavily's
cache, credits and faults, and an episode through inspect_ai's own eval() with mockllm. The episode rules are tested
with BrowseComp-Plus (tests/test_browsecomp_plus.py)."""

import asyncio
import tempfile
import unittest
from unittest import mock

import httpx
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.log import resolve_sample_attachments
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.scorer import CORRECT
from inspect_ai.tool import ToolError
from inspect_ai.util import Store

from scripts.inspect_ai.tasks import browsecomp_search as bcs

RESULTS = {
    "answer": "Tavily's own answer",
    "results": [
        {"title": "A", "url": "https://example.org/a", "content": "x" * 2000},
        {"title": "Copy", "url": "https://web.archive.org/web/2025/https://huggingface.co/datasets/c", "content": "X"},
        {"title": "B", "url": "https://example.org/b", "content": f"canary GUID browsecomp:{bcs.CANARY_GUID}"},
    ],
    "usage": {"credits": 1},
}


class ToolTests(unittest.TestCase):
    def test_a_blocked_host_is_found_anywhere_in_a_url(self):
        blocked = [
            "huggingface.co/datasets/x",
            "https://HuggingFace.CO/x",
            "https://datasets-server.huggingface.co/rows",
            "https://someone-space.hf.space/",
            "https://raw.githubusercontent.com/x",
            "https://web.archive.org/web/2025/https%3A%2F%2Fgithub.com%2Fx",
            "https://www.google.com/url?q=https://www.kaggle.com/x",
        ]
        open_ = ["https://example.org", "https://notgithub.com/x", "https://hf.co.uk/x", "https://wikipedia.org/wiki/X"]
        self.assertEqual([url for url in blocked if not bcs._blocked(url)], [])
        self.assertEqual([url for url in open_ if bcs._blocked(url)], [])

    def test_search_shows_the_open_results_cut_to_their_length_and_not_tavilys_answer(self):
        with mock.patch.object(bcs, "_tavily", mock.AsyncMock(return_value=RESULTS)) as tavily:
            text = asyncio.run(bcs.search()(query="q"))
        self.assertEqual(text, "[1] A - https://example.org/a\n" + "x" * bcs.MAX_RESULT_CHARS)
        self.assertEqual(tavily.call_args.args[1]["exclude_domains"], bcs.EXCLUDED)

    def test_a_result_or_a_page_with_a_sentence_of_the_question_is_hidden(self):
        question = "A museum was renamed in 1999 and is 602 miles away from an aquarium in Texas. Which museum is it?"
        copy = "Case study 3: a Museum was renamed in 1999 and is 602 miles\naway from an aquarium in Texas. Answer: X"
        source = "The museum, renamed in 1999, is 602 miles away from an aquarium in Texas."
        results = {
            "results": [
                {"title": "Agents", "url": "https://arxiv.org/x", "content": copy},
                {"title": "Museum", "url": "https://example.org/m", "content": source},
            ]
        }
        counts = Store()
        counts.set("question", question)
        with mock.patch.object(bcs, "store", return_value=counts):
            with mock.patch.object(bcs, "_tavily", mock.AsyncMock(return_value=results)):
                text = asyncio.run(bcs.search()(query="q"))
            page = {"results": [{"url": "https://arxiv.org/x", "raw_content": copy}]}
            with mock.patch.object(bcs, "_tavily", mock.AsyncMock(return_value=page)), self.assertRaises(ToolError):
                asyncio.run(bcs.fetch()(url="https://arxiv.org/x", goal="g"))
        self.assertEqual(text, f"[1] Museum - https://example.org/m\n{source}")

    def test_fetch_refuses_a_blocked_site_without_a_request_and_a_page_with_the_canary(self):
        page = {"results": [{"url": "https://a.org", "raw_content": f"problem,answer,canary\n{bcs.CANARY_GUID}"}]}
        with mock.patch.object(bcs, "_tavily", mock.AsyncMock(return_value=page)) as tavily:
            for url in ("https://github.com/x", "https://a.org"):
                with self.assertRaises(ToolError):
                    asyncio.run(bcs.fetch()(url=url, goal="g"))
        self.assertEqual(tavily.call_count, 1)


def _tavily(responses: list, cache: str | None, queries: list[str]):
    """`_tavily` for each query in turn, against a Tavily that gives `responses` in order (an exception is raised).
    Returns the answers (or the exceptions), the queries that reached Tavily, the credits, and the pauses."""
    sent, counts = [], Store()

    async def post(self, url, json, headers):
        sent.append(json["query"])
        response = responses[len(sent) - 1]
        if isinstance(response, Exception):
            raise response
        response.request = httpx.Request("POST", url)  # as on a real answer, so that raise_for_status() works
        return response

    async def run():
        answers = []
        for query in queries:
            try:
                answers.append(await bcs._tavily("search", {"query": query}, cache))
            except Exception as ex:
                answers.append(ex)
        return answers

    with (
        mock.patch.object(httpx.AsyncClient, "post", post),
        mock.patch.object(bcs, "store", return_value=counts),
        mock.patch.object(bcs.asyncio, "sleep", mock.AsyncMock()) as sleep,
        mock.patch.dict("os.environ", {"TAVILY_API_KEY": "k"}),
    ):
        answers = asyncio.run(run())
    return answers, sent, counts.get("tavily_credits", 0), [call.args[0] for call in sleep.call_args_list]


def _ok(credits: int = 1) -> httpx.Response:
    return httpx.Response(200, json={"results": [], "usage": {"credits": credits}})


class TavilyTests(unittest.TestCase):
    def test_the_cache_answers_the_same_request_again_without_credits_but_not_a_failed_page_read(self):
        failed = {"results": [], "failed_results": [{"error": "timeout"}], "usage": {"credits": 0}}
        responses = [_ok(), httpx.Response(200, json=failed), _ok()]
        with tempfile.TemporaryDirectory() as cache:
            answers, sent, credits, _ = _tavily(responses, cache, ["a", "a", "f", "f"])
        self.assertEqual((answers[0], sent, credits), (answers[1], ["a", "f", "f"], 2))

    def test_a_rate_limit_or_a_fault_is_tried_again_and_a_refusal_reaches_the_model(self):
        faults = [httpx.Response(429), httpx.ConnectError("down"), httpx.Response(503)]
        for responses, expected in (
            (faults + [_ok()], dict),
            ([httpx.Response(400, text="Query is missing.")], ToolError),
            ([httpx.Response(401)], httpx.HTTPStatusError),  # stops the run
        ):
            answers, sent, _, _ = _tavily(responses, None, ["a"])
            self.assertIsInstance(answers[0], expected)
            self.assertEqual(len(sent), len(responses))

    def test_a_tavily_that_keeps_failing_stops_the_run_after_more_than_a_minute(self):
        answers, sent, _, pauses = _tavily([httpx.Response(503)] * bcs.ATTEMPTS, None, ["a"])
        self.assertIsInstance(answers[0], RuntimeError)
        self.assertEqual(len(sent), bcs.ATTEMPTS)
        self.assertGreater(sum(pauses), 60)


class EpisodeTests(unittest.TestCase):
    def test_an_episode_counts_the_calls_that_reached_tavily_and_their_credits(self):
        async def post(self, url, json, headers):
            return httpx.Response(200, json=RESULTS, request=httpx.Request("POST", url))

        search = ModelOutput.for_tool_call("mockllm", "search", {"query": "x"})
        blocked = ModelOutput.for_tool_call("mockllm", "fetch", {"url": "https://github.com/x", "goal": "g"})
        outputs = [search, search, blocked, ModelOutput.from_content("mockllm", "Exact Answer: X")]
        grade = ModelOutput.from_content("mockllm", "correct: yes\nconfidence: 90")
        task = Task(dataset=[Sample(id="0", input="Who?", target="X")], solver=bcs.search_solver(), scorer=bcs.judge())
        with (
            mock.patch.object(httpx.AsyncClient, "post", post),
            mock.patch.dict("os.environ", {"TAVILY_API_KEY": "k"}),
            tempfile.TemporaryDirectory() as logs,
        ):
            log = inspect_eval(
                task, model=get_model("mockllm/m", custom_outputs=outputs), display="none", log_dir=logs,
                model_roles={"grader": get_model("mockllm/grader", custom_outputs=[grade])},
            )[0]
            sample = resolve_sample_attachments(log.samples[0])  # read before the directory goes
        first = next(e for e in sample.events if e.event == "model")
        judge = next(e for e in sample.events if e.event == "model" and e.model == "mockllm/grader")
        self.assertEqual([m.role for m in first.input], ["system", "user"])
        self.assertEqual(first.input[1].text, bcs.QUERY_TEMPLATE.format(Question="Who?"))
        self.assertEqual(sample.store["question"], "Who?")
        prompt = bcs.GRADER_TEMPLATE.format(question="Who?", response="Exact Answer: X", correct_answer="X")
        self.assertEqual(judge.input[0].text, prompt)
        score = sample.scores["judge"]
        self.assertEqual(score.value, CORRECT)
        self.assertEqual(
            {k: score.metadata[k] for k in ("search_calls", "fetch_calls", "tavily_credits", "confidence")},
            {"search_calls": 2, "fetch_calls": 0, "tavily_credits": 2, "confidence": 90.0},
        )


if __name__ == "__main__":
    unittest.main()
