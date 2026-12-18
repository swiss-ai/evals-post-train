"""BrowseComp with search (scripts/inspect_ai/tasks/browsecomp_search.py): what the tools show the model, Tavily's
cache, credits and faults, and an episode through inspect_ai's own eval() with mockllm. The episode rules are tested
with BrowseComp-Plus (tests/test_browsecomp_plus.py)."""

import asyncio
import hashlib
import json
import os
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

    def test_fetch_asks_for_the_goals_parts_of_the_page_and_shows_them_cut_to_their_length(self):
        page = {"results": [{"url": "https://a.org", "raw_content": "y" * 9000}]}
        with mock.patch.object(bcs, "_tavily", mock.AsyncMock(return_value=page)) as tavily:
            text = asyncio.run(bcs.fetch()(url="https://a.org", goal="g"))
        request = {"urls": ["https://a.org"], "query": "g", "chunks_per_source": bcs.FETCH_CHUNKS}
        self.assertEqual(tavily.call_args.args[:2], ("extract", request))
        self.assertEqual(text, "https://a.org\n\n" + "y" * bcs.MAX_FETCH_CHARS)

    def test_tavilys_answers_with_missing_or_empty_fields_reach_the_model_without_a_crash(self):
        failed = {"results": [], "failed_results": [{"url": "u", "error": "timeout"}]}
        pages = [
            (failed, "the page could not be read: timeout."),
            ({"results": [], "failed_results": []}, "the page could not be read: Tavily returned no text."),
            ({"results": []}, "the page could not be read: Tavily returned no text."),
        ]
        for page, error in pages:
            with mock.patch.object(bcs, "_tavily", mock.AsyncMock(return_value=page)):
                with self.assertRaises(ToolError) as caught:
                    asyncio.run(bcs.fetch()(url="https://a.org", goal="g"))
            self.assertEqual(caught.exception.message, error)
        empty = {"results": [{"url": "https://a.org", "raw_content": None}]}
        with mock.patch.object(bcs, "_tavily", mock.AsyncMock(return_value=empty)):
            self.assertEqual(asyncio.run(bcs.fetch()(url="https://a.org", goal="g")), "The page has no text.")
        odd = {"results": [{"title": None, "url": "https://example.org/n", "content": None}, {"title": "No URL"}]}
        with mock.patch.object(bcs, "_tavily", mock.AsyncMock(return_value=odd)):
            self.assertEqual(asyncio.run(bcs.search()(query="q")), "[1]  - https://example.org/n\n")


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
        faults = [httpx.Response(429), httpx.ConnectError("down"), httpx.ReadTimeout("slow"), httpx.Response(503)]
        for responses, expected in (
            (faults + [_ok()], dict),
            ([httpx.Response(400, text="Query is missing.")], ToolError),
            ([httpx.Response(401)], httpx.HTTPStatusError),  # stops the run
        ):
            answers, sent, _, _ = _tavily(responses, None, ["a"])
            self.assertIsInstance(answers[0], expected)
            self.assertEqual(len(sent), len(responses))

    def test_a_tavily_that_keeps_failing_stops_the_run_after_about_three_minutes_naming_the_last_fault(self):
        answers, sent, _, pauses = _tavily([httpx.Response(503)] * bcs.ATTEMPTS, None, ["a"])
        self.assertIsInstance(answers[0], RuntimeError)
        self.assertIn("HTTP 503", str(answers[0]))
        self.assertEqual(len(sent), bcs.ATTEMPTS)
        self.assertTrue(170 < sum(pauses) < 220, sum(pauses))

    def test_a_cache_that_cannot_be_read_or_written_stops_the_run(self):
        with tempfile.TemporaryDirectory() as cache:
            request = json.dumps(["search", {"query": "a", "include_usage": True}], sort_keys=True)
            key = hashlib.sha256(request.encode()).hexdigest()
            os.makedirs(os.path.join(cache, key[:2]))
            with open(os.path.join(cache, key[:2], f"{key}.json"), "wb") as f:
                f.write(b"\xff not json")
            answers, sent, _, _ = _tavily([_ok()], cache, ["a"])
            self.assertIsInstance(answers[0], RuntimeError)
            self.assertEqual(sent, [])
            with mock.patch.object(bcs.os, "replace", side_effect=PermissionError("read-only")):
                answers, _, _, _ = _tavily([_ok()], cache, ["b"])
            self.assertIsInstance(answers[0], RuntimeError)

    def test_a_page_read_without_text_is_not_kept(self):
        def page(*results):
            answer = {"results": list(results), "failed_results": [], "usage": {"credits": 0}}
            return httpx.Response(200, json=answer, request=httpx.Request("POST", "https://api.tavily.com/extract"))

        async def run(cache):
            for _ in range(4):
                await bcs._tavily("extract", {"urls": ["u"], "query": "q"}, cache)

        pages = [page(), page({"url": "u", "raw_content": ""}), page({"url": "u", "raw_content": "text"})]
        with (
            tempfile.TemporaryDirectory() as cache,
            mock.patch.object(httpx.AsyncClient, "post", mock.AsyncMock(side_effect=pages)) as post,
            mock.patch.object(bcs, "store", return_value=Store()),
            mock.patch.dict("os.environ", {"TAVILY_API_KEY": "k"}),
        ):
            asyncio.run(run(cache))
        self.assertEqual(post.call_count, 3)  # the fourth read comes from the cache


class EpisodeTests(unittest.TestCase):
    def test_an_episode_counts_its_calls_without_a_tool_error_and_the_credits_tavily_reports(self):
        sent = []

        async def post(self, url, json, headers):
            sent.append((url, headers, json))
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
        body = {"query": "x", "search_depth": "basic", "max_results": 5, "exclude_domains": bcs.EXCLUDED}
        request = ("https://api.tavily.com/search", {"Authorization": "Bearer k"}, {**body, "include_usage": True})
        self.assertEqual(sent, [request, request])
        self.assertEqual([m.role for m in first.input], ["system", "user"])
        self.assertEqual(first.input[0].text, bcs.INSTRUCTIONS)
        self.assertEqual(first.input[1].text, bcs.QUERY_TEMPLATE.format(Question="Who?"))
        self.assertEqual(sample.store["question"], "Who?")
        prompt = bcs.GRADER_TEMPLATE.format(question="Who?", response="Exact Answer: X", correct_answer="X")
        self.assertEqual(judge.input[0].text, prompt)
        score = sample.scores["judge"]
        self.assertEqual(score.value, CORRECT)
        self.assertEqual(
            {k: score.metadata[k] for k in ("search_calls", "fetch_calls", "tavily_credits", "judged", "confidence")},
            {"search_calls": 2, "fetch_calls": 0, "tavily_credits": 2, "judged": True, "confidence": 90.0},
        )

    def test_a_fault_of_tavily_or_of_its_cache_stops_the_run_instead_of_reaching_the_model(self):
        search = ModelOutput.for_tool_call("mockllm", "search", {"query": "x"})
        outputs = [search, ModelOutput.from_content("mockllm", "X")]
        task = Task(dataset=[Sample(id="0", input="Who?", target="X")], solver=bcs.search_solver(), scorer=bcs.judge())
        tavily = mock.AsyncMock(side_effect=RuntimeError("the Tavily cache could not be read"))
        with mock.patch.object(bcs, "_tavily", tavily), tempfile.TemporaryDirectory() as logs:
            log = inspect_eval(
                task, model=get_model("mockllm/m", custom_outputs=outputs), display="none", log_dir=logs,
                model_roles={"grader": get_model("mockllm/grader")},
            )[0]
        self.assertEqual(log.status, "error")
        self.assertIn("the Tavily cache could not be read", log.error.message)

    def test_the_task_takes_inspect_evals_questions_without_a_model_and_gives_the_tools_the_cache(self):
        questions = [Sample(id="q", input="Who?", target="X")]
        with (
            mock.patch.object(bcs, "browse_comp", return_value=Task(dataset=questions)) as browse_comp,
            mock.patch.object(bcs, "search_solver", wraps=bcs.search_solver) as solver,
        ):
            task = bcs.browsecomp_search(tavily_cache="/cache")
        self.assertEqual(browse_comp.call_args.kwargs, {"scorer_model": "mockllm/model"})
        self.assertEqual(solver.call_args.args, ("/cache",))
        self.assertEqual([sample.id for sample in task.dataset], ["q"])
        with (
            mock.patch.object(bcs, "browse_comp", return_value=Task(dataset=questions)),
            mock.patch.object(bcs, "search_solver", wraps=bcs.search_solver) as env_solver,
            mock.patch.dict("os.environ", {"TAVILY_CACHE_DIR": "/env-cache"}, clear=False),
        ):
            bcs.browsecomp_search()
        self.assertEqual(env_solver.call_args.args, ("/env-cache",))


if __name__ == "__main__":
    unittest.main()
