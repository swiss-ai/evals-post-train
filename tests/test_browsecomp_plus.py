"""BrowseComp-Plus (scripts/inspect_ai/tasks/browsecomp_plus.py): the judge's verdict and the calibration error as the
authors' evaluate_run.py computes them, and the episode rules through inspect_ai's own eval() with mockllm and a fixed
retriever."""

import asyncio
import tempfile
import unittest
from unittest import mock

from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageAssistant, ContentReasoning, ContentText, ModelOutput, get_model
from inspect_ai.model._openai import openai_chat_message
from inspect_ai.tool import ToolCall
from inspect_ai.scorer import CORRECT, INCORRECT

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
            self.assertEqual(bcp._verdict(text), expected, text)


def _eval(episodes: list[list[ModelOutput]], grades: list[str]):
    """Questions through the task's solver and scorer, one episode and one grade each; returns the metrics and the
    samples' scores."""
    samples = [
        Sample(id=str(i), input="q", target="X", metadata={"question": "q", "evidence": ["1", "3"]})
        for i in range(len(episodes))
    ]
    task = Task(dataset=samples, solver=bcp.search_agent("http://unused", "m"), scorer=bcp.judge())
    model = get_model("mockllm/m", custom_outputs=[o for episode in episodes for o in episode])
    grader = get_model("mockllm/grader", custom_outputs=[ModelOutput.from_content("mockllm", g) for g in grades])
    with mock.patch.object(bcp, "_search", mock.AsyncMock(return_value=HITS)), tempfile.TemporaryDirectory() as logs:
        log = inspect_eval(
            task, model=model, model_roles={"grader": grader}, display="none", log_dir=logs, max_samples=1
        )[0]
        return log.results.scores[0].metrics, [s.scores["judge"] for s in log.samples]


def _reply(text: str = "Exact Answer: X") -> list[ModelOutput]:
    return [ModelOutput.from_content("mockllm", text)]


def _call() -> ModelOutput:
    return ModelOutput.for_tool_call("mockllm", "search", {"query": "x"})


class ReplayTests(unittest.TestCase):
    def test_an_earlier_turn_goes_back_as_the_model_wrote_it(self):
        # Inspect's own conversion sends a turn without text back as "\n", which Chonk lengthens turn by turn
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

    def test_fewer_than_100_judged_answers_give_0(self):
        metrics, _ = _eval([_reply()] * 99, ["correct: yes\nconfidence: 0"] * 99)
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


if __name__ == "__main__":
    unittest.main()
