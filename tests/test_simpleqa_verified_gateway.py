"""Offline tests of scripts/inspect_ai/tasks/simpleqa_verified_gateway.py."""

import asyncio
import importlib.util
import unittest
from pathlib import Path

try:
    from inspect_ai.model import ChatMessageUser, ModelName, ModelOutput
    from inspect_ai.solver import TaskState
except ImportError:
    TaskState = None

REPO = Path(__file__).resolve().parents[1]


@unittest.skipIf(TaskState is None, "inspect_ai is not installed")
class SimpleQAVerifiedGatewayTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location(
            "simpleqa_verified_gateway_task",
            REPO / "scripts/inspect_ai/tasks/simpleqa_verified_gateway.py",
        )
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)

    def test_strip_reasoning(self):
        self.assertEqual(
            self.module.strip_reasoning("<|inner_prefix|>thinking<|inner_suffix|> Paris "),
            "Paris",
        )
        self.assertEqual(self.module.strip_reasoning("<|inner_prefix|>never closed"), "")
        self.assertEqual(self.module.strip_reasoning("plain answer"), "plain answer")

    def test_truncate_for_judge_preserves_normal_answers_and_caps_loops(self):
        short = "The capital is Bern."
        self.assertEqual(self.module.truncate_for_judge(short), short)

        exact = "a" * self.module.MAX_JUDGE_ANSWER_CHARS
        self.assertEqual(self.module.truncate_for_judge(exact), exact)

        loop = "START " + ("repeating myself " * 20_000) + " END"
        capped = self.module.truncate_for_judge(loop)
        self.assertLessEqual(len(capped), self.module.MAX_JUDGE_ANSWER_CHARS)
        self.assertTrue(capped.startswith("START "))
        self.assertTrue(capped.endswith(" END"))
        self.assertIn(self.module._TRUNCATION_MARKER, capped)

    def test_solver_caps_oversized_completion_before_grading(self):
        loop = "<|inner_prefix|>thought<|inner_suffix|>HEAD " + ("x" * 200_000) + " TAIL"
        state = TaskState(
            model=ModelName("mockllm/model"),
            sample_id="1",
            epoch=1,
            input="Who?",
            messages=[ChatMessageUser(content="Who?")],
            output=ModelOutput.from_content("mockllm/model", loop, stop_reason="max_tokens"),
        )

        async def noop_generate(s):
            return s

        solver = self.module.strip_inline_reasoning()
        out = asyncio.run(solver(state, noop_generate))
        self.assertLessEqual(len(out.output.completion), self.module.MAX_JUDGE_ANSWER_CHARS)
        self.assertTrue(out.output.completion.startswith("HEAD "))
        self.assertTrue(out.output.completion.endswith(" TAIL"))
        self.assertIn(self.module._TRUNCATION_MARKER, out.output.completion)


if __name__ == "__main__":
    unittest.main()
