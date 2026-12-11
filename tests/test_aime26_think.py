"""AIME 2026 task (scripts/inspect_ai/tasks/aime26_think.py): the lm-eval AIME answer extraction it copies, the DAPO
prompt of aime24_think/aime25_think, and one scored run through inspect_ai's eval() with mockllm (no network)."""

import importlib.util
import unittest
from pathlib import Path

try:
    from inspect_ai import Task
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import ModelOutput, get_model
    from inspect_ai.solver import generate
except ImportError:
    inspect_eval = None

REPO = Path(__file__).resolve().parents[1]


def _task_module():
    spec = importlib.util.spec_from_file_location("aime26_think_task", REPO / "scripts/inspect_ai/tasks/aime26_think.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipIf(inspect_eval is None, "inspect_ai is not installed")
class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.m = _task_module()

    def test_the_lm_eval_order(self):
        # a \boxed{} wins, then the number after the last answer marker, then a bare $...$ span, then the last number
        self.assertEqual(self.m.extract_answer("so 12 ... \\boxed{016} and Answer: 7"), "16")
        self.assertEqual(self.m.extract_answer("first 5, Answer: 1,260 since 3"), "1260")
        self.assertEqual(self.m.extract_answer("thus $$2016 \\equiv 16 \\pmod{1000}$$ hence $16$"), "16")
        self.assertEqual(self.m.extract_answer("we get 3 then 45"), "45")
        self.assertEqual(self.m.extract_answer("no number here"), "")

    def test_numbers_are_compared_whole(self):
        self.assertTrue(self.m.is_correct("Answer: 016", "16"))
        self.assertTrue(self.m.is_correct("Answer: 18.00", "18"))
        self.assertFalse(self.m.is_correct("Answer: 18.5", "18"))
        self.assertFalse(self.m.is_correct("I cannot solve this", "18"))
        self.assertTrue(self.m.is_correct("\\boxed{\\text{277}}", "277"))

    def test_inline_reasoning_is_dropped_and_an_unclosed_think_scores_nothing(self):
        self.assertEqual(self.m.strip_reasoning("<|inner_prefix|>Answer: 1<|inner_suffix|>Answer: 2").strip(), "Answer: 2")
        self.assertEqual(self.m.strip_reasoning("<|inner_prefix|>Answer: 1"), "")

    def test_the_prompt_is_the_dapo_prompt_of_the_lm_eval_rows(self):
        s = self.m.record_to_sample({"id": "2026-I-1", "problem": "What is 1+1?", "answer": 2})
        self.assertTrue(s.input.startswith("Solve the following math problem step by step. The last line"))
        self.assertIn("\n\nWhat is 1+1?\n\nRemember to put your answer on its own line after \"Answer:\".", s.input)
        self.assertEqual((s.target, s.id), ("2", "2026-I-1"))
        self.assertEqual(self.m.PROMPT.count("{problem}"), 1)


@unittest.skipIf(inspect_eval is None, "inspect_ai is not installed")
class ScoredRunTests(unittest.TestCase):
    def test_mean_over_epochs(self):
        m = _task_module()
        replies = ["Answer: 2", "Answer: 3", "\\boxed{2}", "<|inner_prefix|>Answer: 2"]
        model = get_model("mockllm/model", custom_outputs=[ModelOutput.from_content("mockllm/model", r) for r in replies])
        task = Task(dataset=[m.record_to_sample({"id": "x", "problem": "1+1", "answer": 2})], solver=generate(),
                    scorer=m.aime_answer())
        log = inspect_eval(task, model=model, epochs=4, display="none")[0]
        self.assertEqual(log.status, "success")
        self.assertAlmostEqual(log.results.scores[0].metrics["accuracy"].value, 0.5)


if __name__ == "__main__":
    unittest.main()
