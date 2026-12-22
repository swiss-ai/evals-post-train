"""Offline tests of scripts/inspect_ai/tasks/medxpertqa.py, with a stand-in for the authors' files."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

try:
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import ModelOutput, get_model
except ImportError:
    inspect_eval = None

REPO = Path(__file__).resolve().parents[1]

TEMPLATES = '''
class PromptTemplates:
    def load_templates(self, dataset, model):
        self.zero_shot_system_role = "system"
        self.zero_shot_cot_prompt = "Q: {question}\\nthink"
        self.zero_shot_cot_trigger = "among {start} through {end}:"
        return self
'''
UTILS = '''
def answer_cleansing(method, trigger, prediction, dataset, task, sample):
    return [c for c in prediction if c in "ABC"][:1]
'''


@unittest.skipIf(inspect_eval is None, "inspect_ai is not installed")
class MedXpertQATests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("medxpertqa_task", REPO / "scripts/inspect_ai/tasks/medxpertqa.py")
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)

    def test_pin_is_a_full_commit(self):
        self.assertRegex(self.module.pinned_commit(), r"^[0-9a-f]{40}$")

    def test_two_turns_without_the_reasoning_in_the_history(self):
        row = {"id": "Text-0", "question": " which? ", "label": ["B"], "options": [{"letter": c} for c in "ABC"],
               "medical_task": "t", "body_system": "s", "question_type": "r"}
        replies = ["<|inner_prefix|>maybe A<|inner_suffix|>because", "<|inner_prefix|>A?<|inner_suffix|> B"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path, text in ((self.module.TEMPLATES, TEMPLATES), (self.module.UTILS, UTILS),
                               (self.module.QUESTIONS, json.dumps(row) + "\n")):
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_text(text)
            model = get_model("mockllm/model", memoize=False,
                              custom_outputs=[ModelOutput.from_content("mockllm/model", r) for r in replies])
            log = inspect_eval(self.module.medxpertqa(upstream_dir=tmp), model=model, display="none",
                               log_dir=str(root / "logs"))[0]
            self.assertEqual(log.status, "success")
            sample = log.samples[0]
            self.assertEqual([m.text for m in sample.messages][:4], ["system", "Q: which?\nthink", "because", "among A through C:"])
            self.assertEqual((sample.scores["upstream_answer"].answer, sample.scores["upstream_answer"].value), ("B", "C"))
            self.assertFalse(sample.scores["upstream_answer"].metadata["truncated"])
            metrics = {name: m.value for sc in log.results.scores for name, m in sc.metrics.items()}
            self.assertEqual(metrics["truncated_rate"], 0.0)

    def test_turn1_truncated_skips_turn2_and_scores_incorrect(self):
        row = {"id": "Text-0", "question": " which? ", "label": ["B"], "options": [{"letter": c} for c in "ABC"],
               "medical_task": "t", "body_system": "s", "question_type": "r"}
        for stop_reason in ("max_tokens", "model_length"):
            with self.subTest(stop_reason=stop_reason), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                for path, text in ((self.module.TEMPLATES, TEMPLATES), (self.module.UTILS, UTILS),
                                   (self.module.QUESTIONS, json.dumps(row) + "\n")):
                    (root / path).parent.mkdir(parents=True, exist_ok=True)
                    (root / path).write_text(text)
                # Only one output is supplied: calling Turn 2 would raise StopIteration/error.
                model = get_model(
                    "mockllm/model",
                    memoize=False,
                    custom_outputs=[ModelOutput.from_content("mockllm/model", "loop B " * 50, stop_reason=stop_reason)],
                )
                log = inspect_eval(self.module.medxpertqa(upstream_dir=tmp), model=model, display="none",
                                   log_dir=str(root / "logs"))[0]
                self.assertEqual(log.status, "success")
                sample = log.samples[0]
                # Turn 2 trigger must not have been appended.
                self.assertEqual(len(sample.messages), 3)
                score = sample.scores["upstream_answer"]
                self.assertEqual((score.answer, score.value), ("", "I"))
                self.assertTrue(score.metadata["truncated"])
                metrics = {name: m.value for sc in log.results.scores for name, m in sc.metrics.items()}
                self.assertEqual(metrics["accuracy"], 0.0)
                self.assertEqual(metrics["truncated_rate"], 1.0)

    def test_truncated_metrics_across_epochs(self):
        row = {"id": "Text-0", "question": " which? ", "label": ["B"], "options": [{"letter": c} for c in "ABC"],
               "medical_task": "t", "body_system": "s", "question_type": "r"}
        outputs = [
            # Epoch 1: normal two-turn correct answer
            ModelOutput.from_content("mockllm/model", "reasoning", stop_reason="stop"),
            ModelOutput.from_content("mockllm/model", "B", stop_reason="stop"),
            # Epoch 2: Turn 1 truncated -> skips Turn 2 and scores INCORRECT
            ModelOutput.from_content("mockllm/model", "looping forever", stop_reason="max_tokens"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path, text in ((self.module.TEMPLATES, TEMPLATES), (self.module.UTILS, UTILS),
                               (self.module.QUESTIONS, json.dumps(row) + "\n")):
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_text(text)
            model = get_model("mockllm/model", memoize=False, custom_outputs=outputs)
            log = inspect_eval(self.module.medxpertqa(upstream_dir=tmp), model=model, epochs=2, max_samples=1,
                               display="none", log_dir=str(root / "logs"))[0]
            self.assertEqual(log.status, "success")
            metrics = {name: m.value for sc in log.results.scores for name, m in sc.metrics.items()}
            self.assertAlmostEqual(metrics["accuracy"], 0.5)
            self.assertAlmostEqual(metrics["truncated_rate"], 0.5)
            # Verify launch_export reads unprefixed accuracy + truncated_rate (both in [0, 1]) from the .eval log.
            from scripts.results.eval_export import launch_export
            found = launch_export._inspect(root / "logs", "scripts/inspect_ai/tasks/medxpertqa.py")
            _, _, _, exported_values, _, _ = found
            self.assertEqual(set(exported_values), {"accuracy", "stderr", "truncated_rate", "input_tokens", "response_length_tokens", "total_tokens"})
            self.assertAlmostEqual(exported_values["accuracy"], 0.5)
            self.assertAlmostEqual(exported_values["truncated_rate"], 0.5)
            _, record = launch_export._record(
                "scripts/inspect_ai/tasks/medxpertqa.py", "inspect", found, {}, "swiss-ai/test", "test", "2026-01-01T00:00:00Z"
            )
            by_metric = {r["metric_config"]["metric_name"]: r for r in record["evaluation_results"]}
            self.assertEqual(set(by_metric), {"accuracy", "truncated_rate", "Input tokens", "Response length (tokens)", "Total tokens"})
            self.assertFalse(by_metric["accuracy"]["metric_config"]["lower_is_better"])
            self.assertTrue(by_metric["truncated_rate"]["metric_config"]["lower_is_better"])


if __name__ == "__main__":
    unittest.main()
