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


if __name__ == "__main__":
    unittest.main()
