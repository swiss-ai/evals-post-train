"""HLE-Diamond task (scripts/inspect_ai/tasks/hle_diamond.py), offline: the pinned dataset, the HLE sample format with
the partition kept, the text-only and partition filters (on a stand-in for the gated dataset), and the argument checks."""

import importlib.util
import unittest
from pathlib import Path
from unittest import mock

try:
    from inspect_ai.dataset import MemoryDataset
    from inspect_evals.hle.hle import record_to_sample  # noqa: F401  (inspect-evals 0.19.0, requirements/inspect-runtime.lock)
except ImportError:
    MemoryDataset = None

REPO = Path(__file__).resolve().parents[1]


def _module():
    spec = importlib.util.spec_from_file_location("hle_diamond_task", REPO / "scripts/inspect_ai/tasks/hle_diamond.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record(i, image="", partition="reasoning"):
    return {"id": f"q{i}", "question": f"Question {i}?", "image": image, "answer": str(i), "answer_type": "exactMatch",
            "author_name": "a", "rationale": "r", "raw_subject": "Physics", "category": "Physics", "partition": partition}


@unittest.skipIf(MemoryDataset is None, "needs inspect_ai and inspect-evals 0.19.0 (requirements/inspect-runtime.lock)")
class HleDiamondTests(unittest.TestCase):
    def setUp(self):
        self.m = _module()

    def test_the_dataset_is_pinned(self):
        self.assertEqual(self.m.DATASET_PATH, "cais/hle-diamond")
        self.assertRegex(self.m.REVISION, r"^[0-9a-f]{40}$")

    def test_samples_are_hle_samples_with_their_partition(self):
        s = self.m.record_to_sample(_record(4, partition="knowledge"))
        self.assertEqual(s.target, "4")
        self.assertEqual(s.metadata["partition"], "knowledge")
        self.assertFalse(s.metadata["has_image"])
        self.assertEqual([m.role for m in s.input], ["system", "user"])
        self.assertIn("Confidence", s.input[0].text)

    def test_text_only_and_partition_filters(self):
        records = [_record(1), _record(2, image="data:image/png;base64,AAAA"), _record(3, partition="knowledge")]

        def fake_hf_dataset(path, split, sample_fields, revision):
            self.assertEqual((path, split, revision), (self.m.DATASET_PATH, "test", self.m.REVISION))
            return MemoryDataset([sample_fields(r) for r in records])

        with mock.patch.object(self.m, "hf_dataset", fake_hf_dataset):
            self.assertEqual([s.metadata["uid"] for s in self.m.get_dataset()], ["q1", "q3"])
            self.assertEqual([s.metadata["uid"] for s in self.m.get_dataset(partition="knowledge")], ["q3"])
            self.assertEqual(len(self.m.get_dataset(include_multi_modal=True)), 3)

    def test_bad_arguments_fail_before_the_download(self):
        for kwargs in ({"partition": "nope"}, {"judge_prompt": "other"}, {"graders": []}):
            with self.assertRaises(ValueError):
                self.m.hle_diamond(**kwargs)


if __name__ == "__main__":
    unittest.main()
