import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.results import update_wandb_lmms_eval
from scripts.results.lmms_eval_wandb_utils import create_model_evaluation_from_lmms_eval_run


def write_run(run_dir, task, scores, entries):
    (run_dir / "m").mkdir()
    (run_dir / "m" / "samples.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries))
    (run_dir / "m" / "results.json").write_text(json.dumps({"total_evaluation_time_seconds": "61.5"}))
    (run_dir / "summary.json").write_text(json.dumps({
        "task": task, "scores": scores, "samples_file": "m/samples.jsonl", "results_file": "m/results.json",
    }))


def entry(doc_id, **extra):
    return {"doc_id": doc_id, "input": f"q{doc_id}", "target": "A", "filtered_resps": "B",
            "doc": {"image": "a-lot-of-bytes"}, **extra}


class LmmsEvalWandbTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)

    def test_scores_and_a_stratified_choice_of_examples(self):
        entries = [entry(i, average={"score": int(i < 5)}) for i in range(10)]
        write_run(self.run_dir, "mmstar", {"average,none": 0.5}, entries)

        model_eval, duration = create_model_evaluation_from_lmms_eval_run("m-run", self.run_dir)

        self.assertEqual(model_eval.get_flattened_metrics(), {"mmstar/average": 0.5})
        self.assertEqual(duration, 61)
        samples = [s.sample_data for s in model_eval.tasks[0].samples]
        self.assertEqual(sorted(s["is_correct"] for s in samples), [False, False, False, True, True])
        self.assertEqual(samples[0]["output"], "B")
        self.assertNotIn("a-lot-of-bytes", json.dumps(samples))

    def test_examples_without_a_score_of_their_own(self):
        # MMMU is scored over all examples: each line holds the parsed answer, not a number.
        entries = [entry(i, mmmu_acc={"parsed_pred": "B", "answer": "A"}) for i in range(8)]
        write_run(self.run_dir, "mmmu_val", {"mmmu_acc,none": 0.25}, entries)

        model_eval, _ = create_model_evaluation_from_lmms_eval_run("m-run", self.run_dir)

        samples = [s.sample_data for s in model_eval.tasks[0].samples]
        self.assertEqual(len(samples), 5)
        self.assertEqual({s["is_correct"] for s in samples}, {None})

    def test_the_upload_goes_through_the_shared_uploader(self):
        write_run(self.run_dir, "chartqa", {"relaxed_overall,none": 0.75}, [entry(0, relaxed_overall=1.0)])
        with mock.patch.object(update_wandb_lmms_eval, "upload_multi_model_results") as upload:
            update_wandb_lmms_eval.main("e", "p", "m-run", self.run_dir)
        (entity, project, (model_eval,), main_metrics, duration), _ = upload.call_args
        self.assertEqual((entity, project, model_eval.model_name), ("e", "p", "m-run"))
        self.assertEqual((main_metrics, duration), (["chartqa/relaxed_overall"], 61))


if __name__ == "__main__":
    unittest.main()
