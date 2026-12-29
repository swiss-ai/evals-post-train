import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.results.bfcl_wandb_utils import create_model_evaluation_from_bfcl_run

REPO_ROOT = Path(__file__).resolve().parent.parent


class BfclWandbTests(unittest.TestCase):
    def test_summary_becomes_one_task_with_groups_categories_and_size(self):
        summary = {
            "version": "v3", "overall": 0.5, "duration_s": 42,
            "groups": {"non_live": 0.9, "live": 0.8, "multi_turn": 0.1, "agentic": None},
            "categories": {"simple_python": {"accuracy": 0.9, "correct": 9, "total": 10},
                           "multi_turn_base": {"accuracy": 0.1, "correct": 1, "total": 10}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "summary.json").write_text(json.dumps(summary))
            evaluation, duration = create_model_evaluation_from_bfcl_run("m", Path(tmp))
        self.assertEqual(duration, 42)
        self.assertEqual(evaluation.get_flattened_metrics(), {
            "bfcl_v3/overall": 0.5, "bfcl_v3/non_live": 0.9, "bfcl_v3/live": 0.8, "bfcl_v3/multi_turn": 0.1,
            "bfcl_v3/simple_python": 0.9, "bfcl_v3/multi_turn_base": 0.1, "bfcl_v3/n_samples": 20,
        })

    def test_v4_has_no_overall(self):
        summary = {"version": "v4", "overall": None, "groups": {"live": 0.7}, "categories": {}}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "summary.json").write_text(json.dumps(summary))
            evaluation, duration = create_model_evaluation_from_bfcl_run("m", Path(tmp))
        self.assertNotIn("bfcl_v4/overall", evaluation.get_flattened_metrics())
        self.assertEqual(duration, 0)

    def test_v4_without_web_search_adds_its_scores_once(self):
        summary = {
            "version": "v4", "overall": None,
            "groups": {"non_live": 0.9, "live": 0.8, "multi_turn": 0.1},
            "v4_without_web_search": {"non_live": 0.91, "live": 0.81, "irrelevance": 0.7, "multi_turn": 0.12,
                                      "memory": 0.3, "overall_no_web_search": 0.4},
            "categories": {},
        }
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "summary.json").write_text(json.dumps(summary))
            evaluation, _ = create_model_evaluation_from_bfcl_run("m", Path(tmp))
        names = [m.name for m in evaluation.tasks[0].metrics]
        self.assertEqual(len(names), len(set(names)), names)  # one metric per name
        flat = evaluation.get_flattened_metrics()
        self.assertEqual(flat["bfcl_v4/multi_turn"], 0.1)  # bfcl-eval's own group, not the recomputed one
        self.assertEqual(flat["bfcl_v4/overall_no_web_search"], 0.4)
        self.assertEqual(flat["bfcl_v4/memory"], 0.3)

    def test_inference_errors_are_uploaded_next_to_the_scores(self):
        summary = {"version": "v4", "overall": None, "groups": {}, "categories": {"simple": {"accuracy": 0.5, "correct": 1, "total": 2}},
                   "inference_errors": {"n_entries": 2, "n_errors": 1, "by_cause": {"context_overflow": 1, "other": 0}}}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "summary.json").write_text(json.dumps(summary))
            evaluation, _ = create_model_evaluation_from_bfcl_run("m", Path(tmp))
        flat = evaluation.get_flattened_metrics()
        self.assertEqual((flat["bfcl_v4/n_inference_errors"], flat["bfcl_v4/n_context_overflows"]), (1, 1))

    def test_a_summary_from_before_the_error_count_still_uploads(self):
        summary = {"version": "v4", "overall": None, "groups": {}, "categories": {}}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "summary.json").write_text(json.dumps(summary))
            evaluation, _ = create_model_evaluation_from_bfcl_run("m", Path(tmp))
        self.assertNotIn("bfcl_v4/n_inference_errors", evaluation.get_flattened_metrics())

    def test_run_bfcl_skips_wandb_upload_on_incomplete_run(self):
        """run_bfcl.sh uploads to W&B only when scripts.custom.bfcl exits 0 and wrote summary.json."""
        cases = (
            (1, True, 1, False, "Skipping W&B upload"),
            (0, True, 0, True, None),
            (2, False, 2, False, None),
            (0, False, 1, False, "summary.json"),
        )
        for run_exit, write_summary, expected_rc, expect_upload, expected_stderr in cases:
            with self.subTest(run_exit=run_exit, write_summary=write_summary), tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                out_dir = tmp_path / "out"
                fake_venv = tmp_path / "venv"
                (fake_venv / "bin").mkdir(parents=True)
                invocations = tmp_path / "invocations.log"
                fake_py = fake_venv / "bin" / "python"
                write_cmd = (
                    f"  printf '{{\"version\": \"v3\", \"categories\": {{}}}}' > '{out_dir}/summary.json'\n"
                    if write_summary
                    else ""
                )
                fake_py.write_text(
                    "#!/bin/bash\n"
                    f"printf '%s\\n' \"$*\" >> '{invocations}'\n"
                    "if [[ \"$*\" == *'scripts.custom.bfcl'* ]]; then\n"
                    f"  mkdir -p '{out_dir}'\n"
                    f"{write_cmd}"
                    f"  exit {run_exit}\n"
                    "fi\n"
                    "exit 0\n"
                )
                fake_py.chmod(0o755)
                env = {
                    **os.environ,
                    "EVAL_PREBUILT_ENV": "1",
                    "BFCL_VENV": str(fake_venv),
                    "WANDB_API_KEY": "test-key",
                    "EVAL_SKIP_PREFLIGHT": "1",
                    "EEE_AUTO_EXPORT": "0",
                }
                env.pop("WANDB_MODE", None)
                res = subprocess.run(
                    [
                        "bash",
                        str(REPO_ROOT / "scripts/custom/run_bfcl.sh"),
                        "--version", "v3",
                        "--model", "m",
                        "--api-base-url", "http://127.0.0.1:8000/v1",
                        "--out-dir", str(out_dir),
                    ],
                    cwd=REPO_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res.returncode, expected_rc, res.stderr)
                self.assertEqual((out_dir / "summary.json").exists(), write_summary)
                logged = invocations.read_text()
                if expect_upload:
                    self.assertIn("scripts.results.update_wandb_bfcl", logged)
                else:
                    self.assertNotIn("scripts.results.update_wandb_bfcl", logged)
                if expected_stderr:
                    self.assertIn(expected_stderr, res.stderr)


if __name__ == "__main__":
    unittest.main()
