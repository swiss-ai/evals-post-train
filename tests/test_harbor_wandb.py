import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.results.harbor_wandb_utils import create_model_evaluation_from_harbor_run

REPO_ROOT = Path(__file__).resolve().parents[1]


def _trial(task, reward=None, error=None, start="2026-10-27T09:00:00Z", end="2026-10-27T09:10:00Z"):
    return {
        "task_name": task,
        "trial_name": f"{task}__abc",
        "verifier_result": {"rewards": {"reward": reward}} if reward is not None else None,
        "exception_info": {"exception_type": error, "exception_message": "boom"} if error else None,
        "agent_result": {"n_input_tokens": 100, "n_output_tokens": 10},
        "started_at": start,
        "finished_at": end,
    }


class HarborWandbTests(unittest.TestCase):
    def test_model_evaluation_from_harbor_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            work_dir = Path(temporary)
            summary = {
                "benchmarks": {
                    "swe_bench": {
                        "metrics": {"reward": 0.5},
                        "n_trials": 3,
                        "n_scored": 2,
                        "evaluation_errors": [{"task": "c", "trial": "c__abc", "error": "X"}],
                    },
                    "slop_code_bench": {"metrics": {"strict_pass_rate": 0.25}, "n_trials": 1, "n_scored": 1,
                                        "evaluation_errors": []},
                    "aider_polyglot": {"mean_reward": 1.0, "n_trials": 2, "n_scored": 2, "pass_at_k": {"2": 1.0}},
                }
            }
            (work_dir / "summary.json").write_text(json.dumps(summary))
            trials = {
                "swe_bench": [_trial("a", 1.0), _trial("b", 0.0, end="2026-10-27T09:30:00Z"), _trial("c", error="X")],
                "slop_code_bench": [_trial("d", 0.25)],
            }
            for bench, items in trials.items():
                for i, trial in enumerate(items):
                    path = work_dir / "jobs" / bench / f"t{i}" / "result.json"
                    path.parent.mkdir(parents=True)
                    path.write_text(json.dumps(trial))

            evaluation, duration = create_model_evaluation_from_harbor_run("m", work_dir)

        self.assertEqual(duration, 30 * 60)
        flat = evaluation.get_flattened_metrics()
        self.assertEqual(flat["swe_bench/reward"], 0.5)
        self.assertEqual(flat["swe_bench/n_errors"], 1)
        self.assertEqual(flat["slop_code_bench/strict_pass_rate"], 0.25)
        # An older summary.json (mean_reward only), with pass@k from --attempts.
        self.assertEqual(flat["aider_polyglot/reward"], 1.0)
        self.assertEqual(flat["aider_polyglot/pass@2"], 1.0)
        swe = evaluation.tasks[0]
        self.assertEqual(len(swe.samples), 3)
        by_task = {s.sample_data["task"]: s.sample_data for s in swe.samples}
        self.assertTrue(by_task["a"]["is_correct"])
        self.assertFalse(by_task["b"]["is_correct"])
        self.assertIsNone(by_task["c"]["is_correct"])
        self.assertTrue(by_task["c"]["error"].startswith("X: "))
        # A non-binary reward is not classified as pass/fail.
        self.assertNotIn("pass@1", evaluation.tasks[1].samples[0].sample_data)


    def test_no_reward_file_trials_are_failed_samples(self):
        """Trials the summary scored 0 (no_reward_file) are failed samples, not unscored ones."""
        with tempfile.TemporaryDirectory() as temporary:
            work_dir = Path(temporary)
            summary = {"benchmarks": {"aider_polyglot": {
                "metrics": {"reward": 0.5}, "n_trials": 2, "n_scored": 2, "evaluation_errors": [],
                "no_reward_file": [{"task": "cpp", "trial": "cpp__abc"}],
            }}}
            (work_dir / "summary.json").write_text(json.dumps(summary))
            for i, trial in enumerate([_trial("py", 1.0), _trial("cpp", error="RewardFileNotFoundError")]):
                path = work_dir / "jobs" / "aider_polyglot" / f"t{i}" / "result.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(trial))

            evaluation, _ = create_model_evaluation_from_harbor_run("m", work_dir)

        by_task = {s.sample_data["task"]: s.sample_data for s in evaluation.tasks[0].samples}
        self.assertTrue(by_task["py"]["is_correct"])
        self.assertIs(by_task["cpp"]["is_correct"], False)
        self.assertEqual(by_task["cpp"]["rewards"], {"reward": 0.0})

    def test_infrastructure_failure_trials_are_unscored_samples(self):
        """Trials in evaluation_errors are unscored even when Harbor's verifier wrote reward=0.0."""
        with tempfile.TemporaryDirectory() as temporary:
            work_dir = Path(temporary)
            summary = {"benchmarks": {"swe_bench": {
                "metrics": {"reward": 1.0}, "n_trials": 3, "n_scored": 1,
                "evaluation_errors": [
                    {"task": "b", "trial": "b__abc", "error": "ApiError: 503 Service Unavailable"},
                    {"task": "c", "trial": "c__abc", "error": "ApiError: silent exit 0"},
                ],
            }}}
            (work_dir / "summary.json").write_text(json.dumps(summary))
            trials = [
                _trial("a", 1.0),
                _trial("b", 0.0, error="ApiError"),  # verifier graded 0.0 after API error
                _trial("c", 0.0),                    # silent exit-0 API error (no exception_info)
            ]
            for i, trial in enumerate(trials):
                path = work_dir / "jobs" / "swe_bench" / f"t{i}" / "result.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(trial))

            evaluation, _ = create_model_evaluation_from_harbor_run("m", work_dir)

        by_task = {s.sample_data["task"]: s.sample_data for s in evaluation.tasks[0].samples}
        self.assertIs(by_task["a"]["is_correct"], True)
        for task in ("b", "c"):
            self.assertIsNone(by_task[task]["is_correct"])
            self.assertEqual(by_task[task]["rewards"], {})
            self.assertNotIn("pass@1", by_task[task])
        self.assertEqual(by_task["c"]["error"], "ApiError: silent exit 0")

    def test_run_harbor_eval_skips_wandb_upload_on_incomplete_run(self):
        """run_harbor_eval.sh uploads to W&B only when scripts.harbor.run exits 0."""
        for run_exit, expect_upload in ((1, False), (0, True)):
            with self.subTest(run_exit=run_exit), tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                out_dir = tmp_path / "out"
                fake_venv = tmp_path / "venv"
                (fake_venv / "bin").mkdir(parents=True)
                invocations = tmp_path / "invocations.log"
                fake_py = fake_venv / "bin" / "python"
                fake_py.write_text(
                    "#!/bin/bash\n"
                    f"printf '%s\\n' \"$*\" >> '{invocations}'\n"
                    "if [[ \"$*\" == *'scripts.harbor.run'* ]]; then\n"
                    f"  mkdir -p '{out_dir}'\n"
                    f"  printf '{{\"benchmarks\": {{}}}}' > '{out_dir}/summary.json'\n"
                    f"  exit {run_exit}\n"
                    "fi\n"
                    "exit 0\n"
                )
                fake_py.chmod(0o755)
                env = {
                    **os.environ,
                    "HARBOR_VENV": str(fake_venv),
                    "WANDB_API_KEY": "test-key",
                    "EVAL_SKIP_PREFLIGHT": "1",
                    "EEE_AUTO_EXPORT": "0",
                }
                env.pop("WANDB_MODE", None)
                env.pop("EVAL_PREBUILT_ENV", None)
                res = subprocess.run(
                    [
                        "bash",
                        str(REPO_ROOT / "scripts/harbor/run_harbor_eval.sh"),
                        "--benchmark", "swe_bench",
                        "--model", "m",
                        "--api-base-url", "http://127.0.0.1:8000/v1",
                        "--sandbox", "docker",
                        "--out-dir", str(out_dir),
                    ],
                    cwd=REPO_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res.returncode, run_exit, res.stderr)
                logged = invocations.read_text()
                if expect_upload:
                    self.assertIn("scripts.results.update_wandb_harbor", logged)
                else:
                    self.assertNotIn("scripts.results.update_wandb_harbor", logged)
                    self.assertIn("Skipping W&B upload", res.stderr)


if __name__ == "__main__":
    unittest.main()
