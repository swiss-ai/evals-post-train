import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.common import artifacts

REPO_ROOT = Path(__file__).resolve().parents[1]


class ArtifactsTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ, {"HOME": "/home/u"})
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ("ARTIFACTS_DIR", "MODEL_SERVE_ID", "LOGS_ROOT", "SCRATCH"):
            os.environ.pop(name, None)

    def test_the_artifacts_dir_is_the_chosen_one_then_the_environments_then_scratch_then_the_repo(self):
        self.assertEqual(artifacts.artifacts_dir(), str(artifacts.REPO_ROOT / "artifacts"))
        os.environ["SCRATCH"] = "/scratch/u"
        self.assertEqual(artifacts.artifacts_dir(), "/scratch/u/evals-post-train/artifacts")
        os.environ["ARTIFACTS_DIR"] = "/mine"
        self.assertEqual(artifacts.artifacts_dir(), "/mine")
        self.assertEqual(artifacts.artifacts_dir(below="a/suite"), "/mine/a/suite")
        self.assertEqual(artifacts.artifacts_dir("/chosen", below="a/suite"), "/chosen")

    def test_a_dir_in_the_home_directory_is_warned_about(self):
        for path, warned in (("/home/u/art", True), ("/home/user2/art", False)):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                artifacts.artifacts_dir(path)
            self.assertEqual("home directory" in err.getvalue(), warned, path)

    def test_the_model_serve_id_is_the_served_name_made_a_folder_name(self):
        self.assertEqual(artifacts.model_serve_id("swiss-ai/Apertus 8B"), "swiss-ai-Apertus-8B")
        self.assertEqual(artifacts.model_serve_id("/store/hf/chonk-v0.3/"), "chonk-v0.3")
        os.environ["MODEL_SERVE_ID"] = "from-env"
        self.assertEqual(artifacts.model_serve_id("m"), "from-env")
        self.assertEqual(artifacts.model_serve_id("m", "chosen"), "chosen")
        for bad in ("..", "/"):
            with self.assertRaisesRegex(ValueError, "--model-serve-id"):
                artifacts.model_serve_id("m", bad)

    def _shell(self, **env):
        script = 'OUT=$("$1" -m scripts.common.artifacts "org/m") || exit 1; eval "$OUT"; bash -c \'echo "$ARTIFACTS_DIR $MODEL_SERVE_ID"\'; echo "$RUN_DIR"'
        return subprocess.run(["bash", "-c", script, "-", sys.executable], cwd=REPO_ROOT, capture_output=True, text=True,
                              env={"PATH": os.environ["PATH"], **env})

    def test_a_runner_gets_the_run_folder_and_hands_it_on(self):
        done = self._shell(ARTIFACTS_DIR="/a b")
        self.assertEqual(done.stdout, "/a b org-m\n/a b/org-m\n", done.stderr)
        refused = self._shell(LOGS_ROOT="/old")
        self.assertEqual(refused.returncode, 1)
        self.assertIn("LOGS_ROOT is gone", refused.stderr)

    def test_lm_eval_keeps_its_runs_and_slurm_files_in_the_models_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["bash", "scripts/lm_eval_harness/launch_evaluations.sh", "single", "--task", "hellaswag", "--model", "m", "--api-model-name", "org/m",
                    "--api-base-url", "http://x/v1", "--artifacts-dir", tmp, "--debug"]
            env = {k: v for k, v in os.environ.items() if k != "HOME"} | {"HOME": "/home/u", "EVAL_PREBUILT_ENV": "1", "WANDB_PROJECT": "p"}
            done = subprocess.run(argv, cwd=REPO_ROOT, env=env, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            harness = Path(tmp, "org-m", "results", "lm_eval", "apertus", "p")
            self.assertTrue(list(harness.glob("*/harness/controller/*/run_config.json")), done.stdout)
            self.assertIn(f"--output={tmp}/org-m/logs/%j/%x.out", done.stderr)
            old = subprocess.run([*argv[:-3], "--logs-root", tmp], cwd=REPO_ROOT, env=env, capture_output=True, text=True)
            self.assertEqual(old.returncode, 1)
            self.assertIn("--logs-root is gone", old.stderr)


if __name__ == "__main__":
    unittest.main()
