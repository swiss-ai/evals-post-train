"""The Kimina Lean Server runner: its pin, and that it refuses to run open."""

import os
import shutil
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


class KiminaTest(unittest.TestCase):
    def test_server_pin_is_one_full_commit(self) -> None:
        text = (REPO_ROOT / "requirements/kimina-server.commit").read_text()
        pins = [line for line in text.splitlines() if line.strip() and not line.startswith("#")]
        self.assertEqual(len(pins), 1)
        self.assertRegex(pins[0], r"^[\w.-]+/[\w.-]+ [0-9a-f]{40}$")

    def test_refuses_to_serve_without_a_key(self) -> None:
        env = {k: v for k, v in os.environ.items() if k not in ("KIMINA_API_KEY", "SLURM_SUBMIT_DIR")}
        run = subprocess.run(
            [shutil.which("bash"), "scripts/kimina/run_kimina.sbatch"],
            cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=60, check=False,
        )
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("KIMINA_API_KEY", run.stderr)

    def test_takes_the_server_from_the_pinned_cache(self) -> None:
        # Fetched once per commit (scripts/common/pinned_repo.sh), not cloned by every job.
        script = (REPO_ROOT / "scripts/kimina/run_kimina.sbatch").read_text()
        self.assertIn('pinned_checkout "$repo" "$commit" "$work/server"', script)
        self.assertNotIn("git -C", script)

    def test_needs_no_curl(self) -> None:
        # The evaluation image has no curl, and the server may run there.
        script = (REPO_ROOT / "scripts/kimina/run_kimina.sbatch").read_text()
        self.assertNotIn("curl -", script)


if __name__ == "__main__":
    unittest.main()
