import re
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = (REPO / "scripts/inspect_ai/run_inspect_eval.sh").read_text()


class InspectIfevalPinTest(unittest.TestCase):
    """IFEval's scorer is not baked into the prebuilt image: Inspect jobs fetch its pinned commit."""

    def test_not_in_the_image(self) -> None:
        dockerfile = (REPO / "containers/Dockerfile.eval").read_text()
        self.assertNotIn("inspect-ifeval.txt /tmp", dockerfile)
        self.assertNotIn("instruction_following_eval", dockerfile)

    def test_prebuilt_job_fetches_it(self) -> None:
        self.assertIn("source scripts/common/pinned_repo.sh", SCRIPT)
        self.assertIn("pinned_requirement requirements/inspect-ifeval.txt instruction_following_eval", SCRIPT)
        self.assertIn('export PYTHONPATH="$PYTHONPATH:$IFEVAL_DIR"', SCRIPT)

    def test_only_runs_with_the_ifeval_task_fetch_it(self) -> None:
        condition = re.search(r'^if \[\[ "\$\{EVAL_PREBUILT_ENV:-0\}" == "1" && (.+) \]\]; then\n    # shellcheck source=scripts/common/pinned_repo.sh',
                              SCRIPT, flags=re.MULTILINE).group(1)
        for tasks, fetched in [("ifeval", True), ("gsm8k,inspect_evals/ifeval", True), ("gsm8k", False), ("ifeval_x", False), ("ifbench", False)]:
            result = subprocess.run(["bash", "-c", f"[[ {condition} ]]"], env={"TASKS": tasks})
            self.assertEqual(result.returncode == 0, fetched, tasks)

    def test_every_exit_trap_removes_the_node_copy(self) -> None:
        # The OpenSandbox cleanup sets its own EXIT trap later: it must keep removing the copy.
        traps = re.findall(r"^\s*trap (.+) EXIT$", SCRIPT, flags=re.MULTILINE)
        self.assertGreaterEqual(len(traps), 2)
        for trap in traps:
            self.assertIn("remove_ifeval_copy", trap)


if __name__ == "__main__":
    unittest.main()
