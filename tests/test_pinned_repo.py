import os
import stat
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
COMMIT = "0123456789abcdef0123456789abcdef01234567"

# Stands in for `python -m pip install --no-deps --target DIR URL`: writes a package named after the
# repository into DIR and logs the URL; anything else goes to the real python.
FAKE_PYTHON = textwrap.dedent(
    """\
    #!/usr/bin/env bash
    if [[ "$1 $2 $3" == "-m pip install" ]]; then
        target="" url=""
        for ((i = 1; i <= $#; i++)); do
            [[ "${!i}" == --target ]] && { j=$((i + 1)); target=${!j}; }
            [[ "${!i}" == git+* ]] && url=${!i}
        done
        echo "$url" >> "$PIP_LOG"
        [[ -z "${PIP_FAIL:-}" ]] || exit 1
        mkdir -p "$target/fakepkg" && echo "COMMIT = '${url##*@}'" > "$target/fakepkg/__init__.py"
        exit 0
    fi
    exec "$REAL_PYTHON" "$@"
    """
)


class PinnedRepoTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.cache, self.node, bin_dir = root / "cache", root / "node", root / "bin"
        self.node.mkdir()
        bin_dir.mkdir()
        python = bin_dir / "python"
        python.write_text(FAKE_PYTHON)
        python.chmod(python.stat().st_mode | stat.S_IEXEC)
        self.pip_log = root / "pip.log"
        self.env = os.environ | {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "REAL_PYTHON": subprocess.run(["bash", "-c", "command -v python3"], capture_output=True, text=True).stdout.strip(),
            "PIP_LOG": str(self.pip_log),
            "EVAL_ENV_CACHE_ROOT": str(self.cache),
            "SLURM_TMPDIR": str(self.node),
        }

    def run_helper(self, repo: str = "someone/fakepkg", commit: str = COMMIT, **env: str) -> subprocess.CompletedProcess:
        script = (
            f"source {REPO_ROOT}/scripts/common/pinned_repo.sh && pinned_repo {repo} {commit} fakepkg"
            ' && echo "DIR=$PINNED_REPO_DIR" && PYTHONPATH=$PINNED_REPO_DIR python -c "import fakepkg; print(fakepkg.COMMIT)"'
        )
        return subprocess.run(["bash", "-c", script], env=self.env | env, capture_output=True, text=True)

    def fetches(self) -> list[str]:
        return self.pip_log.read_text().splitlines() if self.pip_log.exists() else []

    def test_fetches_a_commit_once_and_unpacks_it_on_the_node_each_time(self) -> None:
        first = self.run_helper()
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(self.fetches(), [f"git+https://github.com/someone/fakepkg.git@{COMMIT}"])
        entry = self.cache / "pinned" / "someone" / "fakepkg" / COMMIT
        self.assertTrue((entry / ".complete").exists())
        self.assertEqual((entry / ".commit").read_text().strip(), COMMIT)
        # One file on the shared filesystem, not the package's tree.
        self.assertFalse((entry / "site").exists())
        self.assertTrue((entry / "site.tar").exists())
        self.assertIn(COMMIT, first.stdout)
        first_dir = first.stdout.split("DIR=")[1].split()[0]
        self.assertTrue(first_dir.startswith(str(self.node)))

        second = self.run_helper()
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(len(self.fetches()), 1)  # reused, not fetched again
        self.assertNotEqual(second.stdout.split("DIR=")[1].split()[0], first_dir)  # a copy of its own

    def test_an_upper_case_commit_is_the_same_commit(self) -> None:
        self.assertEqual(self.run_helper(commit=COMMIT.upper()).returncode, 0)
        self.assertTrue((self.cache / "pinned" / "someone" / "fakepkg" / COMMIT / ".complete").exists())

    def test_a_failed_fetch_leaves_nothing_behind(self) -> None:
        completed = self.run_helper(PIP_FAIL="1")
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("could not install someone/fakepkg@", completed.stderr)
        self.assertEqual([p.name for p in (self.cache / "pinned" / "someone" / "fakepkg").iterdir()], [f"{COMMIT}.lock"])
        # The next call fetches again.
        self.assertEqual(self.run_helper().returncode, 0)
        self.assertEqual(len(self.fetches()), 2)

    def test_an_incomplete_copy_is_replaced(self) -> None:
        entry = self.cache / "pinned" / "someone" / "fakepkg" / COMMIT
        entry.mkdir(parents=True)
        (entry / "leftover").touch()
        completed = self.run_helper()
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertFalse((entry / "leftover").exists())
        self.assertTrue((entry / ".complete").exists())

    def test_a_copy_whose_tar_is_gone_is_fetched_again(self) -> None:
        self.assertEqual(self.run_helper().returncode, 0)
        entry = self.cache / "pinned" / "someone" / "fakepkg" / COMMIT
        (entry / "site.tar").unlink()  # a partial scratch purge
        completed = self.run_helper()
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(len(self.fetches()), 2)
        self.assertTrue((entry / "site.tar").exists())

    def test_refuses_what_is_not_a_repository_and_full_commit(self) -> None:
        for repo, commit, error in (
            ("not-a-repo", COMMIT, "not <owner>/<repo>"),
            ("someone/fakepkg", "main", "full 40-hex commit"),
            ("someone/fakepkg", COMMIT[:12], "full 40-hex commit"),
        ):
            with self.subTest(repo=repo, commit=commit):
                completed = self.run_helper(repo=repo, commit=commit)
                self.assertNotEqual(completed.returncode, 0)
                self.assertIn(error, completed.stderr)
        self.assertEqual(self.fetches(), [])


if __name__ == "__main__":
    unittest.main()
