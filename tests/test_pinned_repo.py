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


# Stands in for the git calls of a checkout: `init -q DIR`, `-C DIR fetch -q --depth 1 URL COMMIT` (logged) and
# `-C DIR checkout ...` (writes the commit's files and a .git directory).
FAKE_GIT = textwrap.dedent(
    """\
    #!/usr/bin/env bash
    if [[ "$1" == init ]]; then mkdir -p "${@: -1}/.git"; exit 0; fi
    dir=$2
    case "$3" in
        fetch) echo "${@: -2:1}@${@: -1}" >> "$GIT_LOG"; [[ -z "${GIT_FAIL:-}" ]] || exit 1; echo "${@: -1}" > "$dir/.git/FETCH_HEAD" ;;
        checkout) echo "print('server at', '$(cat "$dir/.git/FETCH_HEAD")')" > "$dir/server.py" ;;
    esac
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
        git = bin_dir / "git"
        git.write_text(FAKE_GIT)
        git.chmod(git.stat().st_mode | stat.S_IEXEC)
        self.pip_log = root / "pip.log"
        self.git_log = root / "git.log"
        self.env = os.environ | {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "REAL_PYTHON": subprocess.run(["bash", "-c", "command -v python3"], capture_output=True, text=True).stdout.strip(),
            "PIP_LOG": str(self.pip_log),
            "GIT_LOG": str(self.git_log),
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
        self.assertTrue((entry / "site.complete").exists())
        self.assertTrue((entry / ".complete").exists())  # what scripts of older commits look for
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
        self.assertTrue((self.cache / "pinned" / "someone" / "fakepkg" / COMMIT / "site.complete").exists())

    def test_a_failed_fetch_leaves_nothing_behind(self) -> None:
        completed = self.run_helper(PIP_FAIL="1")
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("could not install someone/fakepkg@", completed.stderr)
        left = sorted(p.name for p in (self.cache / "pinned" / "someone" / "fakepkg").rglob("*"))
        self.assertEqual(left, [COMMIT, f"{COMMIT}.lock"])  # the empty entry and its lock, no tar or marker
        # The next call fetches again.
        self.assertEqual(self.run_helper().returncode, 0)
        self.assertEqual(len(self.fetches()), 2)

    def test_a_marker_without_its_tar_is_fetched_again(self) -> None:
        entry = self.cache / "pinned" / "someone" / "fakepkg" / COMMIT
        entry.mkdir(parents=True)
        (entry / "site.complete").touch()
        completed = self.run_helper()
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(len(self.fetches()), 1)

    def test_a_copy_whose_tar_is_gone_is_fetched_again(self) -> None:
        self.assertEqual(self.run_helper().returncode, 0)
        entry = self.cache / "pinned" / "someone" / "fakepkg" / COMMIT
        (entry / "site.tar").unlink()  # a partial scratch purge
        completed = self.run_helper()
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(len(self.fetches()), 2)
        self.assertTrue((entry / "site.tar").exists())

    def test_a_requirements_line_names_the_repository_and_commit(self) -> None:
        requirements = Path(self.tmp.name) / "req.txt"
        requirements.write_text(
            f"# was git+https://github.com/old/fakepkg@{'f' * 40}\nfakepkg @ git+https://github.com/someone/fakepkg.git@{COMMIT.upper()}\n"
        )
        completed = subprocess.run(
            ["bash", "-c", f"source {REPO_ROOT}/scripts/common/pinned_repo.sh && pinned_requirement {requirements} fakepkg"],
            env=self.env, capture_output=True, text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(self.fetches(), [f"git+https://github.com/someone/fakepkg.git@{COMMIT}"])
        requirements.write_text("fakepkg==1.0\n")
        completed = subprocess.run(
            ["bash", "-c", f"source {REPO_ROOT}/scripts/common/pinned_repo.sh && pinned_requirement {requirements} fakepkg"],
            env=self.env, capture_output=True, text=True,
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("no git+https://github.com/<owner>/<repo>@<commit> line", completed.stderr)

    def checkout(self, directory: Path, **env: str) -> subprocess.CompletedProcess:
        script = f"source {REPO_ROOT}/scripts/common/pinned_repo.sh && pinned_checkout someone/server {COMMIT} {directory}"
        return subprocess.run(["bash", "-c", script], env=self.env | env, capture_output=True, text=True)

    def test_a_checkout_is_fetched_once_and_unpacked_without_git(self) -> None:
        first = self.checkout(self.node / "a")
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual((self.node / "a" / "server.py").read_text().strip(), f"print('server at', '{COMMIT}')")
        self.assertFalse((self.node / "a" / ".git").exists())
        entry = self.cache / "pinned" / "someone" / "server" / COMMIT
        self.assertTrue((entry / "checkout.complete").exists())
        second = self.checkout(self.node / "b")
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertTrue((self.node / "b" / "server.py").exists())
        self.assertEqual(self.git_log.read_text().splitlines(), [f"https://github.com/someone/server.git@{COMMIT}"])
        # A directory that exists is refused rather than mixed into.
        self.assertIn("exists already", self.checkout(self.node / "b").stderr)

    def test_a_failed_checkout_leaves_no_tar(self) -> None:
        completed = self.checkout(self.node / "a", GIT_FAIL="1")
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("could not fetch someone/server@", completed.stderr)
        entry = self.cache / "pinned" / "someone" / "server" / COMMIT
        self.assertEqual(list(entry.iterdir()), [])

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
