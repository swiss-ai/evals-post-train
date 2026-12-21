"""Slurm wrapper wiring tests; mock CLI calls are not scientific acceptance."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.helpfulness import native


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "Linux Bash required")
class ClusterWrapperTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="helpfulness-cluster-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.environment = os.environ.copy()
        for name in ("EVAL_ENV_MANIFEST", "EVAL_BASE_ENV", "EVAL_HARNESS_OVERLAY"):
            self.environment.pop(name, None)


    def test_smoke_supervisor_propagates_failures_without_waiting_for_dead_server(self):
        helper = ROOT / "scripts/helpfulness/supervise_smoke.sh"
        for server, client, expected, client_still_running in (
            ("exec sleep 10", "exit 0", 0, False),
            ("exec sleep 10", "sleep 0.1; exit 9", 9, False),
            ("exit 7", "exec sleep 10", 7, True),
            ("exit 0", "exec sleep 10", 1, True),
        ):
            with self.subTest(server=server, client=client):
                script = f"""
source "{helper}"
({server}) &
server_pid=$!
({client}) &
client_pid=$!
cleanup() {{
    code=$?
    trap - EXIT
    kill "$server_pid" "$client_pid" 2>/dev/null || true
    wait "$server_pid" "$client_pid" 2>/dev/null || true
    exit "$code"
}}
trap cleanup EXIT
wait_for_smoke_client "$server_pid" "$client_pid"
code=$?
"""
                if client_still_running:
                    script += 'kill -0 "$client_pid" 2>/dev/null || exit 98\n'
                script += 'exit "$code"\n'
                result = subprocess.run(["bash", "-c", script], text=True, capture_output=True,
                                        timeout=15)
                self.assertEqual(result.returncode, expected, result.stderr)
                if client_still_running:
                    self.assertIn("Smoke server exited", result.stderr)


    def test_isolation_removes_container_import_and_library_paths(self):
        helper = ROOT / "scripts/helpfulness/runtime_isolation.sh"
        script = (
            'export PYTHONPATH=/container/dist-packages PYTHONHOME=/container/python; '
            'export LD_LIBRARY_PATH=/container/site-packages/torch/lib:/other/torch/lib:/usr/local/cuda/lib64; '
            f'source "{helper}"; '
            'test -z "${PYTHONPATH+x}" && test -z "${PYTHONHOME+x}" && '
            'test "$PYTHONNOUSERSITE" = 1 && '
            'test "$LD_LIBRARY_PATH" = /usr/local/cuda/lib64'
        )
        result = subprocess.run(["bash", "-c", script], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)


    def test_builder_normalizes_commit_before_any_remote_resolution(self):
        binary = self.directory / "bin"
        binary.mkdir()
        python = binary / "python"
        python.write_text(f"#!{sys.executable}\n" + """
from pathlib import Path
import os, sys
args = sys.argv[1:]
with open(os.environ['BUILDER_CALLS'], 'a') as stream:
    stream.write(repr(args) + '\\n')
if os.environ.get('EVAL_ENV_ISOLATED') == 'true':
    assert '/container/dist-packages' not in os.environ.get('PYTHONPATH', '')
    assert 'PYTHONHOME' not in os.environ
    assert '/container/torch/lib' not in os.environ.get('LD_LIBRARY_PATH', '')
if args == ['-VV']:
    print('Synthetic test Python; no dependencies installed')
elif args[:2] == ['-m', 'venv']:
    base = Path(args[-1])
    (base / 'bin').mkdir(parents=True)
    (base / 'bin/python').symlink_to(os.environ['FAKE_PYTHON'])
elif args[:3] == ['-m', 'pip', 'install'] or args[:1] == ['-c']:
    pass
else:
    raise SystemExit('Unexpected test command')
""", encoding="utf-8")
        python.chmod(0o700)
        git = binary / "git"
        git.write_text("#!/bin/bash\necho 'Unexpected network resolution' >&2\nexit 66\n",
                       encoding="utf-8")
        git.chmod(0o700)
        requirements = self.directory / "runtime.txt"
        requirements.write_text("# synthetic, no installation\n", encoding="utf-8")
        edf = self.directory / "environment.toml"
        edf.write_text("# synthetic, no container\n", encoding="utf-8")
        environment = dict(self.environment,
                           PATH=f"{binary}:{self.environment['PATH']}",
                           FAKE_PYTHON=str(python), EVAL_HARNESS_REF=native.harness_pin() + "\r\n",
                           EVAL_HARNESS_REPO="swiss-ai/lm-evaluation-harness",
                           EVAL_ENV_CACHE_ROOT=str(self.directory / "runtime-cache"),
                           EVAL_ENV_MANIFEST=str(self.directory / "prepared.sh"),
                           EVAL_RUNTIME_REQUIREMENTS=str(requirements), EVAL_CONTAINER_CONFIG=str(edf),
                           BUILDER_CALLS=str(self.directory / "builder-calls.txt"))
        environment.pop("EVAL_APERTUS2_REQUIREMENTS", None)
        environment["EVAL_ENV_ISOLATED"] = "false"
        result = subprocess.run(["bash", str(ROOT / "scripts/lm_eval_harness/build_eval_env.sh")],
                                env=environment, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"EVAL_RESOLVED_HARNESS_COMMIT={native.harness_pin()}",
                      (self.directory / "prepared.sh").read_text())
        inherited_manifest = (self.directory / "prepared.sh").read_text()
        self.assertIn("'--system-site-packages'", (self.directory / "builder-calls.txt").read_text())
        environment.update(EVAL_ENV_ISOLATED="true", PYTHONPATH="/container/dist-packages",
                           PYTHONHOME="/invalid/container/python",
                           LD_LIBRARY_PATH="/container/torch/lib:/usr/local/cuda/lib64")
        result = subprocess.run(["bash", str(ROOT / "scripts/lm_eval_harness/build_eval_env.sh")],
                                env=environment, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        isolated_manifest = (self.directory / "prepared.sh").read_text()
        self.assertIn("EVAL_ENV_ISOLATED=true", isolated_manifest)
        self.assertNotEqual(inherited_manifest, isolated_manifest)
        calls = (self.directory / "builder-calls.txt").read_text().splitlines()
        venv_calls = [line for line in calls if "'venv'" in line]
        self.assertEqual(len(venv_calls), 2)
        self.assertNotIn("--system-site-packages", venv_calls[1])

if __name__ == "__main__":
    unittest.main()
