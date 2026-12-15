"""scicode_verified safety checks, offline: the local sandbox never turns its own failure into a wrong answer; a
resume with other settings is refused and leaves the run's settings untouched; a run's reviews are never mixed
across grading backends."""

import json
import os
import subprocess
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

try:
    from evalscope.api.mixin import code_execution_sandbox_mixin as mixin
    from scripts.custom.official import scicode_verified as scv
    from scripts.custom.official.scicode_verified_osb import GradingAborted
except ImportError:
    scv = None

WRAPPER = "for _label, _py in [('2024', '/opt/env2024/bin/python'), ('2025', '/opt/env2025/bin/python')]:\n"


@unittest.skipIf(scv is None, "needs EvalScope (requirements/scicode-verified-official.lock)")
class LocalSandboxTests(unittest.TestCase):
    def backend(self):
        saved = mixin.CodeExecutionSandboxMixin._get_backend
        self.addCleanup(setattr, mixin.CodeExecutionSandboxMixin, "_get_backend", saved)
        saved_ready = mixin.CodeExecutionSandboxMixin.ensure_sandbox_ready
        self.addCleanup(setattr, mixin.CodeExecutionSandboxMixin, "ensure_sandbox_ready", saved_ready)
        with mock.patch.object(scv, "bwrap_command", lambda *a: ["bwrap"]):
            scv.install_local_backend("/e24", "/e25")
        adapter = types.SimpleNamespace(docker_path="/ws", _bwrap_backend=None)
        return mixin.CodeExecutionSandboxMixin._get_backend(adapter)

    def test_an_outer_timeout_is_the_sandboxs_failure_not_a_wrong_answer(self):
        backend = self.backend()
        with mock.patch.object(scv, "bwrap_command", lambda *a: ["bwrap"]), \
                mock.patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("bwrap", 1)):
            with self.assertRaises(GradingAborted):
                backend.execute(WRAPPER, 1, "python")

    def test_a_sandbox_that_cannot_start_is_not_a_wrong_answer(self):
        backend = self.backend()
        with mock.patch.object(scv, "bwrap_command", lambda *a: ["bwrap"]), \
                mock.patch.object(subprocess, "run", side_effect=FileNotFoundError("bwrap")):
            with self.assertRaises(GradingAborted):
                backend.execute(WRAPPER, 1, "python")

    def test_a_genuine_failure_is_still_a_failure(self):
        backend = self.backend()
        done = subprocess.CompletedProcess(["bwrap"], 1, "SCV_ENV 2024 FAIL 1800.1s\nSCV_ENV 2025 FAIL 1800.1s\n", "")
        with mock.patch.object(scv, "bwrap_command", lambda *a: ["bwrap"]), mock.patch.object(subprocess, "run", return_value=done):
            self.assertEqual(backend.execute(WRAPPER, 1, "python")["status"], "error")


@unittest.skipIf(scv is None, "needs EvalScope (requirements/scicode-verified-official.lock)")
class ResumeTests(unittest.TestCase):
    def run_dir(self, settings=None, grading=None, reviewed=False):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: subprocess.run(["rm", "-rf", str(d)]))
        if settings:
            (d / "scv_run.json").write_text(json.dumps(settings))
        if grading:
            (d / "scv_grading.json").write_text(json.dumps(grading))
        if reviewed:
            (d / "evalscope" / "reviews" / "m").mkdir(parents=True)
            (d / "evalscope" / "reviews" / "m" / "x.jsonl").write_text(json.dumps({"index": 0}) + "\n")
        return d

    SETTINGS = {"model": "m", "api_base_url": "u", "repeats": 4, "limit": None, "problem_ids": "", "request_json": "{}",
                "concurrency": 128}

    def test_a_resume_with_other_settings_is_refused_and_the_settings_stay(self):
        d = self.run_dir(self.SETTINGS)
        before = (d / "scv_run.json").read_text()
        with self.assertRaises(SystemExit):
            scv.main(["--model", "m", "--api-base-url", "u", "--out-dir", str(d), "--repeats", "1", "--phase", "generate"])
        self.assertEqual((d / "scv_run.json").read_text(), before)

    def test_reviews_are_never_mixed_across_grading_backends(self):
        d = self.run_dir(self.SETTINGS, {"sandbox": "opensandbox", "image": "img@sha256:a"}, reviewed=True)
        with self.assertRaisesRegex(SystemExit, "grade it with the same backend"):
            scv.main(["--model", "m", "--api-base-url", "u", "--out-dir", str(d), "--sandbox", "bwrap",
                      "--env2024", "/e", "--env2025", "/e"])
        self.assertEqual(json.loads((d / "scv_grading.json").read_text())["sandbox"], "opensandbox")


if __name__ == "__main__":
    unittest.main()
