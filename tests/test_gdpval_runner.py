"""Offline checks of the standalone GDPval-AA runner and its pairwise judge helper."""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from scripts.custom import gdpval_judge

REPO = Path(__file__).resolve().parent.parent


def run(script, *args, **env):
    return subprocess.run(
        ["bash", f"scripts/custom/{script}", *args],
        cwd=REPO,
        env={"PATH": "/usr/bin:/bin", "HOME": env.pop("HOME"), **env},
        capture_output=True,
        text=True,
        timeout=60,
    )


def _stub_venv(root: Path, body: str) -> Path:
    venv = root / "venv" / "bin"
    venv.mkdir(parents=True)
    for name in ("python", "python3"):
        (venv / name).write_text(f"#!/bin/sh\n{body}\n")
        (venv / name).chmod(0o755)
    return venv.parent


class GdpvalRunnerTest(unittest.TestCase):
    def test_a_failed_run_exits_non_zero(self):
        # A venv whose python fails stands in for the run: its exit code must come through.
        with tempfile.TemporaryDirectory() as d:
            venv = _stub_venv(Path(d), "exit 3")
            result = run(
                "run_gdpval.sh", "--model", "m", "--sandbox-backend", "local", "--limit", "1",
                "--no-grade", "--out-dir", os.path.join(d, "work"),
                HOME=d, EVAL_PREBUILT_ENV="1", GDPVAL_VENV=str(venv),
            )
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)

    def test_judge_base_url_without_judge_model_fails_fast(self):
        with tempfile.TemporaryDirectory() as d:
            result = run(
                "run_gdpval.sh", "--model", "m", "--sandbox-backend", "local",
                "--judge-base-url", "http://judge-node:8000",
                HOME=d,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--judge-model", result.stderr)

    def test_judge_base_url_sets_normalized_env_and_local_key_without_leaking_cscs_key(self):
        with tempfile.TemporaryDirectory() as d:
            dump = Path(d, "env.json")
            # Stub python dumps the judge env vars the runner passes into the embedded script.
            venv = _stub_venv(
                Path(d),
                f'cat >/dev/null\n"{sys.executable}" -c \'import json, os; '
                f'open("{dump}", "w").write(json.dumps({{k: os.environ.get(k) for k in '
                f'("GDPVAL_JUDGE_BASE_URL", "GDPVAL_JUDGE_MODEL", "GDPVAL_JUDGE_API_KEY", "EVAL_WORKDIR")}}))\''
            )
            result = run(
                "run_gdpval.sh", "--model", "m", "--sandbox-backend", "local", "--limit", "1",
                "--judge-base-url", "http://judge-node:8000/",
                "--judge-model", "google/gemma-4-31B-it",
                "--artifacts-dir", os.path.join(d, "art"),
                "--model-serve-id", "my-model",
                "--model-id", "org/my-model",
                HOME=d, EVAL_PREBUILT_ENV="1", GDPVAL_VENV=str(venv),
                CSCS_SERVING_API="secret-cscs-key",
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            seen = json.loads(dump.read_text())
        self.assertEqual(seen["GDPVAL_JUDGE_BASE_URL"], "http://judge-node:8000/v1")
        self.assertEqual(seen["GDPVAL_JUDGE_MODEL"], "google/gemma-4-31B-it")
        # Local endpoint must NOT receive CSCS_SERVING_API.
        self.assertEqual(seen["GDPVAL_JUDGE_API_KEY"], "local")
        self.assertIn("/art/my-model/results/gdpval/", seen["EVAL_WORKDIR"])

    def test_judge_base_url_preserves_explicit_judge_api_key(self):
        with tempfile.TemporaryDirectory() as d:
            dump = Path(d, "env.json")
            venv = _stub_venv(
                Path(d),
                f'cat >/dev/null\n"{sys.executable}" -c \'import json, os; '
                f'open("{dump}", "w").write(json.dumps({{"key": os.environ.get("GDPVAL_JUDGE_API_KEY")}}))\''
            )
            result = run(
                "run_gdpval.sh", "--model", "m", "--sandbox-backend", "local", "--limit", "1",
                "--judge-base-url", "http://judge-node:8000/v1",
                "--judge-model", "google/gemma-4-31B-it",
                "--out-dir", os.path.join(d, "work"),
                HOME=d, EVAL_PREBUILT_ENV="1", GDPVAL_VENV=str(venv),
                JUDGE_API_KEY="custom-judge-key",
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            seen = json.loads(dump.read_text())
        self.assertEqual(seen["key"], "custom-judge-key")

    def test_no_grade_clears_judge_base_url_and_cloud_keys(self):
        with tempfile.TemporaryDirectory() as d:
            dump = Path(d, "env.json")
            venv = _stub_venv(
                Path(d),
                f'cat >/dev/null\n"{sys.executable}" -c \'import json, os; '
                f'open("{dump}", "w").write(json.dumps({{k: os.environ.get(k) for k in '
                f'("GDPVAL_JUDGE_BASE_URL", "GDPVAL_JUDGE_MODEL", "GDPVAL_JUDGE_API_KEY", '
                f'"GDPVAL_JUDGE_OPENAI_API_KEY")}}))\''
            )
            result = run(
                "run_gdpval.sh", "--model", "m", "--api-base-url", "http://model:8000",
                "--sandbox-backend", "local", "--limit", "1",
                "--judge-base-url", "http://judge-node:8000",
                "--judge-model", "google/gemma-4-31B-it",
                "--no-grade", "--out-dir", os.path.join(d, "work"),
                HOME=d, EVAL_PREBUILT_ENV="1", GDPVAL_VENV=str(venv),
                GDPVAL_JUDGE_OPENAI_API_KEY="sk-openai",
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            seen = json.loads(dump.read_text())
        self.assertEqual(seen, {
            "GDPVAL_JUDGE_BASE_URL": None,
            "GDPVAL_JUDGE_MODEL": None,
            "GDPVAL_JUDGE_API_KEY": None,
            "GDPVAL_JUDGE_OPENAI_API_KEY": None,
        })


class GdpvalJudgeUnitTest(unittest.TestCase):
    def test_judge_pool_prefers_explicit_base_url_exclusively(self):
        env = {
            "GDPVAL_JUDGE_BASE_URL": "http://judge:8000/",
            "GDPVAL_JUDGE_MODEL": "google/gemma-4-31B-it",
            "GDPVAL_JUDGE_API_KEY": "local",
            "GDPVAL_JUDGE_OPENAI_API_KEY": "sk-ambient",
        }
        self.assertEqual(
            gdpval_judge.judge_pool(env),
            [("openai_compat", "google/gemma-4-31B-it", "local", "http://judge:8000/v1")],
        )

    def test_judge_pool_requires_model_when_base_url_set(self):
        with self.assertRaisesRegex(ValueError, "GDPVAL_JUDGE_MODEL"):
            gdpval_judge.judge_pool({"GDPVAL_JUDGE_BASE_URL": "http://judge:8000/v1"})

    def test_judge_pool_falls_back_to_cloud_panel(self):
        env = {
            "GDPVAL_JUDGE_OPENAI_API_KEY": "sk-o",
            "GDPVAL_JUDGE_ANTHROPIC_API_KEY": "sk-a",
            "GDPVAL_JUDGE_ANTHROPIC_MODEL": "claude-test",
        }
        self.assertEqual(
            gdpval_judge.judge_pool(env),
            [("openai", "gpt-5.5", "sk-o", None), ("anthropic", "claude-test", "sk-a", None)],
        )

    def test_parse_verdict_strips_reasoning_and_handles_positions(self):
        self.assertEqual(gdpval_judge.parse_verdict("WINNER: A", candidate_is_a=True), "win")
        self.assertEqual(gdpval_judge.parse_verdict("WINNER: A", candidate_is_a=False), "loss")
        self.assertEqual(gdpval_judge.parse_verdict("WINNER: B", candidate_is_a=True), "loss")
        self.assertEqual(gdpval_judge.parse_verdict("WINNER: B", candidate_is_a=False), "win")
        self.assertEqual(gdpval_judge.parse_verdict("winner: tie", candidate_is_a=True), "tie")
        # Reasoning mentioning WINNER: A must be stripped before reading the final verdict.
        thinking = "<think>Could it be WINNER: A? Actually B is far more accurate.</think>\nWINNER: B"
        self.assertEqual(gdpval_judge.parse_verdict(thinking, candidate_is_a=True), "loss")
        apertus = "<|inner_prefix|>WINNER: B maybe? No, A wins.<|inner_suffix|>\nWINNER: A"
        self.assertEqual(gdpval_judge.parse_verdict(apertus, candidate_is_a=True), "win")
        # Unclosed thinking or garbage is unparsed.
        self.assertEqual(gdpval_judge.parse_verdict("<think>WINNER: A", candidate_is_a=True), "unparsed")
        self.assertEqual(gdpval_judge.parse_verdict("Both are okay.", candidate_is_a=True), "unparsed")

    def test_call_judge_openai_compat_forwards_base_url_and_temperature_zero(self):
        captured = {}

        class FakeCompletions:
            async def create(self, **kwargs):
                captured["create"] = kwargs
                msg = types.SimpleNamespace(content="WINNER: A")
                return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

        class FakeAsyncOpenAI:
            def __init__(self, **kwargs):
                captured["init"] = kwargs
                self.chat = types.SimpleNamespace(completions=FakeCompletions())

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                captured["closed"] = True

        fake_openai = types.ModuleType("openai")
        fake_openai.AsyncOpenAI = FakeAsyncOpenAI
        with mock.patch.dict(sys.modules, {"openai": fake_openai}):
            reply = asyncio.run(
                gdpval_judge.call_judge(
                    "openai_compat",
                    "google/gemma-4-31B-it",
                    "local",
                    "prompt text",
                    base_url="http://judge:8000/v1",
                )
            )
        self.assertEqual(reply, "WINNER: A")
        self.assertEqual(captured["init"], {"api_key": "local", "base_url": "http://judge:8000/v1"})
        self.assertEqual(captured["create"]["model"], "google/gemma-4-31B-it")
        self.assertEqual(captured["create"]["temperature"], 0.0)
        self.assertTrue(captured.get("closed"))


if __name__ == "__main__":
    unittest.main()
