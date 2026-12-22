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


class GdpvalWandbAndEeeTest(unittest.TestCase):
    def _sample_result(self, **overrides):
        metrics = {
            "n_tasks": 10,
            "n_generation_errors": 0,
            "n_graded": 10,
            "win_rate": 0.4,
            "win_or_tie_rate": 0.6,
            "unparsed_rate": 0.0,
            "wins": 4,
            "ties": 2,
            "losses": 4,
            "unparsed": 0,
        }
        payload = {
            "status": "succeeded",
            "duration_seconds": 42.4,
            "limit": None,
            "task_ids": None,
            "sandbox_backend": "opensandbox",
            "judge": "openai_compat/google/gemma-4-31B-it",
            "stirrup_version": "0.1.0",
            "results": {"gdpval-aa-v2": metrics},
            "samples": [],
        }
        payload.update(overrides)
        return payload

    def test_wandb_utils_parses_graded_and_partial_runs_and_refuses_ungraded(self):
        from scripts.results.gdpval_wandb_utils import create_model_evaluation_from_gdpval_run

        with tempfile.TemporaryDirectory() as d:
            res_path = Path(d, "gdpval_result.json")
            res_path.write_text(json.dumps(self._sample_result()))
            # Accepts either the file or its parent directory.
            ev, duration, problems, primary = create_model_evaluation_from_gdpval_run("m", Path(d))
            self.assertEqual(duration, 42)
            self.assertEqual(problems, [])
            self.assertEqual(primary, "gdpval_aa_v2/win_rate")
            flat = {f"{t.task_name}/{m.name}": m.score for t in ev.tasks for m in t.metrics}
            self.assertAlmostEqual(flat["gdpval_aa_v2/win_rate"], 0.4)
            self.assertAlmostEqual(flat["gdpval_aa_v2/win_or_tie_rate"], 0.6)
            self.assertEqual(flat["gdpval_aa_v2/wins"], 4)
            self.assertEqual(flat["gdpval_aa_v2/n_graded"], 10)

            partial = self._sample_result()
            partial["results"]["gdpval-aa-v2"].update({"n_generation_errors": 1, "n_graded": 9, "unparsed": 1})
            res_path.write_text(json.dumps(partial))
            _, _, problems, _ = create_model_evaluation_from_gdpval_run("m", res_path)
            self.assertEqual(len(problems), 3)

            res_path.write_text(json.dumps(self._sample_result(results=None)))
            with self.assertRaisesRegex(ValueError, "ungraded"):
                create_model_evaluation_from_gdpval_run("m", res_path)

    def test_update_wandb_gdpval_uploads_scores_metadata_and_optional_traces(self):
        from scripts.results import update_wandb_gdpval, wandb_alignment_utils

        with tempfile.TemporaryDirectory() as d:
            res_path = Path(d, "gdpval_result.json")
            res_path.write_text(json.dumps(self._sample_result()))
            Path(d, "checkpoint_metadata.json").write_text(json.dumps({"step": 1000}))
            for traces in (False, True):
                upload = mock.MagicMock()
                trace = mock.MagicMock()
                with mock.patch.object(wandb_alignment_utils, "upload_multi_model_results", upload), \
                     mock.patch.object(update_wandb_gdpval, "upload_trace", trace):
                    update_wandb_gdpval.main("e", "p", "m", res_path, traces=traces)
                upload.assert_called_once()
                self.assertEqual(upload.call_args.args[:2], ("e", "p"))
                self.assertEqual(upload.call_args.args[3], ["gdpval_aa_v2/win_rate"])
                self.assertEqual(upload.call_args.kwargs["checkpoint_metadata"], {"step": 1000})
                if traces:
                    trace.assert_called_once_with("e", "p", "m", "gdpval_aa_v2", res_path, update_wandb_gdpval.DEFAULT_MAX_MB)
                else:
                    trace.assert_not_called()

    def test_runner_saves_launch_settings_and_runs_eee_export_on_complete_result(self):
        with tempfile.TemporaryDirectory() as d:
            out_dir = Path(d, "work")
            payload = self._sample_result()
            payload_file = Path(d, "fixture.json")
            payload_file.write_text(json.dumps(payload))
            venv = _stub_venv(
                Path(d),
                f'cat >/dev/null\ncp "{payload_file}" "$EVAL_WORKDIR/gdpval_result.json"\n',
            )
            result = run(
                "run_gdpval.sh", "--model", "swiss-ai/Chonk", "--model-id", "swiss-ai/Chonk",
                "--sandbox-backend", "local", "--no-wandb",
                "--judge-base-url", "http://judge:8000/v1", "--judge-model", "google/gemma-4-31B-it",
                "--out-dir", str(out_dir),
                HOME=d, EVAL_PREBUILT_ENV="1", GDPVAL_VENV=str(venv), SKIP_INSTALL="1",
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(len(list(out_dir.glob("launch_settings/*.json"))), 1)
            records = list(out_dir.glob("eee_export/*/gdpval/gdpval_aa_v2/eee/data/**/*.json"))
            self.assertEqual(len(records), 1, result.stdout + result.stderr)
            record = json.loads(records[0].read_text())
            self.assertEqual(record["model_info"]["id"], "swiss-ai/Chonk")
            self.assertEqual(record["eval_library"]["name"], "stirrup")


if __name__ == "__main__":
    unittest.main()
