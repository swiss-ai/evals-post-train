"""Tests for shared checkpoint metadata parsing, persistence, W&B logging, launchers, and suites."""

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from scripts.common import checkpoint_metadata as ckpt_meta
from scripts.common import suites
from scripts.results import (
    update_wandb_alignment,
    update_wandb_all_models,
    update_wandb_bfcl,
    update_wandb_evalscope,
    update_wandb_harbor,
    update_wandb_inspect,
    update_wandb_tau2,
    wandb_alignment_utils,
)
from scripts.results.data_structures import Metric, ModelEvaluation, Task

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeConfig(dict):
    def __init__(self, initial=None):
        super().__init__(initial or {})
        self.update_calls = []

    def update(self, data, allow_val_change=False):
        self.update_calls.append((dict(data), allow_val_change))
        super().update(data)


class _FakeRun:
    def __init__(self, initial_config=None):
        self.config = _FakeConfig(initial_config)
        self.summary = {}
        self.logged = []

    def log(self, data):
        self.logged.append(dict(data))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class CheckpointMetadataUnitTest(unittest.TestCase):
    def test_resolve_all_fields(self):
        resolved = ckpt_meta.resolve(
            optimizer_step="12000",
            consumed_tokens="50000000000",
            flops="1.5e22",
            meta=["stage=sft", "run_id=chonk-v0.2", "expr=a=b"],
        )
        self.assertEqual(
            resolved,
            {
                "optimizer_step": 12000,
                "consumed_tokens": 50000000000,
                "flops": 1.5e22,
                "meta": {
                    "stage": "sft",
                    "run_id": "chonk-v0.2",
                    "expr": "a=b",
                },
            },
        )

    def test_zero_values_allowed(self):
        resolved = ckpt_meta.resolve(optimizer_step=0, consumed_tokens=0, flops=0.0)
        self.assertEqual(
            resolved,
            {"optimizer_step": 0, "consumed_tokens": 0, "flops": 0.0},
        )

    def test_empty_returns_empty_dict(self):
        self.assertEqual(ckpt_meta.resolve(), {})

    def test_duplicate_meta_key_last_wins(self):
        resolved = ckpt_meta.resolve(meta=["stage=pretrain", "stage=sft"])
        self.assertEqual(resolved, {"meta": {"stage": "sft"}})

    def test_invalid_numeric_fields_rejected(self):
        for bad in (-1, "-5", "1.5", 1.5, True, False, "", "abc"):
            with self.subTest(field="optimizer_step", bad=bad):
                with self.assertRaises(ValueError):
                    ckpt_meta.resolve(optimizer_step=bad)
            with self.subTest(field="consumed_tokens", bad=bad):
                with self.assertRaises(ValueError):
                    ckpt_meta.resolve(consumed_tokens=bad)
        for bad in (-0.1, "-1e10", "nan", "inf", "-inf", float("nan"), float("inf"), True, False, "", "abc"):
            with self.subTest(field="flops", bad=bad):
                with self.assertRaises(ValueError):
                    ckpt_meta.resolve(flops=bad)

    def test_invalid_meta_entries_rejected(self):
        for bad in (
            "no_equals",
            "=value",
            "bad key=value",
            "-leading-dash=1",
            "optimizer_step=10",
            "consumed_tokens=10",
            "flops=1.0",
            "meta=foo",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    ckpt_meta.resolve(meta=[bad])

    def test_save_load_merge_and_find(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Empty metadata creates no file.
            self.assertIsNone(ckpt_meta.save(tmp_path / "empty", {}))
            self.assertFalse((tmp_path / "empty").exists())

            data = ckpt_meta.resolve(
                optimizer_step=5000,
                consumed_tokens=1000000,
                flops=2.5e20,
                meta=["stage=sft", "branch=main"],
            )
            saved = ckpt_meta.save(tmp_path / "run", data)
            self.assertEqual(Path(saved), tmp_path / "run" / ckpt_meta.FILENAME)
            self.assertEqual(ckpt_meta.load(saved), data)
            self.assertEqual(ckpt_meta.find_in_dirs(tmp_path / "missing", tmp_path / "run"), data)
            self.assertEqual(ckpt_meta.find_in_dirs(tmp_path / "missing"), {})

            merged = ckpt_meta.merge(
                data,
                ckpt_meta.resolve(optimizer_step=6000, meta=["stage=rl", "seed=42"]),
            )
            self.assertEqual(
                merged,
                {
                    "optimizer_step": 6000,
                    "consumed_tokens": 1000000,
                    "flops": 2.5e20,
                    "meta": {"stage": "rl", "branch": "main", "seed": "42"},
                },
            )

    def test_validate_rejects_unknown_keys(self):
        with self.assertRaises(ValueError):
            ckpt_meta.validate({"optimizer_step": 1, "extra_field": 2})

    def test_cli_roundtrip_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            out1 = Path(tmp) / "out1"
            out2 = Path(tmp) / "out2"
            res = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.common.checkpoint_metadata",
                    "--optimizer-step",
                    "4200",
                    "--consumed-tokens",
                    "987654321",
                    "--flops",
                    "3.14e21",
                    "--meta",
                    "stage=sft",
                    "--meta",
                    "dataset=mix-v2",
                    "--format",
                    "json",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            payload = json.loads(res.stdout)
            self.assertEqual(payload["optimizer_step"], 4200)
            self.assertEqual(payload["consumed_tokens"], 987654321)
            self.assertEqual(payload["flops"], 3.14e21)
            self.assertEqual(payload["meta"], {"stage": "sft", "dataset": "mix-v2"})

            persist = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.common.checkpoint_metadata",
                    "--from-json",
                    res.stdout.strip(),
                    "--out-dir",
                    str(out1),
                    "--out-dir",
                    str(out2),
                    "--format",
                    "path",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(persist.returncode, 0, persist.stderr)
            self.assertEqual(Path(persist.stdout.strip()), out1 / ckpt_meta.FILENAME)
            self.assertEqual(json.loads((out1 / ckpt_meta.FILENAME).read_text()), payload)
            self.assertEqual(json.loads((out2 / ckpt_meta.FILENAME).read_text()), payload)

    def test_cli_invalid_exits_nonzero(self):
        res = subprocess.run(
            [sys.executable, "-m", "scripts.common.checkpoint_metadata", "--optimizer-step", "-1"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("optimizer_step", res.stderr)


class WandbMetadataUploadTest(unittest.TestCase):
    def test_apply_to_wandb_run_records_config_log_and_summary(self):
        run = _FakeRun(initial_config={"meta": {"existing": "keep"}})
        metadata = ckpt_meta.resolve(
            optimizer_step=15000,
            consumed_tokens=20000000000,
            flops=4.2e22,
            meta=["stage=dpo"],
        )
        ckpt_meta.apply_to_wandb_run(run, metadata)

        self.assertEqual(len(run.config.update_calls), 1)
        updated, allow_val_change = run.config.update_calls[0]
        self.assertTrue(allow_val_change)
        self.assertEqual(
            updated,
            {
                "optimizer_step": 15000,
                "consumed_tokens": 20000000000,
                "flops": 4.2e22,
                "meta": {"existing": "keep", "stage": "dpo"},
            },
        )
        self.assertEqual(
            run.logged,
            [{"optimizer_step": 15000, "consumed_tokens": 20000000000, "flops": 4.2e22}],
        )
        self.assertEqual(run.summary["optimizer_step"], 15000)
        self.assertEqual(run.summary["consumed_tokens"], 20000000000)
        self.assertEqual(run.summary["flops"], 4.2e22)
        self.assertNotIn("meta", run.summary)

    def test_apply_to_wandb_run_meta_only_updates_config_without_numeric_log(self):
        run = _FakeRun()
        ckpt_meta.apply_to_wandb_run(run, {"meta": {"stage": "sft"}})
        self.assertEqual(run.config["meta"], {"stage": "sft"})
        self.assertEqual(run.logged, [])
        self.assertEqual(run.summary, {})

    def test_apply_to_wandb_run_empty_is_noop(self):
        run = _FakeRun()
        ckpt_meta.apply_to_wandb_run(run, {})
        self.assertEqual(run.config.update_calls, [])
        self.assertEqual(run.logged, [])
        self.assertEqual(run.summary, {})

    def test_upload_multi_model_results_applies_checkpoint_metadata(self):
        fake_run = _FakeRun()
        model_eval = ModelEvaluation(
            model_name="chonk-iter-1000",
            tasks=[Task(task_name="gsm8k", metrics=[Metric(name="acc", score=0.75)], samples=[])],
            checkpoint_metadata={"optimizer_step": 1000, "meta": {"stage": "sft"}},
        )
        with (
            mock.patch.object(wandb_alignment_utils.wandb, "init", return_value=fake_run),
            mock.patch.object(wandb_alignment_utils.wandb, "Table", side_effect=lambda data, columns: (columns, data)),
        ):
            wandb_alignment_utils.upload_multi_model_results(
                entity="apertus",
                project="test-proj",
                model_evaluations=[model_eval],
                main_metrics=["gsm8k/acc"],
                eval_duration=60,
                checkpoint_metadata={"flops": 1.2e21, "meta": {"tag": "eval1"}},
            )
        self.assertEqual(fake_run.config["optimizer_step"], 1000)
        self.assertEqual(fake_run.config["flops"], 1.2e21)
        self.assertEqual(fake_run.config["meta"], {"stage": "sft", "tag": "eval1"})
        self.assertEqual(fake_run.summary["optimizer_step"], 1000)
        self.assertEqual(fake_run.summary["flops"], 1.2e21)
        # Numeric checkpoint metadata is logged in the same W&B step as the task metrics.
        self.assertIn({"gsm8k/acc": 0.75, "optimizer_step": 1000, "flops": 1.2e21}, fake_run.logged)

    def test_uploaders_auto_discover_and_overlay_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. lm-eval: run_root/checkpoint_metadata.json found from run_root/harness/eval_123
            lm_run = root / "lm_run"
            lm_eval_dir = lm_run / "harness" / "eval_123"
            lm_eval_dir.mkdir(parents=True)
            ckpt_meta.save(lm_run, {"optimizer_step": 500, "meta": {"stage": "sft"}})
            self.assertEqual(
                ckpt_meta.find_in_dirs(*update_wandb_alignment._search_dirs(lm_eval_dir)),
                {"optimizer_step": 500, "meta": {"stage": "sft"}},
            )
            # Eval-dir file takes precedence over run_root file
            ckpt_meta.save(lm_eval_dir, {"optimizer_step": 550})
            self.assertEqual(
                ckpt_meta.find_in_dirs(*update_wandb_alignment._search_dirs(lm_eval_dir)),
                {"optimizer_step": 550},
            )

            # 2. tau2: <workdir>/checkpoint_metadata.json found from tau2-data/simulations/<run>/results.json
            tau2_dir = root / "tau2_run"
            tau2_results = tau2_dir / "tau2-data" / "simulations" / "retail-1" / "results.json"
            tau2_results.parent.mkdir(parents=True)
            tau2_results.write_text("{}")
            ckpt_meta.save(tau2_dir, {"consumed_tokens": 99999})
            self.assertEqual(
                ckpt_meta.find_in_dirs(*update_wandb_tau2._search_dirs(tau2_results)),
                {"consumed_tokens": 99999},
            )

            # 3. inspect: parent dir of .eval log
            inspect_dir = root / "inspect_run"
            inspect_dir.mkdir()
            log_file = inspect_dir / "run.eval"
            log_file.write_text("")
            ckpt_meta.save(inspect_dir, {"flops": 2.0e20})
            self.assertEqual(
                ckpt_meta.find_in_dirs(*update_wandb_inspect._search_dirs([log_file])),
                {"flops": 2.0e20},
            )

            # 4. CLI overlay over discovered file
            parser = argparse.ArgumentParser()
            ckpt_meta.add_cli_args(parser, include_file=True)
            args = parser.parse_args(["--optimizer-step", "777", "--meta", "branch=exp"])
            resolved = ckpt_meta.from_cli_args(args, search_dirs=(lm_run,))
            self.assertEqual(
                resolved,
                {"optimizer_step": 777, "meta": {"stage": "sft", "branch": "exp"}},
            )

    def test_uploaders_pass_discovered_metadata_to_upload_multi_model_results(self):
        dummy_eval = ModelEvaluation(
            model_name="m",
            tasks=[Task(task_name="t", metrics=[Metric(name="accuracy", score=0.5), Metric(name="overall", score=0.5), Metric(name="reward", score=0.5), Metric(name="pass^1", score=0.5)], samples=[])],
        )
        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp)
            expected = {"optimizer_step": 42, "consumed_tokens": 1000, "flops": 1.0e18, "meta": {"stage": "rl"}}
            ckpt_meta.save(work_dir, expected)

            with (
                mock.patch.object(update_wandb_harbor, "create_model_evaluation_from_harbor_run", return_value=(dummy_eval, 10)),
                mock.patch.object(update_wandb_harbor, "upload_multi_model_results") as upload,
            ):
                update_wandb_harbor.main("e", "p", "m", work_dir)
                self.assertEqual(upload.call_args.kwargs["checkpoint_metadata"], expected)

            with (
                mock.patch.object(update_wandb_evalscope, "create_model_evaluation_from_evalscope_run", return_value=(dummy_eval, 10)),
                mock.patch.object(update_wandb_evalscope, "upload_multi_model_results") as upload,
            ):
                update_wandb_evalscope.main("e", "p", "m", work_dir)
                self.assertEqual(upload.call_args.kwargs["checkpoint_metadata"], expected)

            with (
                mock.patch.object(update_wandb_bfcl, "create_model_evaluation_from_bfcl_run", return_value=(dummy_eval, 10)),
                mock.patch.object(update_wandb_bfcl, "upload_multi_model_results") as upload,
            ):
                update_wandb_bfcl.main("e", "p", "m", work_dir)
                self.assertEqual(upload.call_args.kwargs["checkpoint_metadata"], expected)

            log_path = work_dir / "sample.eval"
            log_path.write_text("")
            with (
                mock.patch.object(update_wandb_inspect, "create_model_evaluation_from_inspect_logs", return_value=(dummy_eval, 10)),
                mock.patch.object(update_wandb_inspect, "upload_multi_model_results") as upload,
            ):
                update_wandb_inspect.main("e", "p", "m", [log_path])
                self.assertEqual(upload.call_args.kwargs["checkpoint_metadata"], expected)

            tau2_results = work_dir / "tau2-data" / "simulations" / "s1" / "results.json"
            tau2_results.parent.mkdir(parents=True)
            tau2_results.write_text("{}")
            with (
                mock.patch.object(update_wandb_tau2, "create_model_evaluation_from_tau2_run", return_value=(dummy_eval, 10, [])),
                mock.patch.object(wandb_alignment_utils, "upload_multi_model_results") as upload,
            ):
                update_wandb_tau2.main("e", "p", "m", tau2_results)
                self.assertEqual(upload.call_args.kwargs["checkpoint_metadata"], expected)

            with (
                mock.patch.object(update_wandb_alignment, "create_model_evaluation_from_results", return_value=dummy_eval),
                mock.patch.object(update_wandb_alignment, "upload_multi_model_results") as upload,
            ):
                update_wandb_alignment.main("e", "p", "m", ["t/accuracy"], work_dir, 10)
                self.assertEqual(upload.call_args.kwargs["checkpoint_metadata"], expected)

    def test_scan_all_models_attaches_checkpoint_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs_root = Path(tmp)
            model_dir = logs_root / "my-model"
            eval_dir = model_dir / "harness" / "eval_20260101_000000_1"
            eval_dir.mkdir(parents=True)
            (eval_dir / "results_2026-01-01T00-00-00.json").write_text(
                json.dumps({"results": {"gsm8k": {"acc,none": 0.8}}})
            )
            ckpt_meta.save(model_dir, {"optimizer_step": 2500, "meta": {"stage": "sft"}})

            evals = update_wandb_all_models.scan_all_models(logs_root)
            self.assertEqual(len(evals), 1)
            self.assertEqual(evals[0].checkpoint_metadata, {"optimizer_step": 2500, "meta": {"stage": "sft"}})


class LaunchersCheckpointMetadataTest(unittest.TestCase):
    ENDPOINT = ["--api-base-url", "http://127.0.0.1:1/v1"]
    PREFLIGHT_RUNNERS = {
        "scripts/custom/run_bfcl.sh": ["--version", "v4", "--model", "m", *ENDPOINT, "--no-wandb"],
        "scripts/custom/run_tau2_bench.sh": ["--domain", "airline", "--model", "m", *ENDPOINT],
        "scripts/inspect_ai/run_inspect_eval.sh": ["--task", "gsm8k", "--model", "m", *ENDPOINT, "--no-wandb"],
        "scripts/harbor/run_harbor_eval.sh": ["--benchmark", "swe_bench", "--model", "m", *ENDPOINT, "--no-wandb"],
        "scripts/evalscope/run_evalscope_eval.sh": ["--benchmark", "live_code_bench", "--model", "m", *ENDPOINT, "--no-wandb"],
        "scripts/lm_eval_harness/launch_evaluations.sh": [
            "single", "--task", "gsm8k", "--model", "m", "--api-model-name", "m", *ENDPOINT, "--no-wandb",
        ],
        "scripts/lmms_eval/run_lmms_eval.sh": ["--task", "mmstar", "--model", "m", *ENDPOINT],
    }

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        shutil.copytree(REPO_ROOT / "scripts", cls.root / "scripts", ignore=shutil.ignore_patterns("secrets.env", "__pycache__"))
        shutil.copytree(REPO_ROOT / "configs", cls.root / "configs")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _run_preflight(self, runner, *extra):
        env = {
            "PATH": os.environ["PATH"],
            "HOME": str(self.root),
            "EVAL_PREFLIGHT": "1",
            "LMMS_EVAL_PYTHON": sys.executable,
            "HF_TOKEN": "dummy",
        }
        return subprocess.run(
            ["bash", str(self.root / runner), *self.PREFLIGHT_RUNNERS[runner], *extra],
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
        )

    def test_all_launchers_accept_valid_checkpoint_metadata_in_preflight(self):
        meta_flags = [
            "--optimizer-step", "12000",
            "--consumed-tokens", "50000000000",
            "--flops", "1.5e22",
            "--meta", "stage=sft",
            "--meta", "run=apertus2",
        ]
        for runner in self.PREFLIGHT_RUNNERS:
            with self.subTest(runner=runner):
                out_dir = self.root / "preflight_out" / Path(runner).stem
                extra = meta_flags if "launch_evaluations" in runner else ["--out-dir", str(out_dir), *meta_flags]
                res = self._run_preflight(runner, *extra)
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                self.assertIn(f"preflight ok: {Path(runner).name}", res.stdout)
                # Preflight must not write checkpoint_metadata.json.
                self.assertFalse((out_dir / ckpt_meta.FILENAME).exists())

    def test_all_launchers_reject_invalid_checkpoint_metadata_in_preflight(self):
        for runner in self.PREFLIGHT_RUNNERS:
            for bad_args in (
                ["--optimizer-step", "-10"],
                ["--consumed-tokens", "not-an-int"],
                ["--flops", "nan"],
                ["--meta", "missing_equals"],
                ["--meta", "optimizer_step=1"],
            ):
                with self.subTest(runner=runner, bad_args=bad_args):
                    res = self._run_preflight(runner, *bad_args)
                    self.assertNotEqual(res.returncode, 0, res.stdout + res.stderr)
                    self.assertNotIn("preflight ok", res.stdout)

    def test_gdpval_rejects_invalid_checkpoint_metadata(self):
        res = subprocess.run(
            [
                "bash",
                str(self.root / "scripts/aaii/run_gdpval.sh"),
                "--model", "m",
                "--sandbox-backend", "local",
                "--optimizer-step", "-1",
            ],
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("optimizer_step", res.stderr)

    def test_lm_eval_orchestrator_persists_checkpoint_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            artifacts_dir = tmp_path / "artifacts"
            fake_bin = tmp_path / "bin"
            fake_bin.mkdir()
            sbatch = fake_bin / "sbatch"
            sbatch.write_text("#!/bin/bash\necho 99999\n")
            sbatch.chmod(0o755)
            # Copy requirements/lm-eval-harness.txt so _eval_pinned_harness_commit works.
            req_dir = self.root / "requirements"
            req_dir.mkdir(exist_ok=True)
            shutil.copy(REPO_ROOT / "requirements/lm-eval-harness.txt", req_dir / "lm-eval-harness.txt")
            shutil.copy(REPO_ROOT / "requirements/lm-eval-runtime.lock", req_dir / "lm-eval-runtime.lock")

            env = {
                **os.environ,
                "PATH": f"{fake_bin}:{os.environ['PATH']}",
                "ARTIFACTS_DIR": str(artifacts_dir),
                "MODEL_SERVE_ID": "test-ckpt",
                "WANDB_ENTITY": "apertus",
                "WANDB_PROJECT": "test-proj",
                "TASKS": "gsm8k",
                "API_BASE_URL": "http://127.0.0.1:8000/v1",
                "API_MODEL_NAME": "test-ckpt",
                "EVAL_FAILURE_POLICY": "fail-fast",
                "SBATCH_SCRIPT": "scripts/lm_eval_harness/run_lm_eval.sbatch",
                "CHECKPOINT_METADATA_JSON": json.dumps(
                    {"optimizer_step": 8000, "consumed_tokens": 123456, "flops": 5e20, "meta": {"stage": "sft"}}
                ),
            }
            script = (
                "set -euo pipefail\n"
                "LAUNCH_ARGV=(single --task gsm8k --model test-ckpt --optimizer-step 8000)\n"
                "source scripts/lm_eval_harness/evaluation_orchestrator.sh\n"
                "submit_evaluation test-ckpt test-ckpt\n"
                "echo FILE=$CHECKPOINT_METADATA_FILE\n"
            )
            res = subprocess.run(
                ["bash", "-c", script],
                cwd=self.root,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            meta_file = artifacts_dir / "test-ckpt" / "results" / "lm_eval" / "apertus" / "test-proj" / "test-ckpt" / ckpt_meta.FILENAME
            self.assertTrue(meta_file.is_file(), f"Expected {meta_file}; output:\n{res.stdout}\n{res.stderr}")
            self.assertEqual(
                json.loads(meta_file.read_text()),
                {"optimizer_step": 8000, "consumed_tokens": 123456, "flops": 5e20, "meta": {"stage": "sft"}},
            )

    def test_harbor_evalscope_bfcl_persist_metadata_and_pass_to_wandb_uploader(self):
        cases = [
            (
                "harbor",
                "scripts/harbor/run_harbor_eval.sh",
                "HARBOR_VENV",
                ["--benchmark", "swe_bench", "--model", "m", *self.ENDPOINT],
                "scripts.results.update_wandb_harbor",
            ),
            (
                "evalscope",
                "scripts/evalscope/run_evalscope_eval.sh",
                "EVALSCOPE_VENV",
                ["--benchmark", "live_code_bench", "--model", "m", *self.ENDPOINT],
                "scripts.results.update_wandb_evalscope",
            ),
            (
                "bfcl",
                "scripts/custom/run_bfcl.sh",
                "BFCL_VENV",
                ["--version", "v4", "--model", "m", *self.ENDPOINT],
                "scripts.results.update_wandb_bfcl",
            ),
        ]
        for label, script, venv_var, base_args, uploader_mod in cases:
            with self.subTest(launcher=label), tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                out_dir = tmp_path / "out"
                fake_venv = tmp_path / "venv"
                (fake_venv / "bin").mkdir(parents=True)
                invocations = tmp_path / "invocations.log"
                fake_py = fake_venv / "bin" / "python"
                fake_py.write_text(
                    "#!/bin/bash\n"
                    f"printf '%s\\n' \"$*\" >> '{invocations}'\n"
                    f"mkdir -p '{out_dir}'\n"
                    f"printf '{{}}' > '{out_dir}/summary.json'\n"
                    "exit 0\n"
                )
                fake_py.chmod(0o755)
                env = {
                    **os.environ,
                    "HOME": str(tmp_path),
                    "EVAL_PREBUILT_ENV": "1",
                    venv_var: str(fake_venv),
                    "WANDB_API_KEY": "fake-key",
                }
                res = subprocess.run(
                    [
                        "bash",
                        str(self.root / script),
                        *base_args,
                        "--out-dir", str(out_dir),
                        "--optimizer-step", "3200",
                        "--consumed-tokens", "9000000",
                        "--flops", "2.5e21",
                        "--meta", "stage=sft",
                    ],
                    cwd=self.root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                meta_file = out_dir / ckpt_meta.FILENAME
                self.assertTrue(meta_file.is_file())
                self.assertEqual(
                    json.loads(meta_file.read_text()),
                    {"optimizer_step": 3200, "consumed_tokens": 9000000, "flops": 2.5e21, "meta": {"stage": "sft"}},
                )
                calls = invocations.read_text().splitlines()
                upload_calls = [c for c in calls if uploader_mod in c]
                self.assertEqual(len(upload_calls), 1, calls)
                self.assertIn(f"--checkpoint-metadata {meta_file}", upload_calls[0])


class SuitesCheckpointMetadataTest(unittest.TestCase):
    def test_suites_commands_forwards_checkpoint_metadata_to_all_frameworks(self):
        suite = {
            "name": "meta-test",
            "title": "Meta test",
            "description": "Test forwarding checkpoint metadata",
            "benchmarks": [
                {"label": "LM", "task": "gsm8k", "framework": "lm_eval", "repeats": {"n": 1, "via": "task"}, "metric": {"label": "acc", "key": None}},
                {"label": "Inspect", "task": "gpqa", "framework": "inspect", "repeats": {"n": 2, "via": "flag"}, "metric": {"label": "mean@2", "key": None}},
                {"label": "Harbor", "task": "swe_bench", "framework": "harbor", "repeats": {"n": 1, "via": "task"}, "metric": {"label": "reward", "key": None}},
                {"label": "EvalScope", "task": "live_code_bench", "framework": "evalscope", "repeats": {"n": 1, "via": "task"}, "metric": {"label": "acc", "key": None}},
                {"label": "BFCL", "task": "bfcl_v4", "framework": "bfcl", "repeats": {"n": 1, "via": "task"}, "metric": {"label": "overall", "key": None}},
                {"label": "Tau2", "task": "retail", "framework": "tau2", "repeats": {"n": 1, "via": "task"}, "metric": {"label": "pass^1", "key": None}},
                {"label": "LMMS", "task": "mmstar", "framework": "lmms_eval", "repeats": {"n": 1, "via": "task"}, "metric": {"label": "acc", "key": None}},
            ],
            "setups": {
                "m": {
                    "sampling": "thinking",
                    "flags": {fw: [] for fw in ("lm_eval", "inspect", "harbor", "evalscope", "bfcl", "tau2", "lmms_eval")},
                }
            },
        }
        metadata = {"optimizer_step": 1000, "consumed_tokens": 50000, "flops": 1.2e20, "meta": {"stage": "sft"}}
        with tempfile.TemporaryDirectory() as tmp:
            rows = suites.commands(
                suite,
                {"m": "served-m"},
                api_base_url="http://127.0.0.1:8000/v1",
                artifacts_dir=tmp,
                checkpoint_metadata=metadata,
            )
        self.assertEqual(len(rows), 7)
        for row in rows:
            argv = row["argv"]
            self.assertIn("--optimizer-step", argv, row["framework"])
            self.assertEqual(argv[argv.index("--optimizer-step") + 1], "1000")
            self.assertEqual(argv[argv.index("--consumed-tokens") + 1], "50000")
            self.assertEqual(argv[argv.index("--flops") + 1], str(1.2e20))
            self.assertEqual(argv[argv.index("--meta") + 1], "stage=sft")
            # For Inspect with repeats, metadata flags must come BEFORE "--".
            if "--" in argv:
                self.assertLess(argv.index("--meta"), argv.index("--"))

    def test_suites_cli_run_and_serve_only_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = suites.main([
                    "run", "multimodal/smoke",
                    "--model", "apertus-1.5-8b=apertus-1.5-8b",
                    "--api-base-url", "http://127.0.0.1:8000/v1",
                    "--artifacts-dir", tmp,
                    "--optimizer-step", "2000",
                    "--meta", "stage=pretrain",
                ])
            self.assertEqual(code, 0)
            self.assertIn("--optimizer-step 2000", buf.getvalue())
            self.assertIn("--meta stage=pretrain", buf.getvalue())

            # --serve-only must reject checkpoint metadata row options.
            code = suites.main([
                "serve", "multimodal/smoke",
                "--setup", "apertus-1.5-8b",
                "--serve-only",
                "--optimizer-step", "2000",
            ])
            self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
