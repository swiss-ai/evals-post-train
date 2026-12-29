import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from scripts.common import checkpoint_metadata as ckpt_meta
from scripts.common import sampling
from scripts.custom.automation_bench_summary import main as summary_main, summarize_results
from scripts.results import update_wandb_automation_bench
from scripts.results.automation_bench_wandb_utils import create_model_evaluation_from_automation_bench_run


def task_row(
    name,
    score=1.0,
    passed=None,
    steps=4,
    tool_calls=5,
    input_tokens=1000,
    output_tokens=200,
    died_on_refusal=False,
    errors=None,
    empty_responses=None,
):
    if passed is None:
        passed = score == 1.0
    row = {
        "name": name,
        "score": score,
        "passed": passed,
        "steps": steps,
        "num_tool_calls": tool_calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }
    if died_on_refusal:
        row["died_on_refusal"] = True
    if errors:
        row["errors"] = list(errors)
    if empty_responses:
        row["empty_responses"] = list(empty_responses)
    return row


def results_payload(
    *tasks,
    domains=None,
    aborted_tasks=None,
    duration_seconds=42.4,
    model="test-model",
    toolset="api",
    benchmark_version="1.5.0.1",
):
    return {
        "meta": {
            "model": model,
            "toolset": toolset,
            "domains": domains or ["sales", "hr"],
            "total_tasks": len(tasks),
            "duration_seconds": duration_seconds,
            "benchmark_version": benchmark_version,
        },
        "summary": {
            "aborted_tasks": list(aborted_tasks or []),
        },
        "tasks": list(tasks),
    }


class AutomationBenchSummaryTests(unittest.TestCase):
    def test_multi_domain_summary_and_simple_exclusion(self):
        data = results_payload(
            task_row("sales.deal_review", score=1.0, passed=True, steps=6, tool_calls=8),
            task_row("sales.lead_followup", score=0.5, passed=False, steps=10, tool_calls=12),
            task_row("hr.onboarding", score=1.0, passed=True, steps=4, tool_calls=4),
            # simple is excluded from overall when scored domains exist
            task_row("simple.email_update", score=0.0, passed=False, steps=2, tool_calls=1),
            domains=["sales", "hr", "simple"],
        )
        metrics, problems = summarize_results(data)
        self.assertEqual(problems, [])
        self.assertAlmostEqual(metrics["pass_rate"], 2 / 3)
        self.assertAlmostEqual(metrics["partial_credit"], 2.5 / 3)
        self.assertEqual(metrics["n_tasks"], 3)
        self.assertEqual(metrics["n_total_tasks"], 4)
        self.assertEqual(metrics["by_domain"]["sales"]["pass_rate"], 0.5)
        self.assertEqual(metrics["by_domain"]["hr"]["pass_rate"], 1.0)
        self.assertEqual(metrics["by_domain"]["simple"]["pass_rate"], 0.0)

    def test_simple_only_run_reports_simple_as_overall(self):
        data = results_payload(
            task_row("simple.a", score=1.0),
            task_row("simple.b", score=0.5),
            domains=["simple"],
        )
        metrics, problems = summarize_results(data)
        self.assertEqual(problems, [])
        self.assertEqual(metrics["pass_rate"], 0.5)
        self.assertEqual(metrics["partial_credit"], 0.75)
        self.assertEqual(metrics["n_tasks"], 2)

    def test_aborted_and_missing_tasks_produce_problems_and_nonzero_exit(self):
        data = results_payload(
            task_row("sales.a", score=1.0),
            task_row("sales.b", score=0.0, died_on_refusal=True, errors=["timeout"]),
            domains=["sales"],
            aborted_tasks=["sales.b"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            res_path = Path(tmp, "results.json")
            out_path = Path(tmp, "summary.json")
            res_path.write_text(json.dumps(data))
            rc = summary_main([str(res_path), "--expected", "3", "--summary-out", str(out_path)])
            self.assertEqual(rc, 1)
            written = json.loads(out_path.read_text())
            self.assertEqual(written["n_aborted"], 1)
            self.assertEqual(written["n_missing"], 1)
            self.assertEqual(written["n_refusal_stopped"], 1)
            self.assertEqual(written["n_with_errors"], 1)

    def test_empty_tasks_is_rejected(self):
        metrics, problems = summarize_results(results_payload(domains=["sales"]))
        self.assertIsNone(metrics)
        self.assertEqual(problems, ["no tasks in results.json"])


class AutomationBenchWandbTests(unittest.TestCase):
    def _eval(self, data):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "results.json")
            path.write_text(json.dumps(data))
            return create_model_evaluation_from_automation_bench_run("m", path)

    def test_single_domain_becomes_one_task(self):
        data = results_payload(
            task_row("sales.a", score=1.0),
            task_row("sales.b", score=0.5),
            domains=["sales"],
            duration_seconds=125.6,
        )
        model_eval, duration, problems, primary = self._eval(data)
        flat = model_eval.get_flattened_metrics()
        self.assertEqual([t.task_name for t in model_eval.tasks], ["automation_bench_sales"])
        self.assertEqual(primary, "automation_bench_sales/pass_rate")
        self.assertEqual(duration, 126)
        self.assertEqual(problems, [])
        self.assertAlmostEqual(flat["automation_bench_sales/pass_rate"], 0.5)
        self.assertAlmostEqual(flat["automation_bench_sales/partial_credit"], 0.75)
        self.assertEqual(flat["automation_bench_sales/n_aborted"], 0)

    def test_multi_domain_produces_overall_plus_per_domain_tasks(self):
        data = results_payload(
            task_row("sales.a", score=1.0),
            task_row("hr.a", score=0.0),
            domains=["sales", "hr"],
        )
        model_eval, _, _, primary = self._eval(data)
        self.assertEqual(
            [t.task_name for t in model_eval.tasks],
            ["automation_bench", "automation_bench_hr", "automation_bench_sales"],
        )
        self.assertEqual(primary, "automation_bench/pass_rate")
        flat = model_eval.get_flattened_metrics()
        self.assertAlmostEqual(flat["automation_bench/pass_rate"], 0.5)
        self.assertAlmostEqual(flat["automation_bench_sales/pass_rate"], 1.0)
        self.assertAlmostEqual(flat["automation_bench_hr/pass_rate"], 0.0)

    def test_main_uploads_scores_checkpoint_metadata_and_opt_in_traces(self):
        for traces in (False, True):
            scores, trace = mock.Mock(), mock.Mock()
            fake = types.ModuleType("scripts.results.wandb_alignment_utils")
            fake.upload_multi_model_results = scores
            with mock.patch.dict(sys.modules, {"scripts.results.wandb_alignment_utils": fake}), \
                    mock.patch.object(update_wandb_automation_bench, "upload_trace", trace), \
                    tempfile.TemporaryDirectory() as tmp:
                res_path = Path(tmp, "results.json")
                res_path.write_text(json.dumps(results_payload(task_row("sales.a", score=1.0), domains=["sales"])))
                ckpt_meta.save(Path(tmp), {"step": 42})
                update_wandb_automation_bench.main("e", "p", "m", res_path, traces=traces)
            scores.assert_called_once()
            self.assertEqual(scores.call_args.kwargs["checkpoint_metadata"], {"step": 42})
            if traces:
                trace.assert_called_once()
            else:
                trace.assert_not_called()


class AutomationBenchIntegrationTests(unittest.TestCase):
    def test_sampling_default_is_empty_and_thinking_mode_resolves(self):
        config = sampling.read_config()
        self.assertEqual(sampling.resolve("automation_bench", config=config), {})
        self.assertEqual(
            sampling.resolve("automation_bench", config=config, reasoning_effort="high"),
            {"temperature": 0.6, "top_p": 0.95},
        )

    def test_launcher_help_and_validation(self):
        help_run = subprocess.run(
            ["bash", "scripts/custom/run_automation_bench.sh", "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--domains", help_run.stdout)
        bad = subprocess.run(
            ["bash", "scripts/custom/run_automation_bench.sh", "--model", "m", "--toolset", "bogus"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("--toolset", bad.stderr)


class PrebuiltLauncherEndToEndTests(unittest.TestCase):
    """Runs scripts/custom/run_automation_bench.sh in prebuilt mode with a stub `auto-bench`."""

    SECRET = "sk-ab-test-secret-9999"

    def _run_stub(self, *extra, payload=None, ref_line=None, extra_env=None):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d, "upstream")
            (root / ".venv/bin").mkdir(parents=True)
            data = payload if payload is not None else results_payload(
                task_row("sales.a", score=1.0),
                task_row("sales.b", score=0.5),
                domains=["sales"],
            )
            fixture = Path(d, "fixture.json")
            fixture.write_text(json.dumps(data))
            args_file = Path(d, "argv.json")
            stub = root / ".venv/bin/auto-bench"
            stub.write_text(
                f"#!{sys.executable}\n"
                "import json, shutil, sys\n"
                f"open({str(args_file)!r}, 'w').write(json.dumps(sys.argv[1:]))\n"
                "idx = sys.argv.index('--export-json')\n"
                f"shutil.copyfile({str(fixture)!r}, sys.argv[idx + 1])\n"
            )
            stub.chmod(0o755)
            ref = Path(d, "ref")
            ref.write_text(ref_line or ("1.5.0.1 " + "e" * 40 + "\n"))
            work = Path(d, "work")
            env = {
                "PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin",
                "HOME": d,
                "EVAL_PREBUILT_ENV": "1",
                "TARGET_API_KEY": self.SECRET,
                "AUTOMATIONBENCH_UPSTREAM_DIR": str(root),
                "AUTOMATIONBENCH_UPSTREAM_REF_FILE": str(ref),
            }
            if extra_env:
                env.update(extra_env)
            proc = subprocess.run(
                [
                    "bash",
                    "scripts/custom/run_automation_bench.sh",
                    "--domains",
                    "sales",
                    "--model",
                    "m",
                    "--api-base-url",
                    "http://x",
                    "--out-dir",
                    str(work),
                    "--no-wandb",
                    *extra,
                ],
                capture_output=True,
                text=True,
                timeout=60,
                env=env,
            )
            argv = json.loads(args_file.read_text()) if args_file.exists() else None
            summary = json.loads((work / "summary.json").read_text()) if (work / "summary.json").exists() else None
            launches = (
                [json.loads(p.read_text()) for p in (work / "launch_settings").glob("*.json")]
                if (work / "launch_settings").is_dir()
                else []
            )
            return proc, argv, summary, launches

    def test_prebuilt_default_sends_no_sampling_or_reasoning_overrides(self):
        proc, argv, summary, _ = self._run_stub()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("--extra-body", argv)
        self.assertNotIn("--reasoning-effort", argv)
        self.assertEqual(summary["pass_rate"], 0.5)

    def test_prebuilt_run_passes_sampling_thinking_and_never_leaks_key(self):
        proc, argv, summary, launches = self._run_stub(
            "--sampling-profile",
            "thinking",
            "--reasoning-effort",
            "high",
            "--enable-thinking",
            "--extra-body",
            '{"max_tokens": 4096}',
            "--limit",
            "2",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--base-url", argv)
        self.assertEqual(argv[argv.index("--base-url") + 1], "http://x/v1")
        self.assertEqual(argv[argv.index("--api-key-var") + 1], "TARGET_API_KEY")
        self.assertEqual(argv[argv.index("--num-examples") + 1], "2")
        self.assertEqual(argv[argv.index("--reasoning-effort") + 1], "high")
        extra_body = json.loads(argv[argv.index("--extra-body") + 1])
        self.assertEqual(extra_body["temperature"], 0.6)
        self.assertEqual(extra_body["top_p"], 0.95)
        self.assertEqual(extra_body["max_tokens"], 4096)
        self.assertEqual(
            extra_body["chat_template_kwargs"],
            {"enable_thinking": True, "reasoning_effort": "high"},
        )
        # Key must never appear in argv, logs, or saved launch settings.
        self.assertNotIn(self.SECRET, json.dumps(argv))
        self.assertNotIn(self.SECRET, proc.stdout)
        self.assertNotIn(self.SECRET, proc.stderr)
        self.assertNotIn(self.SECRET, json.dumps(launches))
        self.assertEqual(summary["pass_rate"], 0.5)
        self.assertEqual(summary["partial_credit"], 0.75)
        self.assertEqual(launches[0]["framework"], "automation_bench")

    def test_prebuilt_rejects_mismatched_git_ref(self):
        proc, argv, _, _ = self._run_stub("--git-ref", "other-tag")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIsNone(argv)
        self.assertIn("this image has AutomationBench 1.5.0.1", proc.stderr)

    def test_aborted_run_exits_nonzero(self):
        bad_data = results_payload(
            task_row("sales.a", score=0.0),
            domains=["sales"],
            aborted_tasks=["sales.a"],
        )
        proc, _, summary, _ = self._run_stub(payload=bad_data)
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(summary["n_aborted"], 1)

    def test_run_automation_bench_skips_wandb_upload_on_incomplete_run(self):
        """run_automation_bench.sh uploads to W&B only when automation_bench_summary exits 0."""
        cases = (
            (results_payload(task_row("sales.a", score=0.0), domains=["sales"], aborted_tasks=["sales.a"]), 1, False),
            (results_payload(task_row("sales.a", score=1.0), domains=["sales"]), 0, True),
        )
        for data, expected_rc, expect_upload in cases:
            with self.subTest(expected_rc=expected_rc), tempfile.TemporaryDirectory() as d:
                root = Path(d, "upstream")
                (root / ".venv/bin").mkdir(parents=True)
                fixture = Path(d, "fixture.json")
                fixture.write_text(json.dumps(data))
                stub = root / ".venv/bin/auto-bench"
                stub.write_text(
                    f"#!{sys.executable}\n"
                    "import pathlib, shutil, sys\n"
                    "out = pathlib.Path(sys.argv[sys.argv.index('--export-json') + 1])\n"
                    f"shutil.copyfile({str(fixture)!r}, out)\n"
                )
                stub.chmod(0o755)
                ref = Path(d, "ref")
                ref.write_text("1.5.0.1 " + "e" * 40 + "\n")
                shim_bin = Path(d, "bin")
                shim_bin.mkdir()
                invocations = Path(d, "wandb.log")
                py_shim = shim_bin / "python3"
                py_shim.write_text(
                    "#!/bin/bash\n"
                    "if [[ \"$*\" == *'scripts.results.update_wandb_automation_bench'* ]]; then\n"
                    f"  printf '%s\\n' \"$*\" >> '{invocations}'\n"
                    "  exit 0\n"
                    "fi\n"
                    f"exec '{sys.executable}' \"$@\"\n"
                )
                py_shim.chmod(0o755)
                work = Path(d, "work")
                env = {
                    "PATH": f"{shim_bin}:{Path(sys.executable).parent}:/usr/bin:/bin",
                    "HOME": d,
                    "EVAL_PREBUILT_ENV": "1",
                    "EVAL_SKIP_PREFLIGHT": "1",
                    "TARGET_API_KEY": self.SECRET,
                    "WANDB_API_KEY": "test-key",
                    "AUTOMATIONBENCH_UPSTREAM_DIR": str(root),
                    "AUTOMATIONBENCH_UPSTREAM_REF_FILE": str(ref),
                }
                proc = subprocess.run(
                    [
                        "bash", "scripts/custom/run_automation_bench.sh",
                        "--domains", "sales",
                        "--model", "m",
                        "--api-base-url", "http://127.0.0.1:8000/v1",
                        "--out-dir", str(work),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    env=env,
                )
                self.assertEqual(proc.returncode, expected_rc, proc.stderr)
                logged = invocations.read_text() if invocations.exists() else ""
                if expect_upload:
                    self.assertIn("scripts.results.update_wandb_automation_bench", logged)
                else:
                    self.assertNotIn("scripts.results.update_wandb_automation_bench", logged)
                    self.assertIn("Skipping W&B upload", proc.stderr)

    def test_rerun_clears_stale_telemetry_only_without_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d, "upstream")
            (root / ".venv/bin").mkdir(parents=True)
            data = results_payload(task_row("sales.a", score=1.0), domains=["sales"])
            fixture = Path(d, "fixture.json")
            fixture.write_text(json.dumps(data))
            seen_telemetry = Path(d, "seen.txt")
            seen_cwd = Path(d, "cwd.txt")
            stub = root / ".venv/bin/auto-bench"
            stub.write_text(
                f"#!{sys.executable}\n"
                "import os, pathlib, shutil, sys\n"
                "out = pathlib.Path(sys.argv[sys.argv.index('--export-json') + 1])\n"
                "t1 = out.with_suffix('.telemetry.events.jsonl')\n"
                "t2 = out.with_suffix('.telemetry.json')\n"
                f"pathlib.Path({str(seen_telemetry)!r}).write_text(f'{{t1.exists()}},{{t2.exists()}}')\n"
                f"pathlib.Path({str(seen_cwd)!r}).write_text(os.getcwd())\n"
                f"shutil.copyfile({str(fixture)!r}, out)\n"
            )
            stub.chmod(0o755)
            ref = Path(d, "ref")
            ref.write_text("1.5.0.1 " + "e" * 40 + "\n")
            env = {
                "PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin",
                "HOME": d,
                "EVAL_PREBUILT_ENV": "1",
                "TARGET_API_KEY": self.SECRET,
                "AUTOMATIONBENCH_UPSTREAM_DIR": str(root),
                "AUTOMATIONBENCH_UPSTREAM_REF_FILE": str(ref),
            }

            # Case 1: completed rerun (no .ckpt dir) -> stale telemetry removed, CWD is --out-dir.
            work_fresh = Path(d, "work_fresh")
            work_fresh.mkdir()
            (work_fresh / "results.telemetry.events.jsonl").write_text("{}\n")
            (work_fresh / "results.telemetry.json").write_text("{}\n")
            proc = subprocess.run(
                ["bash", "scripts/custom/run_automation_bench.sh", "--domains", "sales", "--model", "m",
                 "--api-base-url", "http://x", "--out-dir", str(work_fresh), "--no-wandb"],
                capture_output=True, text=True, timeout=60, env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(seen_telemetry.read_text(), "False,False")
            self.assertEqual(Path(seen_cwd.read_text()).resolve(), work_fresh.resolve())

            # Case 2: crash resume (.ckpt dir present) -> telemetry preserved for auto-bench resume.
            work_resume = Path(d, "work_resume")
            (work_resume / "results.json.ckpt").mkdir(parents=True)
            (work_resume / "results.telemetry.events.jsonl").write_text("{}\n")
            (work_resume / "results.telemetry.json").write_text("{}\n")
            proc = subprocess.run(
                ["bash", "scripts/custom/run_automation_bench.sh", "--domains", "sales", "--model", "m",
                 "--api-base-url", "http://x", "--out-dir", str(work_resume), "--no-wandb"],
                capture_output=True, text=True, timeout=60, env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(seen_telemetry.read_text(), "True,True")


if __name__ == "__main__":
    unittest.main()
