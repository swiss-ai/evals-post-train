"""Tests for shared token-usage extraction, per-framework summaries, W&B adapters, and EEE export."""

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from scripts.custom.automation_bench_summary import summarize_results as summarize_ab
from scripts.custom.bfcl import token_usage as bfcl_token_usage
from scripts.custom.tau2_summary import summarize_results as summarize_tau2
from scripts.evalscope.run import collect_token_usage as evalscope_token_usage
from scripts.harbor.run import summarize_job as harbor_summarize_job
from scripts.lmms_eval.check_run import check as lmms_check
from scripts.results.automation_bench_wandb_utils import create_model_evaluation_from_automation_bench_run
from scripts.results.bfcl_wandb_utils import create_model_evaluation_from_bfcl_run
from scripts.results.eval_export.exporter import validate_export
from scripts.results.eval_export.launch_export import export_launches
from scripts.results.evalscope_wandb_utils import create_model_evaluation_from_evalscope_run
from scripts.results.harbor_wandb_utils import create_model_evaluation_from_harbor_run
from scripts.results.lmms_eval_wandb_utils import create_model_evaluation_from_lmms_eval_run
from scripts.results.tau2_wandb_utils import create_model_evaluation_from_tau2_run
from scripts.results.token_usage import (
    bfcl_entry_usage,
    canonical_token_usage,
    evalscope_sample_usage,
    harbor_trial_usage,
    inspect_log_usage,
    lmms_sample_usage,
    stirrup_run_usage,
    summarize_token_usage,
    tau2_simulation_usage,
    usage_from_mapping,
)
from tests.test_eee_launch_export import (
    bfcl_summary,
    evalscope_summary,
    harbor_summary,
    launch,
    lmms_summary,
    tau2_results,
    write,
)


class TokenUsageUnitTest(unittest.TestCase):
    def test_usage_from_mapping_openai_and_silent_zero_guard(self):
        parsed = usage_from_mapping(
            {
                "prompt_tokens": 100,
                "completion_tokens": 40,
                "total_tokens": 140,
                "completion_tokens_details": {"reasoning_tokens": 30},
            },
            reasoning_text="some reasoning",
        )
        self.assertEqual(
            parsed,
            {"input_tokens": 100.0, "output_tokens": 40.0, "total_tokens": 140.0, "thinking_tokens": 30.0},
        )
        # vLLM silent-0 guard drops reasoning_tokens=0 when reasoning text is non-empty.
        silent = usage_from_mapping(
            {
                "prompt_tokens": 100,
                "completion_tokens": 40,
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
            reasoning_text="actual thought",
        )
        self.assertNotIn("thinking_tokens", silent)
        self.assertEqual(silent["total_tokens"], 140.0)

    def test_inspect_log_usage_filters_out_judge_model(self):
        eval_log = SimpleNamespace(
            eval=SimpleNamespace(model="openai/swiss-ai/Apertus-2"),
            results=SimpleNamespace(completed_samples=2, total_samples=2),
            samples=[
                SimpleNamespace(
                    output=SimpleNamespace(message=SimpleNamespace(content=[])),
                    model_usage={
                        "openai/swiss-ai/Apertus-2": SimpleNamespace(
                            input_tokens=100, output_tokens=60, total_tokens=160, reasoning_tokens=40
                        ),
                        "openai/gpt-5.6-luna": SimpleNamespace(
                            input_tokens=5000, output_tokens=500, total_tokens=5500, reasoning_tokens=400
                        ),
                    },
                ),
                SimpleNamespace(
                    output=SimpleNamespace(message=SimpleNamespace(content=[])),
                    model_usage={
                        "openai/swiss-ai/Apertus-2": SimpleNamespace(
                            input_tokens=200, output_tokens=100, total_tokens=300, reasoning_tokens=80
                        ),
                        "openai/gpt-5.6-luna": SimpleNamespace(
                            input_tokens=5000, output_tokens=500, total_tokens=5500, reasoning_tokens=400
                        ),
                    },
                ),
            ],
            stats=None,
        )
        self.assertEqual(
            inspect_log_usage(eval_log),
            {
                "input_tokens": 150.0,
                "thinking_length_tokens": 60.0,
                "response_length_tokens": 80.0,
                "total_tokens": 230.0,
            },
        )
        # Never attribute an unrelated judge's usage when target model had no entries.
        judge_only = SimpleNamespace(
            eval=SimpleNamespace(model="openai/swiss-ai/Apertus-2"),
            results=SimpleNamespace(completed_samples=1, total_samples=1),
            samples=None,
            stats=SimpleNamespace(
                model_usage={
                    "openai/gpt-5.6-luna": SimpleNamespace(
                        input_tokens=5000, output_tokens=500, total_tokens=5500, reasoning_tokens=400
                    )
                }
            ),
        )
        self.assertEqual(inspect_log_usage(judge_only), {})
        # Multi-turn sample where reasoning occurred on an earlier turn drops bogus 0.
        mt_log = SimpleNamespace(
            eval=SimpleNamespace(model="m"),
            results=SimpleNamespace(completed_samples=1, total_samples=1),
            samples=[
                SimpleNamespace(
                    messages=[
                        SimpleNamespace(role="assistant", content=[SimpleNamespace(type="reasoning", reasoning="early thought")]),
                        SimpleNamespace(role="assistant", content="final"),
                    ],
                    output=SimpleNamespace(message=SimpleNamespace(content="final")),
                    model_usage={"m": SimpleNamespace(input_tokens=50, output_tokens=20, total_tokens=70, reasoning_tokens=0)},
                )
            ],
            stats=None,
        )
        self.assertEqual(
            inspect_log_usage(mt_log),
            {"input_tokens": 50.0, "response_length_tokens": 20.0, "total_tokens": 70.0},
        )

    def test_inspect_log_usage_header_only(self):
        eval_log = SimpleNamespace(
            eval=SimpleNamespace(model="swiss-ai/Apertus-2"),
            results=SimpleNamespace(completed_samples=4, total_samples=4),
            samples=None,
            stats=SimpleNamespace(
                model_usage={
                    "swiss-ai/Apertus-2": SimpleNamespace(
                        input_tokens=400, output_tokens=200, total_tokens=600, reasoning_tokens=120
                    ),
                    "openai/judge": SimpleNamespace(
                        input_tokens=9999, output_tokens=999, total_tokens=10998, reasoning_tokens=0
                    ),
                }
            ),
        )
        self.assertEqual(
            inspect_log_usage(eval_log),
            {
                "input_tokens": 100.0,
                "thinking_length_tokens": 30.0,
                "response_length_tokens": 50.0,
                "total_tokens": 150.0,
            },
        )

    def test_harbor_trial_and_summarize_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            t1 = job / "task1__a"
            write(
                t1 / "result.json",
                {
                    "task_name": "task1",
                    "trial_name": "task1__a",
                    "verifier_result": {"rewards": {"reward": 1.0}},
                    "agent_result": {"n_input_tokens": 1000, "n_output_tokens": 200},
                },
            )
            write(
                t1 / "agent" / "trajectory.json",
                {"steps": [{"metrics": {"extra": {"reasoning_tokens": 90}}}, {"metrics": {"extra": {"reasoning_tokens": 60}}}]},
            )
            t2 = job / "task2__a"
            write(
                t2 / "result.json",
                {
                    "task_name": "task2",
                    "trial_name": "task2__a",
                    "verifier_result": {"rewards": {"reward": 0.0}},
                    "agent_result": {"n_input_tokens": 2000, "n_output_tokens": 400},
                },
            )
            summary = harbor_summarize_job(job)
            self.assertEqual(
                summary["token_usage"],
                {
                    "input_tokens": 1500.0,
                    "thinking_length_tokens": 150.0,
                    "response_length_tokens": 300.0,
                    "total_tokens": 1800.0,
                },
            )
            self.assertEqual(harbor_trial_usage(json.loads((t1 / "result.json").read_text()), t1)["thinking_tokens"], 150.0)
            # Partial missing reasoning_tokens on a step with reasoning_content must omit thinking_tokens.
            t3 = job / "task3__a"
            write(
                t3 / "agent" / "trajectory.json",
                {
                    "steps": [
                        {"reasoning_content": "a", "metrics": {"reasoning_tokens": 50}},
                        {"reasoning_content": "b", "metrics": {}},
                    ]
                },
            )
            self.assertNotIn("thinking_tokens", harbor_trial_usage({"agent_result": {"n_input_tokens": 100, "n_output_tokens": 80}}, t3))
            # Same guard when final_metrics.reasoning_tokens only summed the partial step counts.
            t4 = job / "task4__a"
            write(
                t4 / "agent" / "trajectory.json",
                {
                    "final_metrics": {"reasoning_tokens": 50},
                    "steps": [
                        {"reasoning_content": "a", "metrics": {"reasoning_tokens": 50}},
                        {"reasoning_content": "b", "metrics": {}},
                    ],
                },
            )
            self.assertNotIn("thinking_tokens", harbor_trial_usage({"agent_result": {"n_input_tokens": 100, "n_output_tokens": 80}}, t4))
            # Trajectory-level-only final_metrics.reasoning_tokens (no per-step reasoning_tokens at all) is trusted.
            t5 = job / "task5__a"
            write(
                t5 / "agent" / "trajectory.json",
                {
                    "final_metrics": {"reasoning_tokens": 120},
                    "steps": [
                        {"reasoning_content": "a", "metrics": {}},
                        {"reasoning_content": "b", "metrics": {}},
                    ],
                },
            )
            self.assertEqual(
                harbor_trial_usage({"agent_result": {"n_input_tokens": 100, "n_output_tokens": 80}}, t5)["thinking_tokens"],
                120.0,
            )

            work = Path(tmp) / "work"
            write(work / "summary.json", {"benchmarks": {"tb": summary}})
            (work / "jobs" / "tb").mkdir(parents=True)
            evaluation, _ = create_model_evaluation_from_harbor_run("m", work)
            by_name = {m.name: m.score for m in evaluation.tasks[0].metrics}
            self.assertEqual(by_name["input_tokens"], 1500.0)
            self.assertEqual(by_name["thinking_length_tokens"], 150.0)
            self.assertEqual(by_name["response_length_tokens"], 300.0)
            self.assertEqual(by_name["total_tokens"], 1800.0)

    def test_bfcl_single_and_multiturn_token_usage(self):
        self.assertEqual(
            bfcl_entry_usage({"input_token_count": [[10, 20], [30]], "output_token_count": [[5, 5], [10]]}),
            {"input_tokens": 60.0, "output_tokens": 20.0, "total_tokens": 80.0},
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            res_file = root / "result" / "reg" / "BFCL_v3_simple_result.json"
            res_file.parent.mkdir(parents=True)
            res_file.write_text(
                json.dumps({"id": "0", "input_token_count": 100, "output_token_count": 20}) + "\n"
                + json.dumps({"id": "1", "input_token_count": [50, 50], "output_token_count": [10, 30]}) + "\n"
            )
            usage = bfcl_token_usage(root / "result", "reg")
            self.assertEqual(
                usage, {"input_tokens": 100.0, "response_length_tokens": 30.0, "total_tokens": 130.0}
            )

            summary = bfcl_summary("v3", token_usage=usage)
            write(root / "summary.json", summary)
            evaluation, _ = create_model_evaluation_from_bfcl_run("m", root)
            by_name = {m.name: m.score for m in evaluation.tasks[0].metrics}
            self.assertEqual(by_name["input_tokens"], 100.0)
            self.assertEqual(by_name["response_length_tokens"], 30.0)
            self.assertEqual(by_name["total_tokens"], 130.0)

    def test_evalscope_token_usage_summary_and_wandb(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rev = root / "reviews" / "m" / "swe_bench_verified_agentic_default.jsonl"
            rev.parent.mkdir(parents=True)
            rev.write_text(
                json.dumps({
                    "sample_score": {"sample_id": "1", "score": {"value": {"acc": 1.0}}},
                    "agent_trace": {"total_usage": {"input_tokens": 500, "output_tokens": 100, "reasoning_tokens": 70}},
                }) + "\n"
            )
            reports = [{"dataset_name": "swe_bench_verified_agentic", "model_name": "m",
                        "metrics": [{"identity": {"name": "accuracy"}, "score": 1.0, "num": 1}]}]
            usage = evalscope_token_usage(str(root), reports)
            self.assertEqual(
                usage["swe_bench_verified_agentic"],
                {
                    "input_tokens": 500.0,
                    "thinking_length_tokens": 70.0,
                    "response_length_tokens": 100.0,
                    "total_tokens": 600.0,
                },
            )
            write(root / "summary.json", evalscope_summary(token_usage=usage))
            evaluation, _ = create_model_evaluation_from_evalscope_run("m", root)
            by_name = {m.name: m.score for m in evaluation.tasks[0].metrics}
            self.assertEqual(by_name["input_tokens"], 500.0)
            self.assertEqual(by_name["thinking_length_tokens"], 70.0)
            self.assertEqual(by_name["response_length_tokens"], 100.0)
            self.assertEqual(by_name["total_tokens"], 600.0)

            # Non-agentic EvalScope tasks store model_output.usage under predictions/ instead of reviews/.
            pred = root / "predictions" / "m" / "live_code_bench_default.jsonl"
            pred.parent.mkdir(parents=True)
            pred.write_text(
                json.dumps({
                    "index": 0,
                    "model_output": {"usage": {"prompt_tokens": 200, "completion_tokens": 80, "reasoning_tokens": 50}},
                }) + "\n"
            )
            lcb_reports = [{"dataset_name": "live_code_bench", "model_name": "m", "metrics": []}]
            lcb_usage = evalscope_token_usage(str(root), lcb_reports)
            self.assertEqual(
                lcb_usage["live_code_bench"],
                {
                    "input_tokens": 200.0,
                    "thinking_length_tokens": 50.0,
                    "response_length_tokens": 80.0,
                    "total_tokens": 280.0,
                },
            )

    def test_tau2_assistant_only_token_usage(self):
        sim = {
            "task_id": "0",
            "reward_info": {"reward": 1.0},
            "messages": [
                {"role": "user", "usage": {"prompt_tokens": 9999, "completion_tokens": 999}},
                {"role": "assistant", "usage": {"prompt_tokens": 100, "completion_tokens": 40, "completion_tokens_details": {"reasoning_tokens": 25}}},
                {"role": "assistant", "usage": {"prompt_tokens": 200, "completion_tokens": 60, "completion_tokens_details": {"reasoning_tokens": 35}}},
            ],
        }
        self.assertEqual(
            tau2_simulation_usage(sim),
            {"input_tokens": 300.0, "output_tokens": 100.0, "total_tokens": 400.0, "thinking_tokens": 60.0},
        )
        data = {
            "info": {"num_trials": 1, "environment_info": {"domain_name": "airline"}},
            "tasks": [{"id": "0"}],
            "simulations": [sim],
        }
        summary, problems = summarize_tau2(data, 1)
        self.assertEqual(problems, [])
        self.assertEqual(
            summary["token_usage"],
            {
                "input_tokens": 300.0,
                "thinking_length_tokens": 60.0,
                "response_length_tokens": 100.0,
                "total_tokens": 400.0,
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results.json"
            p.write_text(json.dumps(data))
            evaluation, _, _ = create_model_evaluation_from_tau2_run("m", p, 1)
            by_name = {m.name: m.score for m in evaluation.tasks[0].metrics}
            self.assertEqual(by_name["input_tokens"], 300.0)
            self.assertEqual(by_name["thinking_length_tokens"], 60.0)
            self.assertEqual(by_name["response_length_tokens"], 100.0)
            self.assertEqual(by_name["total_tokens"], 400.0)

    def test_automation_bench_and_lmms_eval_and_stirrup(self):
        ab_data = {
            "meta": {"domains": ["sales"], "duration_seconds": 10},
            "tasks": [
                {"name": "sales.a", "passed": True, "score": 1.0, "input_tokens": 400, "output_tokens": 100},
                {"name": "sales.b", "passed": False, "score": 0.0, "input_tokens": 600, "output_tokens": 200},
            ],
        }
        summary, problems = summarize_ab(ab_data)
        self.assertEqual(problems, [])
        self.assertEqual(
            summary["token_usage"],
            {"input_tokens": 500.0, "response_length_tokens": 150.0, "total_tokens": 650.0},
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results.json"
            p.write_text(json.dumps(ab_data))
            evaluation, _, _, _ = create_model_evaluation_from_automation_bench_run("m", p)
            by_name = {m.name: m.score for m in evaluation.tasks[0].metrics}
            self.assertEqual(by_name["input_tokens"], 500.0)
            self.assertEqual(by_name["response_length_tokens"], 150.0)
            self.assertEqual(by_name["total_tokens"], 650.0)

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            write(run_dir / "x_results.json", {"results": {"mmstar": {"average,none": 0.6}}, "n-samples": {"mmstar": {"effective": 2}}, "total_evaluation_time_seconds": "5"})
            (run_dir / "x_samples_mmstar.jsonl").write_text(
                json.dumps({"doc_id": 0, "token_counts": [{"input_tokens": 80, "output_tokens": 20}]}) + "\n"
                + json.dumps({"doc_id": 1, "token_counts": [{"input_tokens": 120, "output_tokens": 40}]}) + "\n"
            )
            checked = lmms_check(run_dir, "mmstar", max_new_tokens=100)
            self.assertEqual(
                checked["token_usage"],
                {"input_tokens": 100.0, "response_length_tokens": 30.0, "total_tokens": 130.0},
            )
            write(run_dir / "summary.json", checked)
            evaluation, _ = create_model_evaluation_from_lmms_eval_run("m", run_dir)
            by_name = {m.name: m.score for m in evaluation.tasks[0].metrics}
            self.assertEqual(by_name["input_tokens"], 100.0)
            self.assertEqual(by_name["response_length_tokens"], 30.0)
            self.assertEqual(by_name["total_tokens"], 130.0)

        stirrup_meta = SimpleNamespace(
            token_usage=SimpleNamespace(input_tokens=1000, answer_tokens=150, reasoning_tokens=250)
        )
        self.assertEqual(
            stirrup_run_usage((None, [], stirrup_meta)),
            {"input_tokens": 1000.0, "output_tokens": 400.0, "total_tokens": 1400.0, "thinking_tokens": 250.0},
        )
        zero_out = SimpleNamespace(token_usage=SimpleNamespace(input_tokens=0, output_tokens=0))
        self.assertEqual(
            stirrup_run_usage((None, [], zero_out)),
            {"input_tokens": 0.0, "output_tokens": 0.0, "total_tokens": 0.0},
        )
        self.assertEqual(
            summarize_token_usage([evalscope_sample_usage({}), lmms_sample_usage({})]),
            {},
        )

    def test_eee_export_includes_unbounded_token_metrics_across_frameworks(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            results = run_dir / "results"
            toks = {
                "input_tokens": 1290.0,
                "thinking_length_tokens": 420.5,
                "response_length_tokens": 510.0,
                "total_tokens": 1800.0,
            }

            lm_eval = results / "lm_eval/apertus/p/model"
            launch(lm_eval, "lm_eval", "ifbench_think", "single", "--task", "ifbench_think")
            write(
                lm_eval / "harness/a/results_2026-12-01T00-00-00.json",
                {"results": {"ifbench_think": {"acc,none": 0.5, **{f"{k},none": v for k, v in toks.items()}}}, "config": {"limit": None}},
            )

            harbor = results / "harbor/swe_bench_openhands"
            launch(harbor, "harbor", "swe_bench_openhands")
            write(harbor / "summary.json", harbor_summary(token_usage=toks))

            bfcl = results / "bfcl/v3"
            launch(bfcl, "bfcl", "bfcl_v3")
            write(bfcl / "summary.json", bfcl_summary("v3", token_usage={"input_tokens": 200.0, "response_length_tokens": 50.0, "total_tokens": 250.0}))

            evalscope = results / "evalscope/swe_bench"
            launch(evalscope, "evalscope", "swe_bench")
            write(evalscope / "summary.json", evalscope_summary(token_usage={"swe_bench_verified_agentic": toks}))

            lmms = results / "lmms_eval/mmstar"
            launch(lmms, "lmms_eval", "mmstar")
            lmms_sum = lmms_summary("mmstar")
            lmms_sum["token_usage"] = {"input_tokens": 220.0, "response_length_tokens": 80.0, "total_tokens": 300.0}
            write(lmms / "20261201-1/summary.json", lmms_sum)

            out_dir, exported, left_out = export_launches(run_dir, "swiss-ai/Chonk")
            self.assertEqual(left_out, {})
            self.assertEqual(len(exported), 5)
            self.assertEqual(validate_export(out_dir), [])
            # Verify unbounded token metrics are present with metric_unit == "tokens" and max_score == "Infinity".
            for record_path in sorted(out_dir.glob("**/eee/data/**/*.json")):
                record = json.loads(record_path.read_text())
                by_id = {r["metric_config"]["metric_id"]: r for r in record["evaluation_results"]}
                self.assertIn("response_length_tokens", by_id)
                self.assertEqual(by_id["response_length_tokens"]["metric_config"]["metric_unit"], "tokens")
                self.assertEqual(by_id["response_length_tokens"]["metric_config"]["max_score"], "Infinity")
                self.assertGreater(by_id["response_length_tokens"]["score_details"]["score"], 1.0)

    def test_eee_export_migrates_legacy_avg_token_usage_keys(self):
        self.assertEqual(
            canonical_token_usage(
                {"avg_thinking_tokens": 40.0, "avg_output_tokens": 100.0, "avg_total_tokens": 300.0, "ignored": 999.0}
            ),
            {"thinking_length_tokens": 40.0, "response_length_tokens": 100.0, "total_tokens": 300.0},
        )
        # Canonical keys win over legacy aliases when both are present.
        self.assertEqual(
            canonical_token_usage({"response_length_tokens": 80.0, "avg_output_tokens": 50.0}),
            {"response_length_tokens": 80.0},
        )
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            results = run_dir / "results"
            legacy = {"avg_thinking_tokens": 420.5, "avg_output_tokens": 510.0, "avg_total_tokens": 1800.0}

            harbor = results / "harbor/swe_bench_openhands"
            launch(harbor, "harbor", "swe_bench_openhands")
            write(harbor / "summary.json", harbor_summary(token_usage=legacy))

            bfcl = results / "bfcl/v3"
            launch(bfcl, "bfcl", "bfcl_v3")
            write(bfcl / "summary.json", bfcl_summary("v3", token_usage={"avg_output_tokens": 50.0, "avg_total_tokens": 250.0, "unexpected_tokens": 999.0}))

            evalscope = results / "evalscope/swe_bench"
            launch(evalscope, "evalscope", "swe_bench")
            write(evalscope / "summary.json", evalscope_summary(token_usage={"swe_bench_verified_agentic": legacy}))

            lmms = results / "lmms_eval/mmstar"
            launch(lmms, "lmms_eval", "mmstar")
            lmms_sum = lmms_summary("mmstar")
            lmms_sum["token_usage"] = {"avg_output_tokens": 80.0, "avg_total_tokens": 300.0}
            write(lmms / "20261201-1/summary.json", lmms_sum)

            out_dir, exported, left_out = export_launches(run_dir, "swiss-ai/Chonk")
            self.assertEqual(left_out, {})
            self.assertEqual(len(exported), 4)
            self.assertEqual(validate_export(out_dir), [])
            for record_path in sorted(out_dir.glob("**/eee/data/**/*.json")):
                record = json.loads(record_path.read_text())
                by_id = {r["metric_config"]["metric_id"]: r for r in record["evaluation_results"]}
                self.assertIn("response_length_tokens", by_id)
                self.assertIn("total_tokens", by_id)
                self.assertNotIn("avg_output_tokens", by_id)
                self.assertNotIn("unexpected_tokens", by_id)


if __name__ == "__main__":
    unittest.main()
