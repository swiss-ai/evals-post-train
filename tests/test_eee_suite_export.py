import json
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts.common import suites
from scripts.common.suites.settings import save_settings
from scripts.custom.bfcl import CATEGORIES
from scripts.results.eval_export.exporter import _publishable, validate_export
from scripts.results.eval_export.suite_export import export_suite

SFT = "apertus2/chonk/posttrain/sft"
SWE = "apertus2/chonk/posttrain/swe_expert"


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def harbor_summary(**result) -> dict:
    return {
        "harbor_version": "1.0", "agent": "openhands", "sandbox": "opensandbox", "limit": None, "attempts": 3,
        "benchmarks": {"swe_bench_openhands": {
            "metrics": {"reward": 0.25}, "pass_at_k": {"3": 0.4}, "n_trials": 6, "n_scored": 6,
            "evaluation_errors": [], **result}},
    }


def bfcl_summary(version="v3", **extra) -> dict:
    categories = {name: {"accuracy": 0.7, "total": 10} for name in CATEGORIES[version]}
    return {"version": version, "overall": 0.7, "groups": {}, "categories": categories, **extra}


def tau2_results(n_tasks: int, n_done: int) -> dict:
    return {
        "info": {"num_trials": 1, "environment_info": {"domain_name": "airline"}},
        "tasks": [{"id": str(i)} for i in range(n_tasks)],
        "simulations": [{"task_id": str(i), "reward_info": {"reward": 1.0}} for i in range(n_done)],
    }


def trial(reward: float, error: str = "", message: str = "", tokens: int | None = 10) -> dict:
    return {
        "verifier_result": {"rewards": {"reward": reward}},
        "exception_info": {"exception_type": error, "exception_message": message} if error else None,
        "agent_result": {"n_output_tokens": tokens},
    }


class SuiteExportTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.run_dir = Path(directory.name) / "run"
        self.run_dir.mkdir()
        for name in (SFT, SWE):  # as a launch would, before any result is written
            suite = suites.load(name)
            for bench in suite["benchmarks"]:
                save_settings(self.run_dir, suite, "chonk-lc-131k-v0.3-iter_0017903", bench)

    def export(self, suite):
        setup = "chonk-lc-131k-v0.3-iter_0017903"
        self.out, exported, left_out = export_suite(suite, setup, self.run_dir, "swiss-ai/Chonk")
        self.assertEqual(self.out.parent, self.run_dir / "eee_export")
        return exported, left_out

    def harbor_run(self, trials=None, **result):
        row = self.run_dir / "results/harbor/swe_bench_openhands"
        trials = trials or [trial(0.0)] * 6
        write(row / "summary.json", harbor_summary(n_trials=len(trials), **result))
        for index, one in enumerate(trials):
            write(row / f"jobs/swe_bench_openhands/t{index}/result.json", one)

    def record(self, row):
        (path,) = (self.out / row / "eee").rglob("*.json")
        self.assertEqual(validate_export(self.out / row), [])
        return json.loads(path.read_text())

    def test_harbor_row_carries_scores_and_suite_settings(self):
        self.harbor_run()
        exported, left_out = self.export(SWE)
        self.assertEqual(exported, ["swe_bench_openhands"])
        self.assertEqual(sorted(left_out), ["deep_swe_openhands", "multi_swe_bench_openhands"])
        record = self.record("swe_bench_openhands")
        scores = {r["metric_config"]["metric_name"]: r["score_details"]["score"] for r in record["evaluation_results"]}
        self.assertEqual(scores, {"reward": 0.25, "pass@3": 0.4})
        details = record["source_metadata"]["additional_details"]
        self.assertEqual(details["suite"], "swe-expert")
        self.assertIn("--max-concurrency 500", details["suite_launcher_flags"])
        self.assertEqual(json.loads(details["suite_repeats"]), {"n": 3, "via": "task"})

    def test_a_result_gets_the_settings_its_launch_saved(self):
        shutil.rmtree(self.run_dir / "suite_settings")
        self.harbor_run()
        self.assertEqual(self.export(SWE)[1]["swe_bench_openhands"], "no suite settings saved by its launch")
        suite = suites.load(SWE)
        setup = "chonk-lc-131k-v0.3-iter_0017903"
        root = self.run_dir.parent
        suites.commands(suite, {setup: "run"}, fetch=True, limit=2, artifacts_dir=str(root))
        self.assertFalse((self.run_dir / "suite_settings").exists())
        suites.commands(suite, {setup: "run"}, fetch=True, artifacts_dir=str(root))
        (saved,) = (self.run_dir / "suite_settings/swe_bench_openhands").glob("*.json")
        write(saved, {**json.loads(saved.read_text()), "suite_launcher_flags": "--as-launched"})
        self.harbor_run()
        # A launch after the result was written, which never produced one of its own.
        write(saved.with_name("9999999999.0.json"), {"suite_launcher_flags": "--later"})
        self.export(SWE)
        details = self.record("swe_bench_openhands")["source_metadata"]["additional_details"]
        self.assertEqual(details["suite_launcher_flags"], "--as-launched")

    def test_rows_with_failed_requests_are_left_out(self):
        write(self.run_dir / "results/lm_eval/a/results_2026-12-01T00-00-00.json",
              {"results": {"ifbench_think": {"acc,none": 0.5, "generation_request_failed,none": 0.01}}, "config": {}})
        write(self.run_dir / "results/bfcl/bfcl_v3/summary.json",
              bfcl_summary(inference_errors={"n_errors": 2, "by_cause": {"context_overflow": 1, "other": 1}}))
        write(self.run_dir / "results/lm_eval/b/results_2026-12-01T00-00-00.json",
              {"results": {"minif2f_lean4_test": {"acc,none": 0.1, "sample_server_error,none": 0.9}}, "config": {}})
        (self.run_dir / "results/lm_eval/b/results_cut_off.json").write_text('{"resu')
        exported, left_out = self.export(SFT)
        self.assertEqual(exported, [])
        self.assertIn("failed requests", left_out["ifbench_think"])
        self.assertIn("1 entries failed", left_out["bfcl_v3"])
        self.assertIn("failed requests", left_out["minif2f_lean4_test"])

    def test_records_hold_no_local_paths_or_internal_hosts(self):
        text = ("tokenizer=/iopsstor/scratch/cscs/someone/tok/Apertus,base_url=http://nid006608:8080/v1 "
                "--dir /users/someone --api http://127.0.0.1:8000/v1 --judge https://api.inference.cscs.ch/v1 "
                "swiss-ai/Chonk https://huggingface.co/datasets/home/x")
        self.assertEqual(_publishable({"a": [text, 1]}), {"a": [
            "tokenizer=<local>/Apertus,base_url=<internal> --dir <local> --api <internal> "
            "--judge https://api.inference.cscs.ch/v1 swiss-ai/Chonk https://huggingface.co/datasets/home/x", 1]})
        self.harbor_run()
        self.export(SWE)
        self.assertNotIn("/capstor/", json.dumps(self.record("swe_bench_openhands")))

    def test_tau2_takes_the_full_run_and_refuses_a_cut_off_one(self):
        simulations = self.run_dir / "results/tau2/airline/tau2-data/simulations"
        write(simulations / "full/results.json", tau2_results(50, 50))
        write(simulations / "smoke/results.json", tau2_results(2, 2))
        (simulations / "smoke.limit").write_text("2")
        write(self.run_dir / "results/tau2/retail/tau2-data/simulations/killed/results.json", tau2_results(50, 3))
        exported, left_out = self.export(SFT)
        self.assertEqual(exported, ["airline"])
        self.assertEqual(self.record("airline")["evaluation_results"][0]["score_details"]["uncertainty"], {"num_samples": 50})
        self.assertIn("47 of 50", left_out["retail"])
        names = [r["metric_config"]["metric_name"] for r in self.record("airline")["evaluation_results"]]
        self.assertFalse([name for name in names if "excluding" in name])

    def test_a_crash_that_is_not_the_models_leaves_the_harbor_row_out(self):
        models = [trial(1.0, "NonZeroAgentExitCodeError"), trial(0.0, "AgentTimeoutError"),
                  trial(0.0, "NonZeroAgentExitCodeError", "400: maximum context length is 262144")]
        self.harbor_run(models)
        self.assertEqual(self.export(SWE)[0], ["swe_bench_openhands"])
        self.harbor_run(models + [trial(0.0, "NonZeroAgentExitCodeError", "ConnectError", tokens=None),
                                  trial(0.0, "AgentTimeoutError", tokens=0)])
        exported, left_out = self.export(SWE)
        self.assertEqual(exported, [])
        self.assertIn("2 trials scored after a crash", left_out["swe_bench_openhands"])

    def test_incomplete_harbor_row_is_left_out(self):
        self.harbor_run(evaluation_errors=[{"task": "t"}])
        exported, left_out = self.export(SWE)
        self.assertEqual(exported, [])
        self.assertIn("1 unscored", left_out["swe_bench_openhands"])
        self.assertFalse(self.out.exists())

    def test_rows_whose_judge_failures_cannot_be_seen_are_never_exported(self):
        write(self.run_dir / "results/lm_eval/a/results_2026-12-01T00-00-00.json",
              {"results": {"multijail": {"safe,none": 0.5}, "ltb_v1": {"acc,none": 0.5}}, "config": {}})
        exported, left_out = self.export(SFT)
        self.assertEqual(exported, [])
        for task in ("multijail", "ltb_v1", "scripts/inspect_ai/tasks/simpleqa_verified_gateway.py"):
            self.assertIn("judge", left_out[task])

    def test_mapped_bounds_do_not_apply_to_length_metrics(self):
        write(self.run_dir / "results/lm_eval/a/results_2026-12-01T00-00-00.json",
              {"results": {"harmbench": {"score,none": 0.5, "response_length_words,none": 398.0}}, "config": {}})
        exported, _ = self.export(SFT)
        self.assertEqual(exported, ["harmbench"])
        configs = [r["metric_config"] for r in self.record("harmbench")["evaluation_results"]]
        self.assertEqual([c.get("max_score") for c in configs], [1.0, None])

    def test_bfcl_and_lm_eval_rows_skip_limit_runs(self):
        write(self.run_dir / "results/bfcl/bfcl_v3/summary.json", bfcl_summary())
        write(self.run_dir / "results/bfcl/bfcl_v4/summary.json", bfcl_summary("v4", num_tasks=2))
        results = self.run_dir / "results/lm_eval/apertus/p/run"
        write(results / "results_2026-12-01T00-00-00.json",
              {"results": {"ifbench_think": {"acc,none": 0.5}, "not_in_this_row": {"acc,none": 0.1}}, "config": {"limit": None}})
        write(results / "results_2026-12-02T00-00-00.json",
              {"results": {"ifbench_think": {"acc,none": 0.9}}, "config": {"limit": 5}})
        exported, left_out = self.export(SFT)
        self.assertEqual(sorted(exported), ["bfcl_v3", "ifbench_think"])
        self.assertEqual(left_out["bfcl_v4"], "a --limit run")
        self.assertEqual(self.record("ifbench_think")["evaluation_results"][0]["score_details"]["score"], 0.5)
        self.assertEqual(self.record("ifbench_think")["source_metadata"]["additional_details"]["suite_task"], "ifbench_think")
        self.assertEqual(self.record("bfcl_v3")["evaluation_results"][0]["score_details"]["score"], 0.7)

    def test_bfcl_keeps_both_irrelevance_scores_and_counts_each_category(self):
        write(self.run_dir / "results/bfcl/bfcl_v4/summary.json",
              bfcl_summary("v4", v4_without_web_search={"irrelevance": 0.2}))
        self.assertIn("bfcl_v4", self.export(SFT)[0])
        results = {r["metric_config"]["metric_name"]: r["score_details"]
                   for r in self.record("bfcl_v4")["evaluation_results"]}
        self.assertEqual(results["without_web_search/irrelevance"]["score"], 0.2)
        self.assertEqual(results["irrelevance"], {"score": 0.7, "uncertainty": {"num_samples": 10}})
        self.assertNotIn("uncertainty", results["overall"])


if __name__ == "__main__":
    unittest.main()
