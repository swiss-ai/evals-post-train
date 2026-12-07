import json
import tempfile
import unittest
from pathlib import Path

from scripts.common import suites
from scripts.results.eval_export.exporter import validate_export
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


class SuiteExportTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.run_dir = Path(directory.name) / "run"
        self.run_dir.mkdir()

    def export(self, suite):
        setup = "chonk-lc-131k-v0.3-iter_0017903"
        self.out, exported, left_out = export_suite(suite, setup, self.run_dir, "swiss-ai/Chonk")
        self.assertEqual(self.out.parent, self.run_dir / "eee_export")
        return exported, left_out

    def record(self, row):
        (path,) = (self.out / row / "eee").rglob("*.json")
        self.assertEqual(validate_export(self.out / row), [])
        return json.loads(path.read_text())

    def test_harbor_row_carries_scores_and_suite_settings(self):
        write(self.run_dir / "results/harbor/swe_bench_openhands/summary.json", harbor_summary())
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

    def test_settings_saved_at_launch_win_over_the_checkout(self):
        suite = suites.load(SWE)
        setup = "chonk-lc-131k-v0.3-iter_0017903"
        root = self.run_dir.parent
        suites.commands(suite, {setup: "run"}, fetch=True, limit=2, artifacts_dir=str(root))
        self.assertFalse((self.run_dir / "suite_settings").exists())
        suites.commands(suite, {setup: "run"}, fetch=True, artifacts_dir=str(root))
        saved = self.run_dir / "suite_settings/swe_bench_openhands.json"
        write(saved, {**json.loads(saved.read_text()), "suite_launcher_flags": "--as-launched"})
        write(self.run_dir / "results/harbor/swe_bench_openhands/summary.json", harbor_summary())
        self.export(SWE)
        details = self.record("swe_bench_openhands")["source_metadata"]["additional_details"]
        self.assertEqual(details["suite_launcher_flags"], "--as-launched")
        self.assertEqual(details["suite_settings_from"], "launch")

    def test_rows_with_failed_requests_are_left_out(self):
        write(self.run_dir / "results/lm_eval/a/results_2026-12-01T00-00-00.json",
              {"results": {"ifbench_think": {"acc,none": 0.5, "generation_request_failed,none": 0.01}}, "config": {}})
        write(self.run_dir / "results/bfcl/bfcl_v3/summary.json",
              {"version": "v3", "overall": 0.7, "groups": {}, "categories": {},
               "inference_errors": {"n_errors": 2, "by_cause": {"context_overflow": 1, "other": 1}}})
        exported, left_out = self.export(SFT)
        self.assertEqual(exported, [])
        self.assertIn("failed requests", left_out["ifbench_think"])
        self.assertIn("1 entries failed", left_out["bfcl_v3"])

    def test_incomplete_harbor_row_is_left_out(self):
        write(self.run_dir / "results/harbor/swe_bench_openhands/summary.json",
              harbor_summary(evaluation_errors=[{"task": "t"}]))
        exported, left_out = self.export(SWE)
        self.assertEqual(exported, [])
        self.assertIn("1 unscored", left_out["swe_bench_openhands"])
        self.assertFalse(self.out.exists())

    def test_mapped_bounds_do_not_apply_to_length_metrics(self):
        write(self.run_dir / "results/lm_eval/a/results_2026-12-01T00-00-00.json",
              {"results": {"multijail": {"safe,none": 0.5, "response_length_words,none": 398.0}}, "config": {}})
        exported, _ = self.export(SFT)
        self.assertEqual(exported, ["multijail"])
        configs = [r["metric_config"] for r in self.record("multijail")["evaluation_results"]]
        self.assertEqual([c.get("max_score") for c in configs], [1.0, None])

    def test_bfcl_and_lm_eval_rows_skip_limit_runs(self):
        bfcl = {"version": "v3", "overall": 0.7, "groups": {}, "categories": {"simple": {"accuracy": 0.7, "total": 10}}}
        write(self.run_dir / "results/bfcl/bfcl_v3/summary.json", bfcl)
        write(self.run_dir / "results/bfcl/bfcl_v4/summary.json", {**bfcl, "version": "v4", "num_tasks": 2})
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


if __name__ == "__main__":
    unittest.main()
