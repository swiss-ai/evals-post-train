import contextlib
import io
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

from scripts.common import launch_settings
from scripts.custom.bfcl import CATEGORIES
from scripts.results.eval_export.exporter import (
    ExportError,
    _publishable,
    find_official_validator,
    official_validate,
    validate_export,
)
from scripts.results.eval_export.launch_export import export_launch, export_launches

LONG_AGO = time.time() - 3600


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def launch(out_dir: Path, framework: str, tasks: str, *argv: str, at: float = LONG_AGO) -> Path:
    """Save a launch's settings as the launcher does, as of `at` (before any result is written); the file."""
    saved = Path(launch_settings.save(out_dir, framework, tasks.split(","), f"scripts/{framework}.sh", list(argv),
                                      environ={}))
    return saved.rename(saved.with_name(f"{at:.6f}.json"))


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


def tau2_results(n_tasks: int, n_done: int, domain: str = "airline") -> dict:
    return {
        "info": {"num_trials": 1, "environment_info": {"domain_name": domain}},
        "tasks": [{"id": str(i)} for i in range(n_tasks)],
        "simulations": [{"task_id": str(i), "reward_info": {"reward": 1.0}} for i in range(n_done)],
    }


def evalscope_summary(**extra) -> dict:
    return {
        "evalscope_version": "1.14.0", "benchmarks": {"swe_bench": "swe_bench_verified_agentic"}, "sandbox": "opensandbox",
        "limit": None, "evaluation_errors": {},
        "reports": [{"dataset_name": "swe_bench_verified_agentic", "model_name": "m",
                     "metrics": [{"identity": {"name": "accuracy", "aggregation": "mean", "dimensions": {}},
                                  "num": 500, "score": 0.6},
                                 {"identity": {"name": "accuracy", "aggregation": "pass_at_k", "dimensions": {"k": 1}},
                                  "num": 500, "score": 0.6}]}],
        **extra,
    }


def lmms_summary(task: str, limit: str = "none", score: float = 0.5) -> dict:
    return {"task": task, "examples": 1500, "at_max_new_tokens": 3,
            "scores": {"average,none": score, "coarse perception,none": 0.7},
            "settings": {"limit": limit, "lmms_eval_commit": "a065000"}}


def gdpval_result(
    *,
    status: str = "succeeded",
    limit=None,
    task_ids=None,
    n_tasks: int = 220,
    n_generation_errors: int = 0,
    n_graded: int = 220,
    wins: int = 88,
    ties: int = 22,
    losses: int = 110,
    unparsed: int = 0,
    graded: bool = True,
) -> dict:
    results = None
    if graded:
        metrics = {
            "n_tasks": n_tasks,
            "n_generation_errors": n_generation_errors,
            "n_graded": n_graded,
        }
        if n_graded > 0:
            metrics.update({
                "win_rate": wins / n_graded,
                "win_or_tie_rate": (wins + ties) / n_graded,
                "unparsed_rate": unparsed / n_graded,
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "unparsed": unparsed,
            })
        results = {"gdpval-aa-v2": metrics}
    return {
        "status": status,
        "duration_seconds": 120.5,
        "limit": limit,
        "task_ids": task_ids,
        "sandbox_backend": "opensandbox",
        "judge": "openai_compat/google/gemma-4-31B-it",
        "stirrup_version": "0.1.0",
        "results": results,
        "samples": [],
    }


class LaunchSettingsTest(unittest.TestCase):
    def test_saves_the_command_line_without_secrets_and_the_result_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            task_file = Path(tmp, "tasks.txt")
            task_file.write_text("# group\nifeval\n\ngsm8k  # comment\n")
            env = {"JUDGE_API_BASE": "http://judge:8000/v1", "CSCS_SERVING_API": "secret", "JUDGE_MAX_WORKERS": ""}
            argv = ["--agent-env", "OPENAI_API_KEY=sk-1", "--agent-env", "UV_EXCLUDE_NEWER=2026-01-20", "--limit", "2",
                    "--agent-kwarg", "max_tokens=32768", "--agent-llm-args", '{"api_key": "sk-2", "max_tokens": 5}']
            path = launch_settings.save(tmp, "lm_eval", launch_settings.read_task_file(task_file), "scripts/x.sh", argv,
                                        environ=env)
            saved = json.loads(Path(path).read_text())
        self.assertEqual(saved["tasks"], ["ifeval", "gsm8k"])
        self.assertEqual(saved["argv"], ["--agent-env", "OPENAI_API_KEY=<redacted>", "--agent-env",
                                         "UV_EXCLUDE_NEWER=2026-01-20", "--limit", "2", "--agent-kwarg", "max_tokens=32768",
                                         "--agent-llm-args", '{"api_key": "<redacted>", "max_tokens": 5}'])
        self.assertEqual(saved["env"], {"JUDGE_API_BASE": "http://judge:8000/v1"})
        self.assertEqual((saved["framework"], saved["launcher"]), ("lm_eval", "scripts/x.sh"))

    def test_a_result_gets_the_last_launch_of_its_task_before_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            launch(Path(tmp), "lm_eval", "a", "--first", at=100)
            launch(Path(tmp), "lm_eval", "a", "--second", at=200)
            launch(Path(tmp), "lm_eval", "b", "--other-task", at=250)
            launch(Path(tmp), "lm_eval", "a", "--after-the-result", at=400)
            at, saved = launch_settings.launch_before(tmp, "a", 300)
            self.assertEqual((at, saved["argv"]), (200, ["--second"]))
            self.assertIsNone(launch_settings.launch_before(tmp, "a", 50))

    def test_main_saves_the_arguments_after_the_separator_as_given_and_prints_the_file(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            common = ["--out-dir", tmp, "--framework", "inspect", "--launcher", "s.sh"]
            launcher_args = ["--task", "a", "--", "--epochs", "4"]
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(launch_settings.main([*common, "--tasks", "a, b", "--", *launcher_args]), 0)
            self.assertEqual(json.loads(Path(printed.getvalue().strip()).read_text())["tasks"], ["a", "b"])
            task_file = Path(tmp, "tasks.txt")
            task_file.write_text("c\n")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(launch_settings.main([*common, "--task-file", str(task_file), "--"]), 0)
            for refused in (common[2:] + ["--tasks", "a"], [*common, "--tasks", "a", "--task-file", str(task_file)]):
                with self.assertRaises(SystemExit):
                    launch_settings.main(refused)
            saved = sorted((s["tasks"], s["argv"]) for _, s in launch_settings.launches(tmp))
        self.assertEqual(saved, [(["a", "b"], launcher_args), (["c"], [])])


class LaunchExportTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.run_dir = Path(directory.name) / "run"
        self.run_dir.mkdir()
        self.results = self.run_dir / "results"

    def export(self, directory=None):
        directory = directory or self.run_dir
        self.out, exported, left_out = export_launches(directory, "swiss-ai/Chonk")
        self.assertEqual(self.out.parent, directory / "eee_export")
        return exported, left_out

    def harbor_run(self, **result):
        out_dir = self.results / "harbor/swe_bench_openhands"
        launch(out_dir, "harbor", "swe_bench_openhands", "--max-concurrency", "500",
               "--out-dir", str(out_dir), "--api-base-url", "http://nid006608:8080/v1")
        write(out_dir / "summary.json", harbor_summary(**result))
        return out_dir

    def record(self, task):
        (path,) = (self.out / task / "eee").rglob("*.json")
        self.assertEqual(validate_export(self.out / task), [])
        return json.loads(path.read_text())

    def test_harbor_task_carries_scores_and_launch_settings(self):
        self.harbor_run()
        exported, left_out = self.export()
        self.assertEqual((exported, left_out), (["harbor/swe_bench_openhands"], {}))
        record = self.record("harbor/swe_bench_openhands")
        scores = {r["metric_config"]["metric_name"]: r["score_details"]["score"] for r in record["evaluation_results"]}
        self.assertEqual(scores, {"reward": 0.25, "pass@3": 0.4})
        details = record["source_metadata"]["additional_details"]
        self.assertEqual(details["launch_framework"], "harbor")
        self.assertEqual(details["launch_command"],
                         "scripts/harbor.sh --max-concurrency 500 --out-dir <local>/swe_bench_openhands "
                         "--api-base-url <internal>")
        self.assertFalse([key for key in details if key.startswith("suite")])

    def test_one_launchs_output_folder_exports_on_its_own(self):
        out_dir = self.harbor_run()
        self.assertEqual(self.export(out_dir)[0], ["harbor/swe_bench_openhands"])

    def test_a_result_without_the_settings_of_its_launch_is_left_out(self):
        out_dir = self.results / "harbor/swe_bench_openhands"
        launch(out_dir, "harbor", "swe_bench_openhands", at=time.time() + 3600)  # queued after the result
        write(out_dir / "summary.json", harbor_summary())
        self.assertEqual(self.export()[1], {"harbor/swe_bench_openhands": "no settings saved by its launch"})

    def test_lm_eval_launches_sharing_a_folder_each_get_their_own_settings(self):
        out_dir = self.results / "lm_eval/apertus/p/model"
        launch(out_dir, "lm_eval", "ifbench_think", "single", "--task", "ifbench_think", at=LONG_AGO)
        write(out_dir / "harness/a/results_2026-12-01T00-00-00.json",
              {"results": {"ifbench_think": {"acc,none": 0.5}}, "config": {"limit": None}})
        launch(out_dir, "lm_eval", "harmbench", "single", "--task", "harmbench", at=LONG_AGO + 60)
        write(out_dir / "harness/b/results_2026-12-01T00-00-00.json",
              {"results": {"harmbench": {"score,none": 0.5}}, "config": {"limit": None}})
        exported, left_out = self.export()
        self.assertEqual((sorted(exported), left_out), (["lm_eval/harmbench", "lm_eval/ifbench_think"], {}))
        for task in exported:
            details = self.record(task)["source_metadata"]["additional_details"]
            self.assertEqual(details["launch_command"], f"scripts/lm_eval.sh single --task {task.split('/')[1]}")

    def test_the_newest_complete_result_of_a_task_is_taken(self):
        old, new, cut = (self.results / "bfcl" / name for name in ("old", "new", "cut"))
        for out_dir, overall in ((old, 0.1), (new, 0.9)):
            launch(out_dir, "bfcl", "bfcl_v3", "--out-dir", out_dir.name)
            write(out_dir / "summary.json", {**bfcl_summary(), "overall": overall})
        os.utime(old / "summary.json", (LONG_AGO + 10, LONG_AGO + 10))
        launch(cut, "bfcl", "bfcl_v3")
        write(cut / "summary.json", bfcl_summary(num_tasks=2))  # newest, but a --limit run
        self.assertEqual(self.export()[0], ["bfcl/bfcl_v3"])
        details = self.record("bfcl/bfcl_v3")["source_metadata"]["additional_details"]
        self.assertIn("--out-dir new", details["launch_command"])

    def test_tasks_with_failed_requests_are_left_out(self):
        lm_eval = self.results / "lm_eval/apertus/p/model"
        launch(lm_eval, "lm_eval", "ifbench_think,minif2f_lean4_test")
        write(lm_eval / "a/results_2026-12-01T00-00-00.json",
              {"results": {"ifbench_think": {"acc,none": 0.5, "generation_request_failed,none": 0.01}}, "config": {}})
        write(lm_eval / "b/results_2026-12-01T00-00-00.json",
              {"results": {"minif2f_lean4_test": {"acc,none": 0.1, "sample_server_error,none": 0.9}}, "config": {}})
        (lm_eval / "b/results_cut_off.json").write_text('{"resu')
        launch(self.results / "bfcl/v3", "bfcl", "bfcl_v3")
        write(self.results / "bfcl/v3/summary.json",
              bfcl_summary(inference_errors={"n_errors": 2, "by_cause": {"context_overflow": 1, "other": 1}}))
        exported, left_out = self.export()
        self.assertEqual(exported, [])
        self.assertIn("failed requests", left_out["lm_eval/ifbench_think"])
        self.assertIn("1 entries failed", left_out["bfcl/bfcl_v3"])
        self.assertIn("failed requests", left_out["lm_eval/minif2f_lean4_test"])

    def test_records_hold_no_local_paths_or_internal_hosts(self):
        text = ("tokenizer=/iopsstor/scratch/cscs/someone/tok/Apertus,base_url=http://nid006608:8080/v1 "
                "--dir /users/someone --api http://127.0.0.1:8000/v1 --judge https://api.inference.cscs.ch/v1 "
                "swiss-ai/Chonk https://huggingface.co/datasets/home/x")
        self.assertEqual(_publishable({"a": [text, 1]}), {"a": [
            "tokenizer=<local>/Apertus,base_url=<internal> --dir <local> --api <internal> "
            "--judge https://api.inference.cscs.ch/v1 swiss-ai/Chonk https://huggingface.co/datasets/home/x", 1]})
        self.harbor_run()
        self.export()
        record = json.dumps(self.record("harbor/swe_bench_openhands"))
        self.assertNotIn(str(self.run_dir), record)
        self.assertNotIn("nid006608", record)

    def test_tau2_takes_the_full_run_and_refuses_a_cut_off_one(self):
        for domain in ("airline", "retail"):
            launch(self.results / "tau2" / domain, "tau2", domain)
        simulations = self.results / "tau2/airline/tau2-data/simulations"
        write(simulations / "full/results.json", tau2_results(50, 50))
        write(simulations / "smoke/results.json", tau2_results(2, 2))
        (simulations / "smoke.limit").write_text("2")
        write(self.results / "tau2/retail/tau2-data/simulations/killed/results.json", tau2_results(50, 3, "retail"))
        # Another domain's run in the same folder is not airline's.
        write(simulations / "other/results.json", tau2_results(60, 60, "retail"))
        exported, left_out = self.export()
        self.assertEqual(exported, ["tau2/airline"])
        self.assertEqual(self.record("tau2/airline")["evaluation_results"][0]["score_details"]["uncertainty"], {"num_samples": 50})
        self.assertIn("47 of 50", left_out["tau2/retail"])
        self.assertEqual(self.record("tau2/airline")["source_metadata"]["additional_details"]["launch_framework"], "tau2")
        names = [r["metric_config"]["metric_name"] for r in self.record("tau2/airline")["evaluation_results"]]
        self.assertFalse([name for name in names if "excluding" in name])

    def test_incomplete_harbor_task_is_left_out(self):
        self.harbor_run(evaluation_errors=[{"task": "t"}])
        exported, left_out = self.export()
        self.assertEqual(exported, [])
        self.assertIn("1 unscored", left_out["harbor/swe_bench_openhands"])
        self.assertFalse(self.out.exists())

    def test_tasks_whose_judge_failures_cannot_be_seen_are_never_exported(self):
        out_dir = self.results / "lm_eval/apertus/p/model"
        launch(out_dir, "lm_eval", "multijail,ltb_v1")
        launch(self.results / "inspect/simpleqa", "inspect", "scripts/inspect_ai/tasks/simpleqa_verified_gateway.py")
        write(out_dir / "a/results_2026-12-01T00-00-00.json",
              {"results": {"multijail": {"safe,none": 0.5}, "ltb_v1": {"acc,none": 0.5}}, "config": {}})
        exported, left_out = self.export()
        self.assertEqual(exported, [])
        for task in ("lm_eval/multijail", "lm_eval/ltb_v1", "inspect/simpleqa_verified_gateway"):
            self.assertIn("judge", left_out[task])

    def test_tasks_without_a_conversion_are_reported(self):
        launch(self.results / "other/x", "other", "x")
        self.assertEqual(self.export()[1], {"other/x": "no EEE conversion for other"})

    def test_lmms_eval_takes_the_newest_succeeded_run_without_limit(self):
        out_dir = self.results / "lmms_eval/mmstar"
        launch(out_dir, "lmms_eval", "mmstar", "--task", "mmstar")
        write(out_dir / "20261201-1/summary.json", lmms_summary("mmstar"))
        write(out_dir / "20261202-2/summary.json", lmms_summary("mmstar", limit="8", score=0.9))
        (out_dir / "20261203-3").mkdir()
        (out_dir / "20261203-3/summary.json").write_text('{"task": "mms')  # cut off
        launch(self.results / "lmms_eval/chartqa", "lmms_eval", "chartqa")  # failed: no summary.json
        exported, left_out = self.export()
        self.assertEqual(exported, ["lmms_eval/mmstar"])
        self.assertIn("no summary.json", left_out["lmms_eval/chartqa"])
        record = self.record("lmms_eval/mmstar")
        results = {r["metric_config"]["metric_name"]: r["score_details"] for r in record["evaluation_results"]}
        self.assertEqual(results["average"], {"score": 0.5})  # the categories cover a part of the examples each
        self.assertEqual(record["eval_library"]["additional_details"]["examples"], "1500")
        self.assertIn("coarse perception", results)
        self.assertEqual(record["eval_library"]["name"], "lmms-eval")
        self.assertEqual(record["eval_library"]["version"], "a065000")

    def test_evalscope_task_is_not_harbors_task_of_the_same_name(self):
        launch(self.results / "evalscope/m", "evalscope", "swe_bench")
        write(self.results / "evalscope/m/summary.json", evalscope_summary())
        out_dir = self.results / "harbor/swe_bench"
        launch(out_dir, "harbor", "swe_bench")
        summary = harbor_summary()
        summary["benchmarks"] = {"swe_bench": summary["benchmarks"]["swe_bench_openhands"]}
        write(out_dir / "summary.json", summary)
        exported, left_out = self.export()
        self.assertEqual((exported, left_out), (["evalscope/swe_bench", "harbor/swe_bench"], {}))
        record = self.record("evalscope/swe_bench")
        self.assertEqual(record["evaluation_results"][0]["source_data"]["dataset_name"], "evalscope_swe_bench")
        self.assertEqual(record["evaluation_results"][0]["score_details"],
                         {"score": 0.6, "uncertainty": {"num_samples": 500}})
        self.assertEqual(record["eval_library"]["version"], "1.14.0")
        names = [r["metric_config"]["metric_name"] for r in record["evaluation_results"]]
        self.assertEqual(names, ["accuracy", "accuracy/pass_at_k/k=1"])
        self.assertEqual(self.record("harbor/swe_bench")["evaluation_results"][0]["source_data"]["dataset_name"], "swe_bench")

    def test_evalscope_runs_with_failed_evaluations_a_limit_or_gold_are_left_out(self):
        for name, extra in (("errors", {"evaluation_errors": {"m/swe_bench_default": {"count": 2, "instances": []}}}),
                            ("limit", {"limit": 5}), ("gold", {"model": "gold (reference patches)"})):
            out_dir = self.results / "evalscope" / name
            launch(out_dir, "evalscope", "swe_bench")
            write(out_dir / "summary.json", evalscope_summary(**extra))
        _, left_out = self.export()
        self.assertIn("errors: incomplete: 2 samples whose evaluation failed", left_out["evalscope/swe_bench"])
        self.assertIn("limit: a --limit run", left_out["evalscope/swe_bench"])
        self.assertIn("gold: a --gold run", left_out["evalscope/swe_bench"])

    def test_a_harbor_gold_run_in_a_model_runs_folder_is_left_out(self):
        out_dir = self.harbor_run()
        write(out_dir / "summary.json", {**harbor_summary(), "agent": "oracle"})
        self.assertIn("a --gold run", self.export()[1]["harbor/swe_bench_openhands"])

    def test_mapped_bounds_do_not_apply_to_length_metrics(self):
        out_dir = self.results / "lm_eval/apertus/p/model"
        launch(out_dir, "lm_eval", "harmbench")
        write(out_dir / "a/results_2026-12-01T00-00-00.json",
              {"results": {"harmbench": {"score,none": 0.5, "response_length_words,none": 398.0}}, "config": {}})
        exported, _ = self.export()
        self.assertEqual(exported, ["lm_eval/harmbench"])
        configs = [r["metric_config"] for r in self.record("lm_eval/harmbench")["evaluation_results"]]
        self.assertEqual([c.get("max_score") for c in configs], [1.0, None])

    def test_bfcl_and_lm_eval_tasks_skip_limit_runs(self):
        for version in ("v3", "v4"):
            launch(self.results / f"bfcl/{version}", "bfcl", f"bfcl_{version}")
        write(self.results / "bfcl/v3/summary.json", bfcl_summary())
        write(self.results / "bfcl/v4/summary.json", bfcl_summary("v4", num_tasks=2))
        out_dir = self.results / "lm_eval/apertus/p/model"
        launch(out_dir, "lm_eval", "ifbench_think")
        write(out_dir / "results_2026-12-01T00-00-00.json",
              {"results": {"ifbench_think": {"acc,none": 0.5}, "not_this_launchs": {"acc,none": 0.1}},
               "config": {"limit": None}})
        write(out_dir / "results_2026-12-02T00-00-00.json",
              {"results": {"ifbench_think": {"acc,none": 0.9}}, "config": {"limit": 5}})
        exported, left_out = self.export()
        self.assertEqual(sorted(exported), ["bfcl/bfcl_v3", "lm_eval/ifbench_think"])
        self.assertEqual(left_out["bfcl/bfcl_v4"], "a --limit run")
        record = self.record("lm_eval/ifbench_think")
        self.assertEqual(record["evaluation_results"][0]["score_details"]["score"], 0.5)
        self.assertNotIn("not_this_launchs", json.dumps(record))
        self.assertEqual(self.record("bfcl/bfcl_v3")["evaluation_results"][0]["score_details"]["score"], 0.7)

    def test_bfcl_keeps_both_irrelevance_scores_and_counts_each_category(self):
        launch(self.results / "bfcl/v4", "bfcl", "bfcl_v4")
        write(self.results / "bfcl/v4/summary.json", bfcl_summary("v4", v4_without_web_search={"irrelevance": 0.2}))
        self.assertIn("bfcl/bfcl_v4", self.export()[0])
        results = {r["metric_config"]["metric_name"]: r["score_details"]
                   for r in self.record("bfcl/bfcl_v4")["evaluation_results"]}
        self.assertEqual(results["without_web_search/irrelevance"]["score"], 0.2)
        self.assertEqual(results["irrelevance"], {"score": 0.7, "uncertainty": {"num_samples": 10}})
        self.assertNotIn("uncertainty", results["overall"])

    def test_gdpval_exports_complete_graded_run_and_refuses_incomplete_or_subset_runs(self):
        out_dir = self.results / "gdpval/gdpval_aa_v2"
        launch(out_dir, "gdpval", "gdpval_aa_v2", "--sandbox-backend", "opensandbox")
        write(out_dir / "gdpval_result.json", gdpval_result())
        exported, left_out = self.export()
        self.assertEqual((exported, left_out), (["gdpval/gdpval_aa_v2"], {}))
        record = self.record("gdpval/gdpval_aa_v2")
        self.assertEqual(record["eval_library"]["name"], "stirrup")
        self.assertEqual(record["eval_library"]["version"], "0.1.0")
        self.assertEqual(record["eval_library"]["additional_details"]["sandbox_backend"], "opensandbox")
        self.assertEqual(record["eval_library"]["additional_details"]["judge"], "openai_compat/google/gemma-4-31B-it")
        by_metric = {r["metric_config"]["metric_name"]: r for r in record["evaluation_results"]}
        self.assertAlmostEqual(by_metric["win_rate"]["score_details"]["score"], 0.4)
        self.assertAlmostEqual(by_metric["win_or_tie_rate"]["score_details"]["score"], 0.5)
        self.assertEqual(by_metric["win_rate"]["score_details"]["uncertainty"], {"num_samples": 220})
        self.assertFalse(by_metric["win_rate"]["metric_config"]["lower_is_better"])
        self.assertTrue(by_metric["unparsed_rate"]["metric_config"]["lower_is_better"])

        # Each incomplete / subset / ungraded variant must be left out with a clear reason.
        cases = (
            ("limit", gdpval_result(limit=5), "--limit"),
            ("task_ids", gdpval_result(task_ids=["t1"]), "--task-ids"),
            ("ungraded", gdpval_result(graded=False), "ungraded"),
            ("gen_errors", gdpval_result(n_generation_errors=2, n_graded=218, losses=108), "failed to generate"),
            ("unparsed", gdpval_result(unparsed=3, losses=107), "unparsed"),
        )
        for label, payload, expected_msg in cases:
            with tempfile.TemporaryDirectory() as tmp:
                run_dir = Path(tmp) / "run"
                task_dir = run_dir / "results/gdpval/gdpval_aa_v2"
                launch(task_dir, "gdpval", "gdpval_aa_v2")
                write(task_dir / "gdpval_result.json", payload)
                _, exp, lo = export_launches(run_dir, "swiss-ai/Chonk")
                self.assertEqual(exp, [], label)
                self.assertIn(expected_msg, lo["gdpval/gdpval_aa_v2"], label)


class OneLaunchExportTest(unittest.TestCase):
    """export_launch: what a launcher given --model-id exports when its run is over."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out_dir = Path(directory.name) / "results/lm_eval/apertus/p/model"

    def result(self, task, score, when):
        path = self.out_dir / f"harness/{task}-{when}/results_2026-12-01T00-00-00.json"
        write(path, {"results": {task: {"acc,none": score}}, "config": {"limit": None}})
        os.utime(path, (when, when))

    def test_exports_its_own_tasks_to_its_output_folder(self):
        self.result("other_launchs", 0.1, LONG_AGO + 30)
        launch(self.out_dir, "lm_eval", "other_launchs", at=LONG_AGO)
        settings = launch(self.out_dir, "lm_eval", "ifbench_think,gsm8k", "single", "--task", "x", at=LONG_AGO + 60)
        self.result("ifbench_think", 0.5, LONG_AGO + 120)
        output_dir, exported, left_out = export_launch(settings, "swiss-ai/Chonk")
        self.assertEqual(output_dir.parent, self.out_dir / "eee_export")
        self.assertEqual(exported, ["lm_eval/ifbench_think"])
        self.assertEqual(list(left_out), ["lm_eval/gsm8k"])
        self.assertEqual(validate_export(output_dir / "lm_eval/ifbench_think"), [])
        self.assertFalse((output_dir / "lm_eval/other_launchs").exists())

    def test_an_earlier_launchs_result_is_not_this_ones(self):
        launch(self.out_dir, "lm_eval", "ifbench_think", at=LONG_AGO)
        self.result("ifbench_think", 0.5, LONG_AGO + 30)  # complete, but before this launch
        settings = launch(self.out_dir, "lm_eval", "ifbench_think", at=LONG_AGO + 60)  # its run failed
        _, exported, left_out = export_launch(settings, "swiss-ai/Chonk")
        self.assertEqual(exported, [])
        self.assertEqual(left_out, {"lm_eval/ifbench_think": "its newest complete result is an earlier launch's"})


class EeeExportShellTest(unittest.TestCase):
    """scripts/common/eee_export.sh, which every launcher calls when its run is over."""

    def run_helper(self, python: str, **env: str):
        import subprocess
        return subprocess.run(["bash", "-c", f"source scripts/common/eee_export.sh && eee_export {python}; echo status=$?"],
                              cwd=Path(__file__).resolve().parents[1], env={"PATH": os.environ["PATH"], **env},
                              text=True, capture_output=True)

    def test_no_settings_no_model_id_and_a_failed_export(self):
        self.assertEqual(self.run_helper("false").stdout, "status=0\n")  # --gold/--debug: no settings saved
        quiet = self.run_helper("false", LAUNCH_SETTINGS="/x/launch_settings/1.json")
        self.assertEqual(quiet.stdout, "status=0\n")
        self.assertIn("No --model-id", quiet.stderr)
        failed = self.run_helper("false", LAUNCH_SETTINGS="/x/launch_settings/1.json", EEE_MODEL_ID="swiss-ai/Chonk")
        self.assertIn("status=0", failed.stdout)
        self.assertIn("WARNING: the Every Eval Ever export failed", failed.stderr)

    def _stub_validator(self, directory: Path, code: int, report: list[dict], log: Path | None = None) -> Path:
        script = directory / "every_eval_ever"
        log_line = f'printf "%s\\n%s\\n%s\\n" "$PWD" "$*" "${{PYTHONPATH:-}}" > {str(log)!r}\n' if log else ""
        script.write_text(
            "#!/bin/sh\n"
            f"{log_line}"
            f"cat <<'EOF'\n{json.dumps(report)}\nEOF\n"
            f"exit {code}\n"
        )
        script.chmod(0o755)
        return script

    def test_exports_the_launch_with_the_model_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            settings = launch(out_dir, "lm_eval", "ifbench_think")
            write(out_dir / "results_2026-12-01T00-00-00.json",
                  {"results": {"ifbench_think": {"acc,none": 0.5}}, "config": {"limit": None}})
            done = self.run_helper(sys.executable, LAUNCH_SETTINGS=str(settings), EEE_MODEL_ID="swiss-ai/Chonk",
                                   SKIP_INSTALL="1")
            self.assertIn("Exported 1 task(s)", done.stdout, done.stderr)
            self.assertEqual(len(list(out_dir.glob("eee_export/*/lm_eval/ifbench_think/eee/data/**/*.json"))), 1)

    def test_runs_official_validator_and_warns_without_failing_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "out"
            settings = launch(out_dir, "lm_eval", "ifbench_think")
            write(out_dir / "results_2026-12-01T00-00-00.json",
                  {"results": {"ifbench_think": {"acc,none": 0.5}}, "config": {"limit": None}})
            called = tmp_path / "called.txt"
            ok_bin = self._stub_validator(tmp_path, 0, [{"file": "data/a.json", "valid": True, "errors": [], "warnings": []}],
                                          log=called)
            done = self.run_helper(sys.executable, LAUNCH_SETTINGS=str(settings), EEE_MODEL_ID="swiss-ai/Chonk",
                                   EEE_VALIDATOR=str(ok_bin), PYTHONPATH="/some/launcher/patches")
            self.assertIn("status=0", done.stdout, done.stderr)
            self.assertIn("Validated 1 file(s) with every_eval_ever.", done.stdout, done.stderr)
            self.assertNotIn("WARNING", done.stderr)
            cwd_line, args_line, pythonpath_line = called.read_text().splitlines()
            self.assertEqual(Path(cwd_line).name, "eee")
            self.assertIn("validate --format json data/", args_line)
            self.assertEqual(pythonpath_line, "")

            bad_bin = self._stub_validator(
                tmp_path, 1,
                [{"file": "data/a.json", "valid": False, "errors": [{"loc": "schema_version", "msg": "bad"}], "warnings": []}],
            )
            bad = self.run_helper(sys.executable, LAUNCH_SETTINGS=str(settings), EEE_MODEL_ID="swiss-ai/Chonk",
                                  EEE_VALIDATOR=str(bad_bin))
            self.assertIn("status=0", bad.stdout, bad.stderr)
            self.assertIn("schema_version: bad", bad.stderr)
            self.assertIn("WARNING: the Every Eval Ever export failed", bad.stderr)

            warn_bin = self._stub_validator(
                tmp_path, 2,
                [{"file": "data/a.json", "valid": True, "errors": [], "warnings": [{"code": "w", "message": "not ready"}]}],
            )
            warned = self.run_helper(sys.executable, LAUNCH_SETTINGS=str(settings), EEE_MODEL_ID="swiss-ai/Chonk",
                                     EEE_VALIDATOR=str(warn_bin))
            self.assertIn("status=0", warned.stdout, warned.stderr)
            self.assertIn("warning: w: not ready", warned.stderr)
            self.assertIn("WARNING: the Every Eval Ever export failed", warned.stderr)

    def test_validate_export_handles_multi_task_folder_and_bad_validator_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            settings = launch(out_dir, "lm_eval", "ifbench_think")
            write(out_dir / "results_2026-12-01T00-00-00.json",
                  {"results": {"ifbench_think": {"acc,none": 0.5}}, "config": {"limit": None}})
            export_dir, exported, _ = export_launch(settings, "swiss-ai/Chonk")
            self.assertEqual(exported, ["lm_eval/ifbench_think"])
            self.assertEqual(validate_export(export_dir), [])
            with self.assertRaises(ExportError):
                find_official_validator(str(Path(tmp) / "does-not-exist"))
            with self.assertRaises(ExportError):
                official_validate(export_dir, validator=str(Path(tmp) / "does-not-exist"))

    def test_a_launch_with_nothing_to_export_is_no_failed_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            settings = launch(out_dir, "lm_eval", "ifbench_think")
            write(out_dir / "results_2026-12-01T00-00-00.json",
                  {"results": {"ifbench_think": {"acc,none": 0.5}}, "config": {"limit": 10}})
            done = self.run_helper(sys.executable, LAUNCH_SETTINGS=str(settings), EEE_MODEL_ID="swiss-ai/Chonk")
            self.assertIn("Left out lm_eval/ifbench_think", done.stdout, done.stderr)
            self.assertNotIn("WARNING", done.stderr)


if __name__ == "__main__":
    unittest.main()
