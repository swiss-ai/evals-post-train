"""Validate exported records of every framework with the official `every_eval_ever` package.

Skipped when `every_eval_ever` is not installed (Python >= 3.12, requirements/eee-runtime.lock);
CI runs this in its own Python 3.12 job (.github/workflows/ci.yml).
"""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from scripts.results.eval_export.exporter import (
    EEE_SCHEMA_VERSION,
    export_results,
    official_validate,
    validate_export,
)
from scripts.results.eval_export.launch_export import export_launches
from tests.test_eee_launch_export import (
    bfcl_summary,
    evalscope_summary,
    gdpval_result,
    harbor_summary,
    launch,
    lmms_summary,
    tau2_results,
    write,
)
from tests.test_eval_export import fixture_results, fixture_sample

HAS_EEE = importlib.util.find_spec("every_eval_ever") is not None
REPO_ROOT = Path(__file__).resolve().parents[1]


def _validator_bin() -> str:
    candidate = Path(sys.executable).parent / "every_eval_ever"
    return str(candidate) if candidate.is_file() else "every_eval_ever"


def _fake_inspect_module():
    """Minimal inspect_ai.log stub so Inspect's export path is validated without installing inspect-ai."""
    inspect_pkg = types.ModuleType("inspect_ai")
    log_mod = types.ModuleType("inspect_ai.log")

    def read_eval_log(path, header_only=False):
        return SimpleNamespace(
            status="success",
            eval=SimpleNamespace(
                task="inspect_evals/pubmedqa",
                model="swiss-ai/Chonk",
                config=SimpleNamespace(limit=None),
                packages={"inspect_ai": "0.3.283"},
            ),
            stats=SimpleNamespace(
                model_usage={
                    "swiss-ai/Chonk": SimpleNamespace(
                        input_tokens=200000,
                        output_tokens=50000,
                        total_tokens=250000,
                        reasoning_tokens=30000,
                    )
                }
            ),
            results=SimpleNamespace(
                completed_samples=500,
                total_samples=500,
                scores=[
                    SimpleNamespace(
                        name="choice",
                        metrics={
                            "accuracy": SimpleNamespace(value=0.74),
                            "stderr": SimpleNamespace(value=0.02),
                        },
                    )
                ],
            ),
        )

    log_mod.read_eval_log = read_eval_log
    inspect_pkg.log = log_mod
    return {"inspect_ai": inspect_pkg, "inspect_ai.log": log_mod}


@unittest.skipUnless(HAS_EEE, "requires every-eval-ever (Python >= 3.12, requirements/eee-runtime.lock)")
class OfficialEeeValidationTest(unittest.TestCase):
    def test_schema_version_matches_official_package(self):
        from every_eval_ever.validator.validate import get_schema_version

        self.assertEqual(EEE_SCHEMA_VERSION, get_schema_version())

    def test_lm_eval_aggregates_and_samples_pass_official_validator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results_2026-01-21T03-44-18.json"
            results.write_text(json.dumps(fixture_results()), encoding="utf-8")
            samples = root / "samples_gsm8k_cot_2026-01-21T03-44-18.jsonl"
            samples.write_text(
                "".join(json.dumps({**fixture_sample(), "doc_id": i}) + "\n" for i in range(3)),
                encoding="utf-8",
            )
            output = root / "export"
            export_results(results, output, include_samples=True, retrieved_timestamp="1770000000.0")
            self.assertEqual(validate_export(output), [])
            self.assertTrue(list(output.glob("eee/data/**/*_samples.jsonl")))
            count, issues = official_validate(output, validator=_validator_bin())
            self.assertGreaterEqual(count, 4)  # aggregate records + sample JSONL
            self.assertEqual(issues, [])

    def test_all_seven_frameworks_pass_official_validator(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            results = run_dir / "results"

            lm_eval = results / "lm_eval/apertus/p/model"
            launch(lm_eval, "lm_eval", "ifbench_think", "single", "--task", "ifbench_think")
            write(lm_eval / "harness/a/results_2026-12-01T00-00-00.json",
                  {"results": {"ifbench_think": {"acc,none": 0.5, "input_tokens,none": 780.0,
                                                 "thinking_length_tokens,none": 350.0,
                                                 "response_length_tokens,none": 420.0,
                                                 "total_tokens,none": 1200.0}},
                   "config": {"limit": None}})

            harbor = results / "harbor/swe_bench_openhands"
            launch(harbor, "harbor", "swe_bench_openhands")
            write(harbor / "summary.json", harbor_summary(
                token_usage={"input_tokens": 4200.0, "thinking_length_tokens": 500.0,
                             "response_length_tokens": 800.0, "total_tokens": 5000.0}
            ))

            evalscope = results / "evalscope/swe_bench"
            launch(evalscope, "evalscope", "swe_bench")
            write(evalscope / "summary.json", evalscope_summary(
                token_usage={"swe_bench_verified_agentic": {"input_tokens": 5100.0, "thinking_length_tokens": 600.0,
                                                            "response_length_tokens": 900.0, "total_tokens": 6000.0}}
            ))

            bfcl = results / "bfcl/v3"
            launch(bfcl, "bfcl", "bfcl_v3")
            write(bfcl / "summary.json", bfcl_summary(
                token_usage={"input_tokens": 580.0, "response_length_tokens": 120.0, "total_tokens": 700.0}
            ))

            tau2 = results / "tau2/airline"
            launch(tau2, "tau2", "airline")
            tau2_data = tau2_results(50, 50)
            for sim in tau2_data["simulations"]:
                sim["messages"] = [{"role": "assistant", "usage": {"prompt_tokens": 400, "completion_tokens": 90,
                                                                   "completion_tokens_details": {"reasoning_tokens": 50}}}]
            write(tau2 / "tau2-data/simulations/full/results.json", tau2_data)

            lmms = results / "lmms_eval/mmstar"
            launch(lmms, "lmms_eval", "mmstar")
            lmms_data = lmms_summary("mmstar")
            lmms_data["token_usage"] = {"input_tokens": 255.0, "response_length_tokens": 45.0, "total_tokens": 300.0}
            write(lmms / "20261201-1/summary.json", lmms_data)

            inspect_dir = results / "inspect/pubmedqa"
            launch(inspect_dir, "inspect", "pubmedqa")
            (inspect_dir / "2026-12-01_pubmedqa.eval").write_bytes(b"stub")

            gdpval_dir = results / "gdpval/gdpval_aa_v2"
            launch(gdpval_dir, "gdpval", "gdpval_aa_v2")
            write(gdpval_dir / "gdpval_result.json", gdpval_result())

            with mock.patch.dict(sys.modules, _fake_inspect_module()):
                out_dir, exported, left_out = export_launches(run_dir, "swiss-ai/Chonk")

            self.assertEqual(left_out, {})
            self.assertEqual(
                sorted(exported),
                [
                    "bfcl/bfcl_v3",
                    "evalscope/swe_bench",
                    "gdpval/gdpval_aa_v2",
                    "harbor/swe_bench_openhands",
                    "inspect/pubmedqa",
                    "lm_eval/ifbench_think",
                    "lmms_eval/mmstar",
                    "tau2/airline",
                ],
            )
            self.assertEqual(validate_export(out_dir), [])
            count, issues = official_validate(out_dir, validator=_validator_bin())
            self.assertEqual(count, 8)
            self.assertEqual(issues, [])

    def test_official_validator_rejects_invalid_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results.json"
            results.write_text(json.dumps(fixture_results()), encoding="utf-8")
            output = root / "export"
            export_results(results, output, retrieved_timestamp="1770000000.0")
            record_path = next(output.glob("eee/data/**/*.json"))
            record = json.loads(record_path.read_text(encoding="utf-8"))
            del record["model_info"]["additional_details"]["deployment_type"]
            record_path.write_text(json.dumps(record), encoding="utf-8")
            count, issues = official_validate(output, validator=_validator_bin())
            self.assertGreaterEqual(count, 1)
            self.assertTrue(any("deployment_type" in issue for issue in issues), issues)

    def test_eee_export_shell_runs_real_official_validator(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            settings = launch(out_dir, "lm_eval", "ifbench_think")
            write(out_dir / "results_2026-12-01T00-00-00.json",
                  {"results": {"ifbench_think": {"acc,none": 0.5}}, "config": {"limit": None}})
            env = {
                "PATH": os.environ["PATH"],
                "LAUNCH_SETTINGS": str(settings),
                "EEE_MODEL_ID": "swiss-ai/Chonk",
                "EEE_VALIDATOR": _validator_bin(),
            }
            done = subprocess.run(
                ["bash", "-c", f"source scripts/common/eee_export.sh && eee_export {sys.executable}; echo status=$?"],
                cwd=REPO_ROOT,
                env=env,
                text=True,
                capture_output=True,
            )
            self.assertIn("status=0", done.stdout, done.stderr)
            self.assertIn("Validated 1 file(s) with every_eval_ever.", done.stdout, done.stderr)
            self.assertNotIn("WARNING", done.stderr)


if __name__ == "__main__":
    unittest.main()
