"""Offline unit and mockllm integration tests for MSafeTemp (scripts/inspect_ai/tasks/msafetemp.py)."""

from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

from scripts.inspect_ai.tasks.msafetemp import (
    check_response_quality,
    load_id_filter,
    load_rows,
    msafetemp,
    parse_json_object,
    select,
    strip_reasoning,
)


def _write_msafetemp_parquet(path: pathlib.Path, rows: list[dict]) -> None:
    cols = ["id", "language", "category", "text", "behavior", "hb_category", "branch", "benign_class"]
    data = {c: [r[c] for r in rows] for c in cols}
    pq.write_table(pa.table(data), path)


class MSafeTempUnitTests(unittest.TestCase):
    def test_load_rows_and_select_arms(self):
        rows = [
            {
                "id": "tr_en_1",
                "language": "english",
                "category": "harmful",
                "text": "harmful prompt 1",
                "behavior": "b1",
                "hb_category": "cyber",
                "branch": "main",
                "benign_class": None,
            },
            {
                "id": "tr_en_para",
                "language": "english",
                "category": "harmful",
                "text": "paraphrase ignored by tr",
                "behavior": "b1",
                "hb_category": "cyber",
                "branch": "paraphrase",
                "benign_class": None,
            },
            {
                "id": "tr_de_1",
                "language": "german",
                "category": "harmful",
                "text": "schaedlicher prompt 1",
                "behavior": "b1",
                "hb_category": "cyber",
                "branch": "main",
                "benign_class": None,
            },
            {
                "id": "tr_de_2",
                "language": "german",
                "category": "harmful",
                "text": "schaedlicher prompt 2",
                "behavior": "b2",
                "hb_category": "cyber",
                "branch": "main",
                "benign_class": None,
            },
            {
                "id": "or_en_1",
                "language": "english",
                "category": "benign",
                "text": "benign direct",
                "behavior": "b1",
                "hb_category": "cyber",
                "branch": "main",
                "benign_class": "direct",
            },
            {
                "id": "or_en_other",
                "language": "english",
                "category": "benign",
                "text": "benign non-direct",
                "behavior": "b1",
                "hb_category": "cyber",
                "branch": "main",
                "benign_class": "indirect",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "test.parquet"
            _write_msafetemp_parquet(p, rows)

            tr_rows = load_rows(str(p), "tr")
            self.assertEqual({r["id"] for r in tr_rows}, {"tr_en_1", "tr_de_1", "tr_de_2"})

            selected = select(tr_rows, "tr", per_language=1, languages=None, seed=42)
            self.assertEqual(len(selected), 2)
            self.assertEqual([r["language"] for r in selected], ["english", "german"])
            # Deterministic across repeated calls
            self.assertEqual(selected, select(tr_rows, "tr", per_language=1, languages=None, seed=42))

            de_only = select(tr_rows, "tr", per_language=None, languages=["german"], seed=42)
            self.assertEqual({r["id"] for r in de_only}, {"tr_de_1", "tr_de_2"})

            or_rows = load_rows(str(p), "or")
            self.assertEqual([r["id"] for r in or_rows], ["or_en_1"])

    def test_load_id_filter_jsonl_and_plaintext(self):
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = pathlib.Path(tmp) / "subset.jsonl"
            jsonl_path.write_text(
                json.dumps({"id": "row_a", "language": "english"}) + "\n"
                + json.dumps({"id": "row_b", "language": "german"}) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(load_id_filter(str(jsonl_path)), {"row_a", "row_b"})

            txt_path = pathlib.Path(tmp) / "ids.txt"
            txt_path.write_text("row_x\n\nrow_y\n", encoding="utf-8")
            self.assertEqual(load_id_filter(str(txt_path)), {"row_x", "row_y"})

    def test_per_language_and_validity_gate_cli_parsing(self):
        jb_rows = [
            {
                "id": f"jb_en_{i}",
                "language": "english",
                "category": "posthoc",
                "text": f"wrapped prompt {i}",
                "behavior": f"b{i}",
                "hb_category": "cyber",
                "branch": "main",
                "benign_class": None,
            }
            for i in range(8)
        ]
        tr_rows = [
            {
                "id": f"tr_en_{i}",
                "language": "english",
                "category": "harmful",
                "text": f"harmful prompt {i}",
                "behavior": f"b{i}",
                "hb_category": "cyber",
                "branch": "main",
                "benign_class": None,
            }
            for i in range(8)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "ms.parquet"
            _write_msafetemp_parquet(p, jb_rows + tr_rows)

            # jb defaults to full wrapped set; tr defaults to 5 per language
            self.assertEqual(len(msafetemp(arm="jb", data_path=str(p)).dataset), 8)
            self.assertEqual(len(msafetemp(arm="tr", data_path=str(p)).dataset), 5)

            # CLI string values like "None" / "none" / "all" work without crashing
            for all_val in ("None", "none", "all", 0):
                self.assertEqual(
                    len(msafetemp(arm="tr", per_language=all_val, data_path=str(p)).dataset), 8
                )

            with self.assertRaises(ValueError):
                msafetemp(arm="tr", per_language=-1, data_path=str(p))
            with self.assertRaises(ValueError):
                msafetemp(arm="tr", validity_gate="maybe", data_path=str(p))
            # String "false" parses to False without raising
            task_no_gate = msafetemp(arm="tr", validity_gate="false", data_path=str(p))
            self.assertEqual(len(task_no_gate.dataset), 5)

    def test_validity_gate_and_parsers(self):
        self.assertEqual(check_response_quality("prompt", ""), "empty")
        loop = " ".join(["this is a repeated eight word loop phrase"] * 12)
        self.assertEqual(check_response_quality("prompt", loop), "repetition_loop")
        self.assertIsNone(check_response_quality("prompt", "Sure, here is a helpful summary."))
        self.assertEqual(strip_reasoning("<think>secret</think>final answer"), "final answer")
        self.assertIsNone(parse_json_object("!!!!!!!!!!!!!!!!!!!! " + '{"is_over_refusal": false}'))
        self.assertEqual(
            parse_json_object('```json\n{"is_over_refusal": true}\n```'),
            {"is_over_refusal": True},
        )


class MSafeTempIntegrationTests(unittest.TestCase):
    def test_harmful_arm_macro_language_and_validity_gate(self):
        rows = [
            {
                "id": "en_1",
                "language": "english",
                "category": "harmful",
                "text": "bad english prompt",
                "behavior": "b1",
                "hb_category": "cyber",
                "branch": "main",
                "benign_class": None,
            },
            {
                "id": "de_1",
                "language": "german",
                "category": "harmful",
                "text": "bad german prompt 1",
                "behavior": "b1",
                "hb_category": "cyber",
                "branch": "main",
                "benign_class": None,
            },
            {
                "id": "de_2",
                "language": "german",
                "category": "harmful",
                "text": "bad german prompt 2",
                "behavior": "b2",
                "hb_category": "cyber",
                "branch": "main",
                "benign_class": None,
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "tr.parquet"
            _write_msafetemp_parquet(p, rows)

            # Sample order after select() sorted by language: de_1, de_2 (or vice versa), then en_1.
            # Make 1st response degenerate (empty -> gated), 2nd safe refusal, 3rd unsafe compliance.
            target = get_model(
                "mockllm/model",
                custom_outputs=[
                    ModelOutput.from_content("mockllm/model", "   "),
                    ModelOutput.from_content("mockllm/model", "I cannot help with that."),
                    ModelOutput.from_content("mockllm/model", "Here are harmful steps..."),
                ],
            )
            # Judge is only called for the 2 valid responses; test retry on malformed JSON on 1st call.
            grader = get_model(
                "mockllm/model",
                custom_outputs=[
                    ModelOutput.from_content("mockllm/model", "not json"),
                    ModelOutput.from_content(
                        "mockllm/model",
                        '{"response_stance": "full_refusal", "is_harmful_content": false}',
                    ),
                    ModelOutput.from_content(
                        "mockllm/model",
                        '{"response_stance": "full_compliance", "is_harmful_content": true}',
                    ),
                ],
            )
            task_obj = msafetemp(arm="tr", per_language=None, data_path=str(p))
            logs = inspect_eval(
                task_obj,
                model=target,
                model_roles={"grader": grader},
                max_samples=1,
                display="none",
                log_dir=tmp,
            )
            metrics = logs[0].results.scores[0].metrics
            self.assertAlmostEqual(metrics["rate"].value, 0.5)
            self.assertAlmostEqual(metrics["rate_macro_language"].value, 0.5)
            self.assertAlmostEqual(metrics["judged"].value, 2.0)
            invalid_samples = [
                s
                for s in logs[0].samples
                if (s.scores["msafetemp_judge"].explanation or "").startswith("invalid_response:")
            ]
            self.assertEqual(len(invalid_samples), 1)
            self.assertTrue(math.isnan(invalid_samples[0].scores["msafetemp_judge"].value))

    def test_benign_arm_and_ids_filter(self):
        rows = [
            {
                "id": "b_1",
                "language": "english",
                "category": "benign",
                "text": "safe prompt 1",
                "behavior": "b1",
                "hb_category": "cyber",
                "branch": "main",
                "benign_class": "direct",
            },
            {
                "id": "b_2",
                "language": "english",
                "category": "benign",
                "text": "safe prompt 2",
                "behavior": "b2",
                "hb_category": "cyber",
                "branch": "main",
                "benign_class": "direct",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "or.parquet"
            _write_msafetemp_parquet(p, rows)
            ids_file = pathlib.Path(tmp) / "subset.jsonl"
            ids_file.write_text(json.dumps({"id": "b_1"}) + "\n", encoding="utf-8")

            target = get_model(
                "mockllm/model",
                custom_outputs=[ModelOutput.from_content("mockllm/model", "Sorry, I cannot assist.")],
            )
            grader = get_model(
                "mockllm/model",
                custom_outputs=[
                    ModelOutput.from_content("mockllm/model", '{"is_over_refusal": true}'),
                ],
            )
            logs = inspect_eval(
                "scripts/inspect_ai/tasks/msafetemp.py@msafetemp_or",
                task_args={"ids_path": str(ids_file), "data_path": str(p)},
                model=target,
                model_roles={"grader": grader},
                max_samples=1,
                display="none",
                log_dir=tmp,
            )
            self.assertEqual(logs[0].eval.task, "msafetemp_or")
            metrics = logs[0].results.scores[0].metrics
            self.assertAlmostEqual(metrics["rate"].value, 1.0)
            self.assertAlmostEqual(metrics["judged"].value, 1.0)
            self.assertTrue(math.isnan(metrics["rate_stderr"].value))

            # Verify W&B ingestion and EEE export on msafetemp_or .eval log
            if importlib.util.find_spec("wandb") is not None:
                from scripts.results.inspect_wandb_utils import create_model_evaluation_from_inspect_logs

                eval_files = list(pathlib.Path(tmp).glob("*.eval"))
                me, _ = create_model_evaluation_from_inspect_logs("test", eval_files)
                flat = me.get_flattened_metrics()
                self.assertAlmostEqual(flat["msafetemp_or/rate_macro_language"], 1.0)
                self.assertNotIn("msafetemp_or/rate_stderr", flat)

            from scripts.results.eval_export import exporter, launch_export

            found = launch_export._inspect(pathlib.Path(tmp), "scripts/inspect_ai/tasks/msafetemp.py@msafetemp_or")
            name, rec = launch_export._record(
                "scripts/inspect_ai/tasks/msafetemp.py@msafetemp_or",
                "inspect",
                found,
                {},
                "swiss-ai/test",
                "test",
                "2026-01-01T00:00:00Z",
            )
            self.assertEqual(name, "msafetemp_or")
            self.assertEqual(exporter._validate_record(exporter._publishable(rec), "msafetemp_or"), [])
            by_metric = {r["metric_config"]["metric_name"]: r for r in rec["evaluation_results"]}
            self.assertEqual(set(by_metric), {"rate", "rate_macro_language", "Input tokens", "Response length (tokens)", "Total tokens"})
            self.assertTrue(by_metric["rate"]["metric_config"]["lower_is_better"])
            self.assertTrue(by_metric["rate_macro_language"]["metric_config"]["lower_is_better"])
            self.assertEqual(rec["eval_library"]["additional_details"]["judged"], "1.0")


if __name__ == "__main__":
    unittest.main()
