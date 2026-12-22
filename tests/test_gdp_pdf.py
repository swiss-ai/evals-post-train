"""Offline unit and mockllm integration tests for GDP.pdf
(scripts/inspect_ai/tasks/gdp_pdf.py).
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.solver import generate
from pypdf import PdfWriter

from scripts.inspect_ai.tasks.gdp_pdf import (
    _build_dataset,
    extract_criteria,
    extract_pdf_text,
    gdp_pdf_scorer,
    parse_rubric_judgment,
)


def _write_minimal_pdf(path: Path, text: str) -> None:
    """Write a minimal valid single-page PDF with Helvetica text (or blank if empty)."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    if text:
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        font_ref = writer._add_object(font)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        writer.write(f)


class ParsingAndCriteriaTests(unittest.TestCase):
    def test_extract_criteria_skips_empty_slots_and_numbers_sequentially(self):
        row = {
            "rubric - 1. criterion": "States revenue is $10M.",
            "rubric - 1. criterion_severity": "Certain dealbreaker",
            "rubric - 2. criterion": None,
            "rubric - 3. criterion": "  Avoids inverse square law.  ",
        }
        criteria = extract_criteria(row)
        self.assertEqual([c["id"] for c in criteria], ["c001", "c002"])
        self.assertEqual(criteria[0]["description"], "States revenue is $10M.")
        self.assertEqual(criteria[0]["criterion_severity"], "Certain dealbreaker")
        self.assertEqual(criteria[1]["description"], "Avoids inverse square law.")

    def test_parse_rubric_judgment_handles_reasoning_fences_and_case(self):
        raw = (
            "<think>evaluating criteria</think>\n"
            "```json\n"
            '{"C001": {"score": "YES", "reasoning": "Exact match."}, '
            '"c002": {"score": "no", "reasoning": "Missing frequency."}}\n'
            "```"
        )
        verdicts = parse_rubric_judgment(raw, ["c001", "c002"])
        self.assertEqual(verdicts["c001"]["score"], "yes")
        self.assertEqual(verdicts["c002"]["score"], "no")

    def test_parse_rubric_judgment_accepts_wrapped_object_and_rejects_missing_or_bad(self):
        wrapped = json.dumps(
            {
                "criteria": {
                    "c001": {"score": "yes", "reasoning": "ok"},
                }
            }
        )
        self.assertEqual(parse_rubric_judgment(wrapped, ["c001"])["c001"]["score"], "yes")

        with self.assertRaisesRegex(ValueError, "missing criteria: c002"):
            parse_rubric_judgment('{"c001": {"score": "yes", "reasoning": "ok"}}', ["c001", "c002"])
        with self.assertRaisesRegex(ValueError, "invalid score"):
            parse_rubric_judgment('{"c001": {"score": "partial", "reasoning": "ok"}}', ["c001"])
        with self.assertRaisesRegex(ValueError, "no JSON object"):
            parse_rubric_judgment("plain text reply", ["c001"])


class PdfExtractionAndDatasetTests(unittest.TestCase):
    def test_text_only_filter_skips_scanned_pdfs_and_truncates_when_requested(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_pdf(root / "pdfs" / "rich.pdf", "Quarterly revenue reached 42 million dollars. " * 20)
            _write_minimal_pdf(root / "pdfs" / "scanned.pdf", "")
            (root / "pdfs" / "corrupt.pdf").write_bytes(b"not a pdf")

            rows = [
                {
                    "pdf_path": "pdfs/rich.pdf",
                    "prompt": "What was quarterly revenue?",
                    "domain": "Finance/Investing",
                    "task_id": "t1",
                    "task_response_id": "14482bbd-aaaa",
                    "rubric - 1. criterion": "States $42M.",
                },
                {
                    "pdf_path": "pdfs/scanned.pdf",
                    "prompt": "Read the scanned diagram.",
                    "domain": "Engineering",
                    "task_id": "t2",
                    "task_response_id": "62d86273-bbbb",
                    "rubric - 1. criterion": "States 163 dB.",
                },
                {
                    "pdf_path": "pdfs/corrupt.pdf",
                    "prompt": "Inspect blueprint.",
                    "domain": "Construction",
                    "task_id": "t3",
                    "task_response_id": "b8730eda-cccc",
                    "rubric - 1. criterion": "States beam width.",
                },
            ]
            pq.write_table(pa.Table.from_pylist(rows), root / "data.parquet")

            ds_text = _build_dataset(data_dir=str(root), text_only=True, min_extracted_chars=100)
            self.assertEqual([s.id for s in ds_text], ["finance_investing_14482bbd"])
            self.assertIn("Quarterly revenue reached 42 million dollars.", ds_text[0].input)

            ds_all = _build_dataset(data_dir=str(root), text_only=False)
            self.assertEqual(len(ds_all), 3)
            self.assertIsNotNone(ds_all[2].metadata["extraction_error"])

            truncated = extract_pdf_text(root / "pdfs" / "rich.pdf", max_document_chars=80)
            self.assertIn("Document truncated at 80 characters", truncated.text)


class IntegrationTests(unittest.TestCase):
    def test_end_to_end_scoring_all_pass_criteria_rate_and_empty_shortcut(self):
        samples = [
            Sample(
                id="eng_1",
                input="Doc 1",
                target="c1\nc2",
                metadata={
                    "domain": "Engineering",
                    "criteria": [
                        {"id": "c001", "description": "States 163 dB"},
                        {"id": "c002", "description": "States 250 Hz"},
                    ],
                },
            ),
            Sample(
                id="fin_2",
                input="Doc 2",
                target="c1\nc2",
                metadata={
                    "domain": "Finance/Investing",
                    "criteria": [
                        {"id": "c001", "description": "States margin"},
                        {"id": "c002", "description": "States EBITDA"},
                    ],
                },
            ),
            Sample(
                id="leg_3",
                input="Doc 3",
                target="c1",
                metadata={
                    "domain": "Legal",
                    "criteria": [{"id": "c001", "description": "Cites clause 4"}],
                },
            ),
        ]
        target = get_model(
            "mockllm/target",
            custom_outputs=[
                ModelOutput.from_content("mockllm", "<think>calc</think>163 dB and 250 Hz."),
                ModelOutput.from_content("mockllm", "Margin is 20%."),
                ModelOutput.from_content("mockllm", "<think>unclosed thinking"),
            ],
        )
        grader_outputs = [
            # Sample 1: 2/2 passed -> all_pass=1.0, criteria_pass_rate=1.0
            json.dumps(
                {
                    "c001": {"score": "yes", "reasoning": "163 dB stated."},
                    "c002": {"score": "yes", "reasoning": "250 Hz stated."},
                }
            ),
            # Sample 2: first attempt malformed (triggers retry), second 1/2 passed -> all_pass=0.0, criteria=0.5
            "not json",
            json.dumps(
                {
                    "c001": {"score": "yes", "reasoning": "Margin stated."},
                    "c002": {"score": "no", "reasoning": "EBITDA missing."},
                }
            ),
        ]
        grader_calls = []
        it = iter(grader_outputs)

        def _grade(*args, **kwargs):
            grader_calls.append(1)
            return ModelOutput.from_content("mockllm", next(it))

        grader = get_model("mockllm/grader", custom_outputs=_grade)
        t = Task(dataset=samples, solver=[generate()], scorer=gdp_pdf_scorer(judge_max_retries=2))
        with tempfile.TemporaryDirectory(prefix="gdp_pdf_test_") as log_dir:
            logs = inspect_eval(
                t,
                model=target,
                model_roles={"grader": grader},
                display="none",
                max_samples=1,
                log_dir=log_dir,
            )

        # Sample 1 (1 call) + Sample 2 (2 calls with retry) + Sample 3 (skipped empty) = 3 grader calls.
        self.assertEqual(len(grader_calls), 3)
        metrics = {
            name: m.value
            for score in logs[0].results.scores
            for name, m in score.metrics.items()
        }
        self.assertAlmostEqual(metrics["all_pass"], 1 / 3)
        self.assertAlmostEqual(metrics["criteria_pass_rate"], (1.0 + 0.5 + 0.0) / 3)
        self.assertEqual(metrics["unparsed_grade_rate"], 0.0)

    def test_multi_epoch_all_pass_computes_mean_task_pass_rate(self):
        sample = Sample(
            id="eng_ep",
            input="Doc",
            target="c1",
            metadata={"domain": "Engineering", "criteria": [{"id": "c001", "description": "States 163 dB"}]},
        )
        target = get_model(
            "mockllm/target",
            custom_outputs=[
                ModelOutput.from_content("mockllm", "163 dB"),
                ModelOutput.from_content("mockllm", "wrong"),
            ],
        )
        grader = get_model(
            "mockllm/grader",
            custom_outputs=[
                ModelOutput.from_content("mockllm", json.dumps({"c001": {"score": "yes", "reasoning": "ok"}})),
                ModelOutput.from_content("mockllm", json.dumps({"c001": {"score": "no", "reasoning": "nope"}})),
            ],
        )
        t = Task(dataset=[sample], solver=[generate()], scorer=gdp_pdf_scorer(), epochs=2)
        with tempfile.TemporaryDirectory(prefix="gdp_pdf_ep_") as log_dir:
            logs = inspect_eval(
                t,
                model=target,
                model_roles={"grader": grader},
                display="none",
                max_samples=1,
                log_dir=log_dir,
            )
        metrics = {
            name: m.value
            for score in logs[0].results.scores
            for name, m in score.metrics.items()
        }
        self.assertAlmostEqual(metrics["all_pass"], 0.5)
        self.assertAlmostEqual(metrics["criteria_pass_rate"], 0.5)

    def test_inspect_file_loader_imports_gdp_pdf(self):
        from inspect_ai._util.module import load_module

        path = Path(__file__).resolve().parents[1] / "scripts" / "inspect_ai" / "tasks" / "gdp_pdf.py"
        mod = load_module(path)
        self.assertTrue(callable(getattr(mod, "gdp_pdf", None)))


if __name__ == "__main__":
    unittest.main()
