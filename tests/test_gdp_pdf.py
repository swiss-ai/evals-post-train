"""Offline unit and mockllm integration tests for GDP.pdf
(scripts/inspect_ai/tasks/gdp_pdf.py).
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

import pandas as pd
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.solver import generate

from scripts.inspect_ai.tasks.gdp_pdf import (
    TEXT_ONLY_EXCLUDED,
    VerdictParseError,
    _load_dataset,
    gdp_pdf_scorer,
    parse_verdict,
    render_text,
    verdict_passes,
)


class ParsingAndRenderingTests(unittest.TestCase):
    def test_parse_verdict_and_surge_rounding_rule(self):
        score, rationale = parse_verdict('```json\n{"score": "1", "rationale": "Exact match."}\n```')
        self.assertEqual(score, Decimal("1"))
        self.assertTrue(verdict_passes(score))
        self.assertEqual(rationale, "Exact match.")

        score2, _ = parse_verdict('<think>pondering</think>{"score": 0.99996, "rationale": "Rounds to 1"}')
        self.assertTrue(verdict_passes(score2))

        score3, _ = parse_verdict('{"score": "0", "rationale": "Missing key detail"}')
        self.assertFalse(verdict_passes(score3))

    def test_parse_verdict_rejects_malformed_or_boolean_score(self):
        with self.assertRaises(VerdictParseError):
            parse_verdict('{"score": true, "rationale": "bad"}')
        with self.assertRaises(VerdictParseError):
            parse_verdict('{"score": "1"}')
        with self.assertRaises(VerdictParseError):
            parse_verdict("not json")

    def test_render_text_formats_pages_in_order(self):
        text = render_text("Summarize revenue.", ["Page one text.", "Page two text."], "report.pdf")
        self.assertIn("Summarize revenue.", text)
        self.assertIn('"report.pdf" (2 pages)', text)
        self.assertIn("--- Page 1 ---\nPage one text.", text)
        self.assertIn("--- Page 2 ---\nPage two text.", text)


class DatasetLoadingTests(unittest.TestCase):
    def test_loads_parquet_and_prepared_texts_with_text_only_exclusion(self):
        excluded_id = next(iter(TEXT_ONLY_EXCLUDED))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pq_path = tmp_path / "data.parquet"
            texts_path = tmp_path / "texts.jsonl"

            df = pd.DataFrame(
                [
                    {
                        "task_id": "keep-1",
                        "domain": "Finance",
                        "prompt": "What was Q4 revenue?",
                        "pdf_path": "pdfs/keep-1.pdf",
                        "Rubric - 1. Criterion": "Mentions $10M.",
                        "Rubric - 2. Criterion": "Mentions YoY growth.",
                    },
                    {
                        "task_id": excluded_id,
                        "domain": "Engineering",
                        "prompt": "Read the drawing.",
                        "pdf_path": "pdfs/excluded.pdf",
                        "Rubric - 1. Criterion": "Lists centered features.",
                        "Rubric - 2. Criterion": None,
                    },
                ]
            )
            df.to_parquet(pq_path, index=False)
            with texts_path.open("w", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "task_id": "keep-1",
                            "pdf": "keep-1.pdf",
                            "pages": [{"page": 2, "text": "Growth 15%."}, {"page": 1, "text": "Q4 revenue $10M."}],
                        }
                    )
                    + "\n"
                )
                f.write(
                    json.dumps(
                        {
                            "task_id": excluded_id,
                            "pdf": "excluded.pdf",
                            "pages": [{"page": 1, "text": ""}],
                        }
                    )
                    + "\n"
                )

            ds_text = _load_dataset(
                prepared_texts=str(texts_path),
                task_set="text-only-v1",
                parquet_path=str(pq_path),
            )
            self.assertEqual([s.id for s in ds_text], ["keep-1"])
            self.assertEqual(len(ds_text[0].metadata["criteria"]), 2)
            # Page 1 must appear before Page 2 even though JSONL listed page 2 first.
            self.assertLess(ds_text[0].input.index("--- Page 1 ---"), ds_text[0].input.index("--- Page 2 ---"))

            ds_all = _load_dataset(
                prepared_texts=str(texts_path),
                task_set="all",
                parquet_path=str(pq_path),
            )
            self.assertEqual(len(ds_all), 2)


class IntegrationTests(unittest.TestCase):
    def test_all_pass_mean_pass_empty_shortcut_and_unparsed_exclusion(self):
        samples = [
            Sample(
                id="t1",
                input="Doc 1",
                target="2 rubric criteria",
                metadata={
                    "task_prompt": "Q1",
                    "criteria": [{"id": "r1", "text": "C1"}, {"id": "r2", "text": "C2"}],
                },
            ),
            Sample(
                id="t2",
                input="Doc 2",
                target="2 rubric criteria",
                metadata={
                    "task_prompt": "Q2",
                    "criteria": [{"id": "r1", "text": "C1"}, {"id": "r2", "text": "C2"}],
                },
            ),
            Sample(
                id="t3",
                input="Doc 3",
                target="2 rubric criteria",
                metadata={
                    "task_prompt": "Q3",
                    "criteria": [{"id": "r1", "text": "C1"}, {"id": "r2", "text": "C2"}],
                },
            ),
            Sample(
                id="t4",
                input="Doc 4",
                target="1 rubric criterion",
                metadata={
                    "task_prompt": "Q4",
                    "criteria": [{"id": "r1", "text": "C1"}],
                },
            ),
        ]
        target = get_model(
            "mockllm/target",
            custom_outputs=[
                ModelOutput.from_content("mockllm", "Full answer 1"),
                ModelOutput.from_content("mockllm", "Partial answer 2"),
                ModelOutput.from_content("mockllm", ""),  # empty -> skips judge, scores 0
                ModelOutput.from_content("mockllm", "Answer 4 with unparseable judge"),
            ],
        )
        grader_outputs = [
            '{"score": "1", "rationale": "ok"}',
            '{"score": "1", "rationale": "ok"}',
            '{"score": "1", "rationale": "ok"}',
            '{"score": "0", "rationale": "missed"}',
            "bad json 1",
            "bad json 2",
        ]
        grader_calls = []
        it = iter(grader_outputs)

        def _grade(*args, **kwargs):
            grader_calls.append(1)
            return ModelOutput.from_content("mockllm", next(it))

        grader = get_model("mockllm/grader", custom_outputs=_grade)
        task = Task(
            dataset=samples,
            solver=[generate()],
            scorer=gdp_pdf_scorer(judge_max_retries=2, judge_max_concurrent=1),
        )
        with tempfile.TemporaryDirectory(prefix="gdp_pdf_test_") as log_dir:
            logs = inspect_eval(
                task,
                model=target,
                model_roles={"grader": grader},
                display="none",
                max_samples=1,
                log_dir=log_dir,
            )

        # t1: 2 calls (2/2 pass -> all_pass=1, mean_pass=1)
        # t2: 2 calls (1/2 pass -> all_pass=0, mean_pass=0.5)
        # t3: 0 calls (empty -> all_pass=0, mean_pass=0)
        # t4: 2 calls (unparseable x2 -> excluded from all_pass/mean_pass, counted in unparsed_grade_rate)
        self.assertEqual(len(grader_calls), 6)
        metrics = {
            name: m.value
            for score in logs[0].results.scores
            for name, m in score.metrics.items()
        }
        self.assertAlmostEqual(metrics["all_pass"], 1 / 3)
        self.assertAlmostEqual(metrics["mean_pass"], (1.0 + 0.5 + 0.0) / 3)
        self.assertAlmostEqual(metrics["unparsed_grade_rate"], 1 / 4)
        self.assertFalse(math.isnan(metrics["all_pass_stderr"]))


if __name__ == "__main__":
    unittest.main()
