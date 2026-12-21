"""Offline unit and mockllm integration tests for HLE-Diamond
(scripts/inspect_ai/tasks/hle_diamond.py).
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageSystem, ModelOutput, get_model
from inspect_ai.solver import generate

from scripts.inspect_ai.tasks.hle_diamond import (
    SYSTEM_EXACT_ANSWER,
    SYSTEM_MC,
    _build_dataset,
    compute_calibration_error,
    filter_rows,
    hle_diamond_scorer,
    hle_system_prompt,
    parse_judgment,
    system_prompt_for,
)


class PromptAndParsingTests(unittest.TestCase):
    def test_by_type_uses_exact_answer_for_exact_match_and_mc_otherwise(self):
        self.assertEqual(system_prompt_for("exactMatch", "by_type"), SYSTEM_EXACT_ANSWER)
        self.assertEqual(system_prompt_for("multipleChoice", "by_type"), SYSTEM_MC)
        self.assertEqual(system_prompt_for("exactMatch", "unified"), SYSTEM_MC)

    def test_parse_judgment_accepts_json_with_fences_and_reasoning(self):
        raw = (
            "<think>checking answer</think>\n"
            "```json\n"
            '{"extracted_final_answer": "42", "reasoning": "Exact match.", "correct": "yes", "confidence": 90}\n'
            "```"
        )
        parsed = parse_judgment(raw)
        self.assertEqual(parsed["correct"], "yes")
        self.assertEqual(parsed["extracted_final_answer"], "42")
        self.assertEqual(parsed["confidence"], 90)

    def test_parse_judgment_rejects_bad_confidence_or_verdict(self):
        with self.assertRaises(ValueError):
            parse_judgment('{"extracted_final_answer": "42", "reasoning": "ok", "correct": "maybe", "confidence": 50}')
        with self.assertRaises(ValueError):
            parse_judgment('{"extracted_final_answer": "42", "reasoning": "ok", "correct": "yes", "confidence": 105}')
        with self.assertRaises(ValueError):
            parse_judgment("no json here")

    def test_calibration_error_requires_two_bins_and_computes_rms(self):
        self.assertTrue(math.isnan(compute_calibration_error([0.5] * 10, [1.0] * 10, beta=100)))
        # 200 items: first 100 have conf=0.2, corr=0.0 -> diff=0.2; official formula skips last bin.
        confs = [0.2] * 100 + [0.9] * 100
        corrs = [0.0] * 100 + [1.0] * 100
        expected = math.sqrt((100 / 200) * (0.2**2))
        self.assertAlmostEqual(compute_calibration_error(confs, corrs, beta=100), expected, places=6)


class DatasetTests(unittest.TestCase):
    def test_filter_task_set_and_parquet_loading(self):
        rows = [
            {
                "id": "q1",
                "question": "Text question?",
                "image": "",
                "answer": "42",
                "answer_type": "exactMatch",
                "category": "Math",
                "raw_subject": "Algebra",
                "partition": "reasoning",
            },
            {
                "id": "q2",
                "question": "Image question?",
                "image": "data:image/png;base64,AAAA",
                "answer": "B",
                "answer_type": "multipleChoice",
                "category": "Physics",
                "raw_subject": "Optics",
                "partition": "knowledge",
            },
        ]
        self.assertEqual(len(filter_rows(rows, include_multi_modal=False)), 1)
        self.assertEqual(len(filter_rows(rows, include_multi_modal=True)), 2)

        with tempfile.TemporaryDirectory() as tmp:
            pq_path = Path(tmp) / "test.parquet"
            pq.write_table(pa.Table.from_pylist(rows), pq_path)
            ds_text = _build_dataset(include_multi_modal=False, parquet_path=str(pq_path))
            self.assertEqual([s.id for s in ds_text], ["q1"])
            ds_all = _build_dataset(include_multi_modal=True, parquet_path=str(pq_path))
            self.assertEqual([s.id for s in ds_all], ["q1", "q2"])
            self.assertIsInstance(ds_all[1].input, list)
            ds_dropped = _build_dataset(include_multi_modal=True, drop_images=True, parquet_path=str(pq_path))
            self.assertIsInstance(ds_dropped[1].input, str)


class IntegrationTests(unittest.TestCase):
    def test_end_to_end_scoring_partition_metrics_and_empty_shortcut(self):
        samples = [
            Sample(
                id="r1",
                input="Reasoning Q",
                target="42",
                metadata={"question": "Reasoning Q", "answer_type": "exactMatch", "partition": "reasoning"},
            ),
            Sample(
                id="k1",
                input="Knowledge Q",
                target="Paris",
                metadata={"question": "Knowledge Q", "answer_type": "multipleChoice", "partition": "knowledge"},
            ),
            Sample(
                id="k2",
                input="Empty Q",
                target="London",
                metadata={"question": "Empty Q", "answer_type": "exactMatch", "partition": "knowledge"},
            ),
        ]
        target = get_model(
            "mockllm/target",
            custom_outputs=[
                ModelOutput.from_content("mockllm", "<think>work</think>Exact Answer: 42\nConfidence: 80%"),
                ModelOutput.from_content("mockllm", "Answer: Berlin\nConfidence: 60%"),
                ModelOutput.from_content("mockllm", "<think>truncated without closing"),
            ],
        )
        grader_outputs = [
            json.dumps({"extracted_final_answer": "42", "reasoning": "match", "correct": "yes", "confidence": 80}),
            json.dumps({"extracted_final_answer": "Berlin", "reasoning": "wrong", "correct": "no", "confidence": 60}),
        ]
        grader_calls = []
        it = iter(grader_outputs)

        def _grade(*args, **kwargs):
            grader_calls.append(1)
            return ModelOutput.from_content("mockllm", next(it))

        grader = get_model("mockllm/grader", custom_outputs=_grade)
        task = Task(
            dataset=samples,
            solver=[hle_system_prompt(system_policy="by_type"), generate()],
            scorer=hle_diamond_scorer(),
        )
        with tempfile.TemporaryDirectory(prefix="hle_diamond_test_") as log_dir:
            logs = inspect_eval(
                task,
                model=target,
                model_roles={"grader": grader},
                display="none",
                max_samples=1,
                log_dir=log_dir,
            )
            messages_by_id = {s.id: list(s.messages) for s in (logs[0].samples or [])}

        # Empty/unclosed-thinking sample skips the judge.
        self.assertEqual(len(grader_calls), 2)
        metrics = {
            name: m.value
            for score in logs[0].results.scores
            for name, m in score.metrics.items()
        }
        self.assertAlmostEqual(metrics["accuracy"], 1 / 3)
        self.assertAlmostEqual(metrics["reasoning_accuracy"], 1.0)
        self.assertAlmostEqual(metrics["knowledge_accuracy"], 0.0)
        self.assertEqual(metrics["unparsed_grade_rate"], 0.0)
        self.assertTrue(math.isnan(metrics["calibration_error"]))
        # Verify by_type system prompts were applied per answer_type.
        self.assertIsInstance(messages_by_id["r1"][0], ChatMessageSystem)
        self.assertIn("Exact Answer:", messages_by_id["r1"][0].text)
        self.assertIn("Answer: {your chosen answer}", messages_by_id["k1"][0].text)

    def test_inspect_file_loader_imports_hle_diamond(self):
        from inspect_ai._util.module import load_module

        path = Path(__file__).resolve().parents[1] / "scripts" / "inspect_ai" / "tasks" / "hle_diamond.py"
        mod = load_module(path)
        self.assertTrue(callable(getattr(mod, "hle_diamond", None)))


if __name__ == "__main__":
    unittest.main()
