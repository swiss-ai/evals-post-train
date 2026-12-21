"""AA-Omniscience v1.1 task (scripts/inspect_ai/tasks/aa_omniscience.py): unit and
mockllm end-to-end integration tests for AA's verbatim A/B/C/D grader parsing,
inline reasoning stripping, empty-answer NOT_ATTEMPTED shortcut, CSV loading,
unparsed-grade tracking, and AA's metrics (omniscience_accuracy, omniscience_index,
hallucination_rate, non_hallucination_rate).
"""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageSystem, ModelOutput, get_model
from inspect_ai.scorer import CORRECT, INCORRECT, NOANSWER, PARTIAL, SampleScore, Score
from inspect_ai.solver import generate

from scripts.inspect_ai.tasks.aa_omniscience import (
    _load_dataset,
    hallucination_rate,
    non_hallucination_rate,
    omniscience_accuracy,
    omniscience_index,
    omniscience_scorer,
    omniscience_system_prompt,
    parse_letter,
    strip_reasoning,
    unparsed_grade_rate,
)


def _scores(*values: str) -> list[SampleScore]:
    return [SampleScore(score=Score(value=v)) for v in values]


class OmniscienceMetricsTests(unittest.TestCase):
    def test_omniscience_accuracy_treats_partial_as_zero(self):
        # 2 correct, 1 partial, 1 incorrect, 1 not-attempted -> strict accuracy is 2/5 = 0.4
        scores = _scores(CORRECT, CORRECT, PARTIAL, INCORRECT, NOANSWER)
        self.assertAlmostEqual(omniscience_accuracy()(scores), 0.4)

    def test_all_correct_is_100(self):
        scores = _scores(CORRECT, CORRECT, CORRECT)
        self.assertEqual(omniscience_index()(scores), 100.0)

    def test_all_incorrect_is_minus_100(self):
        scores = _scores(INCORRECT, INCORRECT)
        self.assertEqual(omniscience_index()(scores), -100.0)

    def test_partial_and_noanswer_count_toward_total_but_not_the_numerator(self):
        scores = _scores(CORRECT, CORRECT, INCORRECT, PARTIAL, NOANSWER)
        self.assertEqual(omniscience_index()(scores), 20.0)

    def test_empty_scores_is_zero_not_a_divide_by_zero(self):
        self.assertEqual(omniscience_index()([]), 0.0)
        self.assertEqual(omniscience_accuracy()([]), 0.0)

    def test_excludes_correct_from_hallucination_denominator(self):
        scores = _scores(CORRECT, CORRECT, CORRECT, INCORRECT)
        self.assertEqual(hallucination_rate()(scores), 1.0)

    def test_abstaining_lowers_hallucination_rate(self):
        scores = _scores(INCORRECT, NOANSWER, NOANSWER, NOANSWER)
        self.assertEqual(hallucination_rate()(scores), 0.25)
        self.assertEqual(non_hallucination_rate()(scores), 0.75)

    def test_all_correct_has_zero_hallucination_and_one_non_hallucination(self):
        scores = _scores(CORRECT, CORRECT)
        self.assertEqual(hallucination_rate()(scores), 0.0)
        self.assertEqual(non_hallucination_rate()(scores), 1.0)

    def test_unparsed_scores_are_excluded_from_metrics_and_tracked(self):
        scores = [
            SampleScore(score=Score(value=CORRECT, metadata={"grade_parsed": True})),
            SampleScore(score=Score(value=INCORRECT, metadata={"grade_parsed": True})),
            SampleScore(score=Score(value=NOANSWER, metadata={"grade_parsed": False})),
        ]
        self.assertAlmostEqual(omniscience_accuracy()(scores), 0.5)
        self.assertAlmostEqual(omniscience_index()(scores), 0.0)
        self.assertAlmostEqual(unparsed_grade_rate()(scores), 1 / 3)


class GradeParsingAndReasoningTests(unittest.TestCase):
    def test_parses_single_letters_with_light_formatting(self):
        self.assertEqual(parse_letter("A"), "A")
        self.assertEqual(parse_letter('  "B".  '), "B")
        self.assertEqual(parse_letter("**C**"), "C")
        self.assertEqual(parse_letter("D)"), "D")

    def test_parses_letter_with_matching_label_or_bare_label(self):
        self.assertEqual(parse_letter("A: CORRECT"), "A")
        self.assertEqual(parse_letter("B: INCORRECT"), "B")
        self.assertEqual(parse_letter("C - PARTIAL_ANSWER"), "C")
        self.assertEqual(parse_letter("NOT_ATTEMPTED"), "D")

    def test_rejects_mismatched_letter_and_label_or_prose(self):
        self.assertIsNone(parse_letter("A: INCORRECT"))
        self.assertIsNone(parse_letter("The answer is probably correct."))

    def test_strips_inline_reasoning_before_parsing(self):
        self.assertEqual(parse_letter("<think>Let me check... looks wrong.</think>\nB"), "B")
        self.assertEqual(parse_letter("<|inner_prefix|>hmm<|inner_suffix|>A"), "A")
        self.assertIsNone(parse_letter("<think>never closed A"))
        self.assertEqual(strip_reasoning("<think>truncated"), "")


class DatasetLoadingTests(unittest.TestCase):
    def test_loads_csv_with_domain_and_subtopic_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "omniscience.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["question_id", "domain", "topic", "subtopic", "question", "answer"]
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "question_id": "1",
                        "domain": "Science",
                        "topic": "Physics",
                        "subtopic": "Optics",
                        "question": "Speed of light?",
                        "answer": "299792458 m/s",
                    }
                )
            ds = _load_dataset(dataset_version="v1.1", csv_path=str(csv_path))
            self.assertEqual(len(ds), 1)
            self.assertEqual(ds[0].id, "1")
            self.assertEqual(ds[0].metadata["domain"], "Science")
            self.assertEqual(ds[0].metadata["subtopic"], "Optics")


def _run_eval(target_replies: list[str], grader_replies: list[str], max_retries: int = 2):
    n = len(target_replies)
    dataset = [
        Sample(
            input=f"question {i}",
            target="the answer",
            id=str(i),
            metadata={"domain": "History", "subtopic": "Modern"},
        )
        for i in range(n)
    ]
    target_model = get_model(
        "mockllm/target",
        custom_outputs=[ModelOutput.from_content("mockllm", text) for text in target_replies],
    )
    grader_calls = []
    grader_iter = iter(grader_replies)

    def _next_grade(*args, **kwargs):
        grader_calls.append((args, kwargs))
        return ModelOutput.from_content("mockllm", next(grader_iter))

    grader_model = get_model("mockllm/grader", custom_outputs=_next_grade)
    task = Task(
        dataset=dataset,
        solver=[omniscience_system_prompt(), generate()],
        scorer=omniscience_scorer(judge_max_retries=max_retries),
    )
    with tempfile.TemporaryDirectory(prefix="omniscience_test_") as log_dir:
        logs = inspect_eval(
            task,
            model=target_model,
            model_roles={"grader": grader_model},
            display="none",
            max_samples=1,
            log_dir=log_dir,
        )
        first_messages = [list(s.messages) for s in (logs[0].samples or [])]
    metrics: dict[str, float] = {}
    for score in logs[0].results.scores:
        metrics.update({name: m.value for name, m in score.metrics.items()})
    return first_messages, metrics, len(grader_calls)


class IntegrationTests(unittest.TestCase):
    def test_metrics_and_system_prompt_on_asymmetric_distribution(self):
        # 2 A (correct), 1 C (partial), 1 B (incorrect), 1 D (not attempted)
        sample_messages, metrics, n_calls = _run_eval(
            ["ans"] * 5,
            ["A", "A", "C", "B", "D"],
        )
        self.assertEqual(n_calls, 5)
        self.assertAlmostEqual(metrics["omniscience_accuracy"], 0.4)
        self.assertAlmostEqual(metrics["accuracy"], 0.5)  # Inspect counts PARTIAL as 0.5
        self.assertAlmostEqual(metrics["omniscience_index"], 20.0)  # 100*(2-1)/5
        self.assertAlmostEqual(metrics["hallucination_rate"], 1 / 3)  # 1/(1+1+1)
        self.assertAlmostEqual(metrics["non_hallucination_rate"], 2 / 3)
        self.assertEqual(metrics["unparsed_grade_rate"], 0.0)
        # Verify AA's domain/subtopic system prompt was injected as the first message.
        first_msg = sample_messages[0][0]
        self.assertIsInstance(first_msg, ChatMessageSystem)
        self.assertIn("History", first_msg.text)
        self.assertIn("Modern", first_msg.text)

    def test_empty_and_unclosed_thinking_skip_judge_as_not_attempted(self):
        _, metrics, n_calls = _run_eval(
            ["<think>real answer</think>42", "", "<think>cut off mid thought"],
            ["A"],
        )
        self.assertEqual(n_calls, 1)
        self.assertAlmostEqual(metrics["omniscience_accuracy"], 1 / 3)
        self.assertEqual(metrics["hallucination_rate"], 0.0)
        self.assertEqual(metrics["non_hallucination_rate"], 1.0)

    def test_retries_unparseable_judge_output_and_records_unparsed_rate(self):
        _, metrics, n_calls = _run_eval(
            ["ans1", "ans2"],
            ["gibberish", "A", "still bad", "also bad"],
            max_retries=2,
        )
        self.assertEqual(n_calls, 4)
        self.assertEqual(metrics["omniscience_accuracy"], 1.0)
        self.assertEqual(metrics["unparsed_grade_rate"], 0.5)


class EeeExportBoundsTests(unittest.TestCase):
    def test_launch_export_handles_omniscience_and_hle_metrics(self):
        from scripts.results.eval_export import launch_export

        with tempfile.TemporaryDirectory() as tmp:
            dummy = Path(tmp) / "run.eval"
            dummy.write_text("", encoding="utf-8")
            _, rec = launch_export._record(
                "scripts/inspect_ai/tasks/aa_omniscience.py",
                "inspect",
                (
                    dummy,
                    "inspect_ai",
                    "0.3.283",
                    {
                        "omniscience_accuracy": 0.4,
                        "omniscience_index": -15.0,
                        "hallucination_rate": 0.25,
                        "calibration_error": 0.1,
                    },
                    300,
                    {},
                ),
                {"launch_framework": "inspect"},
                "swiss-ai/test-model",
                "test-model",
                "2026-12-21T00:00:00Z",
            )
        by_name = {r["metric_config"]["metric_name"]: r["metric_config"] for r in rec["evaluation_results"]}
        self.assertEqual(by_name["omniscience_index"]["min_score"], -100.0)
        self.assertEqual(by_name["omniscience_index"]["max_score"], 100.0)
        self.assertFalse(by_name["omniscience_index"]["lower_is_better"])
        self.assertTrue(by_name["hallucination_rate"]["lower_is_better"])
        self.assertTrue(by_name["calibration_error"]["lower_is_better"])

    def test_inspect_file_loader_imports_aa_omniscience(self):
        # Inspect AI's `inspect eval <path>` uses load_module without inserting into sys.modules;
        # verify the module executes cleanly under that loader (e.g. no @dataclass + future annotations crash).
        from inspect_ai._util.module import load_module

        path = Path(__file__).resolve().parents[1] / "scripts" / "inspect_ai" / "tasks" / "aa_omniscience.py"
        mod = load_module(path)
        self.assertTrue(callable(getattr(mod, "aa_omniscience", None)))


if __name__ == "__main__":
    unittest.main()
