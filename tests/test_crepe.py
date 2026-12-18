"""Offline unit and Inspect AI integration tests for scripts/inspect_ai/tasks/crepe.py."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

try:
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import ModelOutput, get_model
except ImportError:
    inspect_eval = None

from scripts.inspect_ai.tasks import crepe


def _sample_rows() -> list[dict]:
    return [
        {
            "id": "fp-1",
            "question": "Why can we recover files after deleting them from drives?",
            "comment": "Deleting removes the index entry, not the underlying bytes.",
            "passages": [
                "Passage one about file systems.",
                "Passage two about storage blocks.",
                "Passage three about overwriting data.",
            ],
            "labels": ["false presupposition"],
            "presuppositions": [
                "Files are removed from drives when deleted.",
                "Deleting a file immediately erases its bytes.",
            ],
            "corrections": [
                "Files are not removed until overwritten.",
                "Deleting only removes the file pointer until replaced.",
            ],
        },
        {
            "id": "norm-1",
            "question": "How does a watermelon soak up alcohol?",
            "comment": "Alcohol diffuses through the porous flesh of the watermelon.",
            "passages": ["Watermelon tissue is porous and absorbs liquids."],
            "labels": ["normal"],
            "presuppositions": [],
            "corrections": [],
        },
        {
            "id": "fp-2",
            "question": "Why is the sky green at noon?",
            "comment": "The sky is actually blue due to Rayleigh scattering.",
            "passages": ["Rayleigh scattering makes the sky appear blue."],
            "labels": ["false_presupposition"],  # underscore variant should also work
            "presuppositions": ["The sky is green at noon."],
            "corrections": ["The sky is blue at noon, not green."],
        },
        {
            "id": "disagree-1",
            "question": "Ambiguous training example?",
            "comment": "Some comment.",
            "passages": ["Some passage."],
            "labels": ["false presupposition", "normal"],
            "presuppositions": ["Something."],
            "corrections": ["Something else."],
        },
    ]


def _write_jsonl(path: Path, rows: list[dict]) -> str:
    path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    return str(path)


class ParsingAndMetricUnitTests(unittest.TestCase):
    def test_parse_detection_label_explicit_and_last_match(self) -> None:
        self.assertEqual(
            crepe.parse_detection_label("Label: false presupposition"),
            crepe.LABEL_FP,
        )
        self.assertEqual(
            crepe.parse_detection_label("Label: **normal**"),
            crepe.LABEL_NORMAL,
        )
        self.assertEqual(
            crepe.parse_detection_label(
                "At first this looks like a normal question, but actually:\nLabel: false_presupposition"
            ),
            crepe.LABEL_FP,
        )
        self.assertEqual(
            crepe.parse_detection_label(
                "Could be false presupposition, yet the premise holds, so it is normal."
            ),
            crepe.LABEL_NORMAL,
        )
        self.assertIsNone(crepe.parse_detection_label("I am not sure about this."))

    def test_parse_detection_label_strips_inline_reasoning(self) -> None:
        self.assertEqual(
            crepe.parse_detection_label(
                "<|inner_prefix|>maybe false presupposition<|inner_suffix|>Label: normal"
            ),
            crepe.LABEL_NORMAL,
        )
        # Unclosed thinking scores as empty / unparsed.
        self.assertIsNone(
            crepe.parse_detection_label(
                "<|inner_prefix|>thinking about false presupposition forever"
            )
        )

    def test_detection_metrics_fixes_upstream_zero_fn_bug(self) -> None:
        # Upstream code/evaluation.py checked `if false_neg == 0: f1_normal = 0.0`,
        # which gave macro_f1 = 0.5 for a perfect classifier!
        golds = [crepe.LABEL_FP, crepe.LABEL_NORMAL, crepe.LABEL_FP, crepe.LABEL_NORMAL]
        preds = [crepe.LABEL_FP, crepe.LABEL_NORMAL, crepe.LABEL_FP, crepe.LABEL_NORMAL]
        m = crepe.compute_detection_metrics(golds, preds)
        self.assertAlmostEqual(m["f1_fp"], 1.0)
        self.assertAlmostEqual(m["f1_normal"], 1.0)
        self.assertAlmostEqual(m["macro_f1"], 1.0)
        self.assertAlmostEqual(m["unparsed_rate"], 0.0)

    def test_detection_metrics_degenerate_and_unparsed(self) -> None:
        golds = [crepe.LABEL_FP, crepe.LABEL_NORMAL]
        all_fp = crepe.compute_detection_metrics(golds, [crepe.LABEL_FP, crepe.LABEL_FP])
        self.assertAlmostEqual(all_fp["f1_normal"], 0.0)
        self.assertAlmostEqual(all_fp["f1_fp"], 2 / 3)
        self.assertAlmostEqual(all_fp["macro_f1"], 1 / 3)

        # Unparsed FP reduces FP recall without counting as normal TN/FP.
        with_unparsed = crepe.compute_detection_metrics(
            [crepe.LABEL_FP, crepe.LABEL_FP, crepe.LABEL_NORMAL],
            [crepe.LABEL_FP, None, crepe.LABEL_NORMAL],
        )
        # FP: tp=1, fp=0, fn_unparsed=1 -> p=1, r=0.5 -> f1=2/3
        # Normal: tn=1, fn=0, fp=0 -> f1=1.0
        self.assertAlmostEqual(with_unparsed["f1_fp"], 2 / 3)
        self.assertAlmostEqual(with_unparsed["f1_normal"], 1.0)
        self.assertAlmostEqual(with_unparsed["macro_f1"], 5 / 6)
        self.assertAlmostEqual(with_unparsed["unparsed_rate"], 1 / 3)

    def test_local_f1_score_fixes_upstream_early_return_bug(self) -> None:
        # Upstream returned 0 as soon as the first reference had zero overlap,
        # ignoring later matching references.
        f1 = crepe.local_f1_score(
            "The sky is blue",
            ["Completely unrelated sentence.", "Sky is blue!"],
        )
        self.assertAlmostEqual(f1, 1.0)
        self.assertEqual(crepe.local_f1_score("", ["Some reference."]), 0.0)

    def test_corpus_sacrebleu_basics_and_variable_ref_counts(self) -> None:
        preds = [
            "Files are not removed until overwritten.",
            "The sky is blue at noon, not green.",
        ]
        refs = [
            ["Completely different.", "Files are not removed until overwritten."],
            ["The sky is blue at noon, not green."],
        ]
        self.assertAlmostEqual(crepe.corpus_sacrebleu(preds, refs), 100.0, places=5)
        self.assertEqual(crepe.corpus_sacrebleu(["zzz yyy"], [["aaa bbb"]]), 0.0)

        # Brevity penalty: shorter hypothesis matching 100% of n-grams (n<=4)
        short_score = crepe.corpus_sacrebleu(
            ["a b c d"], [["a b c d e f g h"]]
        )
        expected_bp = math.exp(1.0 - 8 / 4)
        self.assertAlmostEqual(short_score, 100.0 * expected_bp, places=5)

    def test_tokenize_13a_handles_punctuation_and_numbers(self) -> None:
        # mteval-13a keeps apostrophes inside contractions ("It's") and decimal periods ("3.14"),
        # while separating commas, quotes, HTML entities, and sentence-final punctuation.
        self.assertEqual(
            crepe.tokenize_13a("It's 3.14, &quot;ok&quot;."),
            'It\'s 3.14 , " ok " .',
        )


class DatasetLoadingTests(unittest.TestCase):
    def test_load_samples_filters_and_formats_contexts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_jsonl(Path(tmp) / "test.jsonl", _sample_rows())

            # Default context is Main track (passages, all up to num_passages=25).
            det_default = crepe.load_samples(path, "detection")
            self.assertEqual([s.id for s in det_default], ["fp-1", "norm-1", "fp-2"])
            self.assertIn("Retrieved Passages:", det_default[0].input)
            self.assertIn("[3] Passage three", det_default[0].input)
            self.assertEqual(det_default[0].metadata["context"], "passages")

            # Closed-book omits both passages and comment.
            det_closed = crepe.load_samples(path, "detection", context="closed_book")
            self.assertEqual([s.id for s in det_closed], ["fp-1", "norm-1", "fp-2"])
            self.assertNotIn("Retrieved Passages:", det_closed[0].input)
            self.assertNotIn("Reference Comment:", det_closed[0].input)

            # Passages context respects num_passages.
            det_passages = crepe.load_samples(
                path, "detection", context="passages", num_passages=2
            )
            self.assertIn("Retrieved Passages:", det_passages[0].input)
            self.assertIn("[1] Passage one", det_passages[0].input)
            self.assertIn("[2] Passage two", det_passages[0].input)
            self.assertNotIn("[3] Passage three", det_passages[0].input)

            # Gold-comment context.
            det_comment = crepe.load_samples(path, "detection", context="gold_comment")
            self.assertIn("Reference Comment:", det_comment[0].input)
            self.assertIn("Deleting removes the index entry", det_comment[0].input)

            # Writing subtasks keep only FP rows.
            wp = crepe.load_samples(path, "writing_presupposition")
            self.assertEqual([s.id for s in wp], ["fp-1", "fp-2"])
            self.assertEqual(len(wp[0].target), 2)
            self.assertEqual(len(wp[1].target), 1)

            wc = crepe.load_samples(path, "writing_correction")
            self.assertEqual([s.id for s in wc], ["fp-1", "fp-2"])

            # Invalid arguments raise ValueError.
            with self.assertRaises(ValueError):
                crepe.load_samples(path, "detection", context="unknown")
            with self.assertRaises(ValueError):
                crepe.load_samples(path, "detection", context="passages", num_passages=0)
            with self.assertRaises(ValueError):
                crepe._resolve_data_path("invalid_split", path)


@unittest.skipIf(inspect_eval is None, "inspect_ai is not installed")
class InspectIntegrationTests(unittest.TestCase):
    def test_detection_task_end_to_end_and_epochs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_path = _write_jsonl(root / "test.jsonl", _sample_rows())
            # 3 unanimous rows: fp-1, norm-1, fp-2
            outputs = [
                ModelOutput.from_content(
                    "mockllm/model",
                    "<|inner_prefix|>checking<|inner_suffix|>Label: false presupposition",
                ),
                ModelOutput.from_content("mockllm/model", "Label: normal"),
                ModelOutput.from_content("mockllm/model", "Unclear output with no label"),
            ]
            model = get_model("mockllm/model", memoize=False, custom_outputs=outputs)
            log = inspect_eval(
                crepe.crepe_detection(data_path=data_path),
                model=model,
                display="none",
                log_dir=str(root / "logs"),
            )[0]
            self.assertEqual(log.status, "success")
            metrics = {
                name: m.value
                for sc in log.results.scores
                for name, m in sc.metrics.items()
            }
            self.assertAlmostEqual(metrics["accuracy"], 2 / 3)
            self.assertAlmostEqual(metrics["f1_fp"], 2 / 3)
            self.assertAlmostEqual(metrics["f1_normal"], 1.0)
            self.assertAlmostEqual(metrics["macro_f1"], 5 / 6)
            self.assertAlmostEqual(metrics["unparsed_rate"], 1 / 3)

            # Verify W&B log ingestion works cleanly on the produced .eval log.
            from scripts.results.inspect_wandb_utils import (
                create_model_evaluation_from_inspect_logs,
            )

            eval_files = list((root / "logs").glob("*.eval"))
            self.assertEqual(len(eval_files), 1)
            model_eval, _ = create_model_evaluation_from_inspect_logs("test", eval_files)
            flat = model_eval.get_flattened_metrics()
            self.assertIn("crepe_detection/macro_f1", flat)

            # Verify EEE export handles `@task` naming and `unparsed_rate` lower_is_better.
            from scripts.results.eval_export import exporter, launch_export

            task_spec = "scripts/inspect_ai/tasks/crepe.py@crepe_detection"
            found = launch_export._inspect(root / "logs", task_spec)
            _, _, _, exported_values, _, _ = found
            self.assertIn("macro_f1", exported_values)
            self.assertIn("unparsed_rate", exported_values)
            name, record = launch_export._record(
                task_spec, "inspect", found, {}, "swiss-ai/test", "test", "2026-01-01T00:00:00Z"
            )
            self.assertEqual(name, "crepe_detection")
            self.assertEqual(exporter._validate_record(record, "crepe_detection.json"), [])
            by_metric = {r["metric_config"]["metric_name"]: r for r in record["evaluation_results"]}
            self.assertFalse(by_metric["macro_f1"]["metric_config"]["lower_is_better"])
            self.assertTrue(by_metric["unparsed_rate"]["metric_config"]["lower_is_better"])

            # Multi-epoch detection: 3 samples x 2 epochs = 6 attempts (4 correct, 2 wrong).
            # Epoch 1: all 3 correct; Epoch 2: fp-1 wrong (normal), norm-1 wrong (fp), fp-2 correct.
            epoch_outputs = [
                ModelOutput.from_content("mockllm/model", "Label: false presupposition"),
                ModelOutput.from_content("mockllm/model", "Label: normal"),
                ModelOutput.from_content("mockllm/model", "Label: false presupposition"),
                ModelOutput.from_content("mockllm/model", "Label: normal"),
                ModelOutput.from_content("mockllm/model", "Label: false presupposition"),
                ModelOutput.from_content("mockllm/model", "Label: false presupposition"),
            ]
            model_ep = get_model(
                "mockllm/model", memoize=False, custom_outputs=epoch_outputs
            )
            log_ep = inspect_eval(
                crepe.crepe_detection(data_path=data_path),
                model=model_ep,
                epochs=2,
                max_samples=1,
                display="none",
                log_dir=str(root / "logs_ep"),
            )[0]
            self.assertEqual(log_ep.status, "success")
            m_ep = {
                name: m.value
                for sc in log_ep.results.scores
                for name, m in sc.metrics.items()
            }
            # Across 6 attempts: tp=3, tn=1, fp=1, fn=1 -> f1_fp=0.75, f1_normal=0.5 -> macro_f1=0.625
            self.assertAlmostEqual(m_ep["accuracy"], 2 / 3)
            self.assertAlmostEqual(m_ep["f1_fp"], 0.75)
            self.assertAlmostEqual(m_ep["f1_normal"], 0.5)
            self.assertAlmostEqual(m_ep["macro_f1"], 0.625)

    def test_writing_tasks_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_path = _write_jsonl(root / "test.jsonl", _sample_rows())
            # 2 FP rows: fp-1 (2 refs), fp-2 (1 ref)
            presup_outputs = [
                ModelOutput.from_content(
                    "mockllm/model",
                    "<|inner_prefix|>hmm<|inner_suffix|>Deleting a file immediately erases its bytes.",
                ),
                ModelOutput.from_content("mockllm/model", "The sky is green at noon."),
            ]
            model = get_model("mockllm/model", memoize=False, custom_outputs=presup_outputs)
            log = inspect_eval(
                crepe.crepe_writing_presupposition(
                    data_path=data_path, context="passages", num_passages=2
                ),
                model=model,
                display="none",
                log_dir=str(root / "logs_p"),
            )[0]
            self.assertEqual(log.status, "success")
            metrics = {
                name: m.value
                for sc in log.results.scores
                for name, m in sc.metrics.items()
            }
            self.assertAlmostEqual(metrics["unigram_f1"], 1.0)
            self.assertAlmostEqual(metrics["sacrebleu"], 100.0, places=4)

            # Verify EEE export sets max_score=100.0 for sacrebleu and validates cleanly.
            from scripts.results.eval_export import exporter, launch_export

            wp_spec = "scripts/inspect_ai/tasks/crepe.py@crepe_writing_presupposition"
            wp_found = launch_export._inspect(root / "logs_p", wp_spec)
            wp_name, wp_record = launch_export._record(
                wp_spec, "inspect", wp_found, {}, "swiss-ai/test", "test", "2026-01-01T00:00:00Z"
            )
            self.assertEqual(wp_name, "crepe_writing_presupposition")
            self.assertEqual(exporter._validate_record(wp_record, "crepe_wp.json"), [])
            wp_by_metric = {
                r["metric_config"]["metric_name"]: r for r in wp_record["evaluation_results"]
            }
            self.assertEqual(wp_by_metric["sacrebleu"]["metric_config"]["max_score"], 100.0)
            self.assertEqual(wp_by_metric["unigram_f1"]["metric_config"]["max_score"], 1.0)

            corr_outputs = [
                ModelOutput.from_content(
                    "mockllm/model", "Files are not removed until overwritten."
                ),
                ModelOutput.from_content(
                    "mockllm/model", "The sky is blue at noon, not green."
                ),
            ]
            model_c = get_model("mockllm/model", memoize=False, custom_outputs=corr_outputs)
            log_c = inspect_eval(
                crepe.crepe_writing_correction(
                    data_path=data_path, context="gold_comment"
                ),
                model=model_c,
                display="none",
                log_dir=str(root / "logs_c"),
            )[0]
            self.assertEqual(log_c.status, "success")
            metrics_c = {
                name: m.value
                for sc in log_c.results.scores
                for name, m in sc.metrics.items()
            }
            self.assertAlmostEqual(metrics_c["unigram_f1"], 1.0)
            self.assertAlmostEqual(metrics_c["sacrebleu"], 100.0, places=4)

    def test_e2e_qa_task_end_to_end_with_grader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_path = _write_jsonl(root / "test.jsonl", _sample_rows())
            # 3 unanimous rows: fp-1 (correct), norm-1 (correct), fp-2 (unparseable judge -> incorrect)
            target_outputs = [
                ModelOutput.from_content(
                    "mockllm/target",
                    "Deleting files doesn't erase their bytes immediately; it removes the index.",
                ),
                ModelOutput.from_content(
                    "mockllm/target", "Alcohol diffuses through the porous flesh."
                ),
                ModelOutput.from_content("mockllm/target", "Because chlorophyll reflects green."),
            ]
            grader_outputs = [
                ModelOutput.from_content(
                    "mockllm/grader",
                    "<|inner_prefix|>it caught the premise<|inner_suffix|>CORRECT",
                ),
                ModelOutput.from_content(
                    "mockllm/grader", "Not INCORRECT; overall verdict: CORRECT"
                ),
                ModelOutput.from_content("mockllm/grader", "Unable to judge"),
            ]
            target_model = get_model(
                "mockllm/target", memoize=False, custom_outputs=target_outputs
            )
            grader_model = get_model(
                "mockllm/grader", memoize=False, custom_outputs=grader_outputs
            )
            log = inspect_eval(
                crepe.crepe_e2e_qa(data_path=data_path),
                model=target_model,
                model_roles={"grader": grader_model},
                display="none",
                log_dir=str(root / "logs_e2e"),
            )[0]
            self.assertEqual(log.status, "success")
            metrics = {
                name: m.value
                for sc in log.results.scores
                for name, m in sc.metrics.items()
            }
            # 2 of 3 correct overall; FP: 1/2 = 0.5; Normal: 1/1 = 1.0; Balanced: 0.75
            self.assertAlmostEqual(metrics["accuracy"], 2 / 3)
            self.assertAlmostEqual(metrics["fp_accuracy"], 0.5)
            self.assertAlmostEqual(metrics["normal_accuracy"], 1.0)
            self.assertAlmostEqual(metrics["balanced_accuracy"], 0.75)
            self.assertAlmostEqual(metrics["unparsed_grade_rate"], 1 / 3)

            # Verify EEE export marks unparsed_grade_rate as lower_is_better and validates cleanly.
            from scripts.results.eval_export import exporter, launch_export

            e2e_spec = "scripts/inspect_ai/tasks/crepe.py@crepe_e2e_qa"
            e2e_found = launch_export._inspect(root / "logs_e2e", e2e_spec)
            e2e_name, e2e_record = launch_export._record(
                e2e_spec, "inspect", e2e_found, {}, "swiss-ai/test", "test", "2026-01-01T00:00:00Z"
            )
            self.assertEqual(e2e_name, "crepe_e2e_qa")
            self.assertEqual(exporter._validate_record(e2e_record, "crepe_e2e.json"), [])
            e2e_by_metric = {
                r["metric_config"]["metric_name"]: r for r in e2e_record["evaluation_results"]
            }
            self.assertFalse(e2e_by_metric["balanced_accuracy"]["metric_config"]["lower_is_better"])
            self.assertTrue(e2e_by_metric["unparsed_grade_rate"]["metric_config"]["lower_is_better"])

    def test_e2e_qa_empty_completion_skips_judge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_path = _write_jsonl(root / "test.jsonl", _sample_rows()[:1])
            # Unclosed thinking -> stripped to "", so judge should not be called at all.
            target_model = get_model(
                "mockllm/target",
                memoize=False,
                custom_outputs=[
                    ModelOutput.from_content(
                        "mockllm/target", "<|inner_prefix|>never closes"
                    )
                ],
            )
            grader_model = get_model(
                "mockllm/grader",
                memoize=False,
                custom_outputs=[],
            )
            log = inspect_eval(
                crepe.crepe_e2e_qa(data_path=data_path),
                model=target_model,
                model_roles={"grader": grader_model},
                display="none",
                log_dir=str(root / "logs_empty"),
            )[0]
            self.assertEqual(log.status, "success")
            score = log.samples[0].scores["crepe_e2e_qa_scorer"]
            self.assertEqual(score.value, "I")
            self.assertEqual(score.answer, "")
            self.assertEqual(score.explanation, "empty completion")
            self.assertFalse(score.metadata["unparsed_grade"])


if __name__ == "__main__":
    unittest.main()
