"""Offline tests of scripts/inspect_ai/tasks/musique_full.py, with a local stand-in for upstream metrics."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

try:
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import ModelOutput, get_model
except ImportError:
    inspect_eval = None

REPO = Path(__file__).resolve().parents[1]

# Minimal faithful stand-in for StonyBrookNLP/musique `metrics/` (same API and semantics as commit 922ac98f).
UPSTREAM_STUBS = {
    "metrics/__init__.py": "",
    "metrics/metric.py": """
class Metric:
    def __call__(self, *args, **kwargs):
        raise NotImplementedError
    def get_metric(self, reset=False):
        raise NotImplementedError
    def reset(self):
        raise NotImplementedError
""",
    "metrics/answer.py": """
import collections, re, string
from metrics.metric import Metric

def normalize_answer(s):
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    s = re.sub(r"\\b(a|an|the)\\b", " ", s)
    return " ".join(s.split())

def compute_exact(a_gold, a_pred):
    return int(normalize_answer(a_gold) == normalize_answer(a_pred))

def compute_f1(a_gold, a_pred):
    g, p = normalize_answer(a_gold).split(), normalize_answer(a_pred).split()
    if not g or not p:
        return int(g == p)
    same = sum((collections.Counter(g) & collections.Counter(p)).values())
    if same == 0:
        return 0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)

class AnswerMetric(Metric):
    def __init__(self):
        self.reset()
    def __call__(self, predicted_answer, ground_truth_answers):
        self._em += max(compute_exact(g, predicted_answer) for g in ground_truth_answers)
        self._f1 += max(compute_f1(g, predicted_answer) for g in ground_truth_answers)
        self._n += 1
    def get_metric(self, reset=False):
        out = (self._em / self._n if self._n else 0, self._f1 / self._n if self._n else 0)
        if reset:
            self.reset()
        return out
    def reset(self):
        self._em = 0.0
        self._f1 = 0.0
        self._n = 0
""",
    "metrics/support.py": """
from metrics.metric import Metric

class SupportMetric(Metric):
    def __init__(self):
        self.reset()
    def __call__(self, predicted_support_idxs, gold_support_idxs):
        pred, gold = set(map(int, predicted_support_idxs)), set(map(int, gold_support_idxs))
        if not pred and not gold:
            f1, em = 1.0, 1.0
        else:
            tp = len(pred & gold)
            prec = tp / len(pred) if pred else 0.0
            rec = tp / len(gold) if gold else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            em = 1.0 if pred == gold else 0.0
        self._em += em
        self._f1 += f1
        self._n += 1
    def get_metric(self, reset=False):
        out = (self._em / self._n if self._n else 0, self._f1 / self._n if self._n else 0)
        if reset:
            self.reset()
        return out
    def reset(self):
        self._em = 0.0
        self._f1 = 0.0
        self._n = 0
""",
    "metrics/group.py": """
from metrics.metric import Metric

class GroupMetric(Metric):
    def __init__(self):
        self.reset()
    def get_metric(self, reset=False):
        totals = {"f1": 0.0, "em": 0.0, "suff": 0.0}
        for grp in self.prediction_store.values():
            for k, v in self.compute_question_scores(grp).items():
                totals[k] += v
        n = len(self.prediction_store)
        out = {k: (v / n if n else 0.0) for k, v in totals.items()}
        if reset:
            self.reset()
        return out
""",
    "metrics/group_answer_sufficiency.py": """
from collections import defaultdict
from dataclasses import dataclass, field
from metrics.answer import AnswerMetric
from metrics.group import GroupMetric

@dataclass
class GoldPredictionInstance:
    gold_answers: list | None = None
    predicted_answer: str | None = None
    gold_sufficiencies: list = field(default_factory=list)
    predicted_sufficiencies: list = field(default_factory=list)

class GroupAnswerSufficiencyMetric(GroupMetric):
    def __init__(self):
        self.prediction_store = defaultdict(GoldPredictionInstance)
        self.answer_metric = AnswerMetric()
    def compute_question_scores(self, group):
        assert group.gold_answers is not None and group.predicted_answer is not None
        assert len(group.predicted_sufficiencies) == 2
        self.answer_metric(group.predicted_answer, group.gold_answers)
        em, f1 = self.answer_metric.get_metric(reset=True)
        suff = group.predicted_sufficiencies == group.gold_sufficiencies
        return {"f1": f1 if suff else 0.0, "em": em if suff else 0.0, "suff": float(suff)}
    def __call__(self, predicted_answer, gold_answers, predicted_sufficiency, gold_sufficiency, question_id):
        qid = str(question_id)
        if gold_sufficiency == 1:
            self.prediction_store[qid].predicted_answer = predicted_answer
            self.prediction_store[qid].gold_answers = gold_answers
        self.prediction_store[qid].predicted_sufficiencies.append(predicted_sufficiency)
        self.prediction_store[qid].gold_sufficiencies.append(gold_sufficiency)
    def reset(self):
        self.prediction_store = defaultdict(GoldPredictionInstance)
""",
    "metrics/group_support_sufficiency.py": """
from collections import defaultdict
from dataclasses import dataclass, field
from metrics.group import GroupMetric
from metrics.support import SupportMetric

@dataclass
class GoldPredictionInstance:
    gold_supporting_facts: list = field(default_factory=list)
    predicted_supporting_facts: list = field(default_factory=list)
    gold_sufficiencies: list = field(default_factory=list)
    predicted_sufficiencies: list = field(default_factory=list)

class GroupSupportSufficiencyMetric(GroupMetric):
    def __init__(self):
        self.prediction_store = defaultdict(GoldPredictionInstance)
        self.support_metric = SupportMetric()
    def compute_question_scores(self, group):
        assert len(group.predicted_sufficiencies) == 2
        self.support_metric(group.predicted_supporting_facts, group.gold_supporting_facts)
        em, f1 = self.support_metric.get_metric(reset=True)
        suff = group.predicted_sufficiencies == group.gold_sufficiencies
        return {"f1": f1 if suff else 0.0, "em": em if suff else 0.0, "suff": float(suff)}
    def __call__(self, predicted_supporting_facts, gold_supporting_facts, predicted_sufficiency, gold_sufficiency, question_id):
        qid = str(question_id)
        if gold_sufficiency == 1:
            self.prediction_store[qid].gold_supporting_facts = gold_supporting_facts
            self.prediction_store[qid].predicted_supporting_facts = predicted_supporting_facts
        self.prediction_store[qid].predicted_sufficiencies.append(predicted_sufficiency)
        self.prediction_store[qid].gold_sufficiencies.append(gold_sufficiency)
    def reset(self):
        self.prediction_store = defaultdict(GoldPredictionInstance)
""",
}


def _make_pair(qid: str, question: str, answer: str, aliases: list[str] | None = None) -> list[dict]:
    aliases = aliases or []
    paragraphs_ans = [
        {"idx": 0, "title": "Distractor A", "paragraph_text": "Irrelevant text.", "is_supporting": False},
        {"idx": 1, "title": "Hop 1", "paragraph_text": "First bridge fact.", "is_supporting": True},
        {"idx": 2, "title": "Hop 2", "paragraph_text": f"Second fact with {answer}.", "is_supporting": True},
    ]
    paragraphs_unans = [
        {"idx": 0, "title": "Distractor A", "paragraph_text": "Irrelevant text.", "is_supporting": False},
        {"idx": 1, "title": "Hop 1", "paragraph_text": "First bridge fact.", "is_supporting": True},
        {"idx": 2, "title": "Distractor B", "paragraph_text": "Missing second fact.", "is_supporting": False},
    ]
    return [
        {
            "id": qid,
            "question": question,
            "paragraphs": paragraphs_ans,
            "answer": answer,
            "answer_aliases": aliases,
            "answerable": True,
        },
        {
            "id": qid,
            "question": question,
            "paragraphs": paragraphs_unans,
            "answer": answer,
            "answer_aliases": aliases,
            "answerable": False,
        },
    ]


def _write_fixture(root: Path, rows: list[dict]) -> Path:
    for rel_path, content in UPSTREAM_STUBS.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    data_file = root / "musique_full_v1.0_dev.jsonl"
    data_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return data_file


def _load_task_module():
    # Match Inspect's file loader (`inspect_ai._util.module.load_module`), which does not register
    # the module in `sys.modules` before executing it.
    spec = importlib.util.spec_from_file_location(
        "musique_full_task", REPO / "scripts/inspect_ai/tasks/musique_full.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipIf(inspect_eval is None, "inspect_ai is not installed")
class MuSiQueFullTests(unittest.TestCase):
    def setUp(self):
        self.module = _load_task_module()

    def test_pins_are_full_hashes(self):
        self.assertRegex(self.module.pinned_commit(), r"^[0-9a-f]{40}$")
        self.assertRegex(self.module.REVISION, r"^[0-9a-f]{40}$")
        self.assertRegex(self.module.DATA_SHA256, r"^[0-9a-f]{64}$")

    def test_verify_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.jsonl"
            payload = b'{"id": "x"}\n'
            path.write_bytes(payload)
            expected = hashlib.sha256(payload).hexdigest()
            self.module.verify_sha256(path, expected)
            with self.assertRaises(ValueError):
                self.module.verify_sha256(path, "0" * 64)

    def test_parse_response_variants(self):
        # Standard labeled answerable response with preceding CoT and markdown formatting.
        reply = (
            "Let's trace the two hops carefully.\n"
            "- **Answerable:** Yes\n"
            "- **Supporting paragraphs:** [2, 1, 2, 99]\n"
            '- **Answer:** "Toronto Coach Terminal"\n'
        )
        parsed = self.module.parse_response(reply, num_paragraphs=20)
        self.assertTrue(parsed.predicted_answerable)
        self.assertEqual(parsed.predicted_support_idxs, [1, 2])
        self.assertEqual(parsed.predicted_answer, "Toronto Coach Terminal")
        self.assertFalse(parsed.parse_error)

        # Unanswerable response with inline thinking block stripped.
        reply_unans = (
            "<|inner_prefix|>Answerable: yes\nSupporting paragraphs: 0\nAnswer: Paris<|inner_suffix|>"
            "Answerable: no\nSupporting paragraphs: none\nAnswer: unanswerable"
        )
        parsed_unans = self.module.parse_response(reply_unans, num_paragraphs=20)
        self.assertFalse(parsed_unans.predicted_answerable)
        self.assertEqual(parsed_unans.predicted_support_idxs, [])
        self.assertEqual(parsed_unans.predicted_answer, "")
        self.assertFalse(parsed_unans.parse_error)

        # Unclosed inline thinking or unparseable gibberish -> answerable is None (no free abstention credit).
        unclosed = "<|inner_prefix|>still thinking forever"
        parsed_unclosed = self.module.parse_response(unclosed, num_paragraphs=20)
        self.assertIsNone(parsed_unclosed.predicted_answerable)
        self.assertTrue(parsed_unclosed.parse_error)

        gibberish = "I am not following instructions at all."
        parsed_gibberish = self.module.parse_response(gibberish, num_paragraphs=20)
        self.assertIsNone(parsed_gibberish.predicted_answerable)
        self.assertTrue(parsed_gibberish.parse_error)

        # Bare empty `Answer:` with missing `Answerable:` must also stay None (no free abstention credit).
        empty_answer = "Answer:"
        parsed_empty = self.module.parse_response(empty_answer, num_paragraphs=20)
        self.assertIsNone(parsed_empty.predicted_answerable)
        self.assertTrue(parsed_empty.parse_error)

    def test_load_samples_groups_shuffled_pairs_adjacently(self):
        pair1 = _make_pair("2hop__1_2", "Q1?", "Alpha")
        pair2 = _make_pair("3hop1__3_4_5", "Q2?", "Beta")
        # Interleave in shuffled order (unanswerable first, separated from its twin) like the real JSONL.
        shuffled = [pair1[1], pair2[0], pair2[1], pair1[0]]
        with tempfile.TemporaryDirectory() as tmp:
            data_file = Path(tmp) / "dev.jsonl"
            data_file.write_text("\n".join(json.dumps(r) for r in shuffled) + "\n", encoding="utf-8")
            samples = self.module.load_samples(data_file)
            self.assertEqual(
                [s.id for s in samples],
                ["2hop__1_2__ans", "2hop__1_2__unans", "3hop1__3_4_5__ans", "3hop1__3_4_5__unans"],
            )
            self.assertEqual([s.metadata["hops"] for s in samples], [2, 2, 3, 3])
            sliced = self.module.load_samples(data_file, num_pairs=1)
            self.assertEqual([s.id for s in sliced], ["2hop__1_2__ans", "2hop__1_2__unans"])

    def test_end_to_end_metrics_wandb_and_launch_export(self):
        rows = _make_pair("2hop__10_20", "Who?", "Alice", ["A. Smith"]) + _make_pair("3hop1__30_40_50", "Where?", "Bern")
        # Pair 1: both answerable (exact alias + exact support) and unanswerable (abstain) are right.
        # Pair 2: answerable is right, but unanswerable twin wrongly claims Answerable: yes -> group score 0.
        replies = [
            "Answerable: yes\nSupporting paragraphs: 1, 2\nAnswer: A. Smith",
            "Answerable: no\nSupporting paragraphs: none\nAnswer: unanswerable",
            "Answerable: yes\nSupporting paragraphs: 1, 2\nAnswer: Bern",
            "Answerable: yes\nSupporting paragraphs: 1\nAnswer: Bern",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_file = _write_fixture(root, rows)
            model = get_model(
                "mockllm/model",
                memoize=False,
                custom_outputs=[ModelOutput.from_content("mockllm/model", r) for r in replies],
            )
            task_obj = self.module.musique_full(data_path=str(data_file), upstream_dir=str(root))
            log = inspect_eval(task_obj, model=model, max_samples=1, display="none", log_dir=str(root / "logs"))[0]
            self.assertEqual(log.status, "success")
            # Single EvalScore entry keeps metric names unprefixed in both W&B and EEE export.
            self.assertEqual(len(log.results.scores), 1)
            metrics = {name: m.value for name, m in log.results.scores[0].metrics.items()}
            self.assertAlmostEqual(metrics["answer_f1"], 1.0)
            self.assertAlmostEqual(metrics["answer_em"], 1.0)
            self.assertAlmostEqual(metrics["support_f1"], 1.0)
            self.assertAlmostEqual(metrics["support_em"], 1.0)
            self.assertAlmostEqual(metrics["group_answer_sufficiency_f1"], 0.5)
            self.assertAlmostEqual(metrics["group_support_sufficiency_f1"], 0.5)
            self.assertAlmostEqual(metrics["group_sufficiency_accuracy"], 0.5)
            self.assertAlmostEqual(metrics["truncated_rate"], 0.0)

            # Verify W&B adapter extracts all unprefixed metrics and stratified samples cleanly.
            from scripts.results.inspect_wandb_utils import create_model_evaluation_from_inspect_logs

            eval_files = list((root / "logs").glob("*.eval"))
            model_eval, _ = create_model_evaluation_from_inspect_logs("mock", eval_files)
            wandb_metrics = {m.name: m.score for m in model_eval.tasks[0].metrics}
            self.assertEqual(set(wandb_metrics), set(metrics) | {"input_tokens", "response_length_tokens", "total_tokens"})
            self.assertAlmostEqual(wandb_metrics["group_answer_sufficiency_f1"], 0.5)

            # Verify EEE launch_export reads all metrics with truncated_rate marked lower_is_better.
            from scripts.results.eval_export import launch_export

            found = launch_export._inspect(root / "logs", "scripts/inspect_ai/tasks/musique_full.py")
            _, _, _, exported_values, _, _ = found
            self.assertEqual(set(exported_values), set(metrics) | {"input_tokens", "response_length_tokens", "total_tokens"})
            _, record = launch_export._record(
                "scripts/inspect_ai/tasks/musique_full.py",
                "inspect",
                found,
                {},
                "swiss-ai/test",
                "test",
                "2026-01-01T00:00:00Z",
            )
            by_metric = {r["metric_config"]["metric_name"]: r for r in record["evaluation_results"]}
            self.assertEqual(set(by_metric), set(metrics) | {"Input tokens", "Response length (tokens)", "Total tokens"})
            self.assertTrue(by_metric["truncated_rate"]["metric_config"]["lower_is_better"])
            self.assertFalse(by_metric["group_answer_sufficiency_f1"]["metric_config"]["lower_is_better"])

    def test_truncated_and_unparseable_get_zero_credit_on_unanswerable(self):
        rows = _make_pair("2hop__1_2", "Q1?", "Alpha") + _make_pair("2hop__3_4", "Q2?", "Beta")
        outputs = [
            # Pair 1: answerable right, unanswerable truncated -> must NOT get credit for abstaining.
            ModelOutput.from_content("mockllm/model", "Answerable: yes\nSupporting paragraphs: 1, 2\nAnswer: Alpha"),
            ModelOutput.from_content("mockllm/model", "Answerable: no\nSupporting paragraphs: none\nAnswer: unanswerable", stop_reason="max_tokens"),
            # Pair 2: answerable right, unanswerable gibberish -> must NOT get credit for abstaining.
            ModelOutput.from_content("mockllm/model", "Answerable: yes\nSupporting paragraphs: 1, 2\nAnswer: Beta"),
            ModelOutput.from_content("mockllm/model", "completely unformatted response"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_file = _write_fixture(root, rows)
            model = get_model("mockllm/model", memoize=False, custom_outputs=outputs)
            task_obj = self.module.musique_full(data_path=str(data_file), upstream_dir=str(root))
            log = inspect_eval(task_obj, model=model, max_samples=1, display="none", log_dir=str(root / "logs"))[0]
            self.assertEqual(log.status, "success")
            metrics = {name: m.value for name, m in log.results.scores[0].metrics.items()}
            self.assertAlmostEqual(metrics["answer_f1"], 1.0)
            self.assertAlmostEqual(metrics["group_answer_sufficiency_f1"], 0.0)
            self.assertAlmostEqual(metrics["group_support_sufficiency_f1"], 0.0)
            self.assertAlmostEqual(metrics["group_sufficiency_accuracy"], 0.0)
            self.assertAlmostEqual(metrics["truncated_rate"], 0.25)

    def test_multi_epoch_grouping_and_odd_limit(self):
        rows = _make_pair("2hop__1_2", "Q1?", "Alpha")
        # Inspect runs all samples of epoch 1, then epoch 2 (with max_samples=1).
        outputs = [
            # Epoch 1: both right
            ModelOutput.from_content("mockllm/model", "Answerable: yes\nSupporting paragraphs: 1, 2\nAnswer: Alpha"),
            ModelOutput.from_content("mockllm/model", "Answerable: no\nSupporting paragraphs: none\nAnswer: unanswerable"),
            # Epoch 2: answerable right, unanswerable wrong
            ModelOutput.from_content("mockllm/model", "Answerable: yes\nSupporting paragraphs: 1, 2\nAnswer: Alpha"),
            ModelOutput.from_content("mockllm/model", "Answerable: yes\nSupporting paragraphs: 1, 2\nAnswer: Alpha"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_file = _write_fixture(root, rows)
            model = get_model("mockllm/model", memoize=False, custom_outputs=outputs)
            task_obj = self.module.musique_full(data_path=str(data_file), upstream_dir=str(root))
            log = inspect_eval(
                task_obj, model=model, epochs=2, max_samples=1, display="none", log_dir=str(root / "logs")
            )[0]
            self.assertEqual(log.status, "success")
            metrics = {name: m.value for name, m in log.results.scores[0].metrics.items()}
            self.assertAlmostEqual(metrics["answer_f1"], 1.0)
            self.assertAlmostEqual(metrics["group_answer_sufficiency_f1"], 0.5)
            self.assertAlmostEqual(metrics["group_support_sufficiency_f1"], 0.5)
            self.assertAlmostEqual(metrics["group_sufficiency_accuracy"], 0.5)

            # Odd --limit (1 sample = half a pair) should not crash on incomplete group.
            odd_model = get_model(
                "mockllm/model",
                memoize=False,
                custom_outputs=[
                    ModelOutput.from_content("mockllm/model", "Answerable: yes\nSupporting paragraphs: 1, 2\nAnswer: Alpha")
                ],
            )
            odd_log = inspect_eval(
                self.module.musique_full(data_path=str(data_file), upstream_dir=str(root)),
                model=odd_model,
                limit=1,
                display="none",
                log_dir=str(root / "logs_odd"),
            )[0]
            self.assertEqual(odd_log.status, "success")
            odd_metrics = {name: m.value for name, m in odd_log.results.scores[0].metrics.items()}
            self.assertAlmostEqual(odd_metrics["answer_f1"], 1.0)
            self.assertAlmostEqual(odd_metrics["group_answer_sufficiency_f1"], 0.0)


if __name__ == "__main__":
    unittest.main()
