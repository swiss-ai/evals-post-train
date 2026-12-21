"""MuSiQue-Full (dev), run via `inspect eval scripts/inspect_ai/tasks/musique_full.py`.

MuSiQue (https://arxiv.org/abs/2108.00573, TACL 2022, https://github.com/StonyBrookNLP/musique):
4,834 multi-hop reading-comprehension examples in the MuSiQue-Full dev set — 2,417 answerable
2-to-4-hop questions paired with 2,417 unanswerable contrast twins (created by removing a
supporting paragraph so the context is insufficient). Each example supplies up to 20 Wikipedia
paragraphs (`idx` 0..N-1).

Data and scoring are both pinned:
- Dataset: `musique_full_v1.0_dev.jsonl` from `bdsaglam/musique` at a fixed Hugging Face commit,
  SHA-256 verified against the exact official dev split.
- Official metrics: `metrics/` from `StonyBrookNLP/musique` at the commit in
  `requirements/musique-upstream.commit`, computing `group_answer_sufficiency_f1`,
  `group_support_sufficiency_f1`, `answer_f1`, `answer_em`, `support_f1`, `support_em`, and
  `group_sufficiency_accuracy` (exact parity with `evaluate_v1.0.py`), plus `truncated_rate`.

Dataset samples are ordered in contrast pairs (`answerable=True` followed by its `answerable=False`
twin, preserving first-appearance order of each question ID) so direct `inspect eval --limit 10`
runs evaluate complete contrast pairs without changing full-dataset results. When running through
`scripts/inspect_ai/run_inspect_eval.sh` (whose `--limit` adds `--sample-shuffle 42`), pass
`--task-arg num_pairs=N` for smoke tests instead of `--limit`.

Upstream predates instruction-tuned LLMs and defines no zero-shot LLM prompt; this task uses a
plain-text labeled response format (`Answerable:`, `Supporting paragraphs:`, `Answer:`) so it works
across all OpenAI-compatible/vLLM endpoints without API-enforced strict JSON schemas. Inline
thinking blocks (`<|inner_prefix|>...<|inner_suffix|>`, Apertus 1.5 served without a reasoning
parser) are stripped before parsing; unparseable or truncated completions leave `answerable=None`
so they cannot receive accidental credit on unanswerable contrast twins.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import random
import re
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import NamedTuple

from huggingface_hub import hf_hub_download
from huggingface_hub.constants import HF_HOME
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageSystem, ChatMessageUser
from inspect_ai.scorer import (
    Metric,
    SampleScore,
    Score,
    Scorer,
    Target,
    metric,
    scorer,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver

PIN = Path(__file__).resolve().parents[3] / "requirements" / "musique-upstream.commit"
UPSTREAM = "https://raw.githubusercontent.com/StonyBrookNLP/musique/{commit}/{path}"
UPSTREAM_FILES = (
    "metrics/__init__.py",
    "metrics/metric.py",
    "metrics/answer.py",
    "metrics/support.py",
    "metrics/group.py",
    "metrics/group_answer_sufficiency.py",
    "metrics/group_support_sufficiency.py",
)

DATASET = "bdsaglam/musique"
FILENAME = "musique_full_v1.0_dev.jsonl"
REVISION = "22873a405dd809893b22ada0b499299fb612d2df"
DATA_SHA256 = "8cab31d56a3a1c4ef491b205a8dab3f1ac9c66e472098c6cf1de4e20294f7a4a"

THINK_START = "<|inner_prefix|>"
THINK_END = "<|inner_suffix|>"
_THINK_BLOCK = re.compile(re.escape(THINK_START) + r".*?" + re.escape(THINK_END), re.DOTALL)
TRUNCATED_STOP_REASONS = ("max_tokens", "model_length")

SYSTEM_PROMPT = (
    "You are a careful reading comprehension assistant. Answer multi-hop questions using ONLY "
    "the provided paragraphs. Do not rely on outside or memorized knowledge. A question is "
    "answerable ONLY if the provided paragraphs contain every fact needed to derive the answer; "
    "if any required link in the reasoning chain is missing, it is NOT answerable."
)

USER_TEMPLATE = (
    "Read the following paragraphs and answer the question using ONLY the information provided.\n\n"
    "{paragraphs}\n\n"
    "Question: {question}\n\n"
    "End your response with these three lines in exact order:\n"
    "Answerable: <yes or no>\n"
    "Supporting paragraphs: <comma-separated paragraph indices, or none>\n"
    "Answer: <concise short answer phrase, or unanswerable>"
)

_ANSWERABLE_LINE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*{1,2})?answerable(?:\*{1,2})?\s*:\s*(?:\*{1,2})?\s*(.*)$",
    re.IGNORECASE,
)
_SUPPORT_LINE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*{1,2})?(?:supporting\s+paragraphs?|support(?:ing)?(?:\s+(?:paragraphs?|indices|idxs|facts))?)(?:\*{1,2})?\s*:\s*(?:\*{1,2})?\s*(.*)$",
    re.IGNORECASE,
)
_ANSWER_LINE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*{1,2})?(?:final\s+)?answer(?:\*{1,2})?\s*:\s*(?:\*{1,2})?\s*(.*)$",
    re.IGNORECASE,
)

_YES_TOKENS = ("yes", "true", "answerable", "sufficient", "1")
_NO_TOKENS = (
    "no",
    "false",
    "unanswerable",
    "not answerable",
    "insufficient",
    "cannot be answered",
    "can't be answered",
    "0",
)
_ABSTENTION_ANSWERS = {
    "",
    "unanswerable",
    "not answerable",
    "cannot be answered",
    "can't be answered",
    "insufficient",
    "insufficient information",
    "none",
    "n/a",
    "na",
    "unknown",
}


class ParsedPrediction(NamedTuple):
    predicted_answerable: bool | None
    predicted_support_idxs: list[int]
    predicted_answer: str
    parse_error: bool


def pinned_commit() -> str:
    lines = [line.strip() for line in PIN.read_text(encoding="utf-8").splitlines()]
    return next(line for line in lines if line and not line.startswith("#"))


def download_upstream() -> Path:
    """Download the official `StonyBrookNLP/musique` `metrics/` files once at the pinned commit."""
    commit = pinned_commit()
    root = Path(HF_HOME) / "musique-upstream" / commit
    for rel_path in UPSTREAM_FILES:
        target = root / rel_path
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(f"{target.name}.{os.getpid()}.part")
        with urllib.request.urlopen(UPSTREAM.format(commit=commit, path=rel_path), timeout=60) as response:
            part.write_bytes(response.read())
        part.replace(target)
    return root


def _load_file_module(module_name: str, path: Path, is_package: bool = False) -> ModuleType:
    locations = [str(path.parent)] if is_package else None
    spec = importlib.util.spec_from_file_location(module_name, path, submodule_search_locations=locations)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load upstream module {module_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_upstream_metrics(root: Path) -> SimpleNamespace:
    """Import upstream `StonyBrookNLP/musique` metric classes without polluting global `sys.modules`."""
    module_order = (
        ("metrics", root / "metrics" / "__init__.py", True),
        ("metrics.metric", root / "metrics" / "metric.py", False),
        ("metrics.answer", root / "metrics" / "answer.py", False),
        ("metrics.support", root / "metrics" / "support.py", False),
        ("metrics.group", root / "metrics" / "group.py", False),
        ("metrics.group_answer_sufficiency", root / "metrics" / "group_answer_sufficiency.py", False),
        ("metrics.group_support_sufficiency", root / "metrics" / "group_support_sufficiency.py", False),
    )
    saved = {name: sys.modules.pop(name) for name, _, _ in module_order if name in sys.modules}
    try:
        loaded = {name: _load_file_module(name, path, is_pkg) for name, path, is_pkg in module_order}
        return SimpleNamespace(
            AnswerMetric=loaded["metrics.answer"].AnswerMetric,
            SupportMetric=loaded["metrics.support"].SupportMetric,
            GroupAnswerSufficiencyMetric=loaded["metrics.group_answer_sufficiency"].GroupAnswerSufficiencyMetric,
            GroupSupportSufficiencyMetric=loaded["metrics.group_support_sufficiency"].GroupSupportSufficiencyMetric,
        )
    finally:
        for name, _, _ in module_order:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def verify_sha256(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")


def strip_reasoning(text: str) -> str:
    """The answer without inline thinking; "" if the thinking never closed."""
    text = _THINK_BLOCK.sub("", text)
    if THINK_END in text:
        text = text.rsplit(THINK_END, 1)[1]
    if THINK_START in text:
        text = text.split(THINK_START, 1)[0]
    return text.strip()


def _clean_field(raw: str) -> str:
    val = raw.strip()
    # Strip balanced markdown wrappers and outer quotes iteratively.
    changed = True
    while changed and val:
        changed = False
        for wrapper in ("**", "__", "`", '"', "'"):
            if len(val) >= 2 * len(wrapper) and val.startswith(wrapper) and val.endswith(wrapper):
                val = val[len(wrapper) : -len(wrapper)].strip()
                changed = True
        if val.startswith("<") and val.endswith(">") and len(val) > 2:
            val = val[1:-1].strip()
            changed = True
    return val


def _parse_answerable_value(raw: str) -> bool | None:
    cleaned = _clean_field(raw).lower().strip(" .!?:;[]()")
    if not cleaned:
        return None
    for token in _NO_TOKENS:
        if cleaned == token or cleaned.startswith(token + " ") or cleaned.startswith(token + ",") or cleaned.startswith(token + "."):
            return False
    for token in _YES_TOKENS:
        if cleaned == token or cleaned.startswith(token + " ") or cleaned.startswith(token + ",") or cleaned.startswith(token + "."):
            return True
    return None


def _parse_support_value(raw: str, num_paragraphs: int) -> list[int]:
    cleaned = _clean_field(raw).lower()
    if not cleaned or cleaned in ("none", "n/a", "na", "[]", "-", "null"):
        return []
    seen: set[int] = set()
    idxs: list[int] = []
    for match in re.findall(r"\d+", cleaned):
        idx = int(match)
        if 0 <= idx < num_paragraphs and idx not in seen:
            seen.add(idx)
            idxs.append(idx)
    return sorted(idxs)


def parse_response(text: str, num_paragraphs: int) -> ParsedPrediction:
    """Parse labeled `Answerable`, `Supporting paragraphs`, and `Answer` fields from a completion."""
    cleaned = strip_reasoning(text)
    raw_answerable: str | None = None
    raw_support: str | None = None
    raw_answer: str | None = None

    for line in cleaned.splitlines():
        if m := _ANSWERABLE_LINE.match(line):
            raw_answerable = m.group(1)
        elif m := _SUPPORT_LINE.match(line):
            raw_support = m.group(1)
        elif m := _ANSWER_LINE.match(line):
            raw_answer = m.group(1)

    answerable = _parse_answerable_value(raw_answerable) if raw_answerable is not None else None
    support_idxs = _parse_support_value(raw_support, num_paragraphs) if raw_support is not None else []
    answer = _clean_field(raw_answer) if raw_answer is not None else ""

    parse_error = answerable is None
    if answerable is None and raw_answer is not None:
        # Fallback when `Answerable:` was omitted but an explicit non-empty `Answer:` line was given.
        if answer and answer.lower().strip(" .!") in _ABSTENTION_ANSWERS:
            answerable = False
        elif answer:
            answerable = True

    if answerable is False and answer.lower().strip(" .!") in _ABSTENTION_ANSWERS:
        answer = ""

    return ParsedPrediction(
        predicted_answerable=answerable,
        predicted_support_idxs=support_idxs,
        predicted_answer=answer,
        parse_error=parse_error,
    )


def format_prompt(question: str, paragraphs: list[dict]) -> str:
    blocks = [
        f"Paragraph {p['idx']} ({p['title']}):\n{p['paragraph_text']}"
        for p in sorted(paragraphs, key=lambda p: int(p["idx"]))
    ]
    return USER_TEMPLATE.format(paragraphs="\n\n".join(blocks), question=question.strip())


def _parse_hops(question_id: str) -> int | None:
    match = re.match(r"^(\d+)hop", question_id)
    return int(match.group(1)) if match else None


def load_samples(
    path: Path,
    num_pairs: int | None = None,
    shuffle_seed: int | None = None,
) -> list[Sample]:
    """Load `musique_full_v1.0_dev.jsonl`, ordering contrast pairs adjacently."""
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]

    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["id"], []).append(row)

    groups = list(grouped.values())
    if shuffle_seed is not None:
        random.Random(int(shuffle_seed)).shuffle(groups)
    if num_pairs is not None:
        groups = groups[: int(num_pairs)]

    samples: list[Sample] = []
    for pair in groups:
        # Answerable instance first, unanswerable twin second.
        ordered_pair = sorted(pair, key=lambda r: not bool(r["answerable"]))
        for row in ordered_pair:
            answerable = bool(row["answerable"])
            suffix = "ans" if answerable else "unans"
            ground_truth_answers = [row["answer"], *row.get("answer_aliases", [])]
            ground_truth_support = [int(p["idx"]) for p in row["paragraphs"] if p.get("is_supporting")]
            samples.append(
                Sample(
                    id=f"{row['id']}__{suffix}",
                    input=format_prompt(row["question"], row["paragraphs"]),
                    target=row["answer"] if answerable else "unanswerable",
                    metadata={
                        "question_id": row["id"],
                        "answerable": answerable,
                        "ground_truth_answers": ground_truth_answers,
                        "ground_truth_support_idxs": ground_truth_support,
                        "num_paragraphs": len(row["paragraphs"]),
                        "hops": _parse_hops(row["id"]),
                    },
                )
            )
    return samples


def _was_truncated(state: TaskState) -> bool:
    return bool(state.output and state.output.choices and state.output.stop_reason in TRUNCATED_STOP_REASONS)


@solver
def musique_solver() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state.messages = [
            ChatMessageSystem(content=SYSTEM_PROMPT),
            ChatMessageUser(content=state.input_text),
        ]
        state = await generate(state)
        state.store.set("truncated", _was_truncated(state))
        return state

    return solve


def _compute_official_metrics(scores: list[SampleScore], upstream: SimpleNamespace) -> dict[str, float]:
    """Run the pinned `StonyBrookNLP/musique` metric classes on unreduced Inspect `SampleScore`s."""
    answer_metric = upstream.AnswerMetric()
    support_metric = upstream.SupportMetric()
    group_answer_metric = upstream.GroupAnswerSufficiencyMetric()
    group_support_metric = upstream.GroupSupportSufficiencyMetric()

    pairs: dict[tuple[int, str], list[dict]] = defaultdict(list)

    for sample_score in scores:
        meta = sample_score.score.metadata or {}
        if "question_id" not in meta:
            continue
        gold_sufficiency = bool(meta["gold_answerable"])
        pred_answer = str(meta["predicted_answer"])
        gold_answers = list(meta["ground_truth_answers"])
        pred_support = list(meta["predicted_support_idxs"])
        gold_support = list(meta["ground_truth_support_idxs"])

        if gold_sufficiency:
            answer_metric(pred_answer, gold_answers)
            support_metric(pred_support, gold_support)

        key = (int(meta.get("epoch", 1)), str(meta["question_id"]))
        pairs[key].append(meta)

    for (epoch, question_id), entries in pairs.items():
        # Upstream GroupMetric asserts exactly two instances per group (one answerable, one unanswerable).
        # Skip incomplete groups (e.g. from an odd `--limit`) without crashing; full dev has 0 skipped.
        if len(entries) != 2 or {bool(e["gold_answerable"]) for e in entries} != {True, False}:
            continue
        group_key = f"{epoch}:{question_id}"
        for entry in entries:
            pred_suff = entry["predicted_answerable"]
            gold_suff = bool(entry["gold_answerable"])
            group_answer_metric(
                str(entry["predicted_answer"]),
                list(entry["ground_truth_answers"]),
                pred_suff,
                gold_suff,
                group_key,
            )
            group_support_metric(
                list(entry["predicted_support_idxs"]),
                list(entry["ground_truth_support_idxs"]),
                pred_suff,
                gold_suff,
                group_key,
            )

    answer_em, answer_f1 = answer_metric.get_metric()
    support_em, support_f1 = support_metric.get_metric()
    group_ans = group_answer_metric.get_metric()
    group_sup = group_support_metric.get_metric()

    return {
        "group_answer_sufficiency_f1": float(group_ans["f1"]),
        "group_support_sufficiency_f1": float(group_sup["f1"]),
        "group_sufficiency_accuracy": float(group_ans["suff"]),
        "answer_f1": float(answer_f1),
        "answer_em": float(answer_em),
        "support_f1": float(support_f1),
        "support_em": float(support_em),
    }


def _make_upstream_metric(metric_name: str, upstream: SimpleNamespace) -> Metric:
    @metric(name=metric_name, scores="unreduced")
    def _metric() -> Metric:
        def compute(scores: list[SampleScore]) -> float:
            return _compute_official_metrics(scores, upstream)[metric_name]

        return compute

    return _metric()


@metric(scores="unreduced")
def truncated_rate() -> Metric:
    """Share of scored attempts truncated by max_tokens or model_length (unreduced across epochs)."""

    def compute(scores: list[SampleScore]) -> float:
        if not scores:
            return 0.0
        return sum(1 for s in scores if (s.score.metadata or {}).get("truncated")) / len(scores)

    return compute


def musique_scorer(upstream: SimpleNamespace) -> Scorer:
    metrics = [
        _make_upstream_metric("group_answer_sufficiency_f1", upstream),
        _make_upstream_metric("group_support_sufficiency_f1", upstream),
        _make_upstream_metric("group_sufficiency_accuracy", upstream),
        _make_upstream_metric("answer_f1", upstream),
        _make_upstream_metric("answer_em", upstream),
        _make_upstream_metric("support_f1", upstream),
        _make_upstream_metric("support_em", upstream),
        truncated_rate(),
    ]

    @scorer(name="musique_full", metrics=metrics)
    def _scorer() -> Scorer:
        async def score(state: TaskState, target: Target) -> Score:
            meta = state.metadata
            gold_answerable = bool(meta["answerable"])
            gold_answers = list(meta["ground_truth_answers"])
            gold_support = list(meta["ground_truth_support_idxs"])
            truncated = bool(state.store.get("truncated", False))
            completion = state.output.completion if state.output else ""

            parsed = parse_response(completion, int(meta["num_paragraphs"]))
            pred_answerable = None if truncated else parsed.predicted_answerable
            pred_support = [] if truncated else parsed.predicted_support_idxs
            pred_answer = "" if truncated else parsed.predicted_answer

            # Per-sample scalar value in [0, 1] for Inspect logs and W&B stratified sample selection.
            if gold_answerable:
                ans_metric = upstream.AnswerMetric()
                ans_metric(pred_answer, gold_answers)
                _, sample_ans_f1 = ans_metric.get_metric()
                sample_value = float(sample_ans_f1) if pred_answerable is True else 0.0
            else:
                sample_value = 1.0 if pred_answerable is False else 0.0

            answer_summary = pred_answer if pred_answerable is True else (
                "unanswerable" if pred_answerable is False else ""
            )
            return Score(
                value=sample_value,
                answer=answer_summary,
                explanation=strip_reasoning(completion),
                metadata={
                    "epoch": state.epoch,
                    "question_id": meta["question_id"],
                    "hops": meta.get("hops"),
                    "gold_answerable": gold_answerable,
                    "ground_truth_answers": gold_answers,
                    "ground_truth_support_idxs": gold_support,
                    "predicted_answerable": pred_answerable,
                    "predicted_support_idxs": pred_support,
                    "predicted_answer": pred_answer,
                    "parse_error": parsed.parse_error,
                    "truncated": truncated,
                },
            )

        return score

    return _scorer()


@task
def musique_full(
    num_pairs: int | None = None,
    shuffle_seed: int | None = None,
    data_path: str | None = None,
    upstream_dir: str | None = None,
) -> Task:
    """
    Args:
        num_pairs: Keep only this many answerable/unanswerable contrast pairs (2 * num_pairs samples).
        shuffle_seed: Shuffle contrast pairs once with this seed before slicing `num_pairs`.
        data_path: Local path to `musique_full_v1.0_dev.jsonl` (skips HF download and SHA-256 check).
        upstream_dir: Local copy of `StonyBrookNLP/musique` containing `metrics/` (default: pinned commit).
    """
    if data_path is not None:
        dataset_path = Path(data_path)
    else:
        dataset_path = Path(
            hf_hub_download(DATASET, FILENAME, repo_type="dataset", revision=REVISION)
        )
        verify_sha256(dataset_path, DATA_SHA256)

    upstream_root = Path(upstream_dir) if upstream_dir else download_upstream()
    upstream = load_upstream_metrics(upstream_root)

    return Task(
        dataset=MemoryDataset(
            load_samples(dataset_path, num_pairs=num_pairs, shuffle_seed=shuffle_seed),
            name="musique_full",
        ),
        solver=musique_solver(),
        scorer=musique_scorer(upstream),
    )
