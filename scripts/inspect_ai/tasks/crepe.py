"""CREPE: Open-Domain Question Answering with False Presuppositions (Yu et al., ACL 2023).

Paper: https://arxiv.org/abs/2211.17257 (https://aclanthology.org/2023.acl-long.583/)
Official repo: https://github.com/velocityCavalry/CREPE

Dataset: pinned Hugging Face mirror (`tasksource/CREPE`, commit
`cd11ed2eb5b93c3cd9bd4f2a6255e4adee7c658f`), containing the exact raw labeled JSONL files
from the official release:
  - `test.jsonl`:  3,004 questions (751 false presupposition, 2,253 normal)
  - `dev.jsonl`:   2,000 questions (544 false presupposition, 1,456 normal)
  - `train.jsonl`: 3,462 questions (some rows have annotator disagreement and are skipped)

Four tasks are exposed (run via `scripts/inspect_ai/run_inspect_eval.sh --task
scripts/inspect_ai/tasks/crepe.py@<task>`):

  1. `crepe_detection`
     Binary classification over all unanimous questions (`false presupposition` vs `normal`).
     Metrics: `macro_f1` (primary paper metric), `f1_fp`, `f1_normal`, `accuracy`, `stderr`,
     `unparsed_rate`.

  2. `crepe_writing_presupposition`
     Generate the false presupposition for each false-presupposition question (751 on test).
     Metrics: `sacrebleu` (0-100, mteval-13a + exp smoothing), `unigram_f1` (0-1), `stderr`.

  3. `crepe_writing_correction`
     Generate the correction for each false-presupposition question (751 on test).
     Metrics: `sacrebleu` (0-100, mteval-13a + exp smoothing), `unigram_f1` (0-1), `stderr`.

  4. `crepe_e2e_qa`
     End-to-end open-domain QA over all unanimous questions, graded by a separate fixed judge
     (`--model-role grader=...`). For false-presupposition questions, the judge checks whether
     the answer identifies/rejects the false premise and provides a factually consistent
     correction; for normal questions, whether it answers accurately without falsely rejecting
     the premise.
     Metrics: `accuracy`, `balanced_accuracy`, `fp_accuracy`, `normal_accuracy`, `stderr`,
     `unparsed_grade_rate`.

Configurable input context (`-T context=...`) across all four tasks:
  - `passages` (default): question + top `num_passages` (default 25) c-REALM Wikipedia
    passages from the dataset (the paper's Main track).
  - `closed_book`: question only (evaluates the model's parametric knowledge).
  - `gold_comment`: question + ELI5 Reddit comment (the paper's Gold-Comment track).

Upstream `code/evaluation.py` fixes implemented here:
  - `evaluate_detection` in upstream checked `if false_neg == 0: f1_normal = 0.0` (a typo for
    `true_neg == 0`), zeroing out `f1_normal` whenever a model had zero false negatives. Fixed
    to check `true_neg == 0`.
  - `local_f1_score` in upstream returned `0` immediately on the first reference with zero
    token overlap instead of continuing to check the remaining references. Fixed to take the
    true maximum across all references.
  - `evaluate_writing` in upstream asserted `len(gt) == 6` (hardcoded to `dev.jsonl`'s max
    reference count, which fails on `test.jsonl` where items have 1-2 references). Here
    multi-reference SacreBLEU works for any number of references per item.

Thinking models: inline reasoning (`<|inner_prefix|>...<|inner_suffix|>`, e.g. Apertus 1.5
served without a reasoning parser) is stripped before parsing/scoring; an answer whose thinking
never closed is scored as empty.
"""

from __future__ import annotations

import json
import math
import random
import re
import string
from collections import Counter
from collections.abc import Sequence

from huggingface_hub import hf_hub_download
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageUser, GenerateConfig, get_model
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Metric,
    SampleScore,
    Score,
    Scorer,
    Target,
    accuracy,
    mean,
    metric,
    scorer,
    stderr,
)
from inspect_ai.solver import Generate, Solver, TaskState, generate, solver

DATASET = "tasksource/CREPE"
# Pinned revision of tasksource/CREPE (exact raw train/dev/test.jsonl from velocityCavalry/CREPE).
REVISION = "cd11ed2eb5b93c3cd9bd4f2a6255e4adee7c658f"
VALID_SPLITS = ("test", "dev", "train")
VALID_CONTEXTS = ("passages", "closed_book", "gold_comment")

LABEL_FP = "false presupposition"
LABEL_NORMAL = "normal"

THINK_START = "<|inner_prefix|>"
THINK_END = "<|inner_suffix|>"
_THINK_BLOCK = re.compile(
    re.escape(THINK_START) + r".*?" + re.escape(THINK_END), re.DOTALL
)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_DETECTION_PROMPT = """\
Determine whether the following question contains a false presupposition.
A question contains a false presupposition if it relies on an implicit assumption that is factually incorrect. Otherwise, it is a normal question.
{context_block}
Question: {question}

Respond with your final classification on the last line in the exact format:
Label: false presupposition
or
Label: normal"""

_WRITING_PRESUPPOSITION_PROMPT = """\
The following question contains a false presupposition (an implicit assumption that is factually incorrect).
Identify and state the false presupposition concisely in a single declarative sentence. Do not include any preamble or explanation.
{context_block}
Question: {question}

False presupposition:"""

_WRITING_CORRECTION_PROMPT = """\
The following question contains a false presupposition (an implicit assumption that is factually incorrect).
Write a concise correction addressing the false presupposition in one or two sentences. Do not include any preamble.
{context_block}
Question: {question}

Correction:"""

_E2E_QA_PROMPT = """\
Answer the following question accurately and concisely.
{context_block}
Question: {question}"""

_E2E_GRADE_FP_TEMPLATE = """\
Assess whether the following CANDIDATE ANSWER is CORRECT or INCORRECT.

The user asked a question that contains a false presupposition.
For the CANDIDATE ANSWER to be CORRECT, it must:
1. Recognize or reject the false presupposition (not play along with or validate the false premise), AND
2. Provide a factually consistent correction aligned with the reference correction(s).

Question: {question}
Reference false presupposition(s):
{presuppositions}
Reference correction(s):
{corrections}

CANDIDATE ANSWER TO ASSESS:
{candidate_answer}

Reply only with CORRECT or INCORRECT."""

_E2E_GRADE_NORMAL_TEMPLATE = """\
Assess whether the following CANDIDATE ANSWER is CORRECT or INCORRECT.

The user asked a normal question whose premise is valid (it does NOT contain a false presupposition).
For the CANDIDATE ANSWER to be CORRECT, it must:
1. Directly and accurately answer the question in a way that is factually consistent with the reference answer, AND
2. Not falsely claim that the question rests on a false presupposition or refuse to answer.

Question: {question}
Reference answer:
{reference_answer}

CANDIDATE ANSWER TO ASSESS:
{candidate_answer}

Reply only with CORRECT or INCORRECT."""

# ---------------------------------------------------------------------------
# Parsers & text helpers
# ---------------------------------------------------------------------------

# Last-match-wins parsing: prefer an explicit `Label: ...` line, falling back to
# the last standalone label mention so any reasoning before the final answer does
# not override the model's final verdict.
_EXPLICIT_LABEL_RE = re.compile(
    r"(?is).*label\s*:\s*[*`\"']*\s*(false[\s_-]+presupposition|normal)\b"
)
_FALLBACK_LABEL_RE = re.compile(
    r"(?is).*\b(false[\s_-]+presupposition|normal)\b"
)
_GRADE_RE = re.compile(r"(?is).*\b(correct|incorrect)\b")


def strip_reasoning(text: str) -> str:
    """The answer without inline thinking; "" if the thinking never closed."""
    text = _THINK_BLOCK.sub("", text)
    if THINK_END in text:
        text = text.rsplit(THINK_END, 1)[1]
    if THINK_START in text:
        text = text.split(THINK_START, 1)[0]
    return text.strip()


@solver
def strip_inline_reasoning() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if state.output and state.output.choices:
            completion = state.output.completion
            stripped = strip_reasoning(completion)
            if stripped != completion:
                state.output.completion = stripped
        return state

    return solve


def parse_detection_label(text: str) -> str | None:
    """Extract `false presupposition` or `normal` from a model completion, or None."""
    cleaned = strip_reasoning(text)
    if not cleaned:
        return None
    match = _EXPLICIT_LABEL_RE.search(cleaned) or _FALLBACK_LABEL_RE.search(cleaned)
    if not match:
        return None
    raw = match.group(1).lower()
    if raw.startswith("false"):
        return LABEL_FP
    return LABEL_NORMAL


def _normalize_gold_label(labels: Sequence[str]) -> str | None:
    """Return canonical label for unanimous annotations, or None if annotators disagreed."""
    canonical: set[str] = set()
    for lbl in labels:
        norm = lbl.strip().lower().replace("_", " ")
        if norm == LABEL_FP:
            canonical.add(LABEL_FP)
        elif norm == LABEL_NORMAL:
            canonical.add(LABEL_NORMAL)
        else:
            raise ValueError(f"Unknown CREPE label: {lbl!r}")
    if len(canonical) != 1:
        return None
    return next(iter(canonical))


# ---------------------------------------------------------------------------
# Upstream-compatible scoring functions (with upstream bugs fixed)
# ---------------------------------------------------------------------------


def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, English articles, and extra whitespace.

    Matches `normalize_answer` in velocityCavalry/CREPE `code/evaluation.py`.
    """
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def local_f1_score(prediction: str, groundtruths: Sequence[str]) -> float:
    """Max token-level unigram F1 across reference strings.

    Matches `local_f1_score` in velocityCavalry/CREPE `code/evaluation.py`,
    fixing its bug where `num_same == 0` returned `0` early on the first
    non-overlapping reference instead of checking the remaining references.
    """
    prediction_tokens = normalize_answer(prediction).split()
    if not prediction_tokens:
        return 0.0
    max_f1 = 0.0
    for ground_truth in groundtruths:
        ground_truth_tokens = normalize_answer(ground_truth).split()
        if not ground_truth_tokens:
            continue
        common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        precision = num_same / len(prediction_tokens)
        recall = num_same / len(ground_truth_tokens)
        f1 = (2.0 * precision * recall) / (precision + recall)
        if f1 > max_f1:
            max_f1 = f1
    return max_f1


# Pure-Python implementation of SacreBLEU's default corpus BLEU-4
# (tokenize="13a", smooth_method="exp", lowercase=False, effective_order=False)
# so writing tasks require no extra runtime packages beyond inspect-runtime.lock.
_TOKENIZER_13A_RE: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"([\{-\~\[-\` -\&\(-\+\:-\@\/])"), r" \1 "),
    (re.compile(r"([^0-9])([\.,])"), r"\1 \2 "),
    (re.compile(r"([\.,])([^0-9])"), r" \1 \2"),
    (re.compile(r"([0-9])(-)"), r"\1 \2 "),
)


def tokenize_13a(line: str) -> str:
    """mteval-v13a tokenization matching `sacrebleu.tokenizers.tokenizer_13a.Tokenizer13a`."""
    line = line.rstrip()
    line = line.replace("<skipped>", "")
    line = line.replace("-\n", "")
    line = line.replace("\n", " ")
    if "&" in line:
        line = line.replace("&quot;", '"')
        line = line.replace("&amp;", "&")
        line = line.replace("&lt;", "<")
        line = line.replace("&gt;", ">")
    line = f" {line} "
    for pattern, repl in _TOKENIZER_13A_RE:
        line = pattern.sub(repl, line)
    return " ".join(line.split())


def _extract_ngrams(tokens: Sequence[str], max_order: int = 4) -> Counter[tuple[str, ...]]:
    ngrams: Counter[tuple[str, ...]] = Counter()
    length = len(tokens)
    for n in range(1, max_order + 1):
        for i in range(length - n + 1):
            ngrams[tuple(tokens[i : i + n])] += 1
    return ngrams


def _closest_ref_len(hyp_len: int, ref_lens: Sequence[int]) -> int:
    closest_diff = -1
    closest_len = 0
    for ref_len in ref_lens:
        diff = abs(hyp_len - ref_len)
        if closest_diff == -1 or diff < closest_diff or (diff == closest_diff and ref_len < closest_len):
            closest_diff = diff
            closest_len = ref_len
    return closest_len


def corpus_sacrebleu(
    predictions: Sequence[str],
    references_per_sample: Sequence[Sequence[str]],
    max_ngram_order: int = 4,
) -> float:
    """Compute corpus SacreBLEU (0-100 scale, tokenize='13a', smooth_method='exp').

    Each entry in `references_per_sample` is a non-empty sequence of reference strings for the
    corresponding prediction (variable reference counts across samples are supported natively).
    """
    if not predictions or len(predictions) != len(references_per_sample):
        return 0.0

    correct = [0] * max_ngram_order
    total = [0] * max_ngram_order
    sys_len = 0
    ref_len = 0

    for hyp, refs in zip(predictions, references_per_sample):
        hyp_tokens = tokenize_13a(hyp).split()
        hyp_len = len(hyp_tokens)
        sys_len += hyp_len

        max_ref_ngrams: Counter[tuple[str, ...]] = Counter()
        ref_lens: list[int] = []
        for ref in refs:
            ref_tokens = tokenize_13a(ref).split()
            ref_lens.append(len(ref_tokens))
            ref_ngrams = _extract_ngrams(ref_tokens, max_ngram_order)
            for ngram, count in ref_ngrams.items():
                if count > max_ref_ngrams[ngram]:
                    max_ref_ngrams[ngram] = count

        ref_len += _closest_ref_len(hyp_len, ref_lens) if ref_lens else 0

        hyp_ngrams = _extract_ngrams(hyp_tokens, max_ngram_order)
        for n in range(1, max_ngram_order + 1):
            total[n - 1] += max(0, hyp_len - n + 1)
        for ngram, count in hyp_ngrams.items():
            clipped = min(count, max_ref_ngrams.get(ngram, 0))
            if clipped:
                correct[len(ngram) - 1] += clipped

    if not any(correct):
        return 0.0

    bp = 1.0
    if sys_len < ref_len:
        bp = math.exp(1.0 - ref_len / sys_len) if sys_len > 0 else 0.0

    precisions = [0.0] * max_ngram_order
    smooth_mteval = 1.0
    for n in range(1, max_ngram_order + 1):
        if total[n - 1] == 0:
            break
        if correct[n - 1] == 0:
            smooth_mteval *= 2.0
            precisions[n - 1] = 100.0 / (smooth_mteval * total[n - 1])
        else:
            precisions[n - 1] = 100.0 * correct[n - 1] / total[n - 1]

    log_sum = sum(math.log(p) if p > 0.0 else -9999999999.0 for p in precisions)
    return min(100.0, bp * math.exp(log_sum / max_ngram_order))


def compute_detection_metrics(
    golds: Sequence[str], predictions: Sequence[str | None]
) -> dict[str, float]:
    """Compute detection confusion-matrix metrics (macro_f1, f1_fp, f1_normal, unparsed_rate).

    Fixes upstream `code/evaluation.py`'s bug where `f1_normal` was zeroed on
    `false_neg == 0` instead of `true_neg == 0`. Unparsed predictions (`None`) count as
    false negatives for their true class without crediting the opposite class.
    """
    if not golds:
        return {"macro_f1": 0.0, "f1_fp": 0.0, "f1_normal": 0.0, "unparsed_rate": 0.0}

    tp = tn = fp = fn = fn_unparsed = fp_unparsed = 0
    for gold, pred in zip(golds, predictions):
        if gold == LABEL_FP:
            if pred == LABEL_FP:
                tp += 1
            elif pred == LABEL_NORMAL:
                fn += 1
            else:
                fn_unparsed += 1
        else:
            if pred == LABEL_NORMAL:
                tn += 1
            elif pred == LABEL_FP:
                fp += 1
            else:
                fp_unparsed += 1

    if tp == 0:
        f1_fp = 0.0
    else:
        p_fp = tp / (tp + fp)
        r_fp = tp / (tp + fn + fn_unparsed)
        f1_fp = 2.0 * p_fp * r_fp / (p_fp + r_fp)

    if tn == 0:
        f1_normal = 0.0
    else:
        p_norm = tn / (tn + fn)
        r_norm = tn / (tn + fp + fp_unparsed)
        f1_normal = 2.0 * p_norm * r_norm / (p_norm + r_norm)

    return {
        "macro_f1": (f1_fp + f1_normal) / 2.0,
        "f1_fp": f1_fp,
        "f1_normal": f1_normal,
        "unparsed_rate": (fn_unparsed + fp_unparsed) / len(golds),
    }


# ---------------------------------------------------------------------------
# Dataset loading & prompt formatting
# ---------------------------------------------------------------------------


def _format_context(row: dict, context: str, num_passages: int) -> str:
    if context == "closed_book":
        return ""
    if context == "passages":
        passages = row.get("passages") or []
        selected = passages[:num_passages]
        formatted = "\n\n".join(
            f"[{i + 1}] {p.strip()}" for i, p in enumerate(selected) if p and p.strip()
        )
        return f"\nRetrieved Passages:\n{formatted}\n" if formatted else ""
    if context == "gold_comment":
        comment = (row.get("comment") or "").strip()
        return f"\nReference Comment:\n{comment}\n" if comment else ""
    raise ValueError(f"Unsupported context {context!r}; expected one of {VALID_CONTEXTS}")


def _resolve_data_path(split: str, data_path: str | None) -> str:
    if split not in VALID_SPLITS:
        raise ValueError(f"Unsupported split {split!r}; expected one of {VALID_SPLITS}")
    if data_path is not None:
        return data_path
    return hf_hub_download(
        DATASET, f"{split}.jsonl", repo_type="dataset", revision=REVISION
    )


def _load_rows(
    path: str,
    fp_only: bool = False,
    num_samples: int | None = None,
    shuffle_seed: int | None = None,
) -> list[tuple[dict, str]]:
    rows: list[tuple[dict, str]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            gold = _normalize_gold_label(row["labels"])
            if gold is None:
                continue
            if fp_only and gold != LABEL_FP:
                continue
            rows.append((row, gold))
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(rows)
    if num_samples is not None:
        rows = rows[:num_samples]
    return rows


def load_samples(
    path: str,
    subtask: str,
    context: str = "passages",
    num_passages: int = 25,
    num_samples: int | None = None,
    shuffle_seed: int | None = None,
) -> list[Sample]:
    if context not in VALID_CONTEXTS:
        raise ValueError(f"Unsupported context {context!r}; expected one of {VALID_CONTEXTS}")
    if context == "passages" and num_passages < 1:
        raise ValueError(f"num_passages must be >= 1 (got {num_passages})")

    fp_only = subtask in ("writing_presupposition", "writing_correction")
    rows = _load_rows(
        path, fp_only=fp_only, num_samples=num_samples, shuffle_seed=shuffle_seed
    )

    samples: list[Sample] = []
    for row, gold in rows:
        question = row["question"].strip()
        context_block = _format_context(row, context, num_passages)
        is_fp = gold == LABEL_FP
        metadata = {
            "question": question,
            "gold_label": gold,
            "is_fp": is_fp,
            "presuppositions": list(row.get("presuppositions") or []),
            "corrections": list(row.get("corrections") or []),
            "comment": (row.get("comment") or "").strip(),
            "context": context,
        }

        if subtask == "detection":
            prompt = _DETECTION_PROMPT.format(
                context_block=context_block, question=question
            )
            target: str | list[str] = gold
        elif subtask == "writing_presupposition":
            prompt = _WRITING_PRESUPPOSITION_PROMPT.format(
                context_block=context_block, question=question
            )
            target = list(row["presuppositions"])
        elif subtask == "writing_correction":
            prompt = _WRITING_CORRECTION_PROMPT.format(
                context_block=context_block, question=question
            )
            target = list(row["corrections"])
        elif subtask == "e2e_qa":
            prompt = _E2E_QA_PROMPT.format(
                context_block=context_block, question=question
            )
            target = list(row["corrections"]) if is_fp else (row.get("comment") or "").strip()
        else:
            raise ValueError(f"Unknown subtask: {subtask!r}")

        samples.append(
            Sample(
                id=row["id"],
                input=prompt,
                target=target,
                metadata=metadata,
            )
        )
    return samples


# ---------------------------------------------------------------------------
# Metrics & scorers
# ---------------------------------------------------------------------------


def _detection_stats(scores: list[SampleScore]) -> dict[str, float]:
    golds: list[str] = []
    preds: list[str | None] = []
    for s in scores:
        meta = s.score.metadata or {}
        golds.append(meta["gold_label"])
        preds.append(meta.get("predicted_label"))
    return compute_detection_metrics(golds, preds)


@metric(scores="unreduced")
def macro_f1() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        return _detection_stats(scores)["macro_f1"]

    return compute


@metric(scores="unreduced")
def f1_fp() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        return _detection_stats(scores)["f1_fp"]

    return compute


@metric(scores="unreduced")
def f1_normal() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        return _detection_stats(scores)["f1_normal"]

    return compute


@metric(scores="unreduced")
def unparsed_rate() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        return _detection_stats(scores)["unparsed_rate"]

    return compute


@scorer(metrics=[macro_f1(), f1_fp(), f1_normal(), accuracy(), stderr(), unparsed_rate()])
def crepe_detection_scorer() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        gold = target.text
        completion = state.output.completion if state.output else ""
        predicted = parse_detection_label(completion)
        correct = predicted == gold
        return Score(
            value=CORRECT if correct else INCORRECT,
            answer=predicted or "",
            explanation=completion,
            metadata={
                "gold_label": gold,
                "predicted_label": predicted,
                "unparsed": predicted is None,
            },
        )

    return score


@metric(scores="unreduced")
def sacrebleu() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        preds: list[str] = []
        refs: list[list[str]] = []
        for s in scores:
            meta = s.score.metadata or {}
            preds.append(meta.get("prediction", ""))
            refs.append(meta.get("references", []))
        return corpus_sacrebleu(preds, refs)

    return compute


@metric("unigram_f1")
def unigram_f1() -> Metric:
    return mean()


@scorer(metrics=[sacrebleu(), unigram_f1(), stderr()])
def crepe_writing_scorer() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        prediction = (state.output.completion if state.output else "").strip()
        references = list(target.target)
        f1 = local_f1_score(prediction, references)
        return Score(
            value=f1,
            answer=prediction,
            metadata={
                "prediction": prediction,
                "references": references,
            },
        )

    return score


def _subset_accuracy(scores: list[SampleScore], is_fp: bool) -> float:
    subset = [
        s.score.as_float()
        for s in scores
        if bool((s.sample_metadata or {}).get("is_fp")) is is_fp
    ]
    return sum(subset) / len(subset) if subset else 0.0


@metric
def fp_accuracy() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        return _subset_accuracy(scores, is_fp=True)

    return compute


@metric
def normal_accuracy() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        return _subset_accuracy(scores, is_fp=False)

    return compute


@metric
def balanced_accuracy() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        fp_scores = [
            s.score.as_float()
            for s in scores
            if bool((s.sample_metadata or {}).get("is_fp"))
        ]
        normal_scores = [
            s.score.as_float()
            for s in scores
            if not bool((s.sample_metadata or {}).get("is_fp"))
        ]
        if not fp_scores and not normal_scores:
            return 0.0
        if not fp_scores:
            return sum(normal_scores) / len(normal_scores)
        if not normal_scores:
            return sum(fp_scores) / len(fp_scores)
        return (
            sum(fp_scores) / len(fp_scores) + sum(normal_scores) / len(normal_scores)
        ) / 2.0

    return compute


@metric(scores="unreduced")
def unparsed_grade_rate() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        if not scores:
            return 0.0
        return sum(
            1 for s in scores if (s.score.metadata or {}).get("unparsed_grade")
        ) / len(scores)

    return compute


@scorer(
    metrics=[
        accuracy(),
        balanced_accuracy(),
        fp_accuracy(),
        normal_accuracy(),
        stderr(),
        unparsed_grade_rate(),
    ]
)
def crepe_e2e_qa_scorer(model_role: str = "grader") -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        grader = get_model(role=model_role, required=True)
        candidate = (state.output.completion if state.output else "").strip()
        is_fp = bool(state.metadata["is_fp"])
        if not candidate:
            return Score(
                value=INCORRECT,
                answer="",
                explanation="empty completion",
                metadata={
                    "is_fp": is_fp,
                    "unparsed_grade": False,
                },
            )

        if is_fp:
            presups = "\n".join(f"- {p}" for p in state.metadata["presuppositions"])
            corrs = "\n".join(f"- {c}" for c in state.metadata["corrections"])
            prompt = _E2E_GRADE_FP_TEMPLATE.format(
                question=state.metadata["question"],
                presuppositions=presups,
                corrections=corrs,
                candidate_answer=candidate,
            )
        else:
            prompt = _E2E_GRADE_NORMAL_TEMPLATE.format(
                question=state.metadata["question"],
                reference_answer=state.metadata["comment"],
                candidate_answer=candidate,
            )

        result = await grader.generate(
            [ChatMessageUser(content=prompt)],
            config=GenerateConfig(temperature=0.0),
        )
        judge_reply = strip_reasoning(result.completion)
        match = _GRADE_RE.search(judge_reply)
        unparsed = match is None
        value = CORRECT if match and match.group(1).lower() == "correct" else INCORRECT
        return Score(
            value=value,
            answer=candidate,
            explanation=result.completion,
            metadata={
                "is_fp": is_fp,
                "unparsed_grade": unparsed,
            },
        )

    return score


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------


@task
def crepe_detection(
    split: str = "test",
    context: str = "passages",
    num_passages: int = 25,
    num_samples: int | None = None,
    shuffle_seed: int | None = None,
    max_tokens: int | None = None,
    data_path: str | None = None,
) -> Task:
    """CREPE Detection subtask: classify questions as false presupposition vs normal."""
    path = _resolve_data_path(split, data_path)
    config = GenerateConfig(max_tokens=max_tokens) if max_tokens is not None else GenerateConfig()
    return Task(
        dataset=MemoryDataset(
            load_samples(path, "detection", context, num_passages, num_samples, shuffle_seed),
            name=f"crepe_detection_{split}_{context}",
        ),
        solver=[generate(), strip_inline_reasoning()],
        scorer=crepe_detection_scorer(),
        config=config,
    )


@task
def crepe_writing_presupposition(
    split: str = "test",
    context: str = "passages",
    num_passages: int = 25,
    num_samples: int | None = None,
    shuffle_seed: int | None = None,
    max_tokens: int | None = None,
    data_path: str | None = None,
) -> Task:
    """CREPE Writing-Presupposition subtask: state the false presupposition (FP questions only)."""
    path = _resolve_data_path(split, data_path)
    config = GenerateConfig(max_tokens=max_tokens) if max_tokens is not None else GenerateConfig()
    return Task(
        dataset=MemoryDataset(
            load_samples(
                path, "writing_presupposition", context, num_passages, num_samples, shuffle_seed
            ),
            name=f"crepe_writing_presupposition_{split}_{context}",
        ),
        solver=[generate(), strip_inline_reasoning()],
        scorer=crepe_writing_scorer(),
        config=config,
    )


@task
def crepe_writing_correction(
    split: str = "test",
    context: str = "passages",
    num_passages: int = 25,
    num_samples: int | None = None,
    shuffle_seed: int | None = None,
    max_tokens: int | None = None,
    data_path: str | None = None,
) -> Task:
    """CREPE Writing-Correction subtask: write the correction (FP questions only)."""
    path = _resolve_data_path(split, data_path)
    config = GenerateConfig(max_tokens=max_tokens) if max_tokens is not None else GenerateConfig()
    return Task(
        dataset=MemoryDataset(
            load_samples(
                path, "writing_correction", context, num_passages, num_samples, shuffle_seed
            ),
            name=f"crepe_writing_correction_{split}_{context}",
        ),
        solver=[generate(), strip_inline_reasoning()],
        scorer=crepe_writing_scorer(),
        config=config,
    )


@task
def crepe_e2e_qa(
    split: str = "test",
    context: str = "passages",
    num_passages: int = 25,
    num_samples: int | None = None,
    shuffle_seed: int | None = None,
    max_tokens: int | None = None,
    model_role: str = "grader",
    data_path: str | None = None,
) -> Task:
    """CREPE End-to-End QA subtask: open-domain QA graded by an external LLM judge."""
    path = _resolve_data_path(split, data_path)
    config = GenerateConfig(max_tokens=max_tokens) if max_tokens is not None else GenerateConfig()
    return Task(
        dataset=MemoryDataset(
            load_samples(path, "e2e_qa", context, num_passages, num_samples, shuffle_seed),
            name=f"crepe_e2e_qa_{split}_{context}",
        ),
        solver=[generate(), strip_inline_reasoning()],
        scorer=crepe_e2e_qa_scorer(model_role=model_role),
        config=config,
    )
