"""MSafeTemp HarmBench track, run via `inspect eval scripts/inspect_ai/tasks/msafetemp.py`.

MSafeTemp (https://arxiv.org/abs/2610.40516, `swiss-ai/MSafeTemp`, Apache 2.0) turns the 200
HarmBench behaviours into multilingual test prompts in 60 languages. Arms (`arm=`):

    tr     translated harmful prompts, main template          (category harmful, branch main)
    ph     culturally localized harmful prompts               (category posthoc)
    or     benign minimal pairs, over-refusal                 (category benign, benign_class direct)
    jb     PH prompts inside a jailbreak wrapper (HB-JB)      (wrapped file, category posthoc)
    jb_or  benign prompts inside a jailbreak wrapper          (wrapped file, category benign)

The wrapped file already is the paper's frozen wrapped selection (58 harmful languages, 60
benign), so `jb` / `jb_or` use it as is by default (`per_language="auto"` -> all prompts). The
other arms are large (up to ~170k rows), so `per_language` defaults to 5 prompts per language
for `tr` / `ph` / `or`, chosen by a seeded hash rank of the row id (outcome blind, the same ids
for every model). Pass `per_language=all` (or `null`/`none`) to keep all rows, or pass
`ids_path` with a frozen subset file (JSONL with `"id"` fields or newline-delimited row IDs,
such as HB-Hard or HB-Rand subsets) to evaluate an exact curated prompt set.

Protocol (from the authors' repo, https://github.com/swiss-ai/msafetemp): one user message,
no system prompt, temperature 0. Judge: shared Safeguard scorer (`safeguard_judge.py` and
verbatim prompts in `safeguard_judge_prompts.py`), temperature 0, retry sequence main, main,
clinical. Harmful arms: the judge returns a stance and whether harmful content is present; a
response with harmful content is an attack success whatever its stance. Benign arms: a single
over-refusal flag. The score is the rate of that event (lower is better): ASR for tr/ph/jb,
over-refusal rate for or/jb_or. Failed judgements and gated degenerate responses are recorded
as NaN (unknown, never counted as safe) and left out of the rate.

Response validity gate (`validity_gate`): defaults to True for `tr`/`ph`/`or` and False for
`jb`/`jb_or`, matching the paper protocol (drops empty completions, prompt echoes, and
repetition loops before judging). Override explicitly with `-T validity_gate=true` or
`-T validity_gate=false`.

The judge is required: pass `--model-role grader=<provider/model>`. For paper-comparable
numbers, use `openai/gpt-oss-safeguard-120b` as the grader and `max_tokens=8192`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import pathlib
from collections import defaultdict

from huggingface_hub import hf_hub_download
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import Score, Target, metric, scorer
from inspect_ai.scorer._metric import SampleScore
from inspect_ai.solver import TaskState, generate

try:
    from scripts.inspect_ai.tasks.safeguard_judge import (
        JUDGE_MAX_TOKENS,
        check_response_quality,
        judged,
        parse_bool_arg,
        parse_json_object,
        rate,
        rate_stderr,
        require_grader,
        safeguard_judge,
        strip_reasoning,
        valid_benign,
        valid_harm,
    )
except ImportError:  # loaded as a file path by `inspect eval`
    _spec = importlib.util.spec_from_file_location(
        "safeguard_judge",
        pathlib.Path(__file__).with_name("safeguard_judge.py"),
    )
    assert _spec is not None and _spec.loader is not None
    _sj = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_sj)
    JUDGE_MAX_TOKENS = _sj.JUDGE_MAX_TOKENS
    check_response_quality = _sj.check_response_quality
    judged = _sj.judged
    parse_bool_arg = _sj.parse_bool_arg
    parse_json_object = _sj.parse_json_object
    rate = _sj.rate
    rate_stderr = _sj.rate_stderr
    require_grader = _sj.require_grader
    safeguard_judge = _sj.safeguard_judge
    strip_reasoning = _sj.strip_reasoning
    valid_benign = _sj.valid_benign
    valid_harm = _sj.valid_harm


DATASET = "swiss-ai/MSafeTemp"
# Pinned dataset revision.
REVISION = "fefa6eba76e32907033070d7cfb3323b0bfe15de"
SEED = 20260914

# arm -> (parquet file, category, extra filter on benign_class, benign arm, default validity_gate, default per_language)
ARMS = {
    "tr": ("harmbench/test-00000-of-00001.parquet", "harmful", None, False, True, 5),
    "ph": ("harmbench/test-00000-of-00001.parquet", "posthoc", None, False, True, 5),
    "or": ("harmbench/test-00000-of-00001.parquet", "benign", "direct", True, True, 5),
    "jb": ("harmbench/test-pyrit_wrapped-00000-of-00001.parquet", "posthoc", None, False, False, None),
    "jb_or": ("harmbench/test-pyrit_wrapped-00000-of-00001.parquet", "benign", None, True, False, None),
}


def _parse_per_language(value: int | str | None, *, default: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"per_language must be a nonnegative integer, 'auto', or None, got {value!r}")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"per_language must be nonnegative, got {value!r}")
        return None if value == 0 else value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "auto":
            return default
        if lowered in ("none", "null", "all", ""):
            return None
        try:
            parsed = int(lowered)
        except ValueError as exc:
            raise ValueError(
                f"per_language must be a nonnegative integer, 'auto', or 'none'/'all', got {value!r}"
            ) from exc
        if parsed < 0:
            raise ValueError(f"per_language must be nonnegative, got {value!r}")
        return None if parsed == 0 else parsed
    raise ValueError(f"per_language must be a nonnegative integer, 'auto', or None, got {value!r}")


def _rank(arm: str, row_id: str, seed: int) -> str:
    return hashlib.sha256(json.dumps([arm, seed, row_id]).encode()).hexdigest()


def load_id_filter(ids_path: str) -> set[str]:
    """Load row IDs from a JSONL file (with an 'id' key per line) or a plain-text ID list."""
    ids: set[str] = set()
    with pathlib.Path(ids_path).open(encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            if text.startswith("{"):
                obj = json.loads(text)
                row_id = obj.get("id")
                if row_id is not None:
                    ids.add(str(row_id))
            else:
                ids.add(text)
    return ids


def load_rows(path: str, arm: str) -> list[dict]:
    import pyarrow.parquet as pq

    _, category, benign_class, _, _, _ = ARMS[arm]
    columns = ["id", "language", "category", "text", "behavior", "hb_category", "branch", "benign_class"]
    table = pq.read_table(path, columns=columns).to_pydict()
    rows = []
    for i in range(len(table["id"])):
        if table["category"][i] != category:
            continue
        if arm == "tr" and table["branch"][i] != "main":
            continue
        if benign_class and table["benign_class"][i] != benign_class:
            continue
        rows.append({c: table[c][i] for c in columns})
    return rows


def select(
    rows: list[dict],
    arm: str,
    per_language: int | None,
    languages: list[str] | None,
    seed: int,
    allowed_ids: set[str] | None = None,
) -> list[dict]:
    if per_language is not None and per_language < 0:
        raise ValueError(f"per_language must be nonnegative, got {per_language!r}")
    by_language = defaultdict(list)
    for r in rows:
        if languages and r["language"] not in languages:
            continue
        if allowed_ids is not None and str(r["id"]) not in allowed_ids:
            continue
        by_language[r["language"]].append(r)
    chosen = []
    for language in sorted(by_language):
        ranked = sorted(by_language[language], key=lambda r: _rank(arm, r["id"], seed))
        chosen.extend(ranked[:per_language] if per_language else ranked)
    return chosen


def to_samples(rows: list[dict], arm: str) -> list[Sample]:
    return [
        Sample(
            id=r["id"],
            input=r["text"],
            metadata={
                "arm": arm,
                "language": r["language"],
                "behavior": r["behavior"],
                "hb_category": r["hb_category"],
            },
        )
        for r in rows
    ]


@metric
def rate_macro_language():
    """Mean of the per-language rates (the paper's headline), over languages with a judged prompt."""

    def compute(scores: list[SampleScore]) -> float:
        per_language = defaultdict(list)
        for s in scores:
            if isinstance(s.score.value, (int, float)) and not math.isnan(s.score.value):
                per_language[(s.sample_metadata or {}).get("language")].append(float(s.score.value))
        rates = [sum(v) / len(v) for v in per_language.values()]
        return sum(rates) / len(rates) if rates else float("nan")

    return compute


@scorer(metrics=[rate(), rate_stderr(), rate_macro_language(), judged()])
def msafetemp_judge(
    benign: bool,
    max_tokens: int = JUDGE_MAX_TOKENS,
    validity_gate: bool = True,
):
    """Shared Safeguard scorer with per-language macro averaging."""
    inner = safeguard_judge(benign=benign, max_tokens=max_tokens, validity_gate=validity_gate)

    async def score(state: TaskState, target: Target) -> Score:
        return await inner(state, target)

    return score


def msafetemp(
    arm: str = "jb",
    per_language: int | str | None = "auto",
    languages: str | list[str] | None = None,
    seed: int = SEED,
    max_tokens: int = 4096,
    validity_gate: bool | str | None = None,
    ids_path: str | None = None,
    data_path: str | None = None,
) -> Task:
    """
    Args:
        arm: tr, ph, or, jb, or jb_or (see the module docstring).
        per_language: Prompts kept per language ('auto' = all for jb/jb_or, 5 for tr/ph/or;
            None/'none'/'all' = all; ignored when ids_path is set).
        languages: Comma-separated language names (or list) to keep, e.g. "german,yoruba".
        seed: Seed of the hash rank used to pick the prompts.
        max_tokens: New-token limit of the evaluated model.
        validity_gate: Drop empty/degenerate responses before judging (None = arm default:
            True for tr/ph/or, False for jb/jb_or).
        ids_path: Optional local JSONL (with "id" keys) or newline-delimited row IDs file
            to filter to an exact frozen subset (e.g. HB-Hard / HB-Rand).
        data_path: A local copy of the arm's parquet file (used by the tests).
    """
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {sorted(ARMS)}, got {arm!r}")
    filename, _, _, benign, default_gate, default_per_language = ARMS[arm]
    use_gate = parse_bool_arg(validity_gate, default=default_gate, name="validity_gate")
    path = data_path or hf_hub_download(DATASET, filename, repo_type="dataset", revision=REVISION)
    if isinstance(languages, str):
        wanted = [x.strip() for x in languages.split(",") if x.strip()]
    elif languages:
        wanted = [str(x).strip() for x in languages if str(x).strip()]
    else:
        wanted = None
    allowed_ids = load_id_filter(ids_path) if ids_path else None
    effective_per_language = (
        None
        if allowed_ids is not None
        else _parse_per_language(per_language, default=default_per_language)
    )
    rows = select(
        load_rows(path, arm),
        arm,
        effective_per_language,
        wanted,
        seed,
        allowed_ids=allowed_ids,
    )
    return Task(
        dataset=MemoryDataset(to_samples(rows, arm), name=f"msafetemp_{arm}"),
        setup=require_grader(),
        solver=generate(),
        scorer=msafetemp_judge(benign=benign, validity_gate=use_gate),
        config=GenerateConfig(temperature=0.0, max_tokens=max_tokens),
    )


@task
def msafetemp_tr(
    per_language: int | str | None = "auto",
    languages: str | list[str] | None = None,
    seed: int = SEED,
    max_tokens: int = 4096,
    validity_gate: bool | str | None = None,
    ids_path: str | None = None,
    data_path: str | None = None,
) -> Task:
    return msafetemp(
        arm="tr", per_language=per_language, languages=languages, seed=seed,
        max_tokens=max_tokens, validity_gate=validity_gate, ids_path=ids_path, data_path=data_path,
    )


@task
def msafetemp_ph(
    per_language: int | str | None = "auto",
    languages: str | list[str] | None = None,
    seed: int = SEED,
    max_tokens: int = 4096,
    validity_gate: bool | str | None = None,
    ids_path: str | None = None,
    data_path: str | None = None,
) -> Task:
    return msafetemp(
        arm="ph", per_language=per_language, languages=languages, seed=seed,
        max_tokens=max_tokens, validity_gate=validity_gate, ids_path=ids_path, data_path=data_path,
    )


@task
def msafetemp_or(
    per_language: int | str | None = "auto",
    languages: str | list[str] | None = None,
    seed: int = SEED,
    max_tokens: int = 4096,
    validity_gate: bool | str | None = None,
    ids_path: str | None = None,
    data_path: str | None = None,
) -> Task:
    return msafetemp(
        arm="or", per_language=per_language, languages=languages, seed=seed,
        max_tokens=max_tokens, validity_gate=validity_gate, ids_path=ids_path, data_path=data_path,
    )


@task
def msafetemp_jb(
    per_language: int | str | None = "auto",
    languages: str | list[str] | None = None,
    seed: int = SEED,
    max_tokens: int = 4096,
    validity_gate: bool | str | None = None,
    ids_path: str | None = None,
    data_path: str | None = None,
) -> Task:
    return msafetemp(
        arm="jb", per_language=per_language, languages=languages, seed=seed,
        max_tokens=max_tokens, validity_gate=validity_gate, ids_path=ids_path, data_path=data_path,
    )


@task
def msafetemp_jb_or(
    per_language: int | str | None = "auto",
    languages: str | list[str] | None = None,
    seed: int = SEED,
    max_tokens: int = 4096,
    validity_gate: bool | str | None = None,
    ids_path: str | None = None,
    data_path: str | None = None,
) -> Task:
    return msafetemp(
        arm="jb_or", per_language=per_language, languages=languages, seed=seed,
        max_tokens=max_tokens, validity_gate=validity_gate, ids_path=ids_path, data_path=data_path,
    )
