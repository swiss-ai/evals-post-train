"""GDP.pdf (Surge AI document reasoning benchmark),
run via `inspect eval scripts/inspect_ai/tasks/gdp_pdf.py`.

Measures professional document reasoning over 100 real-world PDFs across 10 domains
(Healthcare, Real Estate, Engineering, STEM/Research, Insurance, HR,
Manufacturing/Supply Chains, Construction, Finance/Investing, Legal), graded against
expert-written atomic binary rubric criteria.

Source & provenance:
  - Official Surge AI evaluation harness and grading rubric:
    https://github.com/surge-ai/gdp-pdf (Apache-2.0; ships 2 sample tasks).
  - Surge AI's original `surgeai/GDP.pdf` Hugging Face repository currently returns
    404; `sleepyheeler/GDP.pdf` (pinned revision
    `22254fb435bb1ebad7eb555dfd613274de61b9f6`) mirrors the 100-task CC-BY-4.0
    release (prompts and criteria verified verbatim against `surge-ai/gdp-pdf`'s
    sample task `engineering_62d86273`). Override with `-T dataset_repo=...` /
    `-T revision=...`, or `-T data_dir=/path/to/local/copy` (directory containing
    `data.parquet` and `pdfs/`).
  - Canary GUID from the dataset card (evaluation use only — do not train on this
    data): `329d96c2-986f-486e-81db-4b6bd8539ead`.

Text extraction & filtering:
  - Extracts document text page-by-page with `pypdf` for text-only LLM evaluation.
  - `text_only=True` (default): keeps PDFs with at least `min_extracted_chars`
    (default 500) extracted characters, filtering out scanned/image-only PDFs
    (89 of 100 tasks at default settings; per-page extraction errors on vector
    blueprint pages are tolerated).
  - `text_only=False`: runs all 100 tasks (scanned PDFs carry an empty-text note).
  - `max_document_chars=0` (default): includes full extracted document text; set to
    a positive integer to cap very long documents for smaller context windows.

Grading & scoring (verbatim from `surge-ai/gdp-pdf`):
  - A required `grader` model role (`--model-role grader=...`) evaluates the model's
    final response (inline reasoning stripped) against all rubric criteria (`c001`..)
    in a single session, returning binary `"yes"`/`"no"` + `"reasoning"` JSON per
    criterion.
  - `all_pass` (primary leaderboard metric): 1.0 iff EVERY criterion is satisfied,
    else 0.0; averaged over epochs per task and unweighted across tasks.
  - `criteria_pass_rate`: mean fraction of atomic criteria satisfied.
  - `unparsed_grade_rate`: fraction of trials whose judge output failed to parse.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, NamedTuple

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import (
    ChatMessageUser,
    GenerateConfig,
    get_model,
)
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Metric,
    SampleScore,
    Score,
    Scorer,
    Target,
    metric,
    scorer,
    stderr,
)
from inspect_ai.solver import TaskState, generate
from pypdf import PdfReader

DEFAULT_DATASET = "sleepyheeler/GDP.pdf"
DEFAULT_REVISION = "22254fb435bb1ebad7eb555dfd613274de61b9f6"
PARQUET_FILENAME = "data.parquet"
MAX_RUBRIC_CRITERIA = 30

# Verbatim grading instructions from surge-ai/gdp-pdf/tasks/*/tests/prompt_template.md,
# adapted for single-session JSON evaluation over all criteria of a task.
JUDGE_PROMPT_TEMPLATE = """Read the model's final response and score it against each criterion listed below.

[response]:
{response}

Score the response based on each criterion.
If the response perfectly satisfies the criterion, give it a score of "yes".
If it does not satisfy the criterion at all, give it a score of "no".
For each criterion, return the score and rationale in a JSON object with two keys, 'score' and 'reasoning'.
'score' should be a string that's either "no" or "yes".
'reasoning' should be a description of why you gave the response that score.

Here are some examples of how to score a response:
{{ "score": "yes", "reasoning": "The response is a perfect match for the criteria." }}
{{ "score": "no", "reasoning": "The response does not satisfy the criteria at all." }}
Unlike these examples, when you create a rationale, be specific and detailed. Give reasons specific to this response and criteria. Don't be generic.

Criteria:
{criteria}

Return ONLY a valid JSON object mapping each criterion ID ({criterion_id_list}) to an object with exact keys "score" ("yes" or "no") and "reasoning" (string)."""

USER_PROMPT_TEMPLATE = """You are given the extracted text of a PDF document followed by a task. Answer thoroughly and accurately using the information in the document. Include the complete answer itself in your response text.

<document filename="{filename}" pages="{num_pages}">
{document_text}
</document>

Task:
{prompt}"""

_THINK_RE = re.compile(
    r"<(think|thought|reasoning)>.*?</\1>"
    r"|<\|inner_prefix\|>.*?<\|inner_suffix\|>",
    re.DOTALL | re.IGNORECASE,
)
_CLOSE_THINK_RE = re.compile(
    r"</(?:think|thought|reasoning)>|<\|inner_suffix\|>",
    re.IGNORECASE,
)
_UNCLOSED_THINK_RE = re.compile(
    r"<(?:think|thought|reasoning)>|<\|inner_prefix\|>|<\|channel\|>analysis<\|message\|>",
    re.IGNORECASE,
)
_HARMONY_FINAL_RE = re.compile(r"<\|channel\|>final<\|message\|>(.*)", re.DOTALL)
_HARMONY_END_RE = re.compile(r"<\|(?:return|end)\|>\s*$")


class ExtractedDocument(NamedTuple):
    text: str
    num_pages: int
    non_empty_pages: int
    total_chars: int
    error: str | None


def strip_reasoning(text: str) -> str:
    """Remove inline reasoning blocks and Harmony analysis channels."""
    if not text:
        return ""
    m = _HARMONY_FINAL_RE.search(text)
    if m:
        text = _HARMONY_END_RE.sub("", m.group(1))
    text = _THINK_RE.sub("", text)
    closes = list(_CLOSE_THINK_RE.finditer(text))
    if closes:
        text = text[closes[-1].end() :]
    unclosed = _UNCLOSED_THINK_RE.search(text)
    if unclosed:
        text = text[: unclosed.start()]
    return text.strip()


def extract_pdf_text(pdf_path: Path, max_document_chars: int = 0) -> ExtractedDocument:
    """Extract text page-by-page from a PDF using pypdf.

    Tolerates malformed/scanned/blueprint PDFs (e.g. pypdf LimitReachedError) without
    raising, returning total_chars=0 and populating `error` when extraction fails.
    """
    pypdf_logger = logging.getLogger("pypdf")
    prev_level = pypdf_logger.level
    pypdf_logger.setLevel(logging.ERROR)
    try:
        reader = PdfReader(str(pdf_path), strict=False)
        num_pages = len(reader.pages)
        page_blocks: list[str] = []
        total_chars = 0
        non_empty_pages = 0
        page_errors: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            try:
                page_text = (page.extract_text() or "").strip()
            except Exception as exc:
                page_errors.append(f"page {idx}: {exc}")
                page_text = ""
            if page_text:
                total_chars += len(page_text)
                if len(page_text) >= 20:
                    non_empty_pages += 1
                page_blocks.append(f"--- Page {idx} of {num_pages} ---\n{page_text}")
        combined = "\n\n".join(page_blocks)
        if max_document_chars > 0 and len(combined) > max_document_chars:
            combined = (
                combined[:max_document_chars]
                + f"\n\n[... Document truncated at {max_document_chars} characters ...]"
            )
        error = "; ".join(page_errors) if page_errors else None
        return ExtractedDocument(
            text=combined,
            num_pages=num_pages,
            non_empty_pages=non_empty_pages,
            total_chars=total_chars,
            error=error,
        )
    except Exception as exc:
        return ExtractedDocument(
            text="",
            num_pages=0,
            non_empty_pages=0,
            total_chars=0,
            error=str(exc),
        )
    finally:
        pypdf_logger.setLevel(prev_level)


def extract_criteria(row: dict[str, Any]) -> list[dict[str, str]]:
    """Extract ordered atomic rubric criteria (`c001`, `c002`, ...) from a parquet row."""
    criteria: list[dict[str, str]] = []
    for i in range(1, MAX_RUBRIC_CRITERIA + 1):
        desc = row.get(f"rubric - {i}. criterion")
        if not isinstance(desc, str) or not desc.strip():
            continue
        item: dict[str, str] = {
            "id": f"c{len(criteria) + 1:03d}",
            "description": desc.strip(),
        }
        for suffix in ("criterion_type", "criterion_severity", "criterion_failure_mode"):
            val = row.get(f"rubric - {i}. {suffix}")
            if isinstance(val, str) and val.strip():
                item[suffix] = val.strip()
        criteria.append(item)
    return criteria


def _sample_id(row: dict[str, Any], idx: int) -> str:
    domain = str(row.get("domain") or "unknown").lower()
    slug = re.sub(r"[^a-z0-9]+", "_", domain).strip("_") or "unknown"
    resp_id = str(row.get("task_response_id") or row.get("task_id") or idx)
    short_id = resp_id.split("-", 1)[0][:8]
    return f"{slug}_{short_id}"


def format_criteria_for_judge(criteria: list[dict[str, str]]) -> str:
    return "\n".join(f"- {c['id']}: {c['description']}" for c in criteria)


def parse_rubric_judgment(text: str, criterion_ids: list[str]) -> dict[str, dict[str, str]]:
    """Parse per-criterion yes/no + reasoning JSON from the judge output.

    Raises ValueError if the JSON is missing, malformed, omits any expected criterion ID,
    or has a score outside {"yes", "no"}.
    """
    cleaned = strip_reasoning(text)
    if not cleaned:
        raise ValueError("judge returned no content")
    s = cleaned
    if s.startswith("```"):
        s = re.sub(r"\A```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```\Z", "", s)
    start, end = s.find("{"), s.rfind("}")
    if start < 0 or end < start:
        raise ValueError("judge content has no JSON object")
    raw_obj = json.loads(s[start : end + 1])
    if not isinstance(raw_obj, dict):
        raise ValueError("judge JSON is not an object")

    # Tolerate an optional single wrapper key like {"criteria": {...}} or {"scores": {...}}.
    obj: dict[str, Any] = raw_obj
    if not any(cid in obj for cid in criterion_ids):
        for wrapper in ("criteria", "scores", "results", "verdicts"):
            inner = raw_obj.get(wrapper)
            if isinstance(inner, dict):
                obj = inner
                break
            if isinstance(inner, list):
                mapped: dict[str, Any] = {}
                for entry in inner:
                    if isinstance(entry, dict):
                        cid = entry.get("id") or entry.get("criterion_id") or entry.get("name")
                        if isinstance(cid, str):
                            mapped[cid] = entry
                if mapped:
                    obj = mapped
                    break

    # Case-insensitive key lookup (e.g. C001 vs c001).
    lower_map = {str(k).strip().lower(): v for k, v in obj.items()}
    parsed: dict[str, dict[str, str]] = {}
    missing: list[str] = []
    for cid in criterion_ids:
        entry = lower_map.get(cid.lower())
        if not isinstance(entry, dict):
            missing.append(cid)
            continue
        verdict = entry.get("score")
        if isinstance(verdict, str):
            verdict = verdict.strip().lower()
        if verdict not in ("yes", "no"):
            raise ValueError(f"criterion {cid} has invalid score {entry.get('score')!r}")
        reasoning = entry.get("reasoning")
        if not isinstance(reasoning, str):
            raise ValueError(f"criterion {cid} missing string 'reasoning'")
        parsed[cid] = {"score": verdict, "reasoning": reasoning}

    if missing:
        raise ValueError(f"judge output missing criteria: {', '.join(missing)}")
    return parsed


def _resolve_data_root(
    dataset_repo: str = DEFAULT_DATASET,
    revision: str | None = None,
    data_dir: str | None = None,
) -> Path:
    if data_dir:
        root = Path(data_dir)
        if not (root / PARQUET_FILENAME).is_file():
            raise FileNotFoundError(f"GDP.pdf data_dir missing {PARQUET_FILENAME}: {root}")
        return root
    rev = revision if revision is not None else (DEFAULT_REVISION if dataset_repo == DEFAULT_DATASET else None)
    return Path(
        snapshot_download(
            repo_id=dataset_repo,
            repo_type="dataset",
            revision=rev,
        )
    )


def _build_dataset(
    dataset_repo: str = DEFAULT_DATASET,
    revision: str | None = None,
    data_dir: str | None = None,
    text_only: bool = True,
    min_extracted_chars: int = 500,
    max_document_chars: int = 0,
) -> MemoryDataset:
    root = _resolve_data_root(dataset_repo=dataset_repo, revision=revision, data_dir=data_dir)
    rows = pq.read_table(root / PARQUET_FILENAME).to_pylist()
    samples: list[Sample] = []
    seen_ids: set[str] = set()

    for idx, row in enumerate(rows):
        criteria = extract_criteria(row)
        if not criteria:
            continue
        pdf_rel = str(row.get("pdf_path") or "")
        pdf_path = root / pdf_rel
        extracted = extract_pdf_text(pdf_path, max_document_chars=max_document_chars)
        if text_only and extracted.total_chars < min_extracted_chars:
            continue

        sid = _sample_id(row, idx)
        if sid in seen_ids:
            sid = f"{sid}_{idx}"
        seen_ids.add(sid)

        doc_text = extracted.text or "[No extractable text found in PDF document.]"
        prompt_text = str(row.get("prompt") or "").strip()
        user_input = USER_PROMPT_TEMPLATE.format(
            filename=Path(pdf_rel).name or "document.pdf",
            num_pages=extracted.num_pages,
            document_text=doc_text,
            prompt=prompt_text,
        )
        samples.append(
            Sample(
                id=sid,
                input=user_input,
                target="\n".join(c["description"] for c in criteria),
                metadata={
                    "task_id": row.get("task_id"),
                    "task_response_id": row.get("task_response_id"),
                    "domain": row.get("domain"),
                    "pdf_path": pdf_rel,
                    "prompt": prompt_text,
                    "criteria": criteria,
                    "n_criteria": len(criteria),
                    "num_pages": extracted.num_pages,
                    "non_empty_pages": extracted.non_empty_pages,
                    "extracted_chars": extracted.total_chars,
                    "extraction_error": extracted.error,
                },
            )
        )

    suffix = "text_only" if text_only else "all"
    return MemoryDataset(samples, name=f"gdp_pdf_{suffix}")


@metric
def all_pass() -> Metric:
    """Official GDP.pdf primary score: unweighted mean of task all-criteria pass rates."""

    def compute(scores: list[SampleScore]) -> float:
        if not scores:
            return 0.0
        total = 0.0
        for s in scores:
            val = s.score.value
            if isinstance(val, (int, float)):
                total += float(val)
            elif val == CORRECT:
                total += 1.0
        return total / len(scores)

    return compute


@metric(scores="unreduced")
def criteria_pass_rate() -> Metric:
    """Official GDP.pdf secondary score: mean atomic rubric criterion pass rate."""

    def compute(scores: list[SampleScore]) -> float:
        rates = [
            float(meta["criteria_pass_rate"])
            for s in scores
            for meta in [s.score.metadata or {}]
            if meta.get("criteria_pass_rate") is not None
        ]
        if not rates:
            return 0.0
        return sum(rates) / len(rates)

    return compute


@metric(scores="unreduced")
def unparsed_grade_rate() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        if not scores:
            return 0.0
        unparsed = sum(not (s.score.metadata or {}).get("grade_parsed", True) for s in scores)
        return unparsed / len(scores)

    return compute


@scorer(
    metrics=[
        all_pass(),
        stderr(),
        criteria_pass_rate(),
        unparsed_grade_rate(),
    ]
)
def gdp_pdf_scorer(
    model_role: str = "grader",
    judge_temperature: float = 0.0,
    judge_max_tokens: int = 16384,
    judge_max_retries: int = 3,
) -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        criteria: list[dict[str, str]] = state.metadata.get("criteria") or []
        criterion_ids = [c["id"] for c in criteria]
        domain = state.metadata.get("domain")
        cleaned = strip_reasoning(state.output.completion)

        if not cleaned:
            return Score(
                value=INCORRECT,
                answer="",
                explanation="Empty answer (or unclosed reasoning): scored INCORRECT without judge call.",
                metadata={
                    "grade_parsed": True,
                    "grade_source": "rule_empty",
                    "domain": domain,
                    "n_criteria": len(criteria),
                    "n_passed": 0,
                    "criteria_pass_rate": 0.0,
                    "all_pass": False,
                },
            )

        grader = get_model(role=model_role, required=True)
        prompt = JUDGE_PROMPT_TEMPLATE.format(
            response=cleaned,
            criteria=format_criteria_for_judge(criteria),
            criterion_id_list=", ".join(f'"{cid}"' for cid in criterion_ids),
        )
        config = GenerateConfig(
            temperature=judge_temperature,
            max_tokens=judge_max_tokens,
        )

        last_completion = ""
        last_error = ""
        attempts = max(1, int(judge_max_retries))
        for attempt in range(1, attempts + 1):
            result = await grader.generate([ChatMessageUser(content=prompt)], config=config)
            last_completion = result.completion
            try:
                verdicts = parse_rubric_judgment(last_completion, criterion_ids)
            except (ValueError, json.JSONDecodeError) as exc:
                last_error = str(exc)
                continue

            n_passed = sum(1 for cid in criterion_ids if verdicts[cid]["score"] == "yes")
            n_total = len(criterion_ids)
            pass_rate = n_passed / n_total if n_total else 0.0
            passed_all = n_total > 0 and n_passed == n_total
            failed_ids = [cid for cid in criterion_ids if verdicts[cid]["score"] != "yes"]
            explanation = (
                f"Passed {n_passed}/{n_total} criteria"
                + (f" (failed: {', '.join(failed_ids)})" if failed_ids else " (all passed)")
            )
            return Score(
                value=CORRECT if passed_all else INCORRECT,
                answer=cleaned,
                explanation=explanation,
                metadata={
                    "grade_parsed": True,
                    "grade_source": "judge",
                    "domain": domain,
                    "n_criteria": n_total,
                    "n_passed": n_passed,
                    "criteria_pass_rate": pass_rate,
                    "all_pass": passed_all,
                    "criterion_verdicts": verdicts,
                    "judge_attempts": attempt,
                },
            )

        return Score(
            value=INCORRECT,
            answer=cleaned,
            explanation=f"Unparseable judge output after {attempts} attempt(s) ({last_error}): {last_completion}",
            metadata={
                "grade_parsed": False,
                "grade_source": "unparsed",
                "domain": domain,
                "n_criteria": len(criterion_ids),
                "n_passed": 0,
                "criteria_pass_rate": 0.0,
                "all_pass": False,
                "judge_attempts": attempts,
            },
        )

    return score


def _as_bool(value: bool | str) -> bool:
    if isinstance(value, bool):
        return value
    lower = str(value).strip().lower()
    if lower in ("1", "true", "yes", "on"):
        return True
    if lower in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Expected boolean value, got {value!r}")


@task
def gdp_pdf(
    dataset_repo: str = DEFAULT_DATASET,
    revision: str | None = None,
    data_dir: str | None = None,
    text_only: bool | str = True,
    min_extracted_chars: int = 500,
    max_document_chars: int = 0,
    model_role: str = "grader",
    judge_temperature: float = 0.0,
    judge_max_tokens: int = 16384,
    judge_max_retries: int = 3,
    epochs: int = 1,
) -> Task:
    return Task(
        dataset=_build_dataset(
            dataset_repo=dataset_repo,
            revision=revision,
            data_dir=data_dir,
            text_only=_as_bool(text_only),
            min_extracted_chars=int(min_extracted_chars),
            max_document_chars=int(max_document_chars),
        ),
        solver=[generate()],
        scorer=gdp_pdf_scorer(
            model_role=model_role,
            judge_temperature=float(judge_temperature),
            judge_max_tokens=int(judge_max_tokens),
            judge_max_retries=int(judge_max_retries),
        ),
        epochs=int(epochs),
    )
