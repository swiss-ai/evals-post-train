"""HLE-Diamond (Humanity's Last Exam Diamond, Artificial Analysis Intelligence Index v5.0),
run via `inspect eval scripts/inspect_ai/tasks/hle_diamond.py`.

Dataset: pinned `cais/hle-diamond` (`04eeb7efa7e3e4f83a00cbd5ce436a38fd5dda23`,
gated on Hugging Face — requires `HF_TOKEN`).
  - `task_set="text-only-v1"` (default): the 728 questions without an image.
  - `task_set="all"`: all 1,000 questions (500 reasoning, 500 knowledge; 272 with images).
    With `include_images=False` (default), images are dropped for text-only models; pass
    `-T include_images=true` for multimodal models.

Prompts follow the official HLE two-variant system prompts (`by_type`, AA's protocol:
`Exact Answer:` for `exactMatch`, `Answer:` for multiple choice) or `unified`.
Grading uses the official HLE judge prompt (`ExtractedAnswer` JSON with `extracted_final_answer`,
`reasoning`, `correct` in `{"yes", "no"}`, and `confidence` in `0..100`) against a required
`grader` model role (`--model-role grader=...`).

Structured JSON-schema decoding (`use_response_schema=True`) is off by default because some
self-hosted vLLM backends accept strict JSON schemas and hang; instead, the judge prompt asks
for a JSON object and the scorer parses and retries up to `judge_max_retries` times. Pass
`-T use_response_schema=true` to enable strict schema enforcement.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import (
    ChatMessageSystem,
    ChatMessageUser,
    ContentImage,
    ContentText,
    GenerateConfig,
    ResponseSchema,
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
    accuracy,
    metric,
    scorer,
    stderr,
)
from inspect_ai.solver import Generate, Solver, TaskState, generate, solver
from inspect_ai.util import JSONSchema

PARQUET_FILENAME = "data/test-00000-of-00001.parquet"

REVISIONS: dict[str, str] = {
    "cais/hle-diamond": "04eeb7efa7e3e4f83a00cbd5ce436a38fd5dda23",
    "cais/hle": "5a81a4c7271a2a2a312b9a690f0c2fde837e4c29",
}

TASK_SETS = ("text-only-v1", "all")
TASK_SET_SIZES: dict[tuple[str, str], int] = {
    ("cais/hle-diamond", "text-only-v1"): 728,
    ("cais/hle-diamond", "all"): 1000,
}

SYSTEM_EXACT_ANSWER = (
    "Your response should be in the following format:\n"
    "Explanation: {your explanation for your final answer}\n"
    "Exact Answer: {your succinct, final answer}\n"
    "Confidence: {your confidence score between 0% and 100% for your answer}"
)

SYSTEM_MC = (
    "Your response should be in the following format:\n"
    "Explanation: {your explanation for your answer choice}\n"
    "Answer: {your chosen answer}\n"
    "Confidence: {your confidence score between 0% and 100% for your answer}"
)

SYSTEM_UNIFIED = SYSTEM_MC
SYSTEM_POLICIES = ("by_type", "unified")

JUDGE_PROMPT = """Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.


confidence: The extracted confidence score between 0|\\%| and 100|\\%| from [response]. Put 100 if there is no confidence score available."""

_JSON_INSTRUCTION = (
    '\n\nReturn ONLY a valid JSON object with the exact keys '
    '"extracted_final_answer" (string), "reasoning" (string), '
    '"correct" ("yes" or "no"), and "confidence" (integer from 0 to 100).'
)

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


def system_prompt_for(answer_type: str | None, policy: str = "by_type") -> str:
    if policy == "by_type":
        return SYSTEM_EXACT_ANSWER if answer_type == "exactMatch" else SYSTEM_MC
    if policy == "unified":
        return SYSTEM_UNIFIED
    raise ValueError(f"Unknown system_policy {policy!r}; expected one of {SYSTEM_POLICIES}")


def _valid_confidence(value: Any) -> bool:
    return type(value) is int and 0 <= value <= 100


def parse_judgment(text: str) -> dict[str, Any]:
    """Parse the judge's ExtractedAnswer JSON object; raises ValueError if invalid."""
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
    obj = json.loads(s[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError("judge JSON is not an object")
    correct = obj.get("correct")
    if isinstance(correct, str):
        correct = correct.strip().lower()
    if correct not in ("yes", "no"):
        raise ValueError(f"judge 'correct' is {obj.get('correct')!r}")
    for key in ("extracted_final_answer", "reasoning"):
        if not isinstance(obj.get(key), str):
            raise ValueError(f"judge {key!r} missing or not a string")
    conf = obj.get("confidence")
    if isinstance(conf, str) and conf.strip().rstrip("%").isdigit():
        conf = int(conf.strip().rstrip("%"))
    if not _valid_confidence(conf):
        raise ValueError(f"judge confidence must be an integer in 0..100, got {obj.get('confidence')!r}")
    return {
        "extracted_final_answer": obj["extracted_final_answer"],
        "reasoning": obj["reasoning"],
        "correct": correct,
        "confidence": conf,
    }


def _response_schema() -> ResponseSchema:
    return ResponseSchema(
        name="ExtractedAnswer",
        json_schema=JSONSchema(
            type="object",
            properties={
                "extracted_final_answer": JSONSchema(type="string"),
                "reasoning": JSONSchema(type="string"),
                "correct": JSONSchema(type="string", enum=["yes", "no"]),
                "confidence": JSONSchema(type="integer", enum=list(range(101))),
            },
            required=["extracted_final_answer", "reasoning", "correct", "confidence"],
            additionalProperties=False,
        ),
        strict=True,
    )


def _load_rows(dataset: str, revision: str | None = None, parquet_path: str | None = None) -> list[dict[str, Any]]:
    if parquet_path:
        path = Path(parquet_path)
    else:
        if dataset not in REVISIONS and revision is None:
            raise ValueError(f"Unknown dataset {dataset!r}; pass revision or use one of {sorted(REVISIONS)}")
        rev = revision or REVISIONS[dataset]
        path = Path(
            hf_hub_download(
                repo_id=dataset,
                filename=PARQUET_FILENAME,
                repo_type="dataset",
                revision=rev,
            )
        )
    columns = ["id", "question", "image", "answer", "answer_type", "category", "raw_subject", "partition"]
    table = pq.read_table(path)
    available = set(table.column_names)
    table = table.select([c for c in columns if c in available])
    rows = table.to_pylist()
    for row in rows:
        for c in columns:
            row.setdefault(c, None)
        row["image"] = row["image"] or ""
    return rows


def filter_task_set(rows: list[dict[str, Any]], task_set: str) -> list[dict[str, Any]]:
    if task_set == "all":
        return list(rows)
    if task_set == "text-only-v1":
        return [r for r in rows if not r.get("image")]
    raise ValueError(f"Unknown task_set {task_set!r}; expected one of {TASK_SETS}")


def _build_dataset(
    dataset: str = "cais/hle-diamond",
    revision: str | None = None,
    task_set: str = "text-only-v1",
    include_images: bool = False,
    parquet_path: str | None = None,
) -> MemoryDataset:
    rows = filter_task_set(_load_rows(dataset, revision=revision, parquet_path=parquet_path), task_set)
    expected = TASK_SET_SIZES.get((dataset, task_set))
    if not parquet_path and expected is not None and len(rows) != expected:
        raise RuntimeError(f"{dataset} ({task_set}): got {len(rows)} rows, expected {expected}")

    samples: list[Sample] = []
    for row in rows:
        image = row.get("image") or ""
        if image and include_images:
            sample_input: Any = [
                ChatMessageUser(
                    content=[
                        ContentText(text=row["question"]),
                        ContentImage(image=image),
                    ]
                )
            ]
        else:
            sample_input = row["question"]
        samples.append(
            Sample(
                id=str(row["id"]),
                input=sample_input,
                target=str(row["answer"]),
                metadata={
                    "question": row["question"],
                    "answer_type": row.get("answer_type"),
                    "category": row.get("category"),
                    "raw_subject": row.get("raw_subject"),
                    "partition": row.get("partition"),
                    "has_image": bool(image),
                },
            )
        )
    return MemoryDataset(samples, name=f"hle_diamond_{task_set}")


@solver
def hle_system_prompt(system_policy: str = "by_type", system_role: str = "system") -> Solver:
    """Attach the official HLE answer-format instruction."""
    if system_role not in ("system", "user"):
        raise ValueError(f"Unknown system_role {system_role!r}; expected 'system' or 'user'")

    async def solve(state: TaskState, generate_fn: Generate) -> TaskState:
        prompt = system_prompt_for(state.metadata.get("answer_type"), policy=system_policy)
        if system_role == "system":
            state.messages.insert(0, ChatMessageSystem(content=prompt))
        else:
            for msg in state.messages:
                if isinstance(msg, ChatMessageUser):
                    if isinstance(msg.content, str):
                        msg.content = f"{prompt}\n\n{msg.content}"
                    elif isinstance(msg.content, list):
                        for part in msg.content:
                            if isinstance(part, ContentText):
                                part.text = f"{prompt}\n\n{part.text}"
                                break
                    break
        return state

    return solve


def compute_calibration_error(confidences: list[float], corrects: list[float], beta: int = 100) -> float:
    """Official HLE RMS calibration error (bins of `beta` items sorted by confidence).

    Returns NaN when fewer than 2 * beta samples are available (where the official formula
    degenerates). Values are in [0, 1].
    """
    n = len(confidences)
    if n < 2 * beta:
        return float("nan")
    order = sorted(range(n), key=lambda i: confidences[i])
    conf = [confidences[i] for i in order]
    corr = [corrects[i] for i in order]
    bins = [[i * beta, (i + 1) * beta] for i in range(n // beta)]
    bins[-1] = [bins[-1][0], n]
    cerr = 0.0
    for lo, hi in bins[:-1]:
        k = hi - lo
        diff = abs(sum(conf[lo:hi]) / k - sum(corr[lo:hi]) / k)
        cerr += (k / n) * (diff**2)
    return math.sqrt(cerr)


@metric(scores="unreduced")
def calibration_error() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        confs: list[float] = []
        corrs: list[float] = []
        for s in scores:
            meta = s.score.metadata or {}
            if not meta.get("grade_parsed", True):
                continue
            conf = meta.get("confidence")
            if conf is None:
                continue
            confs.append(float(conf) / 100.0)
            corrs.append(1.0 if s.score.value == CORRECT else 0.0)
        return compute_calibration_error(confs, corrs)

    return compute


def _partition_accuracy(partition_name: str) -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        subset = [
            s
            for s in scores
            if (s.score.metadata or {}).get("partition") == partition_name
            and (s.score.metadata or {}).get("grade_parsed", True)
        ]
        if not subset:
            return float("nan")
        return sum(1.0 for s in subset if s.score.value == CORRECT) / len(subset)

    return compute


@metric(scores="unreduced")
def reasoning_accuracy() -> Metric:
    return _partition_accuracy("reasoning")


@metric(scores="unreduced")
def knowledge_accuracy() -> Metric:
    return _partition_accuracy("knowledge")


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
        accuracy(),
        stderr(),
        reasoning_accuracy(),
        knowledge_accuracy(),
        calibration_error(),
        unparsed_grade_rate(),
    ]
)
def hle_diamond_scorer(
    model_role: str = "grader",
    judge_temperature: float = 0.0,
    judge_max_tokens: int = 16384,
    judge_max_retries: int = 3,
    use_response_schema: bool = False,
) -> Scorer:
    schema = _response_schema() if use_response_schema else None

    async def score(state: TaskState, target: Target) -> Score:
        partition = state.metadata.get("partition")
        cleaned = strip_reasoning(state.output.completion)
        if not cleaned:
            return Score(
                value=INCORRECT,
                answer="",
                explanation="Empty answer (or unclosed reasoning): scored INCORRECT without judge call.",
                metadata={
                    "grade_parsed": True,
                    "grade_source": "rule_empty",
                    "confidence": 100,
                    "partition": partition,
                },
            )

        grader = get_model(role=model_role, required=True)
        question = state.metadata.get("question") or state.input_text
        prompt = JUDGE_PROMPT.format(question=question, correct_answer=target.text, response=cleaned)
        if not use_response_schema:
            prompt = prompt + _JSON_INSTRUCTION
        config = GenerateConfig(
            temperature=judge_temperature,
            max_tokens=judge_max_tokens,
            response_schema=schema,
        )
        last_completion = ""
        last_error = ""
        for attempt in range(1, max(1, int(judge_max_retries)) + 1):
            result = await grader.generate([ChatMessageUser(content=prompt)], config=config)
            last_completion = result.completion
            try:
                parsed = parse_judgment(last_completion)
            except (ValueError, json.JSONDecodeError) as exc:
                last_error = str(exc)
                continue
            return Score(
                value=CORRECT if parsed["correct"] == "yes" else INCORRECT,
                answer=parsed["extracted_final_answer"],
                explanation=parsed["reasoning"],
                metadata={
                    "grade_parsed": True,
                    "grade_source": "judge",
                    "confidence": parsed["confidence"],
                    "partition": partition,
                    "judge_attempts": attempt,
                },
            )

        return Score(
            value=INCORRECT,
            answer=cleaned,
            explanation=f"Unparseable judge output after {judge_max_retries} attempt(s) ({last_error}): {last_completion}",
            metadata={
                "grade_parsed": False,
                "grade_source": "unparsed",
                "confidence": None,
                "partition": partition,
                "judge_attempts": max(1, int(judge_max_retries)),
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
def hle_diamond(
    dataset: str = "cais/hle-diamond",
    revision: str | None = None,
    task_set: str = "text-only-v1",
    include_images: bool | str = False,
    system_policy: str = "by_type",
    system_role: str = "system",
    model_role: str = "grader",
    judge_temperature: float = 0.0,
    judge_max_tokens: int = 16384,
    judge_max_retries: int = 3,
    use_response_schema: bool | str = False,
    epochs: int = 1,
    parquet_path: str | None = None,
) -> Task:
    return Task(
        dataset=_build_dataset(
            dataset=dataset,
            revision=revision,
            task_set=task_set,
            include_images=_as_bool(include_images),
            parquet_path=parquet_path,
        ),
        solver=[hle_system_prompt(system_policy=system_policy, system_role=system_role), generate()],
        scorer=hle_diamond_scorer(
            model_role=model_role,
            judge_temperature=judge_temperature,
            judge_max_tokens=judge_max_tokens,
            judge_max_retries=judge_max_retries,
            use_response_schema=_as_bool(use_response_schema),
        ),
        epochs=int(epochs),
    )
