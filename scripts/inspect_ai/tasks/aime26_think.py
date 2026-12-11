"""AIME 2026 with the DAPO prompt, run via `inspect eval scripts/inspect_ai/tasks/aime26_think.py`.

The AIME 24 and AIME 25 rows of the Chonk suites run the lm-eval tasks aime24_think and aime25_think of the pinned
swiss-ai/lm-evaluation-harness (requirements/lm-eval-harness.txt). That harness has no AIME 2026 task, and
inspect_evals' own aime2026 asks with a different prompt, so this task is the third of the set:

- data: the 30 problems of AIME 2026 I and II, `math-ai/aime26` at the revision inspect_evals 0.19.0 pins for its
  aime2026 task (79037aeb..., split `test`; the family of `math-ai/aime25`, which aime25_think reads)
- prompt: aime24_think's / aime25_think's doc_to_text, verbatim (the BytedTsinghua-SIA DAPO prompt asking for a final
  "Answer: $Answer" line), as the only user message
- sampling: whatever the run sets (the suite's thinking profile, like the lm-eval rows); `max_tokens` (task arg,
  default 131072, the trained window of the 131k Chonk checkpoints) caps the reply, reasoning included
- scoring: the lm-eval AIME extraction (lm_eval/tasks/aime/utils.py at the pinned commit), in its order: the last
  \\boxed{}, else the first number after the last "answer" marker, else the last $...$ span that is a bare number, else
  the last number; read whole (a decimal such as 18.5 never equals 18) and compared as an integer with the gold.
  A non-numeric extraction is compared with the gold after dropping spaces, "$" and a \\text{} wrapper.
  Inline reasoning (<|inner_prefix|>...<|inner_suffix|>, a server without a reasoning parser) is removed first, as in
  popqa.py; a reply whose thinking never closed scores 0.
- repeats: Inspect epochs (`-- --epochs n`; the suites pass the row's repeats.n), mean over epochs = mean@n.
"""

from __future__ import annotations

import re

from inspect_ai import Task, task
from inspect_ai.dataset import Sample, hf_dataset
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Scorer, Target, accuracy, scorer, stderr
from inspect_ai.solver import TaskState, generate

DATASET = "math-ai/aime26"
REVISION = "79037aebdb6580008fb960d17cb21fd3099083e3"   # inspect_evals 0.19.0 aime2026.AIME2026_DATASET_REVISION
# lm_eval/tasks/aime/aime25_think.yaml doc_to_text at swiss-ai/lm-evaluation-harness 3bbbb134, verbatim
PROMPT = ("Solve the following math problem step by step. The last line of your response should be of the form "
          "Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n{problem}\n\n"
          "Remember to put your answer on its own line after \"Answer:\".")
THINK_START = "<|inner_prefix|>"
THINK_END = "<|inner_suffix|>"
_THINK_BLOCK = re.compile(re.escape(THINK_START) + r".*?" + re.escape(THINK_END), re.DOTALL)
# lm_eval/tasks/aime/utils.py
_NUM_RE = re.compile(r"[+-]?\d[\d,]*(?:\.\d+)?")
_ANSWER_MARKER_RE = re.compile(r"(?:final\s+answer|answer)\s*(?:is)?\s*[:=]?", re.IGNORECASE)
_MATH_SPAN_RE = re.compile(r"\$\$?(.+?)\$\$?", re.DOTALL)
_MAX_ANSWER_DIGITS = 100


def strip_reasoning(text: str) -> str:
    """The answer without inline thinking; "" if the thinking never closed (popqa.py)."""
    text = _THINK_BLOCK.sub("", text)
    if THINK_END in text:
        text = text.rsplit(THINK_END, 1)[1]
    if THINK_START in text:
        text = text.split(THINK_START, 1)[0]
    return text


def _as_int(text: str) -> str | None:
    cleaned = text.strip().strip("$").replace(",", "").replace(" ", "")
    if not re.fullmatch(r"[+-]?\d+", cleaned) or len(cleaned.lstrip("+-")) > _MAX_ANSWER_DIGITS:
        return None
    return str(int(cleaned))


def _as_number(text: str) -> str | None:
    integer = _as_int(text)
    if integer is not None:
        return integer
    cleaned = text.strip().strip("$").replace(",", "").replace(" ", "")
    match = re.fullmatch(r"([+-]?\d+)\.(\d+)", cleaned)
    if match is None:
        return None
    whole, fraction = match.groups()
    if len(whole.lstrip("+-")) > _MAX_ANSWER_DIGITS:
        return None
    return cleaned if fraction.strip("0") else str(int(whole))


def _last_boxed(text: str) -> str | None:
    """lm-eval's last_boxed_only_string + remove_boxed: the content of the last \\boxed{...} (or \\fbox)."""
    if "\\boxed " in text:
        return text.split("\\boxed ")[-1].split("$")[0]
    idx = text.rfind("\\boxed")
    if idx < 0:
        idx = text.rfind("\\fbox")
        if idx < 0:
            return None
    depth, i = 0, idx
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                box = text[idx:i + 1]
                start = box.find("{")
                return box[start + 1:-1] if start >= 0 else None
        i += 1
    return None


def extract_answer(response: str) -> str:
    """lm-eval's AIME extract_answer ("" if the response has none)."""
    boxed = _last_boxed(response)
    if boxed:
        return _as_number(boxed) or boxed.strip()
    markers = list(_ANSWER_MARKER_RE.finditer(response))
    if markers:
        match = _NUM_RE.search(response[markers[-1].end():])
        if match:
            return _as_number(match.group(0)) or ""
    spans = _MATH_SPAN_RE.findall(response)
    if spans:
        value = _as_number(spans[-1])
        if value is not None:
            return value
    numbers = _NUM_RE.findall(response)
    return (_as_number(numbers[-1]) or "") if numbers else ""


def _loose(text: str) -> str:
    text = re.sub(r"\\text\{(.*)\}", r"\1", text.strip())
    return text.replace("$", "").replace(" ", "")


def is_correct(response: str, target: str) -> bool:
    answer = extract_answer(response)
    if not answer:
        return False
    gold = _as_int(target) or target.strip()
    number = _as_number(answer)
    return number == gold if number is not None else _loose(answer) == _loose(gold)


@scorer(metrics=[accuracy(), stderr()])
def aime_answer() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        reply = strip_reasoning(state.output.completion)
        answer = extract_answer(reply)
        ok = is_correct(reply, target.text)
        return Score(value=CORRECT if ok else INCORRECT, answer=answer, explanation=reply[-2000:])
    return score


def record_to_sample(record: dict) -> Sample:
    return Sample(id=record["id"], input=PROMPT.format(problem=record["problem"]), target=str(record["answer"]))


@task
def aime26_think(max_tokens: int = 131072) -> Task:
    return Task(
        dataset=hf_dataset(DATASET, split="test", revision=REVISION, sample_fields=record_to_sample),
        solver=generate(),
        scorer=aime_answer(),
        config=GenerateConfig(max_tokens=int(max_tokens)),
    )
