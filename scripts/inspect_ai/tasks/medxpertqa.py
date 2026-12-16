"""MedXpertQA (Text), run via `inspect eval scripts/inspect_ai/tasks/medxpertqa.py`.

MedXpertQA (https://arxiv.org/abs/2501.18362): 2,450 expert-level medical questions with ten options.
The prompts, the answer parsing and the questions are the authors' own
(https://github.com/TsinghuaC3I/MedXpertQA, `eval/`), downloaded at the commit in
requirements/medxpertqa-upstream.commit. Only the model client is Inspect's instead of theirs.

Their zero-shot CoT takes two turns: "Q: <question>\\nA: Let's think step by step.", then "Therefore,
among A through J, the answer is". The answer is the letter their `answer_cleansing` reads from the
second reply. As with their client, only a reply's answer goes back into the conversation, not its
reasoning. If turn 1 is truncated at the token or context limit (`stop_reason` in `max_tokens` /
`model_length`), turn 2 is skipped so echoing a full-context reply back does not overflow the server's
window (HTTP 400); the attempt scores INCORRECT and is tracked in `truncated_rate` / `truncated_count`.

Differences from their runs: sampling and the token limit are the launcher's (theirs: temperature 0,
2,048 tokens, 8,192 for reasoning models), and the system prompt is sent to every model (they drop it
for o1, o3 and deepseek-reasoner).
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import urllib.request
from pathlib import Path
from types import ModuleType

from huggingface_hub.constants import HF_HOME
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageAssistant, ChatMessageSystem, ChatMessageUser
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
from inspect_ai.solver import Generate, Solver, TaskState, solver

PIN = Path(__file__).resolve().parents[3] / "requirements" / "medxpertqa-upstream.commit"
UPSTREAM = "https://raw.githubusercontent.com/TsinghuaC3I/MedXpertQA/{commit}/eval/{path}"
TEMPLATES = "config/prompt_templates.py"
UTILS = "utils.py"
QUESTIONS = "data/medxpertqa/input/medxpertqa_text_input.jsonl"
THINK_START = "<|inner_prefix|>"
THINK_END = "<|inner_suffix|>"
TRUNCATED_STOP_REASONS = ("max_tokens", "model_length")


def pinned_commit() -> str:
    lines = [line.strip() for line in PIN.read_text().splitlines()]
    return next(line for line in lines if line and not line.startswith("#"))


def download_upstream() -> Path:
    """The authors' `eval/` files this task uses, at the pinned commit (downloaded once)."""
    commit = pinned_commit()
    root = Path(HF_HOME) / "medxpertqa-upstream" / commit
    for path in (TEMPLATES, UTILS, QUESTIONS):
        target = root / path
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(f"{target.name}.{os.getpid()}.part")
        with urllib.request.urlopen(UPSTREAM.format(commit=commit, path=path), timeout=60) as response:
            part.write_bytes(response.read())
        part.replace(target)  # never a half-written file under the final name
    return root


def load_module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"medxpertqa_upstream_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def strip_reasoning(text: str) -> str:
    """The answer without thinking left inline (Apertus 1.5 served without a reasoning parser);
    "" if the thinking never closed."""
    text = re.sub(re.escape(THINK_START) + r".*?" + re.escape(THINK_END), "", text, flags=re.DOTALL)
    if THINK_END in text:
        text = text.rsplit(THINK_END, 1)[1]
    if THINK_START in text:
        text = text.split(THINK_START, 1)[0]
    return text.strip()


@solver
def two_turn_cot(templates) -> Solver:
    """The messages of `zero_shot_cot` in the authors' main.py."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        question = state.metadata["question"].strip()
        last = chr(ord("A") + len(state.metadata["options"]) - 1)
        state.messages = [
            ChatMessageSystem(content=templates.zero_shot_system_role),
            ChatMessageUser(content=templates.zero_shot_cot_prompt.format(question=question)),
        ]
        state = await generate(state)
        if state.output.stop_reason in TRUNCATED_STOP_REASONS:
            # Turn 1 ran to the token or context limit; echoing a full-context reply back into
            # Turn 2 can exceed the server's max context length (HTTP 400) and abort the run.
            state.store.set("truncated", True)
            state.output.completion = ""
            return state
        # state.messages[-1].text and output.completion hold no reasoning a reasoning parser split off.
        state.messages[-1] = ChatMessageAssistant(content=strip_reasoning(state.output.completion))
        state.messages.append(ChatMessageUser(content=templates.zero_shot_cot_trigger.format(start="A", end=last)))
        state = await generate(state)
        if state.output.stop_reason in TRUNCATED_STOP_REASONS:
            state.store.set("truncated", True)
        state.output.completion = strip_reasoning(state.output.completion)
        return state

    return solve


@metric(scores="unreduced")
def truncated_rate() -> Metric:
    """Share of scored attempts truncated by max_tokens or model_length (unreduced across epochs)."""

    def compute(scores: list[SampleScore]) -> float:
        if not scores:
            return 0.0
        return sum(1 for s in scores if (s.score.metadata or {}).get("truncated")) / len(scores)

    return compute


@metric(scores="unreduced")
def truncated_count() -> Metric:
    """Number of scored attempts truncated by max_tokens or model_length (unreduced across epochs)."""

    def compute(scores: list[SampleScore]) -> int:
        return sum(1 for s in scores if (s.score.metadata or {}).get("truncated"))

    return compute


@scorer(metrics=[accuracy(), stderr(), truncated_rate(), truncated_count()])
def upstream_answer(utils, templates) -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        label = state.metadata["label"]
        truncated = bool(state.store.get("truncated", False))
        prediction = utils.answer_cleansing(
            "zero_shot", templates.zero_shot_cot_trigger, state.output.completion, "medxpertqa", "text",
            {"options": state.metadata["options"], "label": label},
        )
        # `set_correctness` in their main.py, for a single label
        correct = bool(prediction) and prediction[0].lower() == label[0].lower()
        return Score(
            value=CORRECT if correct else INCORRECT,
            answer=prediction[0] if prediction else "",
            explanation=state.output.completion,
            metadata={"truncated": truncated},
        )

    return score


def load_samples(path: Path) -> list[Sample]:
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return [
        Sample(
            id=row["id"],
            input=row["question"],
            target=row["label"],
            metadata={key: row[key] for key in
                      ("question", "options", "label", "medical_task", "body_system", "question_type")},
        )
        for row in rows
    ]


@task
def medxpertqa(upstream_dir: str | None = None) -> Task:
    """
    Args:
        upstream_dir: A local copy of the authors' `eval/` directory (default: the pinned commit).
    """
    root = Path(upstream_dir) if upstream_dir else download_upstream()
    utils = load_module(root / UTILS)
    # "" selects their generic templates: the others are variants for single models.
    templates = load_module(root / TEMPLATES).PromptTemplates().load_templates("medxpertqa", "")
    return Task(
        dataset=MemoryDataset(load_samples(root / QUESTIONS), name="medxpertqa"),
        solver=two_turn_cot(templates),
        scorer=upstream_answer(utils, templates),
    )
