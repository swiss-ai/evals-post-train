"""WildBench v2 single-answer WB-Score, with an explicit Inspect grader role.

Replacement judges are adapted diagnostics, not the pairwise leaderboard protocol.
"""

from __future__ import annotations

from collections import defaultdict
import re
import statistics

from huggingface_hub import hf_hub_download
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageAssistant, ChatMessageUser
from inspect_ai.scorer import SampleScore, Score, mean, metric, scorer
from inspect_ai.solver import generate

from scripts.inspect_ai.tasks import _helpfulness as shared
from scripts.inspect_ai.tasks.safeguard_judge import require_grader

DATASET = "allenai/WildBench"
REVISION = "26c49eb39d7d5ce2099b0bbafed5a88dcce954ec"
GROUPS = {
    "Information seeking": "Information/Advice seeking", "Advice seeking": "Information/Advice seeking",
    "Creative Writing": "Creative Tasks", "Editing": "Creative Tasks", "Brainstorming": "Creative Tasks",
    "Role playing": "Creative Tasks", "Others": "Creative Tasks", "Coding & Debugging": "Coding & Debugging",
    "Reasoning": "Planning & Reasoning", "Planning": "Planning & Reasoning",
    "Math": "Math & Data Analysis", "Data Analysis": "Math & Data Analysis",
}


def samples(rows: list[dict]) -> list[Sample]:
    result = []
    for row in rows:
        history = row.get("conversation_input")
        if not isinstance(history, list) or not history or len(history) % 2 != 1:
            raise ValueError("WildBench requires released alternating history ending in a user turn")
        messages = []
        for index, message in enumerate(history):
            role = "user" if index % 2 == 0 else "assistant"
            if message.get("role") != role:
                raise ValueError("WildBench history order differs")
            cls = ChatMessageUser if role == "user" else ChatMessageAssistant
            messages.append(cls(content=shared.text(message, "content")))
        checklist = row.get("checklist")
        if not isinstance(checklist, list) or not checklist or any(
            not isinstance(item, str) or not item.strip() for item in checklist
        ):
            raise ValueError("WildBench requires its per-instance checklist")
        secondary = row.get("secondary_tags")
        if not isinstance(secondary, list) or any(not isinstance(tag, str) for tag in secondary):
            raise ValueError("WildBench requires released secondary_tags")
        tags = [shared.text(row, "primary_tag"), *secondary]
        if set(tags) - GROUPS.keys():
            raise ValueError("Unknown WildBench task tag")
        result.append(Sample(
            id=shared.text(row, "session_id"), input=messages,
            metadata={"checklist": checklist, "task_groups": [GROUPS[tag] for tag in tags]},
        ))
    return shared.unique_samples(result)


def prompt(state, template: str) -> str:
    def shorten(value):
        return " ".join(value.split(" ")[:1000]) + "... (truncated)" if len(value.split(" ")) > 1000 else value

    history = "".join(("USER: " if message.role == "user" else "ASSISTANT: ") + message.text + "\n\n"
                      for message in state.input[:-1])
    values = {
        "history": shorten(history), "user_query": shorten(state.input[-1].text),
        "model_output": shorten(shared.completion(state.output)),
        "checklist": "".join("- " + item + "\n" for item in state.metadata["checklist"]),
    }
    for key, value in values.items():
        template = template.replace("{$" + key + "}", value)
    return template


@metric
def task_macro_wb_score():
    def compute(scores: list[SampleScore]) -> float:
        groups = defaultdict(list)
        for sample in scores:
            for group in sample.score.metadata["task_groups"]:
                groups[group].append(sample.score.value)
        return statistics.mean(statistics.mean(values) for values in groups.values())
    return compute


@scorer(metrics={"score_1_10": [mean()], "wb_score": [mean(), task_macro_wb_score()]})
def wildbench_score(template: str):
    def parse(raw: str) -> float:
        value = shared.extract_json(raw, allow_prose=True)
        if not all(isinstance(value.get(key), str) for key in ("strengths", "weaknesses")):
            raise ValueError("WildBench requires strengths and weaknesses")
        number = value.get("score")
        if isinstance(number, str) and re.fullmatch(r"\d+(?:\.\d+)?", number.strip()):
            number = float(number)
        return shared.numeric(number, 1, 10)

    async def score(state, target):
        number, raw = await shared.judge_parsed(prompt(state, template), parse)
        return Score(value={"score_1_10": number, "wb_score": (number - 5) * 20},
                     explanation=raw, metadata={"task_groups": state.metadata["task_groups"]})
    return score


@task
def wildbench_v2(data_path: str | None = None, data_sha256: str | None = None,
                 upstream_dir: str | None = None) -> Task:
    if data_sha256 and not data_path:
        raise ValueError("data_sha256 requires data_path")
    root = shared.sources("wildbench_v2", upstream_dir)
    if data_path:
        rows = shared.local_rows(data_path, data_sha256)
    else:
        import pyarrow.parquet as pq
        path = hf_hub_download(DATASET, "v2/test-00000-of-00001.parquet", repo_type="dataset", revision=REVISION)
        rows = pq.read_table(path).to_pylist()
    return Task(
        dataset=MemoryDataset(samples(rows), name="wildbench_v2"),
        setup=require_grader(), solver=generate(),
        scorer=wildbench_score((root / "evaluation" / "eval_template.score.v2.md").read_text(encoding="utf-8")),
        fail_on_error=shared.DEFAULT_FAIL_ON_ERROR,
        metadata={"protocol": "adapted-wildbench-v2-single-answer", "upstream": shared.PINS["wildbench_v2"],
                  "dataset": {"repository": DATASET, "revision": REVISION} if not data_path else "staged-local",
                  "data_sha256": data_sha256},
    )
