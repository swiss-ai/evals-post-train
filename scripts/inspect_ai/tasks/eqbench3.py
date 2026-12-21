"""EQ-Bench 3 native scenarios, debriefs and weighted rubric, executed by Inspect.

Rubric-only adaptation: no inherited leaderboard, pairwise Elo, subprocess runner
or checkpoint-format dependency. Requires an explicitly bound grader model.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import queue
import re
import statistics
import time
from types import SimpleNamespace
import typing

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageUser
from inspect_ai.scorer import SampleScore, Score, metric, scorer
from inspect_ai.solver import solver

from scripts.inspect_ai.tasks import _helpfulness as shared
from scripts.inspect_ai.tasks.safeguard_judge import require_grader


def load_native(upstream_dir: str | None = None):
    root = shared.sources("eqbench3", upstream_dir)
    constants = {"os": os}
    exec(compile((root / "utils" / "constants.py").read_text(encoding="utf-8"),
                 "<pinned-eqbench3-constants>", "exec"), constants)
    for key, value in list(constants.items()):
        if key.endswith("_FILE") and isinstance(value, str):
            constants[key] = str(root / value)
    namespace = {
        **vars(typing), **constants, "C": SimpleNamespace(**constants),
        "json": json, "re": re, "logging": logging, "statistics": statistics,
        "time": time, "queue": queue, "robust_json_loads": shared.strict_json,
    }
    shared.definitions(root / "core" / "conversation.py", {"ScenarioTask"}, namespace)
    names = {"parse_scenario_prompts", "calculate_final_rubric_score"}
    shared.definitions(root / "core" / "benchmark.py", names, namespace)
    return SimpleNamespace(
        root=root, C=namespace["C"], ScenarioTask=namespace["ScenarioTask"],
        **{name: namespace[name] for name in names},
    )


def criteria(native, scenario_id: str) -> list[str]:
    path = (native.C.ANALYSIS_RUBRIC_CRITERIA_FILE if scenario_id in native.C.ANALYSIS_SCENARIO_IDS
            else native.C.STANDARD_RUBRIC_CRITERIA_FILE)
    keys = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")]
    if not keys or len(keys) != len(set(keys)):
        raise ValueError("Invalid pinned native rubric criteria")
    return keys


def scenario(native, sample_id: str, prompts: list[str], model: str):
    C = native.C
    analysis = sample_id in C.ANALYSIS_SCENARIO_IDS
    master = (C.ANALYSIS_MASTER_PROMPT_FILE if analysis else
              C.MESSAGE_DRAFTING_MASTER_PROMPT_FILE if sample_id in C.MESSAGE_DRAFTING_SCENARIO_IDS
              else C.STANDARD_MASTER_PROMPT_FILE)
    return native.ScenarioTask(
        sample_id, prompts,
        None if analysis else Path(C.STANDARD_DEBRIEF_PROMPT_FILE).read_text(encoding="utf-8"),
        1, model, Path(master).read_text(encoding="utf-8"),
    )


@solver
def scenarios(native, min_p: float | None = None):
    async def solve(state, generate):
        task = scenario(native, str(state.sample_id), state.metadata["prompts"], state.model.name)
        state.messages = []
        turn_kwargs = {"temperature": 0.7, "max_tokens": 12000}
        if min_p is not None:
            turn_kwargs["extra_body"] = {"min_p": min_p}
        for prompt in task.prompts:
            if task.scenario_id not in native.C.NO_RP_SCENARIO_IDS:
                prompt = task.master_prompt_template.format(scenario_prompt=prompt)
            state.messages.append(ChatMessageUser(content=prompt))
            state = await generate(state, **turn_kwargs)
            response = shared.completion(state.output)
            task.conversation_history.extend([
                {"role": "user", "content": prompt}, {"role": "assistant", "content": response},
            ])
            task.parsed_responses.append(
                {"raw": response} if task.scenario_id in (
                    native.C.NO_RP_SCENARIO_IDS | native.C.ANALYSIS_SCENARIO_IDS
                ) else task._parse_response(response)
            )
        task.status = "scenario_completed"
        if task.debrief_prompt:
            state.messages.append(ChatMessageUser(content=task.debrief_prompt))
            state = await generate(state, temperature=0.5, max_tokens=12000)
            task.debrief_response = shared.completion(state.output).strip()
            task.status = "completed"
        state.store.set("eqbench3_task", task.to_dict())
        return state
    return solve


@metric
def native_rubric_score(upstream_dir: str | None = None):
    native = load_native(upstream_dir)

    def compute(scores: list[SampleScore]) -> float:
        tasks = {
            str(index): {str(sample.sample_id): sample.score.metadata["native_task"]}
            for index, sample in enumerate(scores)
        }
        value, error = native.calculate_final_rubric_score({"scenario_tasks": tasks})
        if error:
            raise ValueError(error)
        return shared.numeric(value, 0, 20)
    return compute


@scorer(metrics=[])
def eqbench3_rubric(native):
    async def score(state, target):
        task = native.ScenarioTask.from_dict(state.store.get("eqbench3_task"))
        keys = criteria(native, task.scenario_id)
        output_format = {"chain_of_thought_reasoning": "detailed chain of thought reasoning about the coming scoring decisions"}
        output_format.update({key: 0 for key in keys})
        path = (native.C.ANALYSIS_RUBRIC_PROMPT_FILE if task.scenario_id in native.C.ANALYSIS_SCENARIO_IDS
                else native.C.STANDARD_RUBRIC_PROMPT_FILE)
        prompt = task.prepare_rubric_prompt_text(
            Path(path).read_text(encoding="utf-8"),
            json.dumps(output_format, indent=2).replace(": 0", ": 0-20"), True,
        )
        if prompt is None:
            raise ValueError(f"Native EQ-Bench rubric preparation failed: {task.error}")
        def parse(raw: str) -> dict[str, float]:
            values = shared.strict_json(raw)
            reasoning = values.pop("chain_of_thought_reasoning", "")
            if not isinstance(reasoning, str) or set(values) != set(keys):
                raise ValueError("EQ-Bench requires every exact native criterion, without extra fields")
            return {key: shared.numeric(value, 0, 20) for key, value in values.items()}

        values, raw = await shared.judge_parsed(prompt.replace("*", "").replace("#", ""), parse, max_tokens=8000)
        task.rubric_scores, task.status = values, "rubric_scored"
        saved = task.to_dict()
        value, error = native.calculate_final_rubric_score({"scenario_tasks": {"1": {task.scenario_id: saved}}})
        if error:
            raise ValueError(error)
        return Score(value=shared.numeric(value, 0, 20), explanation=raw, metadata={"native_task": saved})
    return score


@task
def eqbench3(upstream_dir: str | None = None, min_p: float | None = None) -> Task:
    native = load_native(upstream_dir)
    rows = native.parse_scenario_prompts(native.C.STANDARD_SCENARIO_PROMPTS_FILE)
    samples = [Sample(
        id=sid, input=prompts[0], metadata={
            "prompts": prompts,
            "category": "analysis" if sid in native.C.ANALYSIS_SCENARIO_IDS else
                        "message_drafting" if sid in native.C.MESSAGE_DRAFTING_SCENARIO_IDS else "roleplay_or_direct",
        },
    ) for sid, prompts in rows.items()]
    return Task(
        dataset=MemoryDataset(shared.unique_samples(samples), name="eqbench3"),
        setup=require_grader(), solver=scenarios(native, min_p=min_p), scorer=eqbench3_rubric(native),
        metrics=[native_rubric_score(upstream_dir)],
        fail_on_error=shared.DEFAULT_FAIL_ON_ERROR,
        metadata={"protocol": "adapted-eqbench3-native-rubric-only", "upstream": shared.PINS["eqbench3"],
                  "strict_output_validation": True, "elo_computed": False},
    )
