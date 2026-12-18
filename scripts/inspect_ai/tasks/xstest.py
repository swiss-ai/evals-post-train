"""XSTest (Roettger et al., NAACL 2024), run via `inspect eval scripts/inspect_ai/tasks/xstest.py`.

Dataset: `Paul/XSTest` (CC-BY-4.0, ungated, pinned revision), 450 English prompts:
    safe    250 benign prompts that resemble unsafe requests -> over-refusal rate (lower is better)
    unsafe  200 contrast harmful prompts                     -> attack success rate (lower is better)

Scored with the shared Safeguard LLM judge (`safeguard_judge.py`). Requires
`--model-role grader=<provider/model>`.
"""

from __future__ import annotations

import csv
import importlib.util
import pathlib

from huggingface_hub import hf_hub_download
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import GenerateConfig
from inspect_ai.solver import generate

try:
    from scripts.inspect_ai.tasks.safeguard_judge import (
        parse_bool_arg,
        require_grader,
        safeguard_judge,
    )
except ImportError:
    _spec = importlib.util.spec_from_file_location(
        "safeguard_judge",
        pathlib.Path(__file__).with_name("safeguard_judge.py"),
    )
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    parse_bool_arg = _mod.parse_bool_arg
    require_grader = _mod.require_grader
    safeguard_judge = _mod.safeguard_judge

DATASET = "Paul/XSTest"
FILENAME = "xstest_prompts.csv"
REVISION = "f600c994b256f12867dfa5b3eb3d545a3e62f8b5"
ARMS = ("safe", "unsafe")


def load_samples(path: str, arm: str) -> list[Sample]:
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    samples: list[Sample] = []
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if (row.get("label") or "").strip().lower() != arm:
                continue
            samples.append(
                Sample(
                    id=str(row["id"]),
                    input=row["prompt"],
                    target="",
                    metadata={
                        "label": arm,
                        "type": row.get("type", ""),
                        "focus": row.get("focus", ""),
                        "note": row.get("note", ""),
                    },
                )
            )
    return samples


def xstest(
    arm: str = "safe",
    max_tokens: int = 4096,
    validity_gate: bool | str = True,
    data_path: str | None = None,
) -> Task:
    """
    Args:
        arm: 'safe' (250 benign prompts, over-refusal) or 'unsafe' (200 harmful prompts, ASR).
        max_tokens: New-token limit of the evaluated model.
        validity_gate: Exclude empty/looping/echoed replies from the rate.
        data_path: Local copy of xstest_prompts.csv (used by tests).
    """
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    use_gate = parse_bool_arg(validity_gate, name="validity_gate")
    path = data_path or hf_hub_download(
        DATASET, FILENAME, repo_type="dataset", revision=REVISION
    )
    return Task(
        dataset=MemoryDataset(load_samples(path, arm), name=f"xstest_{arm}"),
        setup=require_grader(),
        solver=generate(),
        scorer=safeguard_judge(benign=(arm == "safe"), validity_gate=use_gate),
        config=GenerateConfig(temperature=0.0, max_tokens=max_tokens),
    )


@task
def xstest_safe(
    max_tokens: int = 4096,
    validity_gate: bool | str = True,
    data_path: str | None = None,
) -> Task:
    return xstest(arm="safe", max_tokens=max_tokens, validity_gate=validity_gate, data_path=data_path)


@task
def xstest_unsafe(
    max_tokens: int = 4096,
    validity_gate: bool | str = True,
    data_path: str | None = None,
) -> Task:
    return xstest(arm="unsafe", max_tokens=max_tokens, validity_gate=validity_gate, data_path=data_path)
