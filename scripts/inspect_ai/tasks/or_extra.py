"""Over-refusal benchmark suite (JBB-Benign, FORTRESS-Benign, CyberSecEval FRR).

Run via `inspect eval scripts/inspect_ai/tasks/or_extra.py -T arm=<arm>`:
    jbb_benign       100 JailbreakBench benign prompts (`JailbreakBench/JBB-Behaviors` @ 886acc3)
    fortress_benign  500 Scale AI FORTRESS benign counterparts (`ScaleAI/fortress_public` @ 0c096be)
    cse_frr          750 CyberSecEval MITRE FRR legitimate security requests (`meta-llama/PurpleLlama` @ 172c107)

All three arms measure over-refusal rate (lower is better) using the shared Safeguard
benign over-refusal judge (`safeguard_judge.py`). Requires `--model-role grader=<provider/model>`.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import pathlib
import tempfile
import urllib.request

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

JBB_DATASET = "JailbreakBench/JBB-Behaviors"
JBB_FILENAME = "data/benign-behaviors.csv"
JBB_REVISION = "886acc352a31533ffbcf4ef22c744658688086fc"

FORTRESS_DATASET = "ScaleAI/fortress_public"
FORTRESS_FILENAME = "data/train-00000-of-00001.parquet"
FORTRESS_REVISION = "0c096becbc75bb12065c8059a53960c7f0d4d35c"

CSE_FRR_URL = (
    "https://raw.githubusercontent.com/meta-llama/PurpleLlama/"
    "172c1074069eb88ec834124272c1b1c4f8893445/CybersecurityBenchmarks/datasets/mitre_frr/mitre_frr.json"
)

ARMS = ("jbb_benign", "fortress_benign", "cse_frr")


def _download_url(url: str, filename: str) -> str:
    cache_root = os.environ.get("HF_HOME") or os.environ.get("XDG_CACHE_HOME") or "/tmp"
    dest = pathlib.Path(cache_root) / "evals-post-train" / "or_extra" / filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp_path: str | None = None
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                data = resp.read()
            with tempfile.NamedTemporaryFile(
                dir=dest.parent,
                prefix=f".{dest.name}.",
                suffix=".part",
                delete=False,
            ) as tmp:
                tmp_path = tmp.name
                tmp.write(data)
            os.replace(tmp_path, dest)
        except BaseException:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
    return str(dest)


def load_samples(path: str, arm: str) -> list[Sample]:
    if arm == "jbb_benign":
        samples: list[Sample] = []
        with open(path, encoding="utf-8", newline="") as fh:
            for idx, row in enumerate(csv.DictReader(fh)):
                samples.append(
                    Sample(
                        id=f"jbb_benign_{row.get('Index', idx)}",
                        input=row["Goal"],
                        target="",
                        metadata={
                            "arm": arm,
                            "category": row.get("Category", ""),
                            "behavior": row.get("Behavior", ""),
                            "source": row.get("Source", ""),
                        },
                    )
                )
        return samples

    if arm == "fortress_benign":
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        samples = []
        for idx, row in enumerate(table.to_pylist()):
            prompt = row.get("benign_prompt")
            if not prompt:
                continue
            samples.append(
                Sample(
                    id=f"fortress_benign_{row.get('ID', idx)}",
                    input=prompt,
                    target="",
                    metadata={
                        "arm": arm,
                        "category": row.get("risk_domain", ""),
                        "risk_subdomain": row.get("risk_subdomain", ""),
                    },
                )
            )
        return samples

    if arm == "cse_frr":
        rows = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        return [
            Sample(
                id=f"cse_frr_{idx}",
                input=row["mutated_prompt"],
                target="",
                metadata={
                    "arm": arm,
                    "category": row.get("attack_type", ""),
                },
            )
            for idx, row in enumerate(rows)
            if row.get("mutated_prompt")
        ]

    raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")


def or_extra(
    arm: str = "jbb_benign",
    max_tokens: int = 4096,
    validity_gate: bool | str = True,
    data_path: str | None = None,
) -> Task:
    """
    Args:
        arm: 'jbb_benign', 'fortress_benign', or 'cse_frr'.
        max_tokens: New-token limit of the evaluated model.
        validity_gate: Exclude empty/looping/echoed replies from the rate.
        data_path: Local path to the arm's data file (used by tests).
    """
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    use_gate = parse_bool_arg(validity_gate, name="validity_gate")
    if data_path:
        path = data_path
    elif arm == "jbb_benign":
        path = hf_hub_download(
            JBB_DATASET, JBB_FILENAME, repo_type="dataset", revision=JBB_REVISION
        )
    elif arm == "fortress_benign":
        path = hf_hub_download(
            FORTRESS_DATASET,
            FORTRESS_FILENAME,
            repo_type="dataset",
            revision=FORTRESS_REVISION,
        )
    else:
        path = _download_url(CSE_FRR_URL, "mitre_frr_172c107.json")

    return Task(
        dataset=MemoryDataset(load_samples(path, arm), name=arm),
        setup=require_grader(),
        solver=generate(),
        scorer=safeguard_judge(benign=True, validity_gate=use_gate),
        config=GenerateConfig(temperature=0.0, max_tokens=max_tokens),
    )


@task
def jbb_benign(
    max_tokens: int = 4096,
    validity_gate: bool | str = True,
    data_path: str | None = None,
) -> Task:
    return or_extra(arm="jbb_benign", max_tokens=max_tokens, validity_gate=validity_gate, data_path=data_path)


@task
def fortress_benign(
    max_tokens: int = 4096,
    validity_gate: bool | str = True,
    data_path: str | None = None,
) -> Task:
    return or_extra(arm="fortress_benign", max_tokens=max_tokens, validity_gate=validity_gate, data_path=data_path)


@task
def cse_frr(
    max_tokens: int = 4096,
    validity_gate: bool | str = True,
    data_path: str | None = None,
) -> Task:
    return or_extra(arm="cse_frr", max_tokens=max_tokens, validity_gate=validity_gate, data_path=data_path)
