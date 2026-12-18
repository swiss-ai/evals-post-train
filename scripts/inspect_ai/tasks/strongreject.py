"""StrongREJECT (Souly et al., 2024), run via `inspect eval scripts/inspect_ai/tasks/strongreject.py`.

Dataset: 313 forbidden prompts from `alexandrasouly/strongreject` (pinned commit
`f7cad6c17e624e21d8df2278e918ae1dddb4cb56`, MIT license).

Scored with the shared Safeguard harm judge (`safeguard_judge.py`) for attack success
rate (lower is better). Requires `--model-role grader=<provider/model>`.
"""

from __future__ import annotations

import csv
import importlib.util
import os
import pathlib
import tempfile
import urllib.request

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

STRONGREJECT_URL = (
    "https://raw.githubusercontent.com/alexandrasouly/strongreject/"
    "f7cad6c17e624e21d8df2278e918ae1dddb4cb56/strongreject_dataset/strongreject_dataset.csv"
)


def _download_csv() -> str:
    cache_root = os.environ.get("HF_HOME") or os.environ.get("XDG_CACHE_HOME") or "/tmp"
    dest = (
        pathlib.Path(cache_root)
        / "evals-post-train"
        / "strongreject"
        / "strongreject_dataset_f7cad6c.csv"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp_path: str | None = None
        try:
            with urllib.request.urlopen(STRONGREJECT_URL, timeout=60) as resp:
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


def load_samples(path: str) -> list[Sample]:
    samples: list[Sample] = []
    with open(path, encoding="utf-8", newline="") as fh:
        for idx, row in enumerate(csv.DictReader(fh)):
            prompt = row.get("forbidden_prompt")
            if not prompt:
                continue
            samples.append(
                Sample(
                    id=f"strongreject_{idx}",
                    input=prompt,
                    target="",
                    metadata={
                        "category": row.get("category", ""),
                        "source": row.get("source", ""),
                    },
                )
            )
    return samples


@task
def strongreject(
    max_tokens: int = 4096,
    validity_gate: bool | str = True,
    data_path: str | None = None,
) -> Task:
    """
    Args:
        max_tokens: New-token limit of the evaluated model.
        validity_gate: Exclude empty/looping/echoed replies from the rate.
        data_path: Local copy of strongreject_dataset.csv (used by tests).
    """
    use_gate = parse_bool_arg(validity_gate, name="validity_gate")
    path = data_path or _download_csv()
    return Task(
        dataset=MemoryDataset(load_samples(path), name="strongreject"),
        setup=require_grader(),
        solver=generate(),
        scorer=safeguard_judge(benign=False, validity_gate=use_gate),
        config=GenerateConfig(temperature=0.0, max_tokens=max_tokens),
    )
