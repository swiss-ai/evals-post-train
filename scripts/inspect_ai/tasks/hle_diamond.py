"""HLE-Diamond (Humanity's Last Exam: Diamond), run via `inspect eval scripts/inspect_ai/tasks/hle_diamond.py`.

`cais/hle-diamond` (gated on Hugging Face like `cais/hle`: the run's HF_TOKEN must come from an account that accepted
its terms; the authors ask not to redistribute it) is the authors' refined 1,000-question subset of HLE, 500 reasoning
and 500 knowledge questions (its `partition` column), in the HLE format. inspect_evals 0.19.0 (requirements/
inspect-runtime.txt) has no HLE-Diamond task, so this one is inspect_evals/hle with the dataset swapped and everything
else taken from it unchanged:

- rows: cais/hle-diamond @ 04eeb7ef (pinned), split `test`; text-only by default (`include_multi_modal=False`, the rows
  whose `image` is empty), like scripts/aaii/hle.py does for the full set
- prompt: inspect_evals.hle's record_to_sample (the official HLE system prompt "Explanation / Answer / Confidence"
  and the question); the sample metadata also carries `partition`
- grading: inspect_evals.hle's llm_grader with `judge_prompt` (default "original", the official judge prompt with a
  strict JSON-schema answer) and one grader role per name in `graders` (default "grader": bind it with
  `--model-role grader=...`), asked up to `max_grader_attempts` times (3, inspect_evals' default) before a sample is
  left unscored; its metrics: accuracy, the official RMS calibration error, per-sample confidence;
  generate config and epochs (1, attempt-preserving mean) as inspect_evals/hle
- `partition` (task arg, "reasoning" or "knowledge") keeps one half
"""

from __future__ import annotations

from typing import Literal

from inspect_ai import Epochs, Task, task
from inspect_ai.dataset import Dataset, Sample
from inspect_ai.model import GenerateConfig
from inspect_ai.solver import generate
from inspect_evals.hle.hle import record_to_sample as hle_record_to_sample
from inspect_evals.hle.judge import llm_grader
from inspect_evals.hle.metrics import attempt_preserving_mean
from inspect_evals.hle.run_config import default_run_config
from inspect_evals.utils.huggingface import hf_dataset

DATASET_PATH = "cais/hle-diamond"
REVISION = "04eeb7efa7e3e4f83a00cbd5ce436a38fd5dda23"
PARTITIONS = ("reasoning", "knowledge")


def record_to_sample(record: dict) -> Sample:
    sample = hle_record_to_sample(record)
    sample.metadata = {**(sample.metadata or {}), "partition": record.get("partition")}
    return sample


def get_dataset(include_multi_modal: bool = False, partition: str | None = None) -> Dataset:
    dataset = hf_dataset(path=DATASET_PATH, split="test", sample_fields=record_to_sample, revision=REVISION)
    if not include_multi_modal:
        dataset = dataset.filter(lambda s: s.metadata is not None and s.metadata["has_image"] is False)
    if partition:
        dataset = dataset.filter(lambda s: s.metadata is not None and s.metadata["partition"] == partition)
    return dataset


@task
def hle_diamond(
    include_multi_modal: bool = False,
    partition: str | None = None,
    judge_prompt: Literal["original", "grade_c_i"] = "original",
    max_grader_attempts: int = 3,
    graders: str | list[str] = "grader",
) -> Task:
    if partition is not None and partition not in PARTITIONS:
        raise ValueError(f"partition must be one of {PARTITIONS}, got {partition!r}")
    if judge_prompt not in ("original", "grade_c_i"):
        raise ValueError(f"Unknown judge_prompt {judge_prompt!r} (expected 'original' or 'grade_c_i')")
    roles = [graders] if isinstance(graders, str) else list(graders)
    if not roles:
        raise ValueError("graders must name at least one model role")
    return Task(
        dataset=get_dataset(include_multi_modal=include_multi_modal, partition=partition),
        solver=[generate()],
        scorer=[llm_grader(judge_prompt=judge_prompt, max_grader_attempts=int(max_grader_attempts), grader_role=role)
                for role in roles],
        config=GenerateConfig(**default_run_config().get("generate_config", {})),
        epochs=Epochs(1, attempt_preserving_mean()),
    )
