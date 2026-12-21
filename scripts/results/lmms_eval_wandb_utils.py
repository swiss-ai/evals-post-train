"""Build a ModelEvaluation from an lmms-eval run folder (summary.json and the files it names) for W&B upload."""

import json
from pathlib import Path
from typing import Tuple

from .data_structures import Metric, ModelEvaluation, Sample, Task
from .wandb_alignment_utils import _parse_metric_score, _select_stratified_samples


def _example_score(value) -> float | None:
    """One example's value of a metric as a number; lmms-eval also records dicts, some with no score."""
    if isinstance(value, dict):
        value = value.get("score")
    return float(value) if isinstance(value, (bool, int, float)) else None


def _summarize_sample(entry: dict, metric_names: list) -> dict:
    """A W&B table row: the question, target and answer, not the dataset's document (it can hold images)."""
    summary = {
        "doc_id": entry.get("doc_id"),
        "input": entry.get("input"),
        "target": entry.get("target"),
        "output": entry.get("filtered_resps"),
        "metrics": [],
    }
    for name in metric_names:
        if name not in entry:
            continue
        summary[name] = entry[name]
        score = _example_score(entry[name])
        # "acc" is what the stratified choice of correct and incorrect examples reads.
        if score in (0.0, 1.0) and not summary["metrics"]:
            summary["acc"] = score
            summary["metrics"] = ["acc"]
    return summary


def create_model_evaluation_from_lmms_eval_run(
    model_name: str,
    run_dir: Path,
    n_positive: int = 2,
    n_negative: int = 3,
) -> Tuple[ModelEvaluation, int]:
    """The evaluation and its duration in seconds of the run in `run_dir`, which check_run.py accepted."""
    summary = json.loads((run_dir / "summary.json").read_text())
    task_name = summary["task"]
    metrics = []
    for key, value in summary["scores"].items():
        name = key.removesuffix(",none")
        score = _parse_metric_score(task_name, name, value)
        if score is not None:
            metrics.append(Metric(name=name, score=score))
    for key, value in (summary.get("token_usage") or {}).items():
        metrics.append(Metric(name=key, score=value))

    metric_names = [key.split(",")[0] for key in summary["scores"]]
    with open(run_dir / summary["samples_file"], encoding="utf-8") as handle:
        samples = [_summarize_sample(json.loads(line), metric_names) for line in handle if line.strip()]
    selected = _select_stratified_samples(samples, n_positive, n_negative)

    results = json.loads((run_dir / summary["results_file"]).read_text())
    duration = int(float(results.get("total_evaluation_time_seconds") or 0))
    task = Task(task_name=task_name, metrics=metrics, samples=[Sample(sample_data=s) for s in selected])
    return ModelEvaluation(model_name=model_name, tasks=[task]), duration
