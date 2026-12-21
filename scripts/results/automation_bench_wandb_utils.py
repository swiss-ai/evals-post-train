"""Build a ModelEvaluation from an AutomationBench run (scripts/custom/run_automation_bench.sh) for W&B upload.

Adapts scripts/custom/automation_bench_summary.py into the ModelEvaluation/Task/Metric structures
used by wandb_alignment_utils.upload_multi_model_results. When a run evaluates a single domain
(e.g. `sales` or `simple`), it produces one task `automation_bench_<domain>`. When a run covers
multiple domains (e.g. `all`), it produces an overall `automation_bench` task plus one
`automation_bench_<domain>` task per domain. No samples go into the W&B table: the full
results.json can be attached on demand as a compressed trace artifact (update_wandb_automation_bench.py).
"""

import json
from pathlib import Path
from typing import List, Tuple

from scripts.custom.automation_bench_summary import summarize_results

from .data_structures import Metric, ModelEvaluation, Task


def _domain_metrics(stats: dict) -> List[Metric]:
    return [
        Metric(name="pass_rate", score=stats["pass_rate"]),
        Metric(name="partial_credit", score=stats["partial_credit"]),
        Metric(name="n_tasks", score=stats["n_tasks"]),
        Metric(name="n_passed", score=stats["n_passed"]),
        Metric(name="avg_steps", score=stats["avg_steps"]),
        Metric(name="avg_tool_calls", score=stats["avg_tool_calls"]),
    ]


def create_model_evaluation_from_automation_bench_run(
    model_name: str, results_file: Path
) -> Tuple[ModelEvaluation, int, List[str], str]:
    """Return `(ModelEvaluation, duration_seconds, problems, primary_metric_key)` for `results_file`."""
    with open(results_file) as f:
        data = json.load(f)

    summary, problems = summarize_results(data)
    if summary is None:
        raise ValueError(f"{results_file}: {problems[0]}")

    by_domain = summary["by_domain"]
    duration = int(round(float(summary.get("duration_seconds") or 0.0)))

    diagnostics = [
        Metric(name="n_aborted", score=summary["n_aborted"]),
        Metric(name="n_refusal_stopped", score=summary["n_refusal_stopped"]),
        Metric(name="n_with_errors", score=summary["n_with_errors"]),
        Metric(name="total_input_tokens", score=summary["total_input_tokens"]),
        Metric(name="total_output_tokens", score=summary["total_output_tokens"]),
    ] + [Metric(name=k, score=v) for k, v in (summary.get("token_usage") or {}).items()]

    tasks: List[Task] = []
    if len(by_domain) == 1:
        domain, stats = next(iter(by_domain.items()))
        name = f"automation_bench_{domain}"
        tasks.append(Task(task_name=name, metrics=_domain_metrics(stats) + diagnostics, samples=[]))
        primary_metric = f"{name}/pass_rate"
    else:
        overall_metrics = _domain_metrics(summary) + diagnostics
        tasks.append(Task(task_name="automation_bench", metrics=overall_metrics, samples=[]))
        for domain, stats in sorted(by_domain.items()):
            tasks.append(Task(task_name=f"automation_bench_{domain}", metrics=_domain_metrics(stats), samples=[]))
        primary_metric = "automation_bench/pass_rate"

    return ModelEvaluation(model_name=model_name, tasks=tasks), duration, problems, primary_metric
