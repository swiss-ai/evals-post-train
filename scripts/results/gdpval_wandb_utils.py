"""Build a ModelEvaluation from a GDPval-AA v2 run (scripts/custom/run_gdpval.sh) for W&B upload.

Adapts `<out-dir>/gdpval_result.json` into the ModelEvaluation/Task/Metric structures used by
wandb_alignment_utils.upload_multi_model_results. Produces one task `gdpval_aa_v2` with
`win_rate`, `win_or_tie_rate`, `unparsed_rate`, and task/verdict counts. No samples go into the
W&B table: the full `gdpval_result.json` can be attached on demand as a compressed trace artifact
(update_wandb_gdpval.py --traces).
"""

import json
from pathlib import Path
from typing import List, Tuple

from .data_structures import Metric, ModelEvaluation, Task

TASK_NAME = "gdpval_aa_v2"
RESULT_KEY = "gdpval-aa-v2"


def resolve_results_file(path: Path) -> Path:
    """Accept either `gdpval_result.json` directly or a run `--out-dir` containing it."""
    path = Path(path)
    if path.is_dir():
        return path / "gdpval_result.json"
    return path


def create_model_evaluation_from_gdpval_run(
    model_name: str, results_file: Path
) -> Tuple[ModelEvaluation, int, List[str], str]:
    """Return `(ModelEvaluation, duration_seconds, problems, primary_metric_key)` for `results_file`."""
    path = resolve_results_file(results_file)
    with open(path) as f:
        data = json.load(f)

    results = data.get("results")
    if not isinstance(results, dict) or RESULT_KEY not in results:
        raise ValueError(f"{path}: ungraded run (no {RESULT_KEY!r} results to upload)")
    stats = results[RESULT_KEY]
    n_tasks = int(stats.get("n_tasks", 0))
    n_gen_errors = int(stats.get("n_generation_errors", 0))
    n_graded = int(stats.get("n_graded", 0))
    if n_graded <= 0:
        raise ValueError(f"{path}: no graded tasks (n_graded={n_graded})")

    ties = int(stats.get("ties", 0))
    losses = int(stats.get("losses", 0))
    unparsed = int(stats.get("unparsed", 0))
    wins = int(stats["wins"]) if "wins" in stats else max(0, n_graded - ties - losses - unparsed)
    win_rate = float(stats["win_rate"])
    win_or_tie_rate = float(stats["win_or_tie_rate"])
    unparsed_rate = float(stats["unparsed_rate"]) if "unparsed_rate" in stats else (unparsed / n_graded)

    problems: List[str] = []
    if n_gen_errors > 0:
        problems.append(f"{n_gen_errors}/{n_tasks} tasks failed to generate")
    if n_graded < n_tasks:
        problems.append(f"only {n_graded}/{n_tasks} tasks graded")
    if unparsed > 0:
        problems.append(f"{unparsed}/{n_graded} judge verdicts unparsed")

    metrics = [
        Metric(name="win_rate", score=win_rate),
        Metric(name="win_or_tie_rate", score=win_or_tie_rate),
        Metric(name="unparsed_rate", score=unparsed_rate),
        Metric(name="n_tasks", score=n_tasks),
        Metric(name="n_generation_errors", score=n_gen_errors),
        Metric(name="n_graded", score=n_graded),
        Metric(name="wins", score=wins),
        Metric(name="ties", score=ties),
        Metric(name="losses", score=losses),
        Metric(name="unparsed", score=unparsed),
    ]
    duration = int(round(float(data.get("duration_seconds") or 0.0)))
    primary_metric = f"{TASK_NAME}/win_rate"
    return ModelEvaluation(model_name=model_name, tasks=[Task(task_name=TASK_NAME, metrics=metrics, samples=[])]), duration, problems, primary_metric
