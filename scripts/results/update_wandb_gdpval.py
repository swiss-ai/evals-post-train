"""Upload a GDPval-AA v2 run's scores to W&B; with --traces also its gdpval_result.json as a compressed artifact.

The full sample summary stays in gdpval_result.json on disk by default. --traces attaches it
gzipped as a W&B artifact (`traces-<model>-gdpval_aa_v2`, type "traces"), skipping files whose
compressed size exceeds --max-trace-mb.
"""

from argparse import ArgumentParser
from pathlib import Path
from typing import Any, Dict, Optional

from scripts.common import checkpoint_metadata as ckpt_meta

from .gdpval_wandb_utils import create_model_evaluation_from_gdpval_run, resolve_results_file
from .update_wandb_tau2 import DEFAULT_MAX_MB, upload_trace


def _search_dirs(results_file: Path):
    path = resolve_results_file(results_file)
    return [path.parent]


def main(
    entity: str,
    project: str,
    name: str,
    results_file: Path,
    traces: bool = False,
    max_trace_mb: int = DEFAULT_MAX_MB,
    checkpoint_metadata: Optional[Dict[str, Any]] = None,
):
    path = resolve_results_file(results_file)
    print(f"Uploading {name} from GDPval run {path}")
    if checkpoint_metadata is None:
        checkpoint_metadata = ckpt_meta.find_in_dirs(*_search_dirs(path))

    model_eval, duration, problems, primary_metric = create_model_evaluation_from_gdpval_run(name, path)
    if problems:
        print("NOT A COMPLETE RESULT (uploaded as it is): " + "; ".join(problems))
    print(f"Created evaluation with {model_eval.total_metrics_count} metrics")
    print(",".join(f"{t.task_name}/{m.name}" for t in model_eval.tasks for m in t.metrics))

    from .wandb_alignment_utils import upload_multi_model_results  # imports wandb only on upload

    upload_multi_model_results(
        entity,
        project,
        [model_eval],
        [primary_metric],
        duration,
        checkpoint_metadata=checkpoint_metadata,
    )
    if traces:
        upload_trace(entity, project, name, model_eval.tasks[0].task_name, path, max_trace_mb)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--entity", type=str, required=True, help="WandB entity name")
    parser.add_argument("--project", type=str, required=True, help="WandB project name")
    parser.add_argument("--name", type=str, required=True, help="Name of the model")
    parser.add_argument(
        "--results-file",
        type=Path,
        required=True,
        help="The run's gdpval_result.json (or its --out-dir containing gdpval_result.json).",
    )
    parser.add_argument(
        "--traces",
        action="store_true",
        help="Also attach gdpval_result.json as a compressed artifact (default: scores only).",
    )
    parser.add_argument(
        "--max-trace-mb",
        type=int,
        default=DEFAULT_MAX_MB,
        help=f"Largest compressed trace to upload (default {DEFAULT_MAX_MB}).",
    )
    ckpt_meta.add_cli_args(parser, include_file=True)
    args = parser.parse_args()
    try:
        metadata = ckpt_meta.from_cli_args(args, search_dirs=_search_dirs(args.results_file))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    main(
        entity=args.entity,
        project=args.project,
        name=args.name,
        results_file=args.results_file,
        traces=args.traces,
        max_trace_mb=args.max_trace_mb,
        checkpoint_metadata=metadata,
    )
