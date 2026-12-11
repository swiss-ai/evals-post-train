from pathlib import Path
from argparse import ArgumentParser
from typing import Any, Dict, Optional

from scripts.common import checkpoint_metadata as ckpt_meta
from .wandb_alignment_utils import upload_multi_model_results, create_model_evaluation_from_results


def _search_dirs(logs_root: Path):
    dirs = [logs_root]
    if logs_root.parent.name == "harness":
        dirs.append(logs_root.parents[1])
    return dirs


def main(
    entity: str,
    project: str,
    name: str,
    main_metrics: list,
    logs_root: Path,
    eval_duration: int,
    checkpoint_metadata: Optional[Dict[str, Any]] = None,
):
    print(f"Uploading {name}, iteration: {logs_root.name}")
    if checkpoint_metadata is None:
        checkpoint_metadata = ckpt_meta.find_in_dirs(*_search_dirs(logs_root))

    # Create ModelEvaluation directly from results and samples
    model_eval = create_model_evaluation_from_results(name, logs_root)
    print(f"Created evaluation with {model_eval.total_metrics_count} metrics and {model_eval.total_samples_count} samples")
    for task in model_eval.tasks:
        print(",".join([f"{task.task_name}/{metric.name}" for metric in task.metrics]))

    # Upload using the new structured approach
    upload_multi_model_results(
        entity,
        project,
        [model_eval],
        main_metrics,
        eval_duration,
        checkpoint_metadata=checkpoint_metadata,
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--entity", type=str, required=True, help="WandB entity name")
    parser.add_argument("--project", type=str, required=True, help="WandB project name")
    parser.add_argument("--name", type=str, required=True, help="Name of the model")
    parser.add_argument("--main_metrics", nargs='+', type=str, required=True, help="List of metrics for main table")
    parser.add_argument("--logs_root", type=Path, required=True, help="Root directory containing evaluation logs")
    parser.add_argument("--eval_duration", type=int, required=True, help="Evaluation duration in seconds")
    ckpt_meta.add_cli_args(parser, include_file=True)
    args = parser.parse_args()
    try:
        metadata = ckpt_meta.from_cli_args(args, search_dirs=_search_dirs(args.logs_root))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    main(
        entity=args.entity,
        project=args.project,
        name=args.name,
        main_metrics=args.main_metrics,
        logs_root=args.logs_root,
        eval_duration=args.eval_duration,
        checkpoint_metadata=metadata,
    )
