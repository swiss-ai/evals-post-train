from pathlib import Path
from argparse import ArgumentParser
from typing import Any, Dict, Optional

from scripts.common import checkpoint_metadata as ckpt_meta
from .harbor_wandb_utils import create_model_evaluation_from_harbor_run
from .wandb_alignment_utils import upload_multi_model_results


def main(
    entity: str,
    project: str,
    name: str,
    work_dir: Path,
    checkpoint_metadata: Optional[Dict[str, Any]] = None,
):
    print(f"Uploading {name} from Harbor run {work_dir}")
    if checkpoint_metadata is None:
        checkpoint_metadata = ckpt_meta.find_in_dirs(work_dir)

    model_eval, duration = create_model_evaluation_from_harbor_run(name, work_dir)
    print(f"Created evaluation with {model_eval.total_metrics_count} metrics and {model_eval.total_samples_count} samples")
    for task in model_eval.tasks:
        print(",".join([f"{task.task_name}/{metric.name}" for metric in task.metrics]))

    # The main table: each benchmark's reward, or its verifier metrics where it has no single
    # reward (e.g. SlopCodeBench).
    main_metrics = []
    for task in model_eval.tasks:
        names = [m.name for m in task.metrics if not m.name.startswith("n_")]
        main_metrics += [f"{task.task_name}/{n}" for n in (["reward"] if "reward" in names else names)]
    upload_multi_model_results(
        entity,
        project,
        [model_eval],
        main_metrics,
        duration,
        checkpoint_metadata=checkpoint_metadata,
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--entity", type=str, required=True, help="WandB entity name")
    parser.add_argument("--project", type=str, required=True, help="WandB project name")
    parser.add_argument("--name", type=str, required=True, help="Name of the model")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="The run's --out-dir (holds summary.json and jobs/).")
    ckpt_meta.add_cli_args(parser, include_file=True)
    args = parser.parse_args()
    try:
        metadata = ckpt_meta.from_cli_args(args, search_dirs=(args.out_dir,))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    main(
        entity=args.entity,
        project=args.project,
        name=args.name,
        work_dir=args.out_dir,
        checkpoint_metadata=metadata,
    )
