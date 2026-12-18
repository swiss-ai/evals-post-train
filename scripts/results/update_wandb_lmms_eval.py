from argparse import ArgumentParser
from pathlib import Path
from typing import Any, Dict, Optional

from scripts.common import checkpoint_metadata as ckpt_meta
from .lmms_eval_wandb_utils import create_model_evaluation_from_lmms_eval_run
from .wandb_alignment_utils import upload_multi_model_results


def main(
    entity: str,
    project: str,
    name: str,
    run_dir: Path,
    checkpoint_metadata: Optional[Dict[str, Any]] = None,
):
    print(f"Uploading {name} from lmms-eval run {run_dir}")
    if checkpoint_metadata is None:
        checkpoint_metadata = ckpt_meta.find_in_dirs(run_dir)

    model_eval, duration = create_model_evaluation_from_lmms_eval_run(name, run_dir)
    print(f"Created evaluation with {model_eval.total_metrics_count} metrics and {model_eval.total_samples_count} samples")

    upload_multi_model_results(
        entity,
        project,
        [model_eval],
        sorted(model_eval.get_flattened_metrics()),
        duration,
        checkpoint_metadata=checkpoint_metadata,
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--entity", type=str, required=True, help="WandB entity name")
    parser.add_argument("--project", type=str, required=True, help="WandB project name")
    parser.add_argument("--name", type=str, required=True, help="Name of the model")
    parser.add_argument("--run-dir", type=Path, required=True, help="The run's folder (holds summary.json).")
    ckpt_meta.add_cli_args(parser, include_file=True)
    args = parser.parse_args()
    try:
        metadata = ckpt_meta.from_cli_args(args, search_dirs=(args.run_dir,))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    main(
        entity=args.entity,
        project=args.project,
        name=args.name,
        run_dir=args.run_dir,
        checkpoint_metadata=metadata,
    )
