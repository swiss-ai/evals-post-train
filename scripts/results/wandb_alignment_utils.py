"""
Shared utilities for W&B alignment evaluation scripts.
Contains common functions for collecting, processing, and uploading evaluation results.
"""

import json
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import wandb

from scripts.common import checkpoint_metadata as ckpt_meta
from .data_structures import Sample, Metric, Task, ModelEvaluation
from .repeat_metrics import mean_key
from .wandb_names import make_sample_table_key, make_wandb_run_id

logger = logging.getLogger(__name__)

# Binary metrics that indicate per-sample correctness (1.0 = correct, 0.0 = incorrect)
BINARY_METRICS = {"acc", "accuracy", "exact_match", "exact_match_strict", "pass@1", "em"}

# lm-eval includes these task-level metadata fields alongside actual metrics.
# Keep this aligned with scripts.results.eval_export.exporter.SKIP_RESULT_KEYS.
RESULT_METADATA_KEYS = {"alias", "samples", "name", "sample_len", "sample_count"}


def _parse_metric_score(task_name: str, metric_name: str, value) -> float | None:
    """Return a numeric metric value, or None for metadata/missing values."""
    if metric_name in RESULT_METADATA_KEYS or value is None:
        return None
    if isinstance(value, str) and value.strip() in {"", "N/A"}:
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        # Result schemas can gain new task-level metadata over time. Do not make
        # an otherwise valid evaluation impossible to upload because of it.
        logger.warning(
            "Skipping non-numeric result field %r for task %r (value=%r)",
            metric_name,
            task_name,
            value,
        )
        return None


def _select_stratified_samples(
    all_samples: list,
    n_positive: int = 3,
    n_negative: int = 7,
    seed: int = 42,
) -> list:
    """Select stratified samples: n_positive correct + n_negative incorrect.

    Classifies samples based on the first binary metric found in each sample's
    'metrics' list. Adds an 'is_correct' field to each selected sample.
    If one group has fewer than requested, fills the remaining slots from the other.
    For tasks without binary metrics (e.g. perplexity), returns a random subset.
    """
    positive, negative, unclassified = [], [], []

    for sample in all_samples:
        metric_names = sample.get("metrics", [])
        classified = False
        for metric_name in metric_names:
            if metric_name in BINARY_METRICS and metric_name in sample:
                value = sample[metric_name]
                if isinstance(value, list) and value:
                    value = sum(value) / len(value)  # repeat attempts: correct in all
                if isinstance(value, (int, float)):
                    sample["is_correct"] = value == 1.0
                    (positive if value == 1.0 else negative).append(sample)
                    classified = True
                    break
        if not classified:
            sample["is_correct"] = None
            unclassified.append(sample)

    rng = random.Random(seed)

    # If no binary metric found, return a random subset
    if not positive and not negative:
        rng.shuffle(unclassified)
        return unclassified[: n_positive + n_negative]

    rng.shuffle(positive)
    rng.shuffle(negative)

    sel_pos = positive[:n_positive]
    sel_neg = negative[:n_negative]

    # Fill shortfall from the other group
    shortfall_pos = n_positive - len(sel_pos)
    shortfall_neg = n_negative - len(sel_neg)
    if shortfall_pos > 0:
        sel_neg.extend(negative[n_negative : n_negative + shortfall_pos])
    if shortfall_neg > 0:
        sel_pos.extend(positive[n_positive : n_positive + shortfall_neg])

    return sel_pos + sel_neg


def create_model_evaluation_from_results(
    model_name: str,
    eval_dir: Path,
    n_positive: int = 2,
    n_negative: int = 3,
) -> ModelEvaluation:
    """Create a ModelEvaluation directly from evaluation directory.

    Samples are stratified: n_positive correct + n_negative incorrect per task.
    """

    tasks = []

    # Process metrics from results and create tasks immediately
    result_files = list(eval_dir.glob("**/results_*.json"))

    assert len(result_files) == 1, f"Expected exactly one results file, found {len(result_files)} in {eval_dir}"

    result_file = result_files[0]
    with open(result_file) as f:
        res = json.load(f)

    # Extract timestamp from results filename: results_2025-07-26T00-35-42.178646.json
    timestamp = result_file.stem.replace("results_", "")

    for task_name, metrics in res["results"].items():
        # Create Metric objects for this task
        task_metrics = []
        task_metric_map = defaultdict(list)
        for metric, value in metrics.items():
            score = _parse_metric_score(task_name, metric, value)
            if score is None:
                continue

            metric_parts = metric.split(",")
            metric_name = metric_parts[0].strip()
            filter_name = metric_parts[1].strip() if len(metric_parts) > 1 else "none"
            if filter_name == "none":
                # If no filter, just use the metric directly
                task_metrics.append(Metric(name=metric_name, score=score))
            else:
                # If filter is specified, use full metric name
                task_metrics.append(Metric(name=metric, score=score))
                # Store in map for later aggregation
                task_metric_map[metric_name].append(Metric(name=metric_name, score=score))

        for metric_name, metric_list in task_metric_map.items():
            if len(metric_list) == 1:
                # If only one metric with this name, use it directly
                task_metrics.append(metric_list[0])

        # Load ALL samples, then select a stratified subset
        all_samples = []
        for sample_file in eval_dir.glob(f"**/samples_{task_name}_{timestamp}.jsonl"):
            with open(sample_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        all_samples.append(json.loads(line))

        selected = _select_stratified_samples(all_samples, n_positive, n_negative)
        task_samples = [Sample(sample_data=s) for s in selected]

        # Create Task object immediately
        tasks.append(Task(
            task_name=task_name,
            metrics=task_metrics,
            samples=task_samples
        ))

    return ModelEvaluation(model_name=model_name, tasks=tasks, repeat_protocols=res.get("repeat_protocols", {}))


def create_wandb_table(run_id: str, main_log_data: dict) -> wandb.Table:
    """Create a W&B table for a single model run."""
    columns = ["model"] + list(main_log_data.keys())
    table_data = [[run_id] + list(main_log_data.values())]
    return wandb.Table(data=table_data, columns=columns)


def find_all_eval_dirs(logs_root: Path, model_name: str) -> List[Path]:
    """Find all evaluation directories for a given model, sorted from oldest to newest."""
    model_log_dir = logs_root / model_name
    harness_dirs = list(model_log_dir.glob("harness/eval_*"))
    return sorted(harness_dirs, key=lambda x: x.name)


def upload_multi_model_results(
    entity: str,
    project: str,
    model_evaluations: List[ModelEvaluation],
    main_metrics: List[str],
    eval_duration: int = 0,
    checkpoint_metadata: Optional[Dict[str, Any]] = None,
):
    """Upload results from ModelEvaluation data structures to W&B, each as a separate run."""
    model_count = len(model_evaluations)
    print(f"Uploading {model_count} model(s) to W&B")
    
    for model_eval in model_evaluations:
        print(f"\nUploading {model_eval.model_name}...")
        print(f"  - {model_eval.total_metrics_count} metrics across {len(model_eval.tasks)} tasks")
        print(f"  - {model_eval.total_samples_count} samples")
        
        # Upload to W&B with structured samples
        _upload_to_wandb_with_model_eval(
            entity,
            project,
            model_eval,
            main_metrics,
            eval_duration,
            checkpoint_metadata=checkpoint_metadata,
        )
    
    print(f"\nSuccessfully uploaded {model_count} model(s) to W&B project {project}")


def _upload_to_wandb_with_model_eval(
    entity: str,
    project: str,
    model_eval: ModelEvaluation,
    main_metrics: List[str],
    eval_duration: int,
    checkpoint_metadata: Optional[Dict[str, Any]] = None,
):
    """Upload ModelEvaluation data to W&B with structured samples."""
    merged_metadata = ckpt_meta.merge(model_eval.checkpoint_metadata, checkpoint_metadata)
    # Get flattened metrics for W&B logging
    log_data = model_eval.get_flattened_metrics()
    
    # Main log_data to only include keys that start with eval names from the file
    main_log_data = {}
    summary = {**log_data, "repeat_protocols": model_eval.repeat_protocols}
    for eval_metric in main_metrics:
        key = mean_key(summary, eval_metric) or eval_metric
        if key in log_data:
            main_log_data[eval_metric] = log_data[key]
    
    run_id_suffix = "-001"
    wandb_id = make_wandb_run_id(model_eval.model_name, run_id_suffix)
    with wandb.init(
        id=wandb_id,
        resume="allow",
        entity=entity,
        project=project,
        name=model_eval.model_name,
        notes=f"Evaluation duration: {eval_duration} seconds"
    ) as run:
        ckpt_meta.apply_to_wandb_run(run, merged_metadata, log=False)
        run.log({"main_results": create_wandb_table(model_eval.model_name, main_log_data)})
        # Log numeric checkpoint metadata alongside task metrics in the same W&B history step so
        # line plots can use optimizer_step / consumed_tokens / flops as the X-axis.
        run.log({**log_data, **ckpt_meta.numeric_fields(merged_metadata)})
        # Always written: a rerun without repeats must clear the previous protocols.
        run.summary["repeat_protocols"] = model_eval.repeat_protocols
        run.log({"eval_duration": eval_duration})

        # Upload samples as a table directly from the structured data
        existing_sample_keys = run.summary.get("sample_table_keys", {})
        sample_table_keys = (
            dict(existing_sample_keys)
            if isinstance(existing_sample_keys, dict)
            else {}
        )
        for task in model_eval.tasks:
            if not task.samples:
                print(f"  - No samples for task {task.task_name}, skipping")
                continue

            samples_table = upload_structured_samples_as_table(task)
            samples_key = make_sample_table_key(wandb_id, task.task_name)
            try:
                run.log({samples_key: samples_table})
                sample_table_keys[task.task_name] = samples_key
            except Exception as e:
                print(f"  - Failed to log samples for task {task.task_name}: {e}")
        run.summary["sample_table_keys"] = sample_table_keys

        print(f"Logged to WandB for {model_eval.model_name}: {len(log_data)} entries")


def upload_structured_samples_as_table(task: Task):
    """Create and return a W&B table with samples from a single task."""
    all_rows = []
    for sample in task.samples:
        row = {"task_name": task.task_name}
        row.update(_flatten_dict(sample.sample_data))
        all_rows.append(row)
    columns = list(all_rows[0].keys())
    table_data = [[row.get(col) for col in columns] for row in all_rows]
    return wandb.Table(data=table_data, columns=columns)


def _flatten_dict(d, parent_key='', sep='/'):
    """Recursively flatten a nested dictionary with separator between keys."""
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(_flatten_dict(v, new_key, sep=sep).items())
        elif isinstance(v, list):
            # Convert lists to strings for table compatibility
            items.append((new_key, str(v)))
        else:
            items.append((new_key, v))
    return dict(items)
