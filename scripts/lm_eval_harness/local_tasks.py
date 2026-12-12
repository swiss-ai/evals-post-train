"""lm-eval task definitions kept in this repository (configs/lm_eval_tasks), next to the pinned harness's own.

run_lm_eval.sbatch passes the folder to lm-eval as --include_path; the helpers that resolve task names before a run
(repeat_config.py, task_output_types.py) build their TaskManager with it here, so they know those tasks too."""

from pathlib import Path

LOCAL_TASKS_DIR = Path(__file__).resolve().parents[2] / "configs" / "lm_eval_tasks"


def task_manager(task_manager_cls):
    """A TaskManager of the harness's tasks and, when the folder exists, this repository's."""
    if LOCAL_TASKS_DIR.is_dir():
        return task_manager_cls(include_path=str(LOCAL_TASKS_DIR))
    return task_manager_cls()
