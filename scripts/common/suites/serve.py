"""`suites serve`: one direct-serving job (scripts/direct_serving/job.py) for a setup, with the suite's rows as its evals."""

import shlex

from scripts.common.suites.runners import commands
from scripts.common.suites.schema import FRAMEWORKS

# What stands for the server's URL in a row's command until the job exists; it becomes "$EVAL_API_BASE_URL", which the
# job sets for every eval.
API_PLACEHOLDER = "__EVAL_API_BASE_URL__"


def eval_commands(suite, setup_name, served, frameworks=(), tasks=(), limit=None, no_wandb=False, helper_url=None, fetch=False):
    """One shell command per benchmark of the suite (those of `frameworks` and `tasks` if given), in table order, each
    running its runner against $EVAL_API_BASE_URL. They run inside the serving job: its sbatch and srun run in place."""
    keep = [b for b in suite["benchmarks"]
            if (not frameworks or b["framework"] in frameworks) and (not tasks or b["task"] in tasks)]
    if not keep:
        raise ValueError("no benchmark of the suite matches --framework/--task")
    rows = commands({**suite, "benchmarks": keep}, {setup_name: served}, API_PLACEHOLDER, None, limit, no_wandb,
                    fetch=fetch, helper_url=helper_url)
    return [shlex.join(row["argv"]).replace(API_PLACEHOLDER, '"$EVAL_API_BASE_URL"') for row in rows]


def job_argv(suite_ref, setup_name, served, evals, parallel=1, partition=None, qos=None, time=None, job_name=None,
             submit=False):
    """The `job.sh` command line of the serving job: the setup's launch block says how the model is served."""
    argv = ["scripts/direct_serving/job.sh", "--suite", suite_ref, "--setup", setup_name, "--served-model-name", served,
            "--parallel", str(parallel)]
    for flag, value in (("--partition", partition), ("--qos", qos), ("--time", time), ("--job-name", job_name)):
        if value:
            argv += [flag, value]
    for command in evals:
        argv += ["--eval", command]
    return [*argv, "--submit"] if submit else argv


def check_frameworks(frameworks):
    unknown = sorted(set(frameworks) - set(FRAMEWORKS))
    if unknown:
        raise ValueError(f"--framework: unknown {', '.join(unknown)} (one of {', '.join(FRAMEWORKS)})")
