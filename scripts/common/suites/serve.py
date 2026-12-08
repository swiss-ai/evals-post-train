"""`suites serve` and `suites evaluate`: the direct-serving jobs (scripts/direct_serving/) with a suite's rows as evals."""

import os
import shlex
import sys

from scripts.common import artifacts
from scripts.common.suites.runners import RUNNERS, commands
from scripts.common.suites.schema import FRAMEWORKS, setup

# What stands for the server's URL in a row's command until the job exists; it becomes "$EVAL_API_BASE_URL", which the
# job sets for every eval.
API_PLACEHOLDER = "__EVAL_API_BASE_URL__"
# The eval image's python that has inspect_ai, which the export needs to read Inspect's logs.
EXPORT_PYTHON = "/opt/inspect-venv/bin/python"


def export_command(suite, suite_ref, setup_name, served, limit=None, artifacts_dir=None):
    """The command that writes the EEE records of the setup's run folder after its rows (docs/results.md), or None:
    for a --limit run, whose results are never exported, and for a setup without a model_id."""
    model_id = setup(suite, setup_name).get("model_id")
    if limit or not model_id:
        return None
    root = artifacts.artifacts_dir(artifacts_dir or suite.get("artifacts_dir"), below=suite["name"])
    run_dir = os.path.join(root, artifacts.model_serve_id(served, served))
    return shlex.join([EXPORT_PYTHON, "scripts/results/export_eval_results.py", "suite", suite_ref, "--setup", setup_name,
                       "--run-dir", run_dir, "--model-id", model_id])


def eval_commands(suite, setup_name, served, frameworks=(), tasks=(), limit=None, no_wandb=False, helper_url=None, fetch=False,
                  exclusive=(), artifacts_dir=None, judge_url=None):
    """The shell commands of the suite's benchmarks (those of `frameworks` and `tasks` if given), each running its runner
    against $EVAL_API_BASE_URL, in table order: (those that may run beside others, those that run one at a time, those of
    the `exclusive` frameworks, which an eval job runs for one server at a time).
    They run inside the serving job: its sbatch and srun run in place."""
    keep = [b for b in suite["benchmarks"]
            if (not frameworks or b["framework"] in frameworks) and (not tasks or b["task"] in tasks)]
    if not keep:
        raise ValueError("no benchmark of the suite matches --framework/--task")
    rows = commands({**suite, "benchmarks": keep}, {setup_name: served}, API_PLACEHOLDER, None, limit, no_wandb,
                    fetch=fetch, helper_url=helper_url, artifacts_dir=artifacts_dir, judge_url=judge_url)
    parallel, serial, apart = [], [], []
    for row in rows:
        command = shlex.join(row["argv"]).replace(API_PLACEHOLDER, '"$EVAL_API_BASE_URL"')
        kind = apart if row["framework"] in exclusive else parallel if RUNNERS[row["framework"]].parallel else serial
        kind.append(command)
    return parallel, serial, apart


def job_argv(suite_ref, setup_name, served, evals, parallel=1, partition=None, qos=None, time=None, job_name=None,
             submit=False, serial_evals=(), serve_only=False, artifacts_dir=None, after=None):
    """The `job.sh` command line of the serving job: the setup's launch block says how the model is served."""
    argv = ["scripts/direct_serving/job.sh", "--suite", suite_ref, "--setup", setup_name, "--served-model-name", served,
            "--model-serve-id", artifacts.model_serve_id(served, served),  # the folder its rows write to
            *(["--serve-only"] if serve_only else ["--parallel", str(parallel)])]
    for flag, value in (("--partition", partition), ("--qos", qos), ("--time", time), ("--job-name", job_name),
                        ("--artifacts-dir", artifacts_dir)):
        if value:
            argv += [flag, value]
    for command in evals:
        argv += ["--eval", command]
    for command in serial_evals:
        argv += ["--serial-eval", command]
    if after:
        argv += ["--after", after]
    return [*argv, "--submit"] if submit else argv


def evaluate_argv(servers, parallel, mounts=(), partition=None, qos=None, time=None, job_name=None,
                  cancel_servers=False, submit=False, artifacts_dir=None, after=None):
    """The command line of the eval job (scripts/direct_serving/eval_job.py): `servers` are
    (server job id, evals, serial evals, exclusive evals), `after` maps a server job id to its export_command."""
    argv = [sys.executable, "-m", "scripts.direct_serving.eval_job", "--parallel", str(parallel)]
    for flag, value in (("--partition", partition), ("--qos", qos), ("--time", time), ("--job-name", job_name),
                        ("--artifacts-dir", artifacts_dir)):
        if value:
            argv += [flag, value]
    for path in dict.fromkeys(mounts):
        argv += ["--mount", path]
    for job_id, evals, serial_evals, exclusive_evals in servers:
        for flag, commands_ in (("--eval", evals), ("--serial-eval", serial_evals), ("--exclusive-eval", exclusive_evals)):
            for command in commands_:
                argv += [flag, job_id, command]
    for job_id, command in (after or {}).items():
        argv += ["--after", job_id, command]
    argv += ["--cancel-servers"] if cancel_servers else []
    return [*argv, "--submit"] if submit else argv


def check_frameworks(frameworks):
    unknown = sorted(set(frameworks) - set(FRAMEWORKS))
    if unknown:
        raise ValueError(f"--framework: unknown {', '.join(unknown)} (one of {', '.join(FRAMEWORKS)})")
