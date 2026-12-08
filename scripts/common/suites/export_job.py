"""The Slurm job that exports the rows of a `suites run`, which has no job of its own that outlives them.

A row can be a chain of jobs (lm-eval's retries are submitted as the run goes), so no job id given at launch is the
last one. What they all share is where Slurm writes them: the run folder's artifacts.SLURM_OUTPUT. The export job
looks for queued or running jobs that write there, and submits itself again to start after them until there is none."""

import getpass
import os
import shlex
import subprocess
import time

from scripts.common import artifacts
from scripts.direct_serving.eval_steps import (
    DEFAULT_MOUNTS,
    REPO_ROOT,
    checked_image_commit,
    eval_edf,
    mount_unless_held,
)

_SCRIPT = """#!/bin/bash
{options}
set -euo pipefail
# The jobs of the run folder's rows that are queued or running (a serving job writes log.out: not one of them).
rows=$(squeue -h -u "$(id -un)" -O "ArrayJobID:30,STDOUT:4096")
rows=$(awk -v out={output} '$2 == out {{print $1}}' <<< "$rows" | sort -u | paste -sd: -)
if [[ -n "$rows" ]]; then
    echo "Waiting for the row jobs $rows"
    sbatch --parsable --dependency="afterany:$rows" {script}
    exit 0
fi
srun --nodes=1 --ntasks=1 --environment={edf} bash -c {command}
"""


def render(run_dir, script, edf, command, partition=None, qos=None):
    """The job script, which `script` names so that it can submit itself again."""
    options = [
        "--job-name=eee-export", f"--account={os.environ.get('SBATCH_ACCOUNT', 'infra01')}", "--nodes=1", "--time=00:30:00",
        f"--partition={partition or 'normal'}", *([f"--qos={qos}"] if qos else []),
        f"--output={run_dir}/logs/%j/log.out", f"--error={run_dir}/logs/%j/log.err",
    ]  # fmt: skip
    return _SCRIPT.format(
        options="\n".join(f"#SBATCH {option}" for option in options),
        output=shlex.quote(f"{run_dir}/{artifacts.SLURM_OUTPUT}"), script=shlex.quote(script), edf=shlex.quote(edf),
        command=shlex.quote(f"cd {shlex.quote(str(REPO_ROOT))} && {command}"),
    )


def submit(run_dir, command, partition=None, qos=None):
    """Write the export job of `run_dir` to its logs/eee_export/ and submit it; its job id. `command` is the export,
    run in the eval image."""
    user = getpass.getuser()
    root = os.path.dirname(run_dir)
    commit = checked_image_commit(None)
    folder = os.path.join(run_dir, "logs", "eee_export")
    os.makedirs(folder, exist_ok=True)
    stem = os.path.join(folder, time.strftime("%Y%m%d-%H%M%S"))
    with open(f"{stem}.toml", "w") as handle:
        handle.write(eval_edf(commit, [*DEFAULT_MOUNTS, *mount_unless_held(root, user)]))
    with open(f"{stem}.sh", "w") as handle:
        handle.write(render(run_dir, f"{stem}.sh", f"{stem}.toml", command, partition, qos))
    done = subprocess.run(["sbatch", "--parsable", f"{stem}.sh"], cwd=REPO_ROOT, text=True, stdout=subprocess.PIPE, check=True)
    return done.stdout.strip()
