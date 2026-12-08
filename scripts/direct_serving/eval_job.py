#!/usr/bin/env python3
"""One one-node Slurm job that runs evals against models other jobs serve (job.py --serve-only).

Every command is given with the job id of its server. The commands of one server run as they would in a serving
job (preflight, the prebuilt eval image, `--parallel`, $EVAL_API_BASE_URL); the servers' groups run side by side.
A server that ends stops its group. --exclusive-eval commands (e.g. Harbor's, whose sandboxes all servers share) run
for one server at a time. It needs no venv (Python 3.11 on a Clariden login node):

    python3.11 -m scripts.direct_serving.eval_job --eval <job id> '<command>' --serial-eval <job id> '<command>' --submit
"""

import argparse
import getpass
import grp
import os
import re
import shlex
import subprocess
import sys
from typing import NamedTuple

from scripts.common import artifacts
from scripts.direct_serving.eval_steps import (
    DEFAULT_MOUNTS,
    HEALTH_POLL_SECONDS,
    SCHEDULE,
    add_job_arguments,
    after_calls,
    checked_image_commit,
    emit,
    eval_edf,
    exports,
    fill,
    mount_unless_held,
    preamble,
    run_calls,
    run_eval_function,
)

# What stands for the servers' URLs while the eval-only job preflights its commands: they are not up yet.
PENDING_URL = "http://server-not-up-yet/v1"
# Seconds between two looks at whether a server's job is still there.
SERVER_WATCH_SECONDS = 60

# The job: one group per server job, side by side, each running its commands against the URL
# that server wrote (job.py --serve-only). A server that ends stops its group's commands; the other groups go on.
_SCRIPT = r"""
nodes=($(scontrol show hostnames "$SLURM_NODELIST"))
# lm-eval would else send the CSCS key to these servers: plain HTTP to another node, and they check none. Not as
# OPENAI_API_KEY, which other evals need for OpenAI itself (a judge, say), from the environment or scripts/secrets.env.
export EVAL_ENDPOINT_KEY="${EVAL_ENDPOINT_KEY:-local}"

# server_ended <job id>: the job is neither queued nor running. A Slurm that cannot be asked says nothing about it.
server_ended() {
    local out
    if out=$(squeue -h -j "$1" -t PD,CF,R -o %i 2>&1); then
        [[ -z "$out" ]]
    else
        [[ "$out" == *"Invalid job id"* ]]
    fi
}

@@RUN_EVAL@@@@SCHEDULE@@
# take_turn / end_turn: around a server's --exclusive-eval commands, which run for one server at a time.
turn="logs/${SLURM_JOB_ID}/turn"
take_turn() {
    echo "Server job $server_job waits for its turn"
    until mkdir "$turn" 2>/dev/null; do sleep @@POLL@@; done
}
end_turn() { rmdir "$turn"; }

# attach <server job id> <its logs/<job id>/>: wait for its URL, then export it as $EVAL_API_BASE_URL and watch the job.
attach() {
    server_job=$1
    server_logs=$2
    echo "Waiting for the server of job $server_job"
    while :; do
        if server_ended "$server_job"; then
            echo "Server job $server_job has ended; its evals do not run (see $server_logs/log.out)" >&2
            return 1
        fi
        [[ -s "$server_logs/endpoint_url" ]] && break
        sleep @@POLL@@
    done
    export EVAL_API_BASE_URL="$(cat "$server_logs/endpoint_url")"
    echo "Server job $server_job serves at $EVAL_API_BASE_URL"
    gone="logs/${SLURM_JOB_ID}/server_${server_job}.gone"
    (until server_ended "$server_job"; do sleep @@WATCH@@; done; touch "$gone") > /dev/null 2>&1 &
    watcher=$!
    server_alive() { [[ ! -e "$gone" ]]; }
    server_log_tail() { echo "See $server_logs/log.out" >&2; }
}

detach() {
    kill "$watcher" 2>/dev/null || true
    if (( failed == 0 )) && (( @@CANCEL@@ )); then
        echo "Every eval of server job $server_job succeeded: cancelling it"
        scancel "$server_job"
    fi
    return "$failed"
}

mkdir -p "logs/${SLURM_JOB_ID}"
rmdir "$turn" 2>/dev/null || true  # left by an earlier run of a requeued job
groups=()
@@GROUPS@@
status=0
for pid in "${groups[@]}"; do
    wait "$pid" || status=1
done
exit "$status"
"""

class Server(NamedTuple):
    """A --serve-only job, and the commands to run against its server."""

    job: str
    evals: list[str]
    serial_evals: list[str]
    exclusive_evals: list[str]
    after: list[str] = ()


def render(
    *,
    servers: list[Server],
    server_logs: dict[str, str],
    image_commit: str,
    mounts: list[str],
    account: str,
    partition: str,
    time: str,
    job_name: str,
    parallel: int = 1,
    cancel_servers: bool = False,
    reservation: str | None = None,
    qos: str | None = None,
    variables: dict[str, str] | None = None,
) -> str:
    """The whole job script. `server_logs` maps each server's job id to its logs/<job id>/; `variables` are set for
    the eval commands. The job starts once every server job has started."""
    options = [
        f"--job-name={job_name}", f"--account={account}", f"--partition={partition}", f"--time={time}", "--nodes=1",
        "--dependency=after:" + ":".join(server.job for server in servers),
        "--output=logs/%j/log.out", "--error=logs/%j/log.err",
        *([f"--reservation={reservation}"] if reservation else []), *([f"--qos={qos}"] if qos else []),
    ]  # fmt: skip
    groups, commands = [], []
    for server in servers:
        steps = [f"    attach {server.job} {shlex.quote(server_logs[server.job])} || exit 1"]
        if server.evals or server.serial_evals:
            steps.append(run_calls(parallel, server.evals, server.serial_evals, first=len(commands) + 1))
        commands += [*server.evals, *server.serial_evals]
        if server.exclusive_evals:
            steps += ["take_turn", run_calls(1, [], server.exclusive_evals, first=len(commands) + 1), "end_turn"]
            commands += server.exclusive_evals
        if server.after:
            steps.append(after_calls(server.after))
        groups.append("\n".join(["(", "    failed=0", *steps, "    detach", ") &", "groups+=($!)"]))
    return (
        "\n".join(["#!/bin/bash", *(f"#SBATCH {option}" for option in options)])
        + "\n"
        + exports(**(variables or {}))
        + preamble(eval_edf(image_commit, mounts), commands, PENDING_URL, refusal="Not running anything")
        + fill(
            _SCRIPT,
            RUN_EVAL=run_eval_function(),
            SCHEDULE=SCHEDULE,
            POLL=str(HEALTH_POLL_SECONDS),
            WATCH=str(SERVER_WATCH_SECONDS),
            CANCEL=str(int(cancel_servers)),
            GROUPS="\n".join(groups),
        )
    )


def servers_of(
    evals: list[list[str]], serial_evals: list[list[str]], exclusive_evals: list[list[str]] = (), after: list[list[str]] = ()
) -> list[Server]:
    """The (job id, command) pairs of --eval, --serial-eval, --exclusive-eval and --after, by server, in the order the job ids
    first appear."""
    servers: dict[str, Server] = {}
    for kind, pairs in (("evals", evals), ("serial_evals", serial_evals), ("exclusive_evals", exclusive_evals), ("after", after)):
        for job, command in pairs:
            if not job.isdigit():
                raise ValueError(f"{job!r} is not the job id of a --serve-only job")
            getattr(servers.setdefault(job, Server(job, [], [], [], [])), kind).append(command)
    if not servers:
        raise ValueError("give at least one --eval, --serial-eval or --exclusive-eval")
    return list(servers.values())


def server_logs_of(job: str) -> str:
    """The logs/<job id>/ of a --serve-only job, in the run folder Slurm started it in."""
    shown = subprocess.run(["scontrol", "show", "job", "--oneliner", job], capture_output=True, text=True, check=False)
    found = re.search(r"\bWorkDir=(\S+)", shown.stdout)
    if shown.returncode or not found:
        raise RuntimeError(f"Slurm does not say where job {job} runs: {shown.stderr.strip() or 'no WorkDir'}")
    return os.path.join(found.group(1), "logs", job)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate against models served by job.py --serve-only jobs, from one node.")
    parser.add_argument(
        "--eval",
        dest="evals",
        nargs=2,
        action="append",
        default=[],
        metavar=("JOB_ID", "COMMAND"),
        help="A command to run against the server of that job, repeatable (up to --parallel at a time per server). "
        "The server's URL is $EVAL_API_BASE_URL.",
    )
    parser.add_argument(
        "--serial-eval",
        dest="serial_evals",
        nargs=2,
        action="append",
        default=[],
        metavar=("JOB_ID", "COMMAND"),
        help="Like --eval, but one at a time per server, after that server's --eval commands.",
    )
    parser.add_argument(
        "--exclusive-eval",
        dest="exclusive_evals",
        nargs=2,
        action="append",
        default=[],
        metavar=("JOB_ID", "COMMAND"),
        help="Like --serial-eval, but after that server's other commands and only while no other server runs its --exclusive-eval commands.",
    )
    parser.add_argument(
        "--after",
        nargs=2,
        action="append",
        default=[],
        metavar=("JOB_ID", "COMMAND"),
        help="A command to run once that server's evals are over, repeatable. No preflight, and its failure leaves the job's status.",
    )
    parser.add_argument("--parallel", type=int, default=1, metavar="N", help="Run up to N of the --eval commands at once against each server (default 1).")
    parser.add_argument("--cancel-servers", action="store_true", help="Cancel a server's job once every command against it has exited successfully (not a check of the scores).")
    parser.add_argument("--time", default="12:00:00", help="Time limit (default 12:00:00).")
    add_job_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.parallel < 1:
        parser.error("--parallel must be at least 1")
    try:
        servers = servers_of(args.evals, args.serial_evals, args.exclusive_evals, args.after)
    except ValueError as error:
        parser.error(str(error))
    user = getpass.getuser()
    job_name = args.job_name or f"eval-{user}"
    try:
        root = artifacts.artifacts_dir(args.artifacts_dir)
        serve_id = artifacts.model_serve_id(job_name, args.model_serve_id)
        server_logs = {server.job: server_logs_of(server.job) for server in servers}
    except (ValueError, RuntimeError, OSError) as error:
        parser.error(str(error))
    script = render(
        servers=servers,
        server_logs=server_logs,
        image_commit=checked_image_commit(args.eval_image_commit),
        mounts=[*DEFAULT_MOUNTS, *(held for path in (root, *args.mount) for held in mount_unless_held(path, user))],
        account=args.account or grp.getgrgid(os.getgid()).gr_name,
        partition=args.partition,
        time=args.time,
        job_name=job_name,
        parallel=args.parallel,
        cancel_servers=args.cancel_servers,
        reservation=args.reservation,
        qos=args.qos,
        variables={"ARTIFACTS_DIR": root},
    )
    return emit(script, job_name, os.path.join(root, serve_id), args)


if __name__ == "__main__":
    sys.exit(main())
