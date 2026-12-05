#!/usr/bin/env python3
"""One Slurm job that serves a model and runs evals against it, on the same nodes, or only serves it
(--serve-only) for evals in jobs of their own.

The model is served by model-launch's own job script (one `srun` step per node, Ray
across the nodes of a replica, so a model on several nodes works), with OpenTela, metrics
and telemetry off: nothing registers on the serving gateway. Only the end of that script
is ours. Where model-launch waits for the server to exit, this job waits for the server
to answer on the head node's localhost, runs each eval command in order as a step beside
the server, and ends:

    sbatch
    |- srun   model server(s)         model-launch's script
    '- srun   eval command 1, 2, ..   in the eval image, against http://127.0.0.1:8080/v1

Before the model loads, every eval command runs once with EVAL_PREFLIGHT=1 in the eval image
and stops after its own checks of arguments and keys (scripts/common/preflight.sh), so a missing
key fails the job in minutes, not after the server's half hour: the job ends with status 1 and
the model is never loaded. The evals call the server directly, so the gateway's 503s, rate limits and header timeout
never reach them, and the model is loaded once for all of them. Every eval command sees
the server's URL as $EVAL_API_BASE_URL. The job ends with status 1 if the server died or
any command failed, and the other commands still run.

The commands are the launchers of any framework here (lm-eval's launch_evaluations.sh,
run_inspect_eval.sh, run_harbor_eval.sh, run_evalscope_eval.sh, run_bfcl.sh, run_tau2_bench.sh):
all of them stop at EVAL_PREFLIGHT=1, which a command of your own must do too. Each runs with `bash -c`
from this checkout, with `sbatch` and `srun` that run in place (inline_slurm/), inside the
prebuilt eval image (docs/lm-eval-harness.md): the image of the last commit that changed what
it is built from, which CI published (.github/workflows/eval-image.yml). The job writes the
EDF that starts it; the checkout, the usual scratch directories and the model's directory
(unless one of those holds it: the evals read its tokenizer) and the suite's `results_dir` (the same) are mounted, more
with `--mount`.

Print the job script (to submit it another way). scripts/direct_serving/job.sh runs this module from
its own pinned venv (the model-launch it needs; nothing to install by hand):

    scripts/direct_serving/job.sh --model <checkpoint dir> --nodes 2 \
        --environment containers/env_vllm_apertus2.toml --framework-args "..." \
        --eval 'scripts/inspect_ai/run_inspect_eval.sh --task gsm8k --model m --api-base-url "$EVAL_API_BASE_URL"'

`--submit` runs sbatch on it (on a cluster login node).
"""

import argparse
import getpass
import grp
import json
import os
import re
import shlex
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

from swiss_ai_model_launch.launchers import framework as ml_framework
from swiss_ai_model_launch.launchers.launch_args import FRAMEWORK_PORT, LaunchArgs
from swiss_ai_model_launch.launchers.topology import Topology

from scripts.common import suites
from scripts.common.endpoints import endpoint

# With more than one replica the evals talk to router.py on this port, which spreads them over the replicas.
ROUTER_PORT = 8090
ROUTER_PYTHON = "/opt/lm-eval-venv/bin/python"  # the eval image's: it has aiohttp
HEALTH_POLL_SECONDS = 10
PREFLIGHT_TIMEOUT_SECONDS = 900

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGE_REPOSITORY = "swiss-ai/evals-post-train-eval"
REGISTRY = endpoint("ghcr")["registry"]  # configs/endpoints.json
# What the image is built from: the paths of .github/workflows/eval-image.yml. A commit
# that changes none of them runs in the image of the last one that did.
IMAGE_INPUTS = ("containers/Dockerfile.eval", "requirements", "scripts/harbor/fetch_chisel.sh", ".github/workflows/eval-image.yml")
# Runs an eval's command as its srun step: passes the step's SIGTERM on to all of its processes.
FORWARD_TERM = REPO_ROOT / "scripts" / "direct_serving" / "forward_term.sh"
# sbatch/srun that run in place, so lm-eval's launcher (which submits Slurm jobs) runs inline.
INLINE_SLURM_DIR = REPO_ROOT / "scripts" / "direct_serving" / "inline_slurm"
# Ray keeps the address of the cluster it started in `<temp dir>/ray/ray_current_cluster`, and vLLM finds its cluster
# there (`ray.init(address="auto")`). With a temp dir shared between jobs (TMPDIR on scratch) the file belongs to
# whichever job wrote it last, so a job that starts later on the same TMPDIR sends the first one's vLLM to the wrong
# cluster ("Failed to connect to Ray cluster"). One temp dir per job, on the node, keeps them apart.
RAY_TMPDIR_EXPORT = "export RAY_TMPDIR=/tmp/ray-${SLURM_JOB_ID}"
# What the eval image sees: this checkout, and the places runs read and write (as
# containers/env.toml mounts them).
DEFAULT_MOUNTS = (
    str(REPO_ROOT),
    "/users/${USER}",
    "/capstor/scratch/cscs/${USER}",
    "/iopsstor/scratch/cscs/${USER}",
)


def mount_unless_held(path: str, user: str) -> list[str]:
    """The directory itself, for the eval image, unless a default mount already holds it.

    The evals read the checkpoint's tokenizer and write their results (a suite's `results_dir`); the server's image
    mounts the whole store, the eval image does not, and what a container writes outside its mounts is gone when the
    job ends. Something that is not an absolute path (a Hugging Face model name) needs no mount.
    """
    path = path.rstrip("/")
    if not os.path.isabs(path):
        return []
    held = (mount.replace("${USER}", user).rstrip("/") for mount in DEFAULT_MOUNTS)
    return [] if any(path == mount or path.startswith(mount + "/") for mount in held) else [path]


def build_launch_args(
    *,
    model: str,
    served_model_name: str,
    nodes: int,
    replicas: int = 1,
    environment: str,
    framework: str,
    framework_args: str,
    account: str,
    partition: str,
    time: str,
    job_name: str,
    pre_launch_cmds: str = "",
) -> LaunchArgs:
    """model-launch's LaunchArgs for a server that registers on no gateway."""
    return LaunchArgs(
        job_name=job_name,
        served_model_name=served_model_name,
        account=account,
        partition=partition,
        topology=Topology(replicas=replicas, nodes_per_replica=nodes),
        time=time,
        environment=str(Path(environment).resolve()),
        framework=framework,
        # What model-launch's own launch puts in front of the caller's arguments.
        framework_args=(
            f"--model {shlex.quote(model)} "
            f"--served-model-name {shlex.quote(served_model_name)} "
            f"--host 0.0.0.0 {framework_args}"
        ).strip(),
        pre_launch_cmds=pre_launch_cmds,
        disable_opentela=True,
        disable_metrics=True,
        disable_dcgm_exporter=True,
        telemetry_endpoint=None,
    )


def eval_image_commit(repo_root: Path = REPO_ROOT) -> str:
    """The commit whose image these scripts run in: the last one that changed the image's inputs."""

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(repo_root), *args], capture_output=True, text=True, check=False)

    if git("rev-parse", "--is-shallow-repository").stdout.strip() == "true":
        raise RuntimeError(f"{repo_root} is a shallow clone, so the last commit that changed the eval image's inputs may be missing: name it with --eval-image-commit")
    result = git("log", "-1", "--format=%H", "--", *IMAGE_INPUTS)
    commit = result.stdout.strip()
    if result.returncode != 0 or not commit:
        raise RuntimeError(f"cannot tell which eval image {repo_root} runs in: {result.stderr.strip()}")
    return commit


def image_published(commit: str) -> bool | None:
    """Whether ghcr has the eval image of `commit` (an anonymous manifest request), or None
    when ghcr could not be asked."""
    try:
        with urllib.request.urlopen(
            f"https://{REGISTRY}/token?service={REGISTRY}&scope=repository:{IMAGE_REPOSITORY}:pull", timeout=15
        ) as response:
            token = json.load(response)["token"]
        request = urllib.request.Request(
            f"https://{REGISTRY}/v2/{IMAGE_REPOSITORY}/manifests/{commit}",
            method="HEAD",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.oci.image.index.v1+json, "
                "application/vnd.docker.distribution.manifest.list.v2+json",
            },
        )
        with urllib.request.urlopen(request, timeout=15):
            return True
    except urllib.error.HTTPError as error:
        return False if error.code == 404 else None
    except (OSError, ValueError, KeyError):  # URLError is an OSError
        return None


def check_eval_image(commit: str) -> None:
    """Raise when ghcr has no eval image of `commit`; warn when it could not be asked."""
    published = image_published(commit)
    if published is False:
        raise RuntimeError(
            f"{REGISTRY}/{IMAGE_REPOSITORY}:{commit} does not exist: push the commit that changed the "
            "image's inputs (CI builds it), or name another with --eval-image-commit."
        )
    if published is None:
        print(f"warning: could not check that the eval image {commit} exists", file=sys.stderr)


def eval_edf(image_commit: str, mounts: list[str]) -> str:
    """The EDF that starts the eval image of `image_commit`."""
    listed = ",\n".join(f'    "{mount}"' for mount in dict.fromkeys(mounts))
    return (
        f'image = "{REGISTRY}#{IMAGE_REPOSITORY}:{image_commit}"\n\n'
        f"mounts = [\n{listed}\n]\n\n"
        "writable = true\n\n"
        '[env]\nPMIX_MCA_psec = "native"\n\n'
        '[annotations]\ncom.hooks.cxi.enabled = "false"\n'
    )


def serving_half(launch_args: LaunchArgs) -> str:
    """model-launch's job script without its last section, which waits for the server
    to exit (ours waits for the evals)."""
    master = ml_framework.render_master(launch_args)
    their_footer = ml_framework._render_footer()
    if not master.endswith(f"{their_footer}\n"):
        # A model-launch whose footer changed: stop here rather than submit a job that
        # never runs the evals.
        raise RuntimeError(
            "the installed model-launch renders a job script whose last section is not the "
            "one this launcher replaces"
        )
    return master.removesuffix(f"{their_footer}\n")


def server_port(replicas: int) -> int:
    """The port the evals call: the server's own, or the router's in front of several replicas."""
    return FRAMEWORK_PORT if replicas == 1 else ROUTER_PORT


def data_parallel_size(framework_args: str) -> int:
    """The data-parallel ranks of one replica (the last --data-parallel-size wins, as vLLM reads it)."""
    words, size = shlex.split(framework_args), 1
    for number, word in enumerate(words):
        if word == "--data-parallel-size":
            size = int(words[number + 1])
        elif word.startswith("--data-parallel-size="):
            size = int(word.split("=", 1)[1])
    return size


def router_step(replicas: int, ranks: int) -> str:
    """The step that starts router.py on the head node, in front of every replica. It joins the pids the job
    cannot do without; its health answers once every replica's does."""
    if replicas == 1:
        return ""
    backends = " ".join(f"--backend http://$replica_{number}_head_ip:{FRAMEWORK_PORT}" for number in range(replicas))
    return (
        'srun --overlap --nodes=1 --ntasks=1 --nodelist="${nodes[0]}" --environment="$eval_edf" \\\n'
        f'    bash -c "cd {shlex.quote(str(REPO_ROOT))} && exec {ROUTER_PYTHON} -m scripts.direct_serving.router'
        f' --port {ROUTER_PORT} --ranks {ranks} {backends}" \\\n'
        '    > "logs/${SLURM_JOB_ID}/router.log" 2>&1 &\n'
        "critical_pids+=($!)\n"
    )


def _fill(template: str, **values: str) -> str:
    """`template` with each @@NAME@@ replaced, in one pass (a value is never re-expanded)."""
    return re.sub(r"@@(\w+)@@", lambda match: values[match.group(1)], template)


# run_eval, for both jobs. The caller defines server_alive, server_log_tail, nodes and eval_edf.
_RUN_EVAL = r"""failed=0

# run_eval <number> <command>: the command in the eval image on the head node, beside
# the server. Stopped if the server dies, which it would otherwise call until the time limit.
# Its output lines carry [eval <number>]: each stream goes through its own sed on a fifo, and the
# function waits for both seds, so no line comes after the "finished" line or is lost at the job's end.
run_eval() {
    echo "== eval $1: $2"
    local fifos eval_pid out_pid err_pid rc=0
    fifos=$(mktemp -d)
    mkfifo "$fifos/out" "$fifos/err"
    sed -u "s/^/[eval $1] /" < "$fifos/out" &
    out_pid=$!
    sed -u "s/^/[eval $1] /" < "$fifos/err" >&2 &
    err_pid=$!
    srun --overlap --nodes=1 --ntasks=1 --nodelist="${nodes[0]}" \
        --environment="$eval_edf" bash @@FORWARD_TERM@@ "$2" > "$fifos/out" 2> "$fifos/err" &
    eval_pid=$!
    while kill -0 "$eval_pid" 2>/dev/null; do
        if ! server_alive; then
            echo "The model server exited during eval $1; stopping it" >&2
            server_log_tail
            kill "$eval_pid" 2>/dev/null || true
            rc=1
            break
        fi
        sleep 5
    done
    local status=0
    wait "$eval_pid" || status=$?
    (( rc )) || rc=$status
    wait "$out_pid" "$err_pid" || true
    rm -rf "$fifos"
    echo "== eval $1 finished with code $rc at $(date)"
    return "$rc"
}

"""


# Raw text with @@NAME@@ marks, so it reads as bash. `nodes`, `critical_pids` and
# `health_checker_pid` come from model-launch's script above it.
_FOOTER = r"""
cleanup() {
    if [[ -n "$health_checker_pid" ]]; then
        kill "$health_checker_pid" 2>/dev/null || true
    fi
    if (( ${#critical_pids[@]} > 0 )); then
        kill "${critical_pids[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

server_alive() {
    local pid
    for pid in "${critical_pids[@]}"; do
        kill -0 "$pid" 2>/dev/null || return 1
    done
}

server_log_tail() {
    tail -n 60 "logs/${SLURM_JOB_ID}/replica_0.err" "logs/${SLURM_JOB_ID}/replica_0.out" >&2 || true
}

ready() {
    # Never through a proxy, and never blocking the loop that watches the server.
    curl -sf --noproxy '*' --max-time 5 @@HEALTH_URL@@ >/dev/null
}

@@ROUTER@@echo "Waiting for the model server on ${nodes[0]} (@@HEALTH_URL@@)"
waited=0
until ready; do
    if ! server_alive; then
        echo "The model server exited before it was ready:" >&2
        server_log_tail
        exit 1
    fi
    if (( waited >= @@READY_TIMEOUT@@ )); then
        echo "The model server was not ready after ${waited}s" >&2
        exit 1
    fi
    sleep @@POLL@@
    waited=$((waited + @@POLL@@))
done
echo "The model server is ready after ${waited}s"

@@RUN_EVAL@@@@WORK@@
"""


# What the job does once the server is ready: run the evals, or (--serve-only) publish the URL other jobs
# reach it at and keep serving until the server dies, `scancel` or the time limit.
_RUN_EVALS = r"""@@SCHEDULE@@
@@EVALS@@
exit "$failed"
"""

_SERVE = r"""url="http://${nodes[0]}:@@PORT@@/v1"
echo "$url" > "logs/${SLURM_JOB_ID}/endpoint_url"
echo "Serving at $url (also in $PWD/logs/${SLURM_JOB_ID}/endpoint_url) until scancel or the time limit"
while server_alive; do
    sleep @@POLL@@
done
echo "The model server exited:" >&2
server_log_tail
exit 1
"""


# The start of the job, before the model loads: every eval command runs once with EVAL_PREFLIGHT=1, in the eval
# image, and stops after its own checks of arguments and keys (scripts/common/preflight.sh), so a missing key
# fails the job in minutes, not after the server's half hour. The commands are also what the evals run later:
# one that does not stop would run its eval here, so each gets PREFLIGHT_TIMEOUT seconds (the image is pulled
# in the first one).
_PREFLIGHT = r"""
# The eval image's EDF, next to the job's logs (the job runs from its working directory).
eval_edf="$PWD/eval_image_${SLURM_JOB_ID}.toml"
cat > "$eval_edf" <<'EVAL_EDF_EOF'
@@EDF@@EVAL_EDF_EOF

export EVAL_API_BASE_URL=@@API_BASE_URL@@
# The runners send TARGET_API_KEY to --api-base-url and insist on one; this server has no
# auth, so any value will do. A key already set is kept, and judge keys are never touched.
export TARGET_API_KEY="${TARGET_API_KEY:-local}"

preflight_failed=0
# preflight <number> <command>
preflight() {
    echo "== preflight of eval $1: $2"
    EVAL_PREFLIGHT=1 timeout @@PREFLIGHT_TIMEOUT@@ srun --nodes=1 --ntasks=1 \
        --environment="$eval_edf" bash -c "$2" || {
        echo "Eval $1 failed its preflight (exit $?; 124 means it did not stop: does the runner source scripts/common/preflight.sh?)" >&2
        preflight_failed=1
    }
}
@@CHECKS@@
if (( preflight_failed )); then
    echo "@@REFUSAL@@: fix the above and submit again." >&2
    exit 1
fi
"""


# run_all <limit> <first number> <command>...: run_eval on each command, numbered from <first number> in order, at most
# <limit> at a time (their output lines carry [eval N]). Waits by polling the evals' own pids: `wait -n` would also
# return for the server's.
_SCHEDULE = r"""
eval_pids=()
# reap <limit>: wait until fewer than <limit> evals are running, recording the failures.
reap() {
    local pid alive
    while :; do
        alive=()
        for pid in ${eval_pids[@]+"${eval_pids[@]}"}; do
            if kill -0 "$pid" 2>/dev/null; then alive+=("$pid"); else wait "$pid" || failed=1; fi
        done
        eval_pids=(${alive[@]+"${alive[@]}"})
        (( ${#eval_pids[@]} < $1 )) && return 0
        sleep 2
    done
}
run_all() {
    local limit=$1 number=$(($2 - 1)) command
    shift 2
    for command in "$@"; do
        number=$((number + 1))
        reap "$limit"
        run_eval "$number" "$command" &
        eval_pids+=($!)
    done
    reap 1
}
"""


def eval_command(command: str) -> str:
    """`command` as an eval runs it: from the checkout, with the inline sbatch/srun first on PATH (and
    EVAL_INLINE_SLURM set, which tells lm-eval's launcher that its sbatch runs in place)."""
    return (f"cd {shlex.quote(str(REPO_ROOT))} && export EVAL_INLINE_SLURM=1 "
            f"PATH={shlex.quote(str(INLINE_SLURM_DIR))}:$PATH && {command}")


def preamble(
    edf: str, evals: list[str], replicas: int = 1, api_base_url: str | None = None, refusal: str = "Not loading the model"
) -> str:
    checks = "\n".join(
        f"preflight {number} {shlex.quote(eval_command(command))}" for number, command in enumerate(evals, start=1)
    )
    return _fill(
        _PREFLIGHT,
        EDF=edf,
        API_BASE_URL=shlex.quote(api_base_url or f"http://127.0.0.1:{server_port(replicas)}/v1"),
        REFUSAL=refusal,
        PREFLIGHT_TIMEOUT=str(PREFLIGHT_TIMEOUT_SECONDS),
        CHECKS=checks,
    )


def run_eval_function() -> str:
    return _fill(_RUN_EVAL, FORWARD_TERM=shlex.quote(str(FORWARD_TERM)))


def run_calls(parallel: int, evals: list[str], serial_evals: list[str], first: int = 1) -> str:
    """`evals` up to `parallel` at a time, then `serial_evals` one after another; numbered from `first` in that order."""

    def call(limit: int, number: int, commands: list[str]) -> str:
        return f"run_all {limit} {number} \\\n" + " \\\n".join(f"    {shlex.quote(eval_command(c))}" for c in commands)

    calls = [call(parallel, first, evals)] if evals else []
    if serial_evals:
        calls.append(call(1, first + len(evals), list(serial_evals)))
    return "\n".join(calls)


def footer(
    evals: list[str], ready_timeout: int, parallel: int = 1, serial_evals: list[str] = (), replicas: int = 1, ranks: int = 1
) -> str:
    """`evals` run up to `parallel` at a time, then `serial_evals` one after another; numbered in that order.
    With neither, the job only serves."""

    if evals or serial_evals:
        work = _fill(_RUN_EVALS, SCHEDULE=_SCHEDULE, EVALS=run_calls(parallel, evals, serial_evals))
    else:
        work = _fill(_SERVE, PORT=str(server_port(replicas)), POLL=str(HEALTH_POLL_SECONDS))
    return _fill(
        _FOOTER,
        HEALTH_URL=f"http://127.0.0.1:{server_port(replicas)}/health",
        ROUTER=router_step(replicas, ranks),
        RUN_EVAL=run_eval_function(),
        READY_TIMEOUT=str(ready_timeout),
        POLL=str(HEALTH_POLL_SECONDS),
        WORK=work,
    )


def render(
    launch_args: LaunchArgs,
    *,
    image_commit: str,
    mounts: list[str],
    evals: list[str],
    ready_timeout: int,
    parallel: int = 1,
    serial_evals: list[str] = (),
    reservation: str | None = None,
    qos: str | None = None,
) -> str:
    """The whole job script, `#SBATCH` header included."""
    options = launch_args.to_sbatch_args(reservation=reservation)
    if qos:
        options.append(f"--qos={qos}")
    header = [f"#SBATCH {arg}" for arg in options]
    replicas = launch_args.topology.replicas
    return (
        "\n".join(["#!/bin/bash", *header])
        + "\n"
        + preamble(eval_edf(image_commit, mounts), [*evals, *serial_evals], replicas)
        + serving_half(launch_args)
        + footer(evals, ready_timeout, parallel, serial_evals, replicas, data_parallel_size(launch_args.framework_args))
    )


# What stands for the servers' URLs while the eval-only job preflights its commands: they are not up yet.
PENDING_URL = "http://server-not-up-yet/v1"

# The eval-only job (--attach): one group per server job, side by side, each running its commands against the URL
# that server wrote (_SERVE). A server that ends stops its group's commands; the other groups go on.
_CLIENT = r"""
nodes=($(scontrol show hostnames "$SLURM_NODELIST"))
# lm-eval would else send the CSCS key to these servers: plain HTTP to another node, and they check none.
export OPENAI_API_KEY="${OPENAI_API_KEY:-local}"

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
# attach <server job id>: wait for its URL, then export it as $EVAL_API_BASE_URL and watch the job.
attach() {
    server_job=$1
    server_logs=@@LOGS@@/$server_job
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
groups=()
@@GROUPS@@
status=0
for pid in "${groups[@]}"; do
    wait "$pid" || status=1
done
exit "$status"
"""

# Seconds between two looks at whether a server's job is still there.
SERVER_WATCH_SECONDS = 60


def render_client(
    *,
    servers: list[dict],
    server_logs: str,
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
) -> str:
    """The script of a one-node job that runs evals against servers other jobs hold: `servers` is a list of
    {"job": its job id, "evals": [...], "serial_evals": [...]}, `server_logs` the directory their logs/ are in.
    It starts once every server job has started."""
    options = [
        f"--job-name={job_name}", f"--account={account}", f"--partition={partition}", f"--time={time}", "--nodes=1",
        "--dependency=after:" + ":".join(server["job"] for server in servers),
        "--output=logs/%j/log.out", "--error=logs/%j/log.err",
        *([f"--reservation={reservation}"] if reservation else []), *([f"--qos={qos}"] if qos else []),
    ]  # fmt: skip
    groups, commands, number = [], [], 1
    for server in servers:
        evals, serial = server["evals"], server["serial_evals"]
        groups.append(f"(\n    failed=0\n    attach {server['job']} || exit 1\n{run_calls(parallel, evals, serial, number)}\n    detach\n) &\ngroups+=($!)")
        commands += [*evals, *serial]
        number += len(evals) + len(serial)
    return (
        "\n".join(["#!/bin/bash", *(f"#SBATCH {option}" for option in options)])
        + "\n"
        + preamble(eval_edf(image_commit, mounts), commands, api_base_url=PENDING_URL, refusal="Not running anything")
        + _fill(
            _CLIENT,
            RUN_EVAL=run_eval_function(),
            SCHEDULE=_SCHEDULE,
            LOGS=shlex.quote(server_logs),
            POLL=str(HEALTH_POLL_SECONDS),
            WATCH=str(SERVER_WATCH_SECONDS),
            CANCEL=str(int(cancel_servers)),
            GROUPS="\n".join(groups),
        )
    )


class _Command(argparse.Action):
    """--eval and --serial-eval: they belong to the --attach before them, else to the job's own server."""

    def __call__(self, parser, namespace, value, option_string=None):
        target = namespace.servers[-1] if namespace.servers else vars(namespace)
        target[self.dest] = [*target[self.dest], value]


class _Attach(argparse.Action):
    def __call__(self, parser, namespace, value, option_string=None):
        if not value.isdigit():
            parser.error(f"--attach takes the job id of a --serve-only job, not {value!r}")
        namespace.servers = [*namespace.servers, {"job": value, "evals": [], "serial_evals": []}]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Serve a model in a Slurm job, and run evals against it in the same job or only serve it.",
    )
    parser.add_argument("--suite", help="A suite (e.g. apertus2/chonk/posttrain/sft): with --setup, how its model is served.")
    parser.add_argument("--setup", help="The suite's setup to serve. What the command line names wins over it.")
    parser.add_argument("--model", help="Checkpoint directory or model path the server loads.")
    parser.add_argument("--served-model-name", help="Name the server answers to (default: the setup's name, else the model's basename).")
    parser.add_argument("--nodes", type=int, help="Nodes of one replica (default: the setup's, else 1).")
    parser.add_argument(
        "--replicas",
        type=int,
        help="Servers of the model, each on --nodes nodes (default: the setup's, else 1). With more than one, "
        "the evals reach them through router.py.",
    )
    parser.add_argument("--environment", help="EDF of the serving image.")
    parser.add_argument("--framework", default="vllm", help="Serving framework (default vllm).")
    parser.add_argument("--framework-args", default="", help="Extra arguments for the serving command, after the setup's.")
    parser.add_argument("--pre-launch-cmds", default="", help="A shell command every serving node runs before the server starts.")
    parser.add_argument(
        "--eval-image-commit",
        help="Commit of the eval image the commands run in (default: the last commit here that "
        "changed what the image is built from).",
    )
    parser.add_argument(
        "--mount",
        action="append",
        default=[],
        help="A directory to mount in the eval image besides the defaults, repeatable.",
    )
    parser.add_argument(
        "--eval",
        dest="evals",
        action=_Command,
        default=[],
        metavar="COMMAND",
        help="A command to run against the server, repeatable (started in order, up to --parallel at a time). "
        "The server's URL is $EVAL_API_BASE_URL.",
    )
    parser.add_argument(
        "--serial-eval",
        dest="serial_evals",
        action=_Command,
        default=[],
        metavar="COMMAND",
        help="Like --eval, but run one at a time, after every --eval has finished (the heavy agentic or "
        "sandboxed ones, which are not run beside others).",
    )
    parser.add_argument(
        "--attach",
        dest="servers",
        action=_Attach,
        default=[],
        metavar="JOB_ID",
        help="Serve nothing: a one-node job that runs the --eval and --serial-eval commands after it against the "
        "server of that --serve-only job. Repeatable, one group of commands per server; the groups run side by side.",
    )
    parser.add_argument(
        "--cancel-servers",
        action="store_true",
        help="With --attach: cancel a server's job once every command against it has succeeded.",
    )
    parser.add_argument(
        "--serve-only",
        action="store_true",
        help="Run no evals: serve until scancel or the time limit, for evals in jobs of their own. The server's "
        "URL is written to logs/<job id>/endpoint_url in --workdir.",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        metavar="N",
        help="Run up to N of the --eval commands at once against the server (default: the setup's launch.parallel, "
        "else 1: one after another). They must not write to the same output directory.",
    )
    parser.add_argument("--account", help="Slurm account (default: your primary group).")
    parser.add_argument("--partition", default="normal")
    parser.add_argument("--reservation")
    parser.add_argument("--qos", help="Slurm QOS, e.g. highprio (with --partition highprio).")
    parser.add_argument("--time", help="Time limit: the load plus every eval, or the serving (HH:MM:SS; default: the setup's, else 04:00:00).")
    parser.add_argument("--job-name", help="Slurm job name (default: serve-eval-<user>).")
    parser.add_argument(
        "--ready-timeout",
        type=int,
        default=3600,
        help="Seconds to wait for the server before giving up (default 3600).",
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="sbatch the script from --workdir instead of printing it.",
    )
    parser.add_argument(
        "--workdir",
        default=str(Path.home() / ".sml"),
        help="Where --submit writes the script and the job's logs/ go (default ~/.sml).",
    )
    return parser


def _apply_suite(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Fill what the command line left out from the suite's launch block, then the defaults."""
    if bool(args.suite) != bool(args.setup):
        parser.error("--suite and --setup go together")
    args.results_dir = None
    if args.suite:
        try:
            suite = suites.load(args.suite)
            launch = suites.launch_for(suite, args.setup)
        except (ValueError, OSError) as error:
            parser.error(str(error))
        args.results_dir = suite.get("results_dir")
        args.model = args.model or launch["model_path"]
        args.environment = args.environment or launch["environment"]
        args.nodes = args.nodes or launch["nodes"]
        args.replicas = args.replicas or launch.get("replicas")
        args.time = args.time or launch["time"]
        args.parallel = args.parallel or launch.get("parallel")
        args.served_model_name = args.served_model_name or args.setup
        args.framework_args = " ".join(filter(None, [launch["framework_args"], args.framework_args]))
        exports = "; ".join(f"export {name}={shlex.quote(value)}" for name, value in launch.get("env", {}).items())
        args.pre_launch_cmds = "; ".join(filter(None, [exports, launch["pre_launch_cmds"], args.pre_launch_cmds]))
    if not (args.model and args.environment):
        parser.error("--model and --environment are required without --suite and --setup")
    args.nodes = args.nodes or 1
    args.replicas = args.replicas or 1
    args.time = args.time or "04:00:00"
    args.parallel = args.parallel or 1


def _client_script(args: argparse.Namespace, parser: argparse.ArgumentParser) -> tuple[str, str]:
    """The eval-only job of --attach, and its name."""
    serving = ("suite", "setup", "model", "served_model_name", "nodes", "replicas", "environment", "serve_only")
    given = [f"--{name.replace('_', '-')}" for name in serving if getattr(args, name)]
    if given:
        parser.error(f"--attach serves nothing: drop {', '.join(given)}")
    if args.evals or args.serial_evals:
        parser.error("with --attach, every --eval and --serial-eval comes after the --attach of its server")
    if any(not (server["evals"] or server["serial_evals"]) for server in args.servers):
        parser.error("every --attach needs at least one --eval or --serial-eval after it")
    user = getpass.getuser()
    job_name = args.job_name or f"eval-{user}"
    try:
        image_commit = args.eval_image_commit or eval_image_commit()
        check_eval_image(image_commit)
    except RuntimeError as error:
        sys.exit(str(error))
    script = render_client(
        servers=args.servers,
        server_logs=str(Path(args.workdir).resolve() / "logs"),
        image_commit=image_commit,
        mounts=[*DEFAULT_MOUNTS, *(held for path in args.mount for held in mount_unless_held(path, user))],
        account=args.account or grp.getgrgid(os.getgid()).gr_name,
        partition=args.partition,
        time=args.time or "12:00:00",
        job_name=job_name,
        parallel=args.parallel or 1,
        cancel_servers=args.cancel_servers,
        reservation=args.reservation,
        qos=args.qos,
    )
    return script, job_name


def _emit(script: str, job_name: str, args: argparse.Namespace) -> int:
    """Print the job script, or with --submit sbatch it from --workdir (--parsable: stdout is the job id)."""
    if not args.submit:
        sys.stdout.write(script)
        return 0
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    path = workdir / f"job_{job_name}.sh"
    path.write_text(script)
    path.chmod(0o755)
    return subprocess.run(["sbatch", "--parsable", "--chdir", str(workdir), str(path)], check=False).returncode


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    for flag, value in (("--parallel", args.parallel), ("--replicas", args.replicas)):
        if value is not None and value < 1:
            parser.error(f"{flag} must be at least 1")
    if args.servers:
        return _emit(*_client_script(args, parser), args)
    if args.cancel_servers:
        parser.error("--cancel-servers goes with --attach")
    _apply_suite(args, parser)
    if args.serve_only == bool(args.evals or args.serial_evals):
        parser.error("give --serve-only, or at least one --eval or --serial-eval")
    args.pre_launch_cmds = "; ".join(filter(None, [RAY_TMPDIR_EXPORT, args.pre_launch_cmds]))
    user = getpass.getuser()
    launch_args = build_launch_args(
        model=args.model,
        served_model_name=args.served_model_name or os.path.basename(args.model.rstrip("/")),
        nodes=args.nodes,
        replicas=args.replicas,
        environment=args.environment,
        framework=args.framework,
        framework_args=args.framework_args,
        account=args.account or grp.getgrgid(os.getgid()).gr_name,
        partition=args.partition,
        time=args.time,
        job_name=args.job_name or f"serve-eval-{user}",
        pre_launch_cmds=args.pre_launch_cmds,
    )
    try:
        image_commit = args.eval_image_commit or eval_image_commit()
        check_eval_image(image_commit)
    except RuntimeError as error:
        sys.exit(str(error))
    script = render(
        launch_args,
        image_commit=image_commit,
        mounts=[
            *DEFAULT_MOUNTS,
            *mount_unless_held(args.model, user),
            *mount_unless_held(args.results_dir or "", user),
            *args.mount,
        ],
        evals=args.evals,
        serial_evals=args.serial_evals,
        ready_timeout=args.ready_timeout,
        parallel=args.parallel,
        reservation=args.reservation,
        qos=args.qos,
    )
    if args.submit and args.results_dir:
        Path(args.results_dir).mkdir(parents=True, exist_ok=True)  # a mount whose source is missing fails the job at start
    return _emit(script, launch_args.job_name, args)


if __name__ == "__main__":
    sys.exit(main())
