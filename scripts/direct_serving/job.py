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
(unless one of those holds it: the evals read its tokenizer) and the artifacts dir (the same) are mounted, more
with `--mount`.

Print the job script (to submit it another way). scripts/direct_serving/job.sh runs this module from
its own pinned venv (the model-launch it needs; nothing to install by hand):

    scripts/direct_serving/job.sh --model <checkpoint dir> --nodes 2 \
        --environment containers/env_vllm_apertus2.toml --framework-args "..." \
        --eval 'scripts/inspect_ai/run_inspect_eval.sh --task gsm8k --model m --api-base-url "$EVAL_API_BASE_URL"'

`--submit` runs sbatch on it (on a cluster login node). eval_job.py evaluates against --serve-only jobs from a
job of its own; what the two share is in eval_steps.py.
"""

import argparse
import getpass
import grp
import os
import shlex
import sys
from pathlib import Path

from swiss_ai_model_launch.launchers import framework as ml_framework
from swiss_ai_model_launch.launchers.launch_args import FRAMEWORK_PORT, LaunchArgs
from swiss_ai_model_launch.launchers.topology import Topology

from scripts.common import artifacts, suites
from scripts.direct_serving.eval_steps import (
    DEFAULT_MOUNTS,
    HEALTH_POLL_SECONDS,
    REPO_ROOT,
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

# With more than one replica the evals talk to router.py on this port, which spreads them over the replicas.
ROUTER_PORT = 8090
ROUTER_PYTHON = "/opt/lm-eval-venv/bin/python"  # the eval image's: it has aiohttp
# Ray keeps the address of the cluster it started in `<temp dir>/ray/ray_current_cluster`, and vLLM finds its cluster
# there (`ray.init(address="auto")`). With a temp dir shared between jobs (TMPDIR on scratch) the file belongs to
# whichever job wrote it last, so a job that starts later on the same TMPDIR sends the first one's vLLM to the wrong
# cluster ("Failed to connect to Ray cluster"). One temp dir per job, on the node, keeps them apart.
RAY_TMPDIR_EXPORT = "export RAY_TMPDIR=/tmp/ray-${SLURM_JOB_ID}"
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
@@AFTER@@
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


def footer(
    evals: list[str], ready_timeout: int, parallel: int = 1, serial_evals: list[str] = (), replicas: int = 1, ranks: int = 1,
    after: list[str] = (),
) -> str:
    """`evals` run up to `parallel` at a time, then `serial_evals` one after another; numbered in that order.
    With neither, the job only serves. `after` runs once they are all over (after_calls)."""

    if evals or serial_evals:
        work = fill(_RUN_EVALS, SCHEDULE=SCHEDULE, EVALS=run_calls(parallel, evals, serial_evals), AFTER=after_calls(after))
    else:
        work = fill(_SERVE, PORT=str(server_port(replicas)), POLL=str(HEALTH_POLL_SECONDS))
    return fill(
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
    variables: dict[str, str] | None = None,
    after: list[str] = (),
) -> str:
    """The whole job script, `#SBATCH` header included. `variables` are set for its eval commands."""
    options = launch_args.to_sbatch_args(reservation=reservation)
    if qos:
        options.append(f"--qos={qos}")
    header = [f"#SBATCH {arg}" for arg in options]
    replicas = launch_args.topology.replicas
    return (
        "\n".join(["#!/bin/bash", *header])
        + "\n"
        + exports(**(variables or {}))
        + preamble(eval_edf(image_commit, mounts), [*evals, *serial_evals], f"http://127.0.0.1:{server_port(replicas)}/v1",
                   refusal="Not loading the model")
        + serving_half(launch_args)
        + footer(evals, ready_timeout, parallel, serial_evals, replicas, data_parallel_size(launch_args.framework_args), after)
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Serve a model in a Slurm job, and run evals against it in the same job or only serve it.",
    )
    parser.add_argument("--suite", help="A suite (e.g. apertus2/chonk/posttrain/sft): with --setup, how its model is served.")
    parser.add_argument("--setup", help="The suite's setup (or helper) to serve. What the command line names wins over it.")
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
        "--eval",
        dest="evals",
        action="append",
        default=[],
        metavar="COMMAND",
        help="A command to run against the server, repeatable (started in order, up to --parallel at a time). "
        "The server's URL is $EVAL_API_BASE_URL.",
    )
    parser.add_argument(
        "--serial-eval",
        dest="serial_evals",
        action="append",
        default=[],
        metavar="COMMAND",
        help="Like --eval, but run one at a time, after every --eval has finished (the heavy agentic or "
        "sandboxed ones, which are not run beside others).",
    )
    parser.add_argument(
        "--after",
        action="append",
        default=[],
        metavar="COMMAND",
        help="A command to run in the eval image once the evals are over, repeatable (a suite's EEE export). No "
        "preflight, and its failure leaves the job's status.",
    )
    parser.add_argument(
        "--serve-only",
        action="store_true",
        help="Run no evals: serve until scancel or the time limit, for evals in jobs of their own. The server's "
        "URL is written to logs/<job id>/endpoint_url in the run folder.",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        metavar="N",
        help="Run up to N of the --eval commands at once against the server (default: the setup's launch.parallel, "
        "else 1: one after another). They must not write to the same output directory.",
    )
    parser.add_argument("--time", help="Time limit: the load plus every eval, or the serving (HH:MM:SS; default: the setup's, else 04:00:00).")
    parser.add_argument(
        "--ready-timeout",
        type=int,
        default=3600,
        help="Seconds to wait for the server before giving up (default 3600).",
    )
    add_job_arguments(parser)
    return parser


def _apply_suite(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Fill what the command line left out from the suite's launch block, then the defaults."""
    if bool(args.suite) != bool(args.setup):
        parser.error("--suite and --setup go together")
    args.suite_name, args.suite_artifacts_dir = "", None
    if args.suite:
        try:
            suite = suites.load(args.suite)
            launch = suites.launch_for(suite, args.setup)
        except (ValueError, OSError) as error:
            parser.error(str(error))
        args.suite_name, args.suite_artifacts_dir = suite["name"], suite.get("artifacts_dir")
        args.model = args.model or launch["model_path"]
        args.environment = args.environment or launch["environment"]
        args.nodes = args.nodes or launch["nodes"]
        args.replicas = args.replicas or launch.get("replicas")
        args.time = args.time or launch["time"]
        args.parallel = args.parallel or launch.get("parallel")
        args.served_model_name = args.served_model_name or suites.served_name(suite, args.setup)
        args.framework_args = " ".join(filter(None, [launch["framework_args"], args.framework_args]))
        exports = "; ".join(f"export {name}={shlex.quote(value)}" for name, value in launch.get("env", {}).items())
        args.pre_launch_cmds = "; ".join(filter(None, [exports, launch["pre_launch_cmds"], args.pre_launch_cmds]))
    if not (args.model and args.environment):
        parser.error("--model and --environment are required without --suite and --setup")
    args.nodes = args.nodes or 1
    args.replicas = args.replicas or 1
    args.time = args.time or "04:00:00"
    args.parallel = args.parallel or 1


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    for flag, value in (("--parallel", args.parallel), ("--replicas", args.replicas)):
        if value is not None and value < 1:
            parser.error(f"{flag} must be at least 1")
    _apply_suite(args, parser)
    if args.serve_only == bool(args.evals or args.serial_evals):
        parser.error("give --serve-only, or at least one --eval or --serial-eval")
    args.pre_launch_cmds = "; ".join(filter(None, [RAY_TMPDIR_EXPORT, args.pre_launch_cmds]))
    user = getpass.getuser()
    served = args.served_model_name or os.path.basename(args.model.rstrip("/"))
    try:
        root = artifacts.artifacts_dir(args.artifacts_dir or args.suite_artifacts_dir, below=args.suite_name)
        serve_id = artifacts.model_serve_id(served, args.model_serve_id)
    except ValueError as error:
        parser.error(str(error))
    launch_args = build_launch_args(
        model=args.model,
        served_model_name=served,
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
    image_commit = checked_image_commit(args.eval_image_commit)
    script = render(
        launch_args,
        image_commit=image_commit,
        mounts=[
            *DEFAULT_MOUNTS,
            *mount_unless_held(args.model, user),
            *mount_unless_held(root, user),
            *args.mount,
        ],
        evals=args.evals,
        serial_evals=args.serial_evals,
        after=args.after,
        ready_timeout=args.ready_timeout,
        parallel=args.parallel,
        reservation=args.reservation,
        qos=args.qos,
        # An eval command that names no folder of its own writes into the serving job's.
        variables={"ARTIFACTS_DIR": root, "MODEL_SERVE_ID": serve_id},
    )
    return emit(script, launch_args.job_name, os.path.join(root, serve_id), args)


if __name__ == "__main__":
    sys.exit(main())
