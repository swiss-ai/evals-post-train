"""What the jobs of job.py (serves a model) and eval_job.py (evaluates against served models) share: the eval
image, and the bash that preflights eval commands and runs them in it. No model-launch here, so eval_job.py
needs no venv."""

import json
import os
import re
import shlex
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Iterable
from pathlib import Path

from scripts.common.endpoints import endpoint

PREFLIGHT_TIMEOUT_SECONDS = 900
HEALTH_POLL_SECONDS = 10

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGE_REPOSITORY = "swiss-ai/evals-post-train-eval"
REGISTRY = endpoint("ghcr")["registry"]  # configs/endpoints.json
# What the image is built from: the paths of .github/workflows/eval-image.yml. A commit
# that changes none of them runs in the image of the last one that did.
# The pins of the repositories jobs fetch (scripts/common/pinned_repo.sh) are not: the image has none of them.
IMAGE_INPUTS = ("containers/Dockerfile.eval", "containers/eval-image-inputs.txt", "requirements", ":(exclude)requirements/lm-eval-harness.txt", ":(exclude)requirements/apertus2.txt", "scripts/harbor/fetch_chisel.sh", ".github/workflows/eval-image.yml")
# Runs an eval's command as its srun step: passes the step's SIGTERM on to all of its processes.
FORWARD_TERM = REPO_ROOT / "scripts" / "direct_serving" / "forward_term.sh"
# sbatch/srun that run in place, so lm-eval's launcher (which submits Slurm jobs) runs inline.
INLINE_SLURM_DIR = REPO_ROOT / "scripts" / "direct_serving" / "inline_slurm"
# What the eval image sees: this checkout, and the places runs read and write (as
# containers/env.toml mounts them).
DEFAULT_MOUNTS = (
    str(REPO_ROOT),
    "/users/${USER}",
    "/capstor/scratch/cscs/${USER}",
    "/iopsstor/scratch/cscs/${USER}",
)


def mount_unless_held(path: str, user: str, extra_held: Iterable[str] = ()) -> list[str]:
    """The directory itself, for the eval image, unless a default mount already holds it.

    The evals read the checkpoint's tokenizer and write their results (under the artifacts dir); the server's image
    mounts the whole store, the eval image does not, and what a container writes outside its mounts is gone when the
    job ends. Something that is not an absolute path (a Hugging Face model name) needs no mount.
    """
    if not os.path.isabs(path):
        return []
    if ":" in path:
        return [path]
    path = os.path.normpath(path).rstrip("/")
    if not path:
        return []
    held = (os.path.normpath(mount.replace("${USER}", user)).rstrip("/") for mount in (*DEFAULT_MOUNTS, *extra_held))
    return [] if any(path == mount or path.startswith(mount + "/") for mount in held) else [path]


def eval_mounts(user: str, *paths: str) -> list[str]:
    """Mounts for the eval image: DEFAULT_MOUNTS, $SCRATCH when outside them (e.g. Beverin's /ritom),
    and each extra path not already held by those."""
    base = list(DEFAULT_MOUNTS)
    raw_scratch = os.environ.get("SCRATCH", "")
    if os.path.isabs(raw_scratch) and ":" not in raw_scratch:
        scratch = os.path.normpath(raw_scratch).rstrip("/")
        if scratch not in ("", "/tmp"):
            base.extend(mount_unless_held(scratch, user))
    return [*base, *(held for path in paths for held in mount_unless_held(path, user, base))]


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


def fill(template: str, **values: str) -> str:
    """`template` with each @@NAME@@ replaced, in one pass (a value is never re-expanded)."""
    return re.sub(r"@@(\w+)@@", lambda match: values[match.group(1)], template)


# run_eval, which counts into `failed`. The script around it defines server_alive, server_log_tail, nodes and eval_edf.
_RUN_EVAL = r"""failed=0

# run_eval <number> <command>: the command in the eval image on the head node, beside
# the server. Not started against a server that is gone, and stopped if it dies, which it would otherwise call until the time limit.
# Its output lines carry [eval <number>]: each stream goes through its own sed on a fifo, and the
# function waits for both seds, so no line comes after the "finished" line or is lost at the job's end.
# Both fifos are opened here (descriptors 3 and 4) before the step starts: a step killed before it had
# opened them itself would leave the seds, and this function, waiting for a writer forever.
run_eval() {
    if ! server_alive; then
        echo "== eval $1 does not run, the model server has exited: $2" >&2
        return 1
    fi
    echo "== eval $1: $2"
    local fifos eval_pid out_pid err_pid rc=0
    fifos=$(mktemp -d)
    mkfifo "$fifos/out" "$fifos/err"
    sed -u "s/^/[eval $1] /" < "$fifos/out" &
    out_pid=$!
    sed -u "s/^/[eval $1] /" < "$fifos/err" >&2 &
    err_pid=$!
    exec 3> "$fifos/out" 4> "$fifos/err"
    srun --overlap --nodes=1 --ntasks=1 --nodelist="${nodes[0]}" \
        --environment="$eval_edf" bash @@FORWARD_TERM@@ "$2" >&3 2>&4 3>&- 4>&- &
    eval_pid=$!
    exec 3>&- 4>&-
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


# The start of both jobs (before a serving job loads its model): every eval command runs once with EVAL_PREFLIGHT=1, in the eval
# image, and stops after its own checks of arguments and keys (scripts/common/preflight.sh), so a missing key
# fails the job in minutes, not after the server's half hour. The commands are also what the evals run later:
# one that does not stop would run its eval here, so each gets PREFLIGHT_TIMEOUT seconds (the image is pulled
# in the first one).
_PREFLIGHT = r"""
# The eval image's EDF, with the job's logs (the job runs from its run folder).
mkdir -p "logs/${SLURM_JOB_ID}"
eval_edf="$PWD/logs/${SLURM_JOB_ID}/eval_image.toml"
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
SCHEDULE = r"""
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


def preamble(edf: str, evals: list[str], api_base_url: str, refusal: str) -> str:
    """The top of a job script: write the eval image's EDF and run every command's preflight."""
    checks = "\n".join(
        f"preflight {number} {shlex.quote(eval_command(command))}" for number, command in enumerate(evals, start=1)
    )
    return fill(
        _PREFLIGHT,
        EDF=edf,
        API_BASE_URL=shlex.quote(api_base_url),
        REFUSAL=refusal,
        PREFLIGHT_TIMEOUT=str(PREFLIGHT_TIMEOUT_SECONDS),
        CHECKS=checks,
    )


def run_eval_function() -> str:
    return fill(_RUN_EVAL, FORWARD_TERM=shlex.quote(str(FORWARD_TERM)))


def run_calls(parallel: int, evals: list[str], serial_evals: list[str], first: int = 1) -> str:
    """`evals` up to `parallel` at a time, then `serial_evals` one after another; numbered from `first` in that order."""

    def call(limit: int, number: int, commands: list[str]) -> str:
        return f"run_all {limit} {number} \\\n" + " \\\n".join(f"    {shlex.quote(eval_command(c))}" for c in commands)

    calls = [call(parallel, first, evals)] if evals else []
    if serial_evals:
        calls.append(call(1, first + len(evals), list(serial_evals)))
    return "\n".join(calls)


def checked_image_commit(commit: str | None) -> str:
    """The eval image's commit (`commit`, else this checkout's), once ghcr has it; exits with the reason else."""
    try:
        commit = commit or eval_image_commit()
        check_eval_image(commit)
    except RuntimeError as error:
        sys.exit(str(error))
    return commit


def add_job_arguments(parser) -> None:
    """The options both jobs take: where in Slurm the job goes, its eval image, and what to do with the script."""
    parser.add_argument("--account", help="Slurm account (default: your primary group).")
    parser.add_argument("--partition", default="normal")
    parser.add_argument("--reservation")
    parser.add_argument("--qos", help="Slurm QOS, e.g. highprio (with --partition highprio).")
    parser.add_argument("--job-name", help="Slurm job name (default: serve-eval-<user>, or eval-<user> for eval_job.py).")
    parser.add_argument(
        "--eval-image-commit",
        help="Commit of the eval image the commands run in (default: the last commit here that "
        "changed what the image is built from).",
    )
    parser.add_argument("--mount", action="append", default=[], help="A directory to mount in the eval image besides the defaults, repeatable.")
    parser.add_argument("--submit", action="store_true", help="sbatch the script from the job's run folder instead of printing it.")
    parser.add_argument(
        "--artifacts-dir",
        help="Where the run folder <artifacts dir>/<model serve id>/ goes (default: ARTIFACTS_DIR, "
        "else $SCRATCH/evals-post-train/artifacts, else <repo>/artifacts; scripts/common/artifacts.py). Mounted in the eval image.",
    )
    parser.add_argument("--model-serve-id", help="The run folder's name (default: MODEL_SERVE_ID, else the served model name; for eval_job.py the job name).")


def exports(**variables: str) -> str:
    """The lines that set `variables` for a job script's commands."""
    return "".join(f"export {name}={shlex.quote(value)}\n" for name, value in variables.items())


def emit(script: str, job_name: str, run_dir: str, args) -> int:
    """Print the job script, or with --submit sbatch it from the run folder, which then holds the job's
    logs/<job id>/ with the submitted script (--parsable: stdout is the job id)."""
    if not args.submit:
        sys.stdout.write(script)
        return 0
    logs = Path(run_dir, "logs")
    logs.mkdir(parents=True, exist_ok=True)
    path = Path(run_dir, f"job_{job_name}.sh")
    path.write_text(script)
    path.chmod(0o755)
    done = subprocess.run(["sbatch", "--parsable", "--chdir", run_dir, str(path)], stdout=subprocess.PIPE, text=True, check=False)
    sys.stdout.write(done.stdout or "")
    job_id = (done.stdout or "").strip().split(";")[0]
    if done.returncode == 0 and job_id.isdigit():
        (logs / job_id).mkdir(exist_ok=True)
        path.replace(logs / job_id / "job.sh")  # sbatch has its own copy
        print(f"logs: {logs / job_id}", file=sys.stderr)
    return done.returncode
