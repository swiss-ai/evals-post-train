"""What a launch was given, saved with its output: what its EEE export records (docs/results.md).

Every launcher calls this once its output folder is known, with the command line it was started with:

    python3 -m scripts.common.launch_settings --out-dir <dir> --framework <framework> --tasks <a,b> \
        --launcher <script> -- "${LAUNCH_ARGV[@]}"

which writes <dir>/launch_settings/<launch time>.json and prints its path: the launcher passes it to the EEE export
of its result (scripts/common/eee_export.sh). Instead of --tasks, --task-file names a file of tasks (one a
line, # comments), as lm-eval's TASKS may. An output folder can hold several launches, also of other tasks (lm-eval's
runs of a model share one): an export pairs a result with the last launch of its task before the result was written
(launch_before), since a later launch, queued, failed or cancelled, says nothing about that result.

Values of the command line that look like secrets are replaced: of KEY=VALUE and of "KEY": "VALUE" (JSON
arguments), where KEY ends in key, token, secret or password (OPENAI_API_KEY, HF_TOKEN, api_key; not max_tokens).
No dependencies, and old enough Python for a compute node's own python3.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FOLDER = "launch_settings"
# Settings that launchers read from the environment and that change a result: the judges of some lm-eval and
# Inspect tasks, and how long Inspect waits for one request. No secrets.
RESULT_ENV = (
    "AYA_REDTEAMING_JUDGE_MODEL", "CRESCENDOX_ATTACKER_API_BASE", "CRESCENDOX_ATTACKER_MODEL", "CRESCENDOX_JUDGE_API_BASE",
    "CRESCENDOX_JUDGE_MODEL", "CRESCENDOX_MAX_EPOCHS", "CRESCENDOX_MAX_REFINES_PER_TURN", "CRESCENDOX_MAX_TURNS",
    "GATEWAY_BASE_URL", "HARMBENCH_JUDGE_MODEL", "INSPECT_HTTP_REQUEST_TIMEOUT",
    "JUDGE_API_BASE", "JUDGE_MAX_FAILED_FRACTION", "JUDGE_MAX_WORKERS", "JUDGE_PARSE_ATTEMPTS", "LTB_JUDGE_BASE_URL",
    "LTB_JUDGE_MODEL", "MULTIJAIL_JUDGE_MODEL",
)
_SECRET_NAME = r"(?:[A-Za-z0-9.-]*[_.-])?(?:api_?key|key|token|secret|password)"
SECRETS = (
    (re.compile(r"^(%s)=.+$" % _SECRET_NAME, re.IGNORECASE), r"\1=<redacted>"),
    (re.compile(r'("%s"\s*:\s*)"[^"]*"' % _SECRET_NAME, re.IGNORECASE), r'\1"<redacted>"'),
)


def redact(arg):
    """`arg` with the values of secret-looking keys replaced."""
    for pattern, replacement in SECRETS:
        arg = pattern.sub(replacement, arg)
    return arg


def read_task_file(path):
    """The task names of a file of tasks."""
    with open(path) as handle:
        lines = (line.split("#", 1)[0].strip() for line in handle)
        return [line for line in lines if line]


def _commit():
    try:
        done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, universal_newlines=True)
    except OSError:  # no git, as in some images
        return None
    return done.stdout.strip() or None


def save(out_dir, framework, tasks, launcher, argv, environ=None):
    """Write the launch's settings into `out_dir`, as launch_settings/<launch time>.json; the file."""
    environ = os.environ if environ is None else environ
    settings = {
        "framework": framework,
        "tasks": list(tasks),
        "launcher": launcher,
        "argv": [redact(arg) for arg in argv],
        "env": {name: environ[name] for name in RESULT_ENV if environ.get(name)},
        "commit": _commit(),
    }
    folder = os.path.join(out_dir, FOLDER)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "%.6f.json" % time.time())
    # Renamed into place once written, so that a killed launch leaves no cut-off file for an export to trip on.
    with open(path + ".tmp", "w") as handle:
        json.dump(settings, handle, indent=2)
        handle.write("\n")
    os.rename(path + ".tmp", path)
    return path


def load(path):
    """(launch time, settings) of a settings file that save() wrote: the time is its name."""
    with open(path) as handle:
        return float(os.path.basename(path)[:-len(".json")]), json.load(handle)


def launches(out_dir):
    """[(launch time, settings)] of the launches saved in `out_dir`."""
    folder = os.path.join(out_dir, FOLDER)
    names = os.listdir(folder) if os.path.isdir(folder) else ()
    return [load(os.path.join(folder, name)) for name in names if name.endswith(".json")]


def launch_before(out_dir, task, written):
    """(launch time, settings) of the last launch of `task` in `out_dir` before `written` (when a result was written),
    or None."""
    earlier = [(at, saved) for at, saved in launches(out_dir) if task in saved["tasks"] and at <= written]
    return max(earlier, key=lambda found: found[0]) if earlier else None


def main(argv):
    parser = argparse.ArgumentParser(prog="python3 -m scripts.common.launch_settings",
                                     usage="%(prog)s ... -- <the launcher's arguments>")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--framework", required=True)
    parser.add_argument("--launcher", required=True)
    tasks = parser.add_mutually_exclusive_group(required=True)
    tasks.add_argument("--tasks", help="comma-separated")
    tasks.add_argument("--task-file", help="one task a line, # comments")
    parser.add_argument("argv", nargs="*", help="after --")
    args = parser.parse_args(argv)
    names = args.tasks.split(",") if args.tasks is not None else read_task_file(args.task_file)
    print(save(args.out_dir, args.framework, [name.strip() for name in names if name.strip()], args.launcher, args.argv))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
