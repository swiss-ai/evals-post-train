"""What a launch was given, saved with its output: what its EEE export records (docs/results.md).

Every launcher calls this once its output folder is known, with the command line it was started with:

    python3 -m scripts.common.launch_settings --out-dir <dir> --framework <framework> --tasks <a,b> \
        --launcher <script> -- "${LAUNCH_ARGV[@]}"

which writes <dir>/launch_settings/<launch time>.json. Instead of --tasks, --task-file names a file of tasks (one a
line, # comments), as lm-eval's TASKS may. An output folder can hold several launches, also of other tasks (lm-eval's
runs of a model share one): an export pairs a result with the last launch of its task before the result was written
(settings_before), since a later launch, queued, failed or cancelled, says nothing about that result.

Values of the command line that look like secrets are replaced: of KEY=VALUE and of "KEY": "VALUE" (JSON
arguments), where KEY ends in key, token, secret or password (OPENAI_API_KEY, HF_TOKEN, api_key; not max_tokens).
No dependencies, and old enough Python for a compute node's own python3.
"""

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
    "AYA_REDTEAMING_JUDGE_MODEL", "GATEWAY_BASE_URL", "HARMBENCH_JUDGE_MODEL", "INSPECT_HTTP_REQUEST_TIMEOUT",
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


def settings(framework, tasks, launcher, argv, environ=None):
    environ = os.environ if environ is None else environ
    return {
        "framework": framework,
        "tasks": tasks,
        "launcher": launcher,
        "argv": [redact(arg) for arg in argv],
        "env": {name: environ[name] for name in RESULT_ENV if environ.get(name)},
        "commit": _commit(),
    }


def save(out_dir, framework, tasks, launcher, argv, environ=None):
    """Write the launch's settings into `out_dir`, as launch_settings/<launch time>.json; the file. `tasks`: a list,
    or a comma-separated string."""
    if isinstance(tasks, str):
        tasks = [name.strip() for name in tasks.split(",") if name.strip()]
    folder = os.path.join(out_dir, FOLDER)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "%.6f.json" % time.time())
    # Renamed into place once written, so that a killed launch leaves no cut-off file for an export to trip on.
    with open(path + ".tmp", "w") as handle:
        json.dump(settings(framework, tasks, launcher, argv, environ), handle, indent=2)
        handle.write("\n")
    os.rename(path + ".tmp", path)
    return path


def launches(out_dir):
    """[(launch time, settings)] of the launches saved in `out_dir`."""
    folder = os.path.join(out_dir, FOLDER)
    found = []
    for name in os.listdir(folder) if os.path.isdir(folder) else ():
        if name.endswith(".json"):
            with open(os.path.join(folder, name)) as handle:
                found.append((float(name[:-len(".json")]), json.load(handle)))
    return found


def settings_before(out_dir, task, written):
    """The settings of the last launch of `task` in `out_dir` before `written` (when a result was written), or None."""
    earlier = [(at, saved) for at, saved in launches(out_dir) if task in saved["tasks"] and at <= written]
    return max(earlier, key=lambda found: found[0])[1] if earlier else None


def main(argv):
    usage = ("usage: python3 -m scripts.common.launch_settings --out-dir D --framework F (--tasks a,b | --task-file P) "
             "--launcher S -- <the launcher's arguments>")
    if "--" not in argv:
        print(usage, file=sys.stderr)
        return 2
    split = argv.index("--")
    flags, given = argv[:split], argv[split + 1:]
    values = dict(zip(flags[::2], flags[1::2]))
    names = {"--out-dir", "--framework", "--launcher"}
    if len(flags) != 8 or set(values) - names not in ({"--tasks"}, {"--task-file"}) or not names <= set(values):
        print(usage, file=sys.stderr)
        return 2
    tasks = values["--tasks"] if "--tasks" in values else read_task_file(values["--task-file"])
    save(values["--out-dir"], values["--framework"], tasks, values["--launcher"], given)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
