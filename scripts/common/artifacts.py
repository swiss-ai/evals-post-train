"""Where a run's files go: everything of one served model in one folder,

    <artifacts dir>/<model serve id>/logs/<job id>/               Slurm output, serving logs, job scripts
    <artifacts dir>/<model serve id>/results/<framework>/<run>/   each framework's own output

The artifacts dir is --artifacts-dir or ARTIFACTS_DIR, else $SCRATCH/evals-post-train/artifacts, else
<repo>/artifacts. The model serve id is --model-serve-id or MODEL_SERVE_ID, else the name the model is served
under, so a rerun finds its earlier output and resumes.

The runners hand their flags over in the environment and eval what this prints:

    OUT=$(python3 -m scripts.common.artifacts "$SERVED_NAME") || exit 1; eval "$OUT"

It exports ARTIFACTS_DIR and MODEL_SERVE_ID (a job the runner submits then uses the same folder) and sets RUN_DIR.
No dependencies, and old enough Python for a compute node's own python3.
"""

import os
import re
import shlex
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# What Slurm writes of a job, relative to the run folder (Slurm creates logs/<job id>/).
SLURM_OUTPUT = "logs/%j/%x.out"
SLURM_ERROR = "logs/%j/%x.err"


def artifacts_dir(chosen=None, below=""):
    """The artifacts dir, absolute: `chosen` (a flag, a suite's), else ARTIFACTS_DIR, else the default; `below` names a
    folder under the latter two (a suite without a dir of its own). Warns when it is in the home directory."""
    if os.environ.get("LOGS_ROOT"):
        raise ValueError("LOGS_ROOT is gone: set ARTIFACTS_DIR (or --artifacts-dir) instead, and unset LOGS_ROOT")
    path = chosen
    if not path:
        scratch = os.environ.get("SCRATCH")
        default = Path(scratch, "evals-post-train", "artifacts") if scratch else REPO_ROOT / "artifacts"
        path = os.path.join(os.environ.get("ARTIFACTS_DIR") or str(default), below)
    path = os.path.abspath(path)
    home = os.path.expanduser("~")
    if os.path.isabs(home) and (os.path.realpath(path) + os.sep).startswith(os.path.realpath(home) + os.sep):
        print("warning: the artifacts dir %s is in your home directory, which is small: prefer scratch or the store "
              "(ARTIFACTS_DIR, --artifacts-dir)" % path, file=sys.stderr)
    return path


def model_serve_id(served_name, chosen=None):
    """The run folder's name: `chosen`, else MODEL_SERVE_ID, else the served model name (of a checkpoint path, its last
    part), with what a folder name should not hold replaced."""
    name = chosen or os.environ.get("MODEL_SERVE_ID") or served_name
    if os.path.isabs(name):
        name = os.path.basename(name.rstrip("/"))
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", name)
    if not safe.strip(".-"):
        raise ValueError("no folder name in the model serve id %r: give --model-serve-id" % name)
    return safe


def main(argv):
    if len(argv) != 1:
        print("usage: python3 -m scripts.common.artifacts <served model name>", file=sys.stderr)
        return 2
    try:
        root, serve_id = artifacts_dir(), model_serve_id(argv[0])
    except ValueError as error:
        print("error: %s" % error, file=sys.stderr)
        return 1
    print("export ARTIFACTS_DIR=%s MODEL_SERVE_ID=%s" % (shlex.quote(root), shlex.quote(serve_id)))
    print("RUN_DIR=%s" % shlex.quote(os.path.join(root, serve_id)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
