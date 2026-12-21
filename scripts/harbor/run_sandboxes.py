"""The OpenSandbox sandboxes of the runs in one results folder.

A runner that is killed outright (SIGKILL, which is what `scancel <job>.<step>` sends) cannot
delete its sandboxes. So each run writes its sandbox-run label into its results folder, and holds
a lock on the folder while it lives. The next run into the folder deletes what earlier ones left;
so does, without starting a run (OPENSANDBOX_API_KEY set, in the runner's environment):

    python -m scripts.harbor.run_sandboxes <out-dir>
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import os
import sys
from pathlib import Path
from typing import IO, List, Optional

LABELS_FILE = "sandbox_runs.txt"  # a line per run: <label> <server>
LOCK_FILE = "sandbox_runs.lock"
DELETE_TIMEOUT_SEC = 120


def lock(out_dir: Path) -> IO[str]:
    """The folder's lock, held until the returned file is closed or the process ends however it
    ends. Without it, a second run would delete the sandboxes of one that is still going."""
    handle = open(out_dir / LOCK_FILE, "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise SystemExit(f"error: another run is using {out_dir}")
    return handle


def record(out_dir: Path, label: str, server: str) -> None:
    with open(out_dir / LABELS_FILE, "a") as f:
        f.write(f"{label} {server}\n")


def delete_recorded(out_dir: Path, api_key: str) -> bool:
    """Deletes the sandboxes of every recorded run; call with the folder's lock held. A run whose
    sandboxes could not all be deleted stays recorded, and makes this False."""
    path = out_dir / LABELS_FILE
    if not path.exists():
        return True
    from scripts.common.opensandbox_sandbox import delete_run_sandboxes

    failed: List[str] = []
    for line in path.read_text().splitlines():
        label, server = line.split()
        try:
            deleted = asyncio.run(asyncio.wait_for(delete_run_sandboxes(label, server, api_key), DELETE_TIMEOUT_SEC))
        except Exception as exc:
            print(f"warning: could not delete sandboxes with sandbox-run={label}: {exc!r}", file=sys.stderr)
            failed.append(line)
            continue
        if deleted:
            print(f"Deleted {deleted} sandboxes an earlier run left behind (sandbox-run={label})", flush=True)
    path.write_text("".join(f"{line}\n" for line in failed))
    return not failed


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Delete the sandboxes left by the runs in a results folder.")
    parser.add_argument("out_dir", type=Path, help="The runs' --out-dir.")
    args = parser.parse_args(argv)
    if not (args.out_dir / LABELS_FILE).exists():
        parser.error(f"no {LABELS_FILE} in {args.out_dir}")
    api_key = os.environ.get("OPENSANDBOX_API_KEY") or parser.error("OPENSANDBOX_API_KEY is not set")
    with lock(args.out_dir):
        return 0 if delete_recorded(args.out_dir, api_key) else 1


if __name__ == "__main__":
    sys.exit(main())
