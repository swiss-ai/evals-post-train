"""Copy the Lean toolchain and the built libraries of a Lean project into a directory in memory.

Reading Mathlib from the shared filesystem makes the Lean server slow to start and to check, so
run_kimina.sbatch copies it onto the node once: <destination>/toolchain and <destination>/packages/<name>.

    python scripts/kimina/stage_lean.py <toolchain> <project> <destination>
"""

import concurrent.futures
import os
import shutil
import sys
import time
from pathlib import Path


def files_of(source: Path, target: Path):
    """The (source, target) pair of every file under `source`, with the target directories made."""
    for root, _, names in os.walk(source):
        directory = target / Path(root).relative_to(source)
        directory.mkdir(parents=True, exist_ok=True)
        for name in names:
            yield Path(root) / name, directory / name


def copy(pair) -> None:
    source, target = pair
    if source.is_symlink():
        os.symlink(os.readlink(source), target)
    else:
        shutil.copy2(source, target)


def main(toolchain: Path, project: Path, destination: Path) -> None:
    start = time.monotonic()
    libraries = sorted((project / ".lake" / "packages").glob("*/.lake/build/lib/lean"))
    if not libraries:
        sys.exit(f"No built Lean packages under {project}/.lake/packages")
    pairs = list(files_of(toolchain, destination / "toolchain"))
    for library in libraries:
        pairs += files_of(library, destination / "packages" / library.parents[3].name)
    with concurrent.futures.ThreadPoolExecutor(max_workers=64) as pool:
        list(pool.map(copy, pairs))
    print(f"Staged {len(pairs)} files into {destination} in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
