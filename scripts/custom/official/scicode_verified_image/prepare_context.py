"""Build context of SciCode-Verified's grading image, exactly as EvalScope's scicode_verified adapter assembles it
(SciCodeVerifiedAdapter.load at the commit in requirements/scicode-verified_official.commit), from public sources only:

  Dockerfile        the adapter's DOCKERFILE constant (python:3.12-slim with python:3.11 copied in; /opt/env2024 and
                    /opt/env2025 with their pinned numpy/scipy; /workspace with the files below; PYTHONPATH=/workspace)
  process_data.py   evalscope/benchmarks/scicode/docker/ of that commit (the adapter's SCICODE_DOCKER_DIR)
  test_util.py      the same
  test_data.h5      test_data_cleaned.h5 of shhu2001/SciCode-Verified at the pinned revision; its md5 is checked against
                    the one the adapter records in every output line (dataset_info.test_data_cleaned_h5_md5)

The image built from it is what the adapter's Docker sandbox runs; scripts/custom/official/scicode_verified.py
--sandbox opensandbox runs it on OpenSandbox (amd64), since the OpenSandbox server cannot build images.
  python prepare_context.py <evalscope checkout at the pinned commit> <out dir>
"""
import ast
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

DATASET = "shhu2001/SciCode-Verified"
REVISION = "eea11a866be6860725258702b39ef8651ed26abd"   # = DATASET_REVISION of scripts/custom/official/scicode_verified.py
H5_MD5 = "2b41a7df40ddc23ce651ec05b8ecb6f8"            # test_data_cleaned.h5 at REVISION


def dockerfile(adapter: Path) -> str:
    """The adapter's DOCKERFILE string, read from its source without importing EvalScope."""
    for node in ast.parse(adapter.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "DOCKERFILE" for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit(f"no DOCKERFILE in {adapter}")


def main(checkout: str, out: str) -> None:
    src, dst = Path(checkout) / "evalscope" / "benchmarks", Path(out)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "Dockerfile").write_text(dockerfile(src / "scicode_verified" / "scicode_verified_adapter.py"))
    for name in ("process_data.py", "test_util.py"):
        shutil.copyfile(src / "scicode" / "docker" / name, dst / name)
    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/test_data_cleaned.h5"
    md5 = hashlib.md5()
    with urllib.request.urlopen(url, timeout=600) as r, open(dst / "test_data.h5", "wb") as f:
        while chunk := r.read(1 << 22):
            md5.update(chunk)
            f.write(chunk)
    if md5.hexdigest() != H5_MD5:
        raise SystemExit(f"test_data_cleaned.h5 md5 {md5.hexdigest()} != {H5_MD5}")
    print(f"context in {dst}: " + ", ".join(sorted(p.name for p in dst.iterdir())))


if __name__ == "__main__":
    main(*sys.argv[1:3])
