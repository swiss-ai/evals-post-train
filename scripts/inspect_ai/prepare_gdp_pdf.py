#!/usr/bin/env python3
"""Prepare GDP.pdf per-page OCR text with pinned LiteParse 2.5.0 + Tesseract eng.

Run once (e.g., on a CPU node or login node in an environment with `liteparse==2.5.0`
and `huggingface_hub` / `pandas` / `pyarrow`) to generate `<out-dir>/texts.jsonl`, then
pass `-T prepared_texts=<out-dir>/texts.jsonl` (or export `GDP_PDF_TEXTS`) to
`scripts/inspect_ai/tasks/gdp_pdf.py`.

Resumable: tasks already present in `<out-dir>/texts.jsonl` are skipped.

Example:
    python scripts/inspect_ai/prepare_gdp_pdf.py --out-dir /capstor/.../gdp_pdf_prepared
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from importlib.metadata import version as pkg_version
from pathlib import Path

from scripts.inspect_ai.tasks.gdp_pdf import (
    EXPECTED_TASKS,
    HF_REPO,
    HF_REVISION,
    PARQUET_FILENAME,
    PARQUET_SHA256,
)

LITEPARSE_VERSION = "2.5.0"
TESSDATA_COMMIT = "e12c65a95694e0c8b023446c8e0f1c51672b6b30"
TESSDATA_URL = f"https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/{TESSDATA_COMMIT}/eng.traineddata"
TESSDATA_SHA256 = "8280aed0782fe27257a68ea10fe7ef324ca0f8d85bd2fd145d1c2b560bcb66ba"
EXPECTED_PAGES = 4592


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def _ensure_tessdata(tessdata_dir: Path) -> Path:
    tessdata_dir.mkdir(parents=True, exist_ok=True)
    target = tessdata_dir / "eng.traineddata"
    if not target.exists():
        tmp = tessdata_dir / ".eng.traineddata.tmp"
        urllib.request.urlretrieve(TESSDATA_URL, tmp)
        tmp.rename(target)
    got = _sha256(target)
    if got != TESSDATA_SHA256:
        raise SystemExit(f"{target}: sha256 {got} != pinned {TESSDATA_SHA256}")
    return tessdata_dir


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for texts.jsonl and manifest.json")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="LiteParse OCR workers")
    ap.add_argument("--limit", type=int, default=None, help="Prepare only the first N PDFs (smoke test)")
    ap.add_argument("--allow-any-liteparse", action="store_true", help="Allow LiteParse versions other than 2.5.0")
    args = ap.parse_args(argv)

    import liteparse
    import pandas as pd
    from huggingface_hub import snapshot_download

    installed = pkg_version("liteparse")
    if not args.allow_any_liteparse and installed != LITEPARSE_VERSION:
        sys.exit(f"liteparse {installed} installed, expected {LITEPARSE_VERSION} (pass --allow-any-liteparse to override)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tessdata_dir = _ensure_tessdata(args.out_dir / "tessdata_best")
    hf_dir = Path(snapshot_download(repo_id=HF_REPO, repo_type="dataset", revision=HF_REVISION))
    parquet_path = hf_dir / PARQUET_FILENAME
    if _sha256(parquet_path) != PARQUET_SHA256:
        sys.exit(f"{parquet_path} does not match pinned sha256 {PARQUET_SHA256}")

    rows = pd.read_parquet(parquet_path).to_dict("records")
    if len(rows) != EXPECTED_TASKS:
        sys.exit(f"Expected {EXPECTED_TASKS} tasks, got {len(rows)}")
    if args.limit:
        rows = rows[: args.limit]

    texts_path = args.out_dir / "texts.jsonl"
    done: dict[str, dict] = {}
    if texts_path.exists():
        with texts_path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done[str(rec["task_id"])] = rec

    lp = liteparse.LiteParse(
        ocr_enabled=True,
        ocr_language="eng",
        tessdata_path=str(tessdata_dir),
        dpi=150.0,
        quiet=True,
        num_workers=args.workers,
        ocr_failure_fatal=True,
    )

    t0 = time.time()
    with texts_path.open("a", encoding="utf-8") as out:
        for i, row in enumerate(rows, 1):
            task_id = str(row["task_id"])
            if task_id in done:
                continue
            pdf_path = hf_dir / row["pdf_path"]
            t_doc = time.time()
            res = lp.parse(str(pdf_path))
            pages = sorted(
                [{"page": p.page_num, "width": p.width, "height": p.height, "text": p.text} for p in res.pages],
                key=lambda p: p["page"],
            )
            rec = {
                "task_id": task_id,
                "pdf": pdf_path.name,
                "pdf_sha256": _sha256(pdf_path),
                "n_pages": len(pages),
                "chars": sum(len(p["text"]) for p in pages),
                "parse_seconds": round(time.time() - t_doc, 2),
                "pages": pages,
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            done[task_id] = rec
            print(
                f"[prepare] {i}/{len(rows)} {task_id} pages={rec['n_pages']} "
                f"chars={rec['chars']} ({rec['parse_seconds']}s, total {time.time() - t0:.0f}s)",
                flush=True,
            )

    recs = [done[str(r["task_id"])] for r in rows if str(r["task_id"]) in done]
    total_pages = sum(r["n_pages"] for r in recs)
    manifest = {
        "liteparse": installed,
        "tessdata_sha256": TESSDATA_SHA256,
        "hf_repo": HF_REPO,
        "hf_revision": HF_REVISION,
        "parquet_sha256": PARQUET_SHA256,
        "documents": len(recs),
        "pages": total_pages,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if not args.limit and total_pages != EXPECTED_PAGES:
        sys.exit(f"Total pages {total_pages} != expected {EXPECTED_PAGES}")


if __name__ == "__main__":
    main()
