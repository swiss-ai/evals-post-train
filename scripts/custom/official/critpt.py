"""CritPt with the official generation code: CritPt-Benchmark/CritPt's critpt_generate() from a pinned checkout
(scripts/custom/run_official.sh), run the way its own CLI does (`python -m critpt generate task_config=<config>
model=...`: critpt_generate(**config), then inspect_ai.eval(task, ...)), with typed arguments instead of the CLI's
string ones.

The config is the repository's .config/multiturn_without_answer_without_tool.json (no golden previous steps, no
parsing shortcut, no tools) with its reader_paths set to the 70 public test challenges (data/public_test_challenges/
*.ipynb) instead of the example. The model under test is reached through Inspect's openai-api provider
(OFFICIAL_BASE_URL / OFFICIAL_API_KEY). Submissions land in <out-dir>/generations/<model>/<epoch>/<problem id>.json
(critpt_generate's own layout). Grading is the repository's evaluate_all_results.py against Artificial Analysis's
server, run only with CRITPT_API_KEY set, once per epoch (each a complete 70-challenge batch; reports in
<out-dir>/evaluations/epoch<k>/); with a key, a grading that fails fails the run. There is no local grader for the test set.

  python -m scripts.custom.official.critpt --checkout DIR --model M --out-dir D [--epochs 5] [--limit N]
         [--generate-json '{"temperature": 0.6, "top_p": 0.95, "reasoning_effort": "high", "max_tokens": 122880}']
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkout", required=True, type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None, help="critpt_generate's debug_num_samples")
    ap.add_argument("--max-connections", type=int, default=64)
    ap.add_argument("--generate-json", default="{}", help="GenerateConfig fields for inspect_ai.eval")
    a = ap.parse_args(argv)

    src = a.checkout / "src"
    sys.path.insert(0, str(src))
    os.environ["PYTHONPATH"] = f"{src}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"
    from inspect_ai import eval as inspect_eval
    from critpt.critpt_generate import critpt_generate

    config = json.loads((a.checkout / ".config" / "multiturn_without_answer_without_tool.json").read_text())
    notebooks = sorted((a.checkout / "data" / "public_test_challenges").glob("*.ipynb"))
    assert len(notebooks) == 70, f"expected the 70 test challenges, found {len(notebooks)}"
    config["reader_paths"] = [str(p) for p in notebooks]
    config["output_dir_prefix"] = a.out_dir / "generations"
    if a.limit:
        config["debug_num_samples"] = a.limit
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "task_config.json").write_text(json.dumps({**config, "output_dir_prefix": str(config["output_dir_prefix"])}, indent=1))
    os.chdir(a.checkout)   # the CLI runs from the repository root (templates and paths are resolved from there)

    task = critpt_generate(**config)
    model = f"openai-api/official/{a.model}"
    # openai-api keeps openai's 600 s client default: a 122880-token reply on a loaded server takes longer and is retried
    # until the job ends (job 4171118: 9 of 350 challenge-epochs). Only the client timeout changes, not the protocol.
    timeout = float(os.environ.get("OFFICIAL_REQUEST_TIMEOUT", "21600"))
    logs = inspect_eval(task, model=model, model_args={"client_timeout": timeout}, epochs=a.epochs, log_dir=str(a.out_dir / "logs"),
                        max_connections=a.max_connections, fail_on_error=False, display="plain",
                        **json.loads(a.generate_json))
    status = logs[0].status if logs else "none"
    written = sorted(str(p.relative_to(a.out_dir)) for p in (a.out_dir / "generations").rglob("*.json"))
    summary = {"benchmark": "critpt", "status": status, "epochs": a.epochs, "submissions": len(written),
               "graded": False}
    key = os.environ.get("CRITPT_API_KEY", "")
    if key and not a.limit:
        summary["per_epoch"] = grade_epochs(a, key)
        acc = [e["accuracy"] for e in summary["per_epoch"] if e.get("accuracy") is not None]
        summary["graded"] = len(acc) == a.epochs
        if summary["graded"]:
            summary["accuracy_mean"] = sum(acc) / len(acc)
    elif not key:
        summary["note"] = "no CRITPT_API_KEY: submissions written, not graded (Artificial Analysis grading server)"
    (a.out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print("OFFICIAL_CRITPT " + json.dumps(summary), flush=True)
    if status != "success":
        return 1
    return 0 if (summary["graded"] or not key or a.limit) else 1   # with a key, a failed grading fails the run


def grade_epochs(a, key):
    """The repository's evaluate_all_results.py once per epoch: its batch is one complete 70-challenge pass (it
    submits every submission file under --results-dir as ONE batch), so each epoch's submissions are linked into a
    folder of their own. Its aggregate report goes to <out-dir>/evaluations/epoch<k>/, outside the checkout (which
    run_official.sh deletes)."""
    # the 70 expected problem ids: one main challenge per test notebook (data/public_test_challenges/Challenge_<n>.ipynb)
    expected = {f"{nb.stem}_main" for nb in (a.checkout / "data" / "public_test_challenges").glob("*.ipynb")}
    by_epoch = {}
    for path in (a.out_dir / "generations").rglob("*_main.json"):
        by_epoch.setdefault(path.parent.name, []).append(path)   # .../<model>/<epoch>/<problem id>_main.json
    results = []
    for epoch in sorted(by_epoch, key=int):
        files = by_epoch[epoch]
        stage = a.out_dir / "grading_input" / f"epoch{epoch}"
        stage.mkdir(parents=True, exist_ok=True)
        for p in files:
            link = stage / p.name   # <problem id>_main.json: one per challenge in an epoch
            if not link.exists():
                link.symlink_to(p)
        out = a.out_dir / "evaluations" / f"epoch{epoch}"
        entry = {"epoch": int(epoch), "submissions": len(files), "accuracy": None}
        got = sorted(p.name.removesuffix(".json") for p in files)
        if len(files) != 70 or set(got) != expected:
            entry["error"] = (f"{len(files)} submissions ({len(set(got))} distinct ids), missing {sorted(expected - set(got))[:5]}, "
                              f"unexpected {sorted(set(got) - expected)[:5]}: the grading server takes only complete 70-challenge batches")
            results.append(entry)
            continue
        done = subprocess.run([sys.executable, str(a.checkout / "evaluate_all_results.py"), "--api-key", key,
                               "--results-dir", str(stage), "--output-dir", str(out)], capture_output=True, text=True)
        out.mkdir(parents=True, exist_ok=True)
        (out / "evaluate_all_results.log").write_text(done.stdout + done.stderr)
        report = out / "aggregate_report.json"
        if done.returncode != 0 or not report.exists():
            entry["error"] = f"evaluate_all_results.py exited {done.returncode}; see {out}/evaluate_all_results.log"
        else:
            # The grader skips a submission it cannot read and defaults a missing accuracy to 0
            # (evaluate_all_results.py): accept an epoch only with all 70 loaded and an accuracy in the raw metrics.
            r = json.loads(report.read_text())
            raw = r.get("metrics") or {}
            problems = []
            if r.get("total_submissions_loaded") != 70 or r.get("failed_to_load"):
                problems.append(f"{r.get('total_submissions_loaded')} of 70 submissions loaded, failed: {r.get('failed_to_load')}")
            if "accuracy" not in raw:
                problems.append("no accuracy in the grader's raw metrics")
            if problems:
                entry["error"] = "; ".join(problems)
            else:
                entry["accuracy"] = raw["accuracy"]
        results.append(entry)
    return results


if __name__ == "__main__":
    sys.exit(main())
