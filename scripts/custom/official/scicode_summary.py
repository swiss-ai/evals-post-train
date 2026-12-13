"""Summary of an official SciCode run (scripts/custom/run_official.sh): <out-dir>/summary.json from its Inspect log.

The Inspect scorer of scicode-bench/SciCode e3158ea (eval/inspect_ai/scicode.py, ScicodeEvaluator.test_code) skips one
given step each of problems 13, 62 and 76 but keeps it in Total Steps, so those three problems can never be solved
there and their skipped step counts as a failure. The repository's own script scorer (eval/scripts/test_generated_code.py)
counts only the steps it tests. Both are reported: `upstream_inspect` (the Inspect metrics as they are) and
`script_consistent` (skipped steps left out of the denominator and of the all-steps-correct test).

Steps whose generation failed (the solver substitutes a dummy reply and prints "Failed to generate response ...") are
listed as generation_failures, found in <out-dir>/inspect.log and as dummy code among the generated steps; with any, the
run is marked invalid and exits 1.

  python -m scripts.custom.official.scicode_summary <out-dir>
"""

from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

SKIPPED = {"13": 1, "62": 1, "76": 1}   # problem id -> steps the e3158ea Inspect scorer skips
TEST_PROBLEMS = 65
# The e3158ea solver catches a failed generation, prints this and scores a dummy reply instead (scicode.gen.models.
# generate_dummy_response, whose code is the line below): an infrastructure failure that would count as a wrong step.
FAILED_RE = re.compile(r"Failed to generate response for problem (\S+) step (\d+)\.")
DUMMY_CODE = "print('Hello, World!')"


def generation_failures(out_dir: str) -> list[str]:
    """Steps whose generation failed: printed by the solver (inspect.log) or saved as the dummy reply's code."""
    failed = set()
    log = Path(out_dir) / "inspect.log"
    if log.exists():
        failed |= {f"{p}.{s}" for p, s in FAILED_RE.findall(log.read_text(errors="replace"))}
    for code in Path(out_dir, "code").glob("*/generated_code/*/*.py"):
        # the solver saves each step as the earlier steps' code + "\n" + this step's code: the dummy ends the file
        if code.read_text(errors="replace").rstrip().endswith("\n" + DUMMY_CODE) or code.read_text(errors="replace").strip() == DUMMY_CODE:
            failed.add(code.stem)
    return sorted(failed)


def summarize(rows: list[tuple[str, dict]]) -> dict:
    """rows: (problem id, the scorer's value {"Problem Correctness", "Total Correct", "Total Steps"})."""
    tc = sum(v["Total Correct"] for _, v in rows)
    ts = sum(v["Total Steps"] for _, v in rows)
    tested = ts - sum(SKIPPED.get(i, 0) for i, _ in rows)
    return {
        "problems_scored": len(rows),
        "upstream_inspect": {"steps_correct": tc, "steps_total": ts, "step_rate": tc / ts if ts else None,
                             "problems_solved": sum(v["Problem Correctness"] for _, v in rows)},
        "script_consistent": {"steps_correct": tc, "steps_tested": tested, "step_rate": tc / tested if tested else None,
                              "problems_solved": sum(1 for i, v in rows
                                                     if v["Total Correct"] == v["Total Steps"] - SKIPPED.get(i, 0))},
    }


def coverage(samples: list, expected: int, epochs: int, ids_wanted: list[str] | None = None) -> list[str]:
    """What keeps a run from being complete: every one of the `expected` problems (65 for the full test split, the
    --limit of a smoke) must be scored exactly once in every epoch -- each (problem, epoch) pair once -- without a
    sample error. (The runner allows one epoch for SciCode: its verdicts are not kept per epoch.)"""
    problems = []
    scored = [s for s in samples if s.scores]
    ids = {str(s.id) for s in scored}
    pairs = [(str(s.id), getattr(s, "epoch", 1)) for s in scored]
    if len(ids) != expected:
        problems.append(f"{len(ids)} of {expected} expected problems scored")
    dup = sorted({p for p in pairs if pairs.count(p) > 1})
    if dup:
        problems.append(f"(problem, epoch) pairs scored more than once: {dup[:10]}")
    want = {(i, e) for i in ids for e in range(1, epochs + 1)}
    if set(pairs) != want or len(pairs) != expected * epochs:
        missing = sorted(want - set(pairs))
        problems.append(f"{len(set(pairs))} of {expected * epochs} expected (problem, epoch) pairs scored"
                        + (f", missing {missing[:10]}" if missing else ""))
    if ids_wanted is not None and ids != set(ids_wanted):   # a shard: exactly its problems
        problems.append(f"scored problems differ from the shard's: missing {sorted(set(ids_wanted) - ids)[:10]}, "
                        f"extra {sorted(ids - set(ids_wanted))[:10]}")
    errored = sorted(str(s.id) for s in samples if getattr(s, "error", None))
    if errored:
        problems.append(f"sample errors: {errored[:10]}")
    return problems


def main(out_dir: str, expected: int = TEST_PROBLEMS, epochs: int = 1, ids: list[str] | None = None) -> int:
    from inspect_ai.log import read_eval_log

    log = read_eval_log(sorted(glob.glob(f"{out_dir}/logs/*.eval"))[-1])
    rows = [(str(s.id), list(s.scores.values())[0].value) for s in (log.samples or []) if s.scores]
    failures = generation_failures(out_dir)
    if ids is not None:
        expected = len(ids)
    missing = coverage(log.samples or [], expected, epochs, ids)
    summary = {"benchmark": "scicode", "status": log.status, **summarize(rows), "generation_failures": failures,
               "expected_problems": expected, "coverage_problems": missing, "shard_ids": ids,
               "metrics": {s.name: {k: v.value for k, v in s.metrics.items()} for s in (log.results.scores if log.results else [])}}
    summary["complete"] = not missing and not failures and log.status == "success"
    if failures or missing:   # a partial run, or a step scored on the dummy reply, is not a score of the model
        summary["invalid"] = "; ".join(
            ([f"{len(failures)} steps were scored on the solver's dummy reply after a failed generation"] if failures else [])
            + missing)
    with open(f"{out_dir}/summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print("OFFICIAL_SCICODE " + json.dumps(summary), flush=True)
    if not summary["complete"]:
        print(f"OFFICIAL_SCICODE_INVALID {summary.get('invalid') or 'status ' + str(log.status)}", flush=True)
        return 1
    return 0 if summary["status"] == "success" else 1


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--expected", type=int, default=TEST_PROBLEMS, help="problems the run must score (its --limit, else 65)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--ids", help="comma-separated problem ids of a shard (OFFICIAL_SAMPLE_IDS): exactly these must be scored")
    a = ap.parse_args()
    sys.exit(main(a.out_dir, a.expected, a.epochs, a.ids.split(",") if a.ids else None))
