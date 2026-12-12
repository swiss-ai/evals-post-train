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
        "complete": len(rows) == TEST_PROBLEMS,
        "upstream_inspect": {"steps_correct": tc, "steps_total": ts, "step_rate": tc / ts if ts else None,
                             "problems_solved": sum(v["Problem Correctness"] for _, v in rows)},
        "script_consistent": {"steps_correct": tc, "steps_tested": tested, "step_rate": tc / tested if tested else None,
                              "problems_solved": sum(1 for i, v in rows
                                                     if v["Total Correct"] == v["Total Steps"] - SKIPPED.get(i, 0))},
    }


def main(out_dir: str) -> int:
    from inspect_ai.log import read_eval_log

    log = read_eval_log(sorted(glob.glob(f"{out_dir}/logs/*.eval"))[-1])
    rows = [(str(s.id), list(s.scores.values())[0].value) for s in (log.samples or []) if s.scores]
    failures = generation_failures(out_dir)
    summary = {"benchmark": "scicode", "status": log.status, **summarize(rows), "generation_failures": failures,
               "metrics": {s.name: {k: v.value for k, v in s.metrics.items()} for s in (log.results.scores if log.results else [])}}
    with open(f"{out_dir}/summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print("OFFICIAL_SCICODE " + json.dumps(summary), flush=True)
    if failures:   # a step scored on the dummy reply is not the model's: the score is not valid
        summary["complete"] = False
        summary["invalid"] = f"{len(failures)} steps were scored on the solver's dummy reply after a failed generation"
        with open(f"{out_dir}/summary.json", "w") as f:
            json.dump(summary, f, indent=1)
        print(f"OFFICIAL_SCICODE_INVALID {summary['invalid']}: {failures[:10]}", flush=True)
        return 1
    return 0 if summary["status"] == "success" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
