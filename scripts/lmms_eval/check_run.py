"""Whether an lmms-eval run really succeeded, and its summary.

lmms-eval exits 0 when the evaluation fails, and scores a request that failed after its retries as a wrong
answer. So a run counts only if it left a results file with the task, a per-example file with as many lines
as examples were evaluated, and no failed request. Writes <run dir>/summary.json. Standard library only.
"""

import argparse
import json
import sys
from pathlib import Path

# What lmms-eval's openai backend puts in place of an answer it did not get.
NOT_ANSWERED = ("[LMMS_EVAL_REQUEST_FAILED", "[LMMS_EVAL_BUDGET_EXCEEDED]")


def _only(run_dir, pattern):
    found = sorted(run_dir.rglob(pattern))
    if len(found) != 1:
        raise ValueError(f"expected one {pattern} under {run_dir}, found {len(found)}: lmms-eval's log says why")
    return found[0]


def check(run_dir, task, max_new_tokens):
    """The summary of the run in `run_dir`; ValueError when it did not succeed."""
    results_file = _only(run_dir, "*_results.json")
    results = json.loads(results_file.read_text())
    scores = results.get("results", {}).get(task)
    if not scores:
        raise ValueError(f"{results_file} has no results for {task}")
    samples_file = _only(run_dir, f"*_samples_{task}.jsonl")
    lines = [line for line in samples_file.read_text().splitlines() if line.strip()]
    expected = results.get("n-samples", {}).get(task, {}).get("effective")
    if not lines or (expected is not None and len(lines) != expected):
        raise ValueError(f"{samples_file} has {len(lines)} examples, expected {expected}")
    failed = sum(any(mark in line for mark in NOT_ANSWERED) for line in lines)
    if failed:
        raise ValueError(f"{failed} of {len(lines)} requests got no answer (scored as wrong): see {samples_file}")
    parsed_lines = [json.loads(line) for line in lines]
    at_limit = sum(
        any(counts.get("output_tokens", 0) >= max_new_tokens for counts in entry.get("token_counts") or [])
        for entry in parsed_lines
    )
    from scripts.results.token_usage import lmms_sample_usage, summarize_token_usage

    token_usage = summarize_token_usage(lmms_sample_usage(entry) for entry in parsed_lines)
    summary = {
        "task": task,
        "examples": len(lines),
        "at_max_new_tokens": at_limit,
        "scores": {k: v for k, v in scores.items() if isinstance(v, (int, float)) and "_stderr" not in k},
        "results_file": str(results_file.relative_to(run_dir)),
        "samples_file": str(samples_file.relative_to(run_dir)),
    }
    if token_usage:
        summary["token_usage"] = token_usage
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--task", required=True)
    parser.add_argument("--max-new-tokens", type=int, required=True)
    parser.add_argument("--setting", action="append", default=[], help="name=value to record in the summary")
    args = parser.parse_args(argv)
    try:
        summary = check(args.run_dir, args.task, args.max_new_tokens)
    except ValueError as error:
        print(f"RUN FAILED: {error}", file=sys.stderr)
        return 1
    summary["settings"] = dict(item.split("=", 1) for item in args.setting)
    (args.run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
