"""Score summary of an AutomationBench run's results.json.

scripts/custom/run_automation_bench.sh runs this after `auto-bench --export-json <results.json>`
and scripts/results/automation_bench_wandb_utils.py adapts its output for W&B upload.

Each task in AutomationBench reports:
  - `score` (`partial_credit`): fraction of assertions satisfied (0.0 .. 1.0)
  - `passed` (`task_completed_correctly`): strict pass/fail (True iff every assertion passed)

Per upstream's convention, `simple` is a foundational baseline domain excluded from the overall
benchmark score when scored domains are present; if a run evaluates only `simple`, overall reflects
`simple`. Any task left in `summary.aborted_tasks` after upstream's `--ensure-complete` healing loop
is treated as an infrastructure problem: reported in `n_aborted` and causes a non-zero exit so
incomplete runs never pass silently as clean scores.

    python3 -m scripts.custom.automation_bench_summary <results.json> [--expected N] [--summary-out path]
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def task_domain(task: Dict[str, Any], default_domain: str = "unknown") -> str:
    """Domain name of a task entry (`sales.foo` -> `sales`)."""
    name = str(task.get("name") or "")
    if "." in name:
        return name.split(".", 1)[0]
    return default_domain


def _group_metrics(tasks: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(tasks)
    passed = sum(1 for t in tasks if bool(t.get("passed")))
    scores = [float(t.get("score", 0.0) or 0.0) for t in tasks]
    steps = [int(t.get("steps", 0) or 0) for t in tasks]
    tool_calls = [int(t.get("num_tool_calls", 0) or 0) for t in tasks]
    return {
        "pass_rate": passed / n if n else 0.0,
        "partial_credit": sum(scores) / n if n else 0.0,
        "n_tasks": n,
        "n_passed": passed,
        "n_failed": n - passed,
        "avg_steps": sum(steps) / n if n else 0.0,
        "avg_tool_calls": sum(tool_calls) / n if n else 0.0,
    }


def summarize_results(
    data: Dict[str, Any], expected: Optional[int] = None
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Return `(summary, problems)` for a parsed AutomationBench `results.json`."""
    tasks = data.get("tasks") or []
    if not tasks:
        return None, ["no tasks in results.json"]

    meta = data.get("meta") or {}
    raw_summary = data.get("summary") or {}
    meta_domains = list(meta.get("domains") or [])
    default_domain = meta_domains[0] if len(meta_domains) == 1 else "unknown"

    by_domain: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for task in tasks:
        by_domain[task_domain(task, default_domain)].append(task)

    scored_tasks = [t for d, rows in by_domain.items() if d != "simple" for t in rows]
    overall_tasks = scored_tasks if scored_tasks else list(tasks)
    overall = _group_metrics(overall_tasks)

    aborted = list(raw_summary.get("aborted_tasks") or [])
    problems: List[str] = [f"aborted task (infra cut-off): {name}" for name in aborted]
    if expected is not None and len(tasks) < expected:
        problems.append(f"{expected - len(tasks)} of {expected} expected tasks are missing from results.json")

    from scripts.results.token_usage import summarize_token_usage, usage_from_mapping

    token_usage = summarize_token_usage(usage_from_mapping(t) for t in tasks)
    metrics: Dict[str, Any] = {
        **overall,
        "n_total_tasks": len(tasks),
        "n_aborted": len(aborted),
        "aborted_tasks": aborted,
        "n_refusal_stopped": sum(1 for t in tasks if t.get("died_on_refusal")),
        "n_with_errors": sum(1 for t in tasks if t.get("errors")),
        "n_with_empty_responses": sum(1 for t in tasks if t.get("empty_responses")),
        "total_input_tokens": sum(int(t.get("input_tokens", 0) or 0) for t in tasks),
        "total_output_tokens": sum(int(t.get("output_tokens", 0) or 0) for t in tasks),
        **({"token_usage": token_usage} if token_usage else {}),
        "duration_seconds": meta.get("duration_seconds"),
        "model": meta.get("model"),
        "toolset": meta.get("toolset"),
        "benchmark_version": meta.get("benchmark_version"),
        "reasoning_effort": meta.get("reasoning_effort"),
        "domains": sorted(by_domain),
        "by_domain": {domain: _group_metrics(rows) for domain, rows in sorted(by_domain.items())},
    }
    if expected is not None:
        metrics["n_missing"] = max(expected - len(tasks), 0)
    return metrics, problems


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_file", type=Path, help="AutomationBench results.json exported by auto-bench.")
    parser.add_argument("--expected", type=int, default=None, help="Expected number of tasks (e.g. --limit value).")
    parser.add_argument("--summary-out", type=Path, default=None, help="Optional path to write the JSON summary.")
    args = parser.parse_args(argv)

    with open(args.results_file) as f:
        data = json.load(f)

    metrics, problems = summarize_results(data, expected=args.expected)
    if metrics is None:
        print(problems[0], file=sys.stderr)
        return 1

    rendered = json.dumps(metrics, indent=2)
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(rendered + "\n")
    print(rendered)
    if problems:
        print("NOT A COMPLETE RESULT: " + "; ".join(problems), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
