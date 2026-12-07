"""EEE records of a suite run: one export per suite row, with the row's suite settings in its metadata.

A run folder (scripts/common/artifacts.py) holds a model's results under results/<framework>/. lm_eval rows go
through exporter.export_results; the other frameworks' results become one record per row here. A row without a
complete result is left out and reported, never exported as a score. Local only, like the exporter.

The suite settings are the ones the launch saved (scripts/common/suites/settings.py): a result without them is
left out.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from pathlib import Path
from typing import Any

from scripts.common import suites
from scripts.custom.bfcl import CATEGORIES
from scripts.common.suites.settings import settings_before
from scripts.results.eval_export import exporter
from scripts.results.eval_export.exporter import ExportError

# Metric names (their last part) where less is better; every other metric of these rows is a success rate.
LOWER_IS_BETTER = ("incorrect", "not_attempted")
# lm-eval's shares of samples that failed for another reason than the model: requests, miniF2F's Lean checks.
FAILURES = ("generation_request_failed", "sample_server_error")
# Rows whose scorer counts a judge reply it cannot use against the model, without a trace in the results: not
# publishable until the scorer reports it.
UNCHECKED_JUDGE = ("ltb_v1", "multijail", "simpleqa_verified_gateway")
# What a server answers when an agent's conversation outgrew the model's window.
CONTEXT_OVERFLOW = re.compile("maximum context length|ContextWindowExceeded|context_length_exceeded|"
                              "reduce the length of the input")


def suite_details(suite: dict, setup_name: str, bench: dict, run_dir: Path, result: Path) -> dict[str, str]:
    """The suite settings the launch of a result saved in the run folder."""
    saved = settings_before(run_dir, bench["task"], result.stat().st_mtime)
    if saved is None:
        raise ExportError("no suite settings saved by its launch")
    details = exporter._read_json(saved)
    if (details.get("suite"), details.get("suite_setup")) != (suite["name"], setup_name):
        raise ExportError(f"the run was launched as suite {details.get('suite')}, setup {details.get('suite_setup')}")
    return details


def _newest(paths, what: str) -> Path:
    found = sorted(paths, key=lambda path: path.stat().st_mtime)
    if not found:
        raise ExportError(f"no {what}")
    return found[-1]


def _lm_eval_results(run_dir: Path, task: str) -> Path:
    """The newest results file of the task from a run without --limit."""
    full = []
    for path in (run_dir / "results" / "lm_eval").rglob("results_*.json"):
        try:
            raw = exporter._read_json(path)
        except ExportError:  # cut off by a killed job or a full disk: no result, and maybe another row's
            continue
        if task in raw.get("results", {}) and raw.get("config", {}).get("limit") is None:
            full.append(path)
    newest = _newest(full, "lm-eval results file of a run without --limit")
    failed = [name for name, metrics in exporter._read_json(newest)["results"].items()
              if any(key.startswith(FAILURES) and value for key, value in metrics.items())]
    if failed:
        raise ExportError(f"incomplete: failed requests in {', '.join(sorted(failed))}")
    return newest


def _other_tasks(path: Path, task: str) -> set[str]:
    """What a results file holds besides the row's task and its subtasks: not this row's to export."""
    raw = exporter._read_json(path)
    try:
        _, subtasks = exporter._group_descendants(raw, task)
    except ExportError:  # not a group
        subtasks = set()
    return set(raw["results"]) - subtasks - {task}


def _models_failure(trial: dict) -> bool:
    """Whether a Harbor trial that raised, and that the verifier still scored, counts. Harbor grades what a crashed
    agent left behind, so an infrastructure failure looks like a failed attempt. It counts if it passed anyway, ran
    out of time while the model was answering, or overflowed the context window."""
    error = trial["exception_info"]
    if trial["verifier_result"]["rewards"].get("reward"):
        return True
    if error.get("exception_type") == "AgentTimeoutError":
        return bool((trial.get("agent_result") or {}).get("n_output_tokens"))
    # The end of the message: its start is the agent's command, which quotes the task.
    return bool(CONTEXT_OVERFLOW.search((error.get("exception_message") or "")[-4000:]))


def _check_trials(job_dir: Path, n_trials: int) -> None:
    trials = [exporter._read_json(path) for path in job_dir.glob("*/result.json")]
    if len(trials) < n_trials:
        raise ExportError(f"{len(trials)} of {n_trials} trial records in {job_dir}, so they cannot all be checked")
    crashed = [trial["exception_info"].get("exception_type") for trial in trials
               if trial.get("exception_info") and (trial.get("verifier_result") or {}).get("rewards")
               and not _models_failure(trial)]
    if crashed:
        raise ExportError(f"incomplete: {len(crashed)} trials scored after a crash that is not the model's "
                          f"({', '.join(sorted(set(crashed)))})")


# Each reader returns (file read, library, version, metrics, number of samples, counts) of one row's folder.

def _harbor(row_dir: Path, task: str):
    path = _newest(row_dir.glob("summary.json"), "summary.json")
    summary = exporter._read_json(path)
    result = summary.get("benchmarks", {}).get(task)
    if result is None:
        raise ExportError(f"{path} has no {task}")
    if summary.get("limit") is not None:
        raise ExportError("a --limit run")
    if result.get("interrupted") or result.get("harbor_exit_code") or result.get("evaluation_errors"):
        raise ExportError(f"incomplete: {len(result.get('evaluation_errors', []))} unscored trials, "
                          f"interrupted={bool(result.get('interrupted'))}, exit code {result.get('harbor_exit_code', 0)}")
    _check_trials(row_dir / "jobs" / task, result.get("n_trials") or 0)
    metrics = dict(result.get("metrics") or {})
    metrics.update({f"pass@{k}": v for k, v in result.get("pass_at_k", {}).items()})
    counts = {"n_trials": result.get("n_trials"), "n_scored": result.get("n_scored"),
              "agent": summary.get("agent"), "sandbox": summary.get("sandbox")}
    attempts = summary.get("attempts") or 1
    return path, "harbor", summary.get("harbor_version"), metrics, (result.get("n_scored") or 0) // attempts, counts


def _bfcl(row_dir: Path, task: str):
    from scripts.results.bfcl_wandb_utils import create_model_evaluation_from_bfcl_run

    path = _newest(row_dir.glob("summary.json"), "summary.json")
    summary = exporter._read_json(path)
    if summary.get("num_tasks"):
        raise ExportError("a --limit run")
    missing = set(CATEGORIES.get(summary.get("version"), ())) - set(summary.get("categories", {}))
    if missing:
        raise ExportError(f"incomplete: {len(missing)} categories not run")
    # A context overflow or a refused tool call is the model's failure; a timeout or server error is not
    # (scripts/custom/bfcl.py).
    failed = (summary.get("inference_errors") or {}).get("by_cause", {}).get("other")
    if failed:
        raise ExportError(f"incomplete: {failed} entries failed for a reason that is not the model's")
    evaluation, _ = create_model_evaluation_from_bfcl_run("", row_dir)
    values = {metric.name: metric.score for metric in evaluation.tasks[0].metrics}
    counts = {name: values.pop(name) for name in list(values) if name.startswith("n_")}
    for name, score in (summary.get("v4_without_web_search") or {}).items():
        if name in summary["categories"]:
            values[f"without_web_search/{name}"] = score
    # Only a category's number of entries is known; the groups and the overall average several.
    samples = {name: category["total"] for name, category in summary["categories"].items()}
    return path, "bfcl-eval", None, values, samples, counts


def _tau2(row_dir: Path, task: str):
    from scripts.custom.tau2_summary import summarize_results
    from scripts.results.tau2_wandb_utils import create_model_evaluation_from_tau2_run

    full = (found for found in row_dir.rglob("results.json")
            if not found.parent.with_name(f"{found.parent.name}.limit").exists())
    path = _newest(full, "results.json of a run without --limit")
    data = exporter._read_json(path)
    info = data.get("info", {})
    trials = info.get("num_trials") or 1
    if not data.get("tasks"):
        raise ExportError(f"{path} lists no tasks, so it cannot be checked for completeness")
    _, problems = summarize_results(data, trials, len(data["tasks"]) * trials)
    if not problems:
        evaluation, _, _ = create_model_evaluation_from_tau2_run("", path, trials)
    if problems:
        raise ExportError(f"incomplete: {len(problems)} problems, first: {problems[0]}")
    # Not the scores that leave out the model's own failures.
    values = {metric.name: metric.score for metric in evaluation.tasks[0].metrics
              if not metric.name.endswith("_excluding_agent_failures")}
    counts = {name: values.pop(name) for name in list(values) if name.startswith("n_")}
    return path, "tau2", info.get("git_commit"), values, counts.get("n_tasks"), counts


def _inspect(row_dir: Path, task: str):
    try:
        from inspect_ai.log import read_eval_log
    except ImportError as error:
        raise ExportError("reading .eval logs needs inspect_ai: run the export where it is installed") from error

    for path in sorted(row_dir.rglob("*.eval"), key=lambda found: found.stat().st_mtime, reverse=True):
        try:
            log = read_eval_log(str(path), header_only=True)
        except Exception as error:  # a cut-off log fails in many ways; it must not end the other rows' export
            raise ExportError(f"cannot read {path.name}: {error}") from error
        if log.eval.config.limit is None:
            break
    else:
        raise ExportError("no .eval log of a run without --limit")
    if log.status != "success":
        raise ExportError(f"{path.name} ended with status {log.status}")
    if log.results.completed_samples < log.results.total_samples:
        raise ExportError(f"incomplete: {log.results.completed_samples} of {log.results.total_samples} samples scored")
    scores = log.results.scores
    values = {
        f"{score.name}/{name}" if len(scores) > 1 else name: metric.value
        for score in scores
        for name, metric in score.metrics.items()
    }
    version = (log.eval.packages or {}).get("inspect_ai")
    return path, "inspect_ai", version, values, log.results.completed_samples, {}


READERS = {"harbor": _harbor, "bfcl": _bfcl, "tau2": _tau2, "inspect": _inspect}


def _record(bench: dict, found, details: dict, model_id: str, model_name: str, retrieved: str) -> tuple[str, dict[str, Any]]:
    """(benchmark name, EEE record) of what a reader found."""
    path, library, version, metrics, samples, counts = found
    name = Path(bench["task"]).stem.replace(".", "_")
    if bench["framework"] == "tau2":
        name = f"tau2_{name}"
    timestamp = exporter._epoch_string(None, path.stat().st_mtime)
    results = []
    for metric, score in metrics.items():
        if not isinstance(score, (int, float)) or not math.isfinite(score):
            continue
        # Inspect's spread of a score is not a score of its own.
        if metric.rsplit("/", 1)[-1] in ("stderr", "std", "var"):
            continue
        result = {
            "evaluation_name": f"{name}.{name}.overall",
            "source_data": {"dataset_name": name, "source_type": "other"},
            "evaluation_timestamp": timestamp,
            "metric_config": {
                "metric_id": f"{name}.{metric}",
                "metric_name": metric,
                "lower_is_better": metric.rsplit("/", 1)[-1] in LOWER_IS_BETTER,
                "score_type": "continuous",
                # Every metric of these rows is a rate; a score outside leaves the row out.
                "min_score": 0.0,
                "max_score": 1.0,
            },
            "score_details": {"score": float(score)},
        }
        n = samples.get(metric) if isinstance(samples, dict) else samples
        if n:
            result["score_details"]["uncertainty"] = {"num_samples": int(n)}
        results.append(result)
    if not results:
        raise ExportError(f"no numeric score in {path}")
    return name, {
        "schema_version": "0.2.2",
        "evaluation_id": f"{name}/{model_id}/{retrieved}",
        "evaluation_timestamp": timestamp,
        "retrieved_timestamp": retrieved,
        "source_metadata": {
            "source_name": f"SwissAI {library} run",
            "source_type": "evaluation_run",
            "source_organization_name": "Swiss AI Initiative",
            "source_organization_url": "https://www.swiss-ai.org/",
            "evaluator_relationship": "first_party" if model_id.lower().startswith("swiss-ai/") else "third_party",
            "additional_details": details,
        },
        "eval_library": {
            "name": library,
            "version": str(version or "unknown"),
            "additional_details": {key: str(value) for key, value in counts.items() if value is not None},
        },
        "model_info": {
            "name": model_name,
            "id": model_id,
            "developer": model_id.split("/", 1)[0],
            "additional_details": {"deployment_type": "unknown", "model_availability": "unknown"},
        },
        "evaluation_results": results,
    }


def _write_record(output_dir: Path, name: str, record: dict, source: Path) -> None:
    model_id = record["model_info"]["id"]
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    record_uuid = exporter._stable_uuid(source_sha, name, model_id)
    path = output_dir / "eee" / "data" / name / model_id / f"{record_uuid}.json"
    record = exporter._publishable(record)
    errors = exporter._validate_record(record, str(path))
    if errors:
        raise ExportError("\n".join(errors))
    exporter._write_json(path, record)
    exporter._write_manifest(output_dir, {
        "format_version": 1,
        "source_results": str(source),
        "source_sha256": source_sha,
        "records": [{"benchmark": name, "uuid": record_uuid, "eee_record": str(path.relative_to(output_dir)),
                     "instance_results": None, "huggingface_preview": None}],
        "publishing_performed": False,
    })


def export_suite(
    suite_name: str,
    setup_name: str,
    run_dir: Path,
    model_id: str,
    model_name: str | None = None,
) -> tuple[Path, list[str], dict[str, str]]:
    """Export every row of the suite that has a complete result in `run_dir` to <output dir>/<row>/.

    The output dir is a new <run_dir>/eee_export/<time>/, so no earlier export's records are in it.
    Returns (the output dir, the tasks exported, {task left out: why})."""
    suite = suites.load(suite_name)
    suites.setup(suite, setup_name)
    if not run_dir.is_dir():
        raise ExportError(f"Run folder does not exist: {run_dir}")
    if not exporter._looks_like_hf_id(model_id):
        raise ExportError(f"--model-id must be owner/model, got {model_id!r}")
    model_name = model_name or model_id.split("/", 1)[1]
    retrieved = exporter._epoch_string(None, time.time())
    output_dir = run_dir / "eee_export" / time.strftime("%Y%m%d-%H%M%S")
    exported, left_out = [], {}
    for bench in suite["benchmarks"]:
        task, framework = bench["task"], bench["framework"]
        row = Path(task).stem
        try:
            if row in UNCHECKED_JUDGE:
                raise ExportError("its judge's failures count against the model and cannot be detected")
            if framework == "lm_eval":
                results = _lm_eval_results(run_dir, task)
                details = suite_details(suite, setup_name, bench, run_dir, results)
                exporter.export_results(
                    results, output_dir / row, exclude_tasks=_other_tasks(results, task), model_id_override=model_id,
                    model_name_override=model_name, retrieved_timestamp=retrieved, source_details=details,
                )
            elif framework in READERS:
                found = READERS[framework](run_dir / "results" / framework / task, task)
                details = suite_details(suite, setup_name, bench, run_dir, found[0])
                name, record = _record(bench, found, details, model_id, model_name, retrieved)
                _write_record(output_dir / row, name, record, found[0])
            else:
                raise ExportError(f"no EEE conversion for {framework}")
        except ExportError as error:
            left_out[task] = str(error)
        else:
            exported.append(task)
    return output_dir, exported, left_out
