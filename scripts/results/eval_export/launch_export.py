"""EEE records of launches: one export per task, with the settings its launch was given in its metadata.

Every launcher saves what it was given in its output folder (scripts/common/launch_settings.py); those settings are
what a record says about the run, and they name the folder's framework and tasks. A launcher given --model-id exports
its own launch when its run is over (export_launch, scripts/common/eee_export.sh); export_launches exports every
launch in a folder, by hand. lm_eval tasks go through
exporter.export_results; the other frameworks' results become one record per task here. A task without a complete
result is left out and reported, never exported as a score. A task is a framework's: Harbor's swe_bench is not
EvalScope's. Of several complete results of a task (in several output folders) the newest is taken. A result without
the settings of its launch is left out. Local only, like the exporter.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shlex
import time
from pathlib import Path
from typing import Any, Callable, NamedTuple

from scripts.common import launch_settings
from scripts.custom.bfcl import CATEGORIES
from scripts.results.eval_export import exporter
from scripts.results.eval_export.exporter import ExportError
from scripts.results.token_usage import TOKEN_METRIC_KEYS, canonical_token_usage, inspect_log_usage

# Metric names (their last part) where less is better; every other metric of these tasks is a success rate.
LOWER_IS_BETTER = ("incorrect", "not_attempted", "truncated_rate", "unparsed_rate", "unparsed_grade_rate",
                   "rate", "rate_macro_language", "hallucination_rate", "calibration_error")
# Metric names (their last part) on a 0-100 or -100..100 scale rather than 0-1 rates.
SCORE_100_METRICS = ("sacrebleu",)
SCORE_SIGNED_100_METRICS = ("omniscience_index",)
# lm-eval's shares of samples that failed for another reason than the model: requests, miniF2F's Lean checks.
FAILURES = ("generation_request_failed", "sample_server_error")
# Tasks whose scorer counts a judge reply it cannot use against the model, without a trace in the results: not
# publishable until the scorer reports it.
UNCHECKED_JUDGE = ("ltb_v1", "multijail", "simpleqa_verified_gateway")
UNCHECKED_JUDGE_REASON = "its judge's failures count against the model and cannot be detected"
# Prefixed to a framework's task names in its records, where they alone do not say what was run: tau2's domains,
# EvalScope's benchmarks that Harbor runs too, with another agent.
NAME_PREFIX = {"tau2": "tau2_", "evalscope": "evalscope_"}
# Not output folders, nor holding any (jobs: the Harbor trials of a run from before launch settings were saved).
SKIP = ("eee_export", "logs", "jobs")


def launch_details(saved: dict) -> dict[str, str]:
    """What a launch was given (its saved settings), as a record's additional_details."""
    details = {
        "launch_framework": saved["framework"],
        "launch_tasks": ",".join(saved["tasks"]),
        "launch_command": shlex.join([saved["launcher"], *saved["argv"]]),
        "launch_commit": saved["commit"] or "unknown",
    }
    if saved["env"]:
        details["launch_env"] = json.dumps(saved["env"], sort_keys=True)
    return details


def out_dirs(directory: Path) -> list[Path]:
    """The output folders of launches in `directory` (itself, or below): those holding launch settings. Not searched
    below one, so a Harbor run's trials are not walked."""
    found = []
    for root, dirs, _ in os.walk(directory):
        if launch_settings.FOLDER in dirs:
            found.append(Path(root))
            dirs.clear()
        else:
            dirs[:] = [name for name in dirs if name not in SKIP]
    return sorted(found)


def _newest(paths, what: str) -> Path:
    found = sorted(paths, key=lambda path: path.stat().st_mtime)
    if not found:
        raise ExportError(f"no {what}")
    return found[-1]


def _lm_eval_results(out_dir: Path, task: str) -> Path:
    """The newest results file of the task from a run without --limit."""
    full = []
    for path in out_dir.rglob("results_*.json"):
        try:
            raw = exporter._read_json(path)
        except ExportError:  # cut off by a killed job or a full disk: no result, and maybe another task's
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
    """What a results file holds besides the task and its subtasks: not this export's."""
    raw = exporter._read_json(path)
    try:
        _, subtasks = exporter._group_descendants(raw, task)
    except ExportError:  # not a group
        subtasks = set()
    return set(raw["results"]) - subtasks - {task}


# Each reader returns (file read, library, version, metrics, number of samples, counts) of a task in a launch's
# output folder.

def _harbor(out_dir: Path, task: str):
    path = _newest(out_dir.glob("summary.json"), "summary.json")
    summary = exporter._read_json(path)
    result = summary.get("benchmarks", {}).get(task)
    if result is None:
        raise ExportError(f"{path} has no {task}")
    if summary.get("limit") is not None:
        raise ExportError("a --limit run")
    # A --gold run (saving no settings) in a model run's folder, given the same --out-dir.
    if summary.get("agent") == "oracle":
        raise ExportError("a --gold run: the reference solutions")
    if result.get("interrupted") or result.get("harbor_exit_code") or result.get("evaluation_errors"):
        raise ExportError(f"incomplete: {len(result.get('evaluation_errors', []))} unscored trials, "
                          f"interrupted={bool(result.get('interrupted'))}, exit code {result.get('harbor_exit_code', 0)}")
    metrics = dict(result.get("metrics") or {})
    metrics.update({f"pass@{k}": v for k, v in result.get("pass_at_k", {}).items()})
    metrics.update(canonical_token_usage(result.get("token_usage")))
    counts = {"n_trials": result.get("n_trials"), "n_scored": result.get("n_scored"),
              "agent": summary.get("agent"), "sandbox": summary.get("sandbox")}
    attempts = summary.get("attempts") or 1
    return path, "harbor", summary.get("harbor_version"), metrics, (result.get("n_scored") or 0) // attempts, counts


def _bfcl(out_dir: Path, task: str):
    from scripts.results.bfcl_wandb_utils import create_model_evaluation_from_bfcl_run

    path = _newest(out_dir.glob("summary.json"), "summary.json")
    summary = exporter._read_json(path)
    if f"bfcl_{summary.get('version')}" != task:
        raise ExportError(f"{path} is of bfcl_{summary.get('version')}")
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
    evaluation, _ = create_model_evaluation_from_bfcl_run("", out_dir)
    values = {metric.name: metric.score for metric in evaluation.tasks[0].metrics}
    counts = {name: values.pop(name) for name in list(values) if name.startswith("n_")}
    for key in summary.get("token_usage") or {}:
        values.pop(key, None)
    values.update(canonical_token_usage(summary.get("token_usage")))
    for name, score in (summary.get("v4_without_web_search") or {}).items():
        if name in summary["categories"]:
            values[f"without_web_search/{name}"] = score
    # Only a category's number of entries is known; the groups and the overall average several.
    samples = {name: category["total"] for name, category in summary["categories"].items()}
    return path, "bfcl-eval", None, values, samples, counts


def _tau2(out_dir: Path, task: str):
    from scripts.custom.tau2_summary import summarize_results
    from scripts.results.tau2_wandb_utils import create_model_evaluation_from_tau2_run

    full = (found for found in out_dir.rglob("results.json")
            if not found.parent.with_name(f"{found.parent.name}.limit").exists())
    for path in sorted(full, key=lambda found: found.stat().st_mtime, reverse=True):
        data = exporter._read_json(path)
        if data.get("info", {}).get("environment_info", {}).get("domain_name") == task:
            break
    else:
        raise ExportError(f"no results.json of {task} from a run without --limit")
    info = data.get("info", {})
    trials = info.get("num_trials") or 1
    if not data.get("tasks"):
        raise ExportError(f"{path} lists no tasks, so it cannot be checked for completeness")
    _, problems = summarize_results(data, trials, len(data["tasks"]) * trials)
    if problems:
        raise ExportError(f"incomplete: {len(problems)} problems, first: {problems[0]}")
    evaluation, _, _ = create_model_evaluation_from_tau2_run("", path, trials)
    # Not the scores that leave out the model's own failures.
    values = {metric.name: metric.score for metric in evaluation.tasks[0].metrics
              if not metric.name.endswith("_excluding_agent_failures")}
    counts = {name: values.pop(name) for name in list(values) if name.startswith("n_")}
    return path, "tau2", info.get("git_commit"), values, counts.get("n_tasks"), counts


def _evalscope_metric(metric: dict) -> str:
    """An EvalScope metric's name: its identity's name, aggregation unless the mean, and dimensions (LiveCodeBench
    reports accuracy twice, as the mean and as pass_at_k with k=1)."""
    identity = metric["identity"]
    parts = [identity["name"]]
    if identity.get("aggregation", "mean") != "mean":
        parts.append(identity["aggregation"])
    parts += [f"{key}={value}" for key, value in sorted((identity.get("dimensions") or {}).items())]
    return "/".join(parts)


def _evalscope(out_dir: Path, task: str):
    path = _newest(out_dir.glob("summary.json"), "summary.json")
    summary = exporter._read_json(path)
    dataset = summary.get("benchmarks", {}).get(task)
    if dataset is None:
        raise ExportError(f"{path} has no {task}")
    if summary.get("limit") is not None:
        raise ExportError("a --limit run")
    if str(summary.get("model")).startswith("gold"):  # as Harbor's
        raise ExportError("a --gold run: the reference patches")
    errors = sum(error["count"] for error in (summary.get("evaluation_errors") or {}).values())
    if errors:
        raise ExportError(f"incomplete: {errors} samples whose evaluation failed")
    report = next((report for report in summary.get("reports") or [] if report["dataset_name"] == dataset), None)
    if report is None:
        raise ExportError(f"{path} has no EvalScope report of {task}")
    metrics = {_evalscope_metric(metric): metric for metric in report.get("metrics") or []}
    scores = {name: metric["score"] for name, metric in metrics.items()}
    sample_counts = {name: metric.get("num") for name, metric in metrics.items()}
    token_usage = (summary.get("token_usage") or {}).get(dataset) or (summary.get("token_usage") or {}).get(task) or {}
    scores.update(canonical_token_usage(token_usage))
    counts = {"sandbox": summary.get("sandbox"), "completions": summary.get("completions"),
              "subsets": ",".join((summary.get("subsets") or {}).get(task, [])) or None}
    return path, "evalscope", summary.get("evalscope_version"), scores, sample_counts, counts


def _lmms_eval(out_dir: Path, task: str):
    # Each run's folder gets a summary.json only when the run succeeded (scripts/lmms_eval/check_run.py).
    full = []
    for path in out_dir.rglob("summary.json"):
        try:
            summary = exporter._read_json(path)
        except ExportError:  # cut off by a killed job: not a succeeded run
            continue
        if summary.get("task") == task and summary.get("settings", {}).get("limit") == "none":
            full.append((path, summary))
    if not full:
        raise ExportError("no summary.json of a succeeded run without --limit")
    path, summary = max(full, key=lambda found: found[0].stat().st_mtime)
    # lmms-eval's metric names end in their filter, "none" when there is none.
    values = {name.removesuffix(",none").replace(",", "/"): score for name, score in summary["scores"].items()}
    values.update(canonical_token_usage(summary.get("token_usage")))
    counts = {"examples": summary["examples"], "at_max_new_tokens": summary.get("at_max_new_tokens")}
    # Only the number of all examples is known, while metrics such as MMStar's categories cover a part of them: no
    # metric gets a number of samples.
    return path, "lmms-eval", summary["settings"].get("lmms_eval_commit"), values, None, counts


def _task_stem(task: str) -> str:
    """Task identifier without path or file suffix; honors Inspect's `path.py@task_fn` syntax."""
    if "@" in task:
        return task.rsplit("@", 1)[1]
    return Path(task).stem


def _inspect(out_dir: Path, task: str):
    try:
        from inspect_ai.log import read_eval_log
    except ImportError as error:
        raise ExportError("reading .eval logs needs inspect_ai: run the export where it is installed") from error

    expected = _task_stem(task)
    for path in sorted(out_dir.rglob("*.eval"), key=lambda found: found.stat().st_mtime, reverse=True):
        try:
            log = read_eval_log(str(path), header_only=True)
        except Exception as error:  # a cut-off log fails in many ways; it must not end the other tasks' export
            raise ExportError(f"cannot read {path.name}: {error}") from error
        # Inspect names a task after its function: a task file's is the file's name (or the `@fn` suffix).
        if log.eval.task.rsplit("/", 1)[-1] == expected and log.eval.config.limit is None:
            break
    else:
        raise ExportError("no .eval log of the task from a run without --limit")
    if log.status != "success":
        raise ExportError(f"{path.name} ended with status {log.status}")
    if log.results is None:
        raise ExportError(f"incomplete: {path.name} has no scored results")
    if log.results.completed_samples < log.results.total_samples:
        raise ExportError(f"incomplete: {log.results.completed_samples} of {log.results.total_samples} samples scored")
    scores = log.results.scores
    # A single scorer with both reduced and scores="unreduced" metrics appears in two EvalScore entries
    # sharing one score.name; only prefix when multiple distinct scorers are present.
    multi_scorer = len({score.name for score in scores}) > 1
    values = {
        f"{score.name}/{name}" if multi_scorer else name: metric.value
        for score in scores
        for name, metric in score.metrics.items()
    }
    counts = {
        name: values.pop(name)
        for name in list(values)
        if name.rsplit("/", 1)[-1] == "judged" or name.rsplit("/", 1)[-1].endswith("_turns")
    }
    values.update(inspect_log_usage(log))
    version = (log.eval.packages or {}).get("inspect_ai")
    return path, "inspect_ai", version, values, log.results.completed_samples, counts


def _gdpval(out_dir: Path, task: str):
    path = _newest(out_dir.glob("gdpval_result.json"), "gdpval_result.json")
    data = exporter._read_json(path)
    if data.get("limit") is not None:
        raise ExportError("a --limit run")
    if data.get("task_ids"):
        raise ExportError("a --task-ids subset run")
    if data.get("status") != "succeeded":
        raise ExportError(f"{path.name} ended with status {data.get('status')}")
    results = data.get("results")
    if not isinstance(results, dict) or "gdpval-aa-v2" not in results:
        raise ExportError("ungraded run: no judge configured")
    stats = results["gdpval-aa-v2"]
    n_tasks = int(stats.get("n_tasks", 0))
    n_gen_errors = int(stats.get("n_generation_errors", 0))
    n_graded = int(stats.get("n_graded", 0))
    unparsed = int(stats.get("unparsed", 0))
    if n_tasks < 1:
        raise ExportError(f"{path.name} has no tasks")
    if n_gen_errors > 0:
        raise ExportError(f"incomplete: {n_gen_errors} of {n_tasks} tasks failed to generate")
    if n_graded < n_tasks:
        raise ExportError(f"incomplete: {n_graded} of {n_tasks} tasks graded")
    if unparsed > 0:
        raise ExportError(f"incomplete: {unparsed} unparsed judge verdicts")
    ties = int(stats.get("ties", 0))
    losses = int(stats.get("losses", 0))
    wins = int(stats["wins"]) if "wins" in stats else max(0, n_graded - ties - losses - unparsed)
    values = {
        "win_rate": float(stats["win_rate"]),
        "win_or_tie_rate": float(stats["win_or_tie_rate"]),
        "unparsed_rate": float(stats["unparsed_rate"]) if "unparsed_rate" in stats else (unparsed / n_graded),
    }
    counts = {
        "n_tasks": n_tasks,
        "n_graded": n_graded,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "unparsed": unparsed,
        "sandbox_backend": data.get("sandbox_backend"),
        "judge": data.get("judge"),
    }
    return path, "stirrup", data.get("stirrup_version"), values, n_graded, counts


READERS = {"harbor": _harbor, "bfcl": _bfcl, "tau2": _tau2, "inspect": _inspect, "evalscope": _evalscope,
           "lmms_eval": _lmms_eval, "gdpval": _gdpval}


def _record(task: str, framework: str, found, details: dict, model_id: str, model_name: str,
            retrieved: str) -> tuple[str, dict[str, Any]]:
    """(benchmark name, EEE record) of what a reader found."""
    path, library, version, metrics, samples, counts = found
    name = NAME_PREFIX.get(framework, "") + _task_stem(task).replace(".", "_")
    timestamp = exporter._epoch_string(None, path.stat().st_mtime)
    results = []
    for metric, score in metrics.items():
        if not isinstance(score, (int, float)) or not math.isfinite(score):
            continue
        # Inspect's spread of a score is not a score of its own.
        short_metric = metric.rsplit("/", 1)[-1]
        if short_metric in ("stderr", "std", "var", "rate_stderr"):
            continue
        if short_metric in TOKEN_METRIC_KEYS and short_metric in exporter.KNOWN_METRICS:
            metric_config: dict[str, Any] = {
                **exporter.KNOWN_METRICS[short_metric],
                "score_type": "continuous",
            }
        else:
            min_score = -100.0 if short_metric in SCORE_SIGNED_100_METRICS else 0.0
            max_score = (
                100.0 if short_metric in SCORE_100_METRICS or short_metric in SCORE_SIGNED_100_METRICS else 1.0
            )
            task_name = _task_stem(task)
            if framework == "inspect" and task_name == "eqbench3" and short_metric == "native_rubric_score":
                max_score = 20.0
            elif framework == "inspect" and task_name == "wildbench_v2":
                if metric == "score_1_10/mean":
                    min_score, max_score = 1.0, 10.0
                elif metric in ("wb_score/mean", "wb_score/task_macro_wb_score"):
                    min_score, max_score = -80.0, 100.0
            lower_is_better = short_metric in LOWER_IS_BETTER
            if framework == "inspect" and task_name == "factual_profile_invariance":
                field = metric.split("/", 1)[0]
                lower_is_better = field.endswith(("_incorrect", "_not_attempted", "_flip"))
            metric_config = {
                "metric_id": f"{name}.{metric}",
                "metric_name": metric,
                "lower_is_better": lower_is_better,
                "score_type": "continuous",
                # Every metric of these tasks is a rate (or explicit task range / SCORE_*_METRICS); a score outside leaves the task out.
                "min_score": min_score,
                "max_score": max_score,
            }
        result = {
            "evaluation_name": f"{name}.{name}.overall",
            "source_data": {"dataset_name": name, "source_type": "other"},
            "evaluation_timestamp": timestamp,
            "metric_config": metric_config,
            "score_details": {"score": float(score)},
        }
        n = samples.get(metric) if isinstance(samples, dict) else samples
        if n:
            result["score_details"]["uncertainty"] = {"num_samples": int(n)}
        results.append(result)
    if not results:
        raise ExportError(f"no numeric score in {path}")
    return name, {
        "schema_version": exporter.EEE_SCHEMA_VERSION,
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


class Result(NamedTuple):
    """A task's complete result: its file, the time of the launch it is of, and what writes its export to a folder."""

    path: Path
    launched_at: float
    write: Callable[[Path], None]


def _complete_result(task: str, framework: str, out_dir: Path, model_id: str, model_name: str, retrieved: str) -> Result:
    """The task's complete result in `out_dir`. Its launch is the last of the task there before it was written."""
    if framework == "lm_eval":
        path = _lm_eval_results(out_dir, task)
    elif framework in READERS:
        found = READERS[framework](out_dir, task)
        path = found[0]
    else:
        raise ExportError(f"no EEE conversion for {framework}")
    launch = launch_settings.launch_before(out_dir, task, path.stat().st_mtime)
    if launch is None:
        raise ExportError("no settings saved by its launch")
    launched_at, saved = launch
    details = launch_details(saved)
    if framework == "lm_eval":
        return Result(path, launched_at, lambda task_dir: exporter.export_results(
            path, task_dir, exclude_tasks=_other_tasks(path, task), model_id_override=model_id,
            model_name_override=model_name, retrieved_timestamp=retrieved, source_details=details,
        ))
    name, record = _record(task, framework, found, details, model_id, model_name, retrieved)
    return Result(path, launched_at, lambda task_dir: _write_record(task_dir, name, record, path))


def _new_export(directory: Path, model_id: str, model_name: str | None) -> tuple[str, str, Path]:
    """(model name, retrieved timestamp, output dir) of an export of `directory`: a new <directory>/eee_export/<time>/,
    so no earlier export's records are in it."""
    if not directory.is_dir():
        raise ExportError(f"Folder does not exist: {directory}")
    if not exporter._looks_like_hf_id(model_id):
        raise ExportError(f"--model-id must be owner/model, got {model_id!r}")
    return (model_name or model_id.split("/", 1)[1], exporter._epoch_string(None, time.time()),
            directory / "eee_export" / time.strftime("%Y%m%d-%H%M%S"))


def _task_key(framework: str, task: str) -> str:
    return f"{framework}/{_task_stem(task)}"


def _unchecked_judge(task: str) -> bool:
    return _task_stem(task) in UNCHECKED_JUDGE


def export_launch(settings: Path, model_id: str, model_name: str | None = None) -> tuple[Path, list[str], dict[str, str]]:
    """Export the complete results of one launch, named by its settings file (<out dir>/launch_settings/<time>.json),
    to <out dir>/eee_export/<time>/<framework>/<task>/: the results whose launch is this one, not an earlier one's.

    Returns (the output dir, the tasks exported, {task left out: why}), each task as <framework>/<task>."""
    if not settings.is_file():
        raise ExportError(f"No launch settings file: {settings}")
    out_dir = settings.parent.parent
    model_name, retrieved, output_dir = _new_export(out_dir, model_id, model_name)
    launched_at, saved = launch_settings.load(settings)
    exported, left_out = [], {}
    for task in saved["tasks"]:
        key = _task_key(saved["framework"], task)
        if _unchecked_judge(task):
            left_out[key] = UNCHECKED_JUDGE_REASON
            continue
        try:
            result = _complete_result(task, saved["framework"], out_dir, model_id, model_name, retrieved)
            if result.launched_at != launched_at:
                raise ExportError("its newest complete result is an earlier launch's")
            result.write(output_dir / key)
        except ExportError as error:
            left_out[key] = str(error)
        else:
            exported.append(key)
    return output_dir, exported, left_out


def export_launches(
    directory: Path,
    model_id: str,
    model_name: str | None = None,
) -> tuple[Path, list[str], dict[str, str]]:
    """Export every task launched in `directory` (a run folder, or one launch's output folder) that has a complete
    result to <directory>/eee_export/<time>/<framework>/<task>/.

    Returns (the output dir, the tasks exported, {task left out: why}), each task as <framework>/<task>."""
    model_name, retrieved, output_dir = _new_export(directory, model_id, model_name)
    launched: dict[tuple[str, str], set[Path]] = {}
    for out_dir in out_dirs(directory):
        for _, saved in launch_settings.launches(out_dir):
            for task in saved["tasks"]:
                launched.setdefault((saved["framework"], task), set()).add(out_dir)
    exported, left_out = [], {}
    for (framework, task), places in sorted(launched.items()):
        key = _task_key(framework, task)
        if _unchecked_judge(task):
            left_out[key] = UNCHECKED_JUDGE_REASON
            continue
        complete, errors = [], []
        for out_dir in sorted(places):
            try:
                complete.append(_complete_result(task, framework, out_dir, model_id, model_name, retrieved))
            except ExportError as error:
                where = f"{out_dir.relative_to(directory)}: " if len(places) > 1 else ""
                errors.append(f"{where}{error}")
        if not complete:
            left_out[key] = "; ".join(errors)
            continue
        newest = max(complete, key=lambda result: result.path.stat().st_mtime)
        try:
            newest.write(output_dir / key)
        except ExportError as error:
            left_out[key] = str(error)
        else:
            exported.append(key)
    return output_dir, exported, left_out
