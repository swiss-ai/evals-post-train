"""Offline export from lm-evaluation-harness results to EEE and HF previews.

This module deliberately contains no publishing functionality. The generated
files are intended for review before they are copied or submitted elsewhere.
"""

from __future__ import annotations

import argparse
import ast
import copy
import datetime as dt
import hashlib
import heapq
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MAPPING_FILE = REPO_ROOT / "configs/eval_export/task_mappings.json"
SELF_CONSISTENCY_SUFFIX = "_self_consistency"
# The Every Eval Ever schema every record follows (github.com/evaleval/every_eval_ever, every_eval_ever/schemas/).
EEE_SCHEMA_VERSION = "0.3.0"
# model_info.additional_details, required since 0.3.0: who ran the model, and whether its weights are available.
DEPLOYMENT_TYPES = ("self_deployed", "externally_managed", "unknown")
MODEL_AVAILABILITY = ("open_weights", "closed_weights", "unknown")
# Where 0.3.0 puts a record's sample rows: a JSONL file next to it, its path rooted at data/.
SAMPLES_FILE_PATH = re.compile(
    r"data/[^/]+/[^/]+/[^/]+/[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}_samples\.jsonl",
    re.IGNORECASE,
)
MANIFEST_FILENAME = "manifest.yaml"
LEGACY_MANIFEST_FILENAME = "manifest.json"
SELF_DEPLOYED_ENGINES = {"hf", "vllm", "sglang", "megatron_lm"}

SKIP_RESULT_KEYS = {"alias", "samples", "name", "sample_len", "sample_count"}
KNOWN_METRICS: dict[str, dict[str, Any]] = {
    "acc": {
        "metric_id": "accuracy",
        "metric_name": "Accuracy",
        "metric_kind": "accuracy",
        "metric_unit": "proportion",
        "min_score": 0.0,
        "max_score": 1.0,
    },
    "accuracy": {
        "metric_id": "accuracy",
        "metric_name": "Accuracy",
        "metric_kind": "accuracy",
        "metric_unit": "proportion",
        "min_score": 0.0,
        "max_score": 1.0,
    },
    "acc_norm": {
        "metric_id": "normalized_accuracy",
        "metric_name": "Normalized accuracy",
        "metric_kind": "accuracy",
        "metric_unit": "proportion",
        "min_score": 0.0,
        "max_score": 1.0,
    },
    "exact_match": {
        "metric_id": "exact_match",
        "metric_name": "Exact match",
        "metric_kind": "accuracy",
        "metric_unit": "proportion",
        "min_score": 0.0,
        "max_score": 1.0,
    },
    "f1": {
        "metric_id": "f1",
        "metric_name": "F1",
        "metric_kind": "f1",
        "metric_unit": "proportion",
        "min_score": 0.0,
        "max_score": 1.0,
    },
    "em": {
        "metric_id": "exact_match",
        "metric_name": "Exact match",
        "metric_kind": "accuracy",
        "metric_unit": "proportion",
        "min_score": 0.0,
        "max_score": 1.0,
    },
    "mcc": {
        "metric_id": "matthews_correlation",
        "metric_name": "Matthews correlation coefficient",
        "metric_kind": "correlation",
        "metric_unit": "coefficient",
        "min_score": -1.0,
        "max_score": 1.0,
    },
    "pass@1": {
        "metric_id": "pass_at_1",
        "metric_name": "pass@1",
        "metric_kind": "pass_rate",
        "metric_unit": "proportion",
        "min_score": 0.0,
        "max_score": 1.0,
        "metric_parameters": {"k": 1},
    },
    "pass_at_1": {
        "metric_id": "pass_at_1",
        "metric_name": "pass@1",
        "metric_kind": "pass_rate",
        "metric_unit": "proportion",
        "min_score": 0.0,
        "max_score": 1.0,
        "metric_parameters": {"k": 1},
    },
    "passed": {
        "metric_id": "pass_rate",
        "metric_name": "Pass rate",
        "metric_kind": "pass_rate",
        "metric_unit": "proportion",
        "min_score": 0.0,
        "max_score": 1.0,
        "lower_is_better": False,
    },
    "degeneration": {
        "metric_id": "degeneration",
        "metric_name": "Degeneration rate",
        "metric_kind": "rate",
        "metric_unit": "proportion",
        "min_score": 0.0,
        "max_score": 1.0,
        "lower_is_better": True,
    },
    "avg_thinking_tokens": {
        "metric_id": "avg_thinking_tokens",
        "metric_name": "Average thinking tokens",
        "metric_kind": "count",
        "metric_unit": "tokens",
        "min_score": 0.0,
        "max_score": "Infinity",
        "lower_is_better": False,
    },
    "avg_output_tokens": {
        "metric_id": "avg_output_tokens",
        "metric_name": "Average output tokens",
        "metric_kind": "count",
        "metric_unit": "tokens",
        "min_score": 0.0,
        "max_score": "Infinity",
        "lower_is_better": False,
    },
    "avg_total_tokens": {
        "metric_id": "avg_total_tokens",
        "metric_name": "Average total tokens",
        "metric_kind": "count",
        "metric_unit": "tokens",
        "min_score": 0.0,
        "max_score": "Infinity",
        "lower_is_better": False,
    },
    "thinking_length_tokens": {
        "metric_id": "thinking_length_tokens",
        "metric_name": "Thinking length (tokens)",
        "metric_kind": "count",
        "metric_unit": "tokens",
        "min_score": 0.0,
        "max_score": "Infinity",
        "lower_is_better": False,
    },
    "response_length_tokens": {
        "metric_id": "response_length_tokens",
        "metric_name": "Response length (tokens)",
        "metric_kind": "count",
        "metric_unit": "tokens",
        "min_score": 0.0,
        "max_score": "Infinity",
        "lower_is_better": False,
    },
}


# The harness's shares of replies that went wrong.
FAILURE_DIAGNOSTICS = (
    "generation_request_failed", "generation_parse_failed", "generation_truncated", "generation_think_truncated",
    "generation_prompt_too_long", "generation_map_failed", "generation_unknown_output", "generation_unexpected_call",
    "generation_call_counter_reused", "generation_prompt_mismatch", "generation_reasoning_unmatched",
)
# A path on the cluster or a laptop, and a host only reachable from inside: neither belongs in a published record.
LOCAL_PATH = re.compile(r"(?<![\w.:/-])/(?:capstor|iopsstor|users|vast|scratch|home|Users|private|tmp|var)/[^\s\"',;}\])]*")
INTERNAL_HOST = re.compile(
    r"(?:https?://)?(?<![\w.-])(?:nid\d+|localhost|127\.0\.0\.1|0\.0\.0\.0|[\w-]+(?:\.[\w-]+)*\.svc\.cscs\.ch)(?![\w-])"
    r"(?::\d+)?(?:/[^\s\"',;}\])]*)?"
)


def _publishable(value: Any) -> Any:
    """`value` with local paths cut to their last part and internal hosts replaced."""
    if isinstance(value, dict):
        return {key: _publishable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_publishable(item) for item in value]
    if not isinstance(value, str):
        return value

    def short(match: re.Match) -> str:
        path = match.group().rstrip("/")
        # A user's own directory is named after them.
        return "<local>" if re.search(r"/(users|Users|home|cscs)/[^/]+$", path) else f"<local>/{path.rsplit('/', 1)[1]}"

    return INTERNAL_HOST.sub("<internal>", LOCAL_PATH.sub(short, value))


class ExportError(RuntimeError):
    """An input or export invariant was violated."""


def _format_items(items: Iterable[str], limit: int = 20) -> str:
    values = sorted(set(items))
    rendered = ", ".join(values[:limit])
    if len(values) > limit:
        rendered += f", ... ({len(values) - limit} more)"
    return rendered or "(none)"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, ValueError) as exc:  # ValueError: not JSON, or cut off inside a character
        raise ExportError(f"Could not read JSON from {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ExportError(f"Expected a JSON object in {path}")
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, sort_keys=False)
        handle.write("\n")


def _write_manifest(output_dir: Path, manifest: dict[str, Any]) -> None:
    """Write bookkeeping outside the file types scanned by the EEE validator."""
    legacy_path = output_dir / LEGACY_MANIFEST_FILENAME
    if legacy_path.exists():
        legacy = _read_json(legacy_path)
        if legacy.get("format_version") != 1 or "records" not in legacy:
            raise ExportError(
                f"Refusing to replace unrelated legacy manifest: {legacy_path}"
            )
        legacy_path.unlink()
    # JSON is valid YAML. Keeping JSON syntax avoids a runtime YAML dependency,
    # while the .yaml extension prevents EEE from treating it as EvaluationLog.
    _write_json(output_dir / MANIFEST_FILENAME, manifest)


def _find_manifest(output_dir: Path) -> Path:
    """Prefer current manifests while accepting exports made before the rename."""
    current = output_dir / MANIFEST_FILENAME
    if current.is_file():
        return current
    return output_dir / LEGACY_MANIFEST_FILENAME


def _find_results_file(path: Path) -> Path:
    if path.is_file():
        return path
    if not path.is_dir():
        raise ExportError(f"Results path does not exist: {path}")
    matches = sorted(path.glob("**/results_*.json"))
    if len(matches) != 1:
        raise ExportError(
            f"Expected exactly one results_*.json below {path}, found "
            f"{len(matches)}. Point the exporter at a completed single run or "
            "the merged split-results directory."
        )
    return matches[0]


def _evaluation_name(eee: dict[str, Any]) -> str:
    """Build composite.family.benchmark.split, omitting an empty composite."""
    components: list[str] = []
    composite = str(eee.get("composite") or "").strip()
    if composite:
        components.append(composite)
    for key, default in (
        ("family", eee.get("benchmark")),
        ("benchmark", None),
        ("split", "overall"),
    ):
        component = str(eee.get(key) or default or "").strip()
        if not component:
            raise ExportError(f"EEE mapping requires a non-empty {key}")
        components.append(component)
    for component in components:
        if "." in component:
            raise ExportError(
                "EEE evaluation-name components cannot contain '.': "
                f"{component!r}"
            )
    return ".".join(components)


def _uses_evaluation_name_scheme(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    components = value.split(".")
    return len(components) in (3, 4) and all(components)


def _load_mapping(path: Path) -> dict[str, Any]:
    mapping = _read_json(path)
    if mapping.get("mapping_version") != 2:
        raise ExportError(f"Unsupported mapping_version in {path}")
    llm_scoring_configs = mapping.get("llm_scoring_configs", {})
    if not isinstance(llm_scoring_configs, dict):
        raise ExportError(f"llm_scoring_configs must be an object in {path}")
    for config_name, config in llm_scoring_configs.items():
        if (
            not isinstance(config, dict)
            or not isinstance(config.get("judges"), list)
            or not config["judges"]
            or not isinstance(config.get("input_prompt"), str)
            or not config["input_prompt"]
        ):
            raise ExportError(
                f"Invalid llm_scoring_configs entry {config_name!r} in {path}"
            )
    tasks = mapping.get("tasks")
    if not isinstance(tasks, dict) or not tasks:
        raise ExportError(f"Mapping file has no tasks: {path}")
    for task_name, task_mapping in tasks.items():
        eee = task_mapping.get("eee", {})
        if not eee.get("benchmark"):
            raise ExportError(f"Incomplete EEE mapping for {task_name}")
        collection = eee.get("collection")
        if collection is not None and (
            not isinstance(collection, str)
            or not collection
            or collection != Path(collection).name
        ):
            raise ExportError(f"Invalid EEE collection for {task_name}: {collection!r}")
        try:
            _evaluation_name(eee)
        except ExportError as exc:
            raise ExportError(
                f"Incomplete EEE mapping for {task_name}: {exc}"
            ) from exc
        subtasks = task_mapping.get("subtasks")
        if subtasks is not None:
            if not isinstance(subtasks, dict) or not subtasks.get("pattern"):
                raise ExportError(
                    f"Invalid subtask mapping for {task_name}: pattern is required"
                )
            try:
                re.compile(str(subtasks["pattern"]))
            except re.error as exc:
                raise ExportError(
                    f"Invalid subtask pattern for {task_name}: {exc}"
                ) from exc
        overrides = eee.get("metric_overrides", {})
        if not isinstance(overrides, dict):
            raise ExportError(f"Invalid metric_overrides for {task_name}")
        for metric_name, override in overrides.items():
            if not isinstance(override, dict):
                raise ExportError(
                    f"Invalid metric override for {task_name}/{metric_name}"
                )
            llm_scoring_ref = override.pop("llm_scoring_ref", None)
            if llm_scoring_ref is None:
                continue
            llm_scoring = llm_scoring_configs.get(llm_scoring_ref)
            if not isinstance(llm_scoring, dict):
                raise ExportError(
                    f"Unknown llm_scoring_ref {llm_scoring_ref!r} for "
                    f"{task_name}/{metric_name}"
                )
            override["llm_scoring"] = copy.deepcopy(llm_scoring)
    return mapping


def _format_subtask_split(
    raw: dict[str, Any],
    task_name: str,
    match: re.Match[str],
    config: dict[str, Any],
) -> str:
    captures = {
        key: str(item or "") for key, item in match.groupdict().items()
    }
    try:
        split = str(config.get("split", "{split}")).format_map(captures)
    except KeyError as exc:
        raise ExportError(
            f"Subtask mapping for {task_name!r} references missing capture {exc}"
        ) from exc
    split = re.sub(r"\s+", "_", split.strip())
    split = re.sub(r"_+", "_", split).strip("_") or "overall"
    if (
        split != "overall"
        and config.get("configless_split_is_overall")
        and not raw.get("configs", {}).get(task_name)
    ):
        split += "_overall"
    return split


def _resolve_task_mapping(
    raw: dict[str, Any], mapping: dict[str, Any], task_name: str
) -> tuple[dict[str, Any] | None, str | None]:
    """Resolve exact, self-consistency, and reviewed benchmark-subtask tasks."""
    task_mapping = mapping["tasks"].get(task_name)
    if task_mapping is not None:
        return task_mapping, task_name
    if task_name.endswith(SELF_CONSISTENCY_SUFFIX):
        base_name = task_name.removesuffix(SELF_CONSISTENCY_SUFFIX)
        task_mapping = mapping["tasks"].get(base_name)
        if task_mapping is not None:
            return task_mapping, base_name
    for root_name, root_mapping in mapping["tasks"].items():
        subtask_config = root_mapping.get("subtasks")
        if not isinstance(subtask_config, dict):
            continue
        match = re.fullmatch(str(subtask_config["pattern"]), task_name)
        if match is None:
            continue
        resolved = dict(root_mapping)
        resolved["eee"] = dict(root_mapping["eee"])
        resolved["eee"]["split"] = _format_subtask_split(
            raw, task_name, match, subtask_config
        )
        return resolved, task_name
    return None, None


def _internal_task_parent(raw: dict[str, Any], task_name: str) -> str | None:
    """Find a scored configless aggregate that safely prefixes a task."""
    results = raw.get("results", {})
    configs = raw.get("configs", {})
    groups = raw.get("group_subtasks", {})
    candidates = [
        candidate
        for candidate in results
        if isinstance(candidate, str)
        and candidate != task_name
        and task_name.startswith(f"{candidate}_")
        and (
            (isinstance(groups, dict) and candidate in groups)
            or not isinstance(configs, dict)
            or candidate not in configs
        )
    ]
    return min(candidates, key=len) if candidates else None


def _internal_task_mapping(raw: dict[str, Any], task_name: str) -> dict[str, Any]:
    """Create a lossless fallback mapping from the lm-eval task identifier."""
    if (
        not task_name
        or task_name != task_name.strip()
        or "." in task_name
        or "/" in task_name
        or "\\" in task_name
        or "\0" in task_name
    ):
        raise ExportError(
            f"Unmapped lm-eval task name {task_name!r} is not a safe internal "
            "benchmark identifier; add a reviewed mapping"
        )
    parent = _internal_task_parent(raw, task_name)
    benchmark = parent or task_name
    split = task_name.removeprefix(f"{parent}_") if parent else "overall"
    results = raw.get("results", {})
    if parent and any(
        isinstance(candidate, str) and candidate.startswith(f"{task_name}_")
        for candidate in results
    ):
        split += "_overall"
    eee: dict[str, Any] = {
        "composite": "",
        "family": benchmark,
        "benchmark": benchmark,
        "split": split,
    }
    dataset_id = _task_config(raw, task_name).get("dataset_path")
    if isinstance(dataset_id, str) and dataset_id:
        eee["dataset_id"] = dataset_id
    return {"eee": eee}


def _resolve_aggregate_task(raw: dict[str, Any], selector: str) -> str:
    """Resolve a group selector to the scored aggregate result task."""
    results = raw.get("results", {})
    if not isinstance(results, dict):
        results = {}
    if selector in results:
        return selector

    # Some generated multilingual suites are configured by their base group
    # name while lm-eval writes the aggregate result with this task suffix.
    generated_candidate = f"{selector}_gen_0shot"
    if generated_candidate in results:
        return generated_candidate

    matching_results = [
        task_name
        for task_name in results
        if isinstance(task_name, str) and task_name.startswith(f"{selector}_")
    ]
    detail = ""
    if matching_results:
        detail = f" Matching result tasks: {_format_items(matching_results)}."
    raise ExportError(
        f"Cannot select aggregate-only task {selector!r}: the lm-eval result "
        f"has no scored aggregate task with that name.{detail}"
    )


def _group_descendants(raw: dict[str, Any], selector: str) -> tuple[str, set[str]]:
    """Return the scored aggregate task and every result below its group."""
    aggregate_task = _resolve_aggregate_task(raw, selector)
    groups = raw.get("group_subtasks", {})
    group_name = next(
        (
            candidate
            for candidate in (selector, aggregate_task)
            if isinstance(groups, dict) and candidate in groups
        ),
        None,
    )
    if group_name is None:
        results = raw.get("results", {})
        prefix = f"{aggregate_task}_"
        if aggregate_task.endswith("_gen_0shot"):
            # Generated suite tasks insert their language/split between the
            # suite name and `_gen_0shot`, for example:
            #   include_base_44_gen_0shot                  (aggregate)
            #   include_base_44_albanian_gen_0shot        (subtask)
            prefix = f"{aggregate_task.removesuffix('_gen_0shot')}_"
        descendants = {
            task_name
            for task_name in results
            if isinstance(task_name, str)
            and task_name != aggregate_task
            and task_name.startswith(prefix)
        }
        if not descendants:
            raise ExportError(
                f"Cannot select aggregate-only task {selector!r}: the lm-eval "
                "result has neither group_subtasks metadata nor any scored "
                f"subtasks under the {prefix!r} prefix"
            )
        return aggregate_task, descendants

    descendants: set[str] = set()
    pending = list(groups.get(group_name) or [])
    while pending:
        child = pending.pop()
        if not isinstance(child, str) or child in descendants:
            continue
        descendants.add(child)
        nested = groups.get(child)
        if isinstance(nested, list):
            pending.extend(nested)
    return aggregate_task, descendants


def _metric_candidates(
    raw: dict[str, Any],
    task_name: str,
    target_mapping: dict[str, Any],
) -> list[str] | None:
    """Return task-variant candidates, expanding the logged repeat count."""
    candidate_key = (
        "self_consistency_metric_candidates"
        if task_name.endswith(SELF_CONSISTENCY_SUFFIX)
        else "metric_candidates"
    )
    candidates = target_mapping.get(candidate_key)
    if candidates is None and candidate_key != "metric_candidates":
        candidates = target_mapping.get("metric_candidates")
    if not candidates:
        return None

    task_config = _task_config(raw, task_name)
    policy = task_config.get("repeat_scoring") or {}
    if policy.get("enabled"):
        candidates = target_mapping.get("metric_candidates", candidates)
        converted = []
        for candidate in candidates:
            base, sep, filter_name = candidate.partition(",")
            if "_mean_repeats" not in base and "_pass@" not in base:
                if not policy.get("mean", True):
                    continue
                base += "_mean_repeats"
            if task_config.get("repeat_filter"):
                sep, filter_name = ",", task_config["repeat_filter"]
            converted.append(base + (sep + filter_name if sep else ""))
        candidates = converted
        if not candidates:
            return None
    repeats = task_config.get("repeats")
    expanded: list[str] = []
    for candidate in candidates:
        if "{repeats}" not in candidate:
            expanded.append(candidate)
        elif isinstance(repeats, int) and repeats > 0:
            expanded.append(candidate.replace("{repeats}", str(repeats)))
        else:
            # Preserve the unresolved template so metric matching fails with
            # the task's available/configured metric diagnostic instead of
            # silently exporting every numeric metric.
            expanded.append(candidate)
    return expanded


def _parse_model_args(value: Any) -> dict[str, str]:
    if isinstance(value, dict):
        return {str(key): str(item) for key, item in value.items()}
    if not isinstance(value, str):
        return {}
    parsed: dict[str, str] = {}
    for part in value.split(","):
        if "=" in part:
            key, item = part.split("=", 1)
            parsed[key.strip()] = item.strip()
        elif parsed:
            last_key = next(reversed(parsed))
            parsed[last_key] += f",{part}"
    return parsed


def _parse_generation_kwargs(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return {}
    parsed: dict[str, Any] = {}
    for key, item in _parse_model_args(value).items():
        try:
            parsed[key] = ast.literal_eval(item)
        except (SyntaxError, ValueError):
            parsed[key] = item
    return parsed


def _looks_like_hf_id(value: str) -> bool:
    return bool(re.fullmatch(r"[^/\s]+/[^/\s]+", value)) and not value.startswith(
        (".", "/")
    )


def _hf_url(repo_id: str, *, dataset: bool = False) -> str:
    prefix = (
        "https://huggingface.co/datasets/"
        if dataset
        else "https://huggingface.co/"
    )
    return prefix + urllib.parse.quote(repo_id, safe="/")


def _model_id(raw: dict[str, Any], override: str | None) -> str:
    if override:
        if not _looks_like_hf_id(override):
            raise ExportError(f"--model-id must be owner/model, got {override!r}")
        return override
    config = raw.get("config", {})
    model_args = _parse_model_args(config.get("model_args"))
    candidates = [
        raw.get("model_name"),
        model_args.get("pretrained"),
        model_args.get("load"),
    ]
    for candidate in candidates:
        if isinstance(candidate, str) and _looks_like_hf_id(candidate):
            return candidate
    raise ExportError(
        "Could not infer a Hugging Face model ID from the lm-eval log. "
        "Pass --model-id owner/model (required for local checkpoints)."
    )


def _epoch_string(value: Any, fallback: float) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = fallback
    if not math.isfinite(number):
        number = fallback
    return str(number)


def _iso_date(epoch: str) -> str:
    value = dt.datetime.fromtimestamp(float(epoch), tz=dt.timezone.utc)
    return value.isoformat().replace("+00:00", "Z")


def _stable_uuid(source_sha: str, benchmark: str, model_id: str) -> str:
    digest = hashlib.sha256(f"{source_sha}\0{benchmark}\0{model_id}".encode()).digest()[
        :16
    ]
    return str(uuid.UUID(bytes=digest, version=4))


def _metric_parts(key: str) -> tuple[str, str]:
    if "," not in key:
        return key, "none"
    metric, filter_name = key.split(",", 1)
    return metric.strip(), filter_name.strip()


def _numeric_metrics(results: dict[str, Any]) -> Iterable[tuple[str, float]]:
    for key, value in results.items():
        if key in SKIP_RESULT_KEYS or "_stderr" in key:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if math.isfinite(float(value)):
            yield key, float(value)


def _task_config(raw: dict[str, Any], task_name: str) -> dict[str, Any]:
    value = raw.get("configs", {}).get(task_name, {})
    if not isinstance(value, dict):
        value = {}
    protocol = raw.get("repeat_protocols", {}).get(task_name)
    if protocol:
        value = {"repeats": protocol["repeats"], "repeat_scoring": protocol["policy"], **value}
    return value


def _generation_config(
    raw: dict[str, Any],
    task_name: str,
    filter_name: str,
    warnings: list[str],
) -> dict[str, Any] | None:
    task_config = _task_config(raw, task_name)
    generation_kwargs: dict[str, Any] = {}
    for candidate in (
        raw.get("config", {}).get("gen_kwargs"),
        task_config.get("generation_kwargs"),
    ):
        generation_kwargs.update(_parse_generation_kwargs(candidate))

    args: dict[str, Any] = {}
    temperature = generation_kwargs.get("temperature")
    if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
        args["temperature"] = float(temperature)
    elif generation_kwargs.get("do_sample") is False:
        args["temperature"] = 0.0

    for source_key, target_key in (("top_p", "top_p"), ("top_k", "top_k")):
        value = generation_kwargs.get(source_key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            args[target_key] = value

    max_tokens = next(
        (
            generation_kwargs[key]
            for key in ("max_gen_toks", "max_new_tokens", "max_tokens")
            if key in generation_kwargs
        ),
        None,
    )
    if isinstance(max_tokens, int) and max_tokens > 0:
        args["max_tokens"] = max_tokens

    prompt_template = task_config.get("doc_to_text")
    if isinstance(prompt_template, str) and prompt_template:
        args["prompt_template"] = prompt_template

    output_type = str(task_config.get("output_type", "unknown"))
    if output_type in {"generate_until", "generate"}:
        if "temperature" not in args:
            warnings.append(f"{task_name}: generation temperature is not logged")
        if "max_tokens" not in args:
            warnings.append(f"{task_name}: maximum generation tokens are not logged")

    details: dict[str, str] = {
        "lm_eval_task": task_name,
        "metric_filter": filter_name,
        "output_type": output_type,
    }
    captured_generation_keys = {
        "temperature",
        "top_p",
        "top_k",
        "max_gen_toks",
        "max_new_tokens",
        "max_tokens",
    }
    for key, value in generation_kwargs.items():
        if key not in captured_generation_keys:
            details[f"generation_{key}"] = (
                value if isinstance(value, str) else json.dumps(value)
            )
    num_fewshot = task_config.get("num_fewshot", raw.get("n-shot", {}).get(task_name))
    if num_fewshot is not None:
        details["num_fewshot"] = str(num_fewshot)
    repeats = task_config.get("repeats")
    if isinstance(repeats, int) and repeats > 0:
        details["repeats"] = str(repeats)
    policy = task_config.get("repeat_scoring") or {}
    if policy.get("enabled"):
        details["repeat_scoring"] = json.dumps(policy, sort_keys=True)
        details["evaluation_variant"] = "repeat-scoring-v1"
        protocol = raw.get("repeat_protocols", {}).get(task_name)
        if protocol:
            details["repeat_protocol"] = json.dumps(protocol, sort_keys=True)
    elif task_name.endswith(SELF_CONSISTENCY_SUFFIX):
        details["evaluation_variant"] = "self_consistency"
    limit = raw.get("config", {}).get("limit")
    if limit is not None:
        details["limit"] = str(limit)
    for key in ("fewshot_as_multiturn", "chat_template_sha", "system_instruction_sha"):
        value = raw.get(key)
        if value is not None:
            details[key] = str(value)

    if not args and not details:
        return None
    return {"generation_args": args, "additional_details": details}


def _source_data(
    raw: dict[str, Any], task_name: str, task_mapping: dict[str, Any]
) -> dict[str, Any]:
    eee = task_mapping["eee"]
    config = _task_config(raw, task_name)
    dataset_id = eee.get("dataset_id") or config.get("dataset_path")
    if not dataset_id:
        # lm-eval often omits configs for aggregate rows. Reuse a single
        # unambiguous Hugging Face dataset ID shared by their scored children.
        related_paths = {
            str(candidate_config["dataset_path"])
            for candidate_name, candidate_config in raw.get("configs", {}).items()
            if isinstance(candidate_name, str)
            and isinstance(candidate_config, dict)
            and candidate_name.startswith(f"{task_name}_")
            and isinstance(candidate_config.get("dataset_path"), str)
            and _looks_like_hf_id(candidate_config["dataset_path"])
        }
        if len(related_paths) == 1:
            dataset_id = related_paths.pop()
    dataset_name = str(dataset_id or eee["benchmark"])
    samples = raw.get("n-samples", {}).get(task_name, {})
    count = samples.get("effective") if isinstance(samples, dict) else None

    if isinstance(dataset_id, str) and _looks_like_hf_id(dataset_id):
        additional_details = {
            "hf_dataset_url": _hf_url(dataset_id, dataset=True)
        }
        value: dict[str, Any] = {
            "dataset_name": dataset_name,
            "source_type": "hf_dataset",
            "hf_repo": dataset_id,
            "additional_details": additional_details,
        }
        split = config.get("test_split") or config.get("validation_split")
        if split:
            value["hf_split"] = str(split)
        if isinstance(count, int):
            value["samples_number"] = count
        dataset_config = config.get("dataset_name")
        if dataset_config:
            additional_details["hf_dataset_config"] = str(dataset_config)
        return value
    return {
        "dataset_name": dataset_name,
        "source_type": "other",
        "additional_details": {"lm_eval_dataset_path": str(dataset_id or "unknown")},
    }


def _metric_config(
    raw: dict[str, Any],
    task_name: str,
    metric: str,
    filter_name: str,
    task_mapping: dict[str, Any],
) -> dict[str, Any]:
    higher = raw.get("higher_is_better", {}).get(task_name, {}).get(metric, True)
    value: dict[str, Any] = {
        "evaluation_description": (
            metric if filter_name == "none" else f"{metric} (filter: {filter_name})"
        ),
        # The harness states no direction for its diagnostics.
        "lower_is_better": not bool(higher) or metric in FAILURE_DIAGNOSTICS,
    }
    # A repeat mean keeps the identity of the metric it averages.
    metric = metric.removesuffix("_mean_repeats")
    known = KNOWN_METRICS.get(metric)
    pass_at_match = re.fullmatch(r"pass(?:@|_at_)(\d+)", metric)
    if known is None and pass_at_match:
        k = int(pass_at_match.group(1))
        known = {
            "metric_id": f"pass_at_{k}",
            "metric_name": f"pass@{k}",
            "metric_kind": "pass_rate",
            "metric_unit": "proportion",
            "min_score": 0.0,
            "max_score": 1.0,
            "metric_parameters": {"k": k},
        }
    if known:
        value.update(known)
        value["score_type"] = "continuous"
    else:
        namespace = str(
            task_mapping["eee"].get("metric_namespace")
            or task_mapping["eee"]["benchmark"]
        )
        metric_suffix = re.sub(r"[^a-z0-9]+", "_", metric.lower()).strip("_")
        for root in task_mapping["eee"].get("metric_variant_roots", []):
            prefix = f"{root}_"
            if metric.startswith(prefix):
                variant = re.sub(
                    r"[^a-z0-9]+", "_", metric.removeprefix(prefix).lower()
                ).strip("_")
                metric_suffix = f"{root}.{variant}"
                break
        metric_namespace = re.sub(
            r"[^a-z0-9]+", "_", namespace.lower()
        ).strip("_")
        value["metric_id"] = f"{metric_namespace}.{metric_suffix}"
        value["metric_name"] = metric
    overrides = task_mapping["eee"].get("metric_overrides", {})
    override = overrides.get(f"{metric},{filter_name}") or overrides.get(metric)
    if override:
        # The mapping's defaults describe the metrics it names, not the harness's others (lengths, diagnostics).
        value.update(task_mapping["eee"].get("metric_defaults", {}))
        template_values = {
            "benchmark": str(task_mapping["eee"]["benchmark"]),
            "split": str(task_mapping["eee"].get("split") or "overall"),
            "filter": filter_name,
        }
        value.update(
            {
                key: (
                    item.format_map(template_values)
                    if isinstance(item, str)
                    else item
                )
                for key, item in override.items()
            }
        )
        value["score_type"] = "continuous"
    return value


def _uncertainty(
    raw: dict[str, Any],
    task_name: str,
    metric: str,
    filter_name: str,
    task_results: dict[str, Any],
) -> dict[str, Any] | None:
    value: dict[str, Any] = {}
    stderr = task_results.get(f"{metric}_stderr,{filter_name}")
    if isinstance(stderr, (int, float)) and not isinstance(stderr, bool):
        value["standard_error"] = {
            "value": float(stderr),
            "method": "bootstrap",
        }
    samples = raw.get("n-samples", {}).get(task_name, {})
    count = samples.get("effective") if isinstance(samples, dict) else None
    if isinstance(count, int):
        value["num_samples"] = count
    return value or None


def _evaluation_result(
    raw: dict[str, Any],
    task_name: str,
    result_key: str,
    score: float,
    task_mapping: dict[str, Any],
    evaluation_timestamp: str,
    warnings: list[str],
) -> dict[str, Any]:
    metric, filter_name = _metric_parts(result_key)
    evaluation_name = _evaluation_name(task_mapping["eee"])
    result_id = hashlib.sha256(
        f"{task_name}\0{result_key}\0{score}".encode()
    ).hexdigest()
    value: dict[str, Any] = {
        "evaluation_result_id": result_id,
        "evaluation_name": evaluation_name,
        "source_data": _source_data(raw, task_name, task_mapping),
        "evaluation_timestamp": evaluation_timestamp,
        "metric_config": _metric_config(
            raw, task_name, metric, filter_name, task_mapping
        ),
        "score_details": {"score": score},
    }
    uncertainty = _uncertainty(
        raw, task_name, metric, filter_name, raw["results"][task_name]
    )
    if uncertainty:
        value["score_details"]["uncertainty"] = uncertainty
    generation = _generation_config(raw, task_name, filter_name, warnings)
    if generation:
        value["generation_config"] = generation
    return value


def _extract_prompt(sample: dict[str, Any]) -> str:
    arguments = sample.get("arguments", {})
    if not isinstance(arguments, dict) or not arguments:
        return str(sample.get("doc", sample.get("input", "")))
    first = arguments.get("gen_args_0", {})
    return str(first.get("arg_0", "")) if isinstance(first, dict) else ""


def _extract_choices(sample: dict[str, Any]) -> list[str] | None:
    arguments = sample.get("arguments", {})
    if not isinstance(arguments, dict) or "gen_args_1" not in arguments:
        return None
    choices: list[str] = []
    index = 0
    while f"gen_args_{index}" in arguments:
        argument = arguments[f"gen_args_{index}"]
        if isinstance(argument, dict) and "arg_1" in argument:
            choices.append(str(argument["arg_1"]).strip())
        index += 1
    return choices or None


def _extract_output(sample: dict[str, Any], choices: list[str] | None) -> str:
    source = sample.get("filtered_resps") or sample.get("resps") or []
    if choices:
        try:
            scores = []
            for response in source:
                item = response[0] if isinstance(response, list) else response
                item = item[0] if isinstance(item, list) else item
                scores.append(float(item))
            return choices[scores.index(max(scores))]
        except (TypeError, ValueError, IndexError):
            return str(source)
    first = source[0] if source else ""
    if isinstance(first, list):
        first = first[0] if first else ""
    return str(first)


def _sample_score(
    sample: dict[str, Any], result_keys: Iterable[str]
) -> tuple[float, bool] | None:
    """Return the first exported metric with a scalar score for this filter."""
    sample_filter = str(sample.get("filter", "none"))
    for result_key in result_keys:
        metric_name, separator, result_filter = result_key.partition(",")
        if separator and result_filter != sample_filter:
            continue
        value = sample.get(metric_name.removesuffix("_mean_repeats").partition("_pass@")[0])
        if isinstance(value, bool):
            return float(value), value
        if isinstance(value, (int, float)) and math.isfinite(value):
            score = float(value)
            return score, score == 1.0
    return None


def _convert_sample(
    sample: dict[str, Any],
    evaluation_id: str,
    model_id: str,
    canonical_name: str,
    result_keys: Iterable[str],
) -> dict[str, Any] | None:
    sample_score = _sample_score(sample, result_keys)
    if sample_score is None:
        return None
    prompt = _extract_prompt(sample)
    target = str(sample.get("target", ""))
    choices = _extract_choices(sample)
    output = _extract_output(sample, choices)
    score, is_correct = sample_score
    filter_name = str(sample.get("filter", "none"))
    sample_hash = hashlib.sha256(
        json.dumps(
            {"raw": prompt, "reference": target},
            sort_keys=True,
            ensure_ascii=False,
        ).encode()
    ).hexdigest()
    return {
        "schema_version": EEE_SCHEMA_VERSION,
        "evaluation_id": evaluation_id,
        "model_id": model_id,
        "evaluation_name": canonical_name,
        "sample_id": str(sample.get("doc_id", 0)),
        "sample_hash": sample_hash,
        "interaction_type": "single_turn",
        "input": {
            "raw": prompt,
            "reference": [target],
            "choices": choices,
        },
        "output": {"raw": [output]},
        "answer_attribution": [
            {
                "turn_idx": 0,
                "source": "output.raw",
                "extracted_value": output,
                "extraction_method": ("none" if filter_name == "none" else filter_name),
                "is_terminal": True,
            }
        ],
        "evaluation": {"score": score, "is_correct": is_correct},
        "metadata": {
            "doc_hash": str(sample.get("doc_hash", "")),
            "prompt_hash": str(sample.get("prompt_hash", "")),
            "target_hash": str(sample.get("target_hash", "")),
            "filter": filter_name,
            **({"repeat_index": str(sample["repeat_index"])} if "repeat_index" in sample else {}),
        },
    }


def _sample_file(results_file: Path, task_name: str) -> Path | None:
    prefix = f"samples_{task_name}_"
    matches = sorted(
        path
        for path in results_file.parent.glob(f"**/{prefix}*.jsonl")
        if re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T.+",
            path.name[len(prefix) : -len(".jsonl")],
        )
    )
    return matches[-1] if matches else None


def _sample_priority(record: dict[str, Any]) -> int:
    identity = {
        "evaluation_name": record["evaluation_name"],
        "sample_id": record["sample_id"],
        "sample_hash": record["sample_hash"],
        "filter": record["metadata"]["filter"],
    }
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()
    ).digest()
    return int.from_bytes(digest, byteorder="big")


def _attempt_samples(sample):
    indices = sample.get("repeat_indices")
    if indices is None:
        yield sample
        return
    for index in indices:
        attempt = dict(sample)
        attempt["doc_id"] = f"{sample['doc_id']}/repeat-{index}"
        attempt["repeat_index"] = index
        for key in sample.get("metrics", []):
            attempt[key] = sample[key][index]
        attempt["resps"] = [[request[index]] for request in sample.get("resps", [])]
        attempt["filtered_resps"] = [request[index] for request in sample.get("filtered_resps", [])]
        yield attempt


def _load_samples(
    sample_path: Path,
    evaluation_id: str,
    model_id: str,
    canonical_name: str,
    result_keys: Iterable[str],
    max_samples: int | None,
) -> tuple[list[dict[str, Any]], int, int]:
    """Load scorable samples, optionally retaining a deterministic hash sample."""
    rows: list[dict[str, Any]] = []
    heap: list[tuple[int, int, int, dict[str, Any]]] = []
    source_rows = 0
    scorable_rows = 0
    metric_keys = tuple(result_keys)
    with sample_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                sample = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ExportError(f"{sample_path}:{line_number}: {exc}") from exc
            for attempt in _attempt_samples(sample):
                source_rows += 1
                converted = _convert_sample(
                    attempt,
                    evaluation_id,
                    model_id,
                    canonical_name,
                    metric_keys,
                )
                if converted is None:
                    continue
                scorable_rows += 1
                if max_samples is None:
                    rows.append(converted)
                    continue
                priority = _sample_priority(converted)
                item = (-priority, -scorable_rows, scorable_rows, converted)
                if len(heap) < max_samples:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)
    if max_samples is not None:
        rows = [item[3] for item in sorted(heap, key=lambda item: item[2])]
    return rows, source_rows, scorable_rows


def _hf_metric(
    task_results: dict[str, Any], candidates: list[str]
) -> tuple[str, float] | None:
    numeric = dict(_numeric_metrics(task_results))
    for candidate in candidates:
        if candidate in numeric:
            return candidate, numeric[candidate]
    return None


def _selected_metrics(
    raw: dict[str, Any],
    task_name: str,
    task_results: dict[str, Any],
    task_mapping: dict[str, Any],
) -> list[tuple[str, float]]:
    candidates = _metric_candidates(raw, task_name, task_mapping["eee"])
    selected = _hf_metric(task_results, candidates) if candidates else None
    if selected:
        return [selected]
    # Derived pass@k scores are exported only when a mapping selects them.
    return [(k, v) for k, v in _numeric_metrics(task_results) if "_pass@" not in k]


def _yaml_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _hf_yaml(entry: dict[str, Any]) -> str:
    lines = [
        "- dataset:",
        f"    id: {_yaml_string(entry['dataset_id'])}",
        f"    task_id: {_yaml_string(entry['task_id'])}",
        f"  value: {entry['value']!r}",
        f"  date: {_yaml_string(entry['date'])}",
        "  source:",
        f"    url: {_yaml_string(entry['source_url'])}",
        '    name: "Every Eval Ever"',
        f"  notes: {_yaml_string(entry['notes'])}",
    ]
    return "\n".join(lines) + "\n"


def _notes(raw: dict[str, Any], task_name: str, metric_key: str) -> str:
    config = _task_config(raw, task_name)
    generation = _generation_config(raw, task_name, "none", [])
    args = generation.get("generation_args", {}) if generation else {}
    parts = [
        f"lm-eval {raw.get('lm_eval_version', 'unknown')}",
        f"task={task_name}",
        f"metric={metric_key}",
    ]
    if config.get("num_fewshot") is not None:
        parts.append(f"{config['num_fewshot']}-shot")
    if "temperature" in args:
        parts.append(f"temperature={args['temperature']}")
    if "max_tokens" in args:
        parts.append(f"max_tokens={args['max_tokens']}")
    if raw.get("fewshot_as_multiturn"):
        parts.append("fewshot_as_multiturn=true")
    if raw.get("chat_template"):
        parts.append("chat_template=true")
    return "; ".join(parts)


def _installed_package_version(raw: dict[str, Any], package: str) -> str | None:
    environment = raw.get("pretty_env_info")
    if not isinstance(environment, str):
        return None
    match = re.search(
        rf"^\[(?:pip3|conda)\]\s+{re.escape(package)}(?:==|\s+)([^\s]+)",
        environment,
        re.MULTILINE | re.IGNORECASE,
    )
    return match.group(1) if match else None


def _validate_record(record: dict[str, Any], path: str) -> list[str]:
    errors: list[str] = []
    required = {
        "schema_version",
        "evaluation_id",
        "retrieved_timestamp",
        "source_metadata",
        "model_info",
        "eval_library",
        "evaluation_results",
    }
    missing = sorted(required - record.keys())
    if missing:
        errors.append(f"{path}: missing top-level fields: {', '.join(missing)}")
    if record.get("schema_version") != EEE_SCHEMA_VERSION:
        errors.append(f"{path}: expected EEE schema_version {EEE_SCHEMA_VERSION}")
    model = record.get("model_info", {})
    if not model.get("name") or not model.get("id"):
        errors.append(f"{path}: model_info requires name and id")
    elif not _looks_like_hf_id(model["id"]):
        errors.append(f"{path}: model_info.id must use owner/model format")
    else:
        model_details = model.get("additional_details", {})
        if model_details.get("deployment_type") not in DEPLOYMENT_TYPES:
            errors.append(f"{path}: model_info.additional_details.deployment_type must be one of {DEPLOYMENT_TYPES}")
        if model_details.get("model_availability") not in MODEL_AVAILABILITY:
            errors.append(f"{path}: model_info.additional_details.model_availability must be one of {MODEL_AVAILABILITY}")
        if (
            model_details.get("model_availability") == "open_weights"
            and model_details.get("hf_model_url") != _hf_url(model["id"])
        ):
            errors.append(f"{path}: model_info requires the direct Hugging Face URL")
    detailed = record.get("detailed_evaluation_results")
    if detailed is not None and (
        detailed.get("format") != "jsonl" or not SAMPLES_FILE_PATH.fullmatch(str(detailed.get("file_path", "")))
    ):
        errors.append(
            f"{path}: detailed_evaluation_results must be a jsonl file at "
            "data/<benchmark>/<developer>/<model>/<uuid>_samples.jsonl"
        )
    results = record.get("evaluation_results")
    if not isinstance(results, list) or not results:
        errors.append(f"{path}: evaluation_results must be non-empty")
    else:
        for index, result in enumerate(results):
            label = f"{path}: evaluation_results[{index}]"
            for key in (
                "evaluation_name",
                "source_data",
                "metric_config",
                "score_details",
            ):
                if key not in result:
                    errors.append(f"{label}: missing {key}")
            if not _uses_evaluation_name_scheme(result.get("evaluation_name")):
                errors.append(
                    f"{label}: evaluation_name must use "
                    "[composite.]family.benchmark.split dot notation"
                )
            source_data = result.get("source_data", {})
            if source_data.get("source_type") == "hf_dataset":
                dataset_id = source_data.get("hf_repo")
                if not isinstance(dataset_id, str) or not _looks_like_hf_id(
                    dataset_id
                ):
                    errors.append(f"{label}: hf_repo must use owner/dataset format")
                else:
                    if source_data.get("dataset_name") != dataset_id:
                        errors.append(
                            f"{label}: dataset_name must match the Hugging Face ID"
                        )
                    source_details = source_data.get("additional_details", {})
                    if source_details.get("hf_dataset_url") != _hf_url(
                        dataset_id, dataset=True
                    ):
                        errors.append(
                            f"{label}: source_data requires the direct "
                            "Hugging Face dataset URL"
                        )
            score = result.get("score_details", {}).get("score")
            if not isinstance(score, (int, float)) or isinstance(score, bool):
                errors.append(f"{label}: score must be numeric")
            metric_config = result.get("metric_config", {})
            if "lower_is_better" not in metric_config:
                errors.append(f"{label}: metric_config.lower_is_better is required")
            if isinstance(score, (int, float)) and not isinstance(score, bool):
                minimum = metric_config.get("min_score")
                maximum = metric_config.get("max_score")
                if isinstance(minimum, (int, float)) and score < minimum:
                    errors.append(f"{label}: score is below metric_config.min_score")
                if isinstance(maximum, (int, float)) and score > maximum:
                    errors.append(f"{label}: score exceeds metric_config.max_score")
    return errors


def _validate_instance(record: dict[str, Any], path: str) -> list[str]:
    errors: list[str] = []
    required = {
        "schema_version",
        "evaluation_id",
        "model_id",
        "evaluation_name",
        "sample_id",
        "interaction_type",
        "input",
        "answer_attribution",
        "evaluation",
    }
    missing = sorted(required - record.keys())
    if missing:
        errors.append(f"{path}: missing instance fields: {', '.join(missing)}")
    if record.get("schema_version") != EEE_SCHEMA_VERSION:
        errors.append(f"{path}: expected instance schema_version {EEE_SCHEMA_VERSION}")
    if record.get("interaction_type") != "single_turn":
        errors.append(f"{path}: lm-eval export must be single_turn")
    if not _uses_evaluation_name_scheme(record.get("evaluation_name")):
        errors.append(
            f"{path}: evaluation_name must use "
            "[composite.]family.benchmark.split dot notation"
        )
    input_data = record.get("input", {})
    if not isinstance(input_data.get("raw"), str) or not isinstance(
        input_data.get("reference"), list
    ):
        errors.append(f"{path}: input requires raw text and a reference list")
    evaluation = record.get("evaluation", {})
    if not isinstance(evaluation.get("score"), (int, float)) or isinstance(
        evaluation.get("score"), bool
    ):
        errors.append(f"{path}: evaluation.score must be numeric")
    if not isinstance(evaluation.get("is_correct"), bool):
        errors.append(f"{path}: evaluation.is_correct must be boolean")
    return errors


def export_results(
    results_path: Path,
    output_dir: Path,
    mapping_file: Path = DEFAULT_MAPPING_FILE,
    *,
    model_id_override: str | None = None,
    model_name_override: str | None = None,
    source_organization_name: str = "Swiss AI Initiative",
    source_organization_url: str | None = "https://www.swiss-ai.org/",
    evaluator_relationship: str | None = None,
    include_samples: bool = False,
    max_samples_per_task: int | None = None,
    datastore_collection: str | None = None,
    strict_mappings: bool = False,
    exclude_tasks: Iterable[str] = (),
    aggregate_only_tasks: Iterable[str] = (),
    retrieved_timestamp: str | None = None,
    source_details: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Export one completed lm-eval run and return its manifest."""
    if max_samples_per_task is not None:
        if max_samples_per_task < 1:
            raise ExportError("max_samples_per_task must be a positive integer")
        if not include_samples:
            raise ExportError("max_samples_per_task requires include_samples=True")
    if datastore_collection is not None and not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]*", datastore_collection
    ):
        raise ExportError(
            "datastore_collection must be one safe directory name containing only "
            "letters, numbers, dots, underscores, or hyphens"
        )
    results_file = _find_results_file(results_path)
    raw = _read_json(results_file)
    if not isinstance(raw.get("results"), dict):
        raise ExportError(f"{results_file} has no lm-eval results object")
    mapping = _load_mapping(mapping_file)
    model_id = _model_id(raw, model_id_override)
    developer, repo_model_name = model_id.split("/", 1)
    display_model_name = model_name_override or repo_model_name
    relationship = evaluator_relationship or (
        "first_party" if developer.lower() == "swiss-ai" else "third_party"
    )
    source_bytes = results_file.read_bytes()
    source_sha = hashlib.sha256(source_bytes).hexdigest()
    evaluation_timestamp = _epoch_string(raw.get("date"), results_file.stat().st_mtime)
    retrieved = _epoch_string(retrieved_timestamp, time.time())
    warnings: list[str] = []
    internally_named: list[str] = []
    numeric_tasks: dict[str, list[str]] = {}
    metric_mismatches: dict[str, tuple[list[str], list[str]]] = {}
    resolved_task_aliases: dict[str, str] = {}
    grouped: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    excluded_tasks = set(exclude_tasks)
    aggregate_only: set[str] = set()
    for selector in set(aggregate_only_tasks):
        aggregate_task, descendants = _group_descendants(raw, selector)
        aggregate_only.add(aggregate_task)
        excluded_tasks.update(descendants)
        excluded_tasks.discard(aggregate_task)

    for task_name, task_results in raw["results"].items():
        if task_name in excluded_tasks:
            continue
        if not isinstance(task_results, dict):
            continue
        available_metrics = [key for key, _ in _numeric_metrics(task_results)]
        if not available_metrics:
            continue
        numeric_tasks[task_name] = available_metrics
        task_mapping, mapped_task_name = _resolve_task_mapping(
            raw, mapping, task_name
        )
        if not task_mapping:
            task_mapping = _internal_task_mapping(raw, task_name)
            internally_named.append(task_name)
        elif mapped_task_name != task_name:
            resolved_task_aliases[task_name] = str(mapped_task_name)
        candidates = _metric_candidates(raw, task_name, task_mapping["eee"])
        if candidates and _hf_metric(task_results, candidates) is None:
            metric_mismatches[task_name] = (
                available_metrics,
                list(candidates),
            )
        collection = (
            task_mapping["eee"].get("collection")
            or task_mapping["eee"]["benchmark"]
        )
        grouped[str(collection)].append((task_name, task_mapping))

    if not numeric_tasks:
        raise ExportError(
            "The lm-eval results file contains no tasks with numeric scores.\n"
            f"Results file: {results_file}\n"
            "Check that the run completed successfully and that its `results` "
            "object contains scored leaf or aggregate tasks."
        )
    if strict_mappings and (internally_named or metric_mismatches):
        details = []
        if internally_named:
            details.append(
                "Unmapped lm-eval tasks: " + _format_items(internally_named)
            )
        if metric_mismatches:
            details.append(
                "Mapped tasks without a configured metric match: "
                + _format_items(metric_mismatches)
            )
        raise ExportError("\n".join(details))
    for task_name, (available, candidates) in sorted(metric_mismatches.items()):
        warnings.append(
            f"{task_name}: mapped, but available metrics "
            f"[{_format_items(available)}] do not match configured candidates "
            f"[{_format_items(candidates)}]; exported all numeric metrics"
        )

    records_manifest: list[dict[str, Any]] = []
    capped_sample_tasks: list[str] = []
    unscored_sample_tasks: list[str] = []
    missing_sample_tasks: list[str] = []
    for benchmark, task_entries in sorted(grouped.items()):
        record_uuid = _stable_uuid(source_sha, benchmark, model_id)
        evaluation_id = f"{benchmark}/{model_id}/{retrieved}"
        record_results: list[dict[str, Any]] = []
        instance_rows: list[dict[str, Any]] = []
        hf_entries: list[dict[str, Any]] = []
        record_source_sample_rows = 0
        record_scorable_sample_rows = 0
        record_capped_sample_tasks = 0

        for task_name, task_mapping in task_entries:
            task_results = raw["results"][task_name]
            selected_metrics = _selected_metrics(
                raw, task_name, task_results, task_mapping
            )
            if not selected_metrics:
                warnings.append(
                    f"{task_name}: none of the configured EEE metric "
                    "candidates were present"
                )
            for result_key, score in selected_metrics:
                record_results.append(
                    _evaluation_result(
                        raw,
                        task_name,
                        result_key,
                        score,
                        task_mapping,
                        evaluation_timestamp,
                        warnings,
                    )
                )

            if include_samples:
                sample_path = _sample_file(results_file, task_name)
                if sample_path is None:
                    missing_sample_tasks.append(task_name)
                else:
                    task_samples, source_rows, scorable_rows = _load_samples(
                        sample_path,
                        evaluation_id,
                        model_id,
                        _evaluation_name(task_mapping["eee"]),
                        [key for key, _ in selected_metrics],
                        max_samples_per_task,
                    )
                    instance_rows.extend(task_samples)
                    record_source_sample_rows += source_rows
                    record_scorable_sample_rows += scorable_rows
                    if source_rows and not scorable_rows:
                        unscored_sample_tasks.append(task_name)
                    if (
                        max_samples_per_task is not None
                        and scorable_rows > max_samples_per_task
                    ):
                        capped_sample_tasks.append(task_name)
                        record_capped_sample_tasks += 1

            hf = task_mapping.get("huggingface")
            if hf:
                hf_candidates = _metric_candidates(raw, task_name, hf) or []
                selected = _hf_metric(dict(selected_metrics), hf_candidates)
                if selected is None:
                    warnings.append(
                        f"{task_name}: none of the configured Hugging Face "
                        "metric candidates were present"
                    )
                else:
                    metric_key, value = selected
                    flat_url = (
                        "https://huggingface.co/datasets/"
                        f"{mapping['datastore']['repo_id']}/blob/"
                        f"{mapping['datastore']['revision']}/flat/objects/"
                        f"{record_uuid[:2]}/{record_uuid[2:4]}/{record_uuid}.json"
                    )
                    hf_entries.append(
                        {
                            "dataset_id": hf["dataset_id"],
                            "task_id": hf["task_id"],
                            "value": value,
                            "date": _iso_date(evaluation_timestamp),
                            "source_url": flat_url,
                            "notes": _notes(raw, task_name, metric_key),
                        }
                    )

        raw_config = raw.get("config", {})
        library_details = {
            "git_hash": str(raw.get("git_hash") or "unknown"),
        }
        if include_samples:
            library_details["instance_sample_source_rows"] = str(
                record_source_sample_rows
            )
            library_details["instance_sample_scorable_rows"] = str(
                record_scorable_sample_rows
            )
            library_details["instance_samples_exported"] = str(len(instance_rows))
            if max_samples_per_task is not None:
                library_details["instance_sample_cap_per_task"] = str(
                    max_samples_per_task
                )
                library_details["instance_sample_selection"] = (
                    "deterministic lowest SHA-256 priorities per lm-eval task"
                )
                library_details["instance_sample_tasks_capped"] = str(
                    record_capped_sample_tasks
                )
        for key in (
            "batch_size",
            "device",
            "limit",
            "bootstrap_iters",
            "random_seed",
            "numpy_seed",
            "torch_seed",
            "fewshot_seed",
        ):
            value = raw_config.get(key)
            if value is not None:
                library_details[key] = str(value)
        task_hashes = raw.get("task_hashes")
        if isinstance(task_hashes, dict) and task_hashes:
            record_tasks = {name for name, _ in task_entries}
            scoped_hashes = {
                task_name: task_hash
                for task_name, task_hash in task_hashes.items()
                if task_name in record_tasks
                or any(name.startswith(f"{task_name}_") for name in record_tasks)
            }
            if scoped_hashes:
                library_details["task_hashes"] = json.dumps(
                    scoped_hashes, sort_keys=True
                )

        record: dict[str, Any] = {
            "schema_version": EEE_SCHEMA_VERSION,
            "evaluation_id": evaluation_id,
            "evaluation_timestamp": evaluation_timestamp,
            "retrieved_timestamp": retrieved,
            "source_metadata": {
                "source_name": "SwissAI lm-evaluation-harness run",
                "source_type": "evaluation_run",
                "source_organization_name": source_organization_name,
                "evaluator_relationship": relationship,
            },
            "eval_library": {
                "name": "lm_eval",
                "version": str(raw.get("lm_eval_version") or "unknown"),
                "additional_details": library_details,
            },
            "model_info": {
                "name": display_model_name,
                "id": model_id,
                "developer": developer,
            },
            "evaluation_results": record_results,
        }
        if source_details:
            record["source_metadata"]["additional_details"] = dict(source_details)
        if source_organization_url:
            record["source_metadata"]["source_organization_url"] = (
                source_organization_url
            )

        engine = str(raw_config.get("model") or "")
        engine_name = {"hf": "transformers"}.get(engine, engine)
        if engine_name:
            engine_data: dict[str, str] = {"name": engine_name}
            if engine == "hf" and raw.get("transformers_version"):
                engine_data["version"] = str(raw["transformers_version"])
            elif package_version := _installed_package_version(raw, engine_name):
                engine_data["version"] = package_version
            record["model_info"]["inference_engine"] = engine_data
        self_deployed = engine in SELF_DEPLOYED_ENGINES
        model_detail_values = {
            "deployment_type": (
                "self_deployed"
                if self_deployed
                else ("externally_managed" if engine else "unknown")
            ),
            "model_availability": "open_weights" if self_deployed else "unknown",
            "revision": raw_config.get("model_revision"),
            "sha": raw_config.get("model_sha"),
            "dtype": raw_config.get("model_dtype"),
            "num_parameters": raw_config.get("model_num_parameters"),
            "model_args": raw_config.get("model_args"),
        }
        if self_deployed:
            model_detail_values["hf_model_url"] = _hf_url(model_id)
        model_details = {
            key: str(value)
            for key, value in model_detail_values.items()
            if value not in (None, "")
        }
        if model_details:
            record["model_info"]["additional_details"] = model_details

        record_dir = (
            output_dir
            / "eee/data"
            / (datastore_collection or benchmark)
            / developer
            / repo_model_name
        )
        record_path = record_dir / f"{record_uuid}.json"
        samples_path: Path | None = None
        if instance_rows:
            samples_path = record_dir / f"{record_uuid}_samples.jsonl"
            samples_path.parent.mkdir(parents=True, exist_ok=True)
            with samples_path.open("w", encoding="utf-8") as handle:
                for row in instance_rows:
                    handle.write(json.dumps(row, ensure_ascii=True) + "\n")
            record["detailed_evaluation_results"] = {
                "format": "jsonl",
                "file_path": str(samples_path.relative_to(output_dir / "eee")),
                "hash_algorithm": "sha256",
                "checksum": hashlib.sha256(samples_path.read_bytes()).hexdigest(),
                "total_rows": len(instance_rows),
            }

        record = _publishable(record)
        validation_errors = _validate_record(record, str(record_path))
        if validation_errors:
            raise ExportError("\n".join(validation_errors))
        _write_json(record_path, record)

        hf_path: Path | None = None
        if hf_entries:
            hf_path = (
                output_dir
                / "huggingface/.eval_results"
                / f"{re.sub(r'[^a-z0-9]+', '-', benchmark.lower()).strip('-')}.yaml"
            )
            hf_path.parent.mkdir(parents=True, exist_ok=True)
            with hf_path.open("w", encoding="utf-8") as handle:
                for entry in hf_entries:
                    handle.write(_hf_yaml(entry))

        records_manifest.append(
            {
                "benchmark": benchmark,
                "lm_eval_tasks": [name for name, _ in task_entries],
                "uuid": record_uuid,
                "eee_record": str(record_path.relative_to(output_dir)),
                "instance_results": (
                    str(samples_path.relative_to(output_dir)) if samples_path else None
                ),
                "huggingface_preview": (
                    str(hf_path.relative_to(output_dir)) if hf_path else None
                ),
            }
        )

    if missing_sample_tasks:
        warnings.append(
            f"{len(set(missing_sample_tasks))} task(s) had no exact sample JSONL: "
            + _format_items(missing_sample_tasks)
        )
    if unscored_sample_tasks:
        warnings.append(
            f"{len(set(unscored_sample_tasks))} task(s) had no scalar per-sample "
            "value for an exported metric and were omitted from instance data: "
            + _format_items(unscored_sample_tasks)
        )

    manifest = {
        "format_version": 1,
        "source_results": str(results_file),
        "source_sha256": source_sha,
        "model_id": model_id,
        "model_name": display_model_name,
        "evaluation_timestamp": evaluation_timestamp,
        "retrieved_timestamp": retrieved,
        "mapping_file": str(mapping_file),
        "mapping_version": mapping["mapping_version"],
        "eee_schema_version": EEE_SCHEMA_VERSION,
        "records": records_manifest,
        "datastore_collection": datastore_collection,
        "max_samples_per_task": max_samples_per_task,
        "capped_sample_tasks": sorted(set(capped_sample_tasks)),
        "unscored_sample_tasks": sorted(set(unscored_sample_tasks)),
        "missing_sample_tasks": sorted(set(missing_sample_tasks)),
        "internally_named_tasks": sorted(internally_named),
        "aggregate_only_tasks": sorted(aggregate_only),
        "excluded_tasks": sorted(excluded_tasks),
        "skipped_unmapped_tasks": [],
        "resolved_task_aliases": dict(sorted(resolved_task_aliases.items())),
        "warnings": sorted(set(warnings)),
        "publishing_performed": False,
    }
    _write_manifest(output_dir, manifest)
    return manifest


def _task_export_dirs(output_dir: Path) -> list[Path]:
    """Task export directories under `output_dir`: itself if it has a manifest, else nested task dirs with one."""
    if (output_dir / MANIFEST_FILENAME).is_file() or (output_dir / LEGACY_MANIFEST_FILENAME).is_file():
        return [output_dir]
    if output_dir.is_dir():
        nested = sorted(
            {p.parent for p in output_dir.rglob(MANIFEST_FILENAME)}
            | {p.parent for p in output_dir.rglob(LEGACY_MANIFEST_FILENAME)}
        )
        if nested:
            return nested
    return [output_dir]


def _validate_one_export(output_dir: Path) -> list[str]:
    """Validate one task export directory: manifest, aggregate records, checksums, and instance rows."""
    errors: list[str] = []
    manifest_path = _find_manifest(output_dir)
    try:
        manifest = _read_json(manifest_path)
    except ExportError as exc:
        return [str(exc)]
    if manifest.get("publishing_performed") is not False:
        errors.append(f"{manifest_path.name}: publishing_performed must be false")
    for item in manifest.get("records", []):
        record_path = output_dir / item["eee_record"]
        try:
            record = _read_json(record_path)
        except ExportError as exc:
            errors.append(str(exc))
            continue
        errors.extend(_validate_record(record, str(record_path)))
        detailed = record.get("detailed_evaluation_results")
        if detailed:
            samples_path = output_dir / "eee" / detailed.get("file_path", "")
            if not samples_path.is_file():
                errors.append(f"{samples_path}: missing instance results")
            else:
                actual = hashlib.sha256(samples_path.read_bytes()).hexdigest()
                if actual != detailed.get("checksum"):
                    errors.append(f"{samples_path}: checksum mismatch")
                rows = 0
                with samples_path.open(encoding="utf-8") as handle:
                    for line_number, line in enumerate(handle, start=1):
                        if not line.strip():
                            continue
                        rows += 1
                        try:
                            instance = json.loads(line)
                        except json.JSONDecodeError as exc:
                            errors.append(f"{samples_path}:{line_number}: {exc}")
                            continue
                        errors.extend(
                            _validate_instance(
                                instance, f"{samples_path}:{line_number}"
                            )
                        )
                if rows != detailed.get("total_rows"):
                    errors.append(f"{samples_path}: row-count mismatch")
        hf_preview = item.get("huggingface_preview")
        if hf_preview and not (output_dir / hf_preview).is_file():
            errors.append(f"{output_dir / hf_preview}: missing HF preview")
    return errors


def validate_export(output_dir: Path) -> list[str]:
    """Validate the exporter manifest, aggregate records, and checksums (one task export or a multi-task folder)."""
    errors: list[str] = []
    for task_dir in _task_export_dirs(output_dir):
        errors.extend(_validate_one_export(task_dir))
    return errors


def find_official_validator(validator: str | None = None) -> str | None:
    """Path to the official `every_eval_ever` executable, or None if not installed.

    Uses `validator` if given, else EEE_VALIDATOR, else `every_eval_ever` on PATH.
    Raises ExportError if an explicit `validator` or EEE_VALIDATOR is set but not executable.
    """
    chosen = validator if validator is not None else os.environ.get("EEE_VALIDATOR", "")
    if chosen:
        resolved = shutil.which(chosen)
        if resolved:
            return resolved
        path = Path(chosen)
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
        raise ExportError(f"every_eval_ever validator is not executable: {chosen}")
    return shutil.which("every_eval_ever")


def _eee_files_by_root(output_dir: Path) -> dict[Path, list[Path]]:
    """Map each `eee/` root under `output_dir` to its sorted aggregate `.json` and sample `.jsonl` files."""
    data_dirs: list[Path] = []
    if (output_dir / "eee" / "data").is_dir():
        data_dirs.append(output_dir / "eee" / "data")
    elif (output_dir / "data").is_dir():
        data_dirs.append(output_dir / "data")
    elif output_dir.is_dir():
        data_dirs.extend(
            sorted(p for p in output_dir.rglob("data") if p.is_dir() and p.parent.name == "eee")
        )
    grouped: dict[Path, list[Path]] = {}
    for data_dir in data_dirs:
        eee_root = data_dir.parent.resolve()
        files = sorted(
            path.resolve()
            for path in data_dir.rglob("*")
            if path.is_file() and path.suffix in (".json", ".jsonl")
        )
        if files:
            grouped[eee_root] = files
    return grouped


def _format_validator_issue(item: Any) -> str:
    if isinstance(item, dict):
        loc = item.get("loc") or item.get("code")
        msg = item.get("msg") or item.get("message")
        if loc and msg:
            return f"{loc}: {msg}"
        if msg:
            return str(msg)
        return json.dumps(item, sort_keys=True)
    return str(item)


def official_validate(output_dir: Path, validator: str | None = None) -> tuple[int, list[str]]:
    """Run the official `every_eval_ever validate` CLI on every record and sample file under `output_dir`.

    Returns (number of files checked, errors and warnings). Both errors and warnings are returned because
    `every_eval_ever validate` treats warnings as not merge-ready (exit 2).
    """
    executable = find_official_validator(validator)
    if executable is None:
        raise ExportError(
            "every_eval_ever is not installed (install requirements/eee-runtime.lock or set EEE_VALIDATOR)"
        )
    grouped = _eee_files_by_root(output_dir)
    total_files = 0
    issues: list[str] = []
    # Strip launcher PYTHONPATH (e.g. Inspect's sandbox_patches sitecustomize or lmms-eval's checkout)
    # so it cannot shadow packages or trigger startup imports inside the validator's own venv.
    validator_env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    for eee_root, files in grouped.items():
        rel_paths = [path.relative_to(eee_root).as_posix() for path in files]
        total_files += len(rel_paths)
        done = subprocess.run(
            [executable, "validate", "--format", "json", *rel_paths],
            cwd=eee_root,
            env=validator_env,
            capture_output=True,
            text=True,
            check=False,
        )
        parsed = None
        if done.stdout.strip():
            try:
                parsed = json.loads(done.stdout)
            except json.JSONDecodeError:
                parsed = None
        file_issues: list[str] = []
        if isinstance(parsed, list):
            for report in parsed:
                if not isinstance(report, dict):
                    continue
                label = report.get("file") or str(eee_root)
                for err in report.get("errors") or []:
                    file_issues.append(f"{label}: {_format_validator_issue(err)}")
                for warn in report.get("warnings") or []:
                    file_issues.append(f"{label}: warning: {_format_validator_issue(warn)}")
        if done.returncode != 0 and not file_issues:
            detail = (done.stderr or done.stdout).strip() or f"exit code {done.returncode}"
            file_issues.append(f"{eee_root}: every_eval_ever validate failed: {detail}")
        issues.extend(file_issues)
    return total_files, issues


def _run_official_validation(output_dir: Path, *, required: bool = False, quiet_missing: bool = False) -> list[str]:
    """Run official validation when available (or fail if `required`)."""
    validator = find_official_validator()
    if validator is None:
        if required:
            raise ExportError(
                "every_eval_ever is not installed (install requirements/eee-runtime.lock or set EEE_VALIDATOR)"
            )
        if not quiet_missing:
            print(
                "Note: every_eval_ever not found; ran local checks only (docs/results.md).",
                file=sys.stderr,
            )
        return []
    count, issues = official_validate(output_dir, validator)
    if not issues and count:
        print(f"Validated {count} file(s) with every_eval_ever.")
    return issues


def check_remote_mappings(mapping_file: Path = DEFAULT_MAPPING_FILE) -> list[str]:
    """Check EEE collection names and registered HF benchmark task IDs."""
    mapping = _load_mapping(mapping_file)
    datastore = mapping["datastore"]
    path = urllib.parse.quote("data", safe="/")
    url = (
        "https://huggingface.co/api/datasets/"
        f"{datastore['repo_id']}/tree/{datastore['revision']}/{path}"
        "?recursive=false&expand=false&limit=1000"
    )
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            entries = json.load(response)
    except Exception as exc:
        return [f"Could not read EEE datastore tree: {exc}"]
    available = {
        entry["path"].removeprefix("data/")
        for entry in entries
        if entry.get("type") == "directory"
    }
    configured = {
        task["eee"].get("collection") or task["eee"]["benchmark"]
        for task in mapping["tasks"].values()
    }
    errors = [
        f"EEE collection is not present at data/{name}"
        for name in sorted(configured - available)
    ]
    hf_targets = {
        (task["huggingface"]["dataset_id"], task["huggingface"]["task_id"])
        for task in mapping["tasks"].values()
        if task.get("huggingface")
    }
    for dataset_id, task_id in sorted(hf_targets):
        eval_url = (
            "https://huggingface.co/datasets/"
            f"{urllib.parse.quote(dataset_id, safe='/')}/raw/main/eval.yaml"
        )
        try:
            with urllib.request.urlopen(eval_url, timeout=30) as response:
                eval_yaml = response.read().decode("utf-8")
        except Exception as exc:
            errors.append(
                f"Could not read eval.yaml for HF benchmark {dataset_id}: {exc}"
            )
            continue
        task_pattern = re.compile(
            rf"^\s*-\s+id:\s*[\"']?{re.escape(task_id)}[\"']?\s*(?:#.*)?$",
            re.MULTILINE,
        )
        if not task_pattern.search(eval_yaml):
            errors.append(
                f"HF benchmark {dataset_id} has no task id {task_id!r} in eval.yaml"
            )
    return errors


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export lm-eval results to reviewable EEE records and Hugging "
            "Face .eval_results YAML. This tool never publishes."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    export = subparsers.add_parser("export", help="export a completed run")
    export.add_argument("results_path", type=Path)
    export.add_argument("--output-dir", type=Path, required=True)
    export.add_argument("--mapping-file", type=Path, default=DEFAULT_MAPPING_FILE)
    export.add_argument("--model-id")
    export.add_argument(
        "--model-name",
        help="Release/display name for model_info.name (defaults to the repo name)",
    )
    export.add_argument("--source-organization-name", default="Swiss AI Initiative")
    export.add_argument(
        "--source-organization-url", default="https://www.swiss-ai.org/"
    )
    export.add_argument(
        "--evaluator-relationship",
        choices=["auto", "first_party", "third_party", "collaborative", "other"],
        default="auto",
        help=(
            "Default: first_party for swiss-ai/* models and third_party "
            "for other model owners"
        ),
    )
    export.add_argument("--include-samples", action="store_true")
    export.add_argument(
        "--max-samples-per-task",
        type=int,
        metavar="N",
        help=(
            "with --include-samples, retain at most N deterministic samples "
            "per lm-eval task"
        ),
    )
    export.add_argument(
        "--datastore-collection",
        help=(
            "place every EEE record under one collection directory while "
            "retaining benchmark identities inside each JSON record"
        ),
    )
    export.add_argument(
        "--strict-mappings",
        action="store_true",
        help="fail instead of using internal names for unmapped lm-eval tasks",
    )
    export.add_argument(
        "--exclude-task",
        action="append",
        default=[],
        metavar="TASK",
        help="exclude an exact lm-eval result task (repeatable)",
    )
    export.add_argument(
        "--aggregate-only-task",
        action="append",
        default=[],
        metavar="GROUP",
        help="export a group aggregate but exclude all of its subtasks (repeatable)",
    )
    export.add_argument(
        "--retrieved-timestamp",
        help="Override record-creation epoch (mainly for reproducible rebuilds)",
    )

    launches = subparsers.add_parser(
        "launches",
        help="export every task launched in a folder that has a complete result, with its launch settings",
    )
    launches.add_argument(
        "directory", type=Path,
        help="a run folder (<artifacts dir>/<served name>) or one launch's output folder",
    )
    launches.add_argument("--model-id", required=True, help="owner/model")
    launches.add_argument("--model-name")

    launch = subparsers.add_parser(
        "launch", help="export the complete results of one launch, with its launch settings (what launchers run)"
    )
    launch.add_argument("settings", type=Path, help="the launch's <out dir>/launch_settings/<time>.json")
    launch.add_argument("--model-id", required=True, help="owner/model")
    launch.add_argument("--model-name")
    launch.add_argument("--export-dir-file", type=Path, help=argparse.SUPPRESS)

    validate = subparsers.add_parser(
        "validate", help="validate an existing export directory"
    )
    validate.add_argument("output_dir", type=Path)
    validate.add_argument(
        "--official",
        action="store_true",
        help="require the official every_eval_ever validator (fail if not installed)",
    )

    check = subparsers.add_parser(
        "check-mappings",
        help="read the current EEE datastore tree and check collection names",
    )
    check.add_argument("--mapping-file", type=Path, default=DEFAULT_MAPPING_FILE)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    try:
        if args.command == "export":
            manifest = export_results(
                args.results_path,
                args.output_dir,
                args.mapping_file,
                model_id_override=args.model_id,
                model_name_override=args.model_name,
                source_organization_name=args.source_organization_name,
                source_organization_url=args.source_organization_url,
                evaluator_relationship=(
                    None
                    if args.evaluator_relationship == "auto"
                    else args.evaluator_relationship
                ),
                include_samples=args.include_samples,
                max_samples_per_task=args.max_samples_per_task,
                datastore_collection=args.datastore_collection,
                strict_mappings=args.strict_mappings,
                exclude_tasks=args.exclude_task,
                aggregate_only_tasks=args.aggregate_only_task,
                retrieved_timestamp=args.retrieved_timestamp,
            )
            print(
                f"Exported {len(manifest['records'])} EEE record(s) to "
                f"{args.output_dir}"
            )
            print(
                f"Used internal names for {len(manifest['internally_named_tasks'])} "
                "unmapped task(s); "
                f"{len(manifest['warnings'])} warning(s)."
            )
            if manifest["internally_named_tasks"]:
                print(
                    "Internally named tasks: "
                    + _format_items(manifest["internally_named_tasks"])
                )
            if manifest["excluded_tasks"]:
                print(
                    f"Excluded {len(manifest['excluded_tasks'])} task(s): "
                    + _format_items(manifest["excluded_tasks"])
                )
            if manifest["resolved_task_aliases"]:
                print("Resolved self-consistency task aliases:")
                for source, target in manifest["resolved_task_aliases"].items():
                    print(f"  {source} -> {target}")
            for warning in manifest["warnings"]:
                print(f"Warning: {warning}")
            if manifest["records"]:
                official_errors = _run_official_validation(args.output_dir)
                if official_errors:
                    print("\n".join(official_errors), file=sys.stderr)
                    raise SystemExit(1)
            print("No files were published.")
        elif args.command in ("launch", "launches"):
            from scripts.results.eval_export.launch_export import export_launch, export_launches

            if args.command == "launch":
                output_dir, exported, left_out = export_launch(args.settings, args.model_id, args.model_name)
                if args.export_dir_file and exported:
                    args.export_dir_file.write_text(str(output_dir), encoding="utf-8")
            else:
                output_dir, exported, left_out = export_launches(args.directory, args.model_id, args.model_name)
            print(f"Exported {len(exported)} task(s) to {output_dir}")
            for task, reason in left_out.items():
                print(f"Left out {task}: {reason}")
            if exported:
                official_errors = _run_official_validation(
                    output_dir, quiet_missing=bool(getattr(args, "export_dir_file", None))
                )
                if official_errors:
                    print("\n".join(official_errors), file=sys.stderr)
                    raise SystemExit(1)
            print("No files were published.")
            # A launch with nothing to export (a --limit run, an incomplete one, an unchecked judge's task) is no
            # failure of the export: the lines above say why. A folder exported by hand with nothing in it is.
            if not exported and args.command == "launches":
                raise SystemExit(1)
        elif args.command == "validate":
            errors = validate_export(args.output_dir)
            if errors:
                print("\n".join(errors), file=sys.stderr)
                raise SystemExit(1)
            official_errors = _run_official_validation(args.output_dir, required=args.official)
            if official_errors:
                print("\n".join(official_errors), file=sys.stderr)
                raise SystemExit(1)
            print(f"Export is valid: {args.output_dir}")
        else:
            errors = check_remote_mappings(args.mapping_file)
            if errors:
                print("\n".join(errors), file=sys.stderr)
                raise SystemExit(1)
            print(
                "All configured EEE collections and Hugging Face benchmark tasks exist."
            )
    except ExportError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
