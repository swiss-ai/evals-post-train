"""Shared token-usage extraction and aggregation across evaluation frameworks.

Canonical per-task average metrics (model under test only, never judges or user simulators),
matching lm-evaluation-harness's naming:
  - input_tokens:           mean prompt/input tokens per sample/conversation
  - thinking_length_tokens: mean reasoning tokens per sample/conversation (omitted when unknown)
  - response_length_tokens: mean generated tokens per sample/conversation (thinking + answer + tools)
  - total_tokens:           mean cumulative input + output tokens per sample/conversation

Standard library only so every framework runner, W&B uploader, and EEE exporter can import it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

TOKEN_METRIC_KEYS = (
    "input_tokens",
    "thinking_length_tokens",
    "response_length_tokens",
    "total_tokens",
)

_SRC_TO_METRIC = (
    ("input_tokens", "input_tokens"),
    ("thinking_tokens", "thinking_length_tokens"),
    ("output_tokens", "response_length_tokens"),
    ("total_tokens", "total_tokens"),
)

_LEGACY_TO_CANONICAL = (
    ("avg_thinking_tokens", "thinking_length_tokens"),
    ("avg_output_tokens", "response_length_tokens"),
    ("avg_total_tokens", "total_tokens"),
)


def canonical_token_usage(mapping: Mapping[str, Any] | None) -> dict[str, float]:
    """Filter a summary `token_usage` dict to canonical TOKEN_METRIC_KEYS, migrating legacy
    `avg_*_tokens` keys (PR #418) when canonical keys are absent."""
    if not isinstance(mapping, Mapping):
        return {}
    out: dict[str, float] = {}
    for key in TOKEN_METRIC_KEYS:
        val = _num(mapping.get(key))
        if val is not None:
            out[key] = val
    for old_key, new_key in _LEGACY_TO_CANONICAL:
        if new_key not in out:
            val = _num(mapping.get(old_key))
            if val is not None:
                out[new_key] = val
    return out


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) and f >= 0 else None


def _sum_nested(value: Any) -> float | None:
    """Sum a scalar or arbitrarily nested list of numbers (BFCL multi-turn token counts)."""
    if (scalar := _num(value)) is not None:
        return scalar
    if isinstance(value, list):
        total = 0.0
        found = False
        for item in value:
            part = _sum_nested(item)
            if part is not None:
                total += part
                found = True
        return total if found else None
    return None


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def usage_from_mapping(usage: Any, *, reasoning_text: str = "") -> dict[str, float]:
    """Normalize an OpenAI / Inspect / EvalScope usage dict or object into
    {input_tokens, output_tokens, total_tokens, thinking_tokens}."""
    if usage is None:
        return {}
    inp = _num(_get(usage, "input_tokens"))
    if inp is None:
        inp = _num(_get(usage, "prompt_tokens"))
    out = _num(_get(usage, "output_tokens"))
    if out is None:
        out = _num(_get(usage, "completion_tokens"))
    tot = _num(_get(usage, "total_tokens"))
    if (tot is None or (tot == 0 and (inp or 0) + (out or 0) > 0)) and inp is not None and out is not None:
        tot = inp + out
    think = _num(_get(usage, "reasoning_tokens"))
    if think is None:
        think = _num(_get(usage, "thinking_tokens"))
    if think is None:
        details = _get(usage, "completion_tokens_details")
        if details is not None:
            think = _num(_get(details, "reasoning_tokens"))
    # Guard against vLLM reasoning parsers that don't override count_reasoning_tokens() and
    # silently return 0 even when reasoning text was emitted.
    if think == 0 and isinstance(reasoning_text, str) and reasoning_text:
        think = None
    result: dict[str, float] = {}
    if inp is not None:
        result["input_tokens"] = inp
    if out is not None:
        result["output_tokens"] = out
    if tot is not None:
        result["total_tokens"] = tot
    if think is not None:
        result["thinking_tokens"] = think
    return result


def summarize_token_usage(usages: Iterable[Mapping[str, Any] | None]) -> dict[str, float]:
    """Average per-sample token counts into {input_tokens, thinking_length_tokens,
    response_length_tokens, total_tokens}.

    Keys with no valid sample observations are omitted rather than zero-filled.
    """
    buckets: dict[str, list[float]] = {src: [] for src, _ in _SRC_TO_METRIC}
    for entry in usages:
        if not isinstance(entry, Mapping):
            continue
        inp = _num(entry.get("input_tokens"))
        out = _num(entry.get("output_tokens"))
        if out is None:
            out = _num(entry.get("response_length_tokens"))
        tot = _num(entry.get("total_tokens"))
        if tot is None and inp is not None and out is not None:
            tot = inp + out
        think = _num(entry.get("thinking_tokens"))
        if think is None:
            think = _num(entry.get("reasoning_tokens"))
        if think is None:
            think = _num(entry.get("thinking_length_tokens"))
        if inp is not None:
            buckets["input_tokens"].append(inp)
        if think is not None:
            buckets["thinking_tokens"].append(think)
        if out is not None:
            buckets["output_tokens"].append(out)
        if tot is not None:
            buckets["total_tokens"].append(tot)
    return {
        dst: sum(vals) / len(vals)
        for src, dst in _SRC_TO_METRIC
        if (vals := buckets[src])
    }


def _select_model_usage(model_usage: Mapping[str, Any] | None, target_model: str | None) -> Any:
    """Pick only the model under test from an Inspect model_usage map (excluding judges/graders)."""
    if not isinstance(model_usage, Mapping) or not model_usage:
        return None
    if target_model:
        if target_model in model_usage:
            return model_usage[target_model]
        # Inspect sometimes drops or adds a provider prefix (e.g. "openai/foo" vs "foo").
        tail = target_model.split("/", 1)[-1]
        base = target_model.rsplit("/", 1)[-1]
        matches = [
            usage
            for name, usage in model_usage.items()
            if name == tail
            or name.endswith("/" + tail)
            or target_model.endswith("/" + name)
            or name.rsplit("/", 1)[-1] == base
        ]
        if len(matches) == 1:
            return matches[0]
        return None
    if len(model_usage) == 1:
        return next(iter(model_usage.values()))
    return None


def _message_reasoning_text(message: Any) -> str:
    content = _get(message, "content")
    if isinstance(content, list):
        parts = [
            _get(block, "reasoning") or ""
            for block in content
            if _get(block, "type") == "reasoning"
        ]
        return "".join(p for p in parts if isinstance(p, str))
    return ""


def _inspect_sample_reasoning_text(sample: Any) -> str:
    parts = []
    for msg in _get(sample, "messages") or []:
        if _get(msg, "role") == "assistant":
            text = _message_reasoning_text(msg)
            if text:
                parts.append(text)
    if not parts:
        output = _get(sample, "output")
        text = _message_reasoning_text(_get(output, "message"))
        if text:
            parts.append(text)
    return "".join(parts)


def inspect_log_usage(log: Any) -> dict[str, float]:
    """Average token usage of the evaluated model from an Inspect EvalLog (header-only or full)."""
    target_model = _get(_get(log, "eval"), "model")
    samples = _get(log, "samples")
    if samples:
        per_sample = []
        for sample in samples:
            mu = _select_model_usage(_get(sample, "model_usage"), target_model)
            if mu is not None:
                per_sample.append(
                    usage_from_mapping(mu, reasoning_text=_inspect_sample_reasoning_text(sample))
                )
        if per_sample:
            return summarize_token_usage(per_sample)
    # Header-only path (e.g. EEE export): divide aggregate stats.model_usage by completed_samples.
    stats = _get(log, "stats")
    results = _get(log, "results")
    n = _num(_get(results, "completed_samples")) or _num(_get(results, "total_samples"))
    if not n:
        return {}
    mu = _select_model_usage(_get(stats, "model_usage"), target_model)
    if mu is None:
        return {}
    agg = usage_from_mapping(mu)
    # Without per-sample messages we cannot tell whether reasoning_tokens == 0 is genuine or
    # a vLLM parser default, so keep > 0 and drop 0 on the header-only fallback.
    if agg.get("thinking_tokens") == 0:
        agg.pop("thinking_tokens", None)
    return {
        dst: agg[src] / n
        for src, dst in _SRC_TO_METRIC
        if src in agg
    }


def harbor_trial_usage(trial: Mapping[str, Any], trial_dir: Path | None = None) -> dict[str, float]:
    """Token usage for one Harbor trial from result.json and optional ATIF agent/trajectory.json."""
    agent = trial.get("agent_result") or {}
    inp = _num(agent.get("n_input_tokens"))
    out = _num(agent.get("n_output_tokens"))
    result: dict[str, float] = {}
    if inp is not None:
        result["input_tokens"] = inp
    if out is not None:
        result["output_tokens"] = out
    if inp is not None and out is not None:
        result["total_tokens"] = inp + out
    if trial_dir is not None:
        traj_path = trial_dir / "agent" / "trajectory.json"
        if traj_path.is_file():
            try:
                traj = json.loads(traj_path.read_text(encoding="utf-8", errors="replace"))
            except (OSError, ValueError):
                traj = None
            if isinstance(traj, dict):
                think_total = _harbor_trajectory_reasoning_tokens(traj)
                if think_total is not None:
                    result["thinking_tokens"] = think_total
    return result


def _harbor_trajectory_reasoning_tokens(traj: Mapping[str, Any]) -> float | None:
    final = traj.get("final_metrics") or {}
    extra = final.get("extra") or {}
    direct = _num(final.get("reasoning_tokens"))
    if direct is None:
        direct = _num(extra.get("reasoning_tokens"))
    steps = traj.get("steps") or []
    step_vals = []
    saw_step_rt = False
    saw_reasoning_text = False
    missing_thinking = False
    for step in steps:
        if not isinstance(step, Mapping):
            continue
        has_reasoning = bool(step.get("reasoning_content"))
        if has_reasoning:
            saw_reasoning_text = True
        metrics = step.get("metrics") or {}
        step_extra = metrics.get("extra") or {}
        rt = _num(metrics.get("reasoning_tokens"))
        if rt is None:
            rt = _num(step_extra.get("reasoning_tokens"))
        if rt is not None:
            saw_step_rt = True
            if rt == 0 and has_reasoning:
                missing_thinking = True
            else:
                step_vals.append(rt)
        elif has_reasoning:
            missing_thinking = True
    if direct is not None and direct > 0:
        if saw_step_rt and missing_thinking:
            return None
        return direct
    if step_vals and not missing_thinking:
        total = sum(step_vals)
        if total == 0 and saw_reasoning_text:
            return None
        return total
    if direct == 0 and not saw_reasoning_text:
        return 0.0
    return None


def evalscope_sample_usage(record: Mapping[str, Any]) -> dict[str, float]:
    """Token usage for one EvalScope review or prediction record."""
    trace = record.get("agent_trace") or {}
    trace_usage = trace.get("total_usage")
    output = record.get("model_output") or {}
    output_usage = output.get("usage")
    choices = output.get("choices") or []
    msg = (choices[0].get("message") or {}) if choices and isinstance(choices[0], Mapping) else {}
    reasoning_text = msg.get("reasoning") or msg.get("reasoning_content") or ""
    if not reasoning_text and isinstance(trace.get("events"), list):
        for ev in trace["events"]:
            if isinstance(ev, Mapping) and (ev.get("reasoning") or ev.get("reasoning_content")):
                reasoning_text = str(ev.get("reasoning") or ev.get("reasoning_content"))
                break
    return usage_from_mapping(trace_usage or output_usage, reasoning_text=reasoning_text)


def bfcl_entry_usage(entry: Mapping[str, Any]) -> dict[str, float]:
    """Token usage for one BFCL result entry (handles single-turn scalars and multi-turn nested lists)."""
    inp = _sum_nested(entry.get("input_token_count"))
    out = _sum_nested(entry.get("output_token_count"))
    result: dict[str, float] = {}
    if inp is not None:
        result["input_tokens"] = inp
    if out is not None:
        result["output_tokens"] = out
    if inp is not None and out is not None:
        result["total_tokens"] = inp + out
    return result


def tau2_simulation_usage(sim: Mapping[str, Any]) -> dict[str, float]:
    """Cumulative assistant-only token usage across one tau2 simulation's messages."""
    totals: dict[str, float] = {}
    missing_thinking = False
    for msg in sim.get("messages") or []:
        if not isinstance(msg, Mapping) or msg.get("role") != "assistant":
            continue
        raw = msg.get("usage")
        if raw is None and isinstance(msg.get("raw_data"), Mapping):
            raw = msg["raw_data"].get("usage")
        if raw is None:
            continue
        reasoning_text = msg.get("reasoning") or msg.get("reasoning_content") or ""
        parsed = usage_from_mapping(raw, reasoning_text=reasoning_text)
        if "thinking_tokens" not in parsed and reasoning_text:
            missing_thinking = True
        for key, value in parsed.items():
            totals[key] = totals.get(key, 0.0) + value
    if missing_thinking:
        totals.pop("thinking_tokens", None)
    return totals


def lmms_sample_usage(entry: Mapping[str, Any]) -> dict[str, float]:
    """Token usage for one lmms-eval sample line from its `token_counts` list."""
    totals: dict[str, float] = {}
    for counts in entry.get("token_counts") or []:
        parsed = usage_from_mapping(counts)
        for key, value in parsed.items():
            totals[key] = totals.get(key, 0.0) + value
    return totals


def stirrup_run_usage(run_result: Any) -> dict[str, float]:
    """Defensively extract cumulative token usage from Stirrup's session.run() result."""
    # Stirrup's session.run() returns (finish_params, message_history, run_metadata).
    history = None
    metadata = None
    if isinstance(run_result, tuple):
        if len(run_result) >= 2:
            history = run_result[1]
        if len(run_result) >= 3:
            metadata = run_result[2]
    elif isinstance(run_result, Mapping):
        history = run_result.get("messages") or run_result.get("history")
        metadata = run_result.get("metadata") or run_result.get("run_metadata")

    # Prefer aggregate token_usage on metadata if Stirrup populated it.
    meta_usage = _get(metadata, "token_usage")
    if meta_usage is not None:
        parsed = _stirrup_usage_obj(meta_usage)
        if parsed:
            return parsed

    # Otherwise sum per-message token_usage over assistant turns in history.
    if isinstance(history, list):
        totals: dict[str, float] = {}
        for item in history:
            turns = item if isinstance(item, list) else [item]
            for msg in turns:
                tu = _get(msg, "token_usage") or _get(msg, "usage")
                if tu is None:
                    continue
                parsed = _stirrup_usage_obj(tu)
                for key, value in parsed.items():
                    totals[key] = totals.get(key, 0.0) + value
        if totals:
            return totals
    return {}


def _stirrup_usage_obj(obj: Any) -> dict[str, float]:
    inp = _num(_get(obj, "input_tokens"))
    if inp is None:
        inp = _num(_get(obj, "prompt_tokens"))
    ans = _num(_get(obj, "answer_tokens"))
    think = _num(_get(obj, "reasoning_tokens"))
    out = _num(_get(obj, "output_tokens"))
    if out is None:
        out = _num(_get(obj, "completion_tokens"))
    if out is None and (ans is not None or think is not None):
        out = (ans or 0.0) + (think or 0.0)
    tot = _num(_get(obj, "total_tokens"))
    if tot is None and inp is not None and out is not None:
        tot = inp + out
    res: dict[str, float] = {}
    if inp is not None:
        res["input_tokens"] = inp
    if out is not None:
        res["output_tokens"] = out
    if tot is not None:
        res["total_tokens"] = tot
    if think is not None:
        res["thinking_tokens"] = think
    return res
