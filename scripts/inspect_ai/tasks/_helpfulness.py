"""Pinned sources and strict judge transport shared by the new Inspect tasks."""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
import urllib.request

from huggingface_hub.constants import HF_HOME
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, GenerateConfig, get_model

ROOT = Path(__file__).resolve().parents[3]
PINS = json.loads((ROOT / "requirements" / "helpfulness-upstream.json").read_text())
DEFAULT_JUDGE_RETRIES = 3
DEFAULT_FAIL_ON_ERROR = 0.05
_STANDALONE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\r?\n(.*?)\r?\n```\s*$", re.DOTALL | re.IGNORECASE)
_ANY_FENCE_RE = re.compile(r"```(?:json)?\s*\r?\n(.*?)\r?\n```", re.DOTALL | re.IGNORECASE)


def sources(name: str, upstream_dir: str | None = None) -> Path:
    pin = PINS[name]
    root = Path(upstream_dir) if upstream_dir else Path(HF_HOME) / "evals-post-train" / name / pin["revision"]
    for relative, expected in pin["files"].items():
        path = root / relative
        if not path.exists():
            if upstream_dir or any(os.environ.get(key, "").lower() in ("1", "true") for key in
                                   ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE")):
                raise FileNotFoundError(f"Stage {name}@{pin['revision']}: missing {path}")
            url = f"https://raw.githubusercontent.com/{pin['repository']}/{pin['revision']}/{relative}"
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Pinned upstream checksum mismatch: {url}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(data)
            try:
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Pinned upstream checksum mismatch: {path}")
    return root


def definitions(path: Path, names: set[str], namespace: dict) -> dict:
    """Load selected definitions only, not upstream API clients or module side effects."""
    nodes = [node for node in ast.parse(path.read_text(encoding="utf-8")).body
             if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    if {node.name for node in nodes} != names:
        raise ValueError(f"Pinned definitions missing from {path}")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def local_rows(path: str, sha256: str | None) -> list[dict]:
    raw = Path(path).read_bytes()
    if not sha256 or hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("Local data requires its exact data_sha256")
    if Path(path).suffix.lower() == ".csv":
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    else:
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Expected nonempty object rows")
    return rows


def unique_samples(samples):
    if not samples or len({sample.id for sample in samples}) != len(samples):
        raise ValueError("Dataset must have nonempty, unique stable sample IDs")
    return samples


def text(row: dict, key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing nonempty {key}")
    return value


def completion(output) -> str:
    if output.stop_reason in ("max_tokens", "model_length") or not output.completion.strip():
        raise ValueError("Empty or truncated model output; no judgment is credited")
    return output.completion


class _DuplicateFieldError(ValueError):
    pass


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateFieldError(f"Duplicate judge field: {key}")
        result[key] = value
    return result


def strict_json(raw: str) -> dict:
    candidate = raw.strip()
    fence = _STANDALONE_FENCE_RE.match(candidate)
    if fence:
        candidate = fence.group(1).strip()
    value = json.loads(candidate, object_pairs_hook=_unique_fields)
    if not isinstance(value, dict):
        raise ValueError("Judge must return a JSON object")
    return value


def extract_json(raw: str, *, allow_prose: bool = False) -> dict:
    if not allow_prose:
        return strict_json(raw)
    try:
        return strict_json(raw)
    except _DuplicateFieldError:
        raise
    except ValueError:
        pass
    for block in reversed(_ANY_FENCE_RE.findall(raw)):
        try:
            return strict_json(block)
        except _DuplicateFieldError:
            raise
        except ValueError:
            continue
    decoder = json.JSONDecoder(object_pairs_hook=_unique_fields)
    for start in range(len(raw) - 1, -1, -1):
        if raw[start] != "{":
            continue
        try:
            value, end = decoder.raw_decode(raw, start)
        except _DuplicateFieldError:
            raise
        except ValueError:
            continue
        if isinstance(value, dict) and not raw[end:].strip():
            return value
    raise ValueError("Judge response did not contain a valid trailing JSON object")


def numeric(value, minimum: float, maximum: float) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"Expected a finite numeric score in [{minimum}, {maximum}]")
    return float(value)


async def judge(prompt: str, system: str | None = None, max_tokens: int = 4096) -> str:
    grader = get_model(role="grader", required=True)
    messages = ([ChatMessageSystem(content=system)] if system else []) + [ChatMessageUser(content=prompt)]
    output = await grader.generate(messages, config=GenerateConfig(temperature=0, max_tokens=max_tokens))
    return completion(output)


async def judge_parsed(
    prompt: str,
    parse,
    *,
    system: str | None = None,
    max_tokens: int = 4096,
    max_retries: int = DEFAULT_JUDGE_RETRIES,
):
    last_error: Exception | None = None
    for _ in range(max(1, max_retries)):
        try:
            raw = await judge(prompt, system=system, max_tokens=max_tokens)
            return parse(raw), raw
        except ValueError as error:
            last_error = error
    assert last_error is not None
    raise last_error
