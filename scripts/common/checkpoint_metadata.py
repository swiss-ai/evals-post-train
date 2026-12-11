"""Optional checkpoint metadata shared across all evaluation launchers and W&B uploaders.

Accepts arbitrary key=value checkpoint metadata (plus optional convenience flags for common
training-progress fields):
    --meta <key=value>               any metadata entry (repeatable; numeric/bool/JSON values
                                     keep their types, other values stay strings)
    --checkpoint-metadata <file>     JSON object of arbitrary metadata (CLI flags override it)
    --optimizer-step <int>           convenience flag for `optimizer_step` (integer >= 0)
    --consumed-tokens <int>          convenience flag for `consumed_tokens` (integer >= 0)
    --flops <float>                  convenience flag for `flops` (finite number >= 0, e.g. 1.5e22)

Persisted as a flat JSON object `<out-dir>/checkpoint_metadata.json` whenever any field is
provided (never written when empty), and uploaded to W&B:
  - all provided metadata fields in `wandb.config`
  - all numeric fields (any int/float value, excluding bool) in `wandb.log` and `wandb.summary`
    so W&B runs can plot and filter by any numeric checkpoint metric.

CLI usage (called by shell launchers to validate and persist):
    python3 -m scripts.common.checkpoint_metadata --meta epoch=3 --meta lr=1e-5 --meta stage=sft --format json
    python3 -m scripts.common.checkpoint_metadata --from-json "$JSON" --out-dir "$OUT_DIR" --format path

No third-party dependencies, and Python 3.6-compatible so compute/login nodes can run it
with system `python3`.
"""

import argparse
import json
import math
import os
import re
import sys

FILENAME = "checkpoint_metadata.json"
_CONVENIENCE_INT_FIELDS = ("optimizer_step", "consumed_tokens")
_CONVENIENCE_FLOAT_FIELDS = ("flops",)
_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_./-]*$")


def validate_key(key):
    """Validate a metadata key name."""
    if not isinstance(key, str) or not key or not _KEY_RE.match(key):
        raise ValueError(
            "metadata key must start with a letter or digit and contain only letters, digits, "
            "'_', '.', '-', '/' (got %r)" % (key,)
        )
    return key


def _validate_json_value(key, value):
    """Ensure `value` is JSON-serializable and contains no NaN/Infinity floats."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("metadata value for %r must be finite (got %r)" % (key, value))
        return value
    if isinstance(value, list):
        return [_validate_json_value(key, item) for item in value]
    if isinstance(value, dict):
        out = {}
        for sub_key, sub_val in value.items():
            if not isinstance(sub_key, str):
                raise ValueError("metadata dict keys under %r must be strings (got %r)" % (key, sub_key))
            out[sub_key] = _validate_json_value(key, sub_val)
        return out
    raise ValueError("metadata value for %r must be JSON-serializable (got %s)" % (key, type(value).__name__))


def parse_int_field(name, value):
    """Validate and parse a non-negative integer convenience field; None stays None."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("%s must be a non-negative integer (got %r)" % (name, value))
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("%s must be a non-negative integer (got %r)" % (name, value))
        try:
            parsed = int(text, 10)
        except ValueError:
            raise ValueError("%s must be a non-negative integer (got %r)" % (name, value))
    else:
        raise ValueError("%s must be a non-negative integer (got %r)" % (name, value))
    if parsed < 0:
        raise ValueError("%s must be a non-negative integer (got %r)" % (name, value))
    return parsed


def parse_float_field(name, value):
    """Validate and parse a finite non-negative float convenience field; None stays None."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("%s must be a finite non-negative number (got %r)" % (name, value))
    if isinstance(value, (int, float)):
        parsed = float(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("%s must be a finite non-negative number (got %r)" % (name, value))
        try:
            parsed = float(text)
        except ValueError:
            raise ValueError("%s must be a finite non-negative number (got %r)" % (name, value))
    else:
        raise ValueError("%s must be a finite non-negative number (got %r)" % (name, value))
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError("%s must be a finite non-negative number (got %r)" % (name, value))
    return parsed


def parse_meta_value(raw):
    """Parse one `--meta` CLI value: valid JSON scalar/container (int, finite float, bool,
    quoted string, list, dict), otherwise kept as a plain string.

    Strings with leading zeros (e.g. '0019374') or non-finite floats ('NaN', 'Infinity') stay strings.
    """
    if not isinstance(raw, str):
        return raw
    if not raw or raw.strip() != raw:
        return raw
    try:
        parsed = json.loads(raw)
    except ValueError:
        return raw
    if parsed is None:
        return raw
    if isinstance(parsed, float) and not math.isfinite(parsed):
        return raw
    return parsed


def parse_meta_entry(entry):
    """Parse one `key=value` metadata entry and validate its key."""
    if not isinstance(entry, str) or "=" not in entry:
        raise ValueError("--meta must be key=value (got %r)" % (entry,))
    key, _, raw_val = entry.partition("=")
    validate_key(key)
    val = parse_meta_value(raw_val)
    _validate_json_value(key, val)
    return key, val


def resolve(optimizer_step=None, consumed_tokens=None, flops=None, meta=None):
    """Validate and normalize checkpoint metadata into a flat dict (empty dict if nothing set)."""
    result = {}
    if meta:
        if isinstance(meta, dict):
            for key, val in meta.items():
                validate_key(key)
                result[key] = _validate_json_value(key, val)
        else:
            for item in meta:
                parsed_key, parsed_val = parse_meta_entry(item)
                result[parsed_key] = parsed_val
    step = parse_int_field("optimizer_step", optimizer_step)
    if step is not None:
        result["optimizer_step"] = step
    tokens = parse_int_field("consumed_tokens", consumed_tokens)
    if tokens is not None:
        result["consumed_tokens"] = tokens
    fl = parse_float_field("flops", flops)
    if fl is not None:
        result["flops"] = fl
    return result


def validate(data):
    """Validate an arbitrary metadata dict (e.g. loaded from JSON) and return a normalized copy."""
    if not isinstance(data, dict):
        raise ValueError("checkpoint metadata must be a JSON object (got %s)" % type(data).__name__)
    normalized = {}
    for key, val in data.items():
        validate_key(key)
        normalized[key] = _validate_json_value(key, val)
    return normalized


def merge(base, overlay):
    """Merge two checkpoint metadata dicts; `overlay` wins on conflict."""
    if not base and not overlay:
        return {}
    merged = dict(base or {})
    if overlay:
        for key, val in overlay.items():
            if isinstance(merged.get(key), dict) and isinstance(val, dict):
                combined = dict(merged[key])
                combined.update(val)
                merged[key] = combined
            else:
                merged[key] = val
    return merged


def is_numeric(value):
    """True for finite int/float values (excluding bool)."""
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def numeric_fields(metadata):
    """Return all numeric top-level fields present in `metadata`."""
    if not metadata:
        return {}
    return {key: value for key, value in metadata.items() if is_numeric(value)}


def format_summary(metadata):
    """Human-readable single-line summary of provided metadata."""
    if not metadata:
        return ""
    return ", ".join("%s=%s" % (key, metadata[key]) for key in sorted(metadata))


def _format_cli_meta_value(value):
    """Serialize a metadata value so `parse_meta_value()` round-trips it losslessly."""
    if isinstance(value, str):
        if parse_meta_value(value) == value:
            return value
        return json.dumps(value)
    return json.dumps(value, sort_keys=True)


def to_cli_args(metadata):
    """Render normalized metadata back into CLI flags for forwarding to a launcher."""
    if not metadata:
        return []
    args = []
    for key in sorted(metadata):
        val = metadata[key]
        if key in _CONVENIENCE_INT_FIELDS and not isinstance(val, bool) and isinstance(val, int) and val >= 0:
            args += ["--" + key.replace("_", "-"), str(val)]
        elif key in _CONVENIENCE_FLOAT_FIELDS and is_numeric(val) and val >= 0:
            args += ["--" + key.replace("_", "-"), str(val)]
        else:
            args += ["--meta", "%s=%s" % (key, _format_cli_meta_value(val))]
    return args


def save(out_dir, metadata):
    """Atomically write `<out_dir>/checkpoint_metadata.json`. Returns path, or None if empty."""
    normalized = validate(metadata)
    if not normalized:
        return None
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(str(out_dir), FILENAME)
    tmp_path = "%s.%d.tmp" % (path, os.getpid())
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(normalized, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp_path, path)
    return path


def load(path):
    """Read and validate a checkpoint metadata JSON file."""
    with open(str(path), "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return validate(data)


def find_in_dirs(*dirs):
    """Return validated metadata from the first directory containing checkpoint_metadata.json, or {}."""
    for directory in dirs:
        if not directory:
            continue
        candidate = os.path.join(str(directory), FILENAME)
        if os.path.isfile(candidate):
            return load(candidate)
    return {}


def apply_to_wandb_run(run, metadata, log=True):
    """Record all checkpoint metadata in `wandb.config` and all numeric fields in `wandb.summary` (and `wandb.log`)."""
    normalized = validate(metadata) if metadata else {}
    if not normalized:
        return
    config_update = {}
    for key, val in normalized.items():
        existing = run.config.get(key) if hasattr(run.config, "get") else None
        if isinstance(existing, dict) and isinstance(val, dict):
            merged_val = dict(existing)
            merged_val.update(val)
            config_update[key] = merged_val
        else:
            config_update[key] = val
    run.config.update(config_update, allow_val_change=True)
    nums = numeric_fields(normalized)
    if nums:
        if log:
            run.log(nums)
        for key, value in nums.items():
            run.summary[key] = value


def add_cli_args(parser, include_file=False):
    """Add the shared checkpoint metadata flags to an ArgumentParser."""
    parser.add_argument(
        "--meta",
        dest="meta",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Checkpoint metadata entry (repeatable; accepts any key, auto-types numbers/bools/JSON).",
    )
    parser.add_argument(
        "--optimizer-step",
        dest="optimizer_step",
        default=None,
        help="Convenience flag for `optimizer_step` metadata (non-negative integer).",
    )
    parser.add_argument(
        "--consumed-tokens",
        dest="consumed_tokens",
        default=None,
        help="Convenience flag for `consumed_tokens` metadata (non-negative integer).",
    )
    parser.add_argument(
        "--flops",
        dest="flops",
        default=None,
        help="Convenience flag for `flops` metadata (non-negative float, e.g. 1.5e22).",
    )
    if include_file:
        parser.add_argument(
            "--checkpoint-metadata",
            dest="checkpoint_metadata",
            default=None,
            help="Path to a JSON file of checkpoint metadata (CLI flags override file values).",
        )


def from_cli_args(args, search_dirs=()):
    """Resolve checkpoint metadata from parsed argparse args plus optional file/auto-discovery."""
    file_path = getattr(args, "checkpoint_metadata", None)
    if file_path:
        base = load(file_path)
    elif search_dirs:
        base = find_in_dirs(*search_dirs)
    else:
        base = {}
    overlay = resolve(
        optimizer_step=getattr(args, "optimizer_step", None),
        consumed_tokens=getattr(args, "consumed_tokens", None),
        flops=getattr(args, "flops", None),
        meta=getattr(args, "meta", None),
    )
    return merge(base, overlay)


def _build_parser():
    parser = argparse.ArgumentParser(
        prog="python3 -m scripts.common.checkpoint_metadata",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_cli_args(parser, include_file=True)
    parser.add_argument("--from-json", dest="from_json", default=None, help="JSON object of checkpoint metadata")
    parser.add_argument(
        "--out-dir",
        dest="out_dirs",
        action="append",
        default=[],
        help="Persist checkpoint_metadata.json into this directory (repeatable; skipped if empty)",
    )
    parser.add_argument("--format", choices=("json", "summary", "path"), default="json")
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    try:
        base = {}
        if args.from_json:
            base = validate(json.loads(args.from_json))
        if args.checkpoint_metadata:
            base = merge(base, load(args.checkpoint_metadata))
        overlay = resolve(
            optimizer_step=args.optimizer_step,
            consumed_tokens=args.consumed_tokens,
            flops=args.flops,
            meta=args.meta,
        )
        metadata = merge(base, overlay)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print("Error: %s" % exc, file=sys.stderr)
        return 1

    written = []
    for out_dir in args.out_dirs:
        path = save(out_dir, metadata)
        if path:
            written.append(path)

    if args.format == "path":
        if written:
            print(written[0])
    elif args.format == "summary":
        summary = format_summary(metadata)
        if summary:
            print(summary)
    else:
        if metadata:
            print(json.dumps(metadata, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
