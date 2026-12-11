"""Optional checkpoint metadata shared across all evaluation launchers and W&B uploaders.

Records training progress for the model checkpoint being evaluated:
    --optimizer-step <int>     training optimizer step (integer >= 0)
    --consumed-tokens <int>    total training tokens consumed (integer >= 0)
    --flops <float>            total training FLOPs (finite number >= 0, e.g. 1.5e22)
    --meta <key=value>         custom metadata entry (repeatable)

Persisted as `<out-dir>/checkpoint_metadata.json` whenever any field is provided (never
written when empty), and uploaded to W&B: all provided metadata in `wandb.config`, and the
numeric fields (`optimizer_step`, `consumed_tokens`, `flops`) in both `wandb.log` and
`wandb.summary`.

CLI usage (called by shell launchers to validate and persist):
    python3 -m scripts.common.checkpoint_metadata --optimizer-step 12000 --meta stage=sft --format json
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
INT_FIELDS = ("optimizer_step", "consumed_tokens")
FLOAT_FIELDS = ("flops",)
NUMERIC_FIELDS = INT_FIELDS + FLOAT_FIELDS
ALLOWED_TOP_LEVEL_KEYS = frozenset(NUMERIC_FIELDS + ("meta",))
RESERVED_META_KEYS = ALLOWED_TOP_LEVEL_KEYS
_META_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_./-]*$")


def parse_int_field(name, value):
    """Validate and parse a non-negative integer field; None stays None."""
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
    """Validate and parse a finite non-negative float field; None stays None."""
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


def parse_meta_entry(entry):
    """Parse one `key=value` custom metadata entry and validate its key."""
    if not isinstance(entry, str) or "=" not in entry:
        raise ValueError("--meta must be key=value (got %r)" % (entry,))
    key, _, val = entry.partition("=")
    if not key or not _META_KEY_RE.match(key):
        raise ValueError(
            "--meta key must start with a letter or digit and contain only letters, digits, "
            "'_', '.', '-', '/' (got %r)" % (key,)
        )
    if key in NUMERIC_FIELDS:
        flag = "--" + key.replace("_", "-")
        raise ValueError("--meta key %r is reserved; use %s instead" % (key, flag))
    if key in RESERVED_META_KEYS:
        raise ValueError("--meta key %r is reserved" % (key,))
    return key, val


def resolve(optimizer_step=None, consumed_tokens=None, flops=None, meta=None):
    """Validate and normalize checkpoint metadata into a dict (empty dict if nothing set)."""
    result = {}
    step = parse_int_field("optimizer_step", optimizer_step)
    if step is not None:
        result["optimizer_step"] = step
    tokens = parse_int_field("consumed_tokens", consumed_tokens)
    if tokens is not None:
        result["consumed_tokens"] = tokens
    fl = parse_float_field("flops", flops)
    if fl is not None:
        result["flops"] = fl
    if meta:
        parsed_meta = {}
        if isinstance(meta, dict):
            for key, val in meta.items():
                if not isinstance(key, str):
                    raise ValueError("meta keys must be strings (got %r)" % (key,))
                if val is None or isinstance(val, (dict, list)):
                    raise ValueError("meta value for %r must be a scalar string (got %r)" % (key, val))
                parsed_key, parsed_val = parse_meta_entry("%s=%s" % (key, val))
                parsed_meta[parsed_key] = parsed_val
        else:
            for item in meta:
                parsed_key, parsed_val = parse_meta_entry(item)
                parsed_meta[parsed_key] = parsed_val
        if parsed_meta:
            result["meta"] = parsed_meta
    return result


def validate(data):
    """Validate a loaded metadata dict (e.g. from JSON) and return a normalized copy."""
    if not isinstance(data, dict):
        raise ValueError("checkpoint metadata must be a JSON object (got %s)" % type(data).__name__)
    unknown = sorted(set(data) - ALLOWED_TOP_LEVEL_KEYS)
    if unknown:
        raise ValueError("unknown checkpoint metadata field(s): %s" % ", ".join(unknown))
    meta = data.get("meta")
    if meta is not None and not isinstance(meta, dict):
        raise ValueError("meta must be a JSON object (got %s)" % type(meta).__name__)
    return resolve(
        optimizer_step=data.get("optimizer_step"),
        consumed_tokens=data.get("consumed_tokens"),
        flops=data.get("flops"),
        meta=meta,
    )


def merge(base, overlay):
    """Merge two normalized checkpoint metadata dicts; `overlay` wins on conflict."""
    if not base and not overlay:
        return {}
    merged = dict(base or {})
    if overlay:
        for key in NUMERIC_FIELDS:
            if key in overlay:
                merged[key] = overlay[key]
        if "meta" in overlay and overlay["meta"]:
            combined_meta = dict(merged.get("meta") or {})
            combined_meta.update(overlay["meta"])
            merged["meta"] = combined_meta
    return merged


def numeric_fields(metadata):
    """Return only the numeric top-level fields present in `metadata`."""
    if not metadata:
        return {}
    return {key: metadata[key] for key in NUMERIC_FIELDS if key in metadata}


def format_summary(metadata):
    """Human-readable single-line summary of provided metadata."""
    if not metadata:
        return ""
    parts = []
    for key in NUMERIC_FIELDS:
        if key in metadata:
            parts.append("%s=%s" % (key, metadata[key]))
    for key in sorted(metadata.get("meta") or ()):
        parts.append("%s=%s" % (key, metadata["meta"][key]))
    return ", ".join(parts)


def to_cli_args(metadata):
    """Render normalized metadata back into CLI flags for forwarding to a launcher."""
    if not metadata:
        return []
    args = []
    if "optimizer_step" in metadata:
        args += ["--optimizer-step", str(metadata["optimizer_step"])]
    if "consumed_tokens" in metadata:
        args += ["--consumed-tokens", str(metadata["consumed_tokens"])]
    if "flops" in metadata:
        args += ["--flops", str(metadata["flops"])]
    for key in sorted(metadata.get("meta") or ()):
        args += ["--meta", "%s=%s" % (key, metadata["meta"][key])]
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
    """Record checkpoint metadata in a W&B run: all fields in config, numeric fields in summary (and log if `log`)."""
    normalized = validate(metadata) if metadata else {}
    if not normalized:
        return
    config_update = numeric_fields(normalized)
    if "meta" in normalized:
        existing_meta = run.config.get("meta") if hasattr(run.config, "get") else None
        merged_meta = dict(existing_meta) if isinstance(existing_meta, dict) else {}
        merged_meta.update(normalized["meta"])
        config_update["meta"] = merged_meta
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
        "--optimizer-step",
        dest="optimizer_step",
        default=None,
        help="Training optimizer step of the model checkpoint (non-negative integer).",
    )
    parser.add_argument(
        "--consumed-tokens",
        dest="consumed_tokens",
        default=None,
        help="Total training tokens consumed by the model checkpoint (non-negative integer).",
    )
    parser.add_argument(
        "--flops",
        dest="flops",
        default=None,
        help="Total training FLOPs of the model checkpoint (non-negative float, e.g. 1.5e22).",
    )
    parser.add_argument(
        "--meta",
        dest="meta",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Custom checkpoint metadata entry (repeatable).",
    )
    if include_file:
        parser.add_argument(
            "--checkpoint-metadata",
            dest="checkpoint_metadata",
            default=None,
            help="Path to a checkpoint_metadata.json file (CLI flags override file values).",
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
