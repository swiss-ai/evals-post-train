# shellcheck shell=bash
# eee_export <python>: the Every Eval Ever records of this launch's complete results (docs/results.md), when its run is
# over. A launcher sets LAUNCH_SETTINGS to the file scripts/common/launch_settings.py saved (none for --gold and
# --debug runs) and EEE_MODEL_ID to its --model-id (owner/model, as on Hugging Face). Without one there are no records,
# only a notice. <python> is one the launcher already has: the export needs only the standard library, and inspect_ai
# for Inspect's logs. Every exported record and sample file is validated with the official every_eval_ever validator
# (EEE_VALIDATOR in the prebuilt image, on PATH, or cached once from requirements/eee-runtime.lock). A failed export
# or validation is a warning: the run's own status stands.
eee_export() {
    local python=$1 validator out_file export_dir LOCKED_VENV=""
    local -a extra_args=()
    [[ -n "${LAUNCH_SETTINGS:-}" ]] || return 0
    if [[ -z "${EEE_MODEL_ID:-}" ]]; then
        echo "No --model-id: no Every Eval Ever records of this run (docs/results.md)." >&2
        return 0
    fi
    validator=${EEE_VALIDATOR:-}
    if [[ -z "$validator" ]]; then
        validator=$(command -v every_eval_ever 2>/dev/null || true)
    fi
    echo "Every Eval Ever records of this launch ($LAUNCH_SETTINGS):"
    if [[ -n "$validator" ]]; then
        EEE_VALIDATOR="$validator" "$python" scripts/results/export_eval_results.py launch \
            "$LAUNCH_SETTINGS" --model-id "$EEE_MODEL_ID" ||
            echo "WARNING: the Every Eval Ever export failed; the run's results are not affected." >&2
        return 0
    fi
    out_file=$(mktemp) || out_file=""
    [[ -z "$out_file" ]] || extra_args=(--export-dir-file "$out_file")
    if ! EEE_VALIDATOR="" "$python" scripts/results/export_eval_results.py launch \
            "$LAUNCH_SETTINGS" --model-id "$EEE_MODEL_ID" ${extra_args[@]+"${extra_args[@]}"}; then
        [[ -z "$out_file" ]] || rm -f "$out_file"
        echo "WARNING: the Every Eval Ever export failed; the run's results are not affected." >&2
        return 0
    fi
    export_dir=""
    if [[ -n "$out_file" && -s "$out_file" ]]; then
        export_dir=$(<"$out_file")
    fi
    [[ -z "$out_file" ]] || rm -f "$out_file"
    # Nothing exported (--limit, incomplete, unchecked judge): nothing to validate.
    [[ -n "$export_dir" && -d "$export_dir" ]] || return 0
    if [[ "${EVAL_PREBUILT_ENV:-0}" == "1" || "${SKIP_INSTALL:-0}" == "1" ]]; then
        echo "Note: every_eval_ever not found; ran local checks only (docs/results.md)." >&2
        return 0
    fi
    # shellcheck source=scripts/common/locked_venv.sh
    if source scripts/common/locked_venv.sh && locked_venv requirements/eee-runtime.lock 3.12; then
        EEE_VALIDATOR="$LOCKED_VENV/bin/every_eval_ever" "$python" scripts/results/export_eval_results.py \
            validate --official "$export_dir" ||
            echo "WARNING: official Every Eval Ever validation failed; the run's results are not affected." >&2
    else
        echo "WARNING: could not prepare the official every_eval_ever validator; ran local checks only." >&2
    fi
}
