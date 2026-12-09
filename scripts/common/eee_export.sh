# shellcheck shell=bash
# eee_export <python>: the Every Eval Ever records of this launch's complete results (docs/results.md), when its run is
# over. A launcher sets LAUNCH_SETTINGS to the file scripts/common/launch_settings.py saved (none for --gold and
# --debug runs) and EEE_MODEL_ID to its --model-id (owner/model, as on Hugging Face). Without one there are no records,
# only a notice. <python> is one the launcher already has: the export needs only the standard library, and inspect_ai
# for Inspect's logs. A failed export is a warning: the run's own status stands.
eee_export() {
    local python=$1
    [[ -n "${LAUNCH_SETTINGS:-}" ]] || return 0
    if [[ -z "${EEE_MODEL_ID:-}" ]]; then
        echo "No --model-id: no Every Eval Ever records of this run (docs/results.md)." >&2
        return 0
    fi
    echo "Every Eval Ever records of this launch ($LAUNCH_SETTINGS):"
    "$python" scripts/results/export_eval_results.py launch "$LAUNCH_SETTINGS" --model-id "$EEE_MODEL_ID" ||
        echo "WARNING: the Every Eval Ever export failed; the run's results are not affected." >&2
}
