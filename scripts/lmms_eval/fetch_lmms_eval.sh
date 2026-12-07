# shellcheck shell=bash
# fetch_lmms_eval.sh - Source this for fetch_lmms_eval: the pinned lmms-eval of requirements/lmms-eval.txt.
# Sourced from the repo root.
#
#   fetch_lmms_eval   sets LMMS_EVAL_COMMIT and LMMS_EVAL_PATH (its checkout); non-zero on failure
#
# Fetched once into ${EVAL_ENV_CACHE_ROOT:-$SCRATCH/eval-envs}/lmms-eval/<commit>.

lmms_eval_pin() {
    read -r LMMS_EVAL_REPO LMMS_EVAL_COMMIT < <(grep -vE '^[[:space:]]*(#|$)' requirements/lmms-eval.txt)
    local root=${EVAL_ENV_CACHE_ROOT:-${SCRATCH:-${XDG_CACHE_HOME:-$HOME/.cache}/evals-post-train}/eval-envs}
    LMMS_EVAL_PATH="$root/lmms-eval/$LMMS_EVAL_COMMIT"
}

fetch_lmms_eval() {
    lmms_eval_pin
    [[ ! -f "$LMMS_EVAL_PATH/.complete" ]] || return 0
    local work
    mkdir -p "$(dirname "$LMMS_EVAL_PATH")" || return 1
    work=$(mktemp -d "$LMMS_EVAL_PATH.fetch.XXXXXX") || return 1
    echo "Fetching $LMMS_EVAL_REPO@$LMMS_EVAL_COMMIT into $LMMS_EVAL_PATH"
    git init --quiet "$work" &&
        git -C "$work" fetch --quiet --depth 1 "https://github.com/$LMMS_EVAL_REPO.git" "$LMMS_EVAL_COMMIT" &&
        git -C "$work" checkout --quiet FETCH_HEAD &&
        touch "$work/.complete" || return 1
    # Another job may have fetched it meanwhile: keep that one.
    [[ -e "$LMMS_EVAL_PATH" ]] || mv "$work" "$LMMS_EVAL_PATH" || return 1
    [[ -f "$LMMS_EVAL_PATH/.complete" ]]
}
