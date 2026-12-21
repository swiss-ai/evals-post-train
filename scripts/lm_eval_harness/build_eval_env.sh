#!/bin/bash

# Build immutable, shared evaluation environments. This script runs inside the
# same container used by the evaluation backend.
set -euo pipefail
# The base venv includes system site-packages and with them ~/.local, which the jobs do not
# see: pip must not count packages there as installed.
export PYTHONNOUSERSITE=1

: "${EVAL_ENV_MANIFEST:?EVAL_ENV_MANIFEST is required}"
: "${EVAL_HARNESS_REPO:?EVAL_HARNESS_REPO is required}"
: "${EVAL_CONTAINER_CONFIG:?EVAL_CONTAINER_CONFIG is required}"

EVAL_HARNESS_REF=${EVAL_HARNESS_REF:-HEAD}
EVAL_HARNESS_REF=$(printf '%s' "$EVAL_HARNESS_REF" | tr -d '\r\n')
EVAL_ENV_CACHE_ROOT=${EVAL_ENV_CACHE_ROOT:-${SCRATCH:-/tmp}/evals-post-train/eval-envs}
EVAL_RUNTIME_REQUIREMENTS=${EVAL_RUNTIME_REQUIREMENTS:-${EVAL_REPO_ROOT:-$PWD}/requirements/lm-eval-runtime.txt}
# requirements/apertus2.txt for CHAT_FORMAT=apertus2 runs only (their own overlay).
EVAL_APERTUS2_REQUIREMENTS=${EVAL_APERTUS2_REQUIREMENTS:-}
# 1 installs megatron-core into the base environment (scripts/megatron_convert).
EVAL_INSTALL_MEGATRON_CORE=${EVAL_INSTALL_MEGATRON_CORE:-0}
HARNESS_URL="https://github.com/${EVAL_HARNESS_REPO}.git"
BASE_VENV_ARGS=(--system-site-packages)
EVAL_ENV_ISOLATED=${EVAL_ENV_ISOLATED:-false}
case "$EVAL_ENV_ISOLATED" in
    true|false) ;;
    *) echo "EVAL_ENV_ISOLATED must be true or false" >&2; exit 2 ;;
esac
# The lock is complete, as in the prebuilt image: its venv leaves out the container's packages
# (their torchvision is built for the container's torch). The container also lists its torch's
# libraries on LD_LIBRARY_PATH, ahead of the lock's: torch would load its older libtorch_python.
if [[ "$EVAL_RUNTIME_REQUIREMENTS" == *.lock || "$EVAL_ENV_ISOLATED" == true ]]; then
    BASE_VENV_ARGS=()
    unset PYTHONPATH PYTHONHOME
    LD_LIBRARY_PATH=$(tr ':' '\n' <<< "${LD_LIBRARY_PATH:-}" | { grep -vx '.*/torch/lib' || true; } | paste -sd: -)
    export LD_LIBRARY_PATH
fi

[[ -r "$EVAL_RUNTIME_REQUIREMENTS" ]] \
    || { echo "Runtime requirements are not readable inside the container: $EVAL_RUNTIME_REQUIREMENTS" >&2; exit 1; }
[[ -z "$EVAL_APERTUS2_REQUIREMENTS" || -r "$EVAL_APERTUS2_REQUIREMENTS" ]] \
    || { echo "Apertus 2 requirements are not readable inside the container: $EVAL_APERTUS2_REQUIREMENTS" >&2; exit 1; }
[[ -r "$EVAL_CONTAINER_CONFIG" ]] \
    || { echo "Container configuration is not readable inside the container: $EVAL_CONTAINER_CONFIG" >&2; exit 1; }
if [[ -n "${EVAL_REPO_ROOT:-}" && ! -d "$EVAL_REPO_ROOT" ]]; then
    echo "Repository root is not visible inside the container: $EVAL_REPO_ROOT" >&2
    exit 1
fi

# prepare_eval_env.sbatch creates these files outside the container. Seeing and
# updating them here proves that the cache and manifest directories are
# identity-mounted rather than accidentally landing in ephemeral container
# storage. Direct repair calls do not set probes and skip this preflight.
acknowledge_mount_probe() {
    local name="$1" path="${!1:-}"
    [[ -n "$path" ]] || return 0
    [[ -f "$path" ]] \
        || { echo "$name is not visible inside the container: $path" >&2; return 1; }
    printf 'container-visible\n' >> "$path"
}
acknowledge_mount_probe EVAL_CONTAINER_CACHE_PROBE
acknowledge_mount_probe EVAL_CONTAINER_MANIFEST_PROBE

mkdir -p "$EVAL_ENV_CACHE_ROOT/base" "$EVAL_ENV_CACHE_ROOT/harness" \
    "$EVAL_ENV_CACHE_ROOT/locks" "$(dirname "$EVAL_ENV_MANIFEST")"

if [[ "$EVAL_HARNESS_REF" =~ ^[0-9a-fA-F]{40}$ ]]; then
    HARNESS_COMMIT=${EVAL_HARNESS_REF,,}
else
    if [[ "$EVAL_HARNESS_REF" == "HEAD" ]]; then
        HARNESS_COMMIT=$(git ls-remote "$HARNESS_URL" HEAD | awk 'NR == 1 {print $1}')
    else
        HARNESS_COMMIT=$(git ls-remote "$HARNESS_URL" \
            "$EVAL_HARNESS_REF" "refs/heads/$EVAL_HARNESS_REF" \
            "refs/tags/$EVAL_HARNESS_REF^{}" | awk 'NR == 1 {print $1}')
    fi
fi
if [[ ! "$HARNESS_COMMIT" =~ ^[0-9a-fA-F]{40}$ ]]; then
    echo "Unable to resolve $EVAL_HARNESS_REPO ref '$EVAL_HARNESS_REF'" >&2
    exit 1
fi

hash_stream() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum | awk '{print $1}'
    else
        shasum -a 256 | awk '{print $1}'
    fi
}

BASE_KEY=$(
    {
        printf 'megatron_core=%s\n' "$EVAL_INSTALL_MEGATRON_CORE"
        python -VV
        printf '%s\n' "--- requirements ---"
        cat "$EVAL_RUNTIME_REQUIREMENTS"
        printf '%s\n' "--- container ---"
        cat "$EVAL_CONTAINER_CONFIG"
        (( ${#BASE_VENV_ARGS[@]} )) || printf '%s\n' "--- isolated venv ---"
    } | hash_stream
)
OVERLAY_KEY=$(
    {
        printf '%s\n%s\n%s\n' "$BASE_KEY" "$EVAL_HARNESS_REPO" "$HARNESS_COMMIT"
        [[ -z "$EVAL_APERTUS2_REQUIREMENTS" ]] || cat "$EVAL_APERTUS2_REQUIREMENTS"
    } | hash_stream
)
OVERLAY_IMPORTS="import lm_eval${EVAL_APERTUS2_REQUIREMENTS:+, apertus_common}"

BASE_ENV="$EVAL_ENV_CACHE_ROOT/base/${BASE_KEY:0:20}"
HARNESS_OVERLAY="$EVAL_ENV_CACHE_ROOT/harness/${OVERLAY_KEY:0:20}"
HARNESS_ARCHIVE="$EVAL_ENV_CACHE_ROOT/harness/${OVERLAY_KEY:0:20}.tar"

base_is_ready() {
    [[ -f "$BASE_ENV/.complete" && -x "$BASE_ENV/bin/python" ]] || return 1
    "$BASE_ENV/bin/python" -c "import accelerate, datasets, transformers, wandb" \
        >/dev/null 2>&1
}

overlay_is_ready() {
    [[ -f "$HARNESS_OVERLAY/.complete" ]] || return 1
    PYTHONPATH="$HARNESS_OVERLAY" "$BASE_ENV/bin/python" -c "$OVERLAY_IMPORTS" \
        >/dev/null 2>&1
}

build_base() {
    exec 9>"$EVAL_ENV_CACHE_ROOT/locks/base-${BASE_KEY}.lock"
    flock 9
    if ! base_is_ready; then
        # A venv embeds its creation path in console-script shebangs, so it must be
        # built at its final location. Preserve an interrupted or partially purged
        # build for diagnosis.
        if [[ -e "$BASE_ENV" ]]; then
            mv "$BASE_ENV" "${BASE_ENV}.incomplete.$(date +%s).$$"
        fi
        python -m venv "${BASE_VENV_ARGS[@]}" "$BASE_ENV"
        "$BASE_ENV/bin/python" -m pip install --upgrade pip
        local -a index_args=()
        # lm-eval-runtime.lock has CPU torch, from PyTorch's index. Its hashes decide which file is accepted.
        [[ "$EVAL_RUNTIME_REQUIREMENTS" == *.lock ]] \
            && index_args=(--extra-index-url https://download.pytorch.org/whl/cpu)
        "$BASE_ENV/bin/python" -m pip install "${index_args[@]}" -r "$EVAL_RUNTIME_REQUIREMENTS"
        if [[ "$EVAL_INSTALL_MEGATRON_CORE" == "1" ]]; then
            "$BASE_ENV/bin/python" -m pip install --no-deps megatron-core
        fi
        "$BASE_ENV/bin/python" -c "import accelerate, datasets, transformers, wandb"
        touch "$BASE_ENV/.complete"
    fi
    # Refresh the cache entry for retention policies without mutating packages.
    touch "$BASE_ENV/.complete"
    flock -u 9
    exec 9>&-
}

build_overlay() {
    local archive_tmp tmp_dir
    exec 8>"$EVAL_ENV_CACHE_ROOT/locks/harness-${OVERLAY_KEY}.lock"
    flock 8
    if ! overlay_is_ready; then
        if [[ -e "$HARNESS_OVERLAY" ]]; then
            mv "$HARNESS_OVERLAY" \
                "${HARNESS_OVERLAY}.incomplete.$(date +%s).$$"
        fi

        tmp_dir=$(mktemp -d "$EVAL_ENV_CACHE_ROOT/harness/.build-${OVERLAY_KEY:0:12}.XXXXXX")
        trap 'rm -rf "${tmp_dir:-}"' RETURN
        "$BASE_ENV/bin/python" -m pip install --no-deps --target "$tmp_dir" \
            "git+${HARNESS_URL}@${HARNESS_COMMIT}"
        [[ -z "$EVAL_APERTUS2_REQUIREMENTS" ]] \
            || "$BASE_ENV/bin/python" -m pip install --no-deps --ignore-requires-python \
                --target "$tmp_dir" -r "$EVAL_APERTUS2_REQUIREMENTS"
        PYTHONPATH="$tmp_dir" "$BASE_ENV/bin/python" -c "$OVERLAY_IMPORTS"
        touch "$tmp_dir/.complete"
        mv "$tmp_dir" "$HARNESS_OVERLAY"
        trap - RETURN
    fi

    # Shared filesystems are particularly slow when TaskManager and Python
    # touch thousands of small files. Store the immutable overlay as one
    # sequentially-readable archive and expand it onto node-local storage in
    # each evaluation job. The lock and atomic rename also make this safe when
    # several preparation/repair jobs start concurrently.
    if [[ ! -f "$HARNESS_ARCHIVE" ]]; then
        archive_tmp="${HARNESS_ARCHIVE}.tmp.$$"
        rm -f "$archive_tmp"
        tar -C "$HARNESS_OVERLAY" -cf "$archive_tmp" .
        mv "$archive_tmp" "$HARNESS_ARCHIVE"
    fi
    # Refresh both cache representations for scratch retention policies.
    touch "$HARNESS_ARCHIVE"
    touch "$HARNESS_OVERLAY/.complete"
    flock -u 8
    exec 8>&-
}

build_base
build_overlay

# A repeat policy's overrides name leaf tasks: check them against the suite before any eval job.
if [[ -n "${EVAL_REPEAT_CONFIG:-}" && -n "${EVAL_REPEAT_TASKS:-}" ]]; then
    (cd "${EVAL_REPO_ROOT:-$PWD}" && PYTHONPATH="$HARNESS_OVERLAY" "$BASE_ENV/bin/python" \
        -m scripts.lm_eval_harness.repeat_config --policy "$EVAL_REPEAT_CONFIG" \
        --suite "$EVAL_REPEAT_TASKS" --tasks "$(paste -sd, "$EVAL_REPEAT_TASKS")" \
        --output /dev/null) >/dev/null
fi

manifest_tmp="${EVAL_ENV_MANIFEST}.tmp.$$"
{
    printf 'EVAL_BASE_ENV=%q\n' "$BASE_ENV"
    printf 'EVAL_HARNESS_OVERLAY=%q\n' "$HARNESS_OVERLAY"
    printf 'EVAL_HARNESS_ARCHIVE=%q\n' "$HARNESS_ARCHIVE"
    printf 'EVAL_RESOLVED_HARNESS_REPO=%q\n' "$EVAL_HARNESS_REPO"
    printf 'EVAL_RESOLVED_HARNESS_COMMIT=%q\n' "$HARNESS_COMMIT"
    printf 'EVAL_RESOLVED_BASE_KEY=%q\n' "$BASE_KEY"
    printf 'EVAL_ENV_ISOLATED=%q\n' "$([[ ${#BASE_VENV_ARGS[@]} -eq 0 ]] && echo true || echo false)"
} > "$manifest_tmp"
mv "$manifest_tmp" "$EVAL_ENV_MANIFEST"

echo "Evaluation environment ready"
echo "  Base:    $BASE_ENV"
echo "  Harness: $EVAL_HARNESS_REPO@$HARNESS_COMMIT"
echo "  Overlay: $HARNESS_OVERLAY"
echo "  Archive: $HARNESS_ARCHIVE"
