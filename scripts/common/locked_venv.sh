# shellcheck shell=bash
# locked_venv.sh - Source this for locked_venv: the cached venv of a requirements lock.
#
#   locked_venv <lock file> <minimum Python> [<no-deps pin file>]   sets LOCKED_VENV; non-zero on failure
#
# A Python written as 3.11.* asks for that minor version rather than at least it (a lock whose pins have
# no wheels for newer ones).
#
# The optional pin file lists packages that cannot be hash-locked (a git install); they are installed
# without dependencies after the lock, and the venv is keyed by both files.
#
# Standalone runs get their packages this way; the prebuilt image (containers/Dockerfile.eval) bakes
# in the same locks. Venvs live in ${EVAL_ENV_CACHE_ROOT:-$SCRATCH/evals-post-train/eval-envs}
# (~/.cache/evals-post-train/eval-envs without $SCRATCH), keyed by the lock and the Python, since a venv only works with the Python that
# built it. Deleting one only costs time: the lock rebuilds the same versions.

locked_venv() {
    local lock=$1 min_python=$2 extra=${3:-} python root name key venv request
    # A lock with CPU torch (+cpu wheels) needs PyTorch's index too; its hashes decide which file is accepted.
    local -a uv_index=() pip_index=()
    if grep -q '^torch==.*+cpu' "$lock"; then
        uv_index=(--extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match)
        pip_index=(--extra-index-url https://download.pytorch.org/whl/cpu)
    fi
    if command -v uv >/dev/null 2>&1; then
        request=">=$min_python"
        [[ "$min_python" != *".*" ]] || request="==$min_python"
        python=$(uv python find "$request" 2>/dev/null) ||
            { uv python install --quiet "${min_python%".*"}" && python=$(uv python find "$request"); } ||
            return 1
    else
        python=python3
    fi

    root=${EVAL_ENV_CACHE_ROOT:-${SCRATCH:-${XDG_CACHE_HOME:-$HOME/.cache}}/evals-post-train/eval-envs}
    name=$(basename "$lock" .lock)
    key=$({ cat "$lock" ${extra:+"$extra"} && "$python" -VV && uname -m; } | { sha256sum 2>/dev/null || shasum -a 256; } | cut -c1-20) ||
        return 1
    venv="$root/$name/$key"
    mkdir -p "$root/$name" "$root/locks" || return 1

    # Simultaneous jobs wait for the first builder. flock is missing on macOS, where runs rarely race.
    exec 9>"$root/locks/$name-$key.lock" || return 1
    if command -v flock >/dev/null 2>&1; then flock 9 || return 1; fi
    if [[ ! -f "$venv/.complete" || ! -x "$venv/bin/python" ]]; then
        echo "Installing $lock into $venv"
        # A venv embeds its path, so it is built in place. Keep an interrupted build for diagnosis.
        if [[ -e "$venv" ]]; then mv "$venv" "$venv.incomplete.$(date +%s).$$" || return 1; fi
        if command -v uv >/dev/null 2>&1; then
            uv venv --quiet --python "$python" "$venv" &&
                uv pip install --quiet --python "$venv/bin/python" ${uv_index[@]+"${uv_index[@]}"} -r "$lock" || return 1
            [[ -z "$extra" ]] || uv pip install --quiet --python "$venv/bin/python" --no-deps -r "$extra" || return 1
        else
            "$python" -m venv "$venv" &&
                "$venv/bin/python" -m pip install --quiet --no-cache-dir ${pip_index[@]+"${pip_index[@]}"} -r "$lock" || return 1
            [[ -z "$extra" ]] || "$venv/bin/python" -m pip install --quiet --no-cache-dir --no-deps -r "$extra" || return 1
        fi
    fi
    # Also refreshes a reused venv for age-based scratch retention.
    touch "$venv/.complete" || return 1
    exec 9>&-
    LOCKED_VENV=$venv
}
