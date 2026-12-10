# shellcheck shell=bash
# pinned_repo.sh - Source this for pinned_repo: a repository at a pinned commit, installed without
# dependencies, fetched once per commit and copied to the node for each container.
#
#   pinned_repo <owner>/<repo> <commit> <module>   sets PINNED_REPO_DIR; non-zero on failure
#
# The commit is installed with `python -m pip install --no-deps --target` (the python on PATH, whose
# packages the repository's dependencies must already be: the image's), checked by importing <module>,
# and kept as one tar in ${EVAL_ENV_CACHE_ROOT:-$SCRATCH/evals-post-train/eval-envs}/pinned/<owner>/<repo>/<commit>/.
# The first container on a commit fetches it; the others reuse the tar. Every call unpacks the tar into
# a new directory on the node (SLURM_TMPDIR, else /tmp) and sets PINNED_REPO_DIR to it, for PYTHONPATH:
# importing from thousands of small files on the shared filesystem is slow. A commit's content never
# changes, so a cached commit is never refetched; deleting it (its <commit>/ directory) only costs a fetch.

pinned_repo() {
    local repo=$1 commit=${2,,} module=$3 root entry tmp local_root
    PINNED_REPO_DIR=""
    [[ "$repo" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] \
        || { echo "pinned_repo: not <owner>/<repo>: $repo" >&2; return 1; }
    [[ "$commit" =~ ^[0-9a-f]{40}$ ]] \
        || { echo "pinned_repo: $repo needs a full 40-hex commit, got: $2" >&2; return 1; }
    root=${EVAL_ENV_CACHE_ROOT:-${SCRATCH:-${XDG_CACHE_HOME:-$HOME/.cache}}/evals-post-train/eval-envs}/pinned
    entry="$root/$repo/$commit"
    mkdir -p "$root/$repo" || return 1

    # Complete means both: a copy whose tar went missing (a partial scratch purge) is fetched again.
    if [[ ! -f "$entry/.complete" || ! -f "$entry/site.tar" ]]; then
        # Simultaneous containers wait for the first fetch. flock is missing on macOS, where runs rarely race;
        # without it the rename below still keeps one complete copy.
        exec 8>"$entry.lock"
        if command -v flock >/dev/null 2>&1; then flock 8 || { exec 8>&-; return 1; }; fi
        if [[ ! -f "$entry/.complete" || ! -f "$entry/site.tar" ]]; then
            echo "Fetching $repo@$commit into $entry" >&2
            tmp=$(mktemp -d "$entry.tmp.XXXXXX") || { exec 8>&-; return 1; }
            if ! python -m pip install --quiet --no-cache-dir --no-deps --target "$tmp/site" \
                    "git+https://github.com/$repo.git@$commit" >&2 \
                || ! PYTHONPATH="$tmp/site" python -c "import $module" >&2 \
                || ! tar -cf "$tmp/site.tar" -C "$tmp/site" .; then
                echo "pinned_repo: could not install $repo@$commit (or import $module from it)" >&2
                rm -rf "${tmp:?}"
                exec 8>&-
                return 1
            fi
            rm -rf "${tmp:?}/site"
            printf '%s\n' "$commit" > "$tmp/.commit"
            touch "$tmp/.complete"
            if [[ -f "$entry/.complete" && -f "$entry/site.tar" ]]; then
                # Another fetch finished first (only without a working lock): keep its copy, which jobs may be reading.
                rm -rf "${tmp:?}"
            else
                # A copy without .complete or its tar (an interrupted fetch, a partial purge) is replaced.
                [[ ! -e "$entry" ]] || rm -rf "${entry:?}"
                mv "$tmp" "$entry" || { rm -rf "${tmp:?}"; exec 8>&-; return 1; }
            fi
        fi
        exec 8>&-
    fi

    local_root=${SLURM_TMPDIR:-/tmp}
    [[ -d "$local_root" && -w "$local_root" ]] || local_root=/tmp
    PINNED_REPO_DIR=$(mktemp -d "$local_root/${repo##*/}-${commit:0:12}.XXXXXX") || return 1
    if ! tar -xf "$entry/site.tar" -C "$PINNED_REPO_DIR"; then
        echo "pinned_repo: could not unpack $entry/site.tar (damaged? delete $entry to fetch it again)" >&2
        rm -rf "${PINNED_REPO_DIR:?}"
        PINNED_REPO_DIR=""
        return 1
    fi
    echo "Using $repo@$commit from $PINNED_REPO_DIR" >&2
}
