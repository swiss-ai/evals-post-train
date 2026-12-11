# shellcheck shell=bash
# pinned_repo.sh - Source this for repositories at pinned commits, fetched once per commit and copied to
# where each job uses them.
#
#   pinned_repo <owner>/<repo> <commit> <module>   sets PINNED_REPO_DIR; non-zero on failure
#       The commit installed with `python -m pip install --no-deps --target` (the python on PATH, whose
#       packages the repository's dependencies must already be: the image's) and checked by importing
#       <module>, unpacked into a new directory on the node (SLURM_TMPDIR, else /tmp), for PYTHONPATH:
#       importing from thousands of small files on the shared filesystem is slow.
#   pinned_requirement <requirements file> <module>   sets PINNED_REPO_DIR
#       pinned_repo of the one `<name> @ git+https://github.com/<owner>/<repo>[.git]@<commit>` line in the file.
#   pinned_checkout <owner>/<repo> <commit> <directory>   non-zero on failure
#       The commit's files (no .git), unpacked into <directory>, which must not exist yet: for code that
#       runs from its checkout instead of being installed.
#
# Each is kept as one tar in ${EVAL_ENV_CACHE_ROOT:-$SCRATCH/evals-post-train/eval-envs}/pinned/<owner>/<repo>/<commit>/:
# site.tar (installed) or checkout.tar, each complete once its <name>.complete is there. The first job on a
# commit fetches it; the others wait on the lock and reuse the tar. A commit's content never changes, so a
# cached commit is never refetched; deleting its <commit>/ directory only costs a fetch.

_pinned_entry() {
    # <owner>/<repo> <commit> -> PINNED_ENTRY (the cache directory of that commit) and PINNED_COMMIT
    local repo=$1
    PINNED_COMMIT=${2,,}
    [[ "$repo" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] \
        || { echo "pinned_repo: not <owner>/<repo>: $repo" >&2; return 1; }
    [[ "$PINNED_COMMIT" =~ ^[0-9a-f]{40}$ ]] \
        || { echo "pinned_repo: $repo needs a full 40-hex commit, got: $2" >&2; return 1; }
    PINNED_ENTRY=${EVAL_ENV_CACHE_ROOT:-${SCRATCH:-${XDG_CACHE_HOME:-$HOME/.cache}}/evals-post-train/eval-envs}/pinned/$repo/$PINNED_COMMIT
    mkdir -p "$PINNED_ENTRY"
}

_pinned_store() {
    # <entry> <name> <command...>: unless <entry>/<name>.tar is complete, runs <command> <dir> (which makes
    # <dir>/<name>.tar) and puts the tar in place. Simultaneous jobs wait for the first. flock is missing on
    # macOS, where runs rarely race; without it a late fetch replaces the tar by an atomic rename, which a
    # job already reading the old one does not notice.
    local entry=$1 name=$2 tmp
    shift 2
    if [[ -f "$entry/$name.complete" && -f "$entry/$name.tar" ]]; then return 0; fi
    exec 8>"$entry.lock"
    if command -v flock >/dev/null 2>&1; then flock 8 || { exec 8>&-; return 1; }; fi
    if [[ ! -f "$entry/$name.complete" || ! -f "$entry/$name.tar" ]]; then
        rm -f "$entry/$name.complete"
        tmp=$(mktemp -d "$entry.tmp.XXXXXX") || { exec 8>&-; return 1; }
        if ! "$@" "$tmp" || ! mv "$tmp/$name.tar" "$entry/$name.tar"; then
            rm -rf "${tmp:?}"
            exec 8>&-
            return 1
        fi
        rm -rf "${tmp:?}"
        printf '%s\n' "${entry##*/}" > "$entry/.commit"
        touch "$entry/$name.complete"
        # The marker of site.tar before checkout.tar existed: scripts of older commits share this cache, and without it
        # they would replace the entry while jobs read it.
        if [[ "$name" == site ]]; then touch "$entry/.complete"; fi
    fi
    exec 8>&-
}

_pinned_unpack() {
    # <tar> <directory>
    if ! mkdir -p "$2" || ! tar -xf "$1" -C "$2"; then
        echo "pinned_repo: could not unpack $1 (damaged? delete ${1%/*} to fetch it again)" >&2
        return 1
    fi
}

_pinned_install() {
    # <owner>/<repo> <commit> <module> <dir>: the installed commit, as <dir>/site.tar
    echo "Fetching $1@$2 (installed) into ${PINNED_ENTRY}" >&2
    python -m pip install --quiet --no-cache-dir --no-deps --target "$4/site" "git+https://github.com/$1.git@$2" >&2 \
        && PYTHONPATH="$4/site" python -c "import $3" >&2 \
        && tar -cf "$4/site.tar" -C "$4/site" . \
        || { echo "pinned_repo: could not install $1@$2 (or import $3 from it)" >&2; return 1; }
}

_pinned_clone() {
    # <owner>/<repo> <commit> <dir>: the commit's files, as <dir>/checkout.tar
    echo "Fetching $1@$2 (checkout) into ${PINNED_ENTRY}" >&2
    git init -q "$3/checkout" \
        && git -C "$3/checkout" fetch -q --depth 1 "https://github.com/$1.git" "$2" \
        && git -C "$3/checkout" checkout -q --detach FETCH_HEAD \
        && tar -cf "$3/checkout.tar" --exclude=./.git -C "$3/checkout" . \
        || { echo "pinned_repo: could not fetch $1@$2" >&2; return 1; }
}

pinned_repo() {
    local repo=$1 module=$3 local_root
    PINNED_REPO_DIR=""
    _pinned_entry "$repo" "$2" || return 1
    _pinned_store "$PINNED_ENTRY" site _pinned_install "$repo" "$PINNED_COMMIT" "$module" || return 1
    local_root=${SLURM_TMPDIR:-/tmp}
    [[ -d "$local_root" && -w "$local_root" ]] || local_root=/tmp
    PINNED_REPO_DIR=$(mktemp -d "$local_root/${repo##*/}-${PINNED_COMMIT:0:12}.XXXXXX") || return 1
    if ! _pinned_unpack "$PINNED_ENTRY/site.tar" "$PINNED_REPO_DIR"; then
        rm -rf "${PINNED_REPO_DIR:?}"
        PINNED_REPO_DIR=""
        return 1
    fi
    echo "Using $repo@$PINNED_COMMIT from $PINNED_REPO_DIR" >&2
}

pinned_requirement() {
    local spec
    spec=$(grep -vE '^[[:space:]]*#' "$1" | grep -oE 'git\+https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-fA-F]{40}') \
        || { echo "pinned_repo: no git+https://github.com/<owner>/<repo>@<commit> line in $1" >&2; return 1; }
    [[ $(wc -l <<< "$spec") -eq 1 ]] || { echo "pinned_repo: more than one pinned repository in $1" >&2; return 1; }
    spec=${spec#git+https://github.com/}
    local repo=${spec%@*}
    pinned_repo "${repo%.git}" "${spec##*@}" "$2"
}

pinned_checkout() {
    local repo=$1 dir=$3
    [[ ! -e "$dir" ]] || { echo "pinned_repo: $dir exists already" >&2; return 1; }
    _pinned_entry "$repo" "$2" || return 1
    _pinned_store "$PINNED_ENTRY" checkout _pinned_clone "$repo" "$PINNED_COMMIT" || return 1
    _pinned_unpack "$PINNED_ENTRY/checkout.tar" "$dir" || return 1
    echo "Using $repo@$PINNED_COMMIT in $dir" >&2
}
