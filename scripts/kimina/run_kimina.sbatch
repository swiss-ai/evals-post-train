#!/bin/bash
#SBATCH --account=infra01
#SBATCH --job-name=kimina-server
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --partition=normal
#SBATCH --time=11:59:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out
#
# run_kimina.sbatch - A Kimina Lean Server, which checks the proofs of the miniF2F lm-eval tasks
# (docs/kimina.md). Submit from the repository root on Clariden:
#
#   export KIMINA_API_KEY=...   # the eval needs the same one
#   sbatch scripts/kimina/run_kimina.sbatch
#
# The job takes the server at the commit of requirements/kimina-server.commit (fetched once per commit,
# scripts/common/pinned_repo.sh), copies Lean and Mathlib
# into memory, and once the server answers writes its URL (the eval's KIMINA_URL) to KIMINA_URL_FILE.
# It serves until the job ends. The server compiles model-written code: treat its node as running
# untrusted code.
#
# KIMINA_API_KEY   required: the key the server asks for
# KIMINA_PORT      default 8100
# KIMINA_REPLS     Lean processes kept ready, default 32
# KIMINA_URL_FILE  default logs/kimina-<job id>.url
# LEAN_ROOT        the Lean project with its built Mathlib, and its toolchain under elan/
# LEAN_REPL        the built REPL of leanprover-community/repl for that Lean version

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
die() { echo "ERROR: $*" >&2; exit 1; }

LEAN_ROOT="${LEAN_ROOT:-/capstor/store/cscs/swissai/infra01/lean_apertus_v2/lean-v4.34.0}"
LEAN_TOOLCHAIN="$LEAN_ROOT/elan/toolchains/leanprover--lean4---v4.34.0"
LEAN_REPL="${LEAN_REPL:-/capstor/store/cscs/swissai/infra01/lean_apertus_v2/kimina-install/repl-v4.34.0/.lake/build/bin/repl}"
KIMINA_PORT="${KIMINA_PORT:-8100}"
KIMINA_REPLS="${KIMINA_REPLS:-32}"
KIMINA_URL_FILE="${KIMINA_URL_FILE:-$PWD/logs/kimina-${SLURM_JOB_ID:-local}.url}"

[[ -f requirements/kimina-server.commit ]] || die "Submit from the repository root."
[[ -n "${KIMINA_API_KEY:-}" ]] || die "Set KIMINA_API_KEY: the server must not run without a key."
[[ -d "$LEAN_TOOLCHAIN" ]] || die "No Lean toolchain at $LEAN_TOOLCHAIN"
[[ -x "$LEAN_REPL" ]] || die "No Lean REPL at $LEAN_REPL"
read -r repo commit < <(grep -Ev '^[[:space:]]*(#|$)' requirements/kimina-server.commit)

# The venv is built once and kept, so uv needs no cache of its own: HOME on Clariden is small, and a
# cache on scratch loses files to its age-based cleanup. Wheels only: a package built from source would
# pull a compiler into the job. Python 3.11: the pins have no wheels for every newer one.
export UV_NO_CACHE=1 UV_NO_BUILD=1
# shellcheck source=scripts/common/locked_venv.sh
source scripts/common/locked_venv.sh
locked_venv requirements/kimina-runtime.lock "3.11.*" || die "Installing requirements/kimina-runtime.lock failed."
# shellcheck source=scripts/common/pinned_repo.sh
source scripts/common/pinned_repo.sh

# The server's checkout and the copy of Lean live in memory, in a directory of this job alone.
work=$(mktemp -d /dev/shm/kimina.XXXXXX)
server_pid=""
cleanup() {
    set +e
    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null
        wait "$server_pid" 2>/dev/null
    fi
    rm -rf "${work:?}"
    rm -f "$KIMINA_URL_FILE"
    echo "Removed $work"
}
trap cleanup EXIT
trap 'exit 0' TERM INT

pinned_checkout "$repo" "$commit" "$work/server" || die "Could not get $repo@$commit."

echo "Copying Lean and Mathlib into $work"
"$LOCKED_VENV/bin/python" scripts/kimina/stage_lean.py "$LEAN_TOOLCHAIN" "$LEAN_ROOT" "$work"
lean_path=$(printf '%s:' "$work"/packages/*)

# Every REPL starts with the header of the miniF2F statements imported.
header=$'import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0\n\nopen BigOperators Real Nat Topology Rat\n\n'
init_repls=$("$LOCKED_VENV/bin/python" -c 'import json, sys; print(json.dumps({sys.argv[1]: int(sys.argv[2])}))' \
    "$header" "$KIMINA_REPLS")

(
    cd "$work/server"
    # Exported, not passed as arguments: the key must not show in the process list.
    export LEAN_SERVER_API_KEY="$KIMINA_API_KEY" LEAN_SERVER_HOST=0.0.0.0 LEAN_SERVER_PORT="$KIMINA_PORT"
    export LEAN_SERVER_ENVIRONMENT=prod LEAN_SERVER_LOG_LEVEL=WARNING LEAN_SERVER_LOG_SNIPPETS=false
    export LEAN_SERVER_REPL_PATH="$LEAN_REPL" LEAN_SERVER_PROJECT_DIR="$work"
    export LEAN_SERVER_LEAN_PATH="${lean_path%:}" LEAN_SERVER_LEAN_SYSROOT="$work/toolchain"
    export LEAN_SERVER_DIRECT_EXEC=true LEAN_SERVER_PREWARM=true LEAN_SERVER_CHECK_HEADER=true
    export LEAN_SERVER_MAX_REPLS="$KIMINA_REPLS" LEAN_SERVER_INIT_REPLS="$init_repls"
    export LEAN_SERVER_MAX_REPL_MEM=32G LEAN_SERVER_MAX_WAIT=3600 LEAN_SERVER_HEADER_TIMEOUT=900
    export LEAN_SERVER_MONITOR_REPLS=false
    export PYTHONPATH="$work/server/client:$work/server"
    exec "$LOCKED_VENV/bin/python" -m server
) &
server_pid=$!

# Asked with the venv's Python, never through a proxy: curl is not on every node or image (the evaluation image
# has none).
answers() {
    "$LOCKED_VENV/bin/python" -c 'import sys, urllib.request as u
u.build_opener(u.ProxyHandler({})).open(sys.argv[1], timeout=5)' "http://127.0.0.1:$KIMINA_PORT/health" 2>/dev/null
}
started=$SECONDS
until answers; do
    kill -0 "$server_pid" 2>/dev/null || die "The server exited during start-up."
    (( SECONDS - started < 900 )) || die "The server did not answer within 900 s."
    sleep 2
done
address=$(getent ahostsv4 "$(hostname)" | awk 'NR == 1 { print $1 }')
mkdir -p "$(dirname "$KIMINA_URL_FILE")"
echo "http://$address:$KIMINA_PORT" >"$KIMINA_URL_FILE"
echo "Kimina ready on http://$address:$KIMINA_PORT ($KIMINA_REPLS REPLs); written to $KIMINA_URL_FILE"

wait "$server_pid"
die "The server stopped."
