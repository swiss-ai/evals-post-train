#!/bin/bash
#SBATCH --account=infra01
#SBATCH --job-name=browsecomp-bm25
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32000
#SBATCH --partition=normal
#SBATCH --time=11:59:00
#SBATCH --signal=B:TERM@60
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out
#
# run_browsecomp_bm25.sbatch - The BM25 retriever server for BrowseComp-Plus
# (scripts/inspect_ai/browsecomp_plus_bm25.py, docs/inspect-ai.md). Submit from the
# repository root on Clariden:
#
#   sbatch scripts/inspect_ai/run_browsecomp_bm25.sbatch
#
# Once the index is open and /health answers 200, the job writes its URL (the eval's
# BROWSECOMP_RETRIEVER_URL) to BM25_URL_FILE and serves until the job ends.
#
# BM25_ENV       Java 21 + Pyserini conda/micromamba env (default: shared Capstor copy)
# BM25_HF_HOME   HF cache holding Tevatron/browsecomp-plus-indexes (default: shared Capstor copy)
# BM25_PORT      default 8001
# BM25_URL_FILE  default logs/browsecomp-bm25-<job id>.url

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
die() { echo "ERROR: $*" >&2; exit 1; }

BM25_ENV="${BM25_ENV:-/capstor/store/cscs/swissai/infra01/evals/evals_pipeline_artifacts/bm25-env}"
BM25_HF_HOME="${BM25_HF_HOME:-/capstor/store/cscs/swissai/infra01/evals/evals_pipeline_artifacts/bm25-hf}"
BM25_PORT="${BM25_PORT:-8001}"
BM25_URL_FILE="${BM25_URL_FILE:-$PWD/logs/browsecomp-bm25-${SLURM_JOB_ID:-local}.url}"

[[ -f scripts/inspect_ai/browsecomp_plus_bm25.py ]] || die "Submit from the repository root."
[[ -x "$BM25_ENV/bin/python" ]] || die "No Python executable at $BM25_ENV/bin/python (see docs/inspect-ai.md)."
[[ -d "$BM25_ENV/lib/jvm" ]] || die "No Java 21 JVM at $BM25_ENV/lib/jvm (see docs/inspect-ai.md)."

server_pid=""
cleanup() {
    set +e
    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null
        wait "$server_pid" 2>/dev/null
    fi
    rm -f "$BM25_URL_FILE"
}
trap cleanup EXIT
trap 'exit 0' TERM INT

(
    export JAVA_HOME="$BM25_ENV/lib/jvm"
    export HF_HOME="$BM25_HF_HOME"
    export HF_HUB_CACHE="$BM25_HF_HOME/hub"
    if [[ -d "$BM25_HF_HOME/hub/datasets--Tevatron--browsecomp-plus-indexes/snapshots/b3f37f70c33829eb09d04784a54277a31871fd63/bm25" ]]; then
        export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
    fi
    exec "$BM25_ENV/bin/python" scripts/inspect_ai/browsecomp_plus_bm25.py --port "$BM25_PORT"
) &
server_pid=$!

answers() {
    "$BM25_ENV/bin/python" -c 'import sys, urllib.request as u
u.build_opener(u.ProxyHandler({})).open(sys.argv[1], timeout=5)' "http://127.0.0.1:$BM25_PORT/health" 2>/dev/null
}
started=$SECONDS
until answers; do
    kill -0 "$server_pid" 2>/dev/null || die "The BM25 retriever exited during start-up."
    (( SECONDS - started < 600 )) || die "The BM25 retriever did not answer within 600 s."
    sleep 2
done

address=$(getent ahostsv4 "$(hostname)" | awk 'NR == 1 { print $1 }')
mkdir -p "$(dirname "$BM25_URL_FILE")"
echo "http://$address:$BM25_PORT" >"$BM25_URL_FILE"
echo "BrowseComp-Plus BM25 ready on http://$address:$BM25_PORT; written to $BM25_URL_FILE"

wait "$server_pid"
die "The BM25 retriever stopped."
