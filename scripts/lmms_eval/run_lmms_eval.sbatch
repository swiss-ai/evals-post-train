#!/bin/bash
#SBATCH --account=infra01
#SBATCH --cpus-per-task=32
#SBATCH --job-name=lmms-eval
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=normal
#SBATCH --time=03:00:00

# run_lmms_eval.sbatch - SLURM wrapper for scripts/lmms_eval/run_lmms_eval.sh on Clariden.
#
# The model is served elsewhere (--api-base-url): this job only sends requests and scores the answers, in
# containers/env_lmms_eval.toml. All arguments go to run_lmms_eval.sh. Keys come from the environment or
# scripts/secrets.env. A dataset is downloaded on first use (MMMU took over 45 minutes): set HF_HOME to a
# cache that already has it.

set -e

if (( $# == 0 )); then
    echo "Usage: sbatch scripts/lmms_eval/run_lmms_eval.sbatch <run_lmms_eval.sh args...>" >&2
    exit 1
fi

echo "START TIME: $(date)"
echo "Using nodes: $SLURM_JOB_NODELIST"

# shellcheck source=scripts/common/secrets.sh
source scripts/common/secrets.sh
export HF_TOKEN="${HF_TOKEN:-}" CSCS_SERVING_API="${CSCS_SERVING_API:-}"
export CSCS_SERVING_API_PERSONAL="${CSCS_SERVING_API_PERSONAL:-}" TARGET_API_KEY="${TARGET_API_KEY:-}"
export WANDB_API_KEY="${WANDB_API_KEY:-}"
# shellcheck source=scripts/common/cache_dirs.sh
source scripts/common/cache_dirs.sh
# Fetched on the node, which has git, before the container starts.
# shellcheck source=scripts/lmms_eval/fetch_lmms_eval.sh
source scripts/lmms_eval/fetch_lmms_eval.sh
fetch_lmms_eval

srun -n 1 -ul --environment=./containers/env_lmms_eval.toml \
    --export=ALL,HF_TOKEN,CSCS_SERVING_API,CSCS_SERVING_API_PERSONAL,TARGET_API_KEY,WANDB_API_KEY \
    bash -c '
        set -euo pipefail
        cd "$SLURM_SUBMIT_DIR"
        export PATH=/opt/venv/bin:$PATH
        exec bash scripts/lmms_eval/run_lmms_eval.sh "$@"
    ' -- "$@"

echo "END TIME: $(date)"
