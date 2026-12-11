#!/bin/bash
#SBATCH --account=infra01
#SBATCH --cpus-per-task=16
#SBATCH --job-name=official
#SBATCH --mem=64000
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=normal
#SBATCH --time=11:59:00

# run_official.sbatch - SLURM wrapper for scripts/custom/run_official.sh (a benchmark with its authors' own code).
# A CPU-only job against a served model (--api-base-url); SciCode's test cases run here too.
#   sbatch [-p debug -t 1:00:00] scripts/custom/run_official.sbatch --benchmark hle_diamond --model m --api-base-url http://host:8000/v1 --limit 2

set -e
if (( $# == 0 )); then
    echo "Usage: sbatch scripts/custom/run_official.sbatch <run_official.sh args...>" >&2
    exit 1
fi
ulimit -c 0
echo "START TIME: $(date)"
echo "Using nodes: $SLURM_JOB_NODELIST"
export PATH="$HOME/.local/bin:$PATH"
STATUS=0
bash scripts/custom/run_official.sh "$@" || STATUS=$?
echo "END TIME: $(date)"
exit $STATUS
