#!/bin/bash
#SBATCH --account=infra01
#SBATCH --cpus-per-task=8
#SBATCH --job-name=automation-bench
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=normal
#SBATCH --time=23:59:00

# run_automation_bench.sbatch - SLURM wrapper for scripts/custom/run_automation_bench.sh.
#
# AutomationBench evaluates an already-running served endpoint (simulated SaaS tools run in-process
# in Python, no containers or GPUs needed), so this job asks for CPU only. No --mem: on highprio
# Slurm cancels small jobs when they set their own. The job runs in the prebuilt eval image when
# EVAL_PREBUILT_ENV=1 (AutomationBench baked in, nothing installed), else in containers/env.toml.
#
# Usage:
#   sbatch scripts/custom/run_automation_bench.sbatch <run_automation_bench.sh args...>
# e.g.
#   sbatch scripts/custom/run_automation_bench.sbatch --domains all --model chonk \
#     --api-base-url https://<server>/v1 --limit 2 --no-wandb
# All arguments are forwarded verbatim; `bash scripts/custom/run_automation_bench.sh --help` lists them.
# Without --out-dir the results go to <run folder>/results/automation_bench/<job id>/
# (scripts/common/artifacts.py): <workdir>/results.json and <workdir>/summary.json.

set -e

if (( $# == 0 )); then
    echo "Usage: sbatch scripts/custom/run_automation_bench.sbatch <run_automation_bench.sh args...>" >&2
    echo "See 'bash scripts/custom/run_automation_bench.sh --help' for the argument list." >&2
    exit 1
fi

echo "START TIME: $(date)"
echo "Using nodes: $SLURM_JOB_NODELIST"

# shellcheck source=scripts/common/secrets.sh
source scripts/common/secrets.sh
export CSCS_SERVING_API="${CSCS_SERVING_API:-}" CSCS_SERVING_API_PERSONAL="${CSCS_SERVING_API_PERSONAL:-}" TARGET_API_KEY="${TARGET_API_KEY:-}"
[[ -n "${OPENAI_API_KEY:-}" ]] && export OPENAI_API_KEY
[[ -n "${ANTHROPIC_API_KEY:-}" ]] && export ANTHROPIC_API_KEY
[[ -n "${GEMINI_API_KEY:-}" ]] && export GEMINI_API_KEY
[[ -n "${WANDB_API_KEY:-}" ]] && export WANDB_API_KEY

environment=./containers/env.toml
if [[ "${EVAL_PREBUILT_ENV:-0}" == "1" && -n "${EVAL_PREBUILT_CONTAINER_CONFIG:-}" ]]; then
    environment=$EVAL_PREBUILT_CONTAINER_CONFIG
fi

srun -n 1 --mpi=pmix -ul --environment="$environment" \
    --export=ALL,CSCS_SERVING_API,CSCS_SERVING_API_PERSONAL,TARGET_API_KEY,OPENAI_API_KEY,ANTHROPIC_API_KEY,GEMINI_API_KEY,WANDB_API_KEY \
    bash -c '
        set -euo pipefail
        cd "$SLURM_SUBMIT_DIR"
        unset SSL_CERT_FILE
        exec bash scripts/custom/run_automation_bench.sh "$@"
    ' -- "$@"

echo "END TIME: $(date)"
