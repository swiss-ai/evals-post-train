#!/bin/bash
#SBATCH --account=infra01
#SBATCH --cpus-per-task=8
#SBATCH --job-name=gdpval
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=normal
#SBATCH --time=23:59:00

# run_gdpval.sbatch - SLURM wrapper for scripts/custom/run_gdpval.sh.
#
# GDPval-AA v2 drives Stirrup against an already-running served endpoint and executes code in
# an external sandbox (--sandbox-backend opensandbox or e2b), so this job asks for CPU only.
# No --mem: on highprio Slurm cancels small jobs when they set their own. Runs in the prebuilt
# eval image when EVAL_PREBUILT_ENV=1 (GDPVAL_VENV baked in, nothing installed), else in
# containers/env.toml.
#
# Usage:
#   sbatch scripts/custom/run_gdpval.sbatch <run_gdpval.sh args...>
# e.g.
#   sbatch scripts/custom/run_gdpval.sbatch --model chonk --api-base-url https://<server>/v1 \
#     --sandbox-backend opensandbox --judge-base-url http://<judge>:8000/v1 \
#     --judge-model google/gemma-4-31B-it --limit 2
# All arguments are forwarded verbatim; `bash scripts/custom/run_gdpval.sh --help` lists them.
# Without --out-dir the results go to <run folder>/results/gdpval/<job id>/
# (scripts/common/artifacts.py): <workdir>/gdpval_runs/ and <workdir>/gdpval_result.json.

set -e

if (( $# == 0 )); then
    echo "Usage: sbatch scripts/custom/run_gdpval.sbatch <run_gdpval.sh args...>" >&2
    echo "See 'bash scripts/custom/run_gdpval.sh --help' for the argument list." >&2
    exit 1
fi

echo "START TIME: $(date)"
echo "Using nodes: $SLURM_JOB_NODELIST"

# shellcheck source=scripts/common/secrets.sh
source scripts/common/secrets.sh
export CSCS_SERVING_API="${CSCS_SERVING_API:-}" CSCS_SERVING_API_PERSONAL="${CSCS_SERVING_API_PERSONAL:-}" TARGET_API_KEY="${TARGET_API_KEY:-}"
for _var in \
    OPENSANDBOX_API_KEY OPENSANDBOX_DOMAIN E2B_API_KEY BRAVE_API_KEY HF_TOKEN \
    OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY \
    WANDB_API_KEY WANDB_ENTITY WANDB_PROJECT WANDB_MODE \
    JUDGE_API_KEY GDPVAL_JUDGE_API_KEY GDPVAL_JUDGE_BASE_URL GDPVAL_JUDGE_MODEL \
    GDPVAL_JUDGE_OPENAI_MODEL GDPVAL_JUDGE_OPENAI_API_KEY \
    GDPVAL_JUDGE_GOOGLE_MODEL GDPVAL_JUDGE_GOOGLE_API_KEY \
    GDPVAL_JUDGE_ANTHROPIC_MODEL GDPVAL_JUDGE_ANTHROPIC_API_KEY; do
    [[ -n "${!_var:-}" ]] && export "$_var"
done
unset _var

environment=./containers/env.toml
if [[ "${EVAL_PREBUILT_ENV:-0}" == "1" && -n "${EVAL_PREBUILT_CONTAINER_CONFIG:-}" ]]; then
    environment=$EVAL_PREBUILT_CONTAINER_CONFIG
fi

srun -n 1 --mpi=pmix -ul --environment="$environment" \
    --export=ALL \
    bash -c '
        set -euo pipefail
        cd "$SLURM_SUBMIT_DIR"
        unset SSL_CERT_FILE
        exec bash scripts/custom/run_gdpval.sh "$@"
    ' -- "$@"

echo "END TIME: $(date)"
