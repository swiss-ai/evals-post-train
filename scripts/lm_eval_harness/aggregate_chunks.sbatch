#!/bin/bash
#SBATCH --account=infra01
#SBATCH --cpus-per-task=16
#SBATCH --job-name=eval-aggregate
#SBATCH --mem=64000
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=normal
#SBATCH --time=00:30:00

# aggregate_chunks.sbatch - Merge completed chunk outputs, upload to W&B and write Every Eval Ever records
# Usage: EVAL_DIRS_FILE=<file> sbatch aggregate_chunks.sbatch <model> <name>

set -e
echo "START TIME: $(date)"

if (( $# != 2 )); then
    echo "Usage: sbatch aggregate_chunks.sbatch <model> <name>"
    exit 1
fi
MODEL=$1
NAME=$2

# These must be passed as env vars from the launcher
: "${ARTIFACTS_DIR:?ARTIFACTS_DIR is required}" "${MODEL_SERVE_ID:?MODEL_SERVE_ID is required}"
WANDB_ENTITY=${WANDB_ENTITY:-apertus}
WANDB_PROJECT=${WANDB_PROJECT:-apertus-1.5-post-training-v0.0}
TABLE_METRICS=${TABLE_METRICS:-""}
: "${EVAL_DIRS_FILE:?EVAL_DIRS_FILE is required}"
EVAL_INCOMPLETE_TASKS_FILE=${EVAL_INCOMPLETE_TASKS_FILE:-""}

# shellcheck source=scripts/common/secrets.sh
source scripts/common/secrets.sh
export WANDB_API_KEY="${WANDB_API_KEY:-}"
# shellcheck source=scripts/common/cache_dirs.sh
source scripts/common/cache_dirs.sh

if [ -f "$TABLE_METRICS" ]; then
    echo "Reading table metrics from file: $TABLE_METRICS"
    TABLE_METRICS=$(grep -v '^\s*#' "$TABLE_METRICS" | grep -v '^\s*$' | paste -sd' ' -)
fi

RUN_ROOT=$ARTIFACTS_DIR/$MODEL_SERVE_ID/results/lm_eval/$WANDB_ENTITY/$WANDB_PROJECT/$NAME
HARNESS_DIR=$RUN_ROOT/harness
mapfile -t SPLIT_DIRS < <(sed '/^[[:space:]]*$/d' "$EVAL_DIRS_FILE")
(( ${#SPLIT_DIRS[@]} > 0 )) || { echo "ERROR: no evaluation directories" >&2; exit 1; }
echo "Aggregating ${#SPLIT_DIRS[@]} completed chunk outputs for $NAME"
for split_dir in "${SPLIT_DIRS[@]}"; do
    [[ -d "$split_dir" ]] || { echo "ERROR: result directory does not exist: $split_dir" >&2; exit 1; }
    echo "  $split_dir"
done
if [[ -n "$EVAL_INCOMPLETE_TASKS_FILE" && -s "$EVAL_INCOMPLETE_TASKS_FILE" ]]; then
    echo "WARNING: uploading partial results; failed tasks:"
    sed 's/^/  - /' "$EVAL_INCOMPLETE_TASKS_FILE"
fi

# Create merged output directory
MERGED_DIR=$HARNESS_DIR/eval_merged_$(date +%Y%m%d_%H%M%S)_$SLURM_JOBID
mkdir -p "$MERGED_DIR"
if [[ -f "${EVAL_RUN_CONFIG:-}" ]]; then
    cp "$EVAL_RUN_CONFIG" "$MERGED_DIR/.eval-run-config.json"
fi
if [[ -n "${CHECKPOINT_METADATA_FILE:-}" && -f "$CHECKPOINT_METADATA_FILE" ]]; then
    cp "$CHECKPOINT_METADATA_FILE" "$MERGED_DIR/checkpoint_metadata.json"
elif [[ -n "${CHECKPOINT_METADATA_JSON:-}" ]]; then
    python3 -m scripts.common.checkpoint_metadata --from-json "$CHECKPOINT_METADATA_JSON" \
        --out-dir "$MERGED_DIR" --format path >/dev/null
elif [[ -f "$RUN_ROOT/checkpoint_metadata.json" ]]; then
    cp "$RUN_ROOT/checkpoint_metadata.json" "$MERGED_DIR/checkpoint_metadata.json"
fi

echo "Merging results into: $MERGED_DIR"

# Merge using Python script
MERGE_CMD="cd $PWD && python -m scripts.results.merge_split_results --split_dirs_file '$EVAL_DIRS_FILE' --output_dir '$MERGED_DIR'"
if [[ -n "$EVAL_INCOMPLETE_TASKS_FILE" && -s "$EVAL_INCOMPLETE_TASKS_FILE" ]]; then
    MERGE_CMD="$MERGE_CMD --exclude_tasks_file '$EVAL_INCOMPLETE_TASKS_FILE'"
fi
echo "Merge command: $MERGE_CMD"

srun -ul --mpi=pmix --environment=${EVAL_PREBUILT_CONTAINER_CONFIG:-./containers/env.toml} bash -c "$MERGE_CMD"

# Sum evaluation-only runtimes from completed chunks. An explicit value remains
# available for recovery of legacy result directories that predate duration files.
TOTAL_DURATION=0
MISSING_DURATIONS=0
for SPLIT_DIR in "${SPLIT_DIRS[@]}"; do
    DURATION_FILE="$SPLIT_DIR/eval_duration_seconds.txt"
    if [[ -f "$DURATION_FILE" ]]; then
        CHUNK_DURATION=$(tr -d '[:space:]' < "$DURATION_FILE")
        if [[ "$CHUNK_DURATION" =~ ^[0-9]+$ ]]; then
            TOTAL_DURATION=$((TOTAL_DURATION + CHUNK_DURATION))
            continue
        fi
    fi
    MISSING_DURATIONS=$((MISSING_DURATIONS + 1))
done
DURATION=${EVAL_DURATION:-$TOTAL_DURATION}
if (( MISSING_DURATIONS > 0 )); then
    echo "WARNING: $MISSING_DURATIONS result directories had no valid duration; aggregated duration is partial ($DURATION seconds)" >&2
fi

# This launch's Every Eval Ever records (LAUNCH_SETTINGS and EEE_MODEL_ID come from the launcher), in the image like the
# merge: its python has the export's standard library. Before the upload, which may fail.
srun -ul --mpi=pmix --environment="${EVAL_PREBUILT_CONTAINER_CONFIG:-./containers/env.toml}" bash -c \
    "cd $PWD && source scripts/common/eee_export.sh && eee_export python" ||
    echo "WARNING: the Every Eval Ever export did not run; the results are not affected." >&2

if [[ "${WANDB_MODE:-}" == disabled || -z "${WANDB_API_KEY:-}" ]]; then
    echo "Skipping W&B upload ($([[ "${WANDB_MODE:-}" == disabled ]] && echo "WANDB_MODE=disabled" || echo "no WANDB_API_KEY")). Merged results in: $MERGED_DIR"
else
    echo "Uploading merged results to wandb"
    WANDB_CMD="cd $PWD && python -m scripts.results.update_wandb_alignment --entity $WANDB_ENTITY --project $WANDB_PROJECT --logs_root $MERGED_DIR --name $NAME --main_metrics $TABLE_METRICS --eval_duration $DURATION"
    if [[ -f "$MERGED_DIR/checkpoint_metadata.json" ]]; then
        WANDB_CMD="$WANDB_CMD --checkpoint-metadata '$MERGED_DIR/checkpoint_metadata.json'"
    fi
    echo "Running: $WANDB_CMD"
    # Run in the evaluation environment, like run_lm_eval.sbatch: the image's own python has no wandb
    # (enroot/pyxis keep the base image's PATH, so its venv, LM_EVAL_VENV, is not first on it).
    srun -ul --mpi=pmix --environment=${EVAL_PREBUILT_CONTAINER_CONFIG:-./containers/env.toml} bash -c " \
        set -euo pipefail
        export PATH=\"\${LM_EVAL_VENV:-/opt/lm-eval-venv}/bin:\$PATH\"
        $WANDB_CMD
    "
fi

echo "Aggregation complete"
echo "END TIME: $(date)"
