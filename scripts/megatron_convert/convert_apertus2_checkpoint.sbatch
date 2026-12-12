#!/bin/bash
#SBATCH --account=infra01
#SBATCH --cpus-per-task=72
#SBATCH --job-name=convert-apertus2-hf
#SBATCH --mem=120000
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=normal
#SBATCH --time=01:00:00

# Converts an Apertus 2 (MoE, including KDA) Megatron torch_dist checkpoint to Hugging
# Face format with swiss-ai/hfconverter's exporter. Apertus 1.5 checkpoints use
# convert_megatron_checkpoint.sbatch instead. CPU only.
#
# Usage: sbatch convert_apertus2_checkpoint.sbatch <torch_dist iter_N dir> <hf_save_dir>
#
# Env vars:
#   TOKENIZER_DIR       (required) Directory with the tokenizer.json the checkpoint
#                       was trained with (args.tokenizer_model in its common.pt).
#   APERTUS2_HF_IMAGE   (required) The converter's squashfs image, built by
#                       hfconverter's cluster/container/build_container.sbatch.
#   HFCONVERTER_PATH    An existing hfconverter checkout to use (default: clone
#                       HFCONVERTER_REF next to the output).
#   HFCONVERTER_REF     Commit to clone (default: the one pinned below).

set -euo pipefail
mkdir -p logs

HFCONVERTER_REPO="https://github.com/swiss-ai/hfconverter.git"
HFCONVERTER_REF="${HFCONVERTER_REF:-4f8bdb55500786f10a77c0b6298fb761d2f24b2f}"
USAGE="Usage: sbatch convert_apertus2_checkpoint.sbatch <torch_dist iter dir> <hf_save_dir>"
LOAD_DIR="${1:?$USAGE}"
SAVE_DIR="${2:?$USAGE}"

die() { echo "$*" >&2; exit 1; }

# The exporter writes conversion_info.json last and leaves .export_incomplete on failure.
finished() { [[ -f "$SAVE_DIR/conversion_info.json" && ! -e "$SAVE_DIR/.export_incomplete" ]]; }

if finished; then
    echo "Converted checkpoint already exists at $SAVE_DIR; skipping (move it away to redo)."
    exit 0
fi
[[ -f "$LOAD_DIR/common.pt" ]] || die "Not a torch_dist checkpoint (no common.pt): $LOAD_DIR"
[[ -f "${TOKENIZER_DIR:-}/tokenizer.json" ]] || die "TOKENIZER_DIR must hold a tokenizer.json: '${TOKENIZER_DIR:-}'"
[[ -f "${APERTUS2_HF_IMAGE:-}" ]] || die "APERTUS2_HF_IMAGE is not a file: '${APERTUS2_HF_IMAGE:-}'"
# Never write over what is there: nothing is removed from the output directory.
[[ -z "$(ls -A "$SAVE_DIR" 2>/dev/null)" ]] || die "Output directory is not empty, remove it first: $SAVE_DIR"

# Each job exports into its own directory and renames it once certified, so a killed job
# blocks nothing and two jobs converting the same checkpoint cannot mix their shards.
SAVE_DIR="${SAVE_DIR%/}"
WORK_DIR="$SAVE_DIR.convert-${SLURM_JOB_ID:-$$}"
OUT_DIR="$WORK_DIR/hf"
mkdir -p "$WORK_DIR/tmp"
if [[ -z "${HFCONVERTER_PATH:-}" ]]; then
    HFCONVERTER_PATH="$WORK_DIR/hfconverter"
    git clone --quiet "$HFCONVERTER_REPO" "$HFCONVERTER_PATH"
    git -C "$HFCONVERTER_PATH" checkout --quiet "$HFCONVERTER_REF"
fi
echo "hfconverter@$(git -C "$HFCONVERTER_PATH" rev-parse HEAD 2>/dev/null || echo unknown)"

# Mount only the filesystems this node has: a missing source fails the container start.
MOUNTS=""
for fs in /capstor /iopsstor /users /ritom; do
    [[ -d "$fs" ]] && MOUNTS="${MOUNTS:+$MOUNTS, }\"$fs:$fs\""
done
EDF="$WORK_DIR/apertus2-hf.toml"
cat > "$EDF" <<EOF
image = "$APERTUS2_HF_IMAGE"
mounts = [$MOUNTS]
writable = true

[env]
PMIX_MCA_psec = "native"

[annotations]
com.hooks.cxi.enabled = "false"
EOF

srun -ul --environment="$EDF" --nodes=1 --ntasks=1 --export=ALL bash -c "
    set -euo pipefail
    export PYTHONPATH='$HFCONVERTER_PATH' TMPDIR='$WORK_DIR/tmp'
    export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    cd '$HFCONVERTER_PATH'
    python -m exporter.export \
        --checkpoint-dir '$LOAD_DIR' \
        --output-dir '$OUT_DIR' \
        --tokenizer-dir '$TOKENIZER_DIR' \
        --verify-load \
        --log-level INFO
"

[[ -f "$OUT_DIR/conversion_info.json" && ! -e "$OUT_DIR/.export_incomplete" ]] \
    || die "Export ended without a conversion_info.json certificate: $OUT_DIR"
if finished; then
    echo "Another job finished $SAVE_DIR first; this export stays at $OUT_DIR"
else
    # -T: fail rather than move into a directory that has appeared meanwhile.
    mv -T "$OUT_DIR" "$SAVE_DIR"
    echo "Converted checkpoint written to $SAVE_DIR"
fi
