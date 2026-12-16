#!/bin/bash
#
# run_lmms_eval.sh - Run one multimodal benchmark of lmms-eval against a served OpenAI-compatible endpoint
# (lmms-eval's `--model openai`). Images travel in the chat requests; no model is loaded here. docs/lmms-eval.md.
#
# Usage:
#   scripts/lmms_eval/run_lmms_eval.sh --task <task> --model <name> --api-base-url <url> [options]
#
# Required:
#   --task <task>              An lmms-eval task: mmstar, mmmu_val or chartqa.
#   --model <name>             The name the model is served under.
#   --api-base-url <url>       OpenAI-compatible endpoint serving --model (bare host or /v1 root).
#                               Its key: TARGET_API_KEY (default: the CSCS key for that URL, see
#                               scripts/common/secrets.sh). For a server of your own set TARGET_API_KEY=local.
#
# Decoding (defaults: temperature of the `greedy` profile, 16384 new tokens, seed 1234):
#   --temperature V, --top-p V  Sampling (docs/sampling.md); lmms-eval sends no other sampler.
#   --sampling-profile <name>   A profile of the sampling config (default: greedy);
#   --sampling-config <file>    another file instead of configs/sampling_defaults.json.
#   --max-new-tokens <n>        Generation limit, replacing the task's own (16 to 128).
#   --seed <n>                  lmms-eval's --seed (the client's random generators; not sent to the server).
#
# Options:
#   --limit <n>                The FIRST n examples (lmms-eval's --limit, not a random subset): a smoke test.
#   --num-concurrent <n>       Parallel requests (default: 64).
#   --artifacts-dir <path>, --model-serve-id <id>  The run folder is <path>/<id> (scripts/common/artifacts.py).
#   --model-id <owner/model>                       Write Every Eval Ever records of the complete results when the run is over
#                                                  (docs/results.md); without it, a notice and no records.
#   --name <name>              Run name in W&B (default: the model's name, with / : and spaces as -).
#   --wandb-entity <entity>    W&B entity and project to upload the results to (also WANDB_ENTITY,
#   --wandb-project <project>  WANDB_PROJECT; default apertus/e-p-t-pool).
#                              Uploaded whenever a W&B key is available, like lm-eval-harness runs.
#   --no-wandb                 Don't upload (also WANDB_MODE=disabled), e.g. for a smoke test.
#   --out-dir <path>           Where this benchmark's runs go (default: <run folder>/results/lmms_eval/<task>).
#                               Every run gets a folder of its own below it.
#   --meta <key=value>, --checkpoint-metadata <file>
#                              Optional arbitrary checkpoint metadata (repeatable --meta; numeric/bool/JSON
#                              values keep their types): persisted to checkpoint_metadata.json in --out-dir
#                              and in the run's folder (scripts/common/checkpoint_metadata.py).
#   --cache-dir <path>         Where lmms-eval is fetched to (default: ${EVAL_ENV_CACHE_ROOT:-$SCRATCH/eval-envs}).
#
# Environment: HF_TOKEN (the tasks ask for one; environment or scripts/secrets.env), WANDB_API_KEY for the
# upload (without it, no upload) and LMMS_EVAL_PYTHON, a Python with lmms-eval's dependencies (default:
# /opt/venv/bin/python, containers/env_lmms_eval.toml).
#
# Results, in the run's folder: lmms-eval's <model>/<time>_<task>_results.json and
# <model>/<time>_samples_<task>.jsonl (one line per example), and summary.json (scores and settings). The run
# fails if either file is missing or a request failed: lmms-eval itself exits 0 then. A run that succeeded is
# uploaded to W&B: its scores and a few examples.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

die() { echo "$*" >&2; exit 1; }

usage() {
    sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'
}

TASK=""
MODEL=""
API_BASE_URL=${API_BASE_URL:-""}
WORKDIR=""
LIMIT=""
NUM_CONCURRENT=64
MAX_NEW_TOKENS=16384
SEED=1234
SAMPLING_ARGS=(--framework lmms_eval --format json)
EEE_MODEL_ID=""
NAME=""
NO_WANDB=0
CHECKPOINT_META_ARGS=()
CHECKPOINT_METADATA_JSON=""
LAUNCH_ARGV=("$@")  # saved with the results (scripts/common/launch_settings.py)

while (( $# > 0 )); do
    case "$1" in
        --task) TASK=$2; shift 2 ;;
        --model) MODEL=$2; shift 2 ;;
        --api-base-url) API_BASE_URL=$2; shift 2 ;;
        --out-dir) WORKDIR=$2; shift 2 ;;
        --artifacts-dir) export ARTIFACTS_DIR=$2; shift 2 ;;
        --model-serve-id) export MODEL_SERVE_ID=$2; shift 2 ;;
        --model-id) EEE_MODEL_ID=$2; shift 2 ;;
        --limit) LIMIT=$2; shift 2 ;;
        --name) NAME=$2; shift 2 ;;
        --wandb-entity) WANDB_ENTITY=$2; shift 2 ;;
        --wandb-project) WANDB_PROJECT=$2; shift 2 ;;
        --no-wandb) NO_WANDB=1; shift ;;
        --num-concurrent) NUM_CONCURRENT=$2; shift 2 ;;
        --max-new-tokens) MAX_NEW_TOKENS=$2; shift 2 ;;
        --seed) SEED=$2; shift 2 ;;
        --temperature|--top-p) SAMPLING_ARGS+=("$1" "$2"); shift 2 ;;
        --sampling-profile) SAMPLING_ARGS+=(--profile "$2"); shift 2 ;;
        --sampling-config) SAMPLING_ARGS+=(--config "$2"); shift 2 ;;
        --cache-dir) export EVAL_ENV_CACHE_ROOT=$2; shift 2 ;;
        --meta|--checkpoint-metadata) CHECKPOINT_META_ARGS+=("$1" "$2"); shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown argument: $1 (see --help)" ;;
    esac
done

[[ -n "$TASK" ]] || die "Missing --task. See --help."
[[ "$TASK" != *,* ]] || die "One benchmark per run: --task takes one task."
[[ -n "$MODEL" ]] || die "Missing --model. See --help."
[[ -n "$API_BASE_URL" ]] || die "Missing --api-base-url. See --help."
[[ "$API_BASE_URL" == */v1 || "$API_BASE_URL" == */v1/ ]] || API_BASE_URL="${API_BASE_URL%/}/v1"
# lmms-eval splits --model_args at commas.
[[ "$MODEL$API_BASE_URL" != *,* ]] || die "--model and --api-base-url may not contain a comma."
# lmms-eval's openai backend takes a name containing one of these for an OpenAI reasoning model and drops
# temperature and max_tokens from every request.
case "$MODEL" in
    *o1*|*o3*|*o4*|*gpt-5*) die "lmms-eval would ignore the decoding settings for a model named '$MODEL'" \
        "(it contains o1, o3, o4 or gpt-5): serve it under another name." ;;
esac

NAME=${NAME:-$(echo "$MODEL" | tr '/: ' '---')}
ARTIFACTS_OUT=$(python3 -m scripts.common.artifacts "$MODEL") || exit 1
eval "$ARTIFACTS_OUT"
WORKDIR=${WORKDIR:-"$RUN_DIR/results/lmms_eval/$TASK"}

SAMPLING=$(python3 -m scripts.common.sampling "${SAMPLING_ARGS[@]}") || exit 1
GEN_KWARGS=$(python3 -c '
import json, sys
values = json.loads(sys.argv[1])
unsent = sorted(set(values) - {"temperature", "top_p"})
if unsent:
    sys.exit("lmms-eval does not send " + ", ".join(unsent) + ": use a profile with temperature and top_p only")
values.setdefault("temperature", 0)
print(",".join([f"max_new_tokens={int(sys.argv[2])}", *(f"{k}={v}" for k, v in sorted(values.items()))]))
' "$SAMPLING" "$MAX_NEW_TOKENS") || exit 1
if (( ${#CHECKPOINT_META_ARGS[@]} > 0 )); then
    CHECKPOINT_METADATA_JSON=$(python3 -m scripts.common.checkpoint_metadata --format json "${CHECKPOINT_META_ARGS[@]}") || exit 1
fi

# shellcheck source=scripts/common/secrets.sh
source scripts/common/secrets.sh
KEY="${TARGET_API_KEY:-$(serving_key "$API_BASE_URL")}"
PYTHON=${LMMS_EVAL_PYTHON:-/opt/venv/bin/python}
command -v "$PYTHON" >/dev/null 2>&1 ||
    die "No Python at $PYTHON: run through run_lmms_eval.sbatch (containers/env_lmms_eval.toml) or set LMMS_EVAL_PYTHON."
[[ -n "${HF_TOKEN:-}" ]] || die "Missing HF_TOKEN (environment or scripts/secrets.env): the tasks ask for one."
export HF_TOKEN
# shellcheck source=scripts/common/wandb.sh
source scripts/common/wandb.sh
if (( NO_WANDB )); then
    wandb_setup "--no-wandb"
else
    wandb_setup || exit 1
fi
# shellcheck source=scripts/common/preflight.sh
source scripts/common/preflight.sh
preflight_done
LAUNCH_SETTINGS=$(python3 -m scripts.common.launch_settings --out-dir "$WORKDIR" --framework lmms_eval --tasks "$TASK" \
    --launcher scripts/lmms_eval/run_lmms_eval.sh -- ${LAUNCH_ARGV[@]+"${LAUNCH_ARGV[@]}"}) || exit 1
if [[ -n "$CHECKPOINT_METADATA_JSON" ]]; then
    python3 -m scripts.common.checkpoint_metadata --from-json "$CHECKPOINT_METADATA_JSON" \
        --out-dir "$WORKDIR" --format path >/dev/null || exit 1
fi

# shellcheck source=scripts/lmms_eval/fetch_lmms_eval.sh
source scripts/lmms_eval/fetch_lmms_eval.sh
fetch_lmms_eval || die "Fetching lmms-eval (requirements/lmms-eval.txt) failed."

RUN_OUT="$WORKDIR/$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-$$}"
mkdir -p "$RUN_OUT"
if [[ -n "$CHECKPOINT_METADATA_JSON" ]]; then
    python3 -m scripts.common.checkpoint_metadata --from-json "$CHECKPOINT_METADATA_JSON" \
        --out-dir "$RUN_OUT" --format path >/dev/null || exit 1
fi

# The key goes in the environment: lmms-eval writes --model_args into its results file.
export OPENAI_API_KEY="${KEY:-EMPTY}"
export PYTHONPATH="$LMMS_EVAL_PATH${PYTHONPATH:+:$PYTHONPATH}"
ARGS=(--model openai --model_args "model=$MODEL,base_url=$API_BASE_URL,num_concurrent=$NUM_CONCURRENT"
      --tasks "$TASK" --batch_size 1 --seed "$SEED" --gen_kwargs "$GEN_KWARGS"
      --output_path "$RUN_OUT" --log_samples)
[[ -z "$LIMIT" ]] || ARGS+=(--limit "$LIMIT")

echo "+ python -m lmms_eval ${ARGS[*]}"
"$PYTHON" -m lmms_eval "${ARGS[@]}"

"$PYTHON" scripts/lmms_eval/check_run.py "$RUN_OUT" --task "$TASK" --max-new-tokens "$MAX_NEW_TOKENS" \
    --setting "model=$MODEL" --setting "api_base_url=$API_BASE_URL" --setting "gen_kwargs=$GEN_KWARGS" \
    --setting "seed=$SEED" --setting "limit=${LIMIT:-none}" --setting "lmms_eval_commit=$LMMS_EVAL_COMMIT"

# shellcheck source=scripts/common/eee_export.sh
source scripts/common/eee_export.sh
eee_export "$PYTHON"

if (( WANDB_UPLOAD )); then
    "$PYTHON" -m scripts.results.update_wandb_lmms_eval --entity "$WANDB_ENTITY" --project "$WANDB_PROJECT" \
        --name "$NAME" --run-dir "$RUN_OUT"
fi
