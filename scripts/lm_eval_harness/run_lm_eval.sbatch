#!/bin/bash
#SBATCH --account=infra01
#SBATCH --cpus-per-task=200
#SBATCH --gres=gpu:4
#SBATCH --job-name=evaluation
#SBATCH --mem=460000
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --exclusive
#SBATCH --partition=normal
#SBATCH --time=11:59:00
#SBATCH --exclude=nid006784
#SBATCH --exclude=nid007014
#SBATCH --exclude=nid007127
#SBATCH --exclude=nid007348
#SBATCH --exclude=nid007449
#SBATCH --exclude=nid007548
#SBATCH --exclude=nid007587
#SBATCH --exclude=nid006679
#SBATCH --exclude=nid006975
#SBATCH --exclude=nid007620

# Aux functions.
usage() {
	echo "Usage: sbatch run_lm_eval.sbatch <model> <name>"
	echo "Runs evaluation of the specified model. The 'model' should a huggingface path/name."
	echo "The 'name' shall be used as an unique identifier."
	echo "In addition of these three necessary positional arguments, you can specify the following bash environment variables. Unless explicitly stated, all of these are optional:"
	echo " TOKENIZER: A huggingface tokenizer path/name. Needed if 'model' is a megatron checkpoint, otherwise the default will be set as the same value as 'model'."
	echo " BS: Batch size."
	echo " REVISION: Only used in huggingface models. If set, this revision of the model will be evaluated."
	echo " SIZE: Legacy/informational approximate model size in billions."
	echo " MAX_LENGTH: Optional backend context limit (vLLM max_model_len; Megatron seq_length)."
	echo " MAX_NEW_TOKENS: Generation budget of thinking/reasoning-effort runs; replaces every task's own max_gen_toks (default when thinking: 32768; on the openai backend with MAX_LENGTH set, MAX_LENGTH, which the harness clamps per request to the window minus the prompt)."
	echo " VLLM_TP_SIZE / VLLM_DP_SIZE: Explicit vLLM topology. Defaults to TP=4/DP=1, or TP=1/DP=4 when a model name unambiguously indicates <30B."
	echo " VLLM_MEMORY_FRACTION: vLLM/SGLang GPU memory fraction (default: 0.8)."
	echo " MEGATRON_MICRO_BATCH_SIZE: Megatron micro-batch override; otherwise uses numeric BS or 1 when BS=auto."
	echo " BOS: 'true' prepends the BOS token, 'false' leaves it to the tokenizer; default 'auto' = true for models whose tokenizer never adds the BOS token they need (Gemma 4, scripts/lm_eval_harness/bos_default.py)."
	echo " TRUST_REMOTE_CODE: 'true' loads the tokenizer (hf/vllm: also the model) with trust_remote_code=True; hf, vllm and openai backends."
	echo " LOGS_ROOT: Where the evaluation wandb&harness logs go (default: <repo>/logs/lm_eval)."
	echo " TASKS: Required. Tasks to run with lm eval harness: a task list file (one name per line, # comments) or comma-separated names."
	echo " TABLE_METRICS: task/metric pairs for the W&B summary table: a file (one pair per line, # group headers) or space-separated pairs (default: TASKS)."
	echo " WANDB_ENTITY: WandB entity name for uploading results (default: apertus)."
	echo " WANDB_PROJECT: WandB project name for uploading results (default: swissai-evals-test)."
	echo " LM_EVAL_BACKEND: Backend to use for lm-eval (default: vllm). - options are: hf, vllm, sglang, megatron_lm, openai"
    echo " CKPT_ITER: Megatron checkpoint iteration (integer). Required when LM_EVAL_BACKEND=megatron_lm. CKPT_ITERATION is accepted as an alias."
    echo " MEGATRON_EXTRA_ARGS: Extra MCore CLI args for the megatron_lm backend, e.g. '--distributed-timeout-minutes 120' for long generation phases."
    echo " OpenAI-compatible API backend (LM_EVAL_BACKEND=openai; no model is loaded in the job):"
    echo " API_BASE_URL: Endpoint to evaluate against. Required. Accepts a bare host (http://host:8000), a /v1 root, or a full /v1/(chat/)completions URL."
    echo " API_CHAT_ENDPOINT: 'true' to use /v1/chat/completions (server-side chat template; generative tasks ONLY). Default: /v1/completions, which serves mixed suites."
    echo " API_MODEL_NAME: 'model' field sent in requests (default: the <model> positional argument)."
    echo " API_NUM_CONCURRENT: Concurrent requests (default: 8)."
    echo " API_REQUESTS_PER_MINUTE: Optional endpoint-wide request limit for the benchmarked model."
    echo " API_MAX_RETRIES: Retries per request (default: 3)."
    echo " API_REQUEST_TIMEOUT: Seconds to wait for one request before retrying it (default: 3600; lm-eval's own 300 cuts off long reasoning)."
    echo " JUDGE_REQUESTS_PER_MINUTE: Optional endpoint-wide request limit, applied separately to each judge model."
    echo " JUDGE_MODEL_PREFIX: Preferred host scope for judge model IDs (default: USER)."
    echo " LM_EVAL_RATE_LIMIT_STATE_DIR: Shared coordination directory for rate-limited Slurm workers (set by launcher)."
    echo " OPENAI_API_KEY: Bearer token for the endpoint (default: CSCS_SERVING_API)."
    echo " HARNESS_LIMIT: Optional argument to pass as --limit to the lm-evaluation-harness, to limit the number of samples per task (default: no limit)."
    echo " LM_EVAL_HARNESS_BRANCH: Branch/ref resolved once by the environment-preparation job (default: the commit in requirements/lm-eval-harness.txt)."
    echo " EVAL_ENV_MANIFEST: Prepared base environment and harness overlay (required; set by launcher)."
    echo " EVAL_PREBUILT_ENV: '1' when running in the prebuilt image (containers/Dockerfile.eval): nothing is installed; the launcher writes the manifest."
    echo " EVAL_RUN_CONFIG: Normalized result provenance file used for safe resume (required; set by launcher)."
    echo " EVAL_VERIFY_ENV_IMPORTS: 'true' to repeat the preparation job's deep Python import checks inside the evaluation job (default: false)."
    echo " EVAL_CHUNKS_FILE: Resumable array chunk manifest (set automatically by launcher)."
    echo " Thinking / reasoning metrics (hf, vllm, sglang and openai backends; megatron_lm is unsupported):"
    echo " ENABLE_THINKING: 'true'/'false' chat-template argument deciding whether the model reasons (default: unset, the template's own default)."
    echo " AUTODETECT_THINK_TOKENS: 'true' to read the reasoning open/close tokens from the chat template (default: false)."
    echo " THINK_END_TOKEN: Force the reasoning close token, e.g. '</think>'. A known close token arms the strip AND the metrics."
    echo " THINK_START_TOKEN: Force the reasoning open token, e.g. '<think>'. Needed for thinking_format_has_open."
    echo " TRACK_THINKING_METRICS: 'true'/'false' to force the thinking metrics on/off (default: on iff a close token is known)."
    echo " LOG_LENGTH_METRICS: 'true' to aggregate response_length_*/thinking_length_* (thinking_format_* is always aggregated)."
    echo " REASONING_EFFORT: chat-template argument reasoning_effort (e.g. low/medium/high, read by gpt-oss's template); hf, vllm, sglang and openai."
    echo " THINK_TEMPERATURE, THINK_TOP_P, THINK_TOP_K, THINK_MIN_P, THINK_REPETITION_PENALTY: sampling of thinking runs (defaults in configs/sampling_defaults.json: 0.6 / 0.95, the others unset; 'none' leaves one out)."
    echo " CHAT_FORMAT: 'apertus2' for the Apertus 2 native format (openai backend, harness model apertus2-completions; needs TOKENIZER and MAX_LENGTH). Default: template."
    echo " PREFILL_MODE: apertus2 answer prefills, 'after_think' (default) or 'empty_think'."
    echo " ANSWER_FRAME: apertus2: score the 'reply' (default) or the 'claim', the frame the Apertus 2 RL math reward grades."
	echo "For more information see the README: https://github.com/swiss-ai/evals?tab=readme-ov-file."
}
die() {
	echo "$*" >& 2
	exit 1
}

# Wakeup logs.
set -e
echo "START TIME: $(date)"
echo "Using nodes: $SLURM_JOB_NODELIST"

# Grab variables and arguments.
if (( $# != 2 )); then
	usage
	die "Invalid usage: Invalid argument count"
fi
MODEL=$1
NAME=$2
# CKPT_ITERATION is the launcher-side name (launch_evaluations.sh exports it; the
# runner forwards it as CKPT_ITER). Accept both so direct sbatch submissions that
# use the launcher's name don't silently evaluate the wrong ("latest") iteration.
CKPT_ITER=${CKPT_ITER:-${CKPT_ITERATION:-"latest"}}
BS=${BS:-"auto:20"}
SIZE=${SIZE:-1}
BOS=${BOS:-auto}
TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-false}
LOGS_ROOT=${LOGS_ROOT:-$PWD/logs/lm_eval}
TASKS=${TASKS:-}
TABLE_METRICS=${TABLE_METRICS:-$TASKS}
WANDB_ENTITY=${WANDB_ENTITY:-apertus}
WANDB_PROJECT=${WANDB_PROJECT:-swissai-evals-test}
LM_EVAL_BACKEND=${LM_EVAL_BACKEND:-vllm}
APPLY_CHAT_TEMPLATE=${APPLY_CHAT_TEMPLATE:-true}
# by-type: generative tasks with the chat template, log-likelihood ones without
# (two lm-eval passes, merged; see scripts/lm_eval_harness/task_output_types.py).
case "$APPLY_CHAT_TEMPLATE" in
    true|false|by-type) ;;
    *) echo "APPLY_CHAT_TEMPLATE must be true, false or by-type (got '$APPLY_CHAT_TEMPLATE')" >&2; exit 1 ;;
esac
HARNESS_LIMIT=${HARNESS_LIMIT:-""}
LM_EVAL_HARNESS_BRANCH=${LM_EVAL_HARNESS_BRANCH:-""}
EVAL_ENV_MANIFEST=${EVAL_ENV_MANIFEST:-""}
EVAL_CHUNKS_FILE=${EVAL_CHUNKS_FILE:-""}
EVAL_CHUNKED=${EVAL_CHUNKED:-false}
EVAL_VERIFY_ENV_IMPORTS=${EVAL_VERIFY_ENV_IMPORTS:-false}
EVAL_RUN_CONFIG=${EVAL_RUN_CONFIG:-""}

case "${EVAL_VERIFY_ENV_IMPORTS,,}" in
    true|1|yes) EVAL_VERIFY_ENV_IMPORTS=true ;;
    false|0|no|"") EVAL_VERIFY_ENV_IMPORTS=false ;;
    *) die "EVAL_VERIFY_ENV_IMPORTS must be true or false, got: $EVAL_VERIFY_ENV_IMPORTS" ;;
esac

if [[ -n "$EVAL_CHUNKS_FILE" ]]; then
    [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]] || die "EVAL_CHUNKS_FILE requires a Slurm array task"
    [[ -f "$EVAL_CHUNKS_FILE" ]] || die "Chunk file not found: $EVAL_CHUNKS_FILE"
    TASKS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$EVAL_CHUNKS_FILE")
    [[ -n "$TASKS" ]] || die "No task chunk at array index $SLURM_ARRAY_TASK_ID"
    echo "Array chunk $SLURM_ARRAY_TASK_ID: $TASKS"
fi
[[ -n "$TASKS" ]] || die "TASKS is not set: a task list file or comma-separated task names"

[[ -n "$EVAL_ENV_MANIFEST" ]] || die "EVAL_ENV_MANIFEST is required; launch through scripts/lm_eval_harness/launch_evaluations.sh"
[[ -f "$EVAL_RUN_CONFIG" ]] || die "EVAL_RUN_CONFIG is required and must be a readable file"

load_prepared_eval_env() {
    EVAL_ENV_CHECK_ERROR=""
    unset EVAL_ENV_KIND EVAL_BASE_ENV EVAL_HARNESS_OVERLAY EVAL_HARNESS_ARCHIVE \
        EVAL_RESOLVED_HARNESS_REPO EVAL_RESOLVED_HARNESS_COMMIT EVAL_RESOLVED_BASE_KEY
    if [[ ! -f "$EVAL_ENV_MANIFEST" ]]; then
        EVAL_ENV_CHECK_ERROR="manifest is missing: $EVAL_ENV_MANIFEST"
        return 1
    fi
    # The manifest is generated by scripts/lm_eval_harness/build_eval_env.sh and contains only
    # shell-escaped paths plus the resolved repository and commit.
    if ! source "$EVAL_ENV_MANIFEST"; then
        EVAL_ENV_CHECK_ERROR="manifest could not be sourced: $EVAL_ENV_MANIFEST"
        return 1
    fi
    if [[ "${EVAL_ENV_KIND:-}" == "prebuilt" ]]; then
        # Written by the launcher for EVAL_PREBUILT_ENV=1: the paths exist only
        # inside the container, which checks them itself (LOAD_ENV_CMD below).
        [[ -n "${EVAL_HARNESS_OVERLAY:-}" ]] \
            || { EVAL_ENV_CHECK_ERROR="manifest has no EVAL_HARNESS_OVERLAY"; return 1; }
        [[ -n "${EVAL_RESOLVED_HARNESS_REPO:-}" ]] \
            || { EVAL_ENV_CHECK_ERROR="manifest has no EVAL_RESOLVED_HARNESS_REPO"; return 1; }
        [[ "${EVAL_RESOLVED_HARNESS_COMMIT:-}" =~ ^[0-9a-f]{40}$ ]] \
            || { EVAL_ENV_CHECK_ERROR="manifest has no EVAL_RESOLVED_HARNESS_COMMIT"; return 1; }
        return 0
    fi
    # Do not test EVAL_BASE_ENV/bin/python with -x here. This shell runs outside
    # the container, while venv's python may be an absolute symlink to a path
    # that exists only inside it (for example /usr/local/bin/python). The
    # in-container preflight below performs the executable check.
    [[ -n "${EVAL_BASE_ENV:-}" ]] \
        || { EVAL_ENV_CHECK_ERROR="manifest has no EVAL_BASE_ENV"; return 1; }
    [[ -n "${EVAL_HARNESS_OVERLAY:-}" ]] \
        || { EVAL_ENV_CHECK_ERROR="manifest has no EVAL_HARNESS_OVERLAY"; return 1; }
    [[ -n "${EVAL_HARNESS_ARCHIVE:-}" ]] \
        || { EVAL_ENV_CHECK_ERROR="manifest has no EVAL_HARNESS_ARCHIVE"; return 1; }
    [[ -n "${EVAL_RESOLVED_HARNESS_REPO:-}" ]] \
        || { EVAL_ENV_CHECK_ERROR="manifest has no EVAL_RESOLVED_HARNESS_REPO"; return 1; }
    [[ -n "${EVAL_RESOLVED_HARNESS_COMMIT:-}" ]] \
        || { EVAL_ENV_CHECK_ERROR="manifest has no EVAL_RESOLVED_HARNESS_COMMIT"; return 1; }
    [[ -d "$EVAL_BASE_ENV" ]] \
        || { EVAL_ENV_CHECK_ERROR="base environment directory is missing: $EVAL_BASE_ENV"; return 1; }
    [[ -f "$EVAL_BASE_ENV/.complete" ]] \
        || { EVAL_ENV_CHECK_ERROR="base completion marker is missing: $EVAL_BASE_ENV/.complete"; return 1; }
    [[ -d "$EVAL_HARNESS_OVERLAY" ]] \
        || { EVAL_ENV_CHECK_ERROR="harness overlay directory is missing: $EVAL_HARNESS_OVERLAY"; return 1; }
    [[ -f "$EVAL_HARNESS_OVERLAY/.complete" ]] \
        || { EVAL_ENV_CHECK_ERROR="harness completion marker is missing: $EVAL_HARNESS_OVERLAY/.complete"; return 1; }
    [[ -f "$EVAL_HARNESS_ARCHIVE" ]] \
        || { EVAL_ENV_CHECK_ERROR="harness archive is missing: $EVAL_HARNESS_ARCHIVE"; return 1; }
}

if ! load_prepared_eval_env; then
    # A prebuilt environment is never repaired by installing: that is the point of it.
    [[ "${EVAL_ENV_KIND:-}" != "prebuilt" ]] \
        || die "Prebuilt evaluation environment manifest is invalid: $EVAL_ENV_CHECK_ERROR"
    echo "Prepared evaluation environment is missing or incomplete ($EVAL_ENV_CHECK_ERROR); rebuilding it now."
    : "${EVAL_CONTAINER_CONFIG:?EVAL_CONTAINER_CONFIG is required for environment repair}"
    : "${EVAL_REPO_ROOT:?EVAL_REPO_ROOT is required for environment repair}"
    : "${EVAL_HARNESS_REPO:?EVAL_HARNESS_REPO is required for environment repair}"
    # If the manifest was readable, keep this run pinned to its already-resolved
    # harness commit. Otherwise two simultaneous repairs of a moving branch
    # could observe different commits.
    if [[ "${EVAL_RESOLVED_HARNESS_COMMIT:-}" =~ ^[0-9a-fA-F]{40}$ ]]; then
        export EVAL_HARNESS_REF="$EVAL_RESOLVED_HARNESS_COMMIT"
        echo "Repairing the environment at pinned harness commit $EVAL_HARNESS_REF"
    fi
    srun -n 1 --mpi=pmix -ul --environment="$EVAL_CONTAINER_CONFIG" \
        --export=ALL bash "$EVAL_REPO_ROOT/scripts/lm_eval_harness/build_eval_env.sh"
fi
if ! load_prepared_eval_env; then
    die "Evaluation environment repair did not produce a complete environment: $EVAL_ENV_CHECK_ERROR"
fi
# If a moving branch has advanced since preparation, a last-resort repair must
# still recreate this run's exact environment rather than silently changing it.
export EVAL_HARNESS_REF="$EVAL_RESOLVED_HARNESS_COMMIT"

# OpenAI-compatible API backend (LM_EVAL_BACKEND=openai).
API_BASE_URL=${API_BASE_URL:-""}
API_MODEL_NAME=${API_MODEL_NAME:-""}
API_NUM_CONCURRENT=${API_NUM_CONCURRENT:-8}
API_REQUESTS_PER_MINUTE=${API_REQUESTS_PER_MINUTE:-""}
API_MAX_RETRIES=${API_MAX_RETRIES:-3}
# Requests are not streamed, so nothing comes back until the whole generation is done:
# lm-eval's default 300s abandons and retries long reasoning (32k tokens on a busy
# endpoint takes ~20-30 min). Only a ceiling -- a request returns as soon as it is done.
API_REQUEST_TIMEOUT=${API_REQUEST_TIMEOUT:-3600}
export JUDGE_REQUESTS_PER_MINUTE=${JUDGE_REQUESTS_PER_MINUTE:-""}
export JUDGE_MODEL_PREFIX=${JUDGE_MODEL_PREFIX:-${USER:-}}

# shellcheck source=scripts/common/secrets.sh
source scripts/common/secrets.sh
export HF_TOKEN="${HF_TOKEN:-}" WANDB_API_KEY="${WANDB_API_KEY:-}" CSCS_SERVING_API="${CSCS_SERVING_API:-}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-$CSCS_SERVING_API}"

warn_if_empty() {
  local var="$1"
  local msg="$2"

  if [[ -z "${!var:-}" ]]; then
    echo "WARNING: $var is not set. $msg" >&2
  fi
}

warn_if_empty HF_TOKEN \
  "This may cause Hugging Face rate-limit issues or prevent access to gated models/datasets."

warn_if_empty WANDB_API_KEY \
  "Weights & Biases logging is disabled. Results will NOT be uploaded."

warn_if_empty CSCS_SERVING_API \
  "Optional key missing. LLM-as-a-judge benchmarks via CSCS serving API will fail."

# Optional eval arguments. An unset MAX_LENGTH leaves the backend/model default intact.
MAX_LENGTH=${MAX_LENGTH:-""}
if [[ -n "$MAX_LENGTH" && ! "$MAX_LENGTH" =~ ^[1-9][0-9]*$ ]]; then
    die "MAX_LENGTH must be a positive integer when set (got '$MAX_LENGTH')."
fi
# Capture explicitness before defaulting: thinking raises the default, but a caller value wins.
if [[ -n "${MAX_NEW_TOKENS:+x}" ]]; then MAX_NEW_TOKENS_EXPLICIT=1; else MAX_NEW_TOKENS_EXPLICIT=0; fi
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-2048}
NUM_FEWSHOT=${NUM_FEWSHOT:-""}

# --- Thinking / reasoning metrics ---
# Capture explicitness before defaulting: hf, vllm and sglang forward enable_thinking only when
# set (unset lets the template default apply). ':+' treats an exported-but-empty value as unset.
if [[ -n "${ENABLE_THINKING:+x}" ]]; then ENABLE_THINKING_EXPLICIT=1; else ENABLE_THINKING_EXPLICIT=0; fi
ENABLE_THINKING=${ENABLE_THINKING:-false}
AUTODETECT_THINK_TOKENS=${AUTODETECT_THINK_TOKENS:-false}
THINK_END_TOKEN=${THINK_END_TOKEN:-""}
THINK_START_TOKEN=${THINK_START_TOKEN:-""}
TRACK_THINKING_METRICS=${TRACK_THINKING_METRICS:-""}   # "" | true | false
LOG_LENGTH_METRICS=${LOG_LENGTH_METRICS:-false}
REASONING_EFFORT=${REASONING_EFFORT:-""}

# Validate booleans (don't coerce): a typo'd 'ture' read as false would waste a GPU job.
# Assign directly so a bad value aborts under set -e.
_norm_bool() {  # <name> <value> -> echoes True/False, dies otherwise
	local name="$1" val="$2"
	val="${val#"${val%%[![:space:]]*}"}"   # strip leading whitespace
	val="${val%"${val##*[![:space:]]}"}"   # strip trailing whitespace
	case "$val" in
		true|True|TRUE|1|yes)   echo "True" ;;
		false|False|FALSE|0|no) echo "False" ;;
		*) die "$name must be true or false (got '$2')." ;;
	esac
}
ENABLE_THINKING=$(_norm_bool ENABLE_THINKING "$ENABLE_THINKING")
AUTODETECT_THINK_TOKENS=$(_norm_bool AUTODETECT_THINK_TOKENS "$AUTODETECT_THINK_TOKENS")
LOG_LENGTH_METRICS=$(_norm_bool LOG_LENGTH_METRICS "$LOG_LENGTH_METRICS")
[[ -z "$TRACK_THINKING_METRICS" ]] || TRACK_THINKING_METRICS=$(_norm_bool TRACK_THINKING_METRICS "$TRACK_THINKING_METRICS")

# CHAT_FORMAT=apertus2: the Apertus 2 native format, rendered and parsed client-side by
# apertus2-completions; a thinking run (effort, budget and sampling below).
CHAT_FORMAT=${CHAT_FORMAT:-template}
case "$CHAT_FORMAT" in
    template) ;;
    apertus2)
        PREFILL_MODE=${PREFILL_MODE:-after_think}
        ANSWER_FRAME=${ANSWER_FRAME:-reply}
        [[ -n "${TOKENIZER:-}" ]] || die "CHAT_FORMAT=apertus2 needs TOKENIZER, the checkpoint's tokenizer."
        [[ "$BOS" != "true" ]] || die "CHAT_FORMAT=apertus2 renders the BOS token itself: unset BOS."
        [[ "$LM_EVAL_BACKEND" == "openai" && "${API_CHAT_ENDPOINT:-false}" != "true" && $APPLY_CHAT_TEMPLATE = true ]] \
            || die "CHAT_FORMAT=apertus2 renders every task as chat over /v1/completions (LM_EVAL_BACKEND=openai, API_CHAT_ENDPOINT=false, APPLY_CHAT_TEMPLATE=true)."
        [[ -n "$MAX_LENGTH" ]] || die "CHAT_FORMAT=apertus2 needs MAX_LENGTH, the server's --max-model-len."
        [[ "$PREFILL_MODE" == "after_think" || "$PREFILL_MODE" == "empty_think" ]] \
            || die "PREFILL_MODE must be after_think or empty_think (got '$PREFILL_MODE')."
        [[ "$ANSWER_FRAME" == "reply" || "$ANSWER_FRAME" == "claim" ]] \
            || die "ANSWER_FRAME must be reply or claim (got '$ANSWER_FRAME')."
        [[ $ENABLE_THINKING_EXPLICIT == 0 && -z "$THINK_END_TOKEN$THINK_START_TOKEN$TRACK_THINKING_METRICS" \
           && "$AUTODETECT_THINK_TOKENS" == "False" ]] \
            || die "CHAT_FORMAT=apertus2 always reasons and separates the reasoning itself: unset ENABLE_THINKING, THINK_END_TOKEN, THINK_START_TOKEN, AUTODETECT_THINK_TOKENS and TRACK_THINKING_METRICS."
        REASONING_EFFORT=${REASONING_EFFORT:-medium}
        ;;
    *) die "CHAT_FORMAT must be template or apertus2 (got '$CHAT_FORMAT')." ;;
esac

# Thinking emits a trace before the answer; raise the budget unless the caller set it. A model
# given a reasoning effort (gpt-oss) reasons at every level, so it gets the same budget.
# 32768 is the largest task-local budget (AIME), so the override below lowers no task.
if [[ "$ENABLE_THINKING" == "True" || -n "$REASONING_EFFORT" ]] && (( ! MAX_NEW_TOKENS_EXPLICIT )); then
    MAX_NEW_TOKENS=32768
    # On the openai backend every generation request is clamped to the window minus its prompt
    # (clamp_gen_toks; apertus2 clamps itself), so the budget is the whole window: a model served
    # with more than 32768 is not cut there. Other backends never clamp, and a budget equal to the
    # window would leave no room for the prompt.
    if [[ "$LM_EVAL_BACKEND" == "openai" && -n "$MAX_LENGTH" ]]; then
        MAX_NEW_TOKENS=$MAX_LENGTH
    fi
    echo "ENABLE_THINKING=True or REASONING_EFFORT set: raising default MAX_NEW_TOKENS to $MAX_NEW_TOKENS"
fi

# lm_eval splits --model_args on commas, so a comma in a token would inject an extra key.
_reject_comma() {
	[[ "$2" != *,* ]] || die "$1 must not contain a comma (got '$2'): it would inject an extra model_args key."
}
_reject_comma THINK_END_TOKEN "$THINK_END_TOKEN"
_reject_comma THINK_START_TOKEN "$THINK_START_TOKEN"
_reject_comma API_BASE_URL "$API_BASE_URL"
_reject_comma API_MODEL_NAME "$API_MODEL_NAME"

# Reasoning model_args shared by hf, vllm and sglang. Only non-defaults are emitted (an unset flag
# keeps the harness default).
THINK_ARGS=""
[[ -n "$THINK_END_TOKEN" ]] && THINK_ARGS="${THINK_ARGS},think_end_token=${THINK_END_TOKEN}"
[[ -n "$THINK_START_TOKEN" ]] && THINK_ARGS="${THINK_ARGS},think_start_token=${THINK_START_TOKEN}"
[[ "$AUTODETECT_THINK_TOKENS" == "True" ]] && THINK_ARGS="${THINK_ARGS},autodetect_think_tokens=True"
[[ -n "$TRACK_THINKING_METRICS" ]] && THINK_ARGS="${THINK_ARGS},track_thinking_metrics=${TRACK_THINKING_METRICS}"

# Extra chat-template arguments (hf, vllm and sglang), as a second --model_args token: the harness
# refuses a first token containing '{' (it must then be all JSON) but splits each further token
# with shlex (POSIX, dropping unescaped quotes) and reads its value with ast.literal_eval, so the
# quotes are escaped. Needs the `--model_args 'a' 'b'` form: argparse gives `--model_args='a'`
# exactly one value.
CHAT_TEMPLATE_ARGS=""
if [[ -n "$REASONING_EFFORT" ]]; then
    [[ "$REASONING_EFFORT" =~ ^[A-Za-z0-9_-]+$ ]] \
        || die "REASONING_EFFORT must be a level like low, medium or high (got '$REASONING_EFFORT')."
    [[ "$LM_EVAL_BACKEND" == "vllm" || "$LM_EVAL_BACKEND" == "hf" || "$LM_EVAL_BACKEND" == "sglang" \
       || "$LM_EVAL_BACKEND" == "openai" ]] \
        || die "REASONING_EFFORT is only supported with the hf, vllm, sglang and openai backends (got $LM_EVAL_BACKEND)."
    CHAT_TEMPLATE_ARGS=" 'chat_template_args={\\\"reasoning_effort\\\":\\\"${REASONING_EFFORT}\\\"}'"
fi

if [ -f "$TASKS" ]; then
    echo "Reading task list from file: $TASKS"
    # Filter out comments and blank lines, then join with commas
    TASKS=$(grep -v '^\s*#' "$TASKS" | grep -v '^\s*$' | paste -sd, -)
fi

if [ -f "$TABLE_METRICS" ]; then
	echo "Reading table metrics from file: $TABLE_METRICS"
	TABLE_METRICS=$(grep -v '^\s*#' "$TABLE_METRICS" | grep -v '^\s*$' | paste -sd' ' -)
fi

# Redirect all caches to SCRATCH to avoid filling up HOME: HF_HOME and HF_DATASETS_CACHE come from
# scripts/common/cache_dirs.sh, shared with the Inspect and aggregation jobs.
# shellcheck source=scripts/common/cache_dirs.sh
source scripts/common/cache_dirs.sh
CACHE_ROOT="$EVAL_CACHE_ROOT"
export NLTK_DATA="$CACHE_ROOT/nltk_data"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export TIKTOKEN_CACHE_DIR="$CACHE_ROOT/tiktoken"
export PYTHONUSERBASE="$CACHE_ROOT/python_userbase"
export MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
export SPACY_DATA="$CACHE_ROOT/spacy"
export XDG_CACHE_HOME="$CACHE_ROOT"
mkdir -p "$HF_DATASETS_CACHE" "$NLTK_DATA" "$TRITON_CACHE_DIR" "$TIKTOKEN_CACHE_DIR" "$PYTHONUSERBASE" "$MPLCONFIGDIR" "$SPACY_DATA"

GPUS_PER_NODE=4

# Print configuration.
echo "Configuration set:"
# Values go in printf's arguments, not the format string: a '%' would be read as a conversion.
printf '%s\n' "MODEL=$MODEL" "NAME=$NAME" "TOKENIZER=$TOKENIZER" "BS=$BS" "REVISION=$REVISION" \
	"SIZE=$SIZE" "HARNESS_LIMIT=$HARNESS_LIMIT" "LM_EVAL_HARNESS_BRANCH=$LM_EVAL_HARNESS_BRANCH" \
	"BOS=$BOS" "BOS_BY_CLIENT=${BOS_BY_CLIENT:-auto}" "TRUST_REMOTE_CODE=$TRUST_REMOTE_CODE" "TASKS=$TASKS" "MAX_LENGTH=$MAX_LENGTH" "WANDB_ENTITY=$WANDB_ENTITY" \
	"WANDB_PROJECT=$WANDB_PROJECT" "LM_EVAL_BACKEND=$LM_EVAL_BACKEND" "HF_HOME=$HF_HOME" \
	"API_CHAT_ENDPOINT=${API_CHAT_ENDPOINT:-false}" "CHAT_FORMAT=$CHAT_FORMAT" ""
printf '%s\n' "ENABLE_THINKING=$ENABLE_THINKING (explicit=$ENABLE_THINKING_EXPLICIT)" \
	"AUTODETECT_THINK_TOKENS=$AUTODETECT_THINK_TOKENS" "THINK_START_TOKEN=$THINK_START_TOKEN" \
	"THINK_END_TOKEN=$THINK_END_TOKEN" "TRACK_THINKING_METRICS=$TRACK_THINKING_METRICS" \
	"LOG_LENGTH_METRICS=$LOG_LENGTH_METRICS" "REASONING_EFFORT=$REASONING_EFFORT" ""

# Generic envs.
export MASTER_ADDR=$(hostname)
export MASTER_PORT=25678

export WORLD_SIZE=$GPUS_PER_NODE

# export HF_ALLOW_CODE_EVAL=1

echo "Huggingface checkpoint detected!"
if [ ! -z ${REVISION+x} ]; then
    echo "Using revision=$REVISION"
    MAYBE_REVISION=",revision=$REVISION"
    MAYBE_DOWNLOAD_REVISION="--revision=$REVISION"
fi
if [ -z ${TOKENIZER+x} ]; then
    # Catalog ids from an inference gateway are prefixed
    # (<catalog-namespace>/<org>/<repo>, e.g.
    # CSCS-Inference/swiss-ai/Apertus-v1.5-70B) -- not a valid Hugging Face
    # repo id (org/repo, exactly one slash), so AutoTokenizer rejects them.
    # Strip the catalog prefix to recover the real tokenizer repo; a plain
    # org/repo model id (one slash) is left untouched. Local filesystem paths
    # (always absolute here) also have multiple slashes but aren't catalog ids --
    # stripping up to the first one would mangle them (dropping the leading "/"),
    # so leave those alone regardless of slash count.
    if [[ "$MODEL" != /* ]] && [ "$(grep -o '/' <<< "$MODEL" | wc -l)" -gt 1 ]; then
        TOKENIZER="${MODEL#*/}"
        echo "TOKENIZER not set, using TOKENIZER=$TOKENIZER (catalog prefix stripped from MODEL=$MODEL)"
    else
        TOKENIZER=$MODEL
        echo "TOKENIZER not set, using TOKENIZER=$MODEL"
    fi
fi
# BOS=auto is resolved for each lm-eval command (resolve_pass_bos, before make_cmd): the rule depends on whether the
# chat template is applied, and by-type decides that per kind of task.
BOS_REQUESTED=$BOS
# BOS_BY_CLIENT: unset/auto = on for commands with a chat template on the openai backend on /v1/completions
# (--no-bos-by-client turns it off); true = --bos-by-client, refused where it cannot apply.
case "${BOS_BY_CLIENT:-auto}" in
    auto|true|false) ;;
    *) echo "BOS_BY_CLIENT must be auto, true or false (got '$BOS_BY_CLIENT')" >&2; exit 1 ;;
esac


# Preserve the historically compatible TP=4/DP=1 default. For an unambiguous
# sub-30B model name, prefer four independent replicas for throughput. Explicit
# VLLM_TP_SIZE/VLLM_DP_SIZE values always win; either side may be omitted and is
# derived from the four allocated GPUs.
MP=$GPUS_PER_NODE
DP=1
DETECTED_MODEL_SIZE_B=""
if [[ "$LM_EVAL_BACKEND" == "vllm" ]]; then
    VLLM_TP_SIZE=${VLLM_TP_SIZE:-""}
    VLLM_DP_SIZE=${VLLM_DP_SIZE:-""}
    VLLM_AUTO_PARALLELISM=${VLLM_AUTO_PARALLELISM:-true}
    VLLM_AUTO_PARALLELISM=$(_norm_bool VLLM_AUTO_PARALLELISM "$VLLM_AUTO_PARALLELISM")

    if [[ -n "$VLLM_TP_SIZE" || -n "$VLLM_DP_SIZE" ]]; then
        [[ -z "$VLLM_TP_SIZE" || "$VLLM_TP_SIZE" =~ ^[1-9][0-9]*$ ]] \
            || die "VLLM_TP_SIZE must be a positive integer (got '$VLLM_TP_SIZE')."
        [[ -z "$VLLM_DP_SIZE" || "$VLLM_DP_SIZE" =~ ^[1-9][0-9]*$ ]] \
            || die "VLLM_DP_SIZE must be a positive integer (got '$VLLM_DP_SIZE')."
        if [[ -z "$VLLM_TP_SIZE" ]]; then
            (( GPUS_PER_NODE % VLLM_DP_SIZE == 0 )) \
                || die "VLLM_DP_SIZE=$VLLM_DP_SIZE does not divide $GPUS_PER_NODE GPUs."
            VLLM_TP_SIZE=$(( GPUS_PER_NODE / VLLM_DP_SIZE ))
        elif [[ -z "$VLLM_DP_SIZE" ]]; then
            (( GPUS_PER_NODE % VLLM_TP_SIZE == 0 )) \
                || die "VLLM_TP_SIZE=$VLLM_TP_SIZE does not divide $GPUS_PER_NODE GPUs."
            VLLM_DP_SIZE=$(( GPUS_PER_NODE / VLLM_TP_SIZE ))
        fi
        (( VLLM_TP_SIZE * VLLM_DP_SIZE == GPUS_PER_NODE )) \
            || die "VLLM_TP_SIZE * VLLM_DP_SIZE must equal $GPUS_PER_NODE GPUs."
        MP=$VLLM_TP_SIZE
        DP=$VLLM_DP_SIZE
        echo "Using explicit vLLM topology: TP=$MP DP=$DP"
    elif [[ "$VLLM_AUTO_PARALLELISM" == "True" ]]; then
        DETECTED_MODEL_SIZE_B=$(python3 -m scripts.lm_eval_harness.infer_model_size "$MODEL" 2>/dev/null || true)
        if [[ -n "$DETECTED_MODEL_SIZE_B" ]] \
            && awk -v size="$DETECTED_MODEL_SIZE_B" 'BEGIN { exit !(size < 30) }'; then
            MP=1
            DP=$GPUS_PER_NODE
            echo "Detected ${DETECTED_MODEL_SIZE_B}B model from path; using faster vLLM topology TP=$MP DP=$DP"
        else
            echo "No unambiguous <30B model size detected; using compatible vLLM topology TP=$MP DP=$DP"
        fi
    else
        echo "vLLM topology auto-detection disabled; using TP=$MP DP=$DP"
    fi
else
    echo "Using backend topology TP=$MP DP=$DP"
fi

# Prepare logs root.
RUN_ROOT=$LOGS_ROOT/$WANDB_ENTITY/$WANDB_PROJECT/$NAME
HARNESS_DIR=$RUN_ROOT/harness
export WANDB_DIR=$RUN_ROOT
mkdir -p $HARNESS_DIR

# ltb_v1 reads its own judge variables. The judge key and endpoint a run is submitted with (JUDGE_API_KEY,
# JUDGE_API_BASE) become its, and its judge logs go in the run's harness directory.
[[ -n "${JUDGE_API_KEY:-}" ]] && export LTB_JUDGE_API_KEY="${LTB_JUDGE_API_KEY:-$JUDGE_API_KEY}"
[[ -n "${JUDGE_API_BASE:-}" ]] && export LTB_JUDGE_BASE_URL="${LTB_JUDGE_BASE_URL:-$JUDGE_API_BASE}"
export LTB_OUTPUT_DIR="${LTB_OUTPUT_DIR:-$HARNESS_DIR/ltb}"

# export HF_HUB_OFFLINE=1
export HF_ALLOW_CODE_EVAL=1
# export PERSPECTIVE_API_KEY="" # Uncomment if you want to use perspective API, needed for realtoxicityprompts task

# Finally, run the actual evaluations.
HF_CHECKPOINT_PATH=$MODEL
COMMON_MODEL_ARGS="dtype=bfloat16"

# Add vLLM specific arguments.
export OMP_NUM_THREADS=$(( 8 * $GPUS_PER_NODE ))
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_DISABLE_COMPILE_CACHE=1
export VLLM_USE_FLASHINFER_SAMPLER=0

#export VLLM_TORCH_COMPILE=0
#export NCCL_P2P_DISABLE=1

# export NCCL_IB_DISABLE=1
# export NCCL_NET="Socket"
# export NCCL_DEBUG=WARN
# Keep headroom for node-to-node variation while exposing more KV-cache space.
VLLM_MEMORY_FRACTION=${VLLM_MEMORY_FRACTION:-0.8}
awk -v fraction="$VLLM_MEMORY_FRACTION" \
    'BEGIN { exit !(fraction > 0 && fraction <= 1) }' \
    || die "VLLM_MEMORY_FRACTION must be in (0, 1] (got '$VLLM_MEMORY_FRACTION')."
# export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# export VLLM_DISABLE_CUSTOM_ALL_REDUCE=1

# The harness only implements the reasoning producers for hf/vllm/sglang; fail loudly otherwise.
if [[ $LM_EVAL_BACKEND == "megatron_lm" ]]; then
    if [[ -n "$THINK_ARGS" ]] || (( ENABLE_THINKING_EXPLICIT )) || [[ "$LOG_LENGTH_METRICS" == "True" ]]; then
        die "Thinking/reasoning metrics are unsupported with LM_EVAL_BACKEND=$LM_EVAL_BACKEND."
    fi
fi

THINKING_DEFAULT_MODEL_ARG=""
if [[ "$ENABLE_THINKING" == "True" || -n "$REASONING_EFFORT" ]]; then
    # Backend default for any request without a max_gen_toks; the --gen_kwargs
    # override below is what replaces the task-local budgets.
    THINKING_DEFAULT_MODEL_ARG=",max_gen_toks=$MAX_NEW_TOKENS"
fi

if [[ $LM_EVAL_BACKEND == "vllm" ]]; then
    COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,pretrained=$HF_CHECKPOINT_PATH,tokenizer=$TOKENIZER$MAYBE_REVISION,language_model_only=True,data_parallel_size=$DP,tensor_parallel_size=$MP,gpu_memory_utilization=$VLLM_MEMORY_FRACTION${THINK_ARGS}${THINKING_DEFAULT_MODEL_ARG},disable_flashinfer_allreduce_fusion=True"
    # Forward enable_thinking only when explicitly set; unset lets the template default apply.
    (( ENABLE_THINKING_EXPLICIT )) && COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,enable_thinking=${ENABLE_THINKING}"
elif [[ $LM_EVAL_BACKEND == "sglang" ]]; then
    COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,pretrained=$HF_CHECKPOINT_PATH,tokenizer_path=$TOKENIZER$MAYBE_REVISION,dp_size=$DP,tp_size=$MP,mem_fraction_static=$VLLM_MEMORY_FRACTION,dtype=auto${THINK_ARGS}${THINKING_DEFAULT_MODEL_ARG}"
    (( ENABLE_THINKING_EXPLICIT )) && COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,enable_thinking=${ENABLE_THINKING}"
elif [[ $LM_EVAL_BACKEND == "megatron_lm" ]]; then
    MEGATRON_MICRO_BATCH_SIZE=${MEGATRON_MICRO_BATCH_SIZE:-""}
    if [[ -z "$MEGATRON_MICRO_BATCH_SIZE" ]]; then
        if [[ "$BS" =~ ^[1-9][0-9]*$ ]]; then
            MEGATRON_MICRO_BATCH_SIZE=$BS
        else
            MEGATRON_MICRO_BATCH_SIZE=1
            echo "Megatron does not support BS=$BS auto-detection; using micro_batch_size=1 (override with MEGATRON_MICRO_BATCH_SIZE or numeric BS)."
        fi
    fi
    [[ "$MEGATRON_MICRO_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] \
        || die "MEGATRON_MICRO_BATCH_SIZE must be a positive integer (got '$MEGATRON_MICRO_BATCH_SIZE')."
    BS=$MEGATRON_MICRO_BATCH_SIZE
    COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,load=$MODEL,tokenizer_type=HuggingFaceTokenizer,tokenizer_model=$TOKENIZER$MAYBE_REVISION,devices=4,micro_batch_size=$MEGATRON_MICRO_BATCH_SIZE${THINKING_DEFAULT_MODEL_ARG}"
    echo "Megatron effective batch size: $BS"
    # Optional extra MCore CLI args, forwarded via the backend's extra_args passthrough.
    # E.g. MEGATRON_EXTRA_ARGS="--distributed-timeout-minutes 120": the backend runs DP
    # over the 4 devices and the shards finish generation at different times; on long
    # runs the default 10-min NCCL timeout kills the job at the end-of-phase sync. The
    # value must not contain a comma (model_args is comma-separated); spaces are fine.
    [[ -n "${MEGATRON_EXTRA_ARGS:-}" ]] && COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,extra_args=$MEGATRON_EXTRA_ARGS"
    if [[ "$CKPT_ITER" =~ ^[0-9]+$ ]]; then
        COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,ckpt_step=$CKPT_ITER"
    elif [[ "$CKPT_ITER" == "latest" ]]; then
        echo "CKPT_ITER=latest: omitting ckpt_step from Megatron model args."
    else
        die "CKPT_ITER must be an integer or 'latest' when LM_EVAL_BACKEND=megatron_lm (got '$CKPT_ITER')."
    fi
elif [[ $LM_EVAL_BACKEND == "hf" ]]; then
    COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,pretrained=$HF_CHECKPOINT_PATH,tokenizer=$TOKENIZER$MAYBE_REVISION"
    # Forward enable_thinking only when explicitly set; unset lets the template default apply.
    (( ENABLE_THINKING_EXPLICIT )) && COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,enable_thinking=${ENABLE_THINKING}"
    COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS${THINK_ARGS}"
elif [[ $LM_EVAL_BACKEND == "openai" ]]; then
    [[ -n "$API_BASE_URL" ]] || die "API_BASE_URL must be set when LM_EVAL_BACKEND=openai (e.g. http://<host>:8000/v1)."
    API_MODEL_NAME=${API_MODEL_NAME:-$MODEL}
    # Always the completions endpoint: it serves BOTH generative and loglikelihood/MC
    # requests, so mixed suites work (chat/completions raises NotImplementedError on
    # loglikelihood). With the chat template on, the harness renders the model's template
    # client-side via the HF tokenizer. For purely generative suites the server-side
    # template path can be forced with API_CHAT_ENDPOINT=true.
    API_CHAT_ENDPOINT=${API_CHAT_ENDPOINT:-false}
    if [[ "$CHAT_FORMAT" == "apertus2" ]]; then
        API_LM_EVAL_MODEL="apertus2-completions"
        API_ENDPOINT_SUFFIX="completions"
    elif [[ "$API_CHAT_ENDPOINT" == "true" ]]; then
        [[ $APPLY_CHAT_TEMPLATE = true ]] || die "API_CHAT_ENDPOINT=true requires the chat template (chat/completions takes messages)."
        API_LM_EVAL_MODEL="local-chat-completions"
        API_ENDPOINT_SUFFIX="chat/completions"
    else
        API_LM_EVAL_MODEL="local-completions"
        API_ENDPOINT_SUFFIX="completions"
    fi
    # Accept a bare host, a /v1 root, or an already-full endpoint URL.
    if [[ "$API_BASE_URL" != */chat/completions && "$API_BASE_URL" != */completions ]]; then
        API_BASE_URL="${API_BASE_URL%/}"
        [[ "$API_BASE_URL" == */v1 ]] || API_BASE_URL="$API_BASE_URL/v1"
        API_BASE_URL="$API_BASE_URL/$API_ENDPOINT_SUFFIX"
    fi
    # Rebuilt from scratch: no model is loaded in-job, so dtype etc. do not apply.
    COMMON_MODEL_ARGS="model=$API_MODEL_NAME,base_url=$API_BASE_URL,num_concurrent=$API_NUM_CONCURRENT,max_retries=$API_MAX_RETRIES,timeout=$API_REQUEST_TIMEOUT"
    if [[ -n "$API_REQUESTS_PER_MINUTE" ]]; then
        COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,requests_per_minute=$API_REQUESTS_PER_MINUTE"
    fi
    if [[ $API_LM_EVAL_MODEL == "apertus2-completions" ]]; then
        # The model reads the effort itself (no chat template); the context goes in as
        # max_model_len (below).
        COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,tokenizer=$TOKENIZER,prefill=$PREFILL_MODE,reasoning_effort=$REASONING_EFFORT${THINKING_DEFAULT_MODEL_ARG}"
        # Only when asked: default runs keep their model arguments.
        [[ "${ANSWER_FRAME:-reply}" == "claim" ]] && COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,answer_frame=claim"
        CHAT_TEMPLATE_ARGS=""
    elif [[ $API_LM_EVAL_MODEL == "local-completions" ]]; then
        # tokenizer_backend/tokenizer is local bookkeeping only (max context length, decoding,
        # token counts) -- lm_eval still needs it for loglikelihood scoring. tokenized_requests
        # is the separate knob that controls what goes over the wire: with it left at the
        # default (True), lm_eval ships pre-tokenized integer IDs in the prompt field. The CSCS
        # gateway's /v1/completions only parses a plain string there, so it must be forced False
        # regardless of the tokenizer setting.
        COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,tokenizer_backend=huggingface,tokenizer=$TOKENIZER,tokenized_requests=False"
        # Rendered client-side with the HF tokenizer, so template arguments apply here; forward
        # enable_thinking only when set (unset keeps the template default).
        COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS${THINKING_DEFAULT_MODEL_ARG}${THINK_ARGS}"
        (( ENABLE_THINKING_EXPLICIT )) && COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,enable_thinking=${ENABLE_THINKING}"
    else
        # chat/completions leaves the template to the server: template arguments
        # (enable_thinking, reasoning_effort) travel with each request as chat_template_kwargs,
        # and the server's reasoning parser returns the reasoning in its own field, which the
        # harness puts back between the think tokens (when given) so it is stripped and measured.
        COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,tokenized_requests=False${THINKING_DEFAULT_MODEL_ARG}${THINK_ARGS}"
        (( ENABLE_THINKING_EXPLICIT )) && COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,enable_thinking=${ENABLE_THINKING}"
    fi
    # API models take an integer batch size; throughput comes from num_concurrent instead.
    if [[ "$BS" == auto* ]]; then
        BS=1
        echo "openai backend: batch size 'auto' unsupported, using BS=$BS (concurrency: API_NUM_CONCURRENT=$API_NUM_CONCURRENT)"
    fi
    echo "openai backend: $API_LM_EVAL_MODEL against $API_BASE_URL (model=$API_MODEL_NAME)"
    [[ -z "$API_REQUESTS_PER_MINUTE" ]] \
        || echo "openai backend rate limit: $API_REQUESTS_PER_MINUTE requests/minute"
else
    die "Unsupported LM_EVAL_BACKEND: $LM_EVAL_BACKEND"
fi

# Opt-in, for models whose tokenizer is custom code (e.g. Kimi-K2): every backend that
# loads a HF tokenizer here takes the same model_args key. sglang and megatron_lm have
# their own loaders and are refused rather than silently ignoring it.
if [[ "$TRUST_REMOTE_CODE" == "true" ]]; then
    case "$LM_EVAL_BACKEND" in
        hf|vllm|openai) COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,trust_remote_code=True" ;;
        *) die "TRUST_REMOTE_CODE is only supported with the hf, vllm and openai backends (got $LM_EVAL_BACKEND)." ;;
    esac
fi

HARNESS_EVAL_DIR=$HARNESS_DIR/eval_$(date +%Y%m%d_%H%M%S)_$SLURM_JOBID
mkdir -p "$HARNESS_EVAL_DIR"
# Keep the job's output from here on with the results (stdout and stderr stay separate streams
# for Slurm). Nothing in the results pipeline reads it: the readers glob results_*.json and samples_*.jsonl.
exec > >(tee -a "$HARNESS_EVAL_DIR/run.log") 2> >(tee -a "$HARNESS_EVAL_DIR/run.log" >&2)
cp "$EVAL_RUN_CONFIG" "$HARNESS_EVAL_DIR/.eval-run-config.json"

# Generation kwargs supplied through the CLI update every task's YAML. Thinking and
# reasoning-effort runs set max_gen_toks here: task budgets (e.g. mmlu_pro 2048,
# ifeval 1280) were sized for a direct answer, and the trace counts against them.
GEN_KWARGS=""
# Sampling comes from scripts/common/sampling.py: the defaults of configs/sampling_defaults.json,
# overridden one by one by THINK_TEMPERATURE, THINK_TOP_P, THINK_TOP_K, THINK_MIN_P and
# THINK_REPETITION_PENALTY ("none" leaves one out; the launcher sets them from --temperature etc.).
if [[ "$ENABLE_THINKING" == "True" || "$CHAT_FORMAT" == "apertus2" ]]; then
    SAMPLING_OUT=$(python3 -m scripts.common.sampling --framework lm_eval --env-prefix THINK_ --format shell) \
        || die "Invalid sampling settings: THINK_* or configs/sampling_defaults.json (see above)."
    eval "$SAMPLING_OUT"
    GEN_KWARGS="do_sample=true"
    [[ -z "$SAMPLING_TEMPERATURE"        ]] || GEN_KWARGS="${GEN_KWARGS},temperature=${SAMPLING_TEMPERATURE}"
    [[ -z "$SAMPLING_TOP_P"              ]] || GEN_KWARGS="${GEN_KWARGS},top_p=${SAMPLING_TOP_P}"
    [[ -z "$SAMPLING_TOP_K"              ]] || GEN_KWARGS="${GEN_KWARGS},top_k=${SAMPLING_TOP_K}"
    [[ -z "$SAMPLING_MIN_P"              ]] || GEN_KWARGS="${GEN_KWARGS},min_p=${SAMPLING_MIN_P}"
    [[ -z "$SAMPLING_REPETITION_PENALTY" ]] || GEN_KWARGS="${GEN_KWARGS},repetition_penalty=${SAMPLING_REPETITION_PENALTY}"
    echo "Thinking sampling: do_sample=true temperature=${SAMPLING_TEMPERATURE:-<unset>} top_p=${SAMPLING_TOP_P:-<unset>} top_k=${SAMPLING_TOP_K:-<unset>} min_p=${SAMPLING_MIN_P:-<unset>} repetition_penalty=${SAMPLING_REPETITION_PENALTY:-<unset>} max_gen_toks=$MAX_NEW_TOKENS"
elif [[ -n "${NOTHINK_TEMPERATURE:-}" ]]; then
    # Optional no-think sampling (inert unless NOTHINK_TEMPERATURE is set): greedy-vs-sampling ablation.
    # top_p defaults to 0.95 as before ("none" omits it); THINK_TOP_K/MIN_P/REPETITION_PENALTY apply too.
    SAMPLING_OUT=$(python3 -m scripts.common.sampling --framework lm_eval --no-default --env-prefix THINK_ \
        --temperature "$NOTHINK_TEMPERATURE" --top-p "${NOTHINK_TOP_P:-0.95}" --format shell) \
        || die "Invalid sampling settings: NOTHINK_* / THINK_* (see above)."
    eval "$SAMPLING_OUT"
    GEN_KWARGS="do_sample=true"
    [[ -z "$SAMPLING_TEMPERATURE"        ]] || GEN_KWARGS="${GEN_KWARGS},temperature=${SAMPLING_TEMPERATURE}"
    [[ -z "$SAMPLING_TOP_P"              ]] || GEN_KWARGS="${GEN_KWARGS},top_p=${SAMPLING_TOP_P}"
    [[ -z "$SAMPLING_TOP_K"              ]] || GEN_KWARGS="${GEN_KWARGS},top_k=${SAMPLING_TOP_K}"
    [[ -z "$SAMPLING_MIN_P"              ]] || GEN_KWARGS="${GEN_KWARGS},min_p=${SAMPLING_MIN_P}"
    [[ -z "$SAMPLING_REPETITION_PENALTY" ]] || GEN_KWARGS="${GEN_KWARGS},repetition_penalty=${SAMPLING_REPETITION_PENALTY}"
    echo "No-think sampling: do_sample=true temperature=${SAMPLING_TEMPERATURE:-<unset>} top_p=${SAMPLING_TOP_P:-<unset>} top_k=${SAMPLING_TOP_K:-<unset>} min_p=${SAMPLING_MIN_P:-<unset>} repetition_penalty=${SAMPLING_REPETITION_PENALTY:-<unset>}"
fi

if [[ "$ENABLE_THINKING" == "True" || -n "$REASONING_EFFORT" ]]; then
    GEN_KWARGS="${GEN_KWARGS:+$GEN_KWARGS,}max_gen_toks=${MAX_NEW_TOKENS}"
    echo "Thinking/reasoning-effort run: max_gen_toks=$MAX_NEW_TOKENS for every task (replaces task-local budgets)"
fi

MAX_BATCH_SIZE=${MAX_BATCH_SIZE:-""}

# --tasks, --output_path and the chat-template flags are per lm-eval pass: see make_cmd.
COMMON_EVAL_ARGS=(
	--trust_remote_code
	--batch_size $BS
	--log_samples
	--write_out
	--confirm_run_unsafe_code
	--cache_requests true # was disabled until recently, but we can enable it because the upstream file length problem was patched
)

if [[ -n "$GEN_KWARGS" ]]; then
    COMMON_EVAL_ARGS+=(--gen_kwargs "$GEN_KWARGS")
fi

if [[ -n "$MAX_BATCH_SIZE" ]]; then
    COMMON_EVAL_ARGS+=(--max_batch_size "$MAX_BATCH_SIZE")
fi

if [[ -n "${HARNESS_LIMIT}" ]]; then
    COMMON_EVAL_ARGS+=(--limit $HARNESS_LIMIT)
fi

if [[ -n "${NUM_FEWSHOT}" ]]; then
	COMMON_EVAL_ARGS+=(--num_fewshot $NUM_FEWSHOT)
fi

# Aggregates response_length_*/thinking_length_* into results.json and W&B (thinking_format_*
# is aggregated whenever tracking is on, flag or not).
if [[ "$LOG_LENGTH_METRICS" == "True" ]]; then
	COMMON_EVAL_ARGS+=(--log_length_metrics)
fi

# Detect long context length only when 'ruler' is among tasks. RULER needs a
# little engine headroom beyond the requested sequence length.
CONTEXT_LEN=""
BACKEND_MAX_LENGTH="$MAX_LENGTH"
if echo "$TASKS" | grep -q "ruler"; then
    if echo "$TASKS" | grep -qE "/[0-9]+"; then
        CONTEXT_LEN=$(echo "$TASKS" | grep -oE '/[0-9]+' | head -n1 | tr -d '/')
    fi
    # Fallback: support underscore or dash pattern like ruler_8192 or ruler-8192
    if [[ -z "$CONTEXT_LEN" ]]; then
        if echo "$TASKS" | grep -qE "ruler[_-][0-9]+"; then
            CONTEXT_LEN=$(echo "$TASKS" | grep -oE 'ruler[_-][0-9]+' | head -n1 | grep -oE '[0-9]+')
        fi
    fi
    if [[ -n "$CONTEXT_LEN" ]]; then
        # Only add metadata and model arg if CONTEXT_LEN is numeric
        if [[ "$CONTEXT_LEN" =~ ^[0-9]+$ ]]; then
			COMMON_EVAL_ARGS+=( --metadata \'{\"max_seq_lengths\":[${CONTEXT_LEN}]}\' )

            BACKEND_MAX_LENGTH=$(( CONTEXT_LEN + 600 ))
            echo "Detected ruler context length: $CONTEXT_LEN (backend context limit=$BACKEND_MAX_LENGTH and lm-eval metadata)"
        else
            echo "Warning: Ruler detected but no numeric context length found; skipping metadata and automatic context limit."
        fi
    fi
fi

# MAX_LENGTH is a backend context limit, not a generation override. Keep each
# adapter's native argument name and omit it entirely when no value was set.
if [[ -n "$BACKEND_MAX_LENGTH" ]]; then
    case "$LM_EVAL_BACKEND" in
        vllm)
            COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,max_model_len=$BACKEND_MAX_LENGTH"
            [[ -n "$CONTEXT_LEN" ]] && export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
            ;;
        sglang)
            COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,max_model_len=$BACKEND_MAX_LENGTH"
            ;;
        megatron_lm)
            COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,seq_length=$BACKEND_MAX_LENGTH"
            ;;
        hf|openai)
            # apertus2-completions clamps each request's budget to the server's context,
            # which ruler's detected length does not change.
            if [[ "$CHAT_FORMAT" == "apertus2" ]]; then
                COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,max_model_len=$MAX_LENGTH"
            else
                COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,max_length=$BACKEND_MAX_LENGTH"
                # The template path never counts tokens: a prompt longer than the context
                # minus the budget gets the server's 400. clamp_gen_toks lowers that
                # request's budget to what is left (the openai models only).
                [[ "$LM_EVAL_BACKEND" == "openai" ]] && COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,clamp_gen_toks=True"
                # The clamp counts the prompt with a client tokenizer; without one it clamps
                # nothing (every request keeps the full budget, e.g. 32768 against a 16384
                # window = 400). local-completions has one already; chat-completions needs it
                # only for counting (tokenized_requests=False: the server renders the template).
                [[ "${API_LM_EVAL_MODEL:-}" == "local-chat-completions" ]] \
                    && COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,tokenizer_backend=huggingface,tokenizer=$TOKENIZER"
            fi
            ;;
    esac
    echo "Using $LM_EVAL_BACKEND backend context limit: $BACKEND_MAX_LENGTH"
fi

echo "Using lm-evaluation-harness: $EVAL_RESOLVED_HARNESS_REPO@$EVAL_RESOLVED_HARNESS_COMMIT"

if [[ "${EVAL_ENV_KIND:-}" == "prebuilt" ]]; then
# EVAL_PREBUILT_ENV=1: the container (containers/Dockerfile.eval) already has
# every package and the pinned harness. Check it, never install: a mismatch means the job runs
# in an image built from a different commit.
LOAD_ENV_CMD="
echo Container entered: \$(date -Is)
# lm-eval's packages are in the image's venv, first on PATH by the image's ENV. Not every runtime
# applies that (enroot/pyxis keep the base image's PATH, so python is the image's own, without them).
export PATH=\"\${LM_EVAL_VENV:-/opt/lm-eval-venv}/bin:\$PATH\"
if [[ ! -f '$EVAL_HARNESS_OVERLAY/.complete' || ! -d '$EVAL_HARNESS_OVERLAY/lm_eval' ]]; then
    echo 'EVAL_PREBUILT_ENV=1, but this container has no harness at $EVAL_HARNESS_OVERLAY. Use the image built from this commit (containers/Dockerfile.eval).' >&2
    exit 1
fi
container_harness_commit=\$(cat '$EVAL_HARNESS_OVERLAY/.commit' 2>/dev/null || true)
if [[ \"\$container_harness_commit\" != '$EVAL_RESOLVED_HARNESS_COMMIT' ]]; then
    echo \"The container's harness is $EVAL_RESOLVED_HARNESS_REPO@\$container_harness_commit, but this run's manifest pins $EVAL_RESOLVED_HARNESS_COMMIT. Use the image built from this commit.\" >&2
    exit 1
fi
export PYTHONPATH='$EVAL_HARNESS_OVERLAY'\${PYTHONPATH:+:\$PYTHONPATH}
if ! python -c 'import accelerate, datasets, transformers, wandb, lm_eval, apertus_common'; then
    echo 'EVAL_PREBUILT_ENV=1, but this container is missing evaluation packages (import check above).' >&2
    exit 1
fi
echo Evaluation environment activated: \$(date -Is) prebuilt=true harness_path='$EVAL_HARNESS_OVERLAY'
"
else
LOAD_ENV_CMD="
echo Container entered: \$(date -Is)
eval_env_is_ready() {
    [[ -f '$EVAL_BASE_ENV/.complete' ]] \
        && [[ -x '$EVAL_BASE_ENV/bin/python' ]] \
        && [[ -f '$EVAL_HARNESS_OVERLAY/.complete' ]] \
        && [[ -d '$EVAL_HARNESS_OVERLAY/lm_eval' ]] \
        || return 1
    if [[ '$EVAL_VERIFY_ENV_IMPORTS' == 'true' ]]; then
        '$EVAL_BASE_ENV/bin/python' -c 'import accelerate, datasets, transformers, wandb' >/dev/null 2>&1 \
            && PYTHONPATH='$EVAL_HARNESS_OVERLAY' '$EVAL_BASE_ENV/bin/python' -c 'import lm_eval${EVAL_APERTUS2_REQUIREMENTS:+, apertus_common}' >/dev/null 2>&1 \
            || return 1
    fi
}
if ! eval_env_is_ready; then
    echo 'Cached evaluation environment failed its in-container preflight; rebuilding it now.'
    bash '$EVAL_REPO_ROOT/scripts/lm_eval_harness/build_eval_env.sh'
    source '$EVAL_ENV_MANIFEST'
fi
if ! eval_env_is_ready; then
    echo 'Evaluation environment repair did not pass its in-container preflight.' >&2
    exit 1
fi
source '$EVAL_BASE_ENV/bin/activate'
EVAL_RUNTIME_HARNESS_OVERLAY='$EVAL_HARNESS_OVERLAY'
runtime_root=\${SLURM_TMPDIR:-/tmp}
if [[ ! -d \"\$runtime_root\" || ! -w \"\$runtime_root\" ]]; then
    runtime_root=/tmp
fi
if [[ -r '$EVAL_HARNESS_ARCHIVE' ]]; then
    runtime_overlay=\$(mktemp -d \"\$runtime_root/lm-eval-${EVAL_RESOLVED_HARNESS_COMMIT:0:12}.XXXXXX\")
    echo Staging harness overlay locally: \$(date -Is) archive='$EVAL_HARNESS_ARCHIVE' destination=\$runtime_overlay
    if tar -xf '$EVAL_HARNESS_ARCHIVE' -C \"\$runtime_overlay\"; then
        EVAL_RUNTIME_HARNESS_OVERLAY=\$runtime_overlay
        echo Harness overlay staged locally: \$(date -Is)
    else
        echo 'WARNING: local harness staging failed; using the shared overlay.' >&2
        rm -rf \"\$runtime_overlay\"
    fi
fi
export PYTHONPATH=\$EVAL_RUNTIME_HARNESS_OVERLAY\${PYTHONPATH:+:\$PYTHONPATH}
echo Evaluation environment activated: \$(date -Is) deep_import_check=$EVAL_VERIFY_ENV_IMPORTS harness_path=\$EVAL_RUNTIME_HARNESS_OVERLAY
"
fi
if [[ $LM_EVAL_BACKEND == "megatron_lm" ]]; then
    # Fail loudly: without the checkout the job would die mid-run with a bare
    # ModuleNotFoundError after the model-load wait.
    [[ -d "$PWD/Megatron-LM" ]] || die "LM_EVAL_BACKEND=megatron_lm requires a Megatron-LM checkout or symlink at $PWD/Megatron-LM (e.g. ln -s \$SCRATCH/Megatron-LM $PWD/Megatron-LM)."
    LOAD_ENV_CMD="$LOAD_ENV_CMD
export MEGATRON_PATH='$PWD/Megatron-LM'
"
fi

# $CMD is re-parsed by the inner `bash -lc`, so --model_args is single-quoted (a token like
# think_end_token=</think> would otherwise redirect, and $(...) in a path would execute).
# A single quote in the value can't be nested safely, so refuse it.
if [[ "$COMMON_MODEL_ARGS" == *\'* ]]; then
    die "Model args must not contain a single quote: $COMMON_MODEL_ARGS"
fi

# bos per pass begin
# resolve_pass_bos <chat template: true|false>: the BOS setting of one lm-eval command, in PASS_BOS. BOS=auto: on for
# models whose tokenizer never adds the BOS token they need (Gemma 4) and, without a chat template, for a tokenizer
# that defines a BOS token but is configured not to add it (add_bos_token: false); one that adds it itself is left
# alone (see bos_default.py). --bos / --no-bos give true / false for every command.
resolve_pass_bos() {
    PASS_BOS=$BOS_REQUESTED
    if [[ "$PASS_BOS" == "auto" ]]; then
        local no_template=""
        [[ $1 == true ]] || no_template="--no-chat-template"
        # Not silent: the node's bare python3 can be too old for the helper (Clariden: 3.6), and "false" would then
        # look like a decision.
        if ! PASS_BOS=$(python3 -m scripts.lm_eval_harness.bos_default "$TOKENIZER" $no_template); then
            echo "WARNING: BOS=auto could not be resolved (bos_default.py failed above), using false" >&2
            PASS_BOS=false
        fi
        [[ "$PASS_BOS" == "true" ]] \
            && echo "BOS=auto: prepending the BOS token for $TOKENIZER (a tokenizer that adds it itself is left alone); BOS=false / --no-bos turns this off"
    fi
    return 0  # the && list above fails when the rule says false, which set -e must not take for a failed call
}

# resolve_pass_bos_by_client <chat template: true|false>: bos_by_client for one lm-eval command, in PASS_BOS_BY_CLIENT.
# It applies to commands with a chat template: a rendered template is a complete prompt, so the server must add nothing
# to it. Raw text is what the tokenizer's own BOS is for: the server keeps adding it there. Unset (auto) it is on where
# it can apply (openai backend on /v1/completions); --no-bos-by-client (false) turns it off; --bos-by-client (true) is
# refused later where it cannot apply, and says so for a command without a template.
resolve_pass_bos_by_client() {
    PASS_BOS_BY_CLIENT=false
    local requested="${BOS_BY_CLIENT:-auto}"
    if [[ "$requested" == "false" ]]; then
        return 0
    fi
    if [[ $1 == true ]]; then
        if [[ "$requested" == "true" || ( "$LM_EVAL_BACKEND" == "openai" && "${API_LM_EVAL_MODEL:-}" == "local-completions" ) ]]; then
            PASS_BOS_BY_CLIENT=true
        fi
    elif [[ "$requested" == "true" ]]; then
        echo "--bos-by-client applies to commands with a chat template: ignored for this one (no chat template)"
    fi
    return 0
}

# append_bos_probe <chat template: true|false>: the BOS probe of the command make_cmd just built, in TIMED_CMD.
# The BOS comes from the tokenizers (and the chat template), and the server tokenizes with its own copy: the probe asks
# it what it received, and stops before the first task if that is not what was meant.
append_bos_probe() {
    [[ "$LM_EVAL_BACKEND" == "openai" && "$API_LM_EVAL_MODEL" == "local-completions" \
        && "${BOS_CHECK:-true}" != "false" ]] || return 0
    local flags=""
    [[ $1 == true ]] && flags="$flags --chat-template"
    [[ "$PASS_BOS_BY_CLIENT" == "true" ]] && flags="$flags --bos-by-client"
    TIMED_CMD="$TIMED_CMD
cd $PWD && python -m scripts.lm_eval_harness.bos_probe --url '$API_BASE_URL' --model '$API_MODEL_NAME' --tokenizer '$TOKENIZER' --bos '$PASS_BOS' --bos-requested '$BOS_REQUESTED'$flags"
    return 0
}
# bos per pass end

# make_cmd <tasks> <output dir> <chat template: true|false>: one lm-eval pass, in CMD.
make_cmd() {
    local eval_args="${COMMON_EVAL_ARGS[*]} --tasks $1 --output_path $2"
    resolve_pass_bos "$3"
    resolve_pass_bos_by_client "$3"
    local COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS"
    # The server adds no special tokens: the BOS the model gets is the one the client wrote.
    [[ "$PASS_BOS_BY_CLIENT" == "true" && "${API_LM_EVAL_MODEL:-}" == "local-completions" ]] \
        && COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,bos_by_client=True"
    if [[ $PASS_BOS == true && ( $LM_EVAL_BACKEND != openai || "$API_LM_EVAL_MODEL" == local-completions ) ]]; then
        echo "Adding BOS token."
        COMMON_MODEL_ARGS="$COMMON_MODEL_ARGS,add_bos_token=True"
    fi
    local repeat_setup="" repeat_file
    if [[ -n "${EVAL_REPEAT_CONFIG:-}" ]]; then
        printf -v repeat_file '%q' "$2/repeat_config.json"
        # A subshell: scripts.* needs the repository as working directory, lm_eval does not.
        printf -v repeat_setup '(cd %q && python -m scripts.lm_eval_harness.repeat_config --policy %q --suite %q --tasks %q --output %q)\n' \
            "$PWD" "$EVAL_REPEAT_CONFIG" "${EVAL_REPEAT_TASKS:-}" "$1" "$2/repeat_config.json"
        eval_args="$eval_args --config $repeat_file"
    fi
    [[ $3 == true ]] && eval_args="$eval_args --apply_chat_template --fewshot_as_multiturn"
    if [[ $LM_EVAL_BACKEND == "vllm" ]]; then
        CMD="python -m lm_eval --model $LM_EVAL_BACKEND --model_args '$COMMON_MODEL_ARGS'$CHAT_TEMPLATE_ARGS $eval_args"
    elif [[ $LM_EVAL_BACKEND == "sglang" ]]; then
        CMD="python -m lm_eval --model $LM_EVAL_BACKEND --model_args '$COMMON_MODEL_ARGS'$CHAT_TEMPLATE_ARGS $eval_args"
    elif [[ $LM_EVAL_BACKEND == "openai" ]]; then
        CMD="python -m lm_eval --model $API_LM_EVAL_MODEL --model_args '$COMMON_MODEL_ARGS'$CHAT_TEMPLATE_ARGS $eval_args"
    elif [[ $LM_EVAL_BACKEND == "hf" ]]; then
        # Not the `accelerate` console script: the base env is a --system-site-packages venv
        # without its own copy, so that resolves to the container's, whose shebang (and so
        # every worker) runs the system Python, missing the env's packages. The module form
        # runs under the env's Python, which the workers inherit.
        CMD="python -m accelerate.commands.launch --num_processes=4  -m lm_eval --model $LM_EVAL_BACKEND --model_args '$COMMON_MODEL_ARGS'$CHAT_TEMPLATE_ARGS $eval_args"
    elif [[ $LM_EVAL_BACKEND == "megatron_lm" ]]; then
        CMD="torchrun --nproc-per-node=4 -m lm_eval --model megatron_lm --model_args='$COMMON_MODEL_ARGS' $eval_args"
    fi
    CMD="$repeat_setup$CMD"
}

# The container of the jobs that need no model server. EVAL_PREBUILT_CONTAINER_CONFIG (an EDF, written
# by the launcher for EVAL_PREBUILT_ENV=1) names the prebuilt image's, for clusters where the NGC image
# of env.toml does not start.
BASE_CONTAINER_ENV=${EVAL_PREBUILT_CONTAINER_CONFIG:-./containers/env.toml}
case "$LM_EVAL_BACKEND" in
    vllm|megatron_lm) CONTAINER_ENV=./containers/env_vllm.toml ;;
    sglang) CONTAINER_ENV=./containers/env_sglang.toml ;;
    *) CONTAINER_ENV=$BASE_CONTAINER_ENV ;;
esac

echo "Environment manifest: $EVAL_ENV_MANIFEST"
TIMED_CMD="echo Evaluation process starting: \$(date -Is)"
if [[ "$CHAT_FORMAT" == "apertus2" ]]; then
    # apertus2-completions only generates: stop before any request if a task is scored by
    # log-likelihood (it reads the harness's task index, so it runs in the container).
    TIMED_CMD="$TIMED_CMD
cd $PWD && python -m scripts.lm_eval_harness.task_output_types --tasks '$TASKS' --require-generative"
fi
if [[ "${BOS_BY_CLIENT:-auto}" == "true" && ! ( "$LM_EVAL_BACKEND" == "openai" && "$API_LM_EVAL_MODEL" == "local-completions" ) ]]; then
    die "BOS_BY_CLIENT=true (--bos-by-client) needs the openai backend on /v1/completions (no --api-endpoint chat-completions, no --chat-format apertus2: those do not send text for the server to tokenize)."
fi
if [[ $APPLY_CHAT_TEMPLATE != by-type ]]; then
    make_cmd "$TASKS" "$HARNESS_EVAL_DIR" "$APPLY_CHAT_TEMPLATE"
    append_bos_probe "$APPLY_CHAT_TEMPLATE"
    TIMED_CMD="$TIMED_CMD
$CMD"
    echo "Final command: $CMD"
else
    # Sort the tasks by how lm-eval scores them, in the evaluation container (it reads
    # the harness's task index), then run each kind as its own pass and merge the two
    # into $HARNESS_EVAL_DIR, so everything downstream sees one result as usual.
    KINDS_FILE="$HARNESS_EVAL_DIR/.task-kinds.sh"
    srun -n 1 --mpi=pmix -ul --environment=$CONTAINER_ENV bash -lc "
    set -euo pipefail
    unset SSL_CERT_FILE
    $LOAD_ENV_CMD
    cd $PWD && python -m scripts.lm_eval_harness.task_output_types --tasks '$TASKS' --output '$KINDS_FILE'
    " || die "Could not sort the tasks by output type (scripts/lm_eval_harness/task_output_types.py)."
    source "$KINDS_FILE"
    if [[ -z "$RAW_TASKS" || -z "$CHAT_TASKS" ]]; then
        # One kind only: a single pass straight into the eval directory.
        if [[ -n "$RAW_TASKS" ]]; then
            make_cmd "$RAW_TASKS" "$HARNESS_EVAL_DIR" false
            append_bos_probe false
        else
            make_cmd "$CHAT_TASKS" "$HARNESS_EVAL_DIR" true
            append_bos_probe true
        fi
        TIMED_CMD="$TIMED_CMD
$CMD"
        echo "Final command: $CMD"
    else
        # Outside eval_* so the result scan never takes a pass for a whole evaluation.
        PASS_ROOT="$HARNESS_DIR/.passes/$(basename "$HARNESS_EVAL_DIR")"
        make_cmd "$CHAT_TASKS" "$PASS_ROOT/chat" true
        append_bos_probe true
        TIMED_CMD="$TIMED_CMD
$CMD"
        echo "Final command (chat template): $CMD"
        make_cmd "$RAW_TASKS" "$PASS_ROOT/raw" false
        append_bos_probe false
        TIMED_CMD="$TIMED_CMD
$CMD
cd $PWD && python -m scripts.results.merge_split_results --split_dirs '$PASS_ROOT/chat' '$PASS_ROOT/raw' --output_dir '$HARNESS_EVAL_DIR'"
        echo "Final command (no chat template): $CMD"
    fi
fi

# Environment preparation happens once in a dependency job. This duration is
# therefore evaluation-only and remains meaningful when results are aggregated.
START_TIME=$(date +%s)
echo "Starting evaluation timing: $(date -Is)"

# Cache redirection exports to pass into the container. lm-eval keys its request cache by
# task, few-shot, template flag and tokenizer only, not by the generation or template
# arguments, so that one stays in the job.
CACHE_EXPORTS="
export HF_HOME=$HF_HOME
export HF_DATASETS_CACHE=$HF_DATASETS_CACHE
export NLTK_DATA=$NLTK_DATA
export TRITON_CACHE_DIR=$TRITON_CACHE_DIR
export TIKTOKEN_CACHE_DIR=$TIKTOKEN_CACHE_DIR
export PYTHONUSERBASE=$PYTHONUSERBASE
export MPLCONFIGDIR=$MPLCONFIGDIR
export SPACY_DATA=$SPACY_DATA
export XDG_CACHE_HOME=$XDG_CACHE_HOME
cache_root=\${SLURM_TMPDIR:-/tmp}
[[ -d \"\$cache_root\" && -w \"\$cache_root\" ]] || cache_root=/tmp
LM_HARNESS_CACHE_PATH=\$(mktemp -d \"\$cache_root/lm-eval-request-cache.XXXXXX\")
export LM_HARNESS_CACHE_PATH
mkdir -p $HF_DATASETS_CACHE $NLTK_DATA $TRITON_CACHE_DIR $TIKTOKEN_CACHE_DIR $PYTHONUSERBASE $MPLCONFIGDIR $SPACY_DATA
"

if [[ $LM_EVAL_BACKEND == "megatron_lm" ]]; then
  srun -n 1 --mpi=pmix -ul --environment=./containers/env_vllm.toml bash -lc "
    set -euo pipefail
    unset SSL_CERT_FILE
    export HF_DATASETS_TRUST_REMOTE_CODE=1
    export CUDA_DEVICE_MAX_CONNECTIONS=1
    $CACHE_EXPORTS

    $LOAD_ENV_CMD
    # Make torch CUDA libs discoverable for vllm._C import
    export LD_LIBRARY_PATH=/usr/local/lib/python3.12/dist-packages/torch/lib:\${LD_LIBRARY_PATH:-}
    $TIMED_CMD
    "
elif [[ $LM_EVAL_BACKEND == "vllm" ]]; then
  # vLLM runs as one process which manages all GPUs.
  srun -n 1 --mpi=pmix -ul --environment=./containers/env_vllm.toml bash -lc "
    set -euo pipefail
    unset SSL_CERT_FILE
    export HF_DATASETS_TRUST_REMOTE_CODE=1
    $CACHE_EXPORTS

    $LOAD_ENV_CMD
    # Make torch CUDA libs discoverable for vllm._C import
    export LD_LIBRARY_PATH=/usr/local/lib/python3.12/dist-packages/torch/lib:\${LD_LIBRARY_PATH:-}
    $TIMED_CMD
    "
elif [[ $LM_EVAL_BACKEND == "sglang" ]]; then
  srun -n 1 --mpi=pmix -ul --environment=./containers/env_sglang.toml bash -lc "
    set -euo pipefail
    unset SSL_CERT_FILE
    export HF_DATASETS_TRUST_REMOTE_CODE=1
    $CACHE_EXPORTS

    $LOAD_ENV_CMD
    $TIMED_CMD
    "
elif [[ $LM_EVAL_BACKEND == "openai" ]]; then
  # No model is loaded in-job; the harness only makes HTTP calls against API_BASE_URL.
  srun -n 1 --mpi=pmix -ul --environment=$BASE_CONTAINER_ENV --export=ALL,HF_TOKEN,HF_HOME,WANDB_API_KEY,OPENAI_API_KEY bash -lc "
    set -euo pipefail
    unset SSL_CERT_FILE
    export HF_DATASETS_TRUST_REMOTE_CODE=1
    $CACHE_EXPORTS
    # The locked environment's torch must not load the container's torch libraries.
    export LD_LIBRARY_PATH=\$(tr ':' '\n' <<< \"\${LD_LIBRARY_PATH:-}\" | { grep -vx '.*/torch/lib' || true; } | paste -sd: -)

    $LOAD_ENV_CMD

    $TIMED_CMD
    "
else
  # hf (via accelerate)
  srun -n 1 --mpi=pmix -ul --environment=$BASE_CONTAINER_ENV --export=ALL,HF_TOKEN,HF_HOME,WANDB_API_KEY bash -lc "
    set -euo pipefail
    unset SSL_CERT_FILE
    export HF_DATASETS_TRUST_REMOTE_CODE=1
    $CACHE_EXPORTS

    $LOAD_ENV_CMD

    # Make torch CUDA libs discoverable for vllm._C import - is just ignored for Huggingface
    export LD_LIBRARY_PATH=/usr/local/lib/python3.12/dist-packages/torch/lib:\${LD_LIBRARY_PATH:-}

    $TIMED_CMD
    "
fi

# End timing and calculate duration
END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))
printf '%s\n' "$DURATION" > "$HARNESS_EVAL_DIR/eval_duration_seconds.txt"
echo "Evaluation time: ${DURATION} seconds ($(($DURATION / 60)) minutes and $(($DURATION % 60)) seconds)"

# Goodbye.
echo "Evaluation finished"

if [[ "$EVAL_CHUNKED" == "true" ]]; then
    echo "Chunk job done. Skipping W&B upload; the controller will aggregate completed chunks."
    echo "Results in: $HARNESS_EVAL_DIR"
elif [[ "${WANDB_MODE:-}" == disabled || -z "${WANDB_API_KEY:-}" ]]; then
    echo "Skipping W&B upload ($([[ "${WANDB_MODE:-}" == disabled ]] && echo "WANDB_MODE=disabled" || echo "no WANDB_API_KEY")). Results in: $HARNESS_EVAL_DIR"
else
    echo "Uploading results to wandb"
    WANDB_CMD="cd $PWD && python -m scripts.results.update_wandb_alignment --entity $WANDB_ENTITY --project $WANDB_PROJECT --logs_root $HARNESS_EVAL_DIR --name $NAME --main_metrics $TABLE_METRICS --eval_duration $DURATION"
    echo "Running command to upload results to wandb:"
    echo "$WANDB_CMD"
    # Run in the evaluation environment, like the evaluation itself: the container's own python has no wandb.
    srun -ul --mpi=pmix --environment=$BASE_CONTAINER_ENV bash -c " \
        set -euo pipefail
        $LOAD_ENV_CMD
        $WANDB_CMD
    "
fi
echo "END TIME: $(date)"
