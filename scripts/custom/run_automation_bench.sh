#!/bin/bash
#
# run_automation_bench.sh - Run AutomationBench (https://github.com/zapier/AutomationBench) straight
# from upstream: any ref of the repository, with the dependencies upstream's own uv.lock pins
# (Python >= 3.13), and any domain that ref has (sales, marketing, operations, support, finance,
# hr, simple; default: all = the 6 public domains, 30 tasks in v1.5). Self-contained: no framework
# of this repo in between, and no lock of ours -- the ref is the version.
#
# In the prebuilt image (containers/Dockerfile.eval, EVAL_PREBUILT_ENV=1) the AutomationBench
# checkout and its dependencies are baked in at the ref of requirements/automationbench-upstream.commit:
# nothing is installed or downloaded, and --git-ref must name that ref. Elsewhere the ref is checked
# out into a cache keyed by its commit and `uv sync --frozen --python 3.13` installs upstream's
# locked dependencies into the checkout's own .venv; that needs git, uv and network access the first
# time a commit is used.
#
# Usage:
#   scripts/custom/run_automation_bench.sh --model <model> [--api-base-url <url>] [options] [-- <extra args>]
#
# Required:
#   --model <model>            Model under test. With --api-base-url, the served model name on that
#                               OpenAI-compatible endpoint; without it, a provider model string
#                               (OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY).
#
# Options:
#   --domains <list>           Comma-separated domains or "all" (default: all = the 6 public domains:
#                               sales, marketing, operations, support, finance, hr; "simple" is the
#                               200-task foundational baseline).
#   --toolset <name>           Toolset: api (default), zapier, or limited_zapier.
#   --api-base-url <url>       OpenAI-compatible endpoint serving --model (bare host or /v1 root).
#                               Its key: TARGET_API_KEY (default: the CSCS key for that URL,
#                               see scripts/common/secrets.sh; also from scripts/secrets.env).
#                               Passed via --api-key-var TARGET_API_KEY so the key never enters argv
#                               or results.json.
#   --api <lane>               Upstream API lane override: auto (default), chat_completions,
#                               responses, anthropic, or gemini_interactions.
#   --limit <n>                Only the first n tasks (forwarded as --num-examples; a smoke test).
#   --max-steps <n>            Max model response steps per task (default: 50, upstream's).
#   --max-concurrency <n>      Max concurrent tasks (default: 32; upstream's --max-concurrent).
#   --tasks <list>             Comma-separated specific task names to run.
#   --skip <n>                 Skip the first n tasks (0-indexed).
#   --extra-body <json>        Extra JSON object merged into every request body (over sampling/thinking).
#   --temperature V, --top-p V, --top-k V, --min-p V, --repetition-penalty V
#                              Sampling of the model under test, merged into --extra-body.
#                               AutomationBench has no default here: nothing is sent unless you pass
#                               one or a profile/thinking flag (docs/sampling.md).
#   --sampling-profile <name>  A profile of the sampling config (e.g. thinking, greedy);
#   --sampling-config <file>   another file instead of configs/sampling_defaults.json.
#   --enable-thinking, --no-enable-thinking, --reasoning-effort <level>
#                              Thinking and reasoning effort (scripts/common/thinking.py).
#                               --reasoning-effort is passed natively to auto-bench; with
#                               --api-base-url, chat_template_kwargs is also merged into --extra-body.
#   --git-ref <ref>            AutomationBench tag, branch or full commit (default: 1.5.0.1). In the
#                               prebuilt image only the ref (or commit) baked in is accepted.
#   --repo <url>               Repository the ref is looked up in (default: upstream; not in the image).
#   --name <name>              Run name in W&B (default: derived from --model).
#   --model-id <owner/model>   Accepted for launcher compatibility (Every Eval Ever export is not yet
#                               implemented for AutomationBench).
#   --wandb-entity <entity>    W&B entity and project to upload results to (also WANDB_ENTITY,
#   --wandb-project <project>   WANDB_PROJECT; default apertus/e-p-t-pool), when WANDB_API_KEY is set
#                               and the run finished cleanly (no aborted or missing tasks).
#   --no-wandb                 Don't upload (also WANDB_MODE=disabled).
#   --wandb-traces             Also attach the full results.json as a compressed W&B trace artifact.
#   --artifacts-dir <path>, --model-serve-id <id>  The run folder is <path>/<id> (scripts/common/artifacts.py).
#   --out-dir <path>           Where results.json and summary.json go (default:
#                               <run folder>/results/automation_bench/<job id, or the date and time>).
#   --meta <key=value>, --checkpoint-metadata <file>
#                              Optional arbitrary checkpoint metadata (repeatable --meta; numeric/bool/JSON
#                               values keep their types): persisted to <out-dir>/checkpoint_metadata.json
#                               and logged to W&B (scripts/common/checkpoint_metadata.py).
#   --cache-dir <path>         Outside the image: where checkouts live (default:
#                               ${EVAL_ENV_CACHE_ROOT:-$SCRATCH/evals-post-train/eval-envs}/automationbench-upstream,
#                               ~/.cache/evals-post-train/eval-envs/automationbench-upstream without $SCRATCH).
#   -- <extra args>            Forwarded verbatim to `auto-bench`.
#
# Results: <--out-dir>/results.json (every task's score, assertions, tokens, tool calls and messages)
# and <--out-dir>/summary.json (overall and per-domain pass_rate, avg_score/partial_credit, and any
# infra-aborted tasks). If upstream leaves aborted tasks after its --ensure-complete loop or misses
# expected tasks, the script prints the reason, skips W&B upload, and exits non-zero.
#
# Example (smoke test against a CSCS-served model):
#   scripts/custom/run_automation_bench.sh --domains sales --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B \
#     --api-base-url https://api.swissai.svc.cscs.ch/v1 --limit 2 --no-wandb

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

die() { echo "$*" >&2; exit 1; }

usage() {
    sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'
}

MODEL=""
DOMAINS="all"
TOOLSET="api"
API_BASE_URL=${API_BASE_URL:-""}
API_LANE="auto"
LIMIT=""
MAX_STEPS=50
MAX_CONCURRENCY=32
TASKS_FILTER=""
SKIP=""
EXTRA_BODY_OVERRIDE=""
AB_GIT_REF="1.5.0.1"
AB_REPO="https://github.com/zapier/AutomationBench.git"
NAME=""
NO_WANDB=0
WANDB_TRACES=0
EEE_MODEL_ID=""
WORKDIR=""
CACHE_DIR=""
SAMPLING_ARGS=(--framework automation_bench --format json --warn-greedy)
THINKING_ARGS=(--format json)
CHECKPOINT_META_ARGS=()
CHECKPOINT_METADATA_JSON=""
CHECKPOINT_METADATA_FILE=""
EXTRA_ARGS=()
LAUNCH_ARGV=("$@")  # saved with the results (scripts/common/launch_settings.py)

while (( $# > 0 )); do
    case "$1" in
        --model) MODEL=$2; shift 2 ;;
        --domains) DOMAINS=$2; shift 2 ;;
        --toolset) TOOLSET=$2; shift 2 ;;
        --api-base-url) API_BASE_URL=$2; shift 2 ;;
        --api) API_LANE=$2; shift 2 ;;
        --limit) LIMIT=$2; shift 2 ;;
        --max-steps) MAX_STEPS=$2; shift 2 ;;
        --max-concurrency) MAX_CONCURRENCY=$2; shift 2 ;;
        --tasks) TASKS_FILTER=$2; shift 2 ;;
        --skip) SKIP=$2; shift 2 ;;
        --extra-body) EXTRA_BODY_OVERRIDE=$2; shift 2 ;;
        --temperature|--top-p|--top-k|--min-p|--repetition-penalty)
            SAMPLING_ARGS+=("$1" "$2"); shift 2 ;;
        --sampling-profile) SAMPLING_ARGS+=(--profile "$2"); shift 2 ;;
        --sampling-config) SAMPLING_ARGS+=(--config "$2"); shift 2 ;;
        --enable-thinking|--no-enable-thinking)
            SAMPLING_ARGS+=("$1"); THINKING_ARGS+=("$1"); shift ;;
        --reasoning-effort)
            SAMPLING_ARGS+=("$1" "$2"); THINKING_ARGS+=("$1" "$2"); shift 2 ;;
        --git-ref) AB_GIT_REF=$2; shift 2 ;;
        --repo) AB_REPO=$2; shift 2 ;;
        --name) NAME=$2; shift 2 ;;
        --model-id) EEE_MODEL_ID=$2; shift 2 ;;
        --wandb-entity) WANDB_ENTITY=$2; shift 2 ;;
        --wandb-project) WANDB_PROJECT=$2; shift 2 ;;
        --no-wandb) NO_WANDB=1; shift ;;
        --wandb-traces) WANDB_TRACES=1; shift ;;
        --artifacts-dir) export ARTIFACTS_DIR=$2; shift 2 ;;
        --model-serve-id) export MODEL_SERVE_ID=$2; shift 2 ;;
        --out-dir) WORKDIR=$2; shift 2 ;;
        --meta|--checkpoint-metadata) CHECKPOINT_META_ARGS+=("$1" "$2"); shift 2 ;;
        --cache-dir) CACHE_DIR=$2; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        --) shift; EXTRA_ARGS+=("$@"); break ;;
        *) die "Unknown argument: $1 (see --help)" ;;
    esac
done

[[ -n "$MODEL" ]] || die "Missing --model. See --help."
[[ "$DOMAINS" =~ ^[A-Za-z0-9_,-]+$ ]] || die "--domains must be domain names (comma-separated) or 'all', got: $DOMAINS"
[[ "$TOOLSET" == api || "$TOOLSET" == zapier || "$TOOLSET" == limited_zapier ]] ||
    die "--toolset must be api, zapier or limited_zapier, got: $TOOLSET"
if [[ -n "$LIMIT" && ! "$LIMIT" =~ ^[1-9][0-9]*$ ]]; then
    die "--limit must be a positive integer, got: $LIMIT"
fi
if (( ${#CHECKPOINT_META_ARGS[@]} > 0 )); then
    CHECKPOINT_METADATA_JSON=$(python3 -m scripts.common.checkpoint_metadata --format json "${CHECKPOINT_META_ARGS[@]}") || exit 1
fi

# shellcheck source=scripts/common/secrets.sh
source scripts/common/secrets.sh
# shellcheck source=scripts/common/wandb.sh
source scripts/common/wandb.sh
if (( NO_WANDB )); then wandb_setup "--no-wandb"; else wandb_setup || exit 1; fi
NAME=${NAME:-$(echo "$MODEL" | tr '/: ' '---')}

if [[ -n "$API_BASE_URL" ]]; then
    [[ "$API_BASE_URL" == */v1 || "$API_BASE_URL" == */v1/ ]] || API_BASE_URL="${API_BASE_URL%/}/v1"
    export TARGET_API_KEY="${TARGET_API_KEY:-$(serving_key "$API_BASE_URL")}"
fi

# Sampling (scripts/common/sampling.py) and thinking (scripts/common/thinking.py).
# auto-bench takes --reasoning-effort natively and merges --extra-body into every request body.
SAMPLING_JSON=$(python3 -m scripts.common.sampling "${SAMPLING_ARGS[@]}") || exit 1
THINKING_JSON=$(python3 -m scripts.common.thinking "${THINKING_ARGS[@]}") || exit 1
REASONING_EFFORT=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1]).get("reasoning_effort", ""))' "$THINKING_JSON")
MERGED_EXTRA_BODY=$(python3 -c '
import json, sys
from scripts.common import thinking

sampling = json.loads(sys.argv[1])
think_vals = json.loads(sys.argv[2])
override_raw = sys.argv[3]
has_base_url = sys.argv[4] == "1"

body = dict(sampling)
if has_base_url:
    body = thinking.merge_extra_body(body, think_vals)
if override_raw:
    override = json.loads(override_raw)
    if not isinstance(override, dict):
        raise SystemExit("--extra-body must be a JSON object")
    if "chat_template_kwargs" in body and isinstance(override.get("chat_template_kwargs"), dict):
        merged_ctk = {**body["chat_template_kwargs"], **override["chat_template_kwargs"]}
        body.update(override)
        body["chat_template_kwargs"] = merged_ctk
    else:
        body.update(override)
print(json.dumps(body, sort_keys=True) if body else "")
' "$SAMPLING_JSON" "$THINKING_JSON" "$EXTRA_BODY_OVERRIDE" "$([[ -n "$API_BASE_URL" ]] && echo 1 || echo 0)") || exit 1

# shellcheck source=scripts/common/preflight.sh
source scripts/common/preflight.sh
preflight_done

# The commit a ref names in $AB_REPO (a full commit or the pinned ref in requirements/ resolves offline).
DEFAULT_REPO="https://github.com/zapier/AutomationBench.git"
resolve_ref() {
    local ref=$1 out sha pinned_ref pinned_commit
    if [[ "$ref" =~ ^[0-9a-f]{40}$ ]]; then echo "$ref"; return; fi
    if [[ "$AB_REPO" == "$DEFAULT_REPO" && -f requirements/automationbench-upstream.commit ]]; then
        read -r pinned_ref pinned_commit < <(grep -vE '^[[:space:]]*(#|$)' requirements/automationbench-upstream.commit | head -1)
        if [[ "$ref" == "$pinned_ref" && -n "${pinned_commit:-}" ]]; then
            echo "$pinned_commit"
            return
        fi
    fi
    command -v git >/dev/null 2>&1 || return 1
    out=$(git ls-remote "$AB_REPO" "refs/tags/$ref^{}" "refs/tags/$ref" "refs/heads/$ref") || return 1
    sha=$(grep -m1 '\^{}$' <<<"$out" | cut -f1 || true)
    [[ -n "$sha" ]] || sha=$(head -1 <<<"$out" | cut -f1)
    [[ -n "$sha" ]] && echo "$sha"
}

if [[ "${EVAL_PREBUILT_ENV:-0}" == "1" && -n "${AUTOMATIONBENCH_UPSTREAM_DIR:-}" ]]; then
    # The prebuilt image: upstream's checkout and its .venv are baked in at requirements/automationbench-upstream.commit.
    [[ -x "$AUTOMATIONBENCH_UPSTREAM_DIR/.venv/bin/auto-bench" && -f "${AUTOMATIONBENCH_UPSTREAM_REF_FILE:-}" ]] ||
        die "EVAL_PREBUILT_ENV=1 but this image has no upstream AutomationBench (AUTOMATIONBENCH_UPSTREAM_DIR=$AUTOMATIONBENCH_UPSTREAM_DIR)." \
            "Use the image built from a commit that has requirements/automationbench-upstream.commit."
    read -r BAKED_REF BAKED_COMMIT < "$AUTOMATIONBENCH_UPSTREAM_REF_FILE"
    [[ "$AB_REPO" == "$DEFAULT_REPO" ]] || die "--repo is not available in the prebuilt image (it has $DEFAULT_REPO@$BAKED_REF)."
    [[ "$AB_GIT_REF" == "$BAKED_REF" || "$AB_GIT_REF" == "$BAKED_COMMIT" ]] ||
        die "--git-ref $AB_GIT_REF: this image has AutomationBench $BAKED_REF ($BAKED_COMMIT). Use that ref," \
            "run outside the image (EVAL_PREBUILT_ENV unset) to install another, or bump requirements/automationbench-upstream.commit."
    COMMIT=$BAKED_COMMIT
    CHECKOUT=$AUTOMATIONBENCH_UPSTREAM_DIR
    echo "EVAL_PREBUILT_ENV=1: AutomationBench@$COMMIT ($BAKED_REF) from $CHECKOUT, no install"
else
    COMMIT=$(resolve_ref "$AB_GIT_REF") || die "--git-ref $AB_GIT_REF: not found in $AB_REPO"
    [[ -n "$COMMIT" ]] || die "--git-ref $AB_GIT_REF: not found in $AB_REPO"
    ROOT=${CACHE_DIR:-${EVAL_ENV_CACHE_ROOT:-${SCRATCH:-${XDG_CACHE_HOME:-$HOME/.cache}}/evals-post-train/eval-envs}/automationbench-upstream}
    # A venv only works with the machine and Python that built it, so the key has the architecture too.
    CHECKOUT="$ROOT/$COMMIT-$(uname -m)"
    mkdir -p "$ROOT"

    # Simultaneous runs wait for the first builder (flock is missing on macOS, where runs rarely race).
    exec 9>"$ROOT/$COMMIT.lock"
    if command -v flock >/dev/null 2>&1; then flock 9; fi
    if [[ ! -f "$CHECKOUT/.complete" ]]; then
        command -v git >/dev/null 2>&1 || die "git is required."
        command -v uv >/dev/null 2>&1 || die "uv is required (https://docs.astral.sh/uv/): it installs upstream's uv.lock."
        echo "Installing AutomationBench@$COMMIT ($AB_GIT_REF) into $CHECKOUT"
        if [[ -e "$CHECKOUT" ]]; then mv "$CHECKOUT" "$CHECKOUT.incomplete.$(date +%s).$$"; fi
        git init --quiet "$CHECKOUT"
        git -C "$CHECKOUT" fetch --quiet --depth 1 "$AB_REPO" "$COMMIT"
        git -C "$CHECKOUT" checkout --quiet FETCH_HEAD
        (cd "$CHECKOUT" && uv sync --frozen --quiet --python 3.13) ||
            die "uv sync --frozen of AutomationBench@$COMMIT failed (requires Python >= 3.13 and upstream's uv.lock)."
        [[ -x "$CHECKOUT/.venv/bin/auto-bench" ]] || die "AutomationBench@$COMMIT installed no auto-bench command."
        touch "$CHECKOUT/.complete"
    fi
    exec 9>&-
    touch "$CHECKOUT/.complete"
    echo "AutomationBench@$COMMIT ($AB_GIT_REF) from $CHECKOUT"
fi

ARTIFACTS_OUT=$(python3 -m scripts.common.artifacts "$MODEL") || exit 1
eval "$ARTIFACTS_OUT"
WORKDIR=${WORKDIR:-"$RUN_DIR/results/automation_bench/${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}"}
mkdir -p "$WORKDIR"
WORKDIR=$(cd "$WORKDIR" && pwd)  # absolute: auto-bench runs from $CHECKOUT

LAUNCH_SETTINGS=$(python3 -m scripts.common.launch_settings --out-dir "$WORKDIR" --framework automation_bench \
    --tasks "$DOMAINS" --launcher scripts/custom/run_automation_bench.sh -- ${LAUNCH_ARGV[@]+"${LAUNCH_ARGV[@]}"}) || exit 1
if [[ -n "$CHECKPOINT_METADATA_JSON" ]]; then
    CHECKPOINT_METADATA_FILE=$(python3 -m scripts.common.checkpoint_metadata \
        --from-json "$CHECKPOINT_METADATA_JSON" --out-dir "$WORKDIR" --format path) || exit 1
fi
echo "launch settings: $LAUNCH_SETTINGS"

RESULTS_FILE="$WORKDIR/results.json"
SUMMARY_FILE="$WORKDIR/summary.json"
# Written at the end of a run: remove stale summary so a rerun never uploads an earlier one.
rm -f "$SUMMARY_FILE"
# Upstream refuses a fresh run if telemetry files remain without a .ckpt dir (e.g. rerunning into
# an --out-dir whose earlier run completed and deleted results.json.ckpt/). Keep them when resuming.
if [[ ! -d "$RESULTS_FILE.ckpt" ]]; then
    rm -f "$WORKDIR/results.telemetry.events.jsonl" "$WORKDIR/results.telemetry.json"
fi

ARGS=(--model "$MODEL" --domains "$DOMAINS" --toolset "$TOOLSET" --api "$API_LANE"
      --max-steps "$MAX_STEPS" --max-concurrent "$MAX_CONCURRENCY"
      --export-json "$RESULTS_FILE")
if [[ -n "$API_BASE_URL" ]]; then
    ARGS+=(--base-url "$API_BASE_URL" --api-key-var TARGET_API_KEY)
fi
[[ -z "$LIMIT" ]] || ARGS+=(--num-examples "$LIMIT")
[[ -z "$TASKS_FILTER" ]] || ARGS+=(--tasks "$TASKS_FILTER")
[[ -z "$SKIP" ]] || ARGS+=(--skip "$SKIP")
[[ -z "$REASONING_EFFORT" ]] || ARGS+=(--reasoning-effort "$REASONING_EFFORT")
[[ -z "$MERGED_EXTRA_BODY" ]] || ARGS+=(--extra-body "$MERGED_EXTRA_BODY")
(( ${#EXTRA_ARGS[@]} == 0 )) || ARGS+=("${EXTRA_ARGS[@]}")

echo "+ auto-bench --model $MODEL --domains $DOMAINS --toolset $TOOLSET --api $API_LANE" \
     "--max-steps $MAX_STEPS --max-concurrent $MAX_CONCURRENCY" \
     "${API_BASE_URL:+--base-url $API_BASE_URL --api-key-var TARGET_API_KEY}" \
     "${LIMIT:+--num-examples $LIMIT} ${REASONING_EFFORT:+--reasoning-effort $REASONING_EFFORT}" \
     "--export-json $RESULTS_FILE"
# Run from $WORKDIR so upstream's --ensure-complete scratch dir (visualizer/runs/local) stays
# isolated per run and never writes into a shared or read-only $CHECKOUT.
(cd "$WORKDIR" && "$CHECKOUT/.venv/bin/auto-bench" "${ARGS[@]}")

[[ -f "$RESULTS_FILE" ]] || die "auto-bench produced no results file at $RESULTS_FILE"
echo "results: $RESULTS_FILE"

SUMMARY_RC=0
SUMMARY_ARGS=("$RESULTS_FILE" --summary-out "$SUMMARY_FILE")
[[ -z "$LIMIT" ]] || SUMMARY_ARGS+=(--expected "$LIMIT")
python3 -m scripts.custom.automation_bench_summary "${SUMMARY_ARGS[@]}" || SUMMARY_RC=$?

if [[ -n "$EEE_MODEL_ID" ]]; then
    echo "Note: Every Eval Ever export is not yet implemented for AutomationBench (--model-id $EEE_MODEL_ID ignored)." >&2
fi

if (( WANDB_UPLOAD )); then
    if (( SUMMARY_RC != 0 )); then
        echo "Skipping W&B upload because the run is incomplete (exit $SUMMARY_RC; see $SUMMARY_FILE)." >&2
    else
        echo ""
        echo "Uploading results to wandb"
        UPLOAD_CMD=(python3 -m scripts.results.update_wandb_automation_bench
                    --entity "$WANDB_ENTITY" --project "$WANDB_PROJECT" --name "$NAME"
                    --results-file "$RESULTS_FILE")
        if (( WANDB_TRACES )); then UPLOAD_CMD+=(--traces); fi
        if [[ -n "$CHECKPOINT_METADATA_FILE" ]]; then
            UPLOAD_CMD+=(--checkpoint-metadata "$CHECKPOINT_METADATA_FILE")
        fi
        PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" "${UPLOAD_CMD[@]}"
    fi
fi

exit "$SUMMARY_RC"
