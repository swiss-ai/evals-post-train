#!/bin/bash
#
# run_evalscope_eval.sh - Run SWE-bench (Verified) and SWE-bench Pro through EvalScope
# (https://github.com/modelscope/evalscope) against a model served behind an OpenAI-compatible
# endpoint -- a third harness next to lm-evaluation-harness (launch_evaluations.sh) and Inspect
# (run_inspect_eval.sh), for these two benchmarks only. Both run the same protocol: a multi-turn
# bash agent loop inside the instance's own container, then the instance's tests on the agent's
# patch (resolved = every FAIL_TO_PASS and PASS_TO_PASS test passes).
#
#   swe_bench      SWE-bench Verified, 500 tasks (swebench/sweb.eval.x86_64.* images).
#   swe_bench_pro  SWE-bench Pro v1, 731 tasks (jefzda/sweap-images:<tag>) -- see "v1 vs V2" below.
#   live_code_bench  LiveCodeBench code generation, the v6 slice by default (--subset): one prompt per
#                  problem, the code scored in a sandbox pool. Loads from ModelScope, so it cannot
#                  share a run with the SWE-bench benchmarks; no --gold, no --sandbox k8s.
#
# EvalScope lives in its own venv (requirements/evalscope-runtime.lock, every package pinned): its
# math-verify pin conflicts with the lm-eval/Inspect environment's antlr4 pin.
#
# Every sample gets its own sandbox container, so this needs a container runtime:
#   --sandbox docker  EvalScope's own path, a local Docker daemon (a dev box / docker launcher).
#   --sandbox k8s     One unprivileged pod per sandbox in the current namespace, through
#                     scripts/common/k8s_sandbox.py (no Docker daemon needed). Needs a ServiceAccount
#                     that can create/get/delete pods and pods/exec. The images are linux/amd64,
#                     so the pods are pinned to amd64 nodes (not Clariden's GH200s).
#   --sandbox opensandbox  One Kata microVM per sandbox through an OpenSandbox server, see
#                     scripts/common/opensandbox_sandbox.py. Needs OPENSANDBOX_API_KEY, no Docker
#                     daemon and no Kubernetes access.
#   Default: k8s when running in a pod, else docker.
#
# Usage:
#   scripts/evalscope/run_evalscope_eval.sh --benchmark <swe_bench|swe_bench_pro|swe_bench,swe_bench_pro> \
#     --model <served model> --api-base-url <url> [options]
#
# Required:
#   --benchmark <b[,b]>        swe_bench, swe_bench_pro (comma-separated for both), or live_code_bench.
#   --model <name>             Served model name at --api-base-url. The model must serve tool
#                               calls (vLLM --enable-auto-tool-choice + parser, sglang
#                               --tool-call-parser) for the default toolcall strategy; else
#                               use --strategy swe_bench_backticks.
#   --api-base-url <url>       OpenAI-compatible endpoint (bare host or /v1 root). Also settable
#                               via API_BASE_URL.
#
# Options:
#   --name <name>              Run name for the work dir (default: derived from --model).
#   --model-id <owner/model>   Write Every Eval Ever records of the complete results when the run is over
#                              (docs/results.md); without it, a notice and no records.
#   --artifacts-dir <path>, --model-serve-id <id>  The run folder is <path>/<id> (scripts/common/artifacts.py).
#   --out-dir <path>          Output dir (default: <run folder>/results/evalscope/<name>). Holds EvalScope's own
#                               outputs (predictions/, reviews/, reports/, logs/) plus summary.json.
#   --sandbox docker|k8s|opensandbox  See above.
#   --sandbox-config <json>    Merged into every sandbox's config, e.g.
#                               '{"memory_limit": "16g", "cpu_limit": 4}' (default 2 CPUs per sandbox;
#                               memory 4g with docker, with k8s an 8g limit over a 4g request, and
#                               8g with opensandbox, since 4g OOM-kills some SWE-bench Pro tests --
#                               see run.py).
#   --agent-network allowlist|public  With --sandbox opensandbox, the agent loop's sandboxes reach
#                               only package indexes (allowlist, the default), not GitHub and the
#                               other hosts that have each task's fix, as SWE-bench's leaderboard
#                               checklist asks; public is open internet. Scoring keeps its network
#                               (configs/agent_allowlists.json).
#   --limit <n>                 A random subset of n samples per benchmark (EvalScope's seed 42: the
#                               same subset on every run); a fraction < 1 is a share of the dataset.
#   --shuffle                   Shuffle the whole dataset, also without --limit (a limit always shuffles).
#   --max-concurrency <n>       Samples in flight at once = sandboxes alive at once (default: 4).
#   --max-steps <n>             Agent loop step cap (default: the benchmark's, 250 for both).
#   --strategy <name>           swe_bench_toolcall (the default, function calling) or
#                               swe_bench_backticks (text-based actions, no tool-call parser needed).
#   --command-timeout <s>       Default timeout for each agent bash command.
#   --temperature V, --top-p V, --top-k V, --min-p V, --repetition-penalty V
#                               Sampling of the model (defaults: configs/sampling_defaults.json,
#                               0.6 / 0.95; 'none' leaves one out). Over --generation-config.
#   --sampling-profile <name>   A profile of the sampling config (e.g. greedy); --sampling-config
#                               <file> reads another file instead.
#   --enable-thinking, --no-enable-thinking, --reasoning-effort <level>
#                               Thinking and reasoning effort of the model (same flags as the other launchers,
#                               scripts/common/thinking.py). Unset: the model's server-side default. They set
#                               EvalScope's reasoning_effort and the chat-template kwargs in extra_body, and win
#                               over --generation-config. Not with --completions (no chat template there).
#   --generation-config <json> Merged over the sampling defaults, e.g.
#                               '{"max_tokens": 8192, "retries": 100, "retry_interval": 60}' (more
#                               patient retries for a rate-limited endpoint; EvalScope's default is 5).
#   --completions               live_code_bench for BASE models: plain text to /v1/completions with the
#                               official base-model prompt (one worked example, no system message, stop at
#                               "###", 2000 tokens) instead of the chat prompt (scripts/evalscope/lcb_base.py).
#   --subset <s[,s]>            live_code_bench: dataset subsets (default v6 = release 6's new
#                               problems; release_v6 = every problem up to v6).
#   --dataset-revision <b>=<sha> Dataset revision for benchmark <b> (repeatable; Hugging Face, and
#                               ModelScope for live_code_bench). All are pinned by default (scripts/evalscope/run.py: BENCHMARKS);
#                               swe_bench_pro's pin is the last v1 commit, see "v1 vs V2" below.
#   --extra-param <key=value>   An EvalScope extra_param for the selected benchmark(s) (repeatable),
#                               e.g. swe_bench_pro's eval_timeout=7200 or swe_bench_pro_repo_path=/path.
#   --api-timeout <s>           Per-request timeout towards the model endpoint.
#   --gold                      Score each instance's reference patch instead of running a model (no
#                               --model/--api-base-url): a check of the scoring pipeline, where every
#                               instance should come out resolved.
#   --wandb-entity <entity>     W&B entity and project to upload the results to (also WANDB_ENTITY,
#   --wandb-project <project>   WANDB_PROJECT; default apertus/e-p-t-pool): one
#                               run named --name, per benchmark its accuracy (share resolved),
#                               n_samples, n_errors and a few sample instances. Uploaded whenever a
#                               W&B key is available and the run finished cleanly (no
#                               evaluation_errors); not for --gold or incomplete runs.
#   --no-wandb                  Don't upload (also WANDB_MODE=disabled).
#   --meta <key=value>, --checkpoint-metadata <file>
#                               Optional arbitrary checkpoint metadata (repeatable --meta; numeric/bool/JSON
#                               values keep their types): persisted to <out-dir>/checkpoint_metadata.json
#                               and logged to W&B (scripts/common/checkpoint_metadata.py).
#
# Environment (keys also from scripts/secrets.env, see scripts/common/secrets.sh):
#   TARGET_API_KEY   key for --api-base-url (default: the CSCS key for that URL,
#                    see scripts/common/secrets.sh).
#   EVALSCOPE_VENV   venv to run from (default: the cached venv of the lock, see
#                    scripts/common/locked_venv.sh). SKIP_INSTALL=1 runs with the current python3 as is.
#                    With EVAL_PREBUILT_ENV=1 (the prebuilt image, containers/Dockerfile.eval) it
#                    must already hold EvalScope: nothing is installed at run time.
#   EVALSCOPE_SWE_BENCH_PRO_REPO  a SWE-bench_Pro-os checkout at EvalScope's pinned commit, used
#                    instead of cloning one into ~/.cache/evalscope (the prebuilt image has one).
#   SANDBOX_K8S_*  --sandbox k8s pod settings (namespace, tolerations, owner pod, pull secret,
#                    ready timeout): see scripts/common/k8s_sandbox.py.
#   OPENSANDBOX_API_KEY  --sandbox opensandbox: key for the OpenSandbox server.
#   OPENSANDBOX_DOMAIN   --sandbox opensandbox: the server (default: Breithorn's Kata endpoint).
#   HF_TOKEN         if the dataset download needs one.
#   WANDB_API_KEY    for the W&B upload (without it, no upload).
#
# SWE-bench_Pro also clones scaleapi/SWE-bench_Pro-os (pinned by EvalScope to ca10a60) for each
# instance's run script and parser, into ~/.cache/evalscope; it needs git and network access.
#
# SWE-bench Pro v1 vs V2: EvalScope implements v1 (731 tasks, jefzda/sweap-images, the v1 run
# scripts). Scale released V2 on 2026-09-22 (642 validated tasks shipped as Harbor tasks, images
# ghcr.io/scaleapi/swe-bench_pro-v2) and made it the dataset's default; v1 scoring against V2 rows
# fails even the reference patches. So this pins the dataset to its last v1 commit -- the scores
# are SWE-bench Pro v1 numbers, not comparable with V2 ones.
#
# Example (smoke test, 2 instances of each):
#   scripts/evalscope/run_evalscope_eval.sh --benchmark swe_bench,swe_bench_pro --model swiss-ai/Apertus-70B-Instruct-2509 \
#     --api-base-url https://api.swissai.svc.cscs.ch/v1 --limit 2 --max-concurrency 2

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

die() { echo "$*" >&2; exit 1; }

usage() {
    sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'
}

BENCHMARK=""
MODEL=""
NAME=""
WORK_DIR=""
SANDBOX=""
GOLD=0
API_BASE_URL=${API_BASE_URL:-""}
NO_WANDB=0
RUN_ARGS=()
EEE_MODEL_ID=""
LAUNCH_SETTINGS=""
CHECKPOINT_META_ARGS=()
CHECKPOINT_METADATA_JSON=""
CHECKPOINT_METADATA_FILE=""
LAUNCH_ARGV=("$@")  # saved with the results (scripts/common/launch_settings.py)

while (( $# > 0 )); do
    case "$1" in
        --benchmark) BENCHMARK=$2; shift 2 ;;
        --model) MODEL=$2; shift 2 ;;
        --name) NAME=$2; shift 2 ;;
        --model-id) EEE_MODEL_ID=$2; shift 2 ;;
        --out-dir) WORK_DIR=$2; shift 2 ;;
        --artifacts-dir) export ARTIFACTS_DIR=$2; shift 2 ;;
        --model-serve-id) export MODEL_SERVE_ID=$2; shift 2 ;;
        --sandbox) SANDBOX=$2; shift 2 ;;
        --api-base-url) API_BASE_URL=$2; shift 2 ;;
        --gold) GOLD=1; shift ;;
        --wandb-entity) WANDB_ENTITY=$2; shift 2 ;;
        --wandb-project) WANDB_PROJECT=$2; shift 2 ;;
        --no-wandb) NO_WANDB=1; shift ;;
        --shuffle|--completions|--enable-thinking|--no-enable-thinking) RUN_ARGS+=("$1"); shift ;;
        --sandbox-config|--limit|--max-concurrency|--max-steps|--strategy|--command-timeout|\
        --generation-config|--dataset-revision|--subset|--extra-param|--api-timeout|--agent-network|\
        --temperature|--top-p|--top-k|--min-p|--repetition-penalty|--sampling-profile|--sampling-config|\
        --reasoning-effort)
            RUN_ARGS+=("$1" "$2"); shift 2 ;;
        --meta|--checkpoint-metadata) CHECKPOINT_META_ARGS+=("$1" "$2"); shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown argument: $1 (see --help)" ;;
    esac
done

[[ -n "$BENCHMARK" ]] || die "Missing --benchmark (swe_bench, swe_bench_pro, live_code_bench). See --help."
IFS=',' read -ra BENCHMARK_LIST <<< "$BENCHMARK"
for b in "${BENCHMARK_LIST[@]}"; do
    [[ "$b" == swe_bench || "$b" == swe_bench_pro || "$b" == live_code_bench ]] \
        || die "Unknown --benchmark '$b' (swe_bench, swe_bench_pro or live_code_bench)."
done
if [[ "$GOLD" == "1" ]]; then
    [[ -z "$MODEL" ]] || die "--gold scores the reference patches; drop --model."
    MODEL_ARGS=(--gold)
else
    [[ -n "$MODEL" ]] || die "Missing --model. See --help."
    [[ -n "$API_BASE_URL" ]] || die "Missing --api-base-url. See --help."
fi

# shellcheck source=scripts/common/secrets.sh
source scripts/common/secrets.sh
# shellcheck source=scripts/common/cache_dirs.sh
source scripts/common/cache_dirs.sh
# shellcheck source=scripts/common/wandb.sh
source scripts/common/wandb.sh
if (( NO_WANDB )); then
    wandb_setup "--no-wandb"
elif [[ "$GOLD" == "1" ]]; then
    wandb_setup "--gold: reference patches, not a model"
else
    wandb_setup || exit 1
fi

if [[ -z "$SANDBOX" ]]; then
    [[ -f /var/run/secrets/kubernetes.io/serviceaccount/token ]] && SANDBOX=k8s || SANDBOX=docker
fi
[[ "$SANDBOX" == docker || "$SANDBOX" == k8s || "$SANDBOX" == opensandbox ]] ||
    die "--sandbox must be docker, k8s or opensandbox, got: $SANDBOX"
if [[ "$SANDBOX" == opensandbox ]]; then
    [[ -n "${OPENSANDBOX_API_KEY:-}" ]] || die "--sandbox opensandbox needs OPENSANDBOX_API_KEY (environment or scripts/secrets.env)"
    export OPENSANDBOX_API_KEY
fi
if (( ${#CHECKPOINT_META_ARGS[@]} > 0 )); then
    CHECKPOINT_METADATA_JSON=$(python3 -m scripts.common.checkpoint_metadata --format json "${CHECKPOINT_META_ARGS[@]}") || exit 1
fi

NAME=${NAME:-$(echo "${MODEL:-gold}" | tr '/: ' '---')}
ARTIFACTS_OUT=$(python3 -m scripts.common.artifacts "${MODEL:-gold}") || exit 1
eval "$ARTIFACTS_OUT"
WORK_DIR=${WORK_DIR:-"$RUN_DIR/results/evalscope/$NAME"}

if [[ "$GOLD" != "1" ]]; then
    # Same /v1 normalization as run_inspect_eval.sh.
    if [[ "$API_BASE_URL" != */v1 && "$API_BASE_URL" != */v1/ ]]; then
        API_BASE_URL="${API_BASE_URL%/}/v1"
    fi
    MODEL_ARGS=(--model "$MODEL" --api-base-url "${API_BASE_URL%/}")
fi

export EVALSCOPE_API_KEY="${TARGET_API_KEY:-$(serving_key "$API_BASE_URL")}"
# shellcheck source=scripts/common/preflight.sh
source scripts/common/preflight.sh
preflight_done
# Not for --gold: the reference patches are no model's result.
[[ "$GOLD" == "1" ]] || LAUNCH_SETTINGS=$(python3 -m scripts.common.launch_settings --out-dir "$WORK_DIR" \
    --framework evalscope --tasks "$BENCHMARK" --launcher scripts/evalscope/run_evalscope_eval.sh \
    -- ${LAUNCH_ARGV[@]+"${LAUNCH_ARGV[@]}"}) || exit 1
if [[ -n "$CHECKPOINT_METADATA_JSON" ]]; then
    CHECKPOINT_METADATA_FILE=$(python3 -m scripts.common.checkpoint_metadata \
        --from-json "$CHECKPOINT_METADATA_JSON" --out-dir "$WORK_DIR" --format path) || exit 1
fi

if [[ "${SKIP_INSTALL:-0}" == "1" ]]; then
    PY=python3
    echo "SKIP_INSTALL=1: running with $(command -v python3) as is (no venv, no install)"
elif [[ "${EVAL_PREBUILT_ENV:-0}" == "1" ]]; then
    PY="${EVALSCOPE_VENV:-}/bin/python"
    [[ -n "${EVALSCOPE_VENV:-}" && -x "$PY" ]] ||
        die "EVAL_PREBUILT_ENV=1 but EVALSCOPE_VENV (${EVALSCOPE_VENV:-unset}) has no bin/python:" \
            "this image has no EvalScope environment, and a prebuilt image installs nothing at run time."
    echo "EVAL_PREBUILT_ENV=1: using $EVALSCOPE_VENV (no install)"
else
    if [[ -z "${EVALSCOPE_VENV:-}" ]]; then
        # shellcheck source=scripts/common/locked_venv.sh
        source scripts/common/locked_venv.sh
        locked_venv requirements/evalscope-runtime.lock 3.11 ||
            die "Installing requirements/evalscope-runtime.lock failed."
        EVALSCOPE_VENV=$LOCKED_VENV
    fi
    PY="$EVALSCOPE_VENV/bin/python"
    [[ -x "$PY" ]] || die "EVALSCOPE_VENV=$EVALSCOPE_VENV has no bin/python"
fi

mkdir -p "$WORK_DIR"
# Written at the end of the run: one left by an earlier run here must not be taken (and
# uploaded) for this one's.
rm -f "$WORK_DIR/summary.json"
CMD=("$PY" -m scripts.evalscope.run --benchmark "$BENCHMARK" "${MODEL_ARGS[@]}"
     --out-dir "$WORK_DIR" --sandbox "$SANDBOX"
     ${RUN_ARGS[@]+"${RUN_ARGS[@]}"})
echo "Running: ${CMD[*]}"
# In the background with SIGTERM passed on (e.g. the sbatch's time-limit signal), so the
# runner and its sandboxes stop instead of bash exiting at once and leaving them running.
"${CMD[@]}" &
RUN_PID=$!
trap 'kill -TERM "$RUN_PID" 2>/dev/null || true' TERM INT
STATUS=0
wait "$RUN_PID" || STATUS=$?
# wait returns early (status > 128) when the trap fires; wait for the runner to finish stopping.
while kill -0 "$RUN_PID" 2>/dev/null; do wait "$RUN_PID" || STATUS=$?; done
trap - TERM INT
echo ""
if (( STATUS == 143 )); then
    echo "The run was stopped: not uploading its partial scores ($WORK_DIR)." >&2
    exit $STATUS
fi
if [[ ! -f "$WORK_DIR/summary.json" ]]; then
    echo "No $WORK_DIR/summary.json: the run did not finish (exit $STATUS), nothing to upload." >&2
    exit $STATUS
fi
echo "Done. Scores and run metadata: $WORK_DIR/summary.json"

# shellcheck source=scripts/common/eee_export.sh
source scripts/common/eee_export.sh
eee_export "$PY"

if (( WANDB_UPLOAD )); then
    if (( STATUS != 0 )); then
        echo "Skipping W&B upload because the run is incomplete (exit $STATUS; see $WORK_DIR/summary.json)." >&2
    else
        UPLOAD_CMD=("$PY" -m scripts.results.update_wandb_evalscope --entity "$WANDB_ENTITY"
                    --project "$WANDB_PROJECT" --name "$NAME" --out-dir "$WORK_DIR")
        [[ -n "$CHECKPOINT_METADATA_FILE" ]] && UPLOAD_CMD+=(--checkpoint-metadata "$CHECKPOINT_METADATA_FILE")
        echo ""
        echo "Uploading results to wandb"
        echo "Running: ${UPLOAD_CMD[*]}"
        "${UPLOAD_CMD[@]}"
    fi
fi
exit $STATUS
