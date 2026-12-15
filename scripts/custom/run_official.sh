#!/bin/bash
# run_official.sh - Run a benchmark with its authors' own code, from a pinned checkout (requirements/<name>_official.commit)
# in its own locked environment (requirements/<name>-official.lock), against a served model:
#
#   hle_diamond         centerforaisafety/hle hle_eval/run_model_predictions.py + run_judge_results.py on cais/hle-diamond,
#                       text-only (scripts/custom/official/hle.py); the judge is OFFICIAL_JUDGE_MODEL at OFFICIAL_JUDGE_BASE_URL
#   gpqa_diamond        idavidrein/gpqa baselines (zero_shot_chain_of_thought: their prompt, two calls, answer parsing,
#                       seed-0 choice shuffle, dataset.zip; scripts/custom/official/gpqa.py), --epochs repeats (default 4)
#   scicode_verified    SciCode-Verified in AMD's setup (the suite default for SciCode): EvalScope's scicode_verified adapter
#                       (PR #1978, 701e8ea), with background, official prompts, grading_envs=or, --epochs = repeats (4),
#                       code graded in bubblewrap (scripts/custom/official/scicode_verified.py); resumable
#   scicode             (original, opt-in) scicode-bench/SciCode eval/inspect_ai/scicode.py (its own Inspect task, test split), test cases run
#                       with the environment's python against test_data.h5 (SCICODE_H5, else inspect_evals' cached copy)
#   critpt              CritPt-Benchmark/CritPt critpt_generate (config multiturn_without_answer_without_tool, the 70 test
#                       challenges; scripts/custom/official/critpt.py); graded only with CRITPT_API_KEY
#   labbench_<subset>   Future-House/LAB-Bench labbench.Evaluator + OpenAIZeroShotAgent, subset litqa2, suppqa, dbqa,
#                       protocolqa, seqqa or cloningscenarios (scripts/custom/official/labbench.py)
#
# Usage: bash scripts/custom/run_official.sh --benchmark B --model M --api-base-url URL [--limit N]
#          [--sampling-profile P] [--reasoning-effort E] [--max-tokens N] [--epochs N] [--out-dir D]
#          [--artifacts-dir D --model-serve-id ID] [--model-id ID] [--no-wandb | --wandb-project P]
# Results: <out-dir>/summary.json and the benchmark's own files; one OFFICIAL_<BENCH> line with the summary in the log.
# No W&B upload (--wandb-project is accepted and ignored). The suites call it as framework `official`.
set -euo pipefail
CALLER_DIR=$PWD
# Paths given on the command line are the caller's: made absolute before the cd below, so the run folder and the
# `latest` / summary.json links that name it never depend on the working directory (CPTL-415 review).
abspath() { realpath -ms -- "$([[ "$1" == /* ]] && echo "$1" || echo "$CALLER_DIR/$1")"; }
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
die() { echo "$*" >&2; exit 1; }

BENCH=""; MODEL=""; API_BASE_URL=${API_BASE_URL:-""}; WORKDIR=""; LIMIT=""; PROFILE=""; EFFORT=""; MAX_TOKENS=""; EPOCHS=""
while (( $# > 0 )); do
    case "$1" in
        --benchmark) BENCH=$2; shift 2 ;;
        --model) MODEL=$2; shift 2 ;;
        --api-base-url) API_BASE_URL=$2; shift 2 ;;
        --out-dir) WORKDIR=$(abspath "$2"); shift 2 ;;
        --artifacts-dir) ARTIFACTS_DIR=$(abspath "$2"); export ARTIFACTS_DIR; shift 2 ;;
        --model-serve-id) export MODEL_SERVE_ID=$2; shift 2 ;;
        --limit) LIMIT=$2; shift 2 ;;
        --sampling-profile) PROFILE=$2; shift 2 ;;
        --reasoning-effort) EFFORT=$2; shift 2 ;;
        --max-tokens) MAX_TOKENS=$2; shift 2 ;;
        --epochs) EPOCHS=$2; shift 2 ;;
        --model-id) shift 2 ;;
        --wandb-project|--wandb-entity) shift 2 ;;
        --no-wandb) shift ;;
        -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "Unknown argument: $1 (see --help)" ;;
    esac
done
[[ -z "${ARTIFACTS_DIR:-}" ]] || { ARTIFACTS_DIR=$(abspath "$ARTIFACTS_DIR"); export ARTIFACTS_DIR; }
[[ -n "$BENCH" && -n "$MODEL" && -n "$API_BASE_URL" ]] || die "Need --benchmark, --model and --api-base-url (see --help)."
[[ "$API_BASE_URL" == */v1 || "$API_BASE_URL" == */v1/ ]] || API_BASE_URL="${API_BASE_URL%/}/v1"
case "$BENCH" in
    hle_diamond) NAME=hle ;;
    gpqa_diamond) NAME=gpqa ;;
    scicode) NAME=scicode ;;
    scicode_verified) NAME=scicode-verified ;;
    critpt) NAME=critpt ;;
    labbench_*) NAME=labbench
        case "${BENCH#labbench_}" in
            litqa2) SUBSET=LitQA2 ;; suppqa) SUBSET=SuppQA ;; dbqa) SUBSET=DbQA ;; protocolqa) SUBSET=ProtocolQA ;;
            seqqa) SUBSET=SeqQA ;; cloningscenarios) SUBSET=CloningScenarios ;;
            *) die "LAB-Bench subset must be one of litqa2 suppqa dbqa protocolqa seqqa cloningscenarios (text-only)" ;;
        esac ;;
    *) die "--benchmark must be hle_diamond, gpqa_diamond, scicode_verified, scicode, critpt or labbench_<subset>" ;;
esac
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

ARTIFACTS_OUT=$(python3 -m scripts.common.artifacts "$MODEL") || exit 1
eval "$ARTIFACTS_OUT"
BASE_DIR=$(abspath "${WORKDIR:-"$RUN_DIR/results/official/$BENCH"}")
source scripts/common/secrets.sh
export HF_TOKEN=${HF_TOKEN:-}
export TARGET_API_KEY="${TARGET_API_KEY:-$(serving_key "$API_BASE_URL")}"
TARGET_API_KEY=${TARGET_API_KEY:-local}   # a server of our own takes any key; the clients refuse an empty one
source scripts/common/cache_dirs.sh 2>/dev/null || true
if [[ "$BENCH" == hle_diamond ]]; then
    : "${OFFICIAL_JUDGE_BASE_URL:?hle_diamond needs OFFICIAL_JUDGE_BASE_URL (the judge server; the suite row sets it from --judge-url)}"
    : "${OFFICIAL_JUDGE_MODEL:?hle_diamond needs OFFICIAL_JUDGE_MODEL}"
fi
source scripts/common/preflight.sh
preflight_done   # a serving job's preflight stops here, before anything is installed or fetched
# A fresh folder per run (CPTL-415 review): the authors' scripts reuse what they find in their output folder (HLE's
# answers and judgements, CritPt's submissions with skip_if_exists, SciCode's per-step pass/fail logs), so a rerun into
# the same folder could score old outputs. OFFICIAL_RESUME_DIR=<an earlier run folder> continues that one run instead.
# SciCode's scorer keys its per-step verdicts by model and step, not by epoch: a second epoch would inherit the first
# epoch's verdicts. The suite runs one epoch; more are refused, and Inspect is given --epochs 1 explicitly so an
# INSPECT_EVAL_EPOCHS in the environment cannot add epochs either.
# OFFICIAL_SAMPLE_IDS=<id,id,...> runs only those SciCode problems (a shard: a full run does not fit some job time
# limits, and SciCode cannot resume); the shard is complete only with exactly those problems scored.
SAMPLE_IDS=${OFFICIAL_SAMPLE_IDS:-}
# OFFICIAL_CONCURRENCY=N: requests in flight per benchmark (default 64 each). Lower it when several benchmarks share one
# server inside a short job: each sequence then decodes fast enough that a long reply finishes within the job.
CONC=${OFFICIAL_CONCURRENCY:-$([[ "$BENCH" == scicode_verified ]] && echo 128 || echo 64)}   # AMD's --eval-batch-size 128
[[ "$CONC" =~ ^[1-9][0-9]*$ ]] || die "OFFICIAL_CONCURRENCY must be a positive integer"
[[ -z "$SAMPLE_IDS" || "$BENCH" == scicode ]] || die "OFFICIAL_SAMPLE_IDS is for scicode only"
[[ -z "$SAMPLE_IDS" || -z "$LIMIT" ]] || die "give OFFICIAL_SAMPLE_IDS or --limit, not both"
[[ "$BENCH" != scicode || -z "$EPOCHS" || "$EPOCHS" == 1 ]] || die "scicode runs one epoch only (its verdicts are not kept per epoch): got --epochs $EPOCHS"
if [[ -n "${OFFICIAL_RESUME_DIR:-}" ]]; then
    OFFICIAL_RESUME_DIR=$(abspath "$OFFICIAL_RESUME_DIR")
    [[ -d "$OFFICIAL_RESUME_DIR" ]] || die "OFFICIAL_RESUME_DIR=$OFFICIAL_RESUME_DIR is not a folder"
    # SciCode cannot resume consistently: its solver generates every step again and overwrites the code, while its
    # scorer keeps the old per-step verdict, so new code would be paired with an old pass/fail
    [[ "$BENCH" != scicode ]] || die "OFFICIAL_RESUME_DIR is refused for scicode (new code would get old verdicts): start a fresh run"
    WORKDIR=$OFFICIAL_RESUME_DIR
else
    WORKDIR="$BASE_DIR/run-$(date +%Y%m%dT%H%M%S)-${SLURM_JOB_ID:-$$}"
    [[ ! -e "$WORKDIR" ]] || die "$WORKDIR exists already"
fi
mkdir -p "$WORKDIR"
ln -sfn "$WORKDIR" "$BASE_DIR/last_attempt"   # `latest` and summary.json move only when a run succeeds (finish)

# The run's request settings: the sampling profile (configs/sampling_defaults.json, framework `official`), the
# thinking effort and the reply cap, as one JSON object of chat-completion fields.
SAMPLING=$(python3 -m scripts.common.sampling --framework official ${PROFILE:+--profile "$PROFILE"} --format json)
REQUEST=$(python3 -c '
import json, sys
r = json.loads(sys.argv[1])
if sys.argv[2]: r["reasoning_effort"] = sys.argv[2]
if sys.argv[3]: r["max_tokens"] = int(sys.argv[3])
print(json.dumps(r))' "$SAMPLING" "$EFFORT" "$MAX_TOKENS")
echo "official $BENCH: model $MODEL at $API_BASE_URL, request $REQUEST${LIMIT:+, limit $LIMIT}, out $WORKDIR"

# shellcheck source=scripts/common/locked_venv.sh
source scripts/common/locked_venv.sh
locked_venv "requirements/$NAME-official.lock" 3.11 || die "Installing requirements/$NAME-official.lock failed."
# shellcheck source=scripts/common/pinned_repo.sh
source scripts/common/pinned_repo.sh
read -r REPO COMMIT < <(grep -v '^#' "requirements/${NAME}_official.commit")
CHECKOUT="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/official-$NAME-$$"
pinned_checkout "$REPO" "$COMMIT" "$CHECKOUT" || die "Fetching $REPO@$COMMIT failed."
finish() {   # a successful run becomes the benchmark folder's `latest`; a failed one does not
    local rc=$?
    rm -rf "$CHECKOUT"
    if (( rc == 0 )) && [[ -f "$WORKDIR/summary.json" ]] && ! grep -q '"graded": false' "$WORKDIR/summary.json"; then
        # One atomic switch publishes a run: `latest` is replaced by rename (mv -T of a fresh link), and summary.json
        # is a fixed link through it, so the two can never name different runs, also when runs finish concurrently.
        local tmp="$BASE_DIR/.latest.$BASHPID.$RANDOM" tmps="$BASE_DIR/.summary.$BASHPID.$RANDOM"
        ln -sfn "$WORKDIR" "$tmp" && mv -T "$tmp" "$BASE_DIR/latest"
        ln -sfn latest/summary.json "$tmps" && mv -T "$tmps" "$BASE_DIR/summary.json"   # the same fixed link every time
    elif (( rc == 0 )) && [[ -f "$WORKDIR/summary.json" ]]; then
        echo "generation complete, not graded yet: $WORKDIR becomes $BASE_DIR/latest when its grading phase has graded it"
    else
        echo "run failed (exit $rc): $BASE_DIR/latest and summary.json still name the last successful run; this run is $WORKDIR (last_attempt)" >&2
    fi
}
trap finish EXIT
PY="$LOCKED_VENV/bin/python"
export PATH="$LOCKED_VENV/bin:$PATH"   # SciCode's scorer runs the test cases with `python`
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

case "$BENCH" in
    hle_diamond)
        : "${OFFICIAL_JUDGE_BASE_URL:?hle_diamond needs OFFICIAL_JUDGE_BASE_URL (the judge server; the suite row sets it from --judge-url)}"
        : "${OFFICIAL_JUDGE_MODEL:?hle_diamond needs OFFICIAL_JUDGE_MODEL}"
        "$PY" -m scripts.custom.official.hle --checkout "$CHECKOUT" --model "$MODEL" --api-base-url "$API_BASE_URL" \
            --api-key "$TARGET_API_KEY" --num-workers "$(( CONC > 1 ? CONC : 2 ))" --judge-model "$OFFICIAL_JUDGE_MODEL" --judge-base-url "$OFFICIAL_JUDGE_BASE_URL" \
            --judge-api-key "$(k=$(serving_key "$OFFICIAL_JUDGE_BASE_URL"); echo "${k:-local}")" --out-dir "$WORKDIR" ${LIMIT:+--limit "$LIMIT"} \
            ${MAX_TOKENS:+--max-tokens "$MAX_TOKENS"} --request-json "$(python3 -c 'import json,sys; r=json.loads(sys.argv[1]); r.pop("max_tokens",None); print(json.dumps(r))' "$REQUEST")" ;;
    scicode)
        H5=${SCICODE_H5:-${XDG_CACHE_HOME:-$HOME/.cache}/inspect_evals/scicode/data/test_data.h5}
        [[ -s "$H5" ]] || die "SciCode needs test_data.h5 (SCICODE_H5; inspect_evals' scicode task downloads it to $H5)"
        export OFFICIAL_BASE_URL=$API_BASE_URL OFFICIAL_API_KEY=$TARGET_API_KEY
        # the checkout's src/ first, as the README's editable install: the built wheel leaves out scicode.utils
        export PYTHONPATH="$CHECKOUT/src:$PYTHONPATH"
        # the scorer runs each generated test script with `python` from PATH: a bwrap sandbox (scripts/custom/official/
        # sandbox_bin/python: read-only filesystem, no network); checked here so a missing sandbox fails before generating
        # the sandbox gets only the SciCode package (its PYTHONPATH) and the test data: not this checkout (secrets.env)
        export OFFICIAL_REAL_PYTHON="$PY" OFFICIAL_SANDBOX_PYTHONPATH="$CHECKOUT/src" OFFICIAL_SANDBOX_RO="$H5"
        export PATH="$PWD/scripts/custom/official/sandbox_bin:$PATH"
        # python -P: the folder holds the authors' scicode.py task file, which would shadow the scicode package
        (cd "$CHECKOUT/eval/inspect_ai" && python -P -c "import scicode.parse.parse") \
            || die "the SciCode test sandbox does not run here (bwrap; see sandbox_bin/python)"
        # isolation self-test, every run: a marker planted in this checkout and its secrets.env must be invisible to
        # code in the sandbox, from the scorer's working directory, before any generated code runs
        REPO_DIR=$PWD MARKER="$PWD/.sandbox_probe_$$"
        touch "$MARKER"
        PROBE=0
        (cd "$CHECKOUT/eval/inspect_ai" && python -P -c "import os, sys
seen = [p for p in sys.argv[1:] if os.path.exists(p)]
print('sandbox probe: visible', seen) if seen else None
sys.exit(1 if seen else 0)" "$MARKER" "$REPO_DIR/scripts/secrets.env" "$REPO_DIR") || PROBE=$?
        rm -f "$MARKER"
        (( PROBE == 0 )) || die "the SciCode sandbox can see this checkout (marker or secrets.env): refusing to run generated code"
        echo "sandbox probe: this checkout, its secrets.env and a planted marker are invisible to the sandboxed code"
        GEN=$(python3 -c '
import json, sys
r = json.loads(sys.argv[1]); out = []
for k, flag in (("temperature", "--temperature"), ("top_p", "--top-p"), ("reasoning_effort", "--reasoning-effort"), ("max_tokens", "--max-tokens")):
    if k in r: out += [flag, str(r[k])]
print(" ".join(out))' "$REQUEST")
        # shellcheck disable=SC2086
        (cd "$CHECKOUT/eval/inspect_ai" && "$LOCKED_VENV/bin/inspect" eval scicode.py --model "openai-api/official/$MODEL" \
            -T split=test -T with_background=False -T "h5py_file=$H5" -T "output_dir=$WORKDIR/code" --log-dir "$WORKDIR/logs" \
            --epochs 1 ${LIMIT:+--limit "$LIMIT"} ${SAMPLE_IDS:+--sample-id "$SAMPLE_IDS"} --max-connections "$CONC" --no-fail-on-error --display plain $GEN) \
            2>&1 | tee "$WORKDIR/inspect.log"   # kept: the solver reports failed generations only on stdout
        "$PY" -m scripts.custom.official.scicode_summary "$WORKDIR" --expected "${LIMIT:-65}" --epochs 1 ${SAMPLE_IDS:+--ids "$SAMPLE_IDS"}
        ;;
    scicode_verified)
        # Grading: OFFICIAL_SCV_SANDBOX=opensandbox (the default with OPENSANDBOX_API_KEY set: the adapter's own image,
        # amd64, on OpenSandbox; requirements/scicode-verified_image.ref; scripts/custom/official/scicode_verified_osb.py)
        # or bwrap (the default without it: the image's two environments as locked venvs, in bubblewrap here)
        SCV_SANDBOX=${OFFICIAL_SCV_SANDBOX:-$([[ -n "${OPENSANDBOX_API_KEY:-}" ]] && echo opensandbox || echo bwrap)}
        SCV_ARGS=(--sandbox "$SCV_SANDBOX")
        if [[ "$SCV_SANDBOX" == bwrap ]]; then
            locked_venv requirements/scicode-verified-grading-2024.lock "3.11.*" ||   # exactly the image's Python
                die "Installing the 2024 grading environment failed."
            SCV_ARGS+=(--env2024 "$LOCKED_VENV/bin/python")
            locked_venv requirements/scicode-verified-grading-2025.lock "3.12.*" || die "Installing the 2025 grading environment failed."
            SCV_ARGS+=(--env2025 "$LOCKED_VENV/bin/python")
            export OFFICIAL_BWRAP_DIR=${OFFICIAL_BWRAP_DIR:-${EVAL_ENV_CACHE_ROOT:-${SCRATCH:-${XDG_CACHE_HOME:-$HOME/.cache}}/evals-post-train/eval-envs}/bwrap-host}
        else
            [[ -n "${OPENSANDBOX_API_KEY:-}" ]] || die "OFFICIAL_SCV_SANDBOX=opensandbox needs OPENSANDBOX_API_KEY"
            export OPENSANDBOX_API_KEY   # to the pool's client only: it never goes into a pod (scicode_verified_osb.py)
            [[ -z "${GHCR_TOKEN:-}" ]] || export GHCR_USERNAME GHCR_TOKEN   # a private ghcr.io image: pull credentials
            SCV_ARGS+=(--pods "${OFFICIAL_SCV_PODS:-64}")
        fi
        export EVALSCOPE_CACHE=${EVALSCOPE_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/evalscope} MODELSCOPE_CACHE=${MODELSCOPE_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/modelscope}
        # Phases (OFFICIAL_SCV_PHASE):
        #   handoff  the default with OpenSandbox: generate here and grade on the fly on the pods; when the last
        #            prediction is saved, this job ends and scicode_verified_grade.sbatch grades what is left
        #   split    generate here, then all the grading in scicode_verified_grade.sbatch
        #   all      generate and grade here, to the end (the default with bubblewrap)
        #   generate / grade   one phase (grade: the saved predictions of OFFICIAL_RESUME_DIR only)
        # The run becomes `latest` once graded. A problem's steps are graded in parallel (scicode_verified_phases.py).
        SCV_PHASE=${OFFICIAL_SCV_PHASE:-$([[ "$SCV_SANDBOX" == opensandbox ]] && echo handoff || echo all)}
        "$PY" -m scripts.custom.official.scicode_verified --model "$MODEL" --api-base-url "$API_BASE_URL" \
            --api-key "$TARGET_API_KEY" --out-dir "$WORKDIR" "${SCV_ARGS[@]}" --phase "${SCV_PHASE/split/generate}" \
            --repeats "${EPOCHS:-4}" ${LIMIT:+--limit "$LIMIT"} --concurrency "$CONC" --request-json "$REQUEST"
        if [[ "$SCV_PHASE" == split || "$SCV_PHASE" == handoff ]] && grep -q '"graded": false' "$WORKDIR/summary.json"; then
            # the real sbatch: inside a direct-serving job, PATH's sbatch runs a script in place (inline_slurm)
            SCV_SBATCH=${OFFICIAL_SCV_SBATCH:-/usr/bin/sbatch}
            GRADE_JOB=$(cat "$WORKDIR/grade_job" 2>/dev/null || true)
            if [[ -n "$GRADE_JOB" ]] && squeue -h -j "$GRADE_JOB" 2>/dev/null | grep -q .; then
                echo "official scicode_verified: grading job $GRADE_JOB for $WORKDIR is already queued or running"
            else
                # shellcheck disable=SC2086  # the extra sbatch options are word-split on purpose
                GRADE_JOB=$("$SCV_SBATCH" --parsable ${OFFICIAL_SCV_GRADE_SBATCH_ARGS:--A infra01 -p highprio --qos highprio2} \
                    --output "$WORKDIR/grade-%j.log" scripts/custom/official/scicode_verified_grade.sbatch \
                    "$PWD" "$WORKDIR" "$BASE_DIR") || die "Submitting the grading job failed."
                echo "$GRADE_JOB" > "$WORKDIR/grade_job"
                echo "official scicode_verified: predictions complete; grading job $GRADE_JOB submitted for what is not graded yet (log $WORKDIR/grade-$GRADE_JOB.log)"
            fi
        fi ;;
    critpt)
        export OFFICIAL_BASE_URL=$API_BASE_URL OFFICIAL_API_KEY=$TARGET_API_KEY
        "$PY" -m scripts.custom.official.critpt --checkout "$CHECKOUT" --model "$MODEL" --out-dir "$WORKDIR" \
            --epochs "${EPOCHS:-5}" ${LIMIT:+--limit "$LIMIT"} --max-connections "$CONC" --generate-json "$REQUEST" ;;
    gpqa_diamond)
        "$PY" -m scripts.custom.official.gpqa --checkout "$CHECKOUT" --model "$MODEL" --api-base-url "$API_BASE_URL" \
            --api-key "$TARGET_API_KEY" --out-dir "$WORKDIR" --epochs "${EPOCHS:-4}" ${LIMIT:+--limit "$LIMIT"} --workers "$CONC" \
            --request-json "$REQUEST" ;;
    labbench_*)
        export OPENAI_BASE_URL=$API_BASE_URL OPENAI_API_KEY=$TARGET_API_KEY
        "$PY" -m scripts.custom.official.labbench --checkout "$CHECKOUT" --subset "$SUBSET" --model "$MODEL" \
            --out-dir "$WORKDIR" ${LIMIT:+--limit "$LIMIT"} --n-threads "$CONC" --request-json "$REQUEST" ;;
esac
