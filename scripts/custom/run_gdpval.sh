#!/bin/bash
#
# run_gdpval.sh - Run GDPval-AA v2 (https://artificialanalysis.ai/evaluations/gdpval-aa) against
# a model with Artificial Analysis's protocol, through Stirrup (AA's own open-source agent
# harness, github.com/ArtificialAnalysis/Stirrup). NOT the same as this repo's
# inspect_evals/gdpval (docs/inspect-ai.md): that's a narrower, independent port with a different
# (bash/python-in-Docker, no web) tool surface; this script drives Stirrup, matching AA's stated
# protocol tools (Web Fetch, Web Search, View Image, Code Exec, Finish, Abandon Task).
#
# Protocol (AA's methodology page): the full 220-task openai/gdpval gold set, 1 generation per
# task, up to 250 turns, a code-exec sandbox (E2B by default, matching AA's real protocol; see
# --sandbox-backend below for the cheaper, non-isolated alternative). GRADING here is a proxy, not AA's real cross-model Elo
# (that needs their whole comparison pool, not reproducible standalone): a win/tie/loss rate
# from pairwise comparisons between the model's own deliverable and each task's human-expert
# reference deliverable, judged by whichever of a 3-provider judge panel (OpenAI/Google/
# Anthropic) has credentials configured.
#
# The model under test is reached the same way run_inspect_eval.sh reaches its model:
# --api-base-url wraps --model as an OpenAI-compatible endpoint; without it, --model is passed
# straight through Stirrup's OpenAI-SDK client (needs its own OPENAI_API_KEY).
#
# Usage:
#   scripts/custom/run_gdpval.sh --model <model> [--api-base-url <url>] [options]
#
# Required:
#   --model <model>             Model under test.
#
# Options:
#   --api-base-url <url>        OpenAI-compatible endpoint serving --model. Reads the key from
#                               TARGET_API_KEY (default: CSCS_SERVING_API; both also from
#                               scripts/secrets.env, as in run_inspect_eval.sh).
#   --limit <n>              Restrict to the first n tasks (default: 220, AA's full set;
#                               smoke-test with a small number). Ignored when --task-ids is given.
#   --task-ids <id1 id2 ...>    Exactly these space-separated openai/gdpval task_ids, instead of
#                               --limit.
#   --max-turns <n>              Max agent turns per task (default: 250, AA's protocol).
#   --max-concurrency <n>        Parallel tasks (default: 4).
#   --sandbox-backend <name>    "e2b" (default here -- AA's real protocol; isolated, real
#                               per-second cost, needs E2B_API_KEY), "opensandbox" (a Kata
#                               microVM per task on an OpenSandbox server, isolated, needs
#                               OPENSANDBOX_API_KEY; scripts/custom/gdpval_opensandbox.py) or "local"
#                               (free plain subprocess, NOT isolated from the agent's own
#                               generated code).
#   --e2b-template <name>       E2B sandbox template (default: code-interpreter-v1).
#   --opensandbox-image <ref>   Image for --sandbox-backend opensandbox (default: E2B's public
#                               code-interpreter image, pinned by digest, the same libraries as
#                               code-interpreter-v1).
#   --enable-thinking, --no-enable-thinking, --reasoning-effort <level>
#                               Thinking and reasoning effort of the model under test (same flags as the other
#                               launchers, scripts/common/thinking.py): the client's reasoning_effort plus the
#                               chat-template kwargs in the request's extra_body. Unset: the model's server-side
#                               default. The judges never get them.
#   --out-dir <path>            Scratch dir for generated deliverables (default: <run folder>/
#                               results/gdpval/<job id or timestamp> when --artifacts-dir,
#                               --model-serve-id or SLURM_JOB_ID is set, else a temp dir under /tmp).
#   --artifacts-dir <path>, --model-serve-id <id>
#                               The run folder is <path>/<id> (scripts/common/artifacts.py).
#   --name <name>               W&B run name (default: derived from --model).
#   --model-id <owner/model>    Write Every Eval Ever records of a complete graded run when over
#                               (docs/results.md); without it, a notice and no records.
#   --wandb-entity <entity>, --wandb-project <project>
#                               W&B destination (default: apertus/e-p-t-pool when WANDB_API_KEY
#                               is set and the run is graded).
#   --no-wandb                  Skip W&B upload (also WANDB_MODE=disabled).
#   --wandb-traces              Also attach gdpval_result.json gzipped as a W&B trace artifact.
#   --judge-base-url <url>      OpenAI-compatible endpoint serving the pairwise judge (e.g. a
#                               self-hosted vLLM judge or CSCS gateway; /v1 added if missing).
#                               Requires --judge-model. Key comes from GDPVAL_JUDGE_API_KEY or
#                               JUDGE_API_KEY (CSCS gateways use their key; other endpoints
#                               default to "local" without leaking CSCS_SERVING_API). When set,
#                               grades solely against this endpoint instead of the cloud panel.
#   --judge-model <model>       Served model name at --judge-base-url (or GDPVAL_JUDGE_MODEL).
#   --meta <key=value>, --checkpoint-metadata <file>
#                               Optional arbitrary checkpoint metadata (repeatable --meta; numeric/bool/JSON
#                               values keep their types): persisted to <out-dir>/checkpoint_metadata.json
#                               (scripts/common/checkpoint_metadata.py).
#   --no-grade                  Skip pairwise grading even if judge credentials or --judge-base-url
#                               are set -- deliverables are still generated.
#
# Environment variables:
#   E2B_API_KEY                 Required when --sandbox-backend e2b (the default).
#   OPENSANDBOX_API_KEY          Required when --sandbox-backend opensandbox.
#   OPENSANDBOX_DOMAIN           --sandbox-backend opensandbox: the server (default: Breithorn's
#                               Kata endpoint).
#   BRAVE_API_KEY                Optional: web-search tool. Web-fetch works without it; missing
#                               this is a tracked protocol deviation, not a refusal.
#   GDPVAL_JUDGE_BASE_URL, GDPVAL_JUDGE_MODEL, GDPVAL_JUDGE_API_KEY (or JUDGE_API_KEY)
#                               Self-hosted / OpenAI-compatible judge endpoint (overridden by
#                               --judge-base-url and --judge-model).
#   GDPVAL_JUDGE_OPENAI_MODEL/_API_KEY, GDPVAL_JUDGE_GOOGLE_MODEL/_API_KEY,
#   GDPVAL_JUDGE_ANTHROPIC_MODEL/_API_KEY   Cloud judge panel (used when --judge-base-url is not
#                               set; need at least one MODEL+KEY pair to grade at all; ungraded
#                               deliverables are still written).
#
# Results: one directory per task under <workdir>/gdpval_runs/<task_id>/ (every deliverable
# file the agent produced), a printed win/tie/loss summary once grading completes (or a note
# that no judge credentials were configured), and a structured <workdir>/gdpval_result.json
# (status/results/samples/error).
#
# Example (smoke test, free local sandbox, no grading credentials):
#   scripts/custom/run_gdpval.sh --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B \
#     --api-base-url https://api.swissai.svc.cscs.ch/v1 --sandbox-backend local --limit 1

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

die() { echo "$*" >&2; exit 1; }

usage() {
    sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'
}

MODEL=""
API_BASE_URL=${API_BASE_URL:-""}
JUDGE_BASE_URL=${GDPVAL_JUDGE_BASE_URL:-""}
JUDGE_MODEL=${GDPVAL_JUDGE_MODEL:-""}
LIMIT=""
NUM_TASKS=220
TASK_IDS=""
MAX_TURNS=250
MAX_CONCURRENCY=4
SANDBOX_BACKEND="e2b"
E2B_TEMPLATE="code-interpreter-v1"
OPENSANDBOX_IMAGE=""
NAME=""
NO_WANDB=0
WANDB_TRACES=0
EEE_MODEL_ID=""
WORKDIR=""
NO_GRADE=0
USE_ARTIFACTS_DIR=0
THINKING_ARGS=(--format json)
CHECKPOINT_META_ARGS=()
CHECKPOINT_METADATA_JSON=""
CHECKPOINT_METADATA_FILE=""
LAUNCH_ARGV=("$@")  # saved with the results (scripts/common/launch_settings.py)

while (( $# > 0 )); do
    case "$1" in
        --model) MODEL=$2; shift 2 ;;
        --api-base-url) API_BASE_URL=$2; shift 2 ;;
        --judge-base-url) JUDGE_BASE_URL=$2; shift 2 ;;
        --judge-model) JUDGE_MODEL=$2; shift 2 ;;
        --limit) LIMIT=$2; NUM_TASKS=$2; shift 2 ;;
        --task-ids) TASK_IDS=$2; shift 2 ;;
        --max-turns) MAX_TURNS=$2; shift 2 ;;
        --max-concurrency) MAX_CONCURRENCY=$2; shift 2 ;;
        --sandbox-backend) SANDBOX_BACKEND=$2; shift 2 ;;
        --e2b-template) E2B_TEMPLATE=$2; shift 2 ;;
        --opensandbox-image) OPENSANDBOX_IMAGE=$2; shift 2 ;;
        --name) NAME=$2; shift 2 ;;
        --wandb-entity) WANDB_ENTITY=$2; shift 2 ;;
        --wandb-project) WANDB_PROJECT=$2; shift 2 ;;
        --no-wandb) NO_WANDB=1; shift ;;
        --wandb-traces) WANDB_TRACES=1; shift ;;
        --artifacts-dir) export ARTIFACTS_DIR=$2; USE_ARTIFACTS_DIR=1; shift 2 ;;
        --model-serve-id) export MODEL_SERVE_ID=$2; USE_ARTIFACTS_DIR=1; shift 2 ;;
        --model-id) EEE_MODEL_ID=$2; shift 2 ;;
        --out-dir) WORKDIR=$2; shift 2 ;;
        --no-grade) NO_GRADE=1; shift ;;
        --enable-thinking|--no-enable-thinking) THINKING_ARGS+=("$1"); shift ;;
        --reasoning-effort) THINKING_ARGS+=("$1" "$2"); shift 2 ;;
        --meta|--checkpoint-metadata) CHECKPOINT_META_ARGS+=("$1" "$2"); shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown argument: $1 (see --help)" ;;
    esac
done

[[ -n "$MODEL" ]] || die "Missing --model. See --help."
# Validated before anything else runs (the system python3, stdlib only): a bad level stops the run
# here, not at the first request.
GDPVAL_THINKING=$(python3 -m scripts.common.thinking "${THINKING_ARGS[@]}") || exit 1
if (( ${#CHECKPOINT_META_ARGS[@]} > 0 )); then
    CHECKPOINT_METADATA_JSON=$(python3 -m scripts.common.checkpoint_metadata --format json "${CHECKPOINT_META_ARGS[@]}") || exit 1
fi
[[ "$SANDBOX_BACKEND" == e2b || "$SANDBOX_BACKEND" == opensandbox || "$SANDBOX_BACKEND" == local ]] ||
    die "--sandbox-backend must be e2b, opensandbox or local, got: $SANDBOX_BACKEND"
# Load scripts/secrets.env once up front (before --no-grade clears judge vars) so a later
# source cannot restore judge keys from secrets.env.
# shellcheck source=scripts/common/secrets.sh
source scripts/common/secrets.sh
# shellcheck source=scripts/common/wandb.sh
source scripts/common/wandb.sh
if (( NO_WANDB )); then
    wandb_setup "--no-wandb"
elif (( NO_GRADE )); then
    wandb_setup "--no-grade"
else
    wandb_setup || exit 1
fi
NAME=${NAME:-$(echo "$MODEL" | tr '/: ' '---')}
if [[ "$NO_GRADE" == 1 ]]; then
    unset GDPVAL_JUDGE_OPENAI_API_KEY GDPVAL_JUDGE_GOOGLE_API_KEY GDPVAL_JUDGE_ANTHROPIC_API_KEY
    unset GDPVAL_JUDGE_BASE_URL GDPVAL_JUDGE_MODEL GDPVAL_JUDGE_API_KEY
    JUDGE_BASE_URL=""
    JUDGE_MODEL=""
elif [[ -n "$JUDGE_BASE_URL" ]]; then
    [[ -n "$JUDGE_MODEL" ]] || die "--judge-base-url requires --judge-model (or GDPVAL_JUDGE_MODEL)."
    JUDGE_BASE_URL="${JUDGE_BASE_URL%/}"
    [[ "$JUDGE_BASE_URL" == */v1 ]] || JUDGE_BASE_URL="${JUDGE_BASE_URL}/v1"
    GDPVAL_JUDGE_API_KEY="${GDPVAL_JUDGE_API_KEY:-${JUDGE_API_KEY:-}}"
    export_endpoint_key GDPVAL_JUDGE_API_KEY "$JUDGE_BASE_URL" || exit 1
    export GDPVAL_JUDGE_BASE_URL="$JUDGE_BASE_URL"
    export GDPVAL_JUDGE_MODEL="$JUDGE_MODEL"
fi
if [[ "$SANDBOX_BACKEND" == opensandbox ]]; then
    [[ -n "${OPENSANDBOX_API_KEY:-}" ]] ||
        die "--sandbox-backend opensandbox needs OPENSANDBOX_API_KEY (environment or scripts/secrets.env)"
    export OPENSANDBOX_API_KEY
    [[ -n "${OPENSANDBOX_DOMAIN:-}" ]] && export OPENSANDBOX_DOMAIN
    # Each task's sandbox is killed as the task ends; this deletes whatever a crash left behind.
    export OPENSANDBOX_RUN_LABEL=${OPENSANDBOX_RUN_LABEL:-gdpval-$(head -c 6 /dev/urandom | od -An -tx1 | tr -d ' \n')}
    cleanup_sandboxes() {
        python3 -c "
import asyncio, os
from scripts.common.opensandbox_sandbox import delete_run_sandboxes
n = asyncio.run(delete_run_sandboxes(os.environ['OPENSANDBOX_RUN_LABEL']))
if n:
    print(f'deleted {n} leftover OpenSandbox sandbox(es) of run {os.environ[\"OPENSANDBOX_RUN_LABEL\"]}')
" || echo "WARNING: could not delete leftover sandboxes of run $OPENSANDBOX_RUN_LABEL" >&2
    }
fi
if [[ "$SANDBOX_BACKEND" == "e2b" && -z "${E2B_API_KEY:-}" ]]; then
    die "--sandbox-backend e2b needs E2B_API_KEY (or pass --sandbox-backend local for the free," \
        "non-isolated subprocess backend)."
fi
if [[ -n "$API_BASE_URL" ]]; then
    API_BASE_URL="${API_BASE_URL%/}"
    [[ "$API_BASE_URL" == */v1 ]] || API_BASE_URL="${API_BASE_URL}/v1"
    TARGET_API_KEY="${TARGET_API_KEY:-$(serving_key "$API_BASE_URL")}"
    export CSCS_SERVING_API="$TARGET_API_KEY"
else
    API_BASE_URL="https://api.openai.com/v1"
fi

# shellcheck source=scripts/common/preflight.sh
source scripts/common/preflight.sh
preflight_done

if [[ -z "$WORKDIR" ]]; then
    if [[ "$USE_ARTIFACTS_DIR" == 1 || -n "${SLURM_JOB_ID:-}" ]]; then
        ARTIFACTS_OUT=$(python3 -m scripts.common.artifacts "$MODEL") || exit 1
        eval "$ARTIFACTS_OUT"
        WORKDIR="$RUN_DIR/results/gdpval/${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}"
    else
        WORKDIR="$(mktemp -d /tmp/gdpval.XXXXXX)"
    fi
fi
mkdir -p "$WORKDIR"
LAUNCH_SETTINGS=$(python3 -m scripts.common.launch_settings --out-dir "$WORKDIR" --framework gdpval \
    --tasks gdpval_aa_v2 --launcher scripts/custom/run_gdpval.sh -- ${LAUNCH_ARGV[@]+"${LAUNCH_ARGV[@]}"}) || exit 1
if [[ -n "$CHECKPOINT_METADATA_JSON" ]]; then
    CHECKPOINT_METADATA_FILE=$(python3 -m scripts.common.checkpoint_metadata --from-json "$CHECKPOINT_METADATA_JSON" \
        --out-dir "$WORKDIR" --format path) || exit 1
fi
# Written at the end of a run: remove stale results so a rerun never exports or uploads an earlier one.
rm -f "$WORKDIR/gdpval_result.json"

# Keep the host/container python3 (which carries wandb in the prebuilt eval image) before
# prepending GDPVAL_VENV to PATH for Stirrup.
HOST_PYTHON=$(command -v python3)
# Stirrup and the rest come from requirements/gdpval-runtime.lock: in the prebuilt image
# (containers/Dockerfile.eval) its venv is GDPVAL_VENV; elsewhere the lock's cached venv is built
# here (scripts/common/locked_venv.sh), as run_inspect_eval.sh does. VIRTUAL_ENV too: with
# --sandbox-backend local the agent's own code and its `uv pip install`s run in this venv.
if [[ "${EVAL_PREBUILT_ENV:-0}" == "1" ]]; then
    [[ -x "${GDPVAL_VENV:-}/bin/python" ]] ||
        die "EVAL_PREBUILT_ENV=1 but GDPVAL_VENV (${GDPVAL_VENV:-unset}) has no bin/python." \
            "Use the image built from this commit (containers/Dockerfile.eval)."
    echo "EVAL_PREBUILT_ENV=1: using $GDPVAL_VENV (no install)"
else
    # shellcheck source=scripts/common/locked_venv.sh
    source scripts/common/locked_venv.sh
    locked_venv requirements/gdpval-runtime.lock 3.12 || die "Installing requirements/gdpval-runtime.lock failed."
    GDPVAL_VENV=$LOCKED_VENV
fi
export PATH="$GDPVAL_VENV/bin:$PATH" VIRTUAL_ENV="$GDPVAL_VENV"
[[ "$SANDBOX_BACKEND" == opensandbox ]] && trap cleanup_sandboxes EXIT

EVAL_MODEL="$MODEL" EVAL_API_BASE_URL="$API_BASE_URL" EVAL_WORKDIR="$WORKDIR" GDPVAL_THINKING="$GDPVAL_THINKING" \
GDPVAL_LIMIT="$LIMIT" GDPVAL_NUM_TASKS="$NUM_TASKS" GDPVAL_TASK_IDS="$TASK_IDS" GDPVAL_MAX_TURNS="$MAX_TURNS" \
GDPVAL_MAX_CONCURRENCY="$MAX_CONCURRENCY" GDPVAL_SANDBOX_BACKEND="$SANDBOX_BACKEND" \
GDPVAL_E2B_TEMPLATE="$E2B_TEMPLATE" GDPVAL_OPENSANDBOX_IMAGE="$OPENSANDBOX_IMAGE" \
python3 - <<'PY'
import asyncio
import importlib.metadata
import json
import os
import random
import shutil
import time
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from stirrup import Agent
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.tools import ViewImageToolProvider, WebToolProvider
from stirrup.tools.code_backends.e2b import E2BCodeExecToolProvider
from stirrup.tools.code_backends.local import LocalCodeExecToolProvider

WORKDIR = Path(os.environ.get("EVAL_WORKDIR", "/tmp/gdpval"))
OUT_DIR = WORKDIR / "gdpval_runs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".py", ".yaml", ".yml"}
MAX_JUDGE_TEXT_CHARS = 20_000


def load_tasks():
    dataset = load_dataset("openai/gdpval", split="train")
    task_ids = (os.environ.get("GDPVAL_TASK_IDS") or "").split()
    if task_ids:
        wanted = set(task_ids)
        return [row for row in dataset if row["task_id"] in wanted]
    num_tasks = int(os.environ.get("GDPVAL_NUM_TASKS", "220"))
    return list(dataset)[:num_tasks]


def download_reference_deliverable(row):
    return [
        Path(hf_hub_download("openai/gdpval", name, repo_type="dataset", local_dir=str(OUT_DIR / "reference_cache")))
        for name in row.get("deliverable_files") or []
    ]


def download_reference_files(row):
    return [
        Path(hf_hub_download("openai/gdpval", name, repo_type="dataset", local_dir=str(OUT_DIR / "input_cache")))
        for name in row.get("reference_files") or []
    ]


def build_model_client():
    from scripts.common import thinking

    values = json.loads(os.environ.get("GDPVAL_THINKING") or "{}")
    body = thinking.extra_body(values)
    return ChatCompletionsClient(
        model=os.environ["EVAL_MODEL"],
        base_url=os.environ["EVAL_API_BASE_URL"],
        api_key=os.environ.get("CSCS_SERVING_API") or os.environ.get("OPENAI_API_KEY") or "unused",
        max_tokens=8_192,
        context_window_tokens=128_000,
        reasoning_effort=values.get("reasoning_effort"),
        kwargs={"extra_body": body} if body else None,
    )


def build_code_exec_provider(sandbox_backend, e2b_template):
    if sandbox_backend == "e2b":
        return E2BCodeExecToolProvider(template=e2b_template)
    if sandbox_backend == "opensandbox":
        # Run from the repository root (`python3 -`), so scripts.* imports.
        from scripts.custom.gdpval_opensandbox import DEFAULT_IMAGE, OpenSandboxCodeExecToolProvider

        return OpenSandboxCodeExecToolProvider(image=os.environ.get("GDPVAL_OPENSANDBOX_IMAGE") or DEFAULT_IMAGE)
    return LocalCodeExecToolProvider()


async def run_one_task(row, semaphore, max_turns, sandbox_backend, e2b_template):
    task_id = row["task_id"]
    task_dir = OUT_DIR / task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    async with semaphore:
        client = build_model_client()
        code_exec = build_code_exec_provider(sandbox_backend, e2b_template)
        agent = Agent(
            client=client,
            name=f"gdpval-{task_id}",
            tools=[code_exec, WebToolProvider(), ViewImageToolProvider()],
            max_turns=max_turns,
        )
        reference_paths = download_reference_files(row)
        prompt = row["prompt"]
        if reference_paths:
            prompt += "\n\nReference materials (also available in your sandbox):\n"
            prompt += "\n".join(f"- {p.name}" for p in reference_paths)
        error = None
        token_usage = {}
        try:
            async with agent.session(output_dir=str(task_dir)) as session:
                for path in reference_paths:
                    try:
                        shutil.copy(path, task_dir / path.name)
                    except OSError:
                        pass
                run_result = await session.run(prompt)
                from scripts.results.token_usage import stirrup_run_usage

                token_usage = stirrup_run_usage(run_result)
        except Exception as exc:  # noqa: BLE001 -- one task's failure must not sink the run
            error = f"{type(exc).__name__}: {exc}"
        deliverable_files = [
            p for p in task_dir.rglob("*")
            if p.is_file() and p.name not in {p2.name for p2 in reference_paths}
        ]
        return {
            "row": row,
            "task_dir": task_dir,
            "deliverable_files": deliverable_files,
            "error": error,
            "token_usage": token_usage,
        }


def _readable_text(paths):
    parts = []
    for p in paths:
        if p.suffix.lower() in TEXT_EXTENSIONS:
            try:
                text = p.read_text(errors="replace")[:MAX_JUDGE_TEXT_CHARS]
                parts.append(f"--- {p.name} ---\n{text}")
            except OSError:
                pass
        else:
            size = p.stat().st_size if p.exists() else 0
            parts.append(f"--- {p.name} (binary, {size} bytes, not extracted) ---")
    return "\n\n".join(parts) if parts else "(no deliverable files produced)"


from scripts.custom.gdpval_judge import JUDGE_PROMPT, call_judge, judge_pool, parse_verdict


async def grade_one_task(result, pool, semaphore):
    if result["error"] or not pool:
        return None
    row = result["row"]
    reference_paths = download_reference_deliverable(row)
    candidate_text = _readable_text(result["deliverable_files"])
    reference_text = _readable_text(reference_paths)
    candidate_is_a = random.random() < 0.5
    a = candidate_text if candidate_is_a else reference_text
    b = reference_text if candidate_is_a else candidate_text
    provider, model, key, base_url = random.choice(pool)
    prompt = JUDGE_PROMPT.format(prompt=row["prompt"][:4000], a=a, b=b)
    async with semaphore:
        try:
            verdict = await call_judge(provider, model, key, prompt, base_url=base_url)
        except Exception as exc:  # noqa: BLE001 -- a judge failure must not sink the run
            return {"task_id": row["task_id"], "judge": f"{provider}/{model}", "error": str(exc)}
    outcome = parse_verdict(verdict, candidate_is_a)
    return {"task_id": row["task_id"], "judge": f"{provider}/{model}", "outcome": outcome}


async def main():
    started_at = time.monotonic()
    rows = load_tasks()
    limit_raw = (os.environ.get("GDPVAL_LIMIT") or "").strip()
    task_ids = (os.environ.get("GDPVAL_TASK_IDS") or "").split()
    max_turns = int(os.environ.get("GDPVAL_MAX_TURNS", "250"))
    sandbox_backend = os.environ.get("GDPVAL_SANDBOX_BACKEND", "e2b")
    e2b_template = os.environ.get("GDPVAL_E2B_TEMPLATE", "code-interpreter-v1")
    concurrency = int(os.environ.get("GDPVAL_MAX_CONCURRENCY", "4"))
    semaphore = asyncio.Semaphore(concurrency)

    results = await asyncio.gather(
        *[run_one_task(row, semaphore, max_turns, sandbox_backend, e2b_template) for row in rows]
    )
    pool = judge_pool()
    grades = await asyncio.gather(*[grade_one_task(r, pool, semaphore) for r in results])

    generation_errors = [r["row"]["task_id"] for r in results if r["error"]]
    graded = [g for g in grades if g and "outcome" in g]
    wins = sum(1 for g in graded if g["outcome"] == "win")
    ties = sum(1 for g in graded if g["outcome"] == "tie")
    losses = sum(1 for g in graded if g["outcome"] == "loss")
    unparsed = sum(1 for g in graded if g["outcome"] == "unparsed")
    n_graded = len(graded)

    from scripts.results.token_usage import summarize_token_usage

    metrics = {"n_tasks": len(rows), "n_generation_errors": len(generation_errors), "n_graded": n_graded}
    if n_graded:
        metrics["win_rate"] = wins / n_graded
        metrics["win_or_tie_rate"] = (wins + ties) / n_graded
        metrics["unparsed_rate"] = unparsed / n_graded
        metrics["wins"] = wins
        metrics["ties"] = ties
        metrics["losses"] = losses
        metrics["unparsed"] = unparsed
    metrics.update(summarize_token_usage(r.get("token_usage") for r in results))
    results_payload = {"gdpval-aa-v2": metrics} if pool else None

    grade_by_task = {g["task_id"]: g for g in grades if g}
    samples = [
        {
            "task": "gdpval-aa-v2",
            "doc_id": i,
            "sample": {
                "task_id": r["row"]["task_id"],
                "occupation": r["row"].get("occupation"),
                "sector": r["row"].get("sector"),
                "generation_error": r["error"],
                "n_deliverable_files": len(r["deliverable_files"]),
                **({"token_usage": r["token_usage"]} if r.get("token_usage") else {}),
                "grade": grade_by_task.get(r["row"]["task_id"]),
            },
        }
        for i, r in enumerate(results)
    ]

    try:
        stirrup_version = importlib.metadata.version("stirrup")
    except importlib.metadata.PackageNotFoundError:
        stirrup_version = None

    # Succeeded only when at least one deliverable was generated (an empty results_payload
    # from a configured judge with 0/N generated tasks is still a failure).
    any_deliverable = len(generation_errors) < len(rows)
    status = "succeeded" if any_deliverable else "failed"
    payload = {
        "status": status,
        "duration_seconds": round(time.monotonic() - started_at, 2),
        "limit": int(limit_raw) if limit_raw else None,
        "task_ids": task_ids or None,
        "sandbox_backend": sandbox_backend,
        "judge": ",".join(f"{provider}/{model}" for provider, model, _, _ in pool) if pool else None,
        "stirrup_version": stirrup_version,
        "results": results_payload,
        "samples": samples,
    }
    if status == "failed":
        payload["error"] = f"every one of {len(rows)} tasks failed to generate: " + ", ".join(
            generation_errors[:20]
        )
    elif not pool:
        payload["error"] = (
            "no judge credentials configured -- deliverables were generated "
            f"({len(rows) - len(generation_errors)}/{len(rows)} succeeded) but never graded"
        )
    elif generation_errors:
        payload["error"] = f"{len(generation_errors)}/{len(rows)} tasks failed to generate (results kept): " + ", ".join(
            generation_errors[:20]
        )

    result_path = WORKDIR / "gdpval_result.json"
    result_path.write_text(json.dumps(payload, indent=2))
    print(f"result: {result_path}")
    print(f"generated: {len(rows) - len(generation_errors)}/{len(rows)} deliverables")
    if pool and n_graded:
        print(json.dumps(metrics, indent=2))
    elif not pool:
        print(
            "no judge configured (--judge-base-url/--judge-model or GDPVAL_JUDGE_*_API_KEY)"
            " -- deliverables written, not graded"
        )
    if status == "failed":
        # Every task failed (an unreachable or rate-limited model): the run exits non-zero.
        raise SystemExit(payload["error"])


asyncio.run(main())
PY
STATUS=$?
echo "deliverables: $WORKDIR/gdpval_runs/"

RESULT_FILE="$WORKDIR/gdpval_result.json"
if (( STATUS == 0 )) && [[ -f "$RESULT_FILE" ]]; then
    # shellcheck source=scripts/common/eee_export.sh
    source scripts/common/eee_export.sh
    eee_export "$HOST_PYTHON"

    if (( WANDB_UPLOAD )); then
        HAS_GRADED=$("$HOST_PYTHON" -c '
import json, sys
data = json.load(open(sys.argv[1]))
res = (data.get("results") or {}).get("gdpval-aa-v2") or {}
print(1 if res.get("n_graded", 0) > 0 else 0)
' "$RESULT_FILE" 2>/dev/null || echo 0)
        if [[ "$HAS_GRADED" == "1" ]]; then
            echo ""
            echo "Uploading results to wandb"
            UPLOAD_CMD=("$HOST_PYTHON" -m scripts.results.update_wandb_gdpval
                        --entity "$WANDB_ENTITY" --project "$WANDB_PROJECT" --name "$NAME"
                        --results-file "$RESULT_FILE")
            if (( WANDB_TRACES )); then UPLOAD_CMD+=(--traces); fi
            if [[ -n "$CHECKPOINT_METADATA_FILE" ]]; then
                UPLOAD_CMD+=(--checkpoint-metadata "$CHECKPOINT_METADATA_FILE")
            fi
            PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" "${UPLOAD_CMD[@]}" || STATUS=$?
        else
            echo "GDPval run has no graded tasks: skipping W&B upload."
        fi
    fi
fi

exit "$STATUS"
