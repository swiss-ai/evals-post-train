#!/bin/bash
# Prompt parity of the official runners: each runner is run on one question (--limit 1) against a local stub server that
# records the exact requests, then the pinned upstream code alone rebuilds the same prompts and the strings are compared
# (parity.py). GPQA, HLE-Diamond and LAB-Bench (LitQA2) are compared string for string; SciCode-Verified and CritPt
# build their prompts inside the pinned upstream code itself (EvalScope's adapter, critpt_generate), so their captured
# requests are kept for inspection only. No GPU, no model: a CPU node or a login node.
#   bash scripts/custom/official/prompt_parity/run.sh [OUT_DIR]      (default: $TMPDIR/prompt-parity)
# Needs what the runners need (HF access to the gated datasets, the locked environments). Exit 1 if any check differs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
OUT=$(realpath -m "${1:-${TMPDIR:-/tmp}/prompt-parity}"); mkdir -p "$OUT"
HERE=scripts/custom/official/prompt_parity
REPLY=$'Explanation: stub\nAnswer: A\nConfidence: 50%\nThe correct answer is (A)\n[ANSWER]A[/ANSWER]\n```python\ndef stub():\n    return 0\n```'
# shellcheck source=scripts/common/locked_venv.sh
source scripts/common/locked_venv.sh
# shellcheck source=scripts/common/pinned_repo.sh
source scripts/common/pinned_repo.sh
locked_venv requirements/gpqa-official.lock 3.11 >/dev/null; STUB_PY=$LOCKED_VENV/bin/python   # any Python >= 3.7
status=0; port=$((18800 + RANDOM % 1000))
for B in gpqa_diamond hle_diamond labbench_litqa2 scicode_verified critpt; do
    port=$((port + 1)); rm -f "$OUT/$B.jsonl"
    "$STUB_PY" "$HERE/stub.py" "$OUT/$B.jsonl" "$port" "$REPLY" & stub=$!
    sleep 2
    # HLE's judge is pointed at the stub too: its structured answer cannot be parsed, so that run exits 1 (expected)
    OFFICIAL_JUDGE_BASE_URL=http://127.0.0.1:$port/v1 OFFICIAL_JUDGE_MODEL=stub \
        bash scripts/custom/run_official.sh --benchmark "$B" --model stub --api-base-url "http://127.0.0.1:$port/v1" \
        --sampling-profile thinking --reasoning-effort high --limit 1 --epochs 1 --out-dir "$OUT/out-$B" > "$OUT/$B.log" 2>&1 || true
    kill "$stub" 2>/dev/null || true; wait "$stub" 2>/dev/null || true
    echo "$B: $(wc -l < "$OUT/$B.jsonl" 2>/dev/null || echo 0) requests captured ($OUT/$B.jsonl)"
    case "$B" in
        gpqa_diamond) NAME=gpqa ;; hle_diamond) NAME=hle ;; labbench_litqa2) NAME=labbench ;; *) continue ;;
    esac
    locked_venv "requirements/$NAME-official.lock" 3.11 >/dev/null
    read -r REPO COMMIT < <(grep -v '^#' "requirements/${NAME}_official.commit")
    CHECKOUT="$OUT/upstream-$NAME"; rm -rf "$CHECKOUT"
    pinned_checkout "$REPO" "$COMMIT" "$CHECKOUT" >/dev/null
    OPENAI_API_KEY=${OPENAI_API_KEY:-stub} "$LOCKED_VENV/bin/python" -I "$HERE/parity.py" "$B" "$CHECKOUT" "$OUT/$B.jsonl" \
        | tee "$OUT/$B.parity.txt"
    grep -q DIFFERENT "$OUT/$B.parity.txt" && status=1
done
exit $status
