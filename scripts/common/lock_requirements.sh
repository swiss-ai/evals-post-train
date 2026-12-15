#!/bin/bash
#
# lock_requirements.sh - Regenerate requirements/*.lock from requirements/*.txt.
#
# The .txt files are what you edit; the .lock files pin every package and dependency, and are what
# gets installed. Run this after changing a .txt file and commit both. Locked versions only move
# when a .txt file requires it, or when asked to, e.g.:
#   scripts/common/lock_requirements.sh --upgrade-package openai
# Any arguments are passed to every `uv pip compile`. CI checks that the locks are up to date.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# lock <name> <minimum Python> [uv pip compile options...]
lock() {
    local name=$1 python=$2
    shift 2
    uv pip compile "requirements/$name.txt" --output-file "requirements/$name.lock" \
        --universal --python-version "$python" --quiet \
        --custom-compile-command scripts/common/lock_requirements.sh "$@"
}

# lm-eval-runtime.txt is installed as is only by the Megatron checkpoint converter, which takes torch from
# its container. This lock is for the evaluation job: no model is loaded, so CPU torch.
lock lm-eval-runtime 3.11 --generate-hashes --torch-backend cpu "$@"
lock inspect-runtime 3.11 --generate-hashes "$@"
lock evalscope-runtime 3.11 --generate-hashes "$@"
lock harbor-runtime 3.12 --generate-hashes "$@"
# bfcl-eval (scripts/custom/run_bfcl.sh): CPU torch for memory_vector's embeddings.
lock bfcl-runtime 3.11 --generate-hashes --torch-backend cpu "$@"
# No hashes: the adapter is a git install, which cannot be hashed. The lock pins its commit instead.
lock harbor-adapters 3.12 "$@"
lock gdpval-runtime 3.12 --generate-hashes "$@"
# The Kimina Lean Server of the miniF2F tasks (scripts/kimina/run_kimina.sbatch), without the server itself.
lock kimina-runtime 3.11 --generate-hashes "$@"
# No hashes either: model-launch is a git install (not on PyPI); the lock pins its commit.
lock direct-serving 3.11 "$@"
# The official-repository runners (scripts/custom/run_official.sh): one environment per benchmark. No hashes for the
# one with a git install (SciCode): the lock pins its commit.
lock hle-official 3.11 --generate-hashes "$@"
lock gpqa-official 3.11 --generate-hashes "$@"
lock critpt-official 3.11 --generate-hashes "$@"
lock scicode-official 3.11 "$@"
lock labbench-official 3.11 --generate-hashes "$@"
# SciCode-Verified (AMD's setup): EvalScope at its PR commit (a git install: no hashes) and its two grading environments.
lock scicode-verified-official 3.11 "$@"
lock scicode-verified-grading-2024 3.11 --generate-hashes "$@"
lock scicode-verified-grading-2025 3.12 --generate-hashes "$@"
# Official Every Eval Ever validator (every_eval_ever validate; Python >= 3.12).
lock eee-runtime 3.12 --generate-hashes "$@"
