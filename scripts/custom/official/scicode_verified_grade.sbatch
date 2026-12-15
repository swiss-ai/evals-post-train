#!/bin/bash
#SBATCH --job-name=scv-grade
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=04:00:00
# Grading phase of a SciCode-Verified run (run_official.sh, OFFICIAL_SCV_PHASE=split submits it when the generation
# phase is complete): the run folder's saved predictions are graded on OpenSandbox, no model is called. This job only
# runs the client; the grading runs in the OpenSandbox pods. On success the run becomes the benchmark folder's `latest`.
#   sbatch [-A ... -p ... --qos ...] scicode_verified_grade.sbatch <repo dir> <run folder> <benchmark folder>
set -euo pipefail
REPO=$1 RUN=$2 BASE=$3
cd "$REPO"
OFFICIAL_RESUME_DIR=$RUN OFFICIAL_SCV_PHASE=grade bash scripts/custom/run_official.sh --benchmark scicode_verified \
    --model "$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["model"])' "$RUN/scv_run.json")" \
    --api-base-url http://127.0.0.1:9/v1 --out-dir "$BASE"
