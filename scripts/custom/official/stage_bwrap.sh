#!/bin/bash
# stage_bwrap.sh - Copy the host's bubblewrap and the libraries it links into the eval-env cache, once, on a Clariden
# login node: the eval image (Debian) has no bwrap, and the official SciCode runner and the CritPt example checker run
# generated code only inside bwrap (scripts/custom/official/sandbox_bin/python, scripts/aaii/aa_critpt_example.py).
# They look for <cache>/bwrap-host/bin/bwrap with its lib/ (OFFICIAL_BWRAP_DIR overrides the folder).
#   bash scripts/custom/official/stage_bwrap.sh
set -euo pipefail
DEST=${OFFICIAL_BWRAP_DIR:-${EVAL_ENV_CACHE_ROOT:-${SCRATCH:-${XDG_CACHE_HOME:-$HOME/.cache}}/evals-post-train/eval-envs}/bwrap-host}   # the root of locked_venv.sh
BWRAP=$(command -v bwrap) || { echo "no bwrap on this host" >&2; exit 1; }
mkdir -p "$DEST/bin" "$DEST/lib"
cp -L "$BWRAP" "$DEST/bin/bwrap"
ldd "$BWRAP" | awk '/=> \// {print $3}' | grep -vE '/libc\.so|/ld-linux' | while read -r lib; do cp -L "$lib" "$DEST/lib/"; done
"$DEST/bin/bwrap" --version
echo "staged in $DEST: $(ls "$DEST/lib" | tr '\n' ' ')"
