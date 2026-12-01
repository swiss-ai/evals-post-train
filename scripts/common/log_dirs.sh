# shellcheck shell=bash
# log_dirs.sh - Where every runner writes its output by default: $LOGS_ROOT/<framework>/<run>.
# Sourced by the launchers, which run from the repo root. The caller can set LOGS_ROOT (e.g. in the shell
# profile, to a path on scratch); each runner's own flag (--out-dir, --logs-root) overrides it for one run.

export LOGS_ROOT=${LOGS_ROOT:-$PWD/logs}
