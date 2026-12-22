#!/bin/bash
#SBATCH --account=infra01
#SBATCH --cpus-per-task=8
#SBATCH --job-name=harbor-eval
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=normal
#SBATCH --time=11:59:00
#SBATCH --signal=B:USR1@180

# run_harbor_eval.sbatch - SLURM wrapper for scripts/harbor/run_harbor_eval.sh on Clariden.
# No --mem: on highprio Slurm cancels small CPU jobs when they set their own.
#
# Clariden's nodes are aarch64 and have no Docker, while the task images are linux/amd64: the task
# containers run as pods on a Kubernetes cluster (--sandbox k8s, the default here), e.g. Breithorn's
# rob-poc namespace, and this CPU-only job runs Harbor's orchestration and the agent loop, calling
# the model under test at --api-base-url. No container: Harbor needs Python >= 3.12, which
# run_harbor_eval.sh installs with uv.
#
# Kubernetes access is your kubeconfig on Clariden (~/.kube/config). For Breithorn that is an OIDC
# login through kubelogin, which a batch job cannot renew: log in first (kubectl get pods works on
# the login node) and keep the run within the token's lifetime.
#
# Pods are labelled sandbox-run=harbor-<job id>. Three minutes before the time limit the job stops
# the run (summary.json keeps the trials that finished, see scripts/harbor/run.py), and at the end
# it deletes whatever pods and NetworkPolicies with that label are left (a run cut off mid-trial
# does not clean up after itself). With a SANDBOX_K8S_RUN_LABEL set by hand it only prints the
# command, since other runs may share that label.
#
# Usage:
#   sbatch [-p debug -t 1:00:00] scripts/harbor/run_harbor_eval.sbatch <run_harbor_eval.sh args...>
# e.g. a smoke test:
#   sbatch -p debug -t 1:00:00 scripts/harbor/run_harbor_eval.sbatch --benchmark swe_bench,terminal_bench_2 --gold --limit 1
# Defaults here: SANDBOX_K8S_NAMESPACE=rob-poc, memory request 4g, CPU request 1 (see below);
# other SANDBOX_K8S_* settings pass through.
#
# With --sandbox opensandbox the trials run as Kata microVMs: no kubeconfig, only
# OPENSANDBOX_API_KEY, and the runner itself deletes what the run leaves behind.

set -e

if (( $# == 0 )); then
    echo "Usage: sbatch scripts/harbor/run_harbor_eval.sbatch <run_harbor_eval.sh args...>" >&2
    exit 1
fi

echo "START TIME: $(date)"
echo "Using nodes: $SLURM_JOB_NODELIST"

export PATH="$HOME/.local/bin:$PATH"
export SANDBOX_K8S_NAMESPACE="${SANDBOX_K8S_NAMESPACE:-rob-poc}"
export SANDBOX_K8S_RUN_LABEL="${SANDBOX_K8S_RUN_LABEL:-harbor-$SLURM_JOB_ID}"
# Breithorn's amd64 nodes are mostly full on reservations, not on use: reserve less than the
# tasks' limits so their pods schedule (they can still use up to the limit).
export SANDBOX_K8S_MEMORY_REQUEST="${SANDBOX_K8S_MEMORY_REQUEST:-4g}"
export SANDBOX_K8S_CPU_REQUEST="${SANDBOX_K8S_CPU_REQUEST:-1}"

ARGS=("$@")
[[ " ${ARGS[*]} " == *" --sandbox "* ]] || ARGS+=(--sandbox k8s)
if [[ " ${ARGS[*]} " == *" --sandbox k8s "* ]]; then
    command -v kubectl >/dev/null && kubectl -n "$SANDBOX_K8S_NAMESPACE" auth can-i create pods >/dev/null ||
        echo "warning: cannot confirm pod access in $SANDBOX_K8S_NAMESPACE (expired kubelogin token?)" >&2
fi

# In the background so the trap on USR1 (--signal above) and TERM (scancel) runs while the run is still going. Not
# through srun: srun takes SIGTERM as "abort the step" and Slurm then SIGKILLs it after KillWait
# (30 s on Clariden), before Harbor has stopped and the runner has written summary.json.
bash scripts/harbor/run_harbor_eval.sh "${ARGS[@]}" &
RUN_PID=$!
# "|| true": the signal can come after the run ended, and set -e must not skip the cleanup below.
trap 'echo "Cancelled or time limit near: stopping the run"; kill -TERM "$RUN_PID" 2>/dev/null || true' USR1 TERM
STATUS=0
wait "$RUN_PID" || STATUS=$?
# wait returns early (status > 128) when the trap fires; wait for the run to finish stopping.
while kill -0 "$RUN_PID" 2>/dev/null; do wait "$RUN_PID" || STATUS=$?; done

CLEANUP="kubectl -n $SANDBOX_K8S_NAMESPACE delete pods,networkpolicies -l sandbox-run=$SANDBOX_K8S_RUN_LABEL"
if [[ " ${ARGS[*]} " != *" --sandbox k8s "* ]] || ! command -v kubectl >/dev/null; then
    :
elif [[ "$SANDBOX_K8S_RUN_LABEL" != "harbor-$SLURM_JOB_ID" ]]; then
    # A label set by hand may be shared with other runs: their pods must not go with this job.
    echo "Not cleaning up (custom SANDBOX_K8S_RUN_LABEL); leftover pods, if any: $CLEANUP" >&2
else
    # Bounded: with an expired kubelogin token, kubectl waits for a browser login.
    timeout 120 kubectl -n "$SANDBOX_K8S_NAMESPACE" delete pods,networkpolicies \
        -l "sandbox-run=$SANDBOX_K8S_RUN_LABEL" --ignore-not-found --wait=false ||
        echo "warning: could not clean up; run: $CLEANUP" >&2
fi
echo "END TIME: $(date)"
exit $STATUS
