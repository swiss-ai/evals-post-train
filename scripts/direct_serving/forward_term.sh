#!/bin/bash
# forward_term.sh <command>: runs <command> with bash as an eval's srun step (job.py: run_eval).
# On scancel, Slurm sends SIGTERM only to the step's first process and, once that one exits, kills
# everything else. So this one passes the signal to the command's whole process group and stays
# until the group is gone (or Slurm's KillWait ends), which lets the runners clean up.
set -m  # the command in a process group of its own
bash -c "$1" &
group=$!
set +m
stopped=0
trap 'stopped=1; kill -TERM -- "-$group" 2>/dev/null' TERM
status=0
wait "$group" || status=$?
if (( stopped )); then
    while kill -0 -- "-$group" 2>/dev/null; do sleep 0.2; done
    exit 143
fi
exit "$status"
