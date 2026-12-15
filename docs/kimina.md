# Kimina Lean Server (miniF2F)

The miniF2F lm-eval tasks (`minif2f_lean4_test`, `minif2f_lean4_valid`, the Lean rows of [`apertus2/chonk/posttrain/sft`](suites.md)) send each proof the model writes to a [Kimina Lean Server](https://github.com/swiss-ai/kimina-lean-server), which compiles it. No launch starts that server: it runs as a job of its own, and the eval only needs its address and key. One server can serve several evals.

## Start it

On a Clariden login node, from the root of this checkout:

```bash
export KIMINA_API_KEY=$(openssl rand -hex 24)
sbatch scripts/kimina/run_kimina.sbatch            # one node; Slurm options override its #SBATCH lines
cat logs/kimina-<job id>.url                       # written once the server answers
```

Then, in the shell that launches the eval:

```bash
export KIMINA_URL=$(cat logs/kimina-<job id>.url)  # and the same KIMINA_API_KEY
python -m scripts.common.suites serve apertus2/chonk/posttrain/sft --setup chonk-lc-16k-v0.2-sft-high \
    --task minif2f_lean4_test --task minif2f_lean4_valid --submit
```

Export both variables: `scripts/secrets.env` does not pass them on. Without `KIMINA_URL`, or with a server that has stopped, the eval generates everything and only then fails, so the server's job must outlast the eval. It serves until its time limit (`--time`, 11:59:00 by default) or `scancel`.

## Check the results

If the server answers HTTP 500 on every attempt for one proof but still checks a trivial snippet, the eval carries on and counts that sample as not passed. `sample_server_error` is the share of such samples, in the lm-eval results and on W&B (`<task>/sample_server_error`); the suite's table does not show it. Above 0, the score is a lower bound.

## What the job runs

| Part | From |
|---|---|
| Server | the commit in [`requirements/kimina-server.commit`](../requirements/kimina-server.commit), fetched once per commit into `$SCRATCH/evals-post-train/eval-envs/pinned/` ([`scripts/common/pinned_repo.sh`](../scripts/common/pinned_repo.sh)) and copied into the node's memory at each start |
| Python packages | [`requirements/kimina-runtime.lock`](../requirements/kimina-runtime.lock), in a Python 3.11 venv cached under `$SCRATCH/evals-post-train/eval-envs` |
| Lean 4.34.0 and Mathlib | the shared build under `LEAN_ROOT` on capstor, copied into the node's memory at each start (about 16 GB) |
| Lean REPL | the shared build `LEAN_REPL` on capstor |

To ship a newer server, change the commit; if its dependencies changed, edit `requirements/kimina-runtime.txt` and run `scripts/common/lock_requirements.sh`. `KIMINA_PORT` (8100), `KIMINA_REPLS` (32) and `KIMINA_URL_FILE` are optional.

The server compiles code written by the model, and the `gym_compat` metric does not screen it: treat the server's node as running untrusted code.
