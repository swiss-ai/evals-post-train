# Direct serving: a model in a Slurm job of your own

`scripts/direct_serving/job.py` writes one Slurm job that serves a model and runs eval commands against it on the same nodes, or [only serves it](#serving-only-evals-in-jobs-of-their-own) for evals in jobs of their own. The model loads once, however many commands follow, and the evals call the server directly (on `127.0.0.1` inside the job): no serving gateway sits between them, so its 503s, rate limits and header timeout never reach a run.

```
sbatch
|- srun   model server(s)        model-launch's own job script
'- srun   eval command 1, 2, ..  in the eval image, one after another (or --parallel N at a time)
```

The serving half is model-launch's rendering of a serving job (head and follower scripts, Ray across the nodes of a replica) with OpenTela, metrics and telemetry off, so a model on several nodes works. Every serving node runs with `RAY_TMPDIR=/tmp/ray-$SLURM_JOB_ID` (before `--pre-launch-cmds`, which can override it): Ray records its cluster address in a file under its temp dir, and with a temp dir shared between jobs (`TMPDIR` on scratch) a second job overwrites the first one's address and the first one's vLLM fails with `Failed to connect to Ray cluster`. Only the end of that script is replaced: this job waits for `/health`, runs the commands, and ends, where model-launch waits for the server to exit. If the server dies before it is ready or during a command, the job stops that command and ends with status 1.

## Serving only, evals in jobs of their own

With `--serve-only` (instead of `--eval`/`--serial-eval`) the job loads the model and keeps serving it until `scancel`, the time limit or the server dies (status 1). Once `/health` answers, it writes the URL other jobs reach it at, `http://<head node>:<port>/v1`, to `logs/<job id>/endpoint_url` in the job's [run folder](artifacts.md); the port is the router's with several replicas. How to launch evals against it: [README](../README.md#serving-only-evals-in-separate-jobs).

The server and the router listen on the node's network address and have no authentication: whoever reaches the node on the cluster network can use them. The job does not end by itself when the evals are done, so cancel it then.

## The eval job: one node for several servers

`scripts/direct_serving/eval_job.py` makes a one-node job that serves nothing: each `--eval JOB_ID COMMAND` (and `--serial-eval`) runs against the server of that `--serve-only` job, as it would inside a serving job (preflight first, the prebuilt eval image, lm-eval's jobs in place, `--parallel N` per server, `$EVAL_API_BASE_URL`). The groups of the servers run side by side, so judge endpoints, helper models and sandboxes see every group's load at once. The servers check no key, so lm-eval, which would else send them the CSCS key, gets `EVAL_ENDPOINT_KEY=local` (unless set) as the endpoint's key; an `OPENAI_API_KEY` you export still wins. `OPENAI_API_KEY` itself is left alone, so a row that needs OpenAI (an Inspect `openai/...` role, say) finds yours in the environment or `scripts/secrets.env`. It needs no venv: `python3.11 -m scripts.direct_serving.eval_job` on a Clariden login node.

- It is submitted with `--dependency=after:` on the server jobs, so it takes no node while they queue; then it waits for each server's `endpoint_url` (it asks Slurm for the folder each server job runs in). Its own logs are in a run folder named after the job.
- A server job that ends stops the commands against it, which then fail; the other groups go on. The job ends with status 1 if any command failed.
- `--exclusive-eval JOB_ID COMMAND` runs like `--serial-eval`, after the server's other commands, but only while no other server runs its own: for what all servers share, such as Harbor's sandboxes.
- `--cancel-servers` cancels a server's job once every command against it has exited successfully; otherwise it keeps serving. That is no check of the scores: some runners exit successfully with failed samples.
- `--time` (default 12:00:00) is its only limit; `--mount` the models' directories (for their tokenizers) and where results go. It takes the other Slurm and image options of `job.py`.

For a suite, [`suites evaluate`](suites.md#serving-first-serve---serve-only-and-evaluate) writes this command.

## Several replicas

`--replicas N` (or a setup's `launch.replicas`) serves N copies of the model in the one job, each on `--nodes` nodes, so the job takes N times as many. The evals then call `scripts/direct_serving/router.py` on the head node (port 8090; `$EVAL_API_BASE_URL` points at it, its log is `logs/<job>/router.log`). The job counts the server as ready once every replica's `/health` answers, and ends with status 1 if a replica or the router dies.

The router pins each request to one data-parallel rank of one replica (vLLM's `X-data-parallel-rank` header). A chat that grows turn by turn goes back to the engine that answered the longest part of its message list, where its history is still in the prefix cache, unless that engine has more than 4 requests more than the idlest one. Anything else goes to the least busy engine, the replicas taken in turn (so new chats fill one rank of every replica before a second rank of any). A caller that gives up on a request closes it on the engine too. Requests without a message list (`/v1/completions`) are only balanced.

For agent traffic this is the fast layout. The Chonk setups of `configs/suites/apertus2/chonk/posttrain/sft_models_serving.json` are 20 replicas of one node, DP4 EP4: expert parallelism steps every rank of a replica together, so a replica inside one node never waits on the network, and one engine's long prefill stalls only the other three. They use `--data-parallel-backend mp`: with Ray, one of about 69 one-node replica launches hung at start-up (another process answered an engine's rendezvous port), and the job then holds its nodes until `--ready-timeout`. Measured on Clariden (2026-12-02, chonk-lc-131k-v0.3, a synthetic load shaped on SWE-bench OpenCode trials with a quarter of the requests generating without end; per server):

| Server | Requests in flight | Affinity | Turn p50 | Decode per request | Turns/s |
|---|---|---|---|---|---|
| 2 nodes, DP8 EP8 | 80 | no | 13.5 s | 4.7 tok/s | 2.4 |
| 2 nodes, DP8 EP8 | 80 | yes | 5.4 s | 12.7 tok/s | 8.1 |
| 1 node, DP4 EP4 | 20 | yes | 2.7 s | 23.9 tok/s | 3.7 |
| 1 node, DP4 EP4 | 7 | yes | 1.5 s | 50.9 tok/s | 2.5 |

The whole 20-node job (chat requests through the router, same shape of load; the model ends many replies before the length asked for, so compare decode and first token rather than turn time with the table above):

| Requests in flight, all replicas | First token p50 | Turn p50 | Decode per request |
|---|---|---|---|
| 80 | 0.29 s | 0.75 s | 56 tok/s |
| 400 | 0.39 s | 1.7 s | 19 tok/s |

All replicas were ready after under 4 minutes and no request failed. In the same test with the Ray backend (200 requests in flight: 0.37 s, 1.3 s, 28 tok/s), 93 to 97% of prompt tokens came from the prefix cache, and the engines were idle again once the callers gave up. For scale, a live 2-node server under 80 SWE-bench trials decoded about 11 tok/s per request and hit the cache for 79%. A Harbor run through the router, `--model-tunnel` included, has not been made yet.

A `serve` command submits one job, which runs every row it selects on the same 20 nodes. Selecting one row with `--task` gives that benchmark its own:

```bash
python -m scripts.common.suites serve apertus2/chonk/posttrain/agentic_expert --setup chonk-lc-131k-v0.3-iter_0017903-high \
    --served-name chonk-v03 --framework harbor --task swe_bench_openhands --submit
```

The rows' `--max-concurrency` decides how many requests are in flight; the SWE and Terminal rows run 500 trials. Timed SWE-bench runs with OpenCode and the model tunnel (2026-12-02/03, 15 minutes at most) found two limits on the OpenSandbox side. Through the server's own proxy, which the runners no longer use ([harbor.md](harbor.md)), about 100 commands could run at once, and runs of 200 and 300 trials scored nothing. Through the sandbox gateway, 300 trials ran for 12 minutes without an error (48 scored, about 240 requests in flight at 48 tokens/s each), while of 600 trials only about 350 to 400 got a sandbox and 343 failed with `SandboxTimeoutException` waiting for one (50 scored by the same minute). The other agents and full-length runs were not timed.

## Preflight

A model takes up to half an hour to load, and a missing key used to show only after that: the runner checks its keys when it starts. So the job starts by running every `--eval` command once with `EVAL_PREFLIGHT=1`, in the eval image (which it pulls there, on the first run), before the model loads. Each runner (`scripts/common/preflight.sh`: `preflight_done`) stops right after its own checks of arguments and keys, before it installs, downloads or submits anything, and exits 0 (`preflight ok: <runner>`). The checks that matter most: a W&B upload that was asked for (`--wandb-entity`/`--wandb-project`, which the suites give) needs `WANDB_API_KEY`, `--sandbox opensandbox` needs `OPENSANDBOX_API_KEY`, and an lm-eval task whose Hugging Face dataset is gated (`gpqa*`, `flores_plus*`, `bouquet*`, `harmbench`, listed in `GATED_TASKS_PATTERN` of `launch_evaluations.sh`: add a task when its dataset is gated) needs an `HF_TOKEN` (environment or `scripts/secrets.env`) or a logged-in Hugging Face token file (not needed with `HF_HUB_OFFLINE=1` or `HF_DATASETS_OFFLINE=1`). If any command fails, the job logs every failure, never loads the model and ends with status 1. There is no switch to skip it: it takes seconds once the image is on the node.

A command of your own has to source `scripts/common/preflight.sh` and call `preflight_done` after its checks, or the preflight would run the whole eval before the model is there: each command gets 15 minutes (the first includes the image pull), then it is killed and counted as failed (exit 124).

## Run it

On a Clariden login node, from the root of this checkout; `scripts/direct_serving/job.sh` runs `job.py` from a cached venv of `requirements/direct-serving.lock` (the model-launch commit it renders its serving job from, pinned; `uv` finds or fetches the Python, 3.11 or newer), so there is nothing to install by hand. `DIRECT_SERVING_VENV` points it at another venv instead. 2-node Apertus 2 Chonk, one benchmark:

```bash
scripts/direct_serving/job.sh \
  --model /capstor/store/cscs/swissai/infra01/apertus_checkpoints/v2/hf/chonk/<checkpoint> \
  --served-model-name chonk --nodes 2 --time 04:00:00 \
  --environment containers/env_vllm_apertus2.toml \
  --framework-args "--trust-remote-code --dtype bfloat16 --max-model-len 4096 --tensor-parallel-size 1 --data-parallel-size 8 --data-parallel-size-local 4 --data-parallel-backend ray --enable-expert-parallel --all2all-backend allgather_reducescatter --moe-backend triton --numa-bind --load-format runai_streamer --gpu-memory-utilization 0.95 --max-num-seqs 8 --max-num-batched-tokens 512 --api-server-count 4" \
  --eval 'scripts/inspect_ai/run_inspect_eval.sh --task gsm8k --model chonk --api-base-url "$EVAL_API_BASE_URL"' \
  --submit
```

`--submit` prints the job id (`sbatch --parsable`); without it the job script is printed instead, to submit another way. The checkout is mounted into the eval image and the commands run from it, so it must be on storage the compute nodes see. Each `--eval` is first run once with `EVAL_PREFLIGHT=1` before the model loads (see [Preflight](#preflight)), then with `bash -c` from this checkout inside the eval image, in the order given; pass as many as you like, from any framework. Every command finds the server's URL in `$EVAL_API_BASE_URL`.

## The frameworks' commands

Use each framework's own launcher with `--api-base-url "$EVAL_API_BASE_URL"` and the name the server answers to (`--served-model-name`):

| Framework | Command |
|---|---|
| lm-eval-harness | `bash scripts/lm_eval_harness/launch_evaluations.sh single --task gsm8k --model <name> --api-base-url "$EVAL_API_BASE_URL" --api-model-name <name> --tokenizer <HF name or path>` |
| Inspect AI | `scripts/inspect_ai/run_inspect_eval.sh --task gsm8k --model <name> --api-base-url "$EVAL_API_BASE_URL"` |
| EvalScope | `scripts/evalscope/run_evalscope_eval.sh --benchmark swe_bench --sandbox <k8s or opensandbox> --model <name> --api-base-url "$EVAL_API_BASE_URL"` |
| Harbor | `scripts/harbor/run_harbor_eval.sh --benchmark swe_bench --sandbox <k8s or opensandbox> --model <name> --api-base-url "$EVAL_API_BASE_URL"` |

- **lm-eval submits Slurm jobs of its own**, and a job on another node could not reach the server on `127.0.0.1`. So every command finds `sbatch` and `srun` stand-ins first on `PATH` (`scripts/direct_serving/inline_slurm/`), which run the batch script or command in place, in the job's allocation. They can't emulate job arrays, so in a direct-serving job lm-eval's launcher (which sees `EVAL_INLINE_SLURM`, set for every command) runs `--failure-policy fail-fast` by default and refuses `resume`. They are a bridge for every command; an inline executor in lm-eval's launcher would replace them. The tokenizer must be a Hugging Face name or a path, not the served name.
- **Harbor and EvalScope's SWE-bench** run their task containers in a sandbox, which the compute node must be able to reach (Kubernetes access, or an OpenSandbox key in the environment or `scripts/secrets.env`, as for any run). The job does not provide one.
- **Keys:** the runners want a key for `--api-base-url` and the server in the job has none, so the job sets `TARGET_API_KEY` (the runners' variable for that endpoint's key) to `local` unless it is already set. `CSCS_SERVING_API` is not needed to serve or evaluate; it remains the key of a judge model on the CSCS serving API, read from the environment or `scripts/secrets.env`.
- **Apertus 2 over chat requests** needs the `apertus-common` plugin in the server ([setup](thinking.md#apertus-2-on-v1chatcompletions-temporary)).

## From a suite

A [suite](suites.md) setup with a `launch` block says how its model is served: `--suite` and `--setup` fill in the checkpoint, the serving EDF, the nodes, the replicas, the time and the framework arguments (the launch block's, then the setup's `serving` arguments, then `--framework-args`). The model is served under the setup's name unless `--served-model-name` says otherwise. What the command line names wins.

```bash
scripts/direct_serving/job.sh --suite apertus2/chonk/posttrain/sft --setup chonk-lc-16k-v0.2-sft-high \
  --eval 'scripts/inspect_ai/run_inspect_eval.sh --task gsm8k --model chonk-lc-16k-v0.2-sft-high --api-base-url "$EVAL_API_BASE_URL" --limit 5' \
  --submit
```

The Chonk setups' `serving` arguments need the `apertus-common` plugin, which the Apertus 2 image does not contain. Their launch block's `install` (`requirements/apertus2.txt`, the commit lm-eval uses too) installs it on every serving node, so there is nothing to pass; a launch without `--suite` has to pass the install as `--pre-launch-cmds` ([how](thinking.md#apertus-2-on-v1chatcompletions-temporary)), or the server exits at start-up with `invalid tool call parser: apertus2`.

## Options

| Option | |
|---|---|
| `--account`, `--partition`, `--qos`, `--reservation` | The job's Slurm options. The partition is `normal` unless you name another; the account defaults to your primary group. |
| `--environment` | EDF of the serving image. `containers/env_vllm_apertus2.toml` has the Apertus 2 vLLM image; `containers/env_vllm_0.30.0.toml` is the default one (model-launch's vLLM 0.30.0 image, arm64, with its multi-node network settings; Ray included). For Beverin (AMD MI300A, gfx942) use the ROCm EDFs: `env_vllm_apertus2_rocm.toml` (Chonk), `env_vllm_apertus1p5_rocm.toml` (Apertus 1.5), `env_vllm_rocm_0.29.toml` and `env_vllm_rocm_0.30.0.toml` (stock vLLM). They carry no RCCL/CXI hooks (with them RCCL hangs under model-launch). |
| `--framework-args` | After `--model`, `--served-model-name` and `--host`, which the launcher sets. The layout above is the validated 2-node one for Chonk: it needs `--api-server-count 4` (more front ends race at startup), and the engine takes about 8.5 minutes to be ready. |
| `--suite`, `--setup` | A suite setup's `launch` block ([above](#from-a-suite)); then `--model`, `--environment` and `--served-model-name` are optional, and so are `--nodes` and `--time`. |
| `--pre-launch-cmds` | A shell command every serving node runs before the server starts. |
| `--eval-image-commit` | The [prebuilt eval image](lm-eval-harness.md#prebuilt-evaluation-image-no-installs-at-run-time) the commands run in. Default: the last commit of this checkout that changed what the image is built from (`containers/Dockerfile.eval`, `requirements/`, the workflow), since CI builds an image only for those. The job refuses to start when ghcr does not have it yet (its build is still running, or the commit was never pushed), and writes the EDF that starts it. |
| `--artifacts-dir`, `--model-serve-id` | The job's [run folder](artifacts.md), which it is submitted from: `logs/<job id>/` holds its logs and script. Default id: the served model name (`eval_job.py`: the job name). Eval commands that name no folder of their own write into a serving job's. |
| `--mount` | A directory to mount in the eval image besides this checkout, `/users/$USER`, the scratch directories, the model's directory (`--model`, or the setup's `launch.model_path`; so the evals can read its tokenizer) and the artifacts dir (so the evals' results outlive the job; `--submit` creates it). A directory one of the others already holds is skipped. Repeatable. |
| `--serve-only` | Run no evals, [only serve](#serving-only-evals-in-jobs-of-their-own). |
| `--parallel N` | Run up to N of the `--eval` commands at once against the server (default: the setup's `launch.parallel` with `--suite`/`--setup`, else 1: one after another, each starting when the one before it is done). A small command (a `--limit` smoke) uses a fraction of what the server can take, so this is the way to use it. They start in the order given, share the server and its settings, and must not write to the same output directory. Each output line carries `[eval N]`; `== eval N finished` marks the end. |
| `--serial-eval COMMAND` | Like `--eval`, repeatable, but run one at a time **after** every `--eval` has finished (numbered after them). For the heavy agentic or sandboxed commands (tau2, BFCL, Harbor) that should not run beside others. At least one `--eval` or `--serial-eval` is needed, unless `--serve-only`. |
| `--time` | The model's load plus every command (the job has no other limit), or how long a `--serve-only` job serves. |
| `--replicas` | Servers of the model, each on `--nodes` nodes ([above](#several-replicas); default: the setup's `launch.replicas`, else 1). |
| `--ready-timeout` | Seconds to wait for the server (default 3600). |

All commands share one server, so they share its `--max-model-len`, chat template and plugins. A benchmark that needs other server settings gets its own job.

## Exit status

The job ends with status 1 if the server died or any command failed. A failed command does not stop the next one.
