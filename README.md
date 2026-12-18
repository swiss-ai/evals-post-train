# Evals-Post-Train Evaluations

Evaluation infrastructure for LLMs on CSCS Alps (Clariden), with results in W&B. Five evaluation frameworks run side by side, each with its own folder in `scripts/`, entry point, environment and doc:

| Framework | Benchmarks | Entry point | Docs |
|---|---|---|---|
| [lm-evaluation-harness](https://github.com/swiss-ai/lm-evaluation-harness) | Standard benchmarks (MMLU, GSM8K, ...), task suites, LLM judges | `scripts/lm_eval_harness/launch_evaluations.sh` | [docs/lm-eval-harness.md](docs/lm-eval-harness.md) |
| [Inspect AI](https://inspect.aisi.org.uk/) | Benchmarks with their own scorer, judge or simulated user (tau2-bench, HLE, AA-LCR, ...) | `scripts/inspect_ai/run_inspect_eval.sh` | [docs/inspect-ai.md](docs/inspect-ai.md) |
| [Harbor](https://github.com/harbor-framework/harbor) | Agentic coding and terminal benchmarks (SWE-bench, Terminal-Bench, DeepSWE, Aider Polyglot, ...) | `scripts/harbor/run_harbor_eval.sh` | [docs/harbor.md](docs/harbor.md) |
| [EvalScope](https://github.com/modelscope/evalscope) | SWE-bench Verified / Pro, LiveCodeBench | `scripts/evalscope/run_evalscope_eval.sh` | [docs/evalscope.md](docs/evalscope.md) |
| [gaia2-runner](https://github.com/facebookresearch/meta-agents-research-environments/tree/main/gaia2-cli) | Omnilingual GAIA2 (agents on simulated phone apps, 10 languages) | `scripts/gaia2/run_gaia2_eval.sh` | [docs/gaia2.md](docs/gaia2.md) |

Multimodal benchmarks (MMStar, MMMU, ChartQA) run through lmms-eval against a served endpoint: [docs/lmms-eval.md](docs/lmms-eval.md).

`scripts/aaii/` has Artificial Analysis's versions of some benchmarks ([docs/inspect-ai.md](docs/inspect-ai.md)). Results: [docs/results.md](docs/results.md) (W&B, tables, Every Eval Ever / Hugging Face exports). Every launcher takes the same sampling flags (`--temperature`, `--top-p`, `--top-k`, `--min-p`, `--repetition-penalty`) over one default policy: [docs/sampling.md](docs/sampling.md). The same goes for thinking and reasoning effort (`--enable-thinking`, `--no-enable-thinking`, `--reasoning-effort`): [docs/thinking.md](docs/thinking.md), and optional checkpoint metadata (`--meta key=value`, `--checkpoint-metadata <file>`): [docs/checkpoint-metadata.md](docs/checkpoint-metadata.md). A comparison's benchmarks, repeats and per-setup flags are written down in a suite file: [docs/suites.md](docs/suites.md). Its miniF2F (Lean) rows need a Lean server job of their own: [docs/kimina.md](docs/kimina.md).

### How a run can be set up

| Framework | Model | Runner runs on | Task containers |
|---|---|---|---|
| lm-eval-harness | an OpenAI-compatible endpoint¹ (`completions` or `chat-completions`) | Clariden CPU job (`run_lm_eval.sbatch`) | — |
| Inspect AI | an OpenAI-compatible endpoint¹ (`--api-base-url`), or an Inspect provider (`--model anthropic/...`) | local machine, or Clariden CPU job in a CSCS container (`run_inspect_eval.sbatch`) | local Docker, `--sandbox local` without Docker, or Kata microVMs through OpenSandbox (`--sandbox opensandbox`) |
| Harbor | an OpenAI-compatible endpoint¹; `--gold`: no model | local machine, Clariden CPU job (`run_harbor_eval.sbatch`), or a Kubernetes pod | local Docker, Kubernetes pods (`--sandbox k8s`; Breithorn from Clariden), or Kata microVMs through OpenSandbox (`--sandbox opensandbox`) |
| EvalScope | an OpenAI-compatible endpoint¹ (tool calling for the default agent); `--gold`: no model | local machine, Clariden CPU job (`run_evalscope_eval.sbatch`), or a Kubernetes pod | local Docker, Kubernetes pods (`--sandbox k8s`; Breithorn from Clariden), or Kata microVMs through OpenSandbox (`--sandbox opensandbox`) |
| gaia2-runner | an OpenAI-compatible endpoint¹ the sandboxes reach (the gateway; tool calling); `--gold`: no model | local machine, Clariden CPU job (`run_gaia2_eval.sbatch`), or a Kubernetes pod | Kata microVMs through OpenSandbox (always) |

¹ The CSCS serving API (`https://api.swissai.svc.cscs.ch/v1`), which serves only models launched and registered there, or a server you start yourself, e.g. `vllm serve <checkpoint>` on a Clariden node, passed by its own URL (no registration). [Or the gateway without a rate limit](#deployed-serving-model).

A model of your own can also be served by a Slurm job of yours, on several nodes if it needs them, with no gateway between: [serve it and launch the evals as separate jobs](#serving-only-evals-in-separate-jobs), or [serve and evaluate in one job](#serving-the-model-in-the-eval-job-direct-route).

Every runner can also run from the prebuilt image (`containers/Dockerfile.eval`, [details](docs/lm-eval-harness.md#prebuilt-evaluation-image-no-installs-at-run-time)), which installs nothing at run time.

### Chat template

- **lm-eval, post-trained models:** by default generative tasks go to `/v1/chat/completions`, where the **server** applies the template and parses reasoning, and log-likelihood tasks to `/v1/completions` ([`--api-endpoint`](docs/lm-eval-harness.md#options--key-hyperparameters)). Add `--chat-template-by-type` to score the log-likelihood tasks (multiple choice) without the template: through it such a task measures how likely the model is to start its reply with the answer, not the raw continuation.
- **lm-eval, base models:** never a template: `--no-chat-template`.
- **lm-eval, post-trained Apertus 2:** it has no Jinja template: `--chat-format apertus2 --tokenizer <dir or name> --max-length <max-model-len>`, and a server with the `apertus-common` vLLM plugin ([details](docs/lm-eval-harness.md#apertus-2-native-format)).
- **Inspect, Harbor, EvalScope:** they send chat requests, so the **server** applies the template, normally the model's own from `tokenizer_config.json` ([Inspect](docs/inspect-ai.md#chat-template)). The exception is EvalScope's `--completions` for base models: plain text to `/v1/completions`, no template ([details](docs/evalscope.md)). For Apertus 2 the server needs the `apertus-common` vLLM plugin ([setup](docs/thinking.md#apertus-2-on-v1chatcompletions-temporary)).

### Thinking models, judges, sampling

- **Thinking models:** no deterministic settings (keep the thinking profile in `configs/sampling_defaults.json`), and generally report repeated scores (`--repeat-config`, [docs/repeated_sampling.md](docs/repeated_sampling.md)).
- **Judges:** no self-grading (biased); use a separate, fixed judge model.
- **Sampling and thinking flags:** one policy for all launchers, changed in `scripts/common/` ([sampling](docs/sampling.md), [thinking](docs/thinking.md)).

---

## Quick Start

Every evaluation needs a served model. Either use one that is already deployed, or launch your own with the evals in the same Slurm job.

### Deployed serving model

A model already behind an OpenAI-compatible endpoint, here the CSCS serving API (`https://api.swissai.svc.cscs.ch/v1`; a server you started yourself works the same, passed by its own URL). Nothing is launched: the commands only send requests. The CSCS serving key is read from `scripts/secrets.env` (see [Credentials](#credentials)).

The alternative gateway without a rate limit, `https://api.inference.cscs.ch/v1` (`swissai_gateway_unlimited` in `configs/endpoints.json`; model ids like `swiss-ai/Apertus-v1.5-70B-thinking`, see `GET /v1/models`), takes a personal key from [ui.inference.cscs.ch](https://ui.inference.cscs.ch): set `CSCS_SERVING_API_PERSONAL` and the runners pick it for this URL (see [Credentials](#credentials)), e.g. for Inspect:

```bash
scripts/inspect_ai/run_inspect_eval.sh --task gsm8k \
  --model swiss-ai/Apertus-v1.5-70B-thinking --api-base-url https://api.inference.cscs.ch/v1 --limit 5 --no-wandb
```

**lm-evaluation-harness**: GSM8K with chain of thought, 5 samples. `--model` is also the tokenizer's name, so it must be a Hugging Face name or a path; `--api-model-name` is the name the endpoint serves the model under.

```bash
bash scripts/lm_eval_harness/launch_evaluations.sh single --task gsm8k_cot --model Qwen/Qwen3.6-35B-A3B --limit 5 --no-wandb \
  --api-base-url https://api.swissai.svc.cscs.ch/v1 --api-model-name RCP-AIaaS/Qwen/Qwen3.6-35B-A3B
```

**lm-evaluation-harness, Apertus 2 native format**: a served Apertus 2 checkpoint through the CSCS serving API, 5 samples. `--tokenizer` is a local directory with the verified Apertus 2 instruct tokenizer that `apertus-common` names: [`tokenizers/Apertus_2_instruct`](https://github.com/swiss-ai/apertus-omni-tokenizer/tree/b801ff1b00d933d10bba90b0c22307157299faa7/tokenizers/Apertus_2_instruct) in `swiss-ai/apertus-omni-tokenizer` (evals-svc's Chonk/Megachonk evaluation tokenizer lacks the control tokens and is rejected), `--max-length` is the server's `--max-model-len`. Installs the pinned `apertus-common` commit ([details](docs/lm-eval-harness.md#apertus-2-native-format)).

```bash
bash scripts/lm_eval_harness/launch_evaluations.sh single --task gsm8k --limit 5 --no-wandb \
  --api-base-url https://api.swissai.svc.cscs.ch/v1 \
  --api-model-name SwissAI-Research/swiss-ai/chonk-lc-16k-v0.1-ep1-iter_0019374 \
  --chat-format apertus2 --tokenizer <tokenizer dir> --max-length 32768
```

**Inspect AI**: tau2-bench retail, a served model as the simulated customer.

```bash
scripts/inspect_ai/run_inspect_eval.sh --task tau2_retail \
  --model RCP-AIaaS/Qwen/Qwen3.6-35B-A3B --api-base-url https://api.swissai.svc.cscs.ch/v1 \
  --model-role user=openai-api/swissai/RCP-AIaaS/Qwen/Qwen3.6-35B-A3B --limit 5 --no-wandb
```

**Harbor**: SWE-bench Verified and Terminal-Bench 2, two tasks each, task containers as pods in Breithorn's `rob-poc` namespace (your kubeconfig must point at Breithorn).

```bash
SANDBOX_K8S_NAMESPACE=rob-poc scripts/harbor/run_harbor_eval.sh --benchmark swe_bench,terminal_bench_2 --sandbox k8s \
  --model RCP-AIaaS/Qwen/Qwen3.6-35B-A3B --api-base-url https://api.swissai.svc.cscs.ch/v1 --limit 2 --no-wandb
```

**EvalScope**: SWE-bench Verified and Pro, two instances each, sandboxes in local Docker. The default agent works through tool calls, so the served model needs tool calling.

```bash
scripts/evalscope/run_evalscope_eval.sh --benchmark swe_bench,swe_bench_pro --limit 2 --no-wandb \
  --model <served model with tool calling> --api-base-url https://api.swissai.svc.cscs.ch/v1
```

**Omnilingual GAIA2**: five German execution scenarios, each in a Kata microVM on OpenSandbox (`OPENSANDBOX_API_KEY`). The agent calls the model from inside the sandbox, so the endpoint must be one the sandbox reaches, and serve tool calls.

```bash
scripts/gaia2/run_gaia2_eval.sh --model SwissAI-Research/swiss-ai/chonk-lc-16k-v0.2-sft \
  --api-base-url https://api.swissai.svc.cscs.ch/v1 --language deu_Latn --subset execution --limit 5 --no-wandb
```

**Suites**: a whole comparison (every benchmark, for each model setup) from one suite file. Without `--submit` it only prints the launch commands ([docs/suites.md](docs/suites.md)).

```bash
python -m scripts.common.suites run apertus2/chonk/posttrain/sft --api-base-url https://api.swissai.svc.cscs.ch/v1 \
  --helper-url <gpt-oss server, docs/custom-tau2.md> --judge-url <judge server, docs/suites.md> --model chonk-lc-16k-v0.2-sft-high=<served name> --limit 5 --no-wandb      # add --submit to launch
```

### Launching the serving model

A checkpoint that is not on the CSCS serving API: one command submits **one Slurm job** that serves it with vLLM and runs your eval commands against the server, which they find at `$EVAL_API_BASE_URL`. Run it on a Clariden login node, from this checkout. Qwen3-32B on one node, lm-eval GSM8K, 3 samples (lm-eval needs a Hugging Face name or path as `--tokenizer`, not the served name):

```bash
scripts/direct_serving/job.sh \
  --model /capstor/store/cscs/swissai/infra01/hf_models/models/Qwen/Qwen3-32B --served-model-name qwen3-32b \
  --nodes 1 --time 01:00:00 --environment containers/env_vllm_0.30.0.toml \
  --framework-args "--tensor-parallel-size 4 --max-model-len 32768 --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser hermes" \
  --eval 'bash scripts/lm_eval_harness/launch_evaluations.sh single --task gsm8k_cot --model qwen3-32b --api-base-url "$EVAL_API_BASE_URL" --api-model-name qwen3-32b --tokenizer Qwen/Qwen3-32B --limit 3 --no-wandb' \
  --submit
```

`--submit` prints the job id; without it the job script is printed. Logs: `<run folder>/logs/<job id>/`, printed at submission ([artifacts](docs/artifacts.md)). More examples (several evals in one job, a suite setup, Chonk on 20 nodes) and all options: [the direct route](#serving-the-model-in-the-eval-job-direct-route).

### Smoke-test options

`--limit N` is a random subset of N samples per task (seed 42, so the same subset on every run) in every framework, not the first N. lm-eval, EvalScope and Harbor also take a fraction below 1 (`--limit 0.5`: a random half); Inspect takes whole numbers only.

The examples above are smoke tests, hence `--no-wandb`. Otherwise every framework uploads the results to W&B whenever a W&B key is available, by default to `apertus/e-p-t-pool` (change it with `--wandb-entity`/`--wandb-project`, skip it with `--no-wandb` or `WANDB_MODE=disabled`; `--gold` runs are never uploaded). Each doc has more: Clariden jobs, checkpoints, reference-solution (gold) checks, judges, reasoning metrics.

---

## Serving only, evals in separate jobs

Serve each model once, for as long as your evals need, then run the evals against it from other jobs: single benchmarks, or a whole suite from one job. Run everything on a Clariden login node, from this checkout.

**1. Launch the model**, one job per model, on as many nodes as you want (`--nodes` per server, `--replicas` servers behind one URL). The `normal` partition allows up to 12 h; 24 h needs a partition that does.

```bash
JOB=$(scripts/direct_serving/job.sh \
  --model /capstor/store/cscs/swissai/infra01/hf_models/models/Qwen/Qwen3-32B --served-model-name qwen3-32b \
  --nodes 1 --time 12:00:00 --environment containers/env_vllm_0.30.0.toml \
  --framework-args "--tensor-parallel-size 4 --max-model-len 32768 --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser hermes" \
  --serve-only --submit)
```

**2. Wait until it is ready.** The URL file appears only once the server answers; loading can take half an hour. If the job leaves `squeue` without writing it, read `$LOGS/log.out`.

```bash
LOGS=$(scontrol show job --oneliner $JOB | grep -o 'WorkDir=[^ ]*' | cut -d= -f2)/logs/$JOB    # also printed at submission
cat $LOGS/endpoint_url      # http://<node>:8080/v1 (port 8090 with replicas)
URL=$(cat $LOGS/endpoint_url)
```

**3. Launch the evals**, one command per benchmark, each submitting its own jobs (for many benchmarks use [one eval job](#a-whole-suite-against-several-models) instead). They need no GPU, but Clariden's partitions give every job a whole node. The server needs no key: `TARGET_API_KEY=local` (lm-eval: `OPENAI_API_KEY=local`) keeps your CSCS key from being sent to it.

```bash
OPENAI_API_KEY=local bash scripts/lm_eval_harness/launch_evaluations.sh single --task gsm8k_cot \
  --model qwen3-32b --api-base-url "$URL" --api-model-name qwen3-32b --tokenizer Qwen/Qwen3-32B --limit 3 --no-wandb

TARGET_API_KEY=local sbatch scripts/inspect_ai/run_inspect_eval.sbatch --task gsm8k \
  --model qwen3-32b --api-base-url "$URL" --limit 3 --no-wandb --no-enable-thinking
```

**4. Cancel the server** once the evals are done: `scancel $JOB`. It does not end by itself before its time limit.

### A whole suite against several models

Serve x models of a suite, then run its y benchmarks against all of them from **one** one-node eval job: x × y scores on the models' nodes plus one.

```bash
# python3.11: a Clariden login node's python3 is too old
# 1. one serving job per model: checkpoint, nodes and server arguments come from the setup
#    (sft.json takes its setups from sft_models_serving.json; `suites show <suite>` lists them)
python3.11 -m scripts.common.suites serve apertus2/chonk/posttrain/sft \
  --setup chonk-lc-16k-v0.2-sft-high --setup chonk-lc-131k-v0.3-iter_0017903-high \
  --serve-only --time 12:00:00 --submit      # 20 nodes each; prints the next command with the job ids

# 2. one eval job for all of them (it starts once the servers have, and waits until they are ready).
#    --cancel-servers is not in the printed command: add it, or the servers run until their time limit or scancel
export HELPER_URL=<helper URL> JUDGE_URL=<judge URL>
python3.11 -m scripts.common.suites evaluate apertus2/chonk/posttrain/sft \
  --server chonk-lc-16k-v0.2-sft-high=<job id> --server chonk-lc-131k-v0.3-iter_0017903-high=<job id> \
  --helper-url "$HELPER_URL" --judge-url "$JUDGE_URL" --cancel-servers --submit
```

The eval job runs the models side by side: against each, up to `--parallel` lm-eval and Inspect rows at once (default: the setups' `launch.parallel`), then BFCL, tau2 and Harbor rows one at a time. `--framework` and `--task` select rows, e.g. to rerun the ones that failed or did not fit into the job's time limit (`--time`, default 12 h); `--limit` and `--no-wandb` make a smoke run. A failed row does not stop the others. Each server gets the load one job would give it, but what the models share gets it once per model: the helper and judge models, and for suites with Harbor rows the sandboxes. The eval job takes its node only once **every** server job has started, so servers that start early wait for the last one. `--cancel-servers` cancels a model's server once all its rows have exited successfully. That is no check of the scores (Inspect exits successfully when a task errors, BFCL when requests failed), so without the flag the server stays for a rerun. In a suite with Harbor rows, `--one-harbor-model-at-a-time` runs them for one model at a time, so that the sandboxes see one model's concurrency, not the sum; those rows then take as many times longer. The tau2 rows need the gpt-oss-120b helper server ([how](docs/custom-tau2.md#the-user-and-judge-model-of-apertus2chonkposttrainsft)) and the judged rows the gemma judge server ([how](docs/suites.md#the-helper-and-judge-models)), one more `--serve-only` job each (`serve <suite> --setup judge --setup helper --serve-only --submit`). How long the whole suite takes, and how many models one eval node can drive, has not been measured.

An eval job still queued or running when the server ends fails, so give the server enough time for the queue too. The server has no authentication: anyone who reaches its node on the cluster network can use it.

---

## Serving the model in the eval job (direct route)

For a checkpoint that is not on the CSCS serving API, or too big for one node, one command starts **one Slurm job** that serves the model and runs the evals against it, each part as a step in its own container:

```
sbatch                       scripts/direct_serving/job.py
|- srun   model server(s)    serving image (vLLM), one step per node, Ray across the nodes of a replica
'- srun   eval command 1, 2  prebuilt eval image, one after another, against http://127.0.0.1:8080/v1
```

- **Server**: started by model-launch's job script with OpenTela, metrics and telemetry off, so nothing registers on the serving gateway and its 503s and rate limits never reach a run.
- **Evals**: launcher commands of any of the four frameworks (`--eval`, repeatable), run in order once `/health` answers, in the [prebuilt eval image](docs/lm-eval-harness.md#prebuilt-evaluation-image-no-installs-at-run-time). They find the server's URL in `$EVAL_API_BASE_URL`. The model loads once for all of them.
- **End**: status 1 if the server died or any command failed; a failed command does not stop the next one.
- **Suite**: a setup's `launch` block (checkpoint, serving EDF, nodes, time, parallelism) and `serving` arguments are read by `--suite` and `--setup` ([docs/suites.md](docs/suites.md)).

Run it from this checkout (on storage the compute nodes see) on a Clariden login node, with `scripts/direct_serving/job.sh` (it builds its own pinned venv: nothing to install by hand). `--submit` submits and prints the job id; without it the job script is printed. Logs are in `<run folder>/logs/<job id>/` ([artifacts](docs/artifacts.md)): `log.out` for the commands, `replica_0.out`/`.err` for the server.

**A model by hand**: Qwen3-32B on one node, Inspect and lm-eval, 3 samples each. lm-eval needs a Hugging Face name or path as `--tokenizer`, not the served name.

```bash
scripts/direct_serving/job.sh \
  --model /capstor/store/cscs/swissai/infra01/hf_models/models/Qwen/Qwen3-32B --served-model-name qwen3-32b \
  --nodes 1 --time 01:00:00 --environment containers/env_vllm_0.30.0.toml \
  --framework-args "--tensor-parallel-size 4 --max-model-len 32768 --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser hermes" \
  --eval 'scripts/inspect_ai/run_inspect_eval.sh --task gsm8k --model qwen3-32b --api-base-url "$EVAL_API_BASE_URL" --limit 3 --no-wandb --no-enable-thinking' \
  --eval 'bash scripts/lm_eval_harness/launch_evaluations.sh single --task gsm8k --model qwen3-32b --api-base-url "$EVAL_API_BASE_URL" --api-model-name qwen3-32b --tokenizer Qwen/Qwen3-32B --limit 3 --no-wandb' \
  --submit
```

**A suite setup**: Chonk (`apertus2/chonk/posttrain/sft`, setup `chonk-lc-16k-v0.2-sft-high`) on 20 one-node replicas; the setup supplies checkpoint, EDF, nodes, 24 h (`--time` overrides) and the Apertus 2 serving arguments. The server's image lacks the `apertus-common` vLLM plugin, so it is installed via `--pre-launch-cmds` (commit pinned in `requirements/apertus2.txt`, [details](docs/thinking.md#apertus-2-on-v1chatcompletions-temporary)).

```bash
scripts/direct_serving/job.sh --suite apertus2/chonk/posttrain/sft --setup chonk-lc-16k-v0.2-sft-high --time 01:00:00 \
  --pre-launch-cmds "pip install -q --no-deps --force-reinstall --ignore-requires-python 'git+https://github.com/swiss-ai/apertus-common.git@<pin of requirements/apertus2.txt>'" \
  --eval 'scripts/inspect_ai/run_inspect_eval.sh --task gsm8k --model chonk-lc-16k-v0.2-sft-high --api-base-url "$EVAL_API_BASE_URL" --limit 5 --no-wandb' \
  --submit
```

Slurm options (`--partition`, `--qos`, `--account`, `--reservation`), the eval image and everything else: [docs/direct-serving.md](docs/direct-serving.md).

---

## Credentials

All keys go in one file, `scripts/secrets.env` (in `.gitignore`), one `NAME=value` per line; fill in the ones you have:

```bash
cp scripts/secrets.env.example scripts/secrets.env
```

Every runner reads it (`scripts/common/secrets.sh`). A variable already set in the environment wins over the file, e.g. `WANDB_API_KEY=... bash scripts/...` for a one-off.

The CSCS key is chosen by URL: `https://api.inference.cscs.ch` takes `CSCS_SERVING_API_PERSONAL`, every other URL `CSCS_SERVING_API`. The runners pass it on to their tools themselves: a judge on `api.inference.cscs.ch` needs no key but `CSCS_SERVING_API_PERSONAL`, and `TARGET_API_KEY` is only set to override the model under test's key.

| Variable | Read by | Required for |
|---|---|---|
| `HF_TOKEN` | lm-eval jobs, `run_inspect_eval.sbatch` | Gated/rate-limited Hugging Face datasets and models (most task suites). |
| `CSCS_SERVING_API` | all four frameworks, the AA scripts | LLM-as-a-judge evals (e.g. AlpacaEval) and any `--api-base-url` run against CSCS serving. Key can be obtained [here](https://serving.swissai.cscs.ch). Not needed to serve and evaluate in the direct route, only for a judge on the CSCS serving API. |
| `CSCS_SERVING_API_PERSONAL` | all four frameworks, `run_bfcl.sh`, `run_tau2_bench.sh`, `run_automation_bench.sh` | `--api-base-url https://api.inference.cscs.ch/v1` runs, and LLM judges on that URL. Key from [ui.inference.cscs.ch](https://ui.inference.cscs.ch). |
| `OPENAI_API_KEY` | lm-eval jobs, `run_inspect_eval.sbatch` | The optional `gpt` suite (falls back to `CSCS_SERVING_API` in lm-eval jobs), and Inspect `openai/...` model roles. |
| `WANDB_API_KEY` | all four frameworks | Uploading results to Weights & Biases. |
| `TAVILY_API_KEY` | `run_inspect_eval.sh` | Optional: BrowseComp on the live web (`scripts/inspect_ai/tasks/browsecomp_search.py`). |
| `CRITPT_API_KEY` | `run_inspect_eval.sh` | Optional: grading for CritPt (`scripts/aaii/aa_critpt.py`); ask critpt@artificialanalysis.ai for access. Without it, the submissions are written to a local file. |
| `OPENSANDBOX_API_KEY` | `run_harbor_eval.sh`, `run_evalscope_eval.sh`, `run_inspect_eval.sh`, `run_gdpval.sh`, `run_gaia2_eval.sh` | `--sandbox opensandbox` (`--sandbox-backend opensandbox` for `run_gdpval.sh`); always for `run_gaia2_eval.sh`. |
| `ANTHROPIC_API_KEY` or `PORTKEY_API_KEY` | `run_harbor_eval.sh` | Senior SWE-bench model runs: its LLM graders, part of the reward. Without either, the runner refuses such a run (`--gold` needs neither). |

---

## Contributing

Adding a benchmark or a framework, fixing a bug, running the tests, changing a dependency: [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Repository Structure

```
evals-post-train/
├── scripts/
│   ├── lm_eval_harness/   # launch_evaluations.sh: the lm-eval launcher, chunked resumable Slurm jobs (an endpoint); judges
│   ├── direct_serving/    # job.py: one Slurm job that serves a model and runs evals against it; inline_slurm/: sbatch and srun that run in place
│   ├── inspect_ai/        # run_inspect_eval.sh/.sbatch, sandbox_patches/, opensandbox_sandbox.py (the opensandbox sandbox provider)
│   ├── harbor/            # run_harbor_eval.sh/.sbatch, run.py (benchmarks), k8s/docker/opensandbox environments, task_patches.py
│   ├── evalscope/         # run_evalscope_eval.sh/.sbatch, run.py, SWE-bench scorer
│   ├── lmms_eval/         # run_lmms_eval.sh/.sbatch: multimodal benchmarks against an endpoint, check_run.py (did it really succeed)
│   ├── custom/            # run_bfcl.sh, run_tau2_bench.sh and run_automation_bench.sh (+ .sbatch): BFCL v3/v4, tau2-bench and AutomationBench as upstream ships them, docs/custom-*.md
│   ├── megatron_convert/  # convert_megatron_checkpoint.sbatch: a Megatron checkpoint to an HF one
│   ├── gaia2/             # run_gaia2_eval.sh/.sbatch, run.py (configs per language and subset, summary.json), opensandbox_launcher.py (gaia2-runner's containers as Kata microVMs)
│   ├── aaii/              # Artificial Analysis protocol: Inspect tasks (*.py) and standalone runners (run_*.sh)
│   ├── common/            # suites/ (suite files: `plan`, `flags`, `run`; schema, flags, runners and cli modules), sampling.py, thinking.py and checkpoint_metadata.py (shared sampling, thinking and checkpoint metadata), k8s_sandbox.py (task containers as pods: Harbor, EvalScope), opensandbox_sandbox.py (as Kata microVMs: EvalScope; Harbor's cleanup), dockerfile_replay.py (Dockerfiles replayed where images can't be built: Harbor, Inspect), wandb.sh (the W&B upload rule), lock_requirements.sh and locked_venv.sh (dependency locks)
│   └── results/           # W&B upload, tables, exports
├── configs/               # sampling_defaults.json, agent_allowlists.json, suites/ (comparison definitions), export mappings
├── containers/            # Enroot/Pyxis configs (serving images, env_vllm_apertus2.toml for Apertus 2) and the prebuilt evaluation image (Dockerfile.eval)
├── requirements/          # Dependencies per framework environment: .txt (edited) and .lock (generated; see CONTRIBUTING.md for what installs which)
├── docs/                  # One doc per framework (gaia2.md for Omnilingual GAIA2), plus direct-serving.md, results.md, sampling.md, thinking.md, checkpoint-metadata.md, suites.md, kimina.md, artifacts.md and repeated_sampling.md
└── tests/
```
