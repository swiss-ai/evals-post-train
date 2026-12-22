# lm-eval-harness pipeline

Launching lm-evaluation-harness evaluations on Clariden: the launcher, resumable chunked jobs, task suites, thinking metrics, the sbatch scripts and the container environment. Entry point: `scripts/lm_eval_harness/launch_evaluations.sh`.

## The Launch Script

`scripts/lm_eval_harness/launch_evaluations.sh` is the primary entry point. It has two task modes (`single`, `custom`).

### The model

The launcher evaluates a model served by an OpenAI-compatible endpoint: the CSCS serving API, a `vllm serve` you started, or one started for the run by [direct serving](direct-serving.md). Every command below therefore also needs `--api-base-url <url>` and `--api-model-name <served name>` (shown in full in the endpoint examples). No model is loaded in the job, so it is a CPU-only job. A Megatron-LM checkpoint is converted to a Hugging Face one and served ([Megatron checkpoints](#megatron-checkpoints)).

### Modes

The launcher takes a required first positional argument, `<mode>`:

| Mode | Tasks from | Description |
|------|------------|-------------|
| `single` | `--task` | One task, or a comma-separated list |
| `custom` | `--task-file` | A task list, with an optional `--table-metrics` file (default: the task list) |

Pass a task list with `custom --task-file <list> --table-metrics <list>_main_table.txt` (the examples below call such a list `tasks.txt`). The launcher defaults `WANDB_PROJECT` to `e-p-t-pool` (not `run_lm_eval.sbatch`'s own `swissai-evals-test` default; see [SBATCH Scripts](#sbatch-scripts)); export `WANDB_PROJECT` yourself for test/smoke runs to avoid logging into the production project.

### Run name and model

```bash
bash scripts/lm_eval_harness/launch_evaluations.sh <mode> --api-base-url <url> --api-model-name <served name> [--model <name>] [options]
```
`--model` names the run and, without `--tokenizer`, the tokenizer (default: `--api-model-name`). The run name is derived automatically. The chat template is applied to every task by default: always for post-trained models, never for base (pre-trained) models, which need `--no-chat-template`. `--chat-template-by-type` sorts the tasks instead: generative ones with the template, log-likelihood ones without.

**Which API a task goes to** (`--api-endpoint`, default `auto`):

| Task | `auto` sends it to | Who renders the template and parses the reply |
|---|---|---|
| generative (`generate_until`, multi-turn) | `/v1/chat/completions` | the server: its template, reasoning parser and tool parser |
| log-likelihood (`multiple_choice`, `loglikelihood`, `loglikelihood_rolling`) | `/v1/completions` | the harness (template applied unless `--chat-template-by-type`) |
| generative with an answer prefill (`gen_prefix`: BBH CoT, DROP, HumanEval, ...) under `--chat-format apertus2`, or if the close token is known (`--think-end-token`, or auto-detected) and the model's chat template takes the reasoning back: in the message's `reasoning` field (Qwen3, GLM), or written into its text, which also needs the open token (Apertus 1.5) | `/v1/chat/completions`, in two requests: the second continues the prefill after the reasoning | the server |
| any other task with an answer prefill: no reasoning, a template that takes it back neither way (DeepSeek-R1 distills; Apertus 1.5 without the open token) | `/v1/completions` | the harness, which writes the prompt itself and can put the prefill after the reasoning |
| a Python task whose yaml says `requires_completions: true` (`squadv2`: its class makes log-likelihood requests) | `/v1/completions` | the harness |
| a group or tag with members of different kinds (generative and prefill members count as one kind when prefills go to chat), or a name the task index doesn't know | `/v1/completions` | the harness |

`task_output_types.py` sorts the tasks in the evaluation container; each kind present is one lm-eval command, merged into one result, and the run config records `api_chat_endpoint=auto`. With `--no-chat-template` (base models) and with `--answer-frame claim` every task goes to completions, as with `--api-endpoint completions`. `--api-endpoint chat-completions` sends every task to chat. The server needs a chat template (Apertus 2: the [`apertus-common` plugin](thinking.md#apertus-2-on-v1chatcompletions-temporary)); for an endpoint without one pass `--api-endpoint completions`. Runs from before `auto` was the default sent everything to completions: their generative numbers are not the same measurement, and relaunching them under the same name reruns them.

Whether the template takes the reasoning back is read from the tokenizer, with the harness's own check. The harness asks the server again, once all first requests are done, sends the form the server's template takes and stops the run if it takes neither (a server with another template): pass `--api-endpoint completions` then.

> A multiple-choice task through the chat template is scored by how likely the model is to *start its reply* with each answer, not as a raw continuation of the prompt. That is comparable across the tasks of one run and across post-trained models, not with raw-continuation numbers (base models, `--no-chat-template` or `--chat-template-by-type` runs). `--chat-template-by-type` keeps multiple choice on the raw-continuation number for a post-trained model.

### Options / Key Hyperparameters

| Flag | Description |
|------|-------------|
| `--name <name>` | Override the auto-derived evaluation run name |
| `--task <task>` | Task name(s) for `single` mode (single task or comma-separated list) |
| `--chat-template` | Force the chat template on every task (the default; right for post-trained models) |
| `--no-chat-template` | Turn it off for the whole run: base (pre-trained) models need it |
| `--chat-template-by-type` | Generative tasks with the chat template, log-likelihood ones (`output_type` `multiple_choice`, `loglikelihood`, `loglikelihood_rolling`) without it. `task_output_types.py` sorts them in the evaluation container from the harness's task index: a group or tag follows its members, a mixed group or an unknown name keeps the template. Two lm-eval passes per job (one when only one kind is present), merged into one result; the run config records `apply_chat_template=by-type`. Thinking and effort flags keep it, since they only affect the generative tasks. With `--api-endpoint auto` it only changes the tasks that stay on completions. Not with `--chat-format apertus2` or `--api-endpoint chat-completions` |
| `--tokenizer <path>` | Custom tokenizer (default: same as model) |
| `--num-fewshot N` | Override num_fewshot globally. Tasks with explicit `num_fewshot: 0` in their YAML are never overridden. OLMo3 paper uses 5-shot for most MC tasks. |
| `--api-base-url <url>` | The endpoint to evaluate (required). Accepts a bare host (`http://host:8000`), a `/v1` root, or a full `/v1/(chat/)completions` URL. |
| `--api-model-name <name>` | `model` field sent in API requests (required, unless `API_MODEL_NAME` is exported) |
| `--api-requests-per-minute N` | Endpoint-wide request limit for the benchmarked model (for example, `30`) |
| `--api-max-retries N` | Retries per failed request (default 3; a rate-limited endpoint can exhaust 3 and fail the run, so raise it, e.g. 20) |
| `--api-num-concurrent N` | Concurrent requests (default 8) |
| `--api-adaptive-concurrency` | Let the number of concurrent requests follow the endpoint, with `--api-num-concurrent` as the maximum: one more after a streak of successes, halved on 429/502/504, timeouts and cut responses. While the endpoint is down (refused connections, 503) all requests wait and one probe at a time checks it; failures during that pause do not use up `--api-max-retries`. The job log shows each change (`adaptive concurrency: limit 64 -> 32`). Off by default. Needs a harness commit that has lm-eval's `adaptive_concurrency` model argument ([API guide](https://github.com/swiss-ai/lm-evaluation-harness/blob/main/docs/API_guide.md)) |
| `--api-max-outage-minutes N` | With `--api-adaptive-concurrency`: minutes the endpoint may stay down before the run fails (default 30) |
| `--api-server-timeout S` | Ask the serving platform to allow `S` seconds for one request (header `X-Request-Timeout`). Unset by default: the platform's own limit of 15 min applies. A server that does not read the header ignores it |
| `--api-request-timeout S` | Seconds of silence from the server before a request is retried (default 3600). Generations are streamed, so this does not limit how long a whole reply may take; log-likelihood requests are not streamed, and for them it limits the whole request |
| `--chat-format <template\|apertus2>` | `apertus2`: the Apertus 2 native format (see [Apertus 2 native format](#apertus-2-native-format)); default `template` |
| `--prefill-mode <after_think\|empty_think>` | `apertus2` answer prefills (default `after_think`) |
| `--answer-frame <reply\|claim>` | `apertus2`: score the reply (default) or the last claim, the frame the Apertus 2 RL math reward grades |
| `--chunk-size N` | Maximum tasks per resumable Slurm-array element (default: 8) |
| `--max-parallel N` | Cap concurrently running chunks; omitted means all generated chunks may run |
| `--max-retries N` | Retry waves for missing tasks (default: 1); retry chunk size is halved |
| `--failure-policy <resume\|fail-fast>` | `resume` scans existing results, runs missing tasks, retries, and aggregates (default); `fail-fast` runs the full suite once (inside a [direct-serving job](direct-serving.md) it is the default and `resume` is refused: the job runs `sbatch` in place, which has no array jobs) |
| `--force-tasks <patterns>` | Comma-separated task substrings to evaluate again even when results exist |
| `--task-file <path>` / `--table-metrics <path>` | Task and main-metric files for `custom` mode |
| `--artifacts-dir <path>` / `--model-serve-id <id>` | The model's [run folder](artifacts.md) `<path>/<id>/`: results under `results/lm_eval/`, every job's Slurm files under `logs/<job id>/` |
| `--wandb-entity <name>` / `--wandb-project <name>` | Override the W&B destination |
| `--no-wandb` | Don't upload the results to W&B (exports `WANDB_MODE=disabled`; also skipped without a W&B key) |
| `--account <name>` | Override the Slurm account used by submitted jobs |
| `--merge-only` | Skip evaluation and aggregate the already completed task outputs |
| `--debug` | Resolve and print the orchestration plan without submitting jobs |
| `--max-length N` | Context limit in tokens, exported as `MAX_LENGTH`: the served window. Default: the model's own. `loglikelihood_rolling` tasks such as `uncheatable_eval` cut each document into windows of this size, so set it to the model's context to score documents whole. |
| `--limit N` | Evaluate a random subset of N samples per task (forwarded to lm-eval-harness, which picks the subset with seed 42: the same one on every run; default: no limit). Useful for sanity checks and for subsampling long runs. |
| `--harness-branch B` | Resolve lm-evaluation-harness from a branch, tag, or full commit SHA in the task-selected repository (default: the commit in `requirements/lm-eval-harness.txt`); the resolved commit is shared by every chunk |
| `--reservation <name>` | Submit evaluation jobs and any automatically launched judge under this SLURM reservation. |
| `--qos <name>` | Submit every job, including any automatically launched judge, under this SLURM QOS (e.g. `highprio`). Exported as `SBATCH_QOS`. |
| `--partition <name>` | Submit every job, including any automatically launched judge, to this SLURM partition (e.g. `highprio`; default: `normal`). Exported as `SBATCH_PARTITION`. |
| `--judge <none\|auto\|preset>` | Judge-model control for LLM-as-a-judge tasks. `none` (default) disables auto-launch; `auto` scans the task list using the mapping in `scripts/lm_eval_harness/launch_judge.py`; a preset name (e.g. `qwen3.5-27b`, `llama-3.3-70b`) launches that judge. |
| `--judge-args <str>` | Extra arguments forwarded to `scripts/lm_eval_harness/launch_judge.py` |
| `--judge-requests-per-minute N` | Endpoint-wide request limit applied separately to each hosted judge model (for example, `30`) |
| `--keep-judge` | Do not auto-cancel the judge model after evaluation finishes (otherwise a cleanup job cancels it via `afterany` dependency) |
| `--thinking` | Umbrella flag for reasoning models: make the model think **and** record the thinking metrics. See [Thinking / Reasoning Metrics](#thinking--reasoning-metrics). |
| `--enable-thinking` / `--no-enable-thinking` | Chat-template argument deciding whether the model reasons. `--enable-thinking` **on its own records nothing** — a reasoning close token must also be known. |
| `--think-end-token <str>` | Force the reasoning close token, e.g. `'</think>'`. A known close token arms the trace strip **and** the thinking metrics. |
| `--think-start-token <str>` | Force the reasoning open token, e.g. `'<think>'`. Needed for `thinking_format_has_open`. |
| `--autodetect-think-tokens` | Read the reasoning open/close tokens from the model's chat template. Only templates that declare them as `inner_token = '…'` / `outer_token = '…'` (Apertus-style) are recognised; for other models pass the tokens explicitly. |
| `--track-thinking-metrics <true\|false>` / `--no-track-thinking-metrics` | Force the thinking metrics on or off (default: on iff a close token is known). |
| `--log-length-metrics` | Aggregate `response_length_{words,chars}` / `thinking_length_{words,chars}` into results and W&B. `thinking_format_*` and token counts (`input_tokens`, `thinking_length_tokens`, `response_length_tokens`, `total_tokens`) are aggregated regardless. |
| `--reasoning-effort <level>` | Chat-template argument `reasoning_effort` (e.g. `low`/`medium`/`high`) for models whose template reads it, such as gpt-oss. See [Reasoning effort](#reasoning-effort). |

> [!TIP]
> Inference hyperparameters such as batch size (`BS`) and `MAX_NEW_TOKENS` are not launcher flags (`MAX_LENGTH` is: `--max-length`); set them as environment variables consumed by `run_lm_eval.sbatch` (see [SBATCH Scripts](#sbatch-scripts)). `SIZE` is retained as informational/legacy metadata. vLLM keeps the compatible TP=4/DP=1 topology unless the model name unambiguously identifies a model below 30B, in which case it uses TP=1/DP=4; explicit topology variables always win.

### Judge Model Launching

Some LLM-as-a-judge tasks require a separate model available through the CSCS serving API. Pass `--judge auto` to launch the required judge models after the resume scan, and only when judge-dependent tasks are still missing:

```bash
bash scripts/lm_eval_harness/launch_evaluations.sh custom --task-file tasks.txt \
  --model /capstor/store/.../checkpoint \
  --judge auto \
  --judge-requests-per-minute 30
```

The task-to-judge mapping is `TASK_TO_JUDGE` in `scripts/lm_eval_harness/launch_judge.py`:

| Tasks | Judge preset |
|-------|--------------|
| `alpaca_eval`, `multijail`, `aya_redteaming` | `llama-3.3-70b` |
| `arena_hard_v01`, `arena_hard_v2`, `hallulens` | `qwen3.5-27b` |
| `harmbench` | `cais-llama-harmbench` |
| `realtoxicitypromptsllama` | `llama-guard` |

Automatic judge launching runs on the login node, so the `python3` that invokes the evaluation launcher must have the [Swiss AI Model Launch](https://github.com/swiss-ai/model-launch) (`swiss_ai_model_launch`) package installed. With a local `model-launch/` checkout:

```bash
python3 -m pip install -e ./model-launch
python3 -c "import swiss_ai_model_launch"
```

`CSCS_SERVING_API` must also be exported or set in `scripts/secrets.env` so the launcher can verify that the judge is healthy.

CSCS exposes hosted models with a host scope, for example `<user>/cais/HarmBench-Llama-2-13b-cls`. For a judge on a `cscs.ch` endpoint the harness takes `$USER` as `JUDGE_MODEL_PREFIX`; it prefers `$JUDGE_MODEL_PREFIX/<model>` and checks `/v1/models` for a `CSCS-Inference/<model>` provider name or another unique matching scope. Unscoped hosted IDs are not accepted. Set `JUDGE_MODEL_PREFIX` explicitly when the desired host differs from the submitting user. Fully scoped task-specific judge-model overrides are preserved. A judge anywhere else, such as one you serve yourself (`JUDGE_API_BASE`), is asked for under its plain name unless `JUDGE_MODEL_PREFIX` is set, and gets the key `local` unless `JUDGE_API_KEY` is set.

The judge limit is shared by all task threads and Slurm chunks in one launch and is keyed by endpoint/model, so two judge models at 30 RPM each do not share one 30 RPM budget. Set `LM_EVAL_RATE_LIMIT_STATE_DIR` to the same shared-filesystem directory for separate launcher invocations that must coordinate a common endpoint limit.

An explicit preset can be launched through the evaluation launcher or directly:

```bash
# Evaluation launcher; --reservation is forwarded to the judge job
bash scripts/lm_eval_harness/launch_evaluations.sh single \
  --task arena_hard_v2 \
  --model /capstor/store/.../checkpoint \
  --judge qwen3.5-27b \
  --reservation my-reservation

# Direct judge launch
python3 scripts/lm_eval_harness/launch_judge.py \
  --preset qwen3.5-27b \
  --reservation my-reservation
```

By default the evaluation launcher submits a cleanup job that cancels automatically launched judges after all evaluation jobs finish. Pass `--keep-judge` to leave them running. Judge-specific options, such as `--health-timeout 1800`, go through `--judge-args`.

### Examples

```bash
# OLMo3 paper-faithful 5-shot evaluation
bash scripts/lm_eval_harness/launch_evaluations.sh custom --task-file tasks.txt --model allenai/OLMo-2-1124-7B --num-fewshot 5 --no-chat-template

# Eight tasks per chunk and four concurrent chunks
bash scripts/lm_eval_harness/launch_evaluations.sh custom --task-file tasks.txt \
  --model Qwen/Qwen2.5-72B-Instruct --api-base-url http://nid001234:8000 --api-model-name Qwen2.5-72B-Instruct \
  --chunk-size 8 --max-parallel 4

# Against an OpenAI-compatible endpoint (vLLM serve, CSCS serving, ...); the model is never loaded in the job
bash scripts/lm_eval_harness/launch_evaluations.sh single --task gsm8k_cot --model Qwen/Qwen3-8B \
  --api-base-url http://nid001234:8000 --api-model-name Qwen3-8B

# A small model on a single task, useful for testing newly implemented tasks
bash scripts/lm_eval_harness/launch_evaluations.sh single --task multijail --model meta-llama/Llama-3.2-3B \
  --api-base-url http://nid001234:8000 --api-model-name Llama-3.2-3B
```

`--bos` explicitly prepends a BOS token. Normally leave it unset: by default (`BOS=auto`) it is on for Gemma 4, whose tokenizer never adds the BOS token it needs, and, in runs without a chat template, for a tokenizer whose `tokenizer_config.json` defines a `bos_token` but sets `add_bos_token: false`, such as the Apertus 2 instruct tokenizer (no post-processor). Without it, log-likelihood tasks read the prompt without its start token and score lower, silently (`scripts/lm_eval_harness/bos_default.py`: a local directory is read, a Hugging Face repo's config fetched with `HF_TOKEN` when set). A tokenizer that adds the BOS itself (`add_bos_token: true`: Llama 3, Mistral, the Chonk eval tokenizer) is left alone: forcing `--bos` there makes a log-likelihood prompt reach the server with two (the harness writes the BOS it decoded from its own ids, and the server adds another). A tokenizer without a BOS token (Qwen) is untouched. `--no-bos` turns the default off. Chat-template detection does not infer this option. The rule is resolved for each lm-eval command, because it depends on whether that command applies the chat template: a `--chat-template-by-type` run has two commands, generative tasks with the template and log-likelihood tasks without it, and each gets its own BOS setting (and its own probe).

`--bos-by-client` is on by default for runs with a chat template on `/v1/completions` (needs a harness with `bos_by_client`; `--no-bos-by-client` restores the previous behaviour). The harness renders the template to text and the server's tokenizer then adds its own BOS next to the template's: two after a template that starts with `<s>` (Apertus, Llama 3, Gemma 3, Mistral). A rendered template is a complete prompt, so the option tells the server to add no special tokens (`add_special_tokens: false`) and the model gets exactly the BOS the template wrote, once. Without a chat template it is ignored: raw text is what the tokenizer's own BOS is for, and the server keeps adding it. Given explicitly it is refused where it cannot apply (the chat-completions endpoint, `--chat-format apertus2`, other backends); by default it is simply off there. Switching it on changed the prompt, and so the numbers, of every earlier run whose template starts with a BOS that the server also added (Apertus 1.5, Llama 3, Gemma 3, Mistral): compare runs from before and after with that in mind.

Before each lm-eval command of a run on `/v1/completions`, `scripts/lm_eval_harness/bos_probe.py` sends the prompts the harness would send (a log-likelihood and a generation prompt, built by the harness's own model class, with the chat template rendered when the run applies it) and reads back the prompt tokens the server reports (echo with logprobs). It checks how many BOS tokens lead each prompt, as the server tokenized it, and prints what it received to the run's console output:

| Server received | BOS expected? | Result |
|---|---|---|
| exactly 1 | either | ok |
| 0 | yes | the run fails |
| 0 | no | warning, the run continues |
| 2 or more | either | the run fails; with a chat template and `--no-bos-by-client` it only warns, because that doubling (the template's `<s>` plus the server's) is how such runs have always gone |

A BOS is expected when the tokenizer adds one itself, when `--bos` is set, or when `BOS=auto` should have set it. A tokenizer that defines a BOS token but adds none and was not asked to (Pythia, OLMo, DeepSeek-V3, whose config claims `add_bos_token: true` while nothing adds one) only warns, because some models were trained without one. The server's tokens decide, not the `add_bos_token` flag. The probe is skipped for a tokenizer without a BOS token (Qwen), with `--no-bos` when the tokenizer adds none, and when the endpoint returns no prompt tokens (a warning). The server tokenizes with its own copy of the tokenizer, so a client BOS next to a server that adds none, or a harness-written BOS next to one the server adds, would otherwise change every score without an error. `BOS_CHECK=false` skips the probe.

### Megatron checkpoints

A Megatron-LM checkpoint is converted to a Hugging Face one first, then served and evaluated like any HF model (the thinking metrics included), with [`scripts/megatron_convert/convert_megatron_checkpoint.sbatch`](../scripts/megatron_convert/convert_megatron_checkpoint.sbatch). The converter takes an `iter_<digits>` directory and an output directory, is reusable for any framework, and skips the conversion if the output already has a `config.json` (`FORCE_CONVERT=true` redoes it). `HF_TOKENIZER` sets the tokenizer baked into the result. The jobs need `--reservation` (or `SBATCH_RESERVATION=<name>`) on Clariden's shared partition.

```bash
sbatch scripts/megatron_convert/convert_megatron_checkpoint.sbatch \
  /capstor/store/cscs/swissai/infra01/apertus_checkpoints/v1p5/megatron/8B/pretraining/iter_0430000 \
  /capstor/store/cscs/swissai/infra01/hf_models/models/swiss-ai/Apertus-v1p5-8B-pretraining-iter430000

# once it has finished
bash scripts/lm_eval_harness/launch_evaluations.sh single --task gsm8k \
  --api-base-url "$EVAL_API_BASE_URL" --api-model-name Apertus-v1p5-8B-pretraining \
  --model /capstor/store/cscs/swissai/infra01/hf_models/models/swiss-ai/Apertus-v1p5-8B-pretraining-iter430000 \
  --name Apertus-v1p5-8B-pretraining
```

Checkpoints saved with `--ckpt-fully-parallel-save` work too; the converter needs swiss-ai/Megatron-LM's `fix/convert-fully-parallel-save-checkpoints` branch, or a merged equivalent, for those. To check a conversion, set `CHECK_EQ_HF=<known-good HF checkpoint>`: the result is compared with it tensor by tensor.

---

## Graceful / Resumable Launcher

Graceful execution is the default. The launcher scans existing harness outputs, evaluates only missing tasks, and uploads one aggregate W&B run.

```bash
bash scripts/lm_eval_harness/launch_evaluations.sh custom \
  --task-file tasks.txt \
  --model /capstor/store/.../apertus-1.5-checkpoint \
  --wandb-entity apertus --wandb-project apertus-1.5-post-training-v0.0 \
  --chunk-size 8 --max-parallel 4 --max-retries 1
```

### How it works

1. The task list and a normalized run configuration are recorded, then existing `eval_*` result directories are scanned. Only outputs with the same model/checkpoint, backend, harness ref, limit, few-shot, tokenizer/chat, and generation settings are eligible for resume; legacy or differently configured outputs are rerun.
2. Missing tasks are grouped into `--chunk-size N` chunks and submitted as one Slurm array. `--max-parallel` adds the array `%N` concurrency limit; by default every chunk may run.
3. A CPU controller runs with an `afterany` dependency, so it runs even when an array element fails.
4. The controller rescans results. If tasks remain and retry budget is available, it submits only those tasks again with the chunk size halved.
5. Completed outputs are merged and uploaded once. When retries are exhausted, successful tasks are still aggregated and `final_failed_tasks.txt` is retained in the run's controller state directory.

Use `--failure-policy fail-fast` to recover the original single-job behavior. `--force-tasks`, `--merge-only`, and `--debug` support targeted reruns, aggregation-only recovery, and submission dry runs.

---

## Task Configuration

Task lists are plain text files you keep wherever you like (the examples call one `tasks.txt`), with one task name per line. Comments (`#`) and blank lines are supported:

```
# Math
gsm8k_cot
minerva_math

# Code
humaneval
mbpp
```

The corresponding `*_main_table.txt` file specifies which `task/metric` pairs appear in the W&B summary table:

```
gsm8k_cot/exact_match,strict-match
mmlu/acc
arc_challenge/acc_norm
```

### Few-Shot Configuration

lm-eval-harness uses a three-level hierarchy for `num_fewshot`:

1. **Task YAML default**: each task defines its own default (typically 0 for MC tasks)
2. **CLI `--num_fewshot N`**: overrides the task default globally
3. **Explicit `num_fewshot: 0`**: tasks like `coqa`, `lambada_openai` that set 0 explicitly are **never** overridden by the CLI flag

Use `--num-fewshot 5` to match the OLMo3 paper settings. Tasks with hardcoded examples (e.g., `gsm8k_cot` has 8 chain-of-thought examples baked into its prompt template) are unaffected.

### Adding Custom Task Suites

1. Create `configs/my_suite.txt` with task names (one per line)
2. Create `configs/my_suite_main_table.txt` with `task_name/metric_name` entries
3. Pass them to `custom`:

```bash
bash scripts/lm_eval_harness/launch_evaluations.sh custom --task-file configs/my_suite.txt \
  --table-metrics configs/my_suite_main_table.txt --model my-model
```

Available task names are under `lm_eval/tasks/` in the selected lm-evaluation-harness checkout, or from `lm_eval --tasks list` in the prepared evaluation environment.

---

## Parallel Task Chunking

`--chunk-size N` controls failure isolation and the amount of cross-task lm-eval batching within each job. `--max-parallel N` independently limits resource usage; if omitted, it defaults to the number of generated chunks.

### How It Works

1. The launcher computes chunks from the currently missing tasks.
2. A CPU preparation job resolves one harness commit and creates or reuses its environment.
3. The chunks run as a Slurm job array after environment preparation succeeds.
4. An `afterany` controller scans outputs, retries missing tasks, and submits aggregation.
5. The aggregation job combines `results_*.json` files and sample JSONL files, then uploads one W&B run.

```
prepare environment ──> chunk array ──> afterany controller ──> aggregate ──> W&B
                                      └── retry missing chunks, if needed
```

The launcher handles all dependencies via `sbatch --parsable` and `--dependency`.

### Race Condition Safety

- Chunk jobs do **not** upload to W&B individually. Only the aggregation job does, avoiding concurrent `wandb.init(resume="allow")` conflicts.
- Output directories are unique per job ID (`eval_<timestamp>_$SLURM_JOBID`), so file writes never collide.
- Each job also keeps its own stdout and stderr, from the point the output directory exists, in `run.log` next to the results (Slurm's files in the run folder's `logs/<job id>/` hold the whole job, including the setup before that).

---

## Thinking / Reasoning Metrics

For reasoning models, the harness strips the reasoning trace before scoring the answer, and records
how long that trace was and whether it was well-formed. Enable all of it with `--thinking`, plus
the model's reasoning tokens unless its chat template declares them (see the note below):

```bash
bash scripts/lm_eval_harness/launch_evaluations.sh single --task gsm8k_cot --model Qwen/Qwen3-8B \
  --thinking --think-start-token '<think>' --think-end-token '</think>'
```

> [!WARNING]
> **`--enable-thinking` on its own records nothing.** It is purely a chat-template argument that
> decides whether the model reasons. The trace strip and every thinking metric are armed by a known
> reasoning **close token**, supplied with `--think-end-token '</think>'` or discovered with
> `--autodetect-think-tokens`. `--thinking` turns on auto-detection unless you pass
> `--think-end-token`, and the launcher refuses a job that has neither.

> [!IMPORTANT]
> **Auto-detection only recognises templates that declare the tokens** as Jinja variables,
> `inner_token = '…'` (open) and `outer_token = '…'` (close), as Apertus templates do. Templates
> that write the tokens literally (e.g. Qwen3's `<think>` … `</think>`) or use another format
> (e.g. gpt-oss's channels) declare nothing, so detection finds no close token: the job still runs,
> but the trace is not stripped and no thinking metrics are recorded. The only sign is the job-log
> warning `no reasoning close token is known`. For such models always pass `--think-start-token`
> and `--think-end-token`. Detection fails loudly only when a template declares the tokens but the
> close can't be read as a literal.

### The four independent switches

| Question                                    | Flag                                             | Default                                                                                 |
|---------------------------------------------|--------------------------------------------------|-----------------------------------------------------------------------------------------|
| Does the model reason?                      | `--enable-thinking`                              | the chat template's own default (`enable_thinking` is not sent unless set)              |
| Are the reasoning tokens discovered?        | `--autodetect-think-tokens` (declared tokens only) | off — the template is never scanned                                                   |
| Does the trace get stripped before scoring? | *(implicit)* whenever a **close** token is known | off                                                                                     |
| Are the thinking metrics recorded?          | `--track-thinking-metrics`                       | on iff a close token is known                                                           |

`--thinking` sets the first, second and fourth, adds `--log-length-metrics`, and forces the chat
template on (the reasoning tokens live in it). Any granular flag you pass overrides the umbrella.

Thinking runs also change **generation**: sampling is forced (`do_sample=true`,
`THINK_TEMPERATURE=0.6`, `THINK_TOP_P=0.95`; reasoning degrades under greedy), and every task's
generation budget becomes 32768 tokens, replacing the task YAML's `max_gen_toks`: those were sized
for a direct answer (mmlu_pro 2048, ifeval 1280) and the trace counts against them. 32768 is the
largest task budget (AIME), so no task is lowered. Runs with `--reasoning-effort` get the same
budget. On the `openai` backend with `--max-length` (the suite always passes it) the budget is the
window instead: every request is clamped to the window minus its prompt (`clamp_gen_toks`; the
`apertus2` format clamps itself), so a model served with 262144 is not cut at 32768. Without
`--max-length` it keeps 32768. Override via the `THINK_*` / `MAX_NEW_TOKENS` env vars (see
[SBATCH Scripts](#sbatch-scripts)); `NOTHINK_TEMPERATURE` enables the same sampling for no-think
ablations.

### Reasoning effort

Some models take a reasoning *level* instead of (or on top of) the on/off switch. gpt-oss's chat
template reads `reasoning_effort` and writes `Reasoning: <level>` into its system block (default
`medium`). Pass it with `--reasoning-effort`:

```bash
bash scripts/lm_eval_harness/launch_evaluations.sh single --task aime25 --model openai/gpt-oss-120b \
  --thinking --reasoning-effort high \
  --think-start-token '<|channel|>analysis<|message|>' --think-end-token '<|channel|>final<|message|>'
```

It goes to the harness as `chat_template_args={"reasoning_effort":"<level>"}` (rendered by the harness on `/v1/completions`, by the server on `/v1/chat/completions`, where each request also carries `reasoning_effort`: gpt-oss' renderer in vLLM reads only that), forces the chat template on, is part of the run
configuration (results of another level are never resumed into this one), and adds
`-effort-<level>` to an auto-derived run name. A template that doesn't read `reasoning_effort`
ignores it silently, so check the rendered prompt in the job log. On `/v1/completions` it does not
turn reasoning on; on `/v1/chat/completions` vLLM turns an opt-in template's thinking on from the
request field unless the run sets `enable_thinking` itself. It never sets the think tokens, and
`--thinking` can't auto-detect gpt-oss's: its template declares no `inner_token`/`outer_token`, so
without the explicit tokens above the whole `analysis` channel stays in the
scored response and the thinking metrics stay off (the job log warns `no reasoning close token is
known`). With them, only the `final` channel is scored.

### Emitted metrics

Recorded per task, and uploaded to W&B as `<task>/<metric>` alongside a `_stderr` companion:

| Metric                                 | Kind         | Gated by                                   |
|----------------------------------------|--------------|--------------------------------------------|
| `thinking_format_has_open`             | rate `[0,1]` | tracking on **and** an open token is known |
| `thinking_format_has_close`            | rate `[0,1]` | tracking on                                |
| `thinking_format_correct`              | rate `[0,1]` | tracking on                                |
| `input_tokens`                         | raw count    | always on (when input tokens are known)    |
| `thinking_length_tokens`               | raw count    | always on (when reasoning tokens are known)|
| `response_length_tokens`               | raw count    | always on (when output tokens are known)   |
| `total_tokens`                         | raw count    | always on (when total tokens are known)    |
| `response_length_{words,chars}`        | raw count    | `--log-length-metrics`                     |
| `thinking_length_{words,chars}`        | raw count    | `--log-length-metrics`                     |

> [!NOTE]
> These exist **only for generative tasks** (`generate_until` / `multi_turn_generate`).
> Multiple-choice and loglikelihood tasks (`mmlu`, `hellaswag`, `arc_challenge`) emit nothing,
> and are dropped automatically from the thinking table.

The reasoning itself is not a metric. With `--thinking`, each sample in `samples_<task>_*.jsonl` carries it
as `length_info[<i>].thinking_text`: the response up to and including the last close token, as the model
wrote it (`resps` holds only the answer, the reasoning is stripped before scoring). It is there whenever the
close token is in the response, whether or not the format check passed (a template that prefills the open
token, like Qwen's, reads as not well-formed but keeps its text).

Two notes:

- **All length units are unconditional and episode-level.** `thinking_length_{words,chars,tokens}`
  measures closed thoughts (even if malformed), counts the full `response_length_*` when truncated
  mid-thought (`finish_reason == "length"`), and records `0` when the model stops cleanly without
  thinking. On `multi_turn_generate` tasks, all length and token counts are summed across turns per
  conversation episode before averaging across documents.
- **Prefer `_chars` when comparing across backends.** `_tokens` provenance differs per backend
  (vLLM counts the stop-string and EOS tokens; a re-encoded thinking span can land 1–2 tokens over).

### How the reasoning is handled

For the tasks on `/v1/completions` the harness renders the chat template itself before sending the
prompt, so the template switches reach the model (for the tasks on chat/completions see the end of
this paragraph). With `--thinking` or a think token it
also holds the task's stop sequences back while the model reasons (they often occur inside the
reasoning), strips the reasoning before scoring and records the thinking metrics.
Reasoning markers made of special tokens (gpt-oss's `<|channel|>…<|message|>`) are kept in the
server's text for that (`skip_special_tokens: false`). `--enable-thinking` on its own only switches
the template: the reasoning is then scored with the answer, so prefer `--thinking`. A reasoning
effort raises the default token budget like `--enable-thinking` does (gpt-oss reasons at every
level). On chat/completions the server renders the template: these settings go
with each request as `chat_template_kwargs`, and the server returns the reasoning in its own field,
which the harness puts back between `--think-start-token`/`--think-end-token` (when given) so it is
stripped and measured the same way.

> [!NOTE]
> Templates such as Qwen3's default to reasoning when `enable_thinking` is not passed. For a
> non-thinking baseline of such a model, pass `--no-enable-thinking` explicitly.

### Examples

```bash
# Reasoning model, everything on, quick smoke test
bash scripts/lm_eval_harness/launch_evaluations.sh single --task gsm8k_cot --model Qwen/Qwen3-8B --limit 20 \
  --thinking --think-start-token '<think>' --think-end-token '</think>'

# A model whose template declares inner_token/outer_token (Apertus-style): --thinking alone
bash scripts/lm_eval_harness/launch_evaluations.sh single --task gsm8k_cot --model my/apertus-reasoner --thinking

# Explicit tokens rather than template auto-detection
bash scripts/lm_eval_harness/launch_evaluations.sh single --task gsm8k_cot --model my/reasoner \
  --enable-thinking --think-start-token '<think>' --think-end-token '</think>' \
  --log-length-metrics

# Measure format well-formedness (and always-on token counts) only, no word/char length aggregation
bash scripts/lm_eval_harness/launch_evaluations.sh single --task gsm8k_cot --model my/reasoner --autodetect-think-tokens

# Response word/char length of a NON-reasoning model: no close token needed, since response_length_*
# is recorded for every generative response whether the model thinks or not (token counts are always on)
bash scripts/lm_eval_harness/launch_evaluations.sh single --task gsm8k_cot --model meta-llama/Llama-3.1-8B-Instruct --log-length-metrics
```

The main launcher forwards all of these flags to every chunk:

```bash
bash scripts/lm_eval_harness/launch_evaluations.sh single --task gsm8k_cot \
  --model /capstor/.../my-reasoner --thinking
```

Thinking runs get an isolated run name (`<model-basename>-think`, override with `--name`), so their
results and W&B run never collide with the same model's non-thinking eval; see
[Graceful / Resumable Launcher](#graceful--resumable-launcher).

### Building a thinking-only table

`scripts/results/make_html_table.py --thinking` creates a separate, thinking-only table: one group per metric family, one row per task. It reuses
the suite's **existing task list** as the metric source.

```bash
python scripts/results/make_html_table.py --thinking \
  --metrics-file tasks.txt \
  --entity apertus --project apertus-1.5-post-training-v0.0 \
  --models my-reasoner-run another-run \
  --output thinking_table.html
```

```
Category / Benchmark          Reasoner-A   Reasoner-B
▼ Thinking Format Correct (%)       97.4         99.1
    gsm8k_cot                       98.2         99.5
    aime24                          96.6         98.7
▼ Thinking Length (tokens)           413          918
    gsm8k_cot                        287          602
    aime24                           538         1235
▼ Response Length (tokens)           499         1021
```

Behaviour specific to `--thinking`:

- Lengths render **raw** and never receive a "best" badge: a shorter trace is not automatically a
  better one. Only the format-correctness rates are scored and highlighted.
- There is **no Overall Average**: averaging a `[0,1]` rate with a ~600-token count is meaningless.
  Each group still shows a macro-mean over its tasks.
- Tasks with no thinking/token metrics, and models that emitted none, are dropped.
- `--length-unit {tokens,words,chars}` swaps the unit (default `tokens`);
  `--thinking-format-detail` adds the `has_open` / `has_close` groups.
- Metric keys are resolved by **exact match** (`get_metric(..., fuzzy=False)`), since they are
  synthesized rather than hand-written. The main table's substring fallback would let
  `gsm8k/...` be answered by `gsm8k_cot/...`.

---

## Apertus 2 native format

Post-trained Apertus 2 checkpoints use a native chat format instead of a Jinja template. With
`--chat-format apertus2` the run is an Apertus 2 thinking run. Under the default `--api-endpoint auto`
its generative tasks go to `/v1/chat/completions`, where the server's `apertus-common` plugin renders
and parses: the effort goes with each request, the server's reasoning field is wrapped in
`<think>`/`</think>` so the task's stops apply to the reply only, a reasoning that never closed answers
nothing, and multi-turn tasks send earlier reasoning back. An answer prefill takes two requests: the
second hands the reasoning back and continues the prefix (a server with a plugin that supports
assistant prefill). `--answer-frame claim` and `--api-endpoint completions` use the
harness model `apertus2-completions`, which renders prompts and parses outputs with
[`apertus-common`](https://github.com/swiss-ai/apertus-common) itself and sends text to
`/v1/completions` (details: the harness's `docs/apertus2.md`; its per-sample parse and truncation
flags exist only there).

```bash
bash scripts/lm_eval_harness/launch_evaluations.sh custom \
  --task-file tasks.txt \
  --api-base-url <url> --api-model-name <served name> \
  --chat-format apertus2 --tokenizer <checkpoint dir> --max-length 65536
```

- **Thinking run:** effort `medium` (`--reasoning-effort low|medium|high`), a 32768-token budget
  for every task (`MAX_NEW_TOKENS`), sampling `THINK_TEMPERATURE`/`THINK_TOP_P` (0.6 / 0.95;
  `THINK_TOP_K`, `THINK_MIN_P`, `THINK_REPETITION_PENALTY` only when set), length metrics.
- **Context:** `--max-length` is the server's `--max-model-len` (65536 for the 32768 budget); the
  model lowers the budget of long prompts instead of the server rejecting them. A prompt that leaves
  no room at all is not sent: it answers empty, flagged `generation_prompt_too_long`.
- **Answer prefills** (bbh cot, `arc_challenge_chat`, `drop`, `humaneval_instruct`,
  `mbpp_instruct`): `--prefill-mode after_think` (default; thinks, then continues the prefix) or
  `empty_think` (no reasoning under a prefix: for comparisons with models that cannot reason under one).
- **Answer frame:** tasks score the reply by default. `--answer-frame claim` scores the payload of
  the last claim instead, as the Apertus 2 RL math reward does: no claim, or an answer cut at the
  token limit, scores as an empty answer. The run's name gets `-claim`. Needs a harness whose
  `apertus2-completions` takes `answer_frame`.
- **Generative tasks only:** `custom` or `single` runs; the job stops if a task (or a group or tag
  member) is scored by log-likelihood in its yaml, or says `requires_completions: true` there (Python task
  classes such as `squadv2`).
- **Refused:** `--thinking`, `--(no-)enable-thinking`, think tokens, `--track-thinking-metrics`,
  `--no-chat-template`, `--chat-template-by-type`, `--api-endpoint chat-completions`, `--bos`.
- **Environment:** `apertus-common` (`requirements/apertus2.txt`) is installed `--no-deps` into a
  separate harness overlay in built environments; in the prebuilt image each job fetches it like the harness
  (`scripts/common/pinned_repo.sh`, once per commit), so a bump needs no new image.
  (The vLLM server installs the same commit, see [`thinking.md`](thinking.md).) Both pins (harness and `apertus-common`)
  are in the run config, so bumping one reruns earlier results of the same run name.
- **Tables:** `make_html_table.py --thinking --length-unit words` (API models report no token
  lengths), with truncation and parse-failure rates.

## SBATCH Scripts

### `scripts/lm_eval_harness/run_lm_eval.sbatch`

Primary SLURM job script: evaluates a served model.

**Where the logic is.** The shell scripts submit and run; what the flags and settings mean lives in small Python modules in `scripts/lm_eval_harness/`, each a function with its own tests (`tests/test_<module>.py`), called once and `eval`ed:

| Module | Called by | Decides |
|---|---|---|
| `launch_args.py` | `launch_evaluations.sh` | what the thinking, repeats, chat-format, effort, endpoint and sampling flags mean together; refuses combinations that cannot work; sets and exports what the jobs read |
| `job_settings.py` | `run_lm_eval.sbatch` | the job's settings from its environment (defaults, booleans, the Apertus 2 rules, the thinking budget, the tokenizer), the `--gen_kwargs` and the sampling; calls `model_args.build` |
| `model_args.py` | `job_settings.py` | the harness model and its `--model_args` |
| `bos_pass.py` | `run_lm_eval.sbatch` (`make_cmd`) | each lm-eval command's BOS settings and BOS probe |

Each module prints shell assignments and is run as `OUT=$(python3 -m ...) || die; eval "$OUT"`: the output is captured first because `eval "$(...)"` would hide a refusal's exit code. A test pins that for each call.

**Resources**: a CPU-only job with 16 CPUs, 64GB memory and an 11h59m limit; the model is served elsewhere.

**Positional arguments**: `<model_path> <name>`

**Environment variables** (all optional, with defaults):

| Variable | Default | Description |
|----------|---------|-------------|
| `TASKS` | (unset) | **Required.** Task list file or comma-separated task names |
| `TABLE_METRICS` | same as `TASKS` | Metrics for W&B summary table |
| `API_BASE_URL` | (unset) | **Required**: the OpenAI-compatible endpoint. Bare host / `/v1` root / full endpoint URL all accepted. |
| `API_MODEL_NAME` | same as model | The `model` field sent in requests, when the server registers the model under a different id |
| `API_NUM_CONCURRENT` | `8` | Concurrent requests (batch size is pinned to 1; this is the throughput knob) |
| `API_REQUESTS_PER_MINUTE` | (unset) | Endpoint-wide request limit; set by `--api-requests-per-minute` |
| `API_ADAPTIVE_CONCURRENCY` | (unset) | `true`: adaptive concurrency with `API_NUM_CONCURRENT` as the maximum; set by `--api-adaptive-concurrency` |
| `API_MAX_OUTAGE_MINUTES` | (unset: 30) | With `API_ADAPTIVE_CONCURRENCY`, minutes the endpoint may stay down; set by `--api-max-outage-minutes` |
| `API_MAX_RETRIES` | `3` | Retries per failed request; set by `--api-max-retries` |
| `API_SERVER_TIMEOUT` | unset | Sent as `X-Request-Timeout` with every request; set by `--api-server-timeout` |
| `API_REQUEST_TIMEOUT` | `3600` | Seconds of silence before a request is retried; set by `--api-request-timeout` |
| `JUDGE_REQUESTS_PER_MINUTE` | (unset) | Endpoint-wide request limit applied separately to every LLM judge model; set by `--judge-requests-per-minute` |
| `JUDGE_MODEL_PREFIX` | `$USER` on a `cscs.ch` judge, else none | Preferred host scope prepended to unscoped judge model IDs |
| `LM_EVAL_JUDGE_MODEL_DISCOVERY` | `1` | Query the judge endpoint's `/models` list and fall back to another matching hosted scope; set to `0` to disable |
| `LM_EVAL_JUDGE_MODEL_DISCOVERY_TIMEOUT` | `10` | Timeout in seconds for hosted judge-model discovery |
| `LM_EVAL_RATE_LIMIT_STATE_DIR` | per-launch controller directory | Shared request-slot state used to coordinate threads, processes, and Slurm nodes; point independent launches at the same directory to share budgets |
| `OPENAI_API_KEY` | `scripts/secrets.env`, then the [CSCS key for the endpoint](../README.md#credentials) | OpenAI GPT judge or the endpoint's bearer token |
| `LM_EVAL_HARNESS_BRANCH` | commit in `requirements/lm-eval-harness.txt` | Branch, tag, or commit installed from the task-selected harness repository (with `EVAL_PREBUILT_ENV=1`: the commit each job fetches) |
| `APPLY_CHAT_TEMPLATE` | `true` | Apply the chat template to every task of the run (post-trained models); `false` for base models; `by-type`: generative tasks only |
| `TOKENIZER` | same as model | Custom tokenizer path |
| `BOS` | `false` | Prepend BOS token |
| `BS` | `auto:20` | Batch size |
| `MAX_LENGTH` | (model default) | Optional total context limit, passed as `max_length` |
| `MAX_NEW_TOKENS` | `32768` with thinking or a reasoning effort, or `MAX_LENGTH` when it is set (clamped per request to the window minus the prompt); otherwise unused | Generation budget of thinking/reasoning-effort runs, passed as `--gen_kwargs max_gen_toks=...` so it replaces every task's own `max_gen_toks`. An explicit value sets that budget. |
| `THINK_TEMPERATURE` / `THINK_TOP_P` | `0.6` / `0.95` (from `configs/sampling_defaults.json`) | Sampling for thinking runs (`do_sample=true` is forced: reasoning degrades under greedy); `none` leaves one out. The launcher flags `--temperature`, `--top-p`, ... set these ([docs/sampling.md](sampling.md)) |
| `THINK_REPETITION_PENALTY` | (unset) | Optional knob against degenerate looping in thinking runs (e.g. `1.05`) |
| `THINK_TOP_K` / `THINK_MIN_P` | (unset) | Optional sampling of thinking runs, sent only when set |
| `CHAT_FORMAT` / `PREFILL_MODE` | `template` / `after_think` | Set by `--chat-format` / `--prefill-mode` |
| `ANSWER_FRAME` | `reply` | Set by `--answer-frame` |
| `NOTHINK_TEMPERATURE` / `NOTHINK_TOP_P` | (unset) / `0.95` | Optional sampling for NO-think runs (greedy-vs-sampling ablations); inert unless `NOTHINK_TEMPERATURE` is set |
| `HARNESS_LIMIT` | (unset) | Random subset of this many samples per task (set by launcher flag `--limit`) |
| `NUM_FEWSHOT` | (unset) | Global few-shot override |
| `EVAL_ENV_MANIFEST` | required | Immutable base-environment and harness-overlay paths produced by `prepare_eval_env.sbatch` |
| `EVAL_PREBUILT_ENV` | (unset) | `1` in the prebuilt image: no environment preparation or installs; the launcher writes the manifest (see [Prebuilt evaluation image](#prebuilt-evaluation-image-no-installs-at-run-time)) |
| `EVAL_RUN_CONFIG` | required | Launcher-generated normalized provenance used to exclude incompatible results during resume |
| `EVAL_CHUNKS_FILE` | (unset) | One comma-separated task chunk per line; indexed by `SLURM_ARRAY_TASK_ID` |
| `ARTIFACTS_DIR` / `MODEL_SERVE_ID` | see [artifacts](artifacts.md) | The run folder `$ARTIFACTS_DIR/$MODEL_SERVE_ID/`; set by `launch_evaluations.sh` for its jobs |
| `WANDB_ENTITY` | `apertus` | W&B entity |
| `WANDB_PROJECT` | `swissai-evals-test` | W&B project. This is `run_lm_eval.sbatch`'s own default when invoked directly; `launch_evaluations.sh` sets its own default of `e-p-t-pool` before the sbatch script ever runs (see [The Launch Script](#the-launch-script)), so export `WANDB_PROJECT` explicitly to keep test/smoke runs out of the production project. |
| `ENABLE_THINKING` | *(unset)* | Chat-template argument: whether the model reasons. Emitted **only when set explicitly**; unset leaves the template's default. |
| `AUTODETECT_THINK_TOKENS` | `false` | Read the reasoning open/close tokens from the chat template |
| `THINK_START_TOKEN` | (unset) | Force the reasoning open token, e.g. `<think>` |
| `THINK_END_TOKEN` | (unset) | Force the reasoning close token, e.g. `</think>`. Arms the strip and the metrics. |
| `TRACK_THINKING_METRICS` | (unset → derive) | `true`/`false` to force the thinking metrics on/off |
| `LOG_LENGTH_METRICS` | `false` | Add `--log_length_metrics` (aggregates `response_length_{words,chars}` / `thinking_length_{words,chars}`; token counts are always aggregated) |

The script auto-detects RULER long-context tasks, adds 600 tokens of headroom, and passes the resulting limit as `max_length`.

---

## Model Families

Models that have been run here include:

- **Apertus** (1.0, 1.5, and aligned checkpoints)
- **Meta Llama** (3.1, 3.3)
- **OLMo** (2-1124, 2-0325, 3)
- **Qwen** (2.5, 3)
- **Gemma** (3), **EuroLLM**, **Mistral**, **SmolLM**, **Marin**, and others

---

## Container Setup

The pipeline runs inside containers managed by enroot/pyxis on SLURM:

| Config | Base Image | Use Case |
|--------|-----------|----------|
| `env.toml` | CSCS NGC PyTorch 25.12 image | lm-eval `openai` backend |
| `env_vllm.toml` | CSCS vLLM 0.22.1 runtime image | the Megatron checkpoint converter |
| `env_vllm_0.30.0.toml` | model-launch's vLLM 0.30.0 image (arm64) | the direct-serving launcher's default serving image |

Hugging Face caches are on scratch for every runner (lm-eval, Inspect, the aggregation job, EvalScope, Harbor), set in one place, `scripts/common/cache_dirs.sh`: datasets in `$SCRATCH/.cache/huggingface/datasets` (`HF_DATASETS_CACHE`), hub and models in `$SCRATCH/huggingface` (`HF_HOME`, which a caller may set). A dataset is therefore downloaded once for all of them, and a job in the prebuilt image needs only the scratch mount. The same file puts `XDG_CACHE_HOME` (`$SCRATCH/.cache`) and `XDG_DATA_HOME` (`$SCRATCH/.local/share`) on scratch: Inspect writes its trace log and dataset downloads there, and in the prebuilt image `$HOME` is on the container's `fuse-overlayfs` root, where Inspect jobs hung forever ([#158](https://github.com/swiss-ai/evals-post-train/issues/158)). The pinned artifacts (environments, tokenizers) are separate, under `$EVAL_ENV_CACHE_ROOT` below.

Evaluation dependencies use a shared two-tier cache under `${EVAL_ENV_CACHE_ROOT:-$SCRATCH/evals-post-train/eval-envs}`:

1. A base virtual environment is keyed by Python/container configuration and its requirements (`requirements/lm-eval-runtime.lock`).
2. A lightweight harness overlay is keyed by the base environment, harness repository, and resolved commit SHA.

`prepare_eval_env.sbatch` first verifies that the cache and per-run manifest directories are visible from both the host job and the selected container. It then builds missing tiers on a CPU node. Each base and overlay fingerprint has its own `flock`: simultaneous launches with the same fingerprint wait for the first builder, re-check the completed environment, and reuse it; unrelated fingerprints can build concurrently. Packages are published only after import validation, and manifests are replaced atomically. The builder also creates one uncompressed tar archive per immutable harness overlay. At evaluation startup, each chunk reads that archive from the shared filesystem, extracts it under `$SLURM_TMPDIR` (or container-local `/tmp`), and prepends the local copy to `PYTHONPATH`. If staging fails, the job logs a warning and falls back to the shared overlay. This avoids thousands of small-file operations against `/iopsstor`, including Python imports and the harness's task discovery fallback.

Recent harness commits also ship a persistent task index keyed implicitly by the resolved commit. `TaskManager` reads that one JSON file for bundled tasks and lazily opens only selected task YAMLs; explicit `--include_path` directories remain dynamically scanned. Missing or invalid indexes retain the old full-scan behavior, which stays reasonably fast because the overlay is already staged locally. A moving branch is therefore resolved once per model run: pushed changes propagate on the next launch, while all chunks and repairs in one run use exactly the same commit.

The cache is disposable. If `$SCRATCH` retention removes either tier, the next launch rebuilds it automatically. Cache hits validate the environment rather than trusting the completion marker alone. Evaluation jobs use a fast in-container structural preflight (completion markers, Python executable, and harness package) and perform a last-resort rebuild if retention removes those paths between the CPU preparation job and GPU-job startup. They do not repeat the expensive Python import validation by default; set `EVAL_VERIFY_ENV_IMPORTS=true` to enable it for diagnosis. Set `EVAL_ENV_CACHE_ROOT` to a longer-lived shared filesystem to retain environments beyond the cluster's scratch window. Successful cache use refreshes the completion-marker and archive timestamps so recently used entries stay active under age-based scratch retention.

### Prebuilt evaluation image (no installs at run time)

`containers/Dockerfile.eval` bakes the packages an OpenAI-compatible-backend run
needs into one image: one environment per framework, each installed from its
`requirements/*.lock`. lm-evaluation-harness and `apertus-common` are not in the image: each lm-eval job
fetches the commit pinned in `requirements/lm-eval-harness.txt` (or `--harness-branch`), and a `--chat-format apertus2` job also
the one in `requirements/apertus2.txt`, installed
`--no-deps`, through `scripts/common/pinned_repo.sh`. The first job on a commit fetches it into
`$EVAL_ENV_CACHE_ROOT/pinned/<owner>/<repo>/<commit>/` (default
`$SCRATCH/evals-post-train/eval-envs`), kept there as one tar; every job unpacks that tar on its
node (`$SLURM_TMPDIR`, else `/tmp`) and imports from there. Bumping either therefore
needs no new image. lm-eval's own packages live in `/opt/lm-eval-venv` (`LM_EVAL_VENV`),
which comes first on `PATH`, so the image's `python` is that venv's (Python 3.13, as
`apertus-common` requires). CI (`.github/workflows/eval-image.yml`) publishes it as
`ghcr.io/swiss-ai/evals-post-train-eval:<commit>` for every pushed commit that changes what it is built from
(`containers/Dockerfile.eval`, `containers/eval-image-inputs.txt`, `requirements/` but not `requirements/lm-eval-harness.txt` or `requirements/apertus2.txt`, `scripts/harbor/fetch_chisel.sh`, the workflow). A commit that changes none of them runs in the image of the
last one that did: `git log -1 --format=%H -- containers/Dockerfile.eval containers/eval-image-inputs.txt requirements ':(exclude)requirements/lm-eval-harness.txt' ':(exclude)requirements/apertus2.txt' scripts/harbor/fetch_chisel.sh .github/workflows/eval-image.yml`.
Each image is also tagged `inputs-<hash>` after the files listed in `containers/eval-image-inputs.txt`, so any checkout can name
its image without the git history: `scripts/common/eval_image_inputs_tag.sh`. A file the Dockerfile newly copies goes in that list.

On a Slurm cluster, `EVAL_PREBUILT_ENV=1` also needs the EDF that starts that image: set
`EVAL_PREBUILT_CONTAINER_CONFIG` to a file with `image = "ghcr.io#swiss-ai/evals-post-train-eval:<commit>"`
and the `mounts` the jobs read (the repository checkout, `EVAL_ENV_CACHE_ROOT`, the logs and tokenizer
directories); the jobs that need no model server then use it in place of `containers/env.toml`, `run_inspect_eval.sbatch` included. Use the
image of the commit you launch from. On Beverin,
whose x86 nodes do not start the NGC image, this is the way to run lm-eval in a container.

The locks pin every package and dependency, so two builds get the same versions
unless a lock changed. To change a version, edit the matching
`requirements/*.txt`, run `scripts/common/lock_requirements.sh` and commit both;
CI fails if they don't match. A harness bump can need new dependencies that the
locks don't see, because the harness is installed `--no-deps`: review
`requirements/lm-eval-runtime.txt` when bumping it. The Megatron checkpoint
converter is the one exception to the locks: it takes `torch` from its container, so
it installs `requirements/lm-eval-runtime.txt`.

The image sets `EVAL_PREBUILT_ENV=1`. With it, the launcher submits no
`prepare_eval_env.sbatch` job and writes the manifest itself, with the harness commit;
`run_lm_eval.sbatch` fetches that commit (or reuses it) and checks that the packages import, then runs,
installing nothing else. `run_inspect_eval.sh` skips its install the same way. A harness commit
that needs new dependencies fails in the job (at that import check, or later when a task first imports
the missing package): add them to `requirements/lm-eval-runtime.txt` and relock, which builds a new image. This repo's own scripts don't start the image: its
launcher has to already be running inside it. Runs started on Clariden use the
environment-building path, with the same locks, unless you point
`EVAL_PREBUILT_CONTAINER_CONFIG` at an EDF for the image (above) and set `EVAL_PREBUILT_ENV=1`:
the launcher then runs on the login node from a checkout of the image's commit and the jobs run in
the image (`--chat-format apertus2` on the API endpoint, highprio: tested with `ifbench`, 2026-11-18).

To ship a newer harness, bump its commit in `requirements/lm-eval-harness.txt`:
all runs use that commit, from the next launch on, without a new image. `--harness-branch`/`LM_EVAL_HARNESS_BRANCH`
overrides it for one run, in the image too.

```bash
docker build -f containers/Dockerfile.eval -t evals-post-train-eval .
```

---

## Notes

- **Endpoint**: the job evaluates an already-running endpoint (e.g. `vllm serve`, the CSCS serving platform) and never loads the model. By default (`--api-endpoint auto`, [above](#options--key-hyperparameters)) generative tasks go to `/v1/chat/completions` and log-likelihood ones to lm-eval's `local-completions` on `/v1/completions`, which needs the server to return prompt logprobs with echo (vLLM does; most commercial APIs do not). With the chat template on, the harness renders it client-side there via the HF tokenizer, so the tokenizer must be resolvable (use `--tokenizer` when the served model name is not a pullable HF repo). `--api-endpoint completions` or `chat-completions` (`API_CHAT_ENDPOINT=false`/`true`) sends every task to one of the two. The run records it as `api_chat_endpoint`. Auth uses `OPENAI_API_KEY` (defaults to the CSCS serving key). Use `--api-requests-per-minute 30` when the endpoint is rate limited; all chunks in the launch coordinate that budget.
- **Time limits**: The default 11h59m SLURM limit applies to each chunk. Adjust `--chunk-size` to keep individual jobs below it and `--max-parallel` to control concurrent nodes.

---

## Extending the Pipeline

### Adding a New Task

If the task exists in lm-eval-harness:
1. Add the task name to your task list config file
2. Add the `task_name/metric_name` entry to the corresponding `*_main_table.txt`

If you need a custom task:
1. Create a YAML task config in `lm_eval/tasks/your_task/` in the selected harness repository (add `repeat_support:` if the task will run with `--repeats`, otherwise repeat scoring skips it)
2. Register it following the [lm-eval-harness task guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/task_guide.md)
3. Bump `requirements/lm-eval-harness.txt`, and add an entry to `configs/eval_export/task_mappings.json` if the task needs custom dataset or metric metadata for [Every Eval Ever export](results.md#launched-runs)

If lm-eval-harness (YAML config) isn't a fit, e.g. the benchmark needs its own scorer/grading
model, like an LLM-as-judge, rather than a built-in metric, use Inspect AI instead. If
inspect_evals has it, pass its name (`--task <name>`); otherwise write a `@task`-decorated Python
file and pass its path (`--task path/to/your_task.py`). `scripts/inspect_ai/tasks/aa_omniscience.py` and
`scripts/inspect_ai/tasks/aa_lcr.py` are from-scratch examples with a judge-model scorer. See
[CONTRIBUTING.md](../CONTRIBUTING.md#adding-a-benchmark-to-an-existing-framework) and
[Inspect AI evals](inspect-ai.md#inspect-ai-evals) for the full flag reference and runnable examples.
