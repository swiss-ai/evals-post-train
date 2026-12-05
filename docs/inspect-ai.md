# Inspect AI and Artificial Analysis benchmarks

Benchmarks that need their own scorer, a judge or a simulated user: Inspect AI tasks (`inspect_evals` and `scripts/aaii/`), and the standalone GDPval-AA runner in `scripts/aaii/`.

## Inspect AI evals

[Inspect AI](https://inspect.aisi.org.uk/) (UK AISI's eval framework) and its [`inspect_evals`](https://github.com/UKGovernmentBEIS/inspect_evals) collection give access to benchmarks not covered by the lm-evaluation-harness suites above (e.g. tau2-bench, an agentic tool-use benchmark). Inspect's execution and logging model (task registry, model roles, `.eval` log files) differs from lm-eval-harness's, so these run through their own script, `scripts/inspect_ai/run_inspect_eval.sh`, instead of `launch_evaluations.sh`.

Results are uploaded to W&B whenever a W&B key is available (see [W&B upload](#wb-upload)); most examples below are smoke tests (`--limit`), so add `--no-wandb` to keep them out of the shared project.

Run it directly (e.g. on a login node) or as a SLURM job via `scripts/inspect_ai/run_inspect_eval.sbatch`, which forwards all arguments to `run_inspect_eval.sh` inside the same container as the other backends, but requests CPU-only resources, since these benchmarks evaluate an already-running served endpoint:

```bash
# --reservation is a native sbatch flag (run_inspect_eval.sbatch has no --reservation of its
# own; everything after the script path is forwarded verbatim to run_inspect_eval.sh)
sbatch --reservation=my-reservation scripts/inspect_ai/run_inspect_eval.sbatch --task tau2_retail \
  --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B --api-base-url https://api.swissai.svc.cscs.ch/v1 \
  --model-role user=openai-api/swissai/CSCS-Inference/swiss-ai/Apertus-v1.5-70B \
  --task-arg message_limit=10 --limit 5
```

```bash
# run_inspect_eval.sh runs from a cached venv of requirements/inspect-runtime.lock, built on first
# use (SKIP_INSTALL=1 runs with the current environment as is). To install by hand for
# local/interactive use:
pip install -r requirements/inspect-runtime.lock

# A plain benchmark against a served model (CSCS serving, vllm serve, ...)
scripts/inspect_ai/run_inspect_eval.sh --task gsm8k --model Qwen/Qwen3-8B --api-base-url http://nid001234:8000

# GPQA Diamond (inspect_evals/gpqa_diamond, no judge needed). Runs 4 epochs per sample by
# default (majority vote); pass `-- --epochs 1` after the task flags to disable that:
scripts/inspect_ai/run_inspect_eval.sh --task gpqa_diamond \
  --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B --api-base-url https://api.swissai.svc.cscs.ch/v1 \
  --limit 5

# HLE (Humanity's Last Exam, inspect_evals/hle) is graded by two judges (task arg `graders`,
# default `[grader, grader_2]`), so it needs both a "grader" and a "grader_2" role bound,
# otherwise it falls back to run_configs/default.yaml's OpenRouter judges and fails without
# OPENROUTER_API_KEY. The dataset is ~2,500 questions, with multi-modal (image) samples
# included by default; keep --limit small for a smoke test.
#
# IMPORTANT if the grader role is a CSCS-served/vLLM model (as below): the default judge_prompt
# ("original") requires OpenAI-style strict JSON-schema structured output
# (ResponseSchema(strict=True)). Verified with this exact command: the CSCS-served
# Apertus-v1.5-8B backend accepts that request but never returns a response, so the run hangs
# with no error. Retrying with `--task-arg judge_prompt=grade_c_i` (the legacy plain-text
# GRADE:C/I judge) completed the same run in ~1s. A real OpenAI grader (e.g. --model-role
# grader=openai/gpt-5.6-luna, per Artificial Analysis's protocol) does not have this problem;
# it only bites with a served vLLM model that doesn't support structured outputs:
scripts/inspect_ai/run_inspect_eval.sh --task hle \
  --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B --api-base-url https://api.swissai.svc.cscs.ch/v1 \
  --model-role grader=openai-api/swissai/CSCS-Inference/swiss-ai/Apertus-v1.5-8B \
  --model-role grader_2=openai-api/swissai/CSCS-Inference/swiss-ai/Apertus-v1.5-8B \
  --task-arg judge_prompt=grade_c_i --limit 5

# AAII-wrapped GPQA Diamond (scripts/aaii/gpqa_diamond.py; a full path, not an inspect_evals
# name, so it is used as-is). Pins Artificial Analysis's Intelligence Index default of
# --epochs 5 (plain "gpqa_diamond" above keeps inspect_evals' 4) in the task itself. No
# --model-role needed:
scripts/inspect_ai/run_inspect_eval.sh --task scripts/aaii/gpqa_diamond.py \
  --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B --api-base-url https://api.swissai.svc.cscs.ch/v1 \
  --limit 5

# AAII-wrapped HLE (scripts/aaii/hle.py, same full-path convention). Pins the text-only
# subset, the official judge prompt and a single "grader" role (AA's protocol) in the task, so
# unlike plain hle no grader_2 role is needed. It still needs a "grader" role, and the same
# judge_prompt=original caveat applies (a served vLLM model may hang, see plain hle above):
scripts/inspect_ai/run_inspect_eval.sh --task scripts/aaii/hle.py \
  --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B --api-base-url https://api.swissai.svc.cscs.ch/v1 \
  --model-role grader=openai/gpt-5.6-luna --limit 5

# AAII-wrapped SciCode (scripts/aaii/scicode.py, same full-path convention). Pins
# provide_scientific_background=True and --epochs 3 (AA's protocol; plain scicode below keeps
# inspect_evals' background-free, --epochs 1 defaults) in the task. Needs a real Docker daemon
# for sandboxed code execution (true on a login node or inside the sbatch container). Without
# one (e.g. in CSCS containers), pass --sandbox opensandbox (a Kata microVM per sample,
# isolated; see "Sandboxes on OpenSandbox" below) or --sandbox local (a plain, non-isolated
# subprocess). That is a deployment choice, not part of the AA protocol, so it is not baked in:
scripts/inspect_ai/run_inspect_eval.sh --task scripts/aaii/scicode.py \
  --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B --api-base-url https://api.swissai.svc.cscs.ch/v1 \
  --limit 2

# tau2-bench (four domains: airline, banking, retail, telecom; no single default task) needs a
# second "user"-role model to play the customer, and supports extra task params like
# message_limit or banking's retrieval_config. Any served model works as the "user" role, so
# this stays entirely on the CSCS platform (verified: two always-on models served there, no
# extra API key needed):
scripts/inspect_ai/run_inspect_eval.sh --task tau2_retail,tau2_banking \
  --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B --api-base-url https://api.swissai.svc.cscs.ch/v1 \
  --model-role user=openai-api/swissai/CSCS-Inference/swiss-ai/Apertus-v1.5-70B \
  --task-arg message_limit=10 --limit 5

# A model reached through Inspect's own provider (no --api-base-url), running two tasks
# together via `inspect eval-set`, with extra flags forwarded after --
scripts/inspect_ai/run_inspect_eval.sh --task gsm8k,gaia --model anthropic/claude-3-5-sonnet-latest \
  --eval-set -- --temperature 0.5 --max-connections 10

# GDPval (inspect_evals/gdpval, 220 real-world deliverable tasks across 44 occupations). Runs
# in a Docker sandbox whose image build can take up to 10 minutes on first use (see the task's
# README); scoring needs a separate submission to OpenAI's grading form, so this is mainly a
# smoke test that generation completes. Keep --limit small. Expect a harmless "Exception
# calling hook 'ConsolidateDeliverables': cannot import name 'HfFolder' from
# 'huggingface_hub'" warning on every run: inspect_evals' gdpval/util.py still calls the
# HfFolder API that huggingface_hub removed in 1.0 (confirmed on their main branch, flagged by
# the maintainers in github.com/UKGovernmentBEIS/inspect_evals/pull/1211 as unaddressed). The
# eval still completes and the deliverable folder is still written locally; only that hook's
# HF-auth check fails:
scripts/inspect_ai/run_inspect_eval.sh --task gdpval \
  --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B --api-base-url https://api.swissai.svc.cscs.ch/v1 \
  --limit 1

# AA-Omniscience (scripts/aaii/aa_omniscience.py, formerly custom_tasks/omniscience.py; full
# path, used as-is; see the module docstring for why it's a from-scratch task). Needs a
# "grader" role for its judge model, like tau2's "user" role. Artificial Analysis's protocol
# uses a fixed external judge (GPT-5.6 Luna); the model under test grading itself works
# (verified) but is not AAII-comparable:
scripts/inspect_ai/run_inspect_eval.sh --task scripts/aaii/aa_omniscience.py \
  --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B --api-base-url https://api.swissai.svc.cscs.ch/v1 \
  --model-role grader=openai-api/swissai/CSCS-Inference/swiss-ai/Apertus-v1.5-8B --limit 5

# AA-LCR (scripts/aaii/aa_lcr.py, formerly custom_tasks/aa_lcr.py; same full-path / "grader"
# role convention as AA-Omniscience). Each sample is a ~100k-token prompt (the full Document
# Set), unlike every other task here. Keep --limit at 1 for a smoke test unless you mean to
# spend real time/money on a full 100-question run:
scripts/inspect_ai/run_inspect_eval.sh --task scripts/aaii/aa_lcr.py \
  --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B --api-base-url https://api.swissai.svc.cscs.ch/v1 \
  --model-role grader=openai-api/swissai/CSCS-Inference/swiss-ai/Apertus-v1.5-8B --limit 1

# CritPt (scripts/aaii/aa_critpt.py, research-level physics reasoning; see the module docstring
# for the two-step reasoning-then-parse protocol and why grading happens in an Inspect Hook).
# No grader role: grading is a fixed external HTTP server (Artificial Analysis's
# /api/v2/critpt/evaluate), not an LLM judge. Set CRITPT_API_KEY (access is granted case by
# case; email critpt@artificialanalysis.ai) to submit for grading. Without it the run still
# completes and writes each epoch's 70-submission batch to a local JSON file (under
# <logs-dir>/critpt_submissions/). --epochs is a native `inspect eval` flag, so it goes behind
# a literal `--`, as for GPQA Diamond above; the real protocol runs 5, use `-- --epochs 1` for
# a smoke test:
scripts/inspect_ai/run_inspect_eval.sh --task scripts/aaii/aa_critpt.py \
  --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B --api-base-url https://api.swissai.svc.cscs.ch/v1 \
  --limit 2 -- --epochs 1

# IFEval (inspect_evals/ifeval, 541 prompts, no judge): its scorer is the GitHub-only package
# instruction_following_eval, pinned in requirements/inspect-ifeval.txt and installed without
# dependencies after the lock (locked_venv.sh, Dockerfile.eval). The package looks for NLTK's data
# only in ~/.cache/nltk_data, so run_inspect_eval.sh links the data baked into the prebuilt image
# there instead of downloading it at the start of every run.
scripts/inspect_ai/run_inspect_eval.sh --task ifeval \
  --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B --api-base-url https://api.swissai.svc.cscs.ch/v1 --limit 5
```

The model under test is passed straight through as an Inspect-native model string, or, when `--api-base-url` is given, wrapped through Inspect's generic `openai-api` provider (the same OpenAI-compatible endpoints this pipeline evaluates with `--backend openai`). Model roles (`--model-role role=model`, repeatable) and extra task parameters (`--task-arg key=value`, repeatable) cover needs like tau2's user simulator or an LLM-as-judge grader; each role's provider credentials (e.g. `OPENAI_API_KEY`) are your responsibility. See `scripts/inspect_ai/run_inspect_eval.sh --help` for all options.

Results are **not** viewed at inspect.aisi.org.uk, which is Inspect's documentation site. Logs land as `.eval` files under `logs/inspect/<name>/`; view them with `inspect view --log-dir logs/inspect/<name>`.

#### Chat template

Inspect never renders a prompt itself. With `--api-base-url` it sends chat messages to `/v1/chat/completions`, and the **server** applies the chat template (for vLLM, the `chat_template` of the model's `tokenizer_config.json`, or the server's `--chat-template`). This launcher has no template flags: they are lm-eval's, and every Inspect task here is generative. Overview and Apertus 2: [README](../README.md#chat-template).

- **Thinking** reaches the template as `chat_template_kwargs` in `--extra-body` ([thinking](thinking.md)); a template that does not read a kwarg ignores it silently.
- **Reasoning in the answer:** without a server-side reasoning parser, `<think>...</think>` stays in the text that is scored ([what this does not do](thinking.md#what-this-does-not-do)).

#### W&B upload

Like every framework here, it uploads whenever `WANDB_API_KEY` is set (in the environment or `scripts/secrets.env`), by default to `apertus/e-p-t-pool`; `--wandb-entity`/`--wandb-project` change that, and `--no-wandb` (or `WANDB_MODE=disabled`) skips the upload.

```bash
scripts/inspect_ai/run_inspect_eval.sh --task tau2_retail --model Qwen/Qwen3-8B \
  --api-base-url http://nid001234:8000 --wandb-project swissai-evals-test
```

When uploading, the script waits for `inspect eval`/`eval-set` to finish, diffs `--out-dir` against its contents from before the run to find the `.eval` log(s) this run produced, and uploads them with:

```bash
python -m scripts.results.update_wandb_inspect --entity <entity> --project <project> \
  --name <name> --eval-log <path-to-run.eval> [--eval-log <path> ...]
```

`update_wandb_inspect.py` parses the `.eval` log(s) (task scores, metrics, and a bounded per-sample summary) into the same `ModelEvaluation` structure the harness pipeline uses, and uploads through the same shared `upload_multi_model_results`, so Inspect and lm-eval-harness runs look the same in W&B. Auth uses `WANDB_API_KEY` (environment or `scripts/secrets.env`, as for `run_lm_eval.sbatch`).

#### BrowseComp-Plus

`scripts/inspect_ai/tasks/browsecomp_plus.py` runs [BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus) as its authors run their main table: the 830 BrowseComp questions over a fixed corpus of 100,195 documents, with one `search` tool that returns the top 5 documents for a query, each cut to its first 512 tokens. The episode ends at the first reply without a tool call or after 100 model calls. The authors' agents differ from each other at the edges of an episode. This task applies one rule to all models:

- A long conversation goes on. Before a call that would leave less than a quarter of the model's context for its reply, the oldest search rounds (a reply and its results) leave what the model sees until the conversation takes at most half of the context; the question and the newest round stay, and the log keeps every round. Serve each model with its full context window (`--max-model-len`): the task reads it from the server. The authors' agents also go on: OpenAI's API drops turns from the middle, vLLM drops tokens from the start (the question first), and their Qwen agent keeps the newest 58,000 tokens.
- A reply without text is wrong. The authors' gpt-oss agent draws such a reply again.
- A reply the server cannot parse is wrong. Without the tool grammar (see `strict_tools` below), vLLM's gpt-oss parser answers some tool calls with an HTTP 500. The task ends the question there and does not send the call again (see `max_retries` below).
- A model call has no token limit of its own. The authors' agents stop each call at 10,000 tokens, which cuts the reasoning of models that think long before they search. A final reply longer than the judge's context (40,960 tokens for Qwen3-32B) is wrong and is not judged.
- An earlier turn goes back as the model wrote it. Inspect's OpenAI-compatible providers put a newline before the text of each earlier turn, which Chonk on the Apertus 2 server copies and lengthens until a reply is only newlines; the task replaces that conversion (`inspect_ai.model._openai.openai_assistant_content`).

Pass three model arguments after `--`:

- `-M strict_tools=false`. The authors' vLLM servers had no tool grammar. Inspect marks each tool `strict` on an OpenAI-compatible server. vLLM then forces the tool calls of some models through a grammar (for example with the `qwen3_coder` and `openai` tool parsers), and the Apertus 2 server refuses strict tools.
- `-M client_timeout=86400`. Inspect's HTTP client gives up on a call after 600 seconds and draws the reply again; a long reply takes longer than that.
- `-M max_retries=0`. The OpenAI client sends a call that failed with a server error twice more, and each time the model draws a new reply.

Run Inspect with `INSPECT_HTTP_POOL_KEEPALIVE_CONNECTIONS=0`, so that each call opens a new connection. vLLM closes a connection after each HTTP 500 and after 5 idle seconds. Inspect's client can send the next call on that connection before it sees the close, and without retries this connection error stops the run.

The task needs two more servers:

- the retriever: BM25 over the authors' index (`scripts/inspect_ai/browsecomp_plus_bm25.py`), given with `--task-arg retriever_url=...`. It needs Java 21, `pyserini==1.2.0` and `openai==1.97.0`, the authors' versions. Pyserini 1.2.0 creates an OpenAI client without a key when it loads, and `openai` 3.62.2 refuses that.
- the judge: Qwen3-32B, the authors' judge, as the `grader` role. The task sets the judge's prompt and sampling.

The authors' main table pairs each model with two retrievers, BM25 and Qwen3-Embedding-8B. This task uses BM25, because its scores track live BrowseComp: with it, o3 and GPT-5 score within 3 points of their live results, while Qwen3-Embedding-8B adds about 16 points. A strong retriever also hides how well a model searches: two agents 19 points apart on the live web score the same with it ([DR Tulu 2](https://allenai.org/papers/dr-tulu2), Table 2).

```bash
conda create -y -p bm25-env -c conda-forge python=3.12 openjdk=21
bm25-env/bin/pip install pyserini==1.2.0 pyjnius==1.6.1 openai==1.97.0
bm25-env/bin/python scripts/inspect_ai/browsecomp_plus_bm25.py --port 8001
vllm serve Qwen/Qwen3-32B --served-model-name qwen3-32b --port 8002
INSPECT_HTTP_POOL_KEEPALIVE_CONNECTIONS=0 JUDGE_BASE_URL=http://<node>:8002/v1 JUDGE_API_KEY=local \
  scripts/inspect_ai/run_inspect_eval.sh \
  --task scripts/inspect_ai/tasks/browsecomp_plus.py --model <model> --api-base-url <url> \
  --task-arg retriever_url=http://<node>:8001 --model-role grader=openai-api/judge/qwen3-32b \
  -- -M strict_tools=false -M client_timeout=86400 -M max_retries=0
```

The metrics are those of the authors' `scripts_evaluation/evaluate_run.py`: `accuracy`, `recall` (the share of a question's evidence documents that its searches returned), `search_calls` and `calibration_error`. Accuracy, recall and calibration error are fractions; the authors give them in percent. The first run downloads about 4.5 GB into the Hugging Face cache: the questions and the corpus. The retriever downloads its index, 2.2 GB.

An episode is long: dozens of model calls, with a conversation that grows to the model's context. Three settings keep a run fast:

- The model's server: the retriever runs on CPUs, so the server can give the GPUs' memory to its KV cache (`--gpu-memory-utilization`), and a larger cache holds more episodes. A server with several data-parallel engines needs `scripts/direct_serving/router.py` in front ([Several replicas](direct-serving.md#several-replicas)): it sends each episode back to the engine that holds its conversation.
- `--max-connections`: at most as many episodes as the server's KV cache holds together (its size is in the server's log). Otherwise the cache drops the conversations that wait for a search, and each next call reads its whole conversation again.
- `-- --no-log-realtime` where the home directory is on a network file system, as on Clariden: Inspect writes the live events of each episode to a SQLite file in `$HOME`, and these writes stop all episodes.

---

## Sandboxes on OpenSandbox

Tasks that run code in a Docker sandbox (SciCode, HumanEval, MBPP, BigCodeBench, the `inspect_evals` GDPval port, ...) can run each sample's sandbox as a Kata microVM on an OpenSandbox server instead: `run_inspect_eval.sh --sandbox opensandbox` (`scripts/inspect_ai/opensandbox_sandbox.py`). No Docker daemon and no Kubernetes access are needed, only `OPENSANDBOX_API_KEY` (environment or `scripts/secrets.env`; the server is `OPENSANDBOX_DOMAIN`, default Breithorn's Kata endpoint).

- **The task's own file is kept.** A task's Dockerfile or compose file is used as under Docker, within one microVM per sample: one service only (a compose file with several services, such as a CTF's victim containers, is refused: use `--sandbox docker`); `image:` runs as is; a Dockerfile (or `build:`) is replayed in the sandbox from its `FROM` image (`scripts/common/dockerfile_replay.py`, the same replay as Harbor's), helper stages included; `working_dir`, `environment`, `user`, `cpus`/`mem_limit` (default 2 CPUs, 4g) and `network_mode: none` apply.
- **A replay runs per sample.** A Docker build is cached, a replay isn't: a task whose Dockerfile installs a lot (the `inspect_evals` GDPval port's apt packages and LibreOffice) pays that at every sample's start.
- **Output** comes back line by line, so non-empty command output always ends with a newline.
- **Clean-up:** a sample's sandbox is killed when it ends; whatever a crash leaves is deleted at the end of the run (by its run label, `OPENSANDBOX_RUN_LABEL`), and every sandbox expires after 12 hours anyway. `OPENSANDBOX_MAX_SANDBOXES` caps how many run at once (default 16). `OPENSANDBOX_LOG_DIR`, if set, keeps each sandbox's diagnostic events and logs (the server's own, which go with the sandbox) as `<sandbox id>.log`, saved just before it is killed.

```bash
scripts/inspect_ai/run_inspect_eval.sh --task scripts/aaii/scicode.py --sandbox opensandbox \
  --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B --api-base-url https://api.swissai.svc.cscs.ch/v1 \
  --limit 2
```

## Standalone Artificial Analysis runner: GDPval-AA v2

The GDPval-AA v2 runner is a standalone script rather than an Inspect AI task: it does not go through `run_inspect_eval.sh` or `inspect_evals`. The `inspect_evals` port of GDPval above is an independent, narrower implementation, not the same code, and does not necessarily match Artificial Analysis's real protocol values. tau2-bench has its own runner, [custom tau2](custom-tau2.md). Terminal-Bench with Artificial Analysis's protocol runs through the [Harbor runner](harbor.md): `--benchmark terminal_bench_2_1 --attempts 3`.

The script runs from its own locked venv (`requirements/gdpval-runtime.lock`): the prebuilt image's (`containers/Dockerfile.eval`, `EVAL_PREBUILT_ENV=1`), which installs nothing, or elsewhere the lock's cached venv (`scripts/common/locked_venv.sh`, as `run_inspect_eval.sh` does). It takes `--model`/`--api-base-url` like `run_inspect_eval.sh` (falling back to `CSCS_SERVING_API` for the serving key), bakes in Artificial Analysis's protocol defaults, and writes results to a local scratch dir. See its `--help` for all options.

```bash
# GDPval-AA v2 (Stirrup, the full 220-task openai/gdpval gold set, up to 250 turns, E2B sandbox
# by default, needs E2B_API_KEY; pass --sandbox-backend opensandbox for a Kata microVM per task
# on OpenSandbox (needs OPENSANDBOX_API_KEY; E2B's public code-interpreter image, pinned, so
# the agent sees the same libraries; scripts/aaii/gdpval_opensandbox.py), or
# --sandbox-backend local for the free, non-isolated subprocess backend). Grading needs at
# least one of GDPVAL_JUDGE_{OPENAI,GOOGLE,ANTHROPIC}_API_KEY set; ungraded deliverables are
# still written. Smoke test, free sandbox, no grading:
scripts/aaii/run_gdpval.sh --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B \
  --api-base-url https://api.swissai.svc.cscs.ch/v1 --sandbox-backend local --limit 1
```
