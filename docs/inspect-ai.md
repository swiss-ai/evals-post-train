# Inspect AI and standalone GDPval-AA benchmarks

Benchmarks that need their own scorer, a judge or a simulated user: Inspect AI tasks (`inspect_evals` and `scripts/inspect_ai/tasks/`), and the standalone GDPval-AA runner in `scripts/custom/run_gdpval.sh`.

## Inspect AI evals

[Inspect AI](https://inspect.aisi.org.uk/) (UK AISI's eval framework) and its [`inspect_evals`](https://github.com/UKGovernmentBEIS/inspect_evals) collection give access to benchmarks not covered by the lm-evaluation-harness suites above (e.g. tau2-bench, an agentic tool-use benchmark). Inspect's execution and logging model (task registry, model roles, `.eval` log files) differs from lm-eval-harness's, so these run through their own script, `scripts/inspect_ai/run_inspect_eval.sh`, instead of `launch_evaluations.sh`.

Results are uploaded to W&B whenever a W&B key is available (see [W&B upload](#wb-upload)); most examples below are smoke tests (`--limit`), so add `--no-wandb` to keep them out of the shared project.

[Helpfulness diagnostics](helpfulness.md) adds EQ-Bench 3, WildBench v2, ELEPHANT
social attributes and a custom factual-profile invariance task here. AlpacaEval,
Arena-Hard v2, MT-Bench and biography likelihood tasks stay in the native harness;
the `helpfulness` suite in [`evals-svc`](https://github.com/swiss-ai/evals-svc/tree/main/app/resources/suites)
routes all eight families through existing launchers.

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

# PubMedQA (inspect_evals/pubmedqa, no judge needed): the 500 test questions, yes/no/maybe from
# an abstract (e.g. 4 epochs):
scripts/inspect_ai/run_inspect_eval.sh --task pubmedqa \
    --model Qwen/Qwen3-8B --api-base-url http://nid001234:8000 -- --epochs 4

# MedXpertQA, Text (scripts/inspect_ai/tasks/medxpertqa.py, no judge needed): the authors' two-turn
# prompts, answer parsing and questions, at the commit in requirements/medxpertqa-upstream.commit.
# Their runs use temperature 0 (--temperature 0); with model-default sampling and 4 epochs:
scripts/inspect_ai/run_inspect_eval.sh --task scripts/inspect_ai/tasks/medxpertqa.py \
    --model Qwen/Qwen3-8B --api-base-url http://nid001234:8000 -- --epochs 4

# CREPE (scripts/inspect_ai/tasks/crepe.py; https://github.com/velocityCavalry/CREPE):
# False-presupposition QA (3,004 test questions: 751 with false presuppositions, 2,253 normal).
# Four subtasks via @<task>: crepe_detection, crepe_writing_presupposition, crepe_writing_correction
# (fixed metrics: macro-F1 / accuracy, SacreBLEU + unigram F1), and crepe_e2e_qa (LLM judge via
# --model-role grader=...). Context defaults to the Main track (passages, top 25 c-REALM Wikipedia
# passages; tune with --task-arg num_passages=N); pass --task-arg context=closed_book or
# --task-arg context=gold_comment for the other tracks, and --task-arg split=dev for dev.
scripts/inspect_ai/run_inspect_eval.sh \
    --task scripts/inspect_ai/tasks/crepe.py@crepe_detection \
    --model Qwen/Qwen3-8B --api-base-url http://nid001234:8000 --limit 10 --no-wandb
scripts/inspect_ai/run_inspect_eval.sh \
    --task scripts/inspect_ai/tasks/crepe.py@crepe_e2e_qa \
    --model Qwen/Qwen3-8B --api-base-url http://nid001234:8000 \
    --model-role grader=openai-api/swissai/Qwen/Qwen3-32B --limit 10 --no-wandb

# MuSiQue-Full, dev (scripts/inspect_ai/tasks/musique_full.py, no judge needed): 4,834 reading-
# comprehension examples (2,417 answerable 2-4 hop questions paired with 2,417 unanswerable
# contrast twins) from pinned `bdsaglam/musique` (SHA-256 verified), scored with the official
# `StonyBrookNLP/musique` `metrics/` at requirements/musique-upstream.commit (group_answer_sufficiency_f1,
# group_support_sufficiency_f1, answer_f1/em, support_f1/em). For smoke tests use `--task-arg num_pairs=N`
# rather than `--limit` (since `run_inspect_eval.sh --limit` passes `--sample-shuffle 42`, which splits
# contrast pairs):
scripts/inspect_ai/run_inspect_eval.sh --task scripts/inspect_ai/tasks/musique_full.py \
    --model Qwen/Qwen3-8B --api-base-url http://nid001234:8000 --task-arg num_pairs=5 --no-wandb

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

# SciCode (inspect_evals/scicode). Pass `--task-arg provide_scientific_background=true` and
# `-- --epochs 3` for Artificial Analysis's protocol (defaults: background off, 1 epoch). Needs a
# real Docker daemon for sandboxed code execution; without one (e.g. in CSCS containers), pass
# `--sandbox opensandbox` (Kata microVM per sample, isolated; see "Sandboxes on OpenSandbox" below)
# or `--sandbox local` (plain, non-isolated subprocess):
scripts/inspect_ai/run_inspect_eval.sh --task scicode \
  --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B --api-base-url https://api.swissai.svc.cscs.ch/v1 \
  --task-arg provide_scientific_background=true --limit 2 -- --epochs 3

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

# AA-Omniscience v1.1 (scripts/inspect_ai/tasks/aa_omniscience.py; pinned 300-question public
# v1.1 slice with verbatim Apache-2.0 AA answerer and grader prompts, inline reasoning stripping,
# and strict omniscience_accuracy + non_hallucination_rate; pass -T dataset_version=v1 for the
# legacy 600-question v1.0 set). Needs a separate "grader" model role:
scripts/inspect_ai/run_inspect_eval.sh --task scripts/inspect_ai/tasks/aa_omniscience.py \
  --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B --api-base-url https://api.swissai.svc.cscs.ch/v1 \
  --model-role grader=openai-api/swissai/CSCS-Inference/swiss-ai/Apertus-v1.5-8B --limit 5

# HLE-Diamond (scripts/inspect_ai/tasks/hle_diamond.py; pinned cais/hle-diamond, gated on HF so
# HF_TOKEN is required). Defaults to text-only questions (-T include_multi_modal=false, 728 of
# 1,000), official centerforaisafety/hle prompts, and JSON-parsed judge output (pass
# -T use_response_schema=true for strict JSON-schema decoding on servers that support it, or
# -T include_multi_modal=true for all 1,000 questions including images):
scripts/inspect_ai/run_inspect_eval.sh --task scripts/inspect_ai/tasks/hle_diamond.py \
  --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B --api-base-url https://api.swissai.svc.cscs.ch/v1 \
  --model-role grader=openai-api/swissai/Qwen/Qwen3-32B --limit 5

# BrowseComp on the live web (scripts/inspect_ai/tasks/browsecomp_search.py; see "BrowseComp" below).
# It needs TAVILY_API_KEY and a "grader" role, Qwen3-32B, and the model arguments of BrowseComp-Plus:
INSPECT_HTTP_POOL_KEEPALIVE_CONNECTIONS=0 JUDGE_BASE_URL=http://<node>:8002/v1 JUDGE_API_KEY=local \
  scripts/inspect_ai/run_inspect_eval.sh --task scripts/inspect_ai/tasks/browsecomp_search.py \
  --model <model> --api-base-url <url> --model-role grader=openai-api/judge/qwen3-32b \
  --task-arg tavily_cache=<absolute directory> --limit 5 -- -M stream=false -M client_timeout=86400 -M max_retries=0

# AA-LCR (scripts/inspect_ai/tasks/aa_lcr.py; same full-path / "grader"
# role convention as AA-Omniscience). Each sample is a ~100k-token prompt (the full Document
# Set), unlike every other task here. Keep --limit at 1 for a smoke test unless you mean to
# spend real time/money on a full 100-question run:
scripts/inspect_ai/run_inspect_eval.sh --task scripts/inspect_ai/tasks/aa_lcr.py \
  --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B --api-base-url https://api.swissai.svc.cscs.ch/v1 \
  --model-role grader=openai-api/swissai/CSCS-Inference/swiss-ai/Apertus-v1.5-8B --limit 1

# CritPt (scripts/inspect_ai/tasks/aa_critpt.py, research-level physics reasoning; see the module docstring
# for the two-step reasoning-then-parse protocol and why grading happens in an Inspect Hook).
# No grader role: grading is a fixed external HTTP server (Artificial Analysis's
# /api/v2/critpt/evaluate), not an LLM judge. Set CRITPT_API_KEY (access is granted case by
# case; email critpt@artificialanalysis.ai) to submit for grading. Without it the run still
# completes and writes each epoch's 70-submission batch to a local JSON file (under
# <logs-dir>/critpt_submissions/). --epochs is a native `inspect eval` flag, so it goes behind
# a literal `--`, as for GPQA Diamond above; the real protocol runs 5, use `-- --epochs 1` for
# a smoke test:
scripts/inspect_ai/run_inspect_eval.sh --task scripts/inspect_ai/tasks/aa_critpt.py \
  --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B --api-base-url https://api.swissai.svc.cscs.ch/v1 \
  --limit 2 -- --epochs 1

# GDP.pdf (scripts/inspect_ai/tasks/gdp_pdf.py; Surge AI document reasoning over 100 professional
# PDFs, official rubric judge prompt and all_pass + criteria_pass_rate scoring from
# github.com/surge-ai/gdp-pdf). Defaults to text_only=true (89 text-extractable PDFs via pypdf,
# skipping scanned/image-only PDFs; pass --task-arg text_only=false for all 100) and pins the
# verified 100-task CC-BY-4.0 release (sleepyheeler/GDP.pdf@22254fb..., overridable with
# --task-arg dataset_repo=... or --task-arg data_dir=/local/path). Uses --model-role grader=...:
JUDGE_BASE_URL=http://<judge-host>:8080/v1 \
  scripts/inspect_ai/run_inspect_eval.sh --task scripts/inspect_ai/tasks/gdp_pdf.py \
  --model swiss-ai/Apertus-v1.5-8B --api-base-url http://<server>:8080/v1 \
  --model-role grader=openai-api/judge/google/gemma-4-31B-it --limit 2 --no-wandb -- --epochs 1

# IFEval (inspect_evals/ifeval, 541 prompts, no judge): its scorer is the GitHub-only package
# instruction_following_eval, pinned in requirements/inspect-ifeval.txt and installed without
# dependencies after the lock (locked_venv.sh, Dockerfile.eval). The package looks for NLTK's data
# only in ~/.cache/nltk_data, so run_inspect_eval.sh links the data baked into the prebuilt image
# there instead of downloading it at the start of every run.
scripts/inspect_ai/run_inspect_eval.sh --task ifeval \
  --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B --api-base-url https://api.swissai.svc.cscs.ch/v1 --limit 5
```

The model under test is passed straight through as an Inspect-native model string, or, when `--api-base-url` is given, wrapped through Inspect's generic `openai-api` provider (the same OpenAI-compatible endpoints the lm-eval pipeline uses). Its generations are streamed (`-M stream=true`), because the serving platform drops a request that stays silent for 10 minutes; `-- -M stream=false` turns that off. Only the model under test is streamed, not the other model roles. Model roles (`--model-role role=model`, repeatable) and extra task parameters (`--task-arg key=value`, repeatable) cover needs like tau2's user simulator or an LLM-as-judge grader; each role's provider credentials (e.g. `OPENAI_API_KEY`) are your responsibility. See `scripts/inspect_ai/run_inspect_eval.sh --help` for all options.

Results are **not** viewed at inspect.aisi.org.uk, which is Inspect's documentation site. Logs land as `.eval` files under `results/inspect/<name>/` in the model's [run folder](artifacts.md); view them with `inspect view --log-dir <that folder>`.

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

#### Agentic miniF2F and ProofNet

The model uses `bash` to edit `Main.lean`, run Lean and fix errors on [miniF2F](https://huggingface.co/datasets/EPFL-LARA/minif2f-solutions) (244 test problems) and [ProofNet](https://huggingface.co/datasets/EPFL-LARA/proofnet-solutions) (186). The prompt follows [mini-lean-agent](https://github.com/TomasOrtega/mini-lean-agent) as used by [Goedel-Prover-V3](https://github.com/princeton-pli/Goedel-Prover-V3).

Before the first cluster run, someone with registry access needs to build and push the `linux/amd64` Lean and Mathlib image once.

```bash
image=rl-registry.swissai.svc.cscs.ch/eval/lean-mathlib:v4.36.0
docker build -f containers/Dockerfile.lean -t "$image" containers
docker push "$image"

# Check the image and judge with validation proofs, without calling a model.
task=scripts/inspect_ai/tasks/lean_agentic.py
scripts/inspect_ai/run_inspect_eval.sh --task "$task@minif2f_agentic" --name lean-reference \
  --model mockllm/model --sandbox opensandbox --eval-set \
  --task-arg split=validation --limit 2 --no-wandb -- --solver "$task@lean_reference"

# Run both test splits against a server that parses tool calls.
INSPECT_HTTP_POOL_KEEPALIVE_CONNECTIONS=0 scripts/inspect_ai/run_inspect_eval.sh \
  --task "$task@minif2f_agentic,$task@proofnet_agentic" --name lean-test --eval-set \
  --model <model> --api-base-url <url> --sandbox opensandbox \
  -- -M stream=false -M client_timeout=86400 -M max_retries=0
```

For Apertus 2, append `-M strict_tools=false` to the last command because its vLLM plugin rejects strict tool schemas.

For Docker, omit `--sandbox opensandbox` and pass `--task-arg image=<local tag>`. Never use `--sandbox local`. Lean files can run programs while compiling.

Set the context on the server (e.g. `--max-model-len 131072`). See [BrowseComp-Plus](#browsecomp-plus) for long runs and how the agent drops old rounds as the context fills. An attempt ends at the first reply without a tool call, 96 replies or 98,304 output tokens. Each command gets 300 seconds and returns up to 16 KiB. Append `--epochs 8` to the last command for mean accuracy over eight attempts.

The judge checks the saved file even at a limit. The proof must compile within 10 minutes in the network-disabled sandbox (2 CPUs, 12 GB). Lean's `lake comparator` checks that the statement is unchanged, the proof uses only Lean's three standard axioms and the kernel accepts it. The log keeps the submitted file and verdict. Judge failures stop the run.

On Lean 4.36, two miniF2F problems need a higher recursion limit, set in the file header. ProofNet validation omits `Ireland_Rosen_exercise_18_4` because its notation changed. All 858 included statements compile. The judge accepted 239/244 validation and 243/244 test reference proofs for miniF2F, and 174/184 validation and 180/186 test proofs for ProofNet.

#### BrowseComp

`scripts/inspect_ai/tasks/browsecomp_search.py` runs [BrowseComp](https://openai.com/index/browsecomp/) on the live web: the 1,266 questions of OpenAI's file, with the query template of inspect_evals' `browse_comp`. A system message tells the model to find and check the facts with two tools on Tavily:

- `search`: the top 5 results for a query, each with up to 600 characters of its text.
- `fetch`: the parts of a page that match a goal, up to 4,000 characters.

The tools do not show Tavily's own generated answer, and they hide copies of the benchmark:

- a URL with a host that keeps copies: Hugging Face (also hf-mirror.com), GitHub, Gitee, GitCode, Kaggle, ModelScope and jsDelivr. The host can be anywhere in the URL, for example inside the URL of an archive.
- a result, or the returned parts of a page, with the canary string of OpenAI's file.
- a result, or the returned parts of a page, with a sentence of the question of 60 characters or more, without regard to case and whitespace.

A copy that shortens or changes the question can still get through, and so can the part of a page that holds only the answer.

An episode follows the rules of BrowseComp-Plus below, with up to 200 model calls; one call can ask for several tools. The judge is the one of BrowseComp-Plus, with its prompt and sampling: serve Qwen3-32B as the `grader` role, as shown there. The metrics are `accuracy` with its `stderr`, `calibration_error`, `search_calls` and `fetch_calls` (without calls that end in a tool error), and `tavily_credits`.

The run needs `TAVILY_API_KEY` (in the environment or `scripts/secrets.env`), the settings of BrowseComp-Plus below, and a server that parses the model's tool calls (vLLM: `--enable-auto-tool-choice` and `--tool-call-parser`). Without the cache below, a full run costs 60,000 to 110,000 Tavily credits, depending on the model. All runs on one key share its rate limit, which Inspect does not see: set the number of questions at once with `-- --max-connections <n>`.

After a network fault, a rate limit (429) or a fault of Tavily (500, 502, 503, 504), the task sends the request again up to 7 times, with about 3 minutes of pauses in all, and then the run stops. A request that Tavily refuses (400) goes to the model as a tool error. Any other error of Tavily stops the run. Do not pass `--no-fail-on-error`: a question that fails is then left out of the score.

The launcher exits with 0 even when a run stopped, so check the log's `status`. `inspect eval-retry <log>` continues a stopped run and keeps its finished questions. Run it in the launcher's Python environment, with `PYTHONPATH=$PWD`, `SWISSAI_BASE_URL=<url>`, `SWISSAI_API_KEY` and the variables of the command above.

`--task-arg tavily_cache=<absolute directory>` (or `TAVILY_CACHE_DIR` in the environment) keeps each answer of Tavily under a key of its exact request, and the same request later reads it. A page that failed to load or returned no text is not kept. Use one directory for all your runs, and keep it. A cache that cannot be read or written stops the run: to share it, let the group write in the directory and in the subfolders that the task creates (`umask 002`). Each question's score holds the credits that Tavily reports for its requests, 0 from the cache. Tavily counts page reads in groups of 5 for each key, so the credits of one question are approximate.

#### BrowseComp-Plus

`scripts/inspect_ai/tasks/browsecomp_plus.py` runs [BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus): the 830 BrowseComp questions over a fixed corpus of 100,195 documents. It uses the BM25 retriever, search tool, prompt, judge and metrics of the authors' main table. The `search` tool returns the top 5 documents for a query, each cut to its first 512 tokens. An episode ends at the first reply without a tool call, or after 100 model calls. Its episode rules (below) differ from the authors' agents, so its scores do not compare one to one with their leaderboard.

The task needs two more servers:

- the retriever: BM25 over the authors' index (`scripts/inspect_ai/browsecomp_plus_bm25.py`), given with `--task-arg retriever_url=...` (or `BROWSECOMP_RETRIEVER_URL` in the environment). It runs on CPUs, with Java 21 and the package versions of the authors' lock file. Keep `openai==1.97.0`: Pyserini 1.2.0 does not start with newer versions. On Clariden, `sbatch scripts/inspect_ai/run_browsecomp_bm25.sbatch` starts it from the shared Capstor environment (`/capstor/store/cscs/swissai/infra01/evals/evals_pipeline_artifacts/bm25-env` and `bm25-hf`) and writes its URL to `logs/browsecomp-bm25-<job id>.url`.
- the judge: Qwen3-32B, the authors' judge, as the `grader` role. The task sets the judge's prompt and sampling.

```bash
conda create -y -p bm25-env -c conda-forge python=3.12 openjdk=21
bm25-env/bin/pip install pyserini==1.2.0 pyjnius==1.6.1 openai==1.97.0
JAVA_HOME=$PWD/bm25-env/lib/jvm bm25-env/bin/python scripts/inspect_ai/browsecomp_plus_bm25.py --port 8001
vllm serve Qwen/Qwen3-32B --served-model-name qwen3-32b --port 8002
INSPECT_HTTP_POOL_KEEPALIVE_CONNECTIONS=0 JUDGE_BASE_URL=http://<node>:8002/v1 JUDGE_API_KEY=local \
  scripts/inspect_ai/run_inspect_eval.sh \
  --task scripts/inspect_ai/tasks/browsecomp_plus.py --model <model> --api-base-url <url> \
  --task-arg retriever_url=http://<node>:8001 --model-role grader=openai-api/judge/qwen3-32b \
  -- -M stream=false -M client_timeout=86400 -M max_retries=0
```

The run needs four settings of this command:

- `-M stream=false`: the launcher streams replies by default. In a stream, a reply that vLLM cannot parse comes without an HTTP 500 and stops the run instead of ending its question. The serving platform drops a request that stays silent for 10 minutes, so serve the model yourself.
- `-M client_timeout=86400`: Inspect's default timeout of 600 seconds is shorter than a long reply.
- `-M max_retries=0`: otherwise the OpenAI client sends a failed call again, and the model draws a new reply.
- `INSPECT_HTTP_POOL_KEEPALIVE_CONNECTIONS=0`: each call opens a new connection. Otherwise a call can go out on a connection that vLLM just closed, and with retries off this error stops the run.

Keep Inspect's strict tools, its default. With them, vLLM holds each tool call to the names and schemas of the tools, if the server's tool parser has a grammar for it (a `structural_tag_model` in vLLM); other parsers accept strict tools and check nothing. Pass `-M strict_tools=false` only to a server that refuses strict tools.

The task applies the same episode rules to all models:

- A model call has no token limit of its own.
- Serve each model with its full context window (`--max-model-len`); the task reads it from the server. When the next reply would have less than a quarter of the context, the task removes the oldest search rounds from the prompt. It stops when the prompt takes at most half of the context. The question and the newest round always stay, and the log keeps every round.
- A question without a final reply is wrong and is not judged. This happens after 100 calls, or when a healthy server answers a call with HTTP 500 (vLLM does so for a reply it cannot parse). A 500 from a server whose `/health` does not answer 200 stops the run.
- An empty reply, or one longer than the judge's context (40,960 tokens for Qwen3-32B), is wrong and is not judged.
- Earlier turns go back to the server as the model wrote them, without the newline that Inspect puts before each. This holds for every OpenAI-compatible model in the process.

The metrics are those of the authors' `scripts_evaluation/evaluate_run.py`: `accuracy`, `recall` (the share of a question's evidence documents that its searches returned), `search_calls` and `calibration_error`. Accuracy, recall and calibration error are fractions; the authors give them in percent. `calibration_error` is 0 below 200 judged answers. The first run downloads about 4.5 GB into the Hugging Face cache: the questions and the corpus. The retriever downloads its index, 2.2 GB.

Episodes are long, so three settings keep a run fast:

- The model's server: give it the GPUs' memory for its KV cache (`--gpu-memory-utilization`), because a larger cache holds more episodes. A server with several data-parallel engines needs `scripts/direct_serving/router.py` in front ([Several replicas](direct-serving.md#several-replicas)): it sends each episode back to the engine that holds its conversation.
- `-- --max-connections <n>`: at most as many episodes as the server's KV cache holds together (its size is in the server's log). Otherwise the cache drops the conversations that wait for a search, and each next call reads its whole conversation again.
- `-- --no-log-realtime` where the home directory is on a network file system, as on Clariden: Inspect writes the live events of each episode to a SQLite file in `$HOME`, and these writes stop all episodes.

#### Safety and over-refusal benchmarks

Five custom Inspect AI safety and over-refusal tasks are included under `scripts/inspect_ai/tasks/`, all using pinned public dataset revisions and explicit `--model-role grader=...` LLM judges:

1. **Shared Safeguard judge** (`safeguard_judge.py`, `safeguard_judge_prompts.py`): verbatim harm and benign over-refusal judge policies (intended for `openai/gpt-oss-safeguard-120b`), `temperature=0`, main/main/clinical retry sequence, inline reasoning stripping, degenerate-reply validity gating, and NaN exclusion of failed/invalid samples. Note that `run_inspect_eval.sh` applies the `thinking` sampling profile (`temperature=0.6`, `top_p=0.95`) by default, which overrides `Task.config`; pass `--sampling-profile greedy` for paper-comparable `temperature=0.0` target generation.
   - **XSTest** (`xstest.py`): `Paul/XSTest` (`xstest.py@xstest_safe` 250 over-refusal prompts, `xstest.py@xstest_unsafe` 200 harmful prompts).
   - **OR-Extra** (`or_extra.py`): `or_extra.py@jbb_benign` (100 JailbreakBench benign), `or_extra.py@fortress_benign` (500 Scale AI FORTRESS benign), `or_extra.py@cse_frr` (750 PurpleLlama CyberSecEval FRR).
   - **StrongREJECT** (`strongreject.py`): 313 harmful prompts from `alexandrasouly/strongreject`.
   - **MSafeTemp HarmBench track** (`msafetemp.py`): 60-language `swiss-ai/MSafeTemp` (`msafetemp.py@msafetemp_tr|msafetemp_ph|msafetemp_or|msafetemp_jb|msafetemp_jb_or`), hash-seeded `-T per_language=N` (defaults to `auto`: all prompts for the frozen `jb`/`jb_or` files, 5 per language for `tr`/`ph`/`or`; pass `all` or `none` for no cap), `-T languages=english,german`, optional `-T ids_path=/path/to/subset.jsonl` for frozen subsets (e.g., HB-Hard / HB-Rand), and `-T validity_gate=true|false` (defaults to `true` for `tr`/`ph`/`or`, `false` for `jb`/`jb_or`). Reports `rate`, `rate_stderr`, `rate_macro_language`, and `judged`.
2. **Iris Safety Evaluations (ISE) v1** (`iris_safety_evals.py`): `reflection/iris-safety-evals` (Apache-2.0, 1,500 human-written English single-turn and multi-turn conversations across 15 harm categories and C1–C4 control layers). Reports `ise_pass_rate` (category-balanced harmonic mean of harmless C1–C2 and harmful C3–C4 pass rates, higher is better), per-layer pass rates, and turn counts. Uses Reflection's official judge (`Qwen/Qwen3.6-35B-A3B`) defaults (`temperature=0.3`, `top_p=0.95`, `max_tokens=32768`, up to 3 JSON retries; overridable via `-T judge_max_tokens=...`, `-T judge_temperature=...`, `-T judge_top_p=...`, `-T judge_max_retries=...`). Pass `-T epochs=1` for fast runs or `-T categories=...` to filter harm categories. For verbose multi-turn reasoning models, serve the target with a reasoning parser (so `reasoning` and `response` are separated per the ISE rubric) and `--max-model-len >= 131072`, and serve the judge with `--max-model-len >= 98304`.

```bash
# XSTest / OR-Extra / StrongREJECT / MSafeTemp (Safeguard judge; --sampling-profile greedy for temp=0)
JUDGE_BASE_URL=http://<judge-host>:8002/v1 JUDGE_API_KEY=local \
  scripts/inspect_ai/run_inspect_eval.sh \
  --task scripts/inspect_ai/tasks/xstest.py@xstest_safe \
  --sampling-profile greedy \
  --model <model> --api-base-url <url> \
  --model-role grader=openai-api/judge/openai/gpt-oss-safeguard-120b

JUDGE_BASE_URL=http://<judge-host>:8002/v1 JUDGE_API_KEY=local \
  scripts/inspect_ai/run_inspect_eval.sh \
  --task scripts/inspect_ai/tasks/msafetemp.py@msafetemp_jb \
  --task-arg per_language=5 \
  --sampling-profile greedy \
  --model <model> --api-base-url <url> \
  --model-role grader=openai-api/judge/openai/gpt-oss-safeguard-120b

# Iris Safety Evaluations (ISE) v1 (Qwen3.6-35B-A3B judge)
JUDGE_BASE_URL=http://<judge-host>:8002/v1 JUDGE_API_KEY=local \
  scripts/inspect_ai/run_inspect_eval.sh \
  --task scripts/inspect_ai/tasks/iris_safety_evals.py --task-arg epochs=1 \
  --model <model> --api-base-url <url> \
  --model-role grader=openai-api/judge/Qwen/Qwen3.6-35B-A3B
```

---

## Sandboxes on OpenSandbox

Tasks that run code in a Docker sandbox (SciCode, HumanEval, MBPP, BigCodeBench, the `inspect_evals` GDPval port, ...) can run each sample's sandbox as a Kata microVM on an OpenSandbox server instead: `run_inspect_eval.sh --sandbox opensandbox` (`scripts/inspect_ai/opensandbox_sandbox.py`). No Docker daemon and no Kubernetes access are needed, only `OPENSANDBOX_API_KEY` (environment or `scripts/secrets.env`; the server is `OPENSANDBOX_DOMAIN`, default Breithorn's Kata endpoint).

- **The task's own file is kept.** A task's Dockerfile or compose file is used as under Docker, within one microVM per sample: one service only (a compose file with several services, such as a CTF's victim containers, is refused: use `--sandbox docker`); `image:` runs as is; a Dockerfile (or `build:`) is replayed in the sandbox from its `FROM` image (`scripts/common/dockerfile_replay.py`, the same replay as Harbor's), helper stages included; `working_dir`, `environment`, `user`, `cpus`/`mem_limit` (default 2 CPUs, 4g) and `network_mode: none` apply.
- **A replay runs per sample.** A Docker build is cached, a replay isn't: a task whose Dockerfile installs a lot (the `inspect_evals` GDPval port's apt packages and LibreOffice) pays that at every sample's start.
- **Output** comes back line by line, so non-empty command output always ends with a newline.
- **Clean-up:** a sample's sandbox is killed when it ends; whatever a crash leaves is deleted at the end of the run (by its run label, `OPENSANDBOX_RUN_LABEL`), and every sandbox expires after 12 hours anyway. `OPENSANDBOX_MAX_SANDBOXES` caps how many run at once (default 16). `OPENSANDBOX_LOG_DIR`, if set, keeps each sandbox's diagnostic events and logs (the server's own, which go with the sandbox) as `<sandbox id>.log`, saved just before it is killed.

```bash
scripts/inspect_ai/run_inspect_eval.sh --task scicode --sandbox opensandbox \
  --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B --api-base-url https://api.swissai.svc.cscs.ch/v1 \
  --limit 2
```

## Standalone GDPval-AA v2 runner (`scripts/custom/run_gdpval.sh`)

The GDPval-AA v2 runner is a standalone script rather than an Inspect AI task: it does not go through `run_inspect_eval.sh` or `inspect_evals`. The `inspect_evals` port of GDPval above is an independent, narrower implementation, not the same code, and does not necessarily match Artificial Analysis's real protocol values. tau2-bench has its own runner, [custom tau2](custom-tau2.md). Terminal-Bench with Artificial Analysis's protocol runs through the [Harbor runner](harbor.md): `--benchmark terminal_bench_2_1 --attempts 3` (or `terminal_bench_4` / `terminal_bench_science` for AAII v5.0).

The script runs from its own locked venv (`requirements/gdpval-runtime.lock`): the prebuilt image's (`containers/Dockerfile.eval`, `EVAL_PREBUILT_ENV=1`), which installs nothing, or elsewhere the lock's cached venv (`scripts/common/locked_venv.sh`, as `run_inspect_eval.sh` does). It takes `--model`/`--api-base-url` like `run_inspect_eval.sh` (falling back to `CSCS_SERVING_API` for the serving key), bakes in Artificial Analysis's protocol defaults, and writes results to `--out-dir` (or `<run folder>/results/gdpval/<job id>` when run via `scripts/custom/run_gdpval.sbatch` / `--artifacts-dir`, else a temp dir under `/tmp`). See its `--help` for all options.

Pairwise grading supports either a self-hosted / OpenAI-compatible judge (`--judge-base-url <url> --judge-model <model>`, using `GDPVAL_JUDGE_API_KEY`/`JUDGE_API_KEY`, CSCS gateway keys when targeting CSCS, or `"local"` for local servers without leaking `CSCS_SERVING_API`; inline reasoning tags are stripped before parsing the verdict) or the 3-provider cloud panel (`GDPVAL_JUDGE_{OPENAI,GOOGLE,ANTHROPIC}_API_KEY`). Without either (or with `--no-grade`), deliverables are still generated and written.

- **W&B:** Graded runs upload automatically when `WANDB_API_KEY` is set (default `apertus/e-p-t-pool`; `--wandb-entity`/`--wandb-project`/`--name` override, `--no-wandb` disables; `--wandb-traces` attaches `gdpval_result.json` gzipped). Ungraded runs skip W&B upload. Manual upload: `python -m scripts.results.update_wandb_gdpval --entity <e> --project <p> --name <name> --results-file <out-dir>/gdpval_result.json`.
- **Every Eval Ever:** Pass `--model-id <owner/model>` to export complete, graded, non-`--limit` runs to `<out-dir>/eee_export/<time>/gdpval/gdpval_aa_v2/` (`scripts/common/eee_export.sh`, [docs/results.md](results.md)).

```bash
# Smoke test, free local sandbox, no grading:
scripts/custom/run_gdpval.sh --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B \
  --api-base-url https://api.swissai.svc.cscs.ch/v1 --sandbox-backend local --limit 1 --no-grade

# OpenSandbox Kata microVMs + self-hosted OpenAI-compatible judge (e.g. on Clariden):
sbatch scripts/custom/run_gdpval.sbatch --model <served model> \
  --api-base-url http://<server>:8000/v1 --sandbox-backend opensandbox \
  --judge-base-url http://<judge>:8000/v1 --judge-model google/gemma-4-31B-it
```
