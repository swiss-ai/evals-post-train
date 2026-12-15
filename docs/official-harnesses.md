# Official harnesses (framework `official`)

Some benchmarks run with their **authors' own code**: the prompt builder, the model calls, the answer parsing and the
scoring of a pinned upstream checkout, in a locked environment of its own, against a served model. Only what the
authors' code cannot be told from outside is set by this repository: the client (endpoint, sampling, token cap,
request timeout), the dataset revision, and the output folder. Everything else is upstream, unmodified.

Rule of the STEM suite (`configs/suites/apertus2/chonk/posttrain/stem_sft.json`): a benchmark runs with its authors'
harness and prompts when they publish one. Otherwise it runs with lm-evaluation-harness (AIME).

```bash
# one benchmark, against any OpenAI-compatible endpoint
bash scripts/custom/run_official.sh --benchmark scicode_verified --model <served name> --api-base-url <url>/v1 \
    --sampling-profile thinking --reasoning-effort high [--limit N] [--epochs N] [--out-dir DIR]
# the whole STEM suite (serving + evals; see docs/suites.md)
python -m scripts.common.suites plan apertus2/chonk/posttrain/stem_sft
```

`--benchmark` is one of `gpqa_diamond`, `hle_diamond`, `critpt`, `scicode_verified`, `scicode` (original, opt-in) and
`labbench_<subset>` (`litqa2`, `suppqa`, `dbqa`, `protocolqa`, `seqqa`, `cloningscenarios`). Each run writes
`<out-dir>/summary.json`, the benchmark's own files, and an `OFFICIAL_<BENCH>` line in the log. A successful run becomes
the folder's `latest`; a failed one stays `last_attempt`. Interrupted runs resume where the upstream code allows it
(`OFFICIAL_RESUME_DIR`; HLE answers, LAB-Bench answers, CritPt submissions, EvalScope's SciCode-Verified cache).

## Setup per benchmark

| Benchmark | Upstream code (pin) | Data | Prompt and harness | Scoring and metric |
|---|---|---|---|---|
| **GPQA Diamond** | [idavidrein/gpqa](https://github.com/idavidrein/gpqa) `56686c0`: `baselines/utils.py`, `run_baseline.py` | their `dataset.zip` (`gpqa_diamond.csv`, 198 questions) | `zero_shot_chain_of_thought`: their system message, `base_prompt` + "Let's think step by step: ", a reasoning call, then their "Based on the above, …" answer call; choices shuffled with their seed 0 | their `parse_sampled_answer`; question 69 counted wrong as in their `main()`; accuracy, **4 repeats, mean@4** |
| **HLE-Diamond** | [centerforaisafety/hle](https://github.com/centerforaisafety/hle) `22ed307`: `run_model_predictions.py`, `run_judge_results.py` | `cais/hle-diamond` @ `04eeb7e`, **text-only rows (728 of 1,000)** | their system prompt and `format_message`; one response per question; unanswered questions re-asked up to 3 rounds, as their README suggests | their judge prompt and structured output, judged by **`google/gemma-4-31B-it`** (their default: o3-mini) with a 16,384-token judge budget (theirs: 4,096); their `dump_metrics`: accuracy over all 728 (no answer = wrong), Wald 95 % CI, calibration error |
| **CritPt** | [CritPt-Benchmark/CritPt](https://github.com/CritPt-Benchmark/CritPt) `c998cd7`: `critpt_generate` | the 70 public test challenges (`data/public_test_challenges`) | their `multiturn_without_answer_without_tool` config: their system prompt, solve turn, then their code-template formatting turn | their `evaluate_all_results.py` on Artificial Analysis's grading server (needs `CRITPT_API_KEY`; there is no local grader for the test set), one batch of 70 per epoch; accuracy, **5 epochs, mean@5** |
| **SciCode-Verified** (default SciCode) | EvalScope `scicode_verified` adapter, PR #1978 [fxmarty-amd/evalscope](https://github.com/fxmarty-amd/evalscope) `701e8ea`: the setup AMD used for Mistral-Large-4 ([EVALUATION.md](https://huggingface.co/amd/Mistral-Large-4-1T-A52B-Quark-MXFP4)) | `shhu2001/SciCode-Verified` @ `eea11a86` (64 problems, 287 graded steps) | `provide_background=true`, `prompt_mode=official` (official single-turn prompts with the earlier steps' code), 65,536 tokens per step | `grading_envs=or`: a step passes if its tests pass in either pinned environment (Python 3.11 / numpy 1.26.4 / scipy 1.13.1, or Python 3.12 / numpy 2.4.2 / scipy 1.17.1; 1,800 s each); **4 repeats**, pass@1 averaged over the repeats: main problem (every graded step passes, headline) and subproblem |
| SciCode original (opt-in) | [scicode-bench/SciCode](https://github.com/scicode-bench/SciCode) `e3158ea`: `eval/inspect_ai/scicode.py` | test split, **no background** | their Inspect task | their scorer; one sample. Runs only through the suite `apertus2/chonk/posttrain/stem_sft_scicode_original` or `--benchmark scicode` |
| **LAB-Bench** | [Future-House/LAB-Bench](https://github.com/Future-House/LAB-Bench) `998a8e0`: `labbench.Evaluator` + `OpenAIZeroShotAgent` (as their `scripts/score_baseline.py`) | the public split in their repository; the **six text-only categories** (FigQA and TableQA need images) | their zero-shot chain-of-thought multiple-choice prompt, choices shuffled by their Evaluator, with their "Insufficient information to answer the question" option | their `[ANSWER]X[/ANSWER]` parsing (chembench); per category: accuracy (correct / all), precision (correct / answered), coverage (answered / all); one run. LAB-Bench has **no official overall score** |
| AIME 2024 / 2025 / 2026 | lm-evaluation-harness, [swiss-ai fork](https://github.com/swiss-ai/lm-evaluation-harness) `3bbbb134` (no authors' harness exists) | `aime24_think`, `aime25_think` of the fork; `aime26_think` in `configs/lm_eval_tasks/aime26/` | the fork's DAPO prompt; `aime26` is the fork's `aime25` task, unchanged except for its dataset (`math-ai/aime26` @ `79037ae`) | the fork's exact-match scoring (`lm_eval/tasks/aime/utils.py`); **4 repeats, mean@4** |

GPQA Diamond also keeps an lm-eval row (`gpqa_diamond_think`), labelled as the historical comparison with earlier runs.

## What is set from outside (and why)

These are the only differences from the authors' own runs. None of them changes a prompt, a parser or a scorer.

| Setting | All benchmarks above |
|---|---|
| Sampling | **the model under test's own**: the setup's sampling profile and reasoning effort (`configs/sampling_defaults.json`, thinking profile: temperature 0.6, top_p 0.95; effort high). Upstream defaults differ (GPQA: temperature 0; HLE sends none; AMD ran SciCode-Verified at Mistral's 1.0 / 0.95 / effort medium). Compare scores across models only at the same sampling. |
| Reply cap | 131,072 tokens (GPQA's upstream 1,000 is too short for a reasoning model); CritPt 122,880 (its formatting turn re-sends the solve turn); SciCode-Verified 65,536 per step (AMD's) |
| Request timeout | 21,600 s for GPQA, HLE predictions, LAB-Bench and CritPt (the OpenAI client default of 600 s, and HLE's own 600 s, cut off long reasoning replies on a loaded server, and their retries then end the run); SciCode-Verified 5,400 s (AMD's) |
| HLE judge | `google/gemma-4-31B-it` (served by the suite's judge helper, structured outputs) instead of o3-mini; judge budget 16,384 instead of 4,096. Label results "text-only, Gemma-judged". |
| SciCode-Verified sandbox | EvalScope grades in a Docker image; Clariden has no Docker. The adapter's own grading script runs unchanged in **bubblewrap** (no network, environment cleared, the checkout invisible), with the two locked grading environments mounted where the image has them (`/opt/env2024`, `/opt/env2025`) and the adapter's build context at `/workspace` (see Execution environments). A run counts as complete only with every problem and the same 287 graded steps in each repeat. |
| LAB-Bench, reply without a final answer | When the whole budget goes to reasoning (no final content), the upstream parser raises `TypeError` and ends the run. Such a reply is scored as upstream scores an unanswerable question: unsure (not correct, not covered). |

## Execution environments

Each runner runs in its own locked environment (`requirements/<name>-official.lock`, built by
`scripts/common/locked_venv.sh` under `$SCRATCH/evals-post-train/eval-envs`). Only SciCode runs model-written code;
GPQA, HLE-Diamond and LAB-Bench only parse text, and CritPt is graded on Artificial Analysis's server.

| Benchmark | Where the model's code runs | Versions |
|---|---|---|
| **SciCode-Verified** | The adapter's own grading script, unchanged, in **bubblewrap** (no network, environment cleared, the checkout invisible). It mounts two locked environments where the adapter's Docker image has them, plus the adapter's build context at `/workspace` (`process_data.py`, `test_util.py`, the cleaned `test_data.h5`). The wrapper runs `/opt/env2024` first and `/opt/env2025` only if that fails, with 1,800 s each and BLAS/OpenMP threads set to 1. | As the image's Dockerfile: `/opt/env2024` **Python 3.11**, numpy 1.26.4, scipy 1.13.1, h5py, sympy, matplotlib<3.10; `/opt/env2025` **Python 3.12**, numpy 2.4.2, scipy 1.17.1, h5py, sympy, matplotlib (`requirements/scicode-verified-grading-2024.txt`, `-2025.txt`; the unpinned packages are locked). Each run first checks the Python, numpy and scipy versions inside the sandbox, the missing network and the hidden checkout. |
| SciCode original (opt-in) | The upstream Inspect task runs the tests with the runner environment's Python, against `test_data.h5` | Upstream pins none (`numpy`, `scipy` unversioned in its `pyproject.toml`); `requirements/scicode-official.lock` fixes them |

Differences from AMD's image that remain with bubblewrap (none with `OFFICIAL_SCV_SANDBOX=opensandbox`, below):
- **CPU architecture.** Clariden is aarch64 (GH200); the image is normally built on x86-64. numpy and scipy use OpenBLAS on both, so floating-point results can differ in the last bits. The tests compare with tolerances.
- **Patch versions.** `python:3.11-slim` gives whatever 3.11.x is current at build time; the lock and the uv-managed Python fix one. The same goes for the unpinned h5py, sympy and matplotlib.

## SciCode-Verified on OpenSandbox (the default with `OPENSANDBOX_API_KEY`)

With `OPENSANDBOX_API_KEY` set, `run_official.sh --benchmark scicode_verified` grades the steps in **the adapter's own
Docker image** on Breithorn's OpenSandbox server (Kata microVMs, linux/amd64); without it, or with
`OFFICIAL_SCV_SANDBOX=bwrap`, in the two locked venvs in bubblewrap (`scicode_verified.py --sandbox opensandbox|bwrap`).
With OpenSandbox both differences from AMD's run listed above (no Docker, aarch64) disappear: a step's floating-point
result can differ between aarch64 and x86-64 enough to flip an `np.allclose` check. The runner (and the job it runs in)
only sends requests; the grading runs on the OpenSandbox cluster's CPUs.

- **The image** is the adapter's Dockerfile and build context, assembled from public sources
  (`scripts/custom/official/scicode_verified_image/prepare_context.py`: the Dockerfile and helpers of the pinned EvalScope
  commit, the cleaned `test_data.h5` of the pinned dataset revision with its md5 checked), built for amd64 and pushed to
  GHCR by `.github/workflows/scicode-verified-image.yml`, and pinned by digest in
  `requirements/scicode-verified_image.ref` (or `OFFICIAL_SCV_IMAGE=<image>@sha256:...`). OpenSandbox cannot build images.
- **Grading** (`scripts/custom/official/scicode_verified_osb.py`): a pool of pods (`OFFICIAL_SCV_PODS`, default 64)
  from that image, each grading one step at a time with the adapter's own wrapper script, as user `nobody` with the
  image's environment; afterwards every process and `/tmp` file of that user is removed. Every pod has a deny-all egress
  policy: host names do not resolve and connections to addresses time out (port 53 is answered by the policy's own DNS
  filter). A pod failure (lost stream, API error) reruns the step on a new pod; after three the run stops instead of
  scoring the step. Before grading, one pod checks each environment's Python, numpy and scipy, the test data's md5 and
  the missing network. Pods carry the run's label and `created-by`, and are deleted at the end (else after 24 h).
- **Needs** `OPENSANDBOX_API_KEY`, and for the private GHCR package `GHCR_USERNAME` and `GHCR_TOKEN` (a classic token with
  only `read:packages`), all in `scripts/secrets.env`. They stay with the runner (the token goes to the OpenSandbox server
  with the create request): pods never see them.

## SciCode-Verified: generation and grading as separate phases

Grading never changes a verdict by when or in what order it runs: each step's test script is self-contained (the
code of steps 1..k and step k's tests, run in a fresh process). So the runner (`scicode_verified.py --phase`,
`scripts/custom/official/scicode_verified_phases.py`) can:

- **grade a problem's steps in parallel** (always; `--serial-steps` restores the adapter's one-after-another order).
  A problem with several slow steps no longer adds them up: grading's wall time is bounded by the slowest single step
  (two environments × 1,800 s), not the slowest problem.
- **generate and grade separately**: `--phase generate` saves every prediction and grades nothing (its `summary.json`
  says `"graded": false`, and the run does not become `latest`); `--phase grade` grades the saved predictions of the
  same run folder and never calls the model (a missing prediction stops it).

`run_official.sh` picks the phase with `OFFICIAL_SCV_PHASE`:

- `handoff`, **the default with OpenSandbox**: the job that serves the model generates, and each problem-repeat is
  graded on the pods as soon as its generation is done, while the others are still generating (one EvalScope slot per
  problem-repeat, so a slow grading never holds back generation; the model still gets at most `OFFICIAL_CONCURRENCY`
  requests at once). When the last prediction is saved and a grace period
  (`OFFICIAL_SCV_HANDOFF_GRACE`, 120 s) has passed, the pod pool is closed and the job ends: the problem-repeats still
  being graded are abandoned, with nothing saved for them (`GradingAborted`, below), and
  `scripts/custom/official/scicode_verified_grade.sbatch` grades them. If grading finishes within the grace period, the
  job completes the run itself.
- `split`: generate in this job, then all the grading in the grading job.
- `all`, the default with bubblewrap: generate and grade in this job, to the end.
- `generate` / `grade`: one phase (`grade` with `OFFICIAL_RESUME_DIR`).

The grading job is submitted with `/usr/bin/sbatch` (also from a direct-serving job, whose `sbatch` runs scripts in
place; options in `OFFICIAL_SCV_GRADE_SBATCH_ARGS`, default `-A infra01 -p highprio --qos highprio2`). It only runs
the client: the grading runs on OpenSandbox. The run becomes `latest` once graded. Rerunning the generation of a
complete run submits no second grading job while one is queued (`grade_job` in the run folder).

**A step that cannot be graded is never scored.** The adapter's `_verify_subproblem` turns any `Exception` into a failed
step (0.0). When a step's pods fail three times, or the pool is closed at the hand-off, the pod pool raises
`GradingAborted`, a `BaseException`, which passes both the adapter and EvalScope's work pool. That problem-repeat's
grading stops with no review saved, and the next grade phase grades it again from the start. A step counts only with a complete verdict from the adapter's wrapper (its `SCV_ENV` line for each environment it tried, ending in a PASS with exit 0, or a FAIL for every environment with exit 1; a per-environment timeout is such a FAIL): a wrapper that was itself killed (e.g. exit 137) is a grading failure, retried on a new pod, then `GradingAborted`; never a wrong answer. The same holds for the local sandbox: a sandbox that cannot start or does not finish within the outer limit (beyond
the wrapper's own per-environment limits) raises `GradingAborted`.

**Resuming and provenance.** `scv_run.json` holds the settings a run was generated with (EvalScope's cache key); a
resume or grade with different settings is refused and the file is never rewritten. `scv_grading.json` records what
graded the run (OpenSandbox and the image digest, or bubblewrap and the hashes of the two environment locks); once a
review is saved, grading the run with anything else is refused, and the summary reports that record. A run's reviews
therefore always come from one grading backend. The reviews completed before
the stop are kept: EvalScope stages a fresh run's reviews in `<cache>.jsonl.rerun-<id>` and publishes them only after
aggregating, so on `GradingAborted` the runner publishes that file itself (every line in it is a whole graded
problem-repeat), and the grade phase grades only the rest. Closing the pool cancels the pod create requests in flight,
deletes a pod whose create returns afterwards before it can run anything, and then deletes everything left with the
run's label, pending pods included.

## Checking prompt parity

`scripts/custom/official/prompt_parity/run.sh` runs each official runner on one question against a local stub server
that records the exact requests. It then rebuilds the same prompts with the pinned upstream code alone and compares
the strings (GPQA: system message, reasoning call and answer call; HLE: prediction messages and judge prompt;
LAB-Bench: prompt and choice set). SciCode-Verified and CritPt build their prompts inside the pinned upstream code
(EvalScope's adapter, `critpt_generate`), so their captured requests are kept for inspection. No GPU or model is needed;
it exits 1 if any prompt differs. Run it after bumping any `requirements/*_official.commit`.

## Pins and environments

| File | What it pins |
|---|---|
| `requirements/<name>_official.commit` | the upstream repository and commit (`gpqa`, `hle`, `critpt`, `labbench`, `scicode`, `scicode-verified`) |
| `requirements/<name>-official.txt` / `.lock` | the runner's environment (`.txt` edited, `.lock` generated; see CONTRIBUTING.md) |
| `requirements/scicode-verified-grading-2024.lock`, `-2025.lock` | SciCode-Verified's two grading environments |

Credentials (`scripts/secrets.env`): `HF_TOKEN` with access to the gated datasets (`cais/hle-diamond`), and
`CRITPT_API_KEY` for CritPt grading (without it the submissions are written but not graded).
