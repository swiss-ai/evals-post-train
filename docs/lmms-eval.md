# Multimodal benchmarks (lmms-eval)

`scripts/lmms_eval/run_lmms_eval.sh` runs one multimodal benchmark of [lmms-eval](https://github.com/swiss-ai/lmms-eval)
against a served OpenAI-compatible endpoint (`--model openai`): images travel in the chat requests, the server
renders them and applies the chat template. The job loads no model.

| Task | Examples | Reported metric (key in `summary.json`) |
|---|---:|---|
| `mmstar` | 1500 | `average,none` (mean over categories) |
| `mmmu_val` | 900 | `mmmu_acc,none` |
| `chartqa` | 2500 | `relaxed_overall,none` |

Pinned: the lmms-eval commit (`requirements/lmms-eval.txt`). Not pinned: the datasets (the tasks name no revision)
and the container image (`containers/env_lmms_eval.toml`, a file on the store). Clariden only.

## Run

Serve the model, here Apertus 1.5 8B with the suite's launch block (4 data-parallel workers; at vLLM's default
GPU memory fraction the image encoder runs out of memory, hence 0.6):

```bash
python3.11 -m scripts.common.suites serve multimodal/full --setup apertus-1.5-8b --serve-only --submit
```

Wait for `<run folder>/logs/<job id>/endpoint_url` ([how](../README.md#serving-only-evals-in-separate-jobs)), then
check the pipeline and run the benchmarks, one job each. `HF_TOKEN` is required.

```bash
TARGET_API_KEY=local python3.11 -m scripts.common.suites run multimodal/smoke \
  --api-base-url "$URL" --model apertus-1.5-8b=apertus-1.5-8b --submit
```

```bash
TARGET_API_KEY=local python3.11 -m scripts.common.suites run multimodal/full \
  --api-base-url "$URL" --model apertus-1.5-8b=apertus-1.5-8b --submit
```

Any other endpoint works the same through `--api-base-url`, with the key chosen by URL
([credentials](../README.md#credentials)). One benchmark by hand:

```bash
sbatch scripts/lmms_eval/run_lmms_eval.sbatch --task mmstar --model <served name> --api-base-url <url>
```

`suites serve` without `--serve-only`, and `suites evaluate`, do not run these rows yet: their eval jobs use the
prebuilt image, which has no lmms-eval.

## Decoding

The `greedy` profile (temperature 0, [sampling](sampling.md)), `--max-new-tokens 16384` (replacing the tasks' own
16 to 128) and `--seed 1234`. The seed is lmms-eval's, for its own random generators; no request carries one.
Thinking is not switched on or off by the runner: the server's chat template decides.

lmms-eval treats a model name containing `o1`, `o3`, `o4` or `gpt-5` as an OpenAI reasoning model and drops
temperature and the token limit, so the runner refuses such a name.

## Results

Each run has its own folder under `<run folder>/results/lmms_eval/<task>/`:

- `<model>/<time>_samples_<task>.jsonl`: one line per example (question, target, the model's answer, token counts,
  score),
- `<model>/<time>_<task>_results.json`: lmms-eval's aggregate results and configuration,
- `summary.json`: the scores, the settings, and how many answers hit the token limit.

lmms-eval exits 0 when an evaluation fails and scores an unanswered request as wrong, so the runner fails the job
if a file is missing or any request got no answer. With `--model-id`, a run without
`--limit` that wrote its `summary.json` is exported to [Every Eval Ever](results.md#launched-runs).

## Weights & Biases

A run that succeeded is uploaded as the other frameworks upload theirs: to `apertus/e-p-t-pool` (`--wandb-entity`,
`--wandb-project`; a suite's launches use the suite's project) whenever `WANDB_API_KEY` is set, unless
`--no-wandb` or `WANDB_MODE=disabled`. The W&B run is the model's (`--name`), and gets `<task>/<metric>` scores,
checkpoint metadata and a table of up to five examples (question, target, answer), correct and incorrect ones
where the task scores each example. The full samples stay in the run folder.

## Datasets

A dataset is downloaded on first use, inside the job (MMMU took over 45 minutes). Point `HF_HOME` at a cache that
already has it, or download it first.
