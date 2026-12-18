# AutomationBench, straight from upstream

`scripts/custom/run_automation_bench.sh` runs [AutomationBench](https://github.com/zapier/AutomationBench) ([arXiv:2604.18934](https://arxiv.org/abs/2604.18934)) as upstream ships it, with nothing of ours in between: any tag, branch or commit of the repository (`--git-ref`, default `1.5.0.1`), the dependencies upstream's own `uv.lock` pins (Python >= 3.13, `verifiers >= 0.2.0`), and any domain that ref has.

At `1.5.0.1`, `--domains all` runs the 6 public domains (30 hand-reviewed tasks, 5 each: `sales`, `marketing`, `operations`, `support`, `finance`, `hr`); `--domains simple` runs the 200-task foundational single-/two-step baseline. All 47 simulated SaaS tools run in-process in Python — no Docker/Kubernetes sandboxes or real SaaS credentials are needed.

> **Public vs. leaderboard scores:** the upstream repository ships only the **public** task set. The official Zapier / Artificial Analysis leaderboard scores a separate, harder held-out private set, so public scores are useful for local testing, checkpoint comparisons and regressions rather than leaderboard comparisons.

```bash
scripts/custom/run_automation_bench.sh --domains all --model <served model> \
  --api-base-url "$EVAL_API_BASE_URL" --limit 2 --no-wandb
```

- **Install.** In the [prebuilt eval image](lm-eval-harness.md#prebuilt-evaluation-image-no-installs-at-run-time) upstream's checkout and its `.venv` are baked in at the ref of `requirements/automationbench-upstream.commit` (`1.5.0.1`), using Python 3.13 from `/opt/python`: nothing is installed or downloaded at run time, and `--git-ref` must name that ref or its commit (another ref, or `--repo`, is refused). Outside the image the ref is checked out into a cache keyed by its commit (`${EVAL_ENV_CACHE_ROOT:-$SCRATCH/evals-post-train/eval-envs}/automationbench-upstream`, `--cache-dir` to move it) and `uv sync --frozen --python 3.13` installs upstream's `uv.lock` into the checkout's own `.venv`. A bump of the image's AutomationBench is a change of `requirements/automationbench-upstream.commit` (and so a new image).
- **Models & credentials.** With `--api-base-url`, the endpoint is normalized to `/v1` and reached through upstream's `RetryingOpenAIChatCompletionsClient` (with `--api-key-var TARGET_API_KEY`, defaulting to the [CSCS key for that URL](../README.md#credentials), so the key never enters argv or `results.json`). Without `--api-base-url`, upstream auto-detects first-party OpenAI (`OPENAI_API_KEY`), Anthropic (`ANTHROPIC_API_KEY`), or Gemini (`GEMINI_API_KEY`); `--api` overrides the lane (`chat_completions`, `responses`, `anthropic`, `gemini_interactions`).
- **Sampling & thinking.** Standard flags (`--temperature`, `--top-p`, `--top-k`, `--min-p`, `--repetition-penalty`, `--sampling-profile`, `--sampling-config`, `--enable-thinking`, `--no-enable-thinking`, `--reasoning-effort`) follow [docs/sampling.md](sampling.md) and [docs/thinking.md](thinking.md). AutomationBench has no default sampling override (`null` in `configs/sampling_defaults.json`), so nothing is sent unless requested. `--reasoning-effort` is passed natively to `auto-bench`; sampling fields (and `chat_template_kwargs` when `--api-base-url` is given) are merged into upstream's `--extra-body`. Explicit `--extra-body` JSON overrides on top.
- **Options.** `--domains` (`all`, `simple`, or comma-separated domain names), `--toolset` (`api` default, `zapier`, `limited_zapier`), `--limit <n>` (`--num-examples`), `--max-steps` (default `50`), `--max-concurrency` (default `32`, upstream's `--max-concurrent`), `--tasks`, `--skip`. Anything after `--` is forwarded verbatim to `auto-bench` (e.g. `-- --no-ensure-complete`).
- **Results & completeness.** Upstream exports atomically to `<--out-dir>/results.json` (with crash-safe checkpointing in `results.json.ckpt/` and automatic `--ensure-complete` retries of aborted tasks). `scripts/custom/automation_bench_summary.py` then computes and writes `<--out-dir>/summary.json` with overall and per-domain `pass_rate` (`task_completed_correctly`) and `partial_credit` (`score`); when scored domains and `simple` are combined, `simple` is reported in `by_domain` and excluded from overall (matching upstream). Any task still listed in `aborted_tasks`, or fewer tasks than `--limit`, causes a non-zero exit so incomplete runs never pass silently.
- **W&B.** Uploaded automatically when `WANDB_API_KEY` is set (default `apertus/e-p-t-pool`; `--wandb-entity`/`--wandb-project` override, `--no-wandb` disables). Multi-domain runs log `automation_bench` (overall) plus `automation_bench_<domain>` per domain; single-domain runs log `automation_bench_<domain>`. Pass `--wandb-traces` (or `--traces` to `python3 -m scripts.results.update_wandb_automation_bench`) to attach `results.json` gzipped as a trace artifact.

In a Slurm job (CPU-only, against an already-serving endpoint):

```bash
sbatch scripts/custom/run_automation_bench.sbatch --domains all --model <served model> \
  --api-base-url "$EVAL_API_BASE_URL" --limit 2 --no-wandb
```

It is also registered as the `automation_bench` framework in [suites](suites.md).
