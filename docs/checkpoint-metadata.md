# Checkpoint Metadata

Optional, schema-free metadata for the model checkpoint under test, shared across every
evaluation launcher (`scripts/common/checkpoint_metadata.py`) and W&B uploader (`scripts/results/`).
Nothing is written or logged unless at least one metadata flag is passed.

## Flags

Every evaluation launcher (`launch_evaluations.sh`, `run_inspect_eval.sh`, `run_harbor_eval.sh`,
`run_evalscope_eval.sh`, `run_bfcl.sh`, `run_tau2_bench.sh`, `run_lmms_eval.sh`, `run_gdpval.sh`),
the suite runner (`python -m scripts.common.suites run|serve|evaluate`), and every `update_wandb_*.py`
uploader takes the same two flags:

| Flag | Meaning |
|---|---|
| `--meta <key=value>` | Any metadata entry (repeatable). Valid JSON values (ints, finite floats, booleans, lists, objects, or JSON-quoted strings) keep their types; all other values (including leading-zero strings like `0019374`) stay strings. |
| `--checkpoint-metadata <file>` | Path to a JSON object of arbitrary metadata (`--meta` flags override file values). |

No field names are hardcoded — pass any keys you want (for example `optimizer_step`, `consumed_tokens`,
`flops`, `epoch`, `learning_rate`, `samples_seen`, `stage`, `training_run`, `is_ema`, etc.).
Keys must start with a letter or digit and use only letters, digits, `_`, `.`, `-`, or `/`.
Repeating the same key keeps the last value.

## Examples

```bash
scripts/inspect_ai/run_inspect_eval.sh --task gsm8k \
  --model my-checkpoint --api-base-url https://api.swissai.svc.cscs.ch/v1 \
  --meta optimizer_step=12000 --meta consumed_tokens=50000000000 --meta flops=1.5e22 \
  --meta stage=sft --meta training_run=apertus2-8b

bash scripts/lm_eval_harness/launch_evaluations.sh single --task gsm8k_cot \
  --model my-checkpoint --api-base-url "$URL" --api-model-name my-checkpoint \
  --checkpoint-metadata /path/to/checkpoint_meta.json --meta epoch=3
```

## Persistence

When any metadata is provided, the launcher writes a flat JSON object to
`<out-dir>/checkpoint_metadata.json` alongside the run's results:

```json
{
  "consumed_tokens": 50000000000,
  "flops": 1.5e+22,
  "optimizer_step": 12000,
  "stage": "sft",
  "training_run": "apertus2-8b"
}
```

- **Inspect, Harbor, EvalScope, BFCL, tau2, GDPval:** `<out-dir>/checkpoint_metadata.json`.
- **lm-eval-harness:** `<run_root>/checkpoint_metadata.json`, and copied into each evaluation / merged
  output directory (`harness/eval_*/checkpoint_metadata.json` and `harness/eval_merged_*/checkpoint_metadata.json`).
- **lmms-eval:** written to both `--out-dir/checkpoint_metadata.json` and `<run_out>/checkpoint_metadata.json`
  (next to `summary.json`).

Standalone `--no-wandb` runs (and frameworks without automatic W&B upload, such as tau2 and lmms-eval)
retain this file so downstream consumers and manual W&B upload scripts can read it directly.

## W&B Logging

All W&B uploaders (`update_wandb_alignment`, `update_wandb_inspect`, `update_wandb_harbor`,
`update_wandb_evalscope`, `update_wandb_bfcl`, `update_wandb_tau2`, `update_wandb_all_models`):

1. **Auto-discover** `checkpoint_metadata.json` in the run output directory (or accept
   `--checkpoint-metadata <path>` plus `--meta key=value` overrides).
2. **Record all provided metadata fields in `wandb.config`** (with `allow_val_change=True`).
3. **Log all numeric metadata fields** (any `int` or finite `float`, excluding booleans)
   to both **`wandb.log`** (in the same history step as task metrics) and **`wandb.summary`** so
   runs can be plotted against any numeric metadata key and filtered/sorted in W&B tables.
