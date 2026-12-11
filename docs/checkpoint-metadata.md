# Checkpoint Metadata

Optional training-progress metadata for the model checkpoint under test, shared across every
evaluation launcher (`scripts/common/checkpoint_metadata.py`) and W&B uploader (`scripts/results/`).
Nothing is written or logged unless at least one flag is passed.

## Flags

Every evaluation launcher (`launch_evaluations.sh`, `run_inspect_eval.sh`, `run_harbor_eval.sh`,
`run_evalscope_eval.sh`, `run_bfcl.sh`, `run_tau2_bench.sh`, `run_lmms_eval.sh`, `run_gdpval.sh`),
the suite runner (`python -m scripts.common.suites run|serve|evaluate`), and every `update_wandb_*.py`
uploader takes the same flags:

| Flag | Type | Meaning |
|---|---|---|
| `--optimizer-step <int>` | integer >= 0 | Training optimizer step of the checkpoint |
| `--consumed-tokens <int>` | integer >= 0 | Total training tokens consumed up to this checkpoint |
| `--flops <float>` | finite number >= 0 | Total training FLOPs (e.g. `1.5e22`) |
| `--meta <key=value>` | string (repeatable) | Custom metadata entry (e.g. `--meta stage=sft --meta training_run=apertus2-8b`) |

Keys in `--meta` must start with a letter or digit and use only letters, digits, `_`, `.`, `-`, or `/`.
Reserved top-level names (`optimizer_step`, `consumed_tokens`, `flops`, `meta`) are rejected in `--meta`;
use the dedicated flags for them. Repeating the same `--meta` key keeps the last value.

## Example

```bash
scripts/inspect_ai/run_inspect_eval.sh --task gsm8k \
  --model my-checkpoint --api-base-url https://api.swissai.svc.cscs.ch/v1 \
  --optimizer-step 12000 --consumed-tokens 50000000000 --flops 1.5e22 \
  --meta stage=sft --meta training_run=apertus2-8b
```

```bash
bash scripts/lm_eval_harness/launch_evaluations.sh single --task gsm8k_cot \
  --model my-checkpoint --api-base-url "$URL" --api-model-name my-checkpoint \
  --optimizer-step 12000 --consumed-tokens 50000000000 --flops 1.5e22 \
  --meta stage=sft
```

## Persistence

When any flag is provided, the launcher writes `<out-dir>/checkpoint_metadata.json` alongside the
run's results (omitting fields that were not set):

```json
{
  "consumed_tokens": 50000000000,
  "flops": 1.5e+22,
  "meta": {
    "stage": "sft",
    "training_run": "apertus2-8b"
  },
  "optimizer_step": 12000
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
   `--checkpoint-metadata <path>` plus CLI flag overrides `--optimizer-step`, `--consumed-tokens`,
   `--flops`, `--meta`).
2. **Record all provided metadata in `wandb.config`** (with `allow_val_change=True`, merging custom
   `meta` keys on resumed runs): top-level `optimizer_step`, `consumed_tokens`, `flops`, and `meta`.
3. **Log the numeric fields (`optimizer_step`, `consumed_tokens`, `flops`) to `wandb.log` and
   `wandb.summary`** so runs can be plotted against training progress and filtered/sorted in W&B tables.
