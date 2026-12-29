# AGENTS.md

evals-post-train: stand-alone LLM evaluation infrastructure across
lm-evaluation-harness, Inspect AI, Harbor, EvalScope, and lmms-eval
([README.md](README.md)). **Read [CONTRIBUTING.md](CONTRIBUTING.md) first.**

It is stand-alone: never couple it to downstream consumers (such as
`evals-svc`).

## Rules

- **Offline checks before proposing a change:** run
  `uv run --all-extras python -m unittest discover -s tests`, plus `bash -n`
  (and `shellcheck --severity=error` if available) on edited shell scripts.
  Shell scripts must stay compatible with macOS bash 3.2.
- **E2E smoke run for benchmark changes:** whenever implementing a benchmark or
  changing a benchmark implementation, run an end-to-end smoke run before
  opening or finalizing a PR — a small `--limit` with `--no-wandb` against an
  OpenAI-compatible endpoint (`--api-base-url`) to verify execution, saved
  per-sample traces/output artifacts, and scoring end to end (and
  `--gold --limit 2` for Harbor / EvalScope where applicable). If an endpoint
  or cluster environment is unavailable in the current environment, state that
  explicitly instead of skipping silently.
- **Run outputs contract (traces, optional W&B, EEE):** every benchmark and
  runner must save full per-sample outputs and traces on disk by default
  ([docs/artifacts.md](docs/artifacts.md)), support optional W&B upload via
  `scripts/common/wandb.sh` (uploading metrics when `WANDB_API_KEY` is set, and
  skipping cleanly on `--no-wandb`, `WANDB_MODE=disabled`, or `--gold`), and
  export Every Eval Ever (EEE) records on complete runs
  ([CONTRIBUTING.md](CONTRIBUTING.md)).
- **Generic & simple:** no model-specific branches or loosened shared checks
  keyed on a model name; prefer existing per-run flags and a single code path.
- **Serving & eval harness containers (`EVAL_PREBUILT_ENV=1`):** keep model
  serving isolated in its own serving container (`containers/env_*.toml`,
  `scripts/direct_serving/`) and evaluate strictly over an OpenAI-compatible
  HTTP endpoint (`--api-base-url` / `$EVAL_API_BASE_URL`)—never load model
  weights in the eval container. Keep runners compatible with the prebuilt eval
  harness image (`containers/Dockerfile.eval`, `EVAL_PREBUILT_ENV=1`, both
  standalone and in `scripts/direct_serving/job.py`) with no runtime dependency
  installs: pin commits/versions, declare new Python dependencies in
  `requirements/*.txt`, run `scripts/common/lock_requirements.sh` to update
  `requirements/*.lock` (CI fails on stale locks), install from `.lock` in
  `containers/Dockerfile.eval`, and update `containers/eval-image-inputs.txt`
  for any newly copied file (only `--no-deps` pinned repos fetched via
  `scripts/common/pinned_repo.sh`, such as `lm-eval-harness.txt` and
  `apertus2.txt`, stay out of the image).
- **No secrets:** never commit or log secrets, API keys, or credentials (keep
  keys in the environment or `scripts/secrets.env`).
- **Chat template, thinking models, judges, sampling, Apertus 2 flags:** follow
  the shared policy in [README.md](README.md#chat-template) and
  `scripts/common/` ([docs/sampling.md](docs/sampling.md),
  [docs/thinking.md](docs/thinking.md)).
