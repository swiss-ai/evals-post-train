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
  skipping cleanly on `--no-wandb`, `WANDB_MODE=disabled`, `--gold`, or
  incomplete runs), and export Every Eval Ever (EEE) records on complete runs
  ([CONTRIBUTING.md](CONTRIBUTING.md)).
- **Non-eval errors are never scored as 0 or reported as results:** configure
  benchmarks—especially agentic ones—so infrastructure, harness, sandbox/OOM,
  network/API/server, verifier, judge, or user-simulator errors are **not**
  counted as zero-score failures. Exclude them from scored metrics, keep
  traces/error diagnostics on disk (e.g., `evaluation_errors` / `n_unscored` /
  `n_aborted`), support retry/resume where applicable, and exit non-zero. Only
  report/publish evaluation scores (W&B upload, EEE export, tables) when all
  expected trials/samples finished with no non-model errors; genuine failures of
  the evaluated model itself (e.g., agent-side context overflow, empty/malformed
  reply, or agent timeout without server errors) still count as 0 and do not
  block reporting.
- **Do not patch agent harnesses:** configure upstream agent harnesses and
  frameworks through their native configuration flags, config files, and
  environment variables rather than monkey-patching, forking, or modifying
  upstream harness internals.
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
- **Cache agentic trial images in the cluster registry:** for containerized
  agentic benchmarks, route Docker Hub pulls through the cluster pull-through
  cache (`docker_hub_mirror` in `configs/endpoints.json`) and, ideally, mirror
  the benchmark's task images into the cluster registry (`image_copies` in
  `configs/endpoints.json`) with pinned digests in `configs/image_copies.json`
  so future runs of the same benchmark avoid upstream rate limits (`429`) and
  re-downloads ([docs/harbor.md](docs/harbor.md)).
- **No secrets:** never commit or log secrets, API keys, or credentials (keep
  keys in the environment or `scripts/secrets.env`).
- **Chat template, thinking models, judges, sampling, Apertus 2 flags:** follow
  the shared policy in [README.md](README.md#chat-template) and
  `scripts/common/` ([docs/sampling.md](docs/sampling.md),
  [docs/thinking.md](docs/thinking.md)).
