# Contributing

## Principles

- **Stand-alone:** no coupling to a downstream consumer.
- **Generic:** no model-specific fixes in shared code (launchers, probes, checks, scripts): no detection keyed on a model name, and no loosening of a shared check because one model trips it. A model that does not fit the generic mechanism gets an existing per-run flag (e.g. Nemotron's `--no-bos`, configured downstream in `evals-svc` suite setups), or the generic workaround documented.
- **Simple:** one code path over extra modes; small PRs.
- **No harness patching:** configure upstream agent harnesses and frameworks through their native configuration flags, config files, and environment variables rather than patching or modifying upstream harness internals.
- **Pinned:** pin what you add (datasets, harness commits, packages) so runs can be repeated.

## Before you open a PR

```bash
uv run --all-extras python -m unittest discover -s tests
```

CI also runs syntax checks, ShellCheck and the Harbor tests ([ci.yml](.github/workflows/ci.yml)). Harbor's tests are skipped locally unless Harbor is installed (Python >= 3.12, `pip install -r requirements/harbor-runtime.lock`).

Smoke-test your change with a few samples (`--limit`) and `--no-wandb`, so nothing reaches the shared W&B project. For Harbor and EvalScope, `--gold` checks environments and scoring without a model.

Run `bash -n` on edited shell scripts; they must work on macOS bash 3.2 (`${ARR[@]+"${ARR[@]}"}` under `set -u`), quote paths, and never `rm -rf` a variable path.

**Bug fixes** come with a test in `tests/` that fails without the fix (offline `unittest`: no cluster, network or model), and update the docs if documented behavior changes.

## Adding a benchmark to an existing framework

| The benchmark... | Framework |
|---|---|
| is a standard task with a built-in metric | lm-evaluation-harness |
| needs its own scorer, an LLM judge or a simulated user | Inspect AI |
| is agentic coding or terminal work, one container per task | Harbor |

EvalScope covers SWE-bench Verified and Pro and LiveCodeBench. Results are uploaded by the framework's existing W&B uploader.

**lm-evaluation-harness:** add the task to your task list (`*_main_table.txt`) or to a comparison suite downstream in [`evals-svc`](https://github.com/swiss-ai/evals-svc/tree/main/app/resources/suites). A task missing from [swiss-ai/lm-evaluation-harness](https://github.com/swiss-ai/lm-evaluation-harness) goes there first (declare `repeat_support:` in its YAML if it will run with `--repeats`), then bump the commit in `requirements/lm-eval-harness.txt` and add an entry to `configs/eval_export/task_mappings.json` when it needs custom dataset or metric metadata for EEE export. Details: [Adding a New Task](docs/lm-eval-harness.md#adding-a-new-task).

**Inspect AI:** a task in [inspect_evals](https://github.com/UKGovernmentBEIS/inspect_evals) needs no code (`--task <name>`); add an example to [docs/inspect-ai.md](docs/inspect-ai.md). Otherwise write a `@task` file under `scripts/inspect_ai/tasks/`, run it by path (`--task path/to/task.py`), and test it. `scripts/inspect_ai/tasks/aa_lcr.py` and its `tests/test_aa_lcr.py` are an example with a judge.

**Harbor:** add a pinned entry to `BENCHMARKS` in `scripts/harbor/run.py` (`name@1.0` or `@sha256:...`), list it in `run_harbor_eval.sh`'s header and [docs/harbor.md](docs/harbor.md), and check that `--gold --limit 2` scores 1 on each sandbox it supports. Tasks that need fixing after download get a patch in `scripts/harbor/task_patches.py`, with a test.

**Containerized trial images:** for containerized agentic benchmarks, route Docker Hub pulls through the cluster pull-through cache (`docker_hub_mirror` in `configs/endpoints.json`) and, ideally, mirror the benchmark's task images into the cluster registry (`image_copies` in `configs/endpoints.json`) with pinned digests in `configs/image_copies.json` so future runs avoid upstream rate limits (`429`) and repeated downloads ([docs/harbor.md](docs/harbor.md)).

**A new benchmark is done** only when it runs end to end, not just with `--limit`/`--gold`:

- against an OpenAI-compatible endpoint (`--api-base-url`),
- keeping per-sample traces on disk in the run folder by default ([docs/artifacts.md](docs/artifacts.md)),
- uploading metrics (and stratified samples) to W&B by default (`--no-wandb` to skip),
- exporting [Every Eval Ever (EEE)](docs/results.md#launched-runs) records for complete runs (when `--model-id` is given and `--limit` is not set), and
- on both Clariden and Beverin.

## Run outputs (traces, EEE, W&B)

Every runner follows the same output contract ([docs/artifacts.md](docs/artifacts.md), [docs/results.md](docs/results.md)):

- **Traces by default:** every run keeps full per-sample outputs and traces on disk in `<artifacts dir>/<model serve id>/results/<framework>/...` (`--log_samples` on lm-eval and lmms-eval, `.eval` logs on Inspect, trial folders on Harbor, per-sample outputs/trajectories on EvalScope, BFCL, tau2 and AutomationBench). Full traces stay on disk rather than going to W&B.
- **EEE export for complete runs:** launchers save `launch_settings/<time>.json` (`scripts/common/launch_settings.py`) and call `eee_export` (`scripts/common/eee_export.sh`) on completion, writing EEE records under `eee_export/<time>/<framework>/<task>/` whenever `--model-id <owner/model>` is given and the run is complete (no `--limit`, no failed requests).
- **W&B upload by default:** launchers upload to W&B automatically via `scripts/common/wandb.sh` whenever `WANDB_API_KEY` is available, skipping on `--no-wandb`, `WANDB_MODE=disabled`, `--gold`, or incomplete runs with non-model errors (`run_tau2_bench.sh` is the current exception and uses manual `update_wandb_tau2`; new runners must upload by default).
- **Non-eval errors & complete-run reporting:** configure benchmarks—especially agentic ones—so infrastructure, harness, sandbox/OOM, network/API/server, verifier, judge, or user-simulator errors are never counted as `0`. Exclude them from scored metrics, keep traces and error diagnostics on disk (e.g., `evaluation_errors`, `n_unscored`, `n_aborted`), support retry/resume where applicable, and exit non-zero. Only report/publish scores (W&B upload, EEE export, tables) when all expected trials/samples finished with zero non-model errors; genuine failures of the evaluated model itself (e.g., agent-side context overflow, empty/malformed reply, or agent timeout without server errors) still count as `0` and do not block reporting.

## Adding a framework

Follow the layout of the existing runners:

- [ ] `scripts/<framework>/run_<framework>_eval.sh` and `.sbatch` (Clariden), taking `--model`, `--api-base-url`, `--name`, `--limit`, `--model-id`, reading `TARGET_API_KEY` (default `CSCS_SERVING_API`; keys come from the environment or `scripts/secrets.env` via `scripts/common/secrets.sh`), and honoring `EVAL_PREBUILT_ENV=1` (no install at run time).
- [ ] Per-sample traces written into the run's output directory by default on every run.
- [ ] W&B upload on by default through `scripts/common/wandb.sh` (`--no-wandb` to skip), with an uploader `scripts/results/update_wandb_<framework>.py`.
- [ ] Every Eval Ever (EEE) export for complete runs: save launch settings with `scripts/common/launch_settings.py`, add a reader in `scripts/results/eval_export/launch_export.py`, and call `eee_export` (`scripts/common/eee_export.sh`) at the end of the runner.
- [ ] `requirements/<framework>-runtime.txt`, locked by `scripts/common/lock_requirements.sh`, installed through `scripts/common/locked_venv.sh` and in `containers/Dockerfile.eval`.
- [ ] `scripts/common/k8s_sandbox.py` for `--sandbox k8s`, if tasks run in containers.
- [ ] Tests (including W&B and EEE export coverage), plus a CI job if they need their own Python or packages.
- [ ] `docs/<framework>.md`, and the README's tables, Quick Start and Repository Structure.

## Changing a dependency

Edit the `requirements/*.txt`, run `scripts/common/lock_requirements.sh` (needs [uv](https://docs.astral.sh/uv/); `--upgrade-package <name>` moves one package), and commit both files. CI fails on a stale lock.

| File | Installed as |
|---|---|
| `inspect-runtime`, `evalscope-runtime`, `harbor-runtime`, `harbor-adapters` | the `.lock` |
| `lm-eval-runtime` | the `.lock`, in the prebuilt image and the built environment; the `.txt` only by the Megatron checkpoint converter, whose container provides torch |
| `lm-eval-harness.txt` | no lock: the harness commit, installed `--no-deps` (its dependencies go in `lm-eval-runtime.txt`); not in the prebuilt image, whose jobs fetch it (`scripts/common/pinned_repo.sh`), so a bump needs no image build |
| `kimina-runtime`, `kimina-server.commit` | the `.lock`, by `scripts/kimina/run_kimina.sbatch`; the `.commit` is the server it clones ([docs/kimina.md](docs/kimina.md)) |
| `medxpertqa-upstream.commit` | no lock: the authors' MedXpertQA commit `scripts/inspect_ai/tasks/medxpertqa.py` downloads its prompts, answer parsing and questions from |
| `musique-upstream.commit` | no lock: the `StonyBrookNLP/musique` commit `scripts/inspect_ai/tasks/musique_full.py` downloads its official `metrics/` scorer from |
| `helpfulness-upstream.json` | no lock: full source revisions and file SHA-256 values for the EQ-Bench 3, WildBench v2 and ELEPHANT Inspect tasks; every source is verified before use ([data and offline staging](docs/helpfulness.md#sources-data-and-disconnected-operation)) |
| `apertus2.txt` | no lock: the `apertus-common` commit, installed `--no-deps` for `--chat-format apertus2` runs: into the harness overlay of built environments, and fetched by the prebuilt image's jobs (`scripts/common/pinned_repo.sh`), so a bump needs no image build; it is also the vLLM plugin of `docs/thinking.md`; its dependencies are in `lm-eval-runtime.lock` |
