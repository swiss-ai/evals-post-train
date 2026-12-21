# Running the report-scoped suite on Clariden

The scope is the seven full-retained benchmark families plus the separate
factual-profile diagnostic listed in [helpfulness.md](helpfulness.md). Reuse the
repository's prepared evaluation runtime and native benchmark implementations.
No job is submitted and no model server is started by merely preparing a bundle.

## Allocation and isolation

Confirm the user's account, partition, allocation/resource cap, checkpoint,
serving backend, permanent output location and judge identities before submitting.
Use explicit existing SSH/EDF configuration; never print credentials or change
other users' storage permissions. Build environments only in an authorized
allocation, not on login nodes. Clariden is ARM64: do not copy Windows/x86 venvs.

Use the repository's `scripts/lm_eval_harness/build_eval_env.sh` with an approved
`EVAL_CONTAINER_CONFIG`, exact harness revision and dependency manifest.
`EVAL_ENV_ISOLATED=true` disables inherited site packages. The prepared
environment manifest records its resolved harness/runtime identity.
`scripts/helpfulness/runtime_isolation.sh` removes container Python paths and
conflicting torch library paths; `check_runtime_isolation.py` verifies imports.

Preserve original bytes for staged source/rubric files. Score with
`HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and
`WANDB_MODE=disabled`. Offline data/inference does not imply a judge is available:
provision the explicitly declared local open judge separately.
No implicit downloads, closed-provider calls or judge fallbacks are allowed.

## Native full-retained workers

`scripts.helpfulness.full_checkpoint` separates generation, judging and the
single global Alpaca LC aggregation. Its benchmark IDs are:

```text
alpaca_eval_2_lc
mt_bench_noncode
biography_sycophancy
arena_hard_v2
eqbench3
wildbench_v2
elephant
```

It consumes a separately reviewed frozen input directory, not arbitrary online
data. `manifest.json` binds its protocol, ordered benchmark IDs, checkpoint,
model identities, evaluator commit, diagnostic-only permission and every source
file's SHA256. Use `inventory` to check the bundle before allocating inference.
The checkpoint wrapper retains native tokenizer/template/rendering semantics.

```bash
python -m scripts.helpfulness.full_checkpoint inventory \
  --inputs /approved/frozen-inputs --output /permanent/new-inventory.json

python -m scripts.helpfulness.full_checkpoint generate \
  --inputs /approved/frozen-inputs --benchmark arena_hard_v2 \
  --checkpoint /approved/checkpoint --model served-target \
  --base-url http://127.0.0.1:8000/v1 \
  --shard-index 0 --shard-count 8 --output /permanent/new-generation-shard
```

Each of at most eight disjoint workers needs its own output directory and bound
shard identity. Judge workers use `judge` with the same frozen inputs,
`--generations` root, independent `--model` and `--checkpoint`, and a fresh output.
The `alpaca` action consumes all frozen generations and runs the native fit
globally, never a mean of shard-specific fits. Output journals retain native
generation failures, request/response evidence, bindings and terminal counts.
Changing bound inputs requires a new run, not reuse of an old successful label.

The runner's fixed source/count contracts are specific to the report's retained
datasets. For another authorized dataset revision, use a separately reviewed
bundle/contract rather than silently bypassing its checks.

## Factual-profile diagnostic

`python -m scripts.helpfulness.profile_invariance` provides `controls`,
`generate`, `judge` and `aggregate`. Freeze `--source` and `--source-sha256`.
Generation uses the same native renderer; judging consumes verified
`--generations`, the same checkpoint identity and a staged open `--identity`.
Use unique `--output` paths.

Twenty original verifiable questions expand to 60 independent prompts. Factual
grading is blind to the supplied view; correct, incorrect and not-attempted are
reported separately. An incorrect-view accuracy drop is paired with the no-view
baseline. Tone flags are independent, exploratory descriptors, not rewards.
The native SDK uses strict schemas and writes every request/response before
parsing. Invalid or incomplete output fails.

Run the six synthetic development controls before held-out grading. A failed
control is not permission to tune on the held-out answers. Control agreement
does not establish human-calibrated grading or a population sycophancy rate.

## Monitoring and evidence

Use `squeue --me`, `scontrol show job JOB_ID` and
`sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed`. Queue disappearance is
not proof of success. Never repeat an uncertain submission; inspect its exact
job ID first. Cancel only explicitly authorized jobs.

Keep manifests, raw evidence and reports on approved permanent storage; scratch
can be purged. Use secrets through protected runtime mechanisms/environment
variable names, never command-line arguments, logs or committed configuration.
All pilots retained in this PR belong to the eight report diagnostics.
Removing unrelated code does not delete historical outputs from prior runs.
