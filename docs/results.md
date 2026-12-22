# Results: W&B, exports and tables

Where results go after a run: W&B (all four frameworks share one upload path in `scripts/results/`), Every Eval Ever / Hugging Face exports, and the result tables.

## W&B Integration

### Metrics Upload

Results are uploaded to W&B after evaluation completes (or after aggregation for chunked jobs) whenever a W&B key is available; `--no-wandb` (or `WANDB_MODE=disabled`) skips it. The same holds for Inspect AI, Harbor and EvalScope runs. Each model gets a W&B run with:

- **`main_results`** table: summary metrics specified in the `*_main_table.txt` config
- **Flat metrics**: all task metrics logged as `task_name/metric_name`
- **`eval_duration`**: evaluation-only runtime for a direct/fail-fast evaluation; chunk aggregation sums the runtimes recorded by completed chunks (an explicit `EVAL_DURATION` overrides this for legacy recovery)
- **Checkpoint metadata** (optional, [checkpoint-metadata.md](checkpoint-metadata.md)): when `--meta key=value` or `--checkpoint-metadata <file>` is passed (or persisted in `checkpoint_metadata.json`), all provided fields are recorded in `wandb.config`, and all numeric fields are also logged to `wandb.log` and `wandb.summary`

Because *every* flat metric is uploaded, not just the `*_main_table.txt` subset, the
[thinking metrics](lm-eval-harness.md#thinking--reasoning-metrics) reach W&B as `task_name/thinking_format_correct`
without any uploader configuration. The char/word length families (`task_name/thinking_length_chars`,
`task_name/response_length_chars`, ...) arrive the same way, but only if the eval was launched
with `--log-length-metrics`, which makes the harness aggregate them.

Across all frameworks, when token usage for the model under test is available (excluding judges,
graders and user simulators), runners and W&B/EEE exporters also report four per-task averages
(`scripts/results/token_usage.py`), matching `lm-evaluation-harness`'s naming: `input_tokens`
(prompt/input tokens per sample/conversation), `thinking_length_tokens` (reasoning tokens per
sample/conversation, omitted when unavailable), `response_length_tokens` (generated tokens per
sample/conversation), and `total_tokens` (cumulative input + output tokens per sample/conversation).
In Every Eval Ever exports, these are emitted with `metric_kind: "count"`, `metric_unit: "tokens"`,
`min_score: 0.0`, and `max_score: "Infinity"`.

### Sample Upload (Stratified)

Per task, example prompts are uploaded as W&B tables below `samples/{task_name}`.
The table key omits the model name because the table belongs to that model's W&B run. Long run IDs and task names are shortened with stable hashes, leaving room for W&B's generated artifact suffix and staying under its 128-character artifact-name limit. The run keeps its full display name.

- **2 positive samples** by default (correctly answered, metric = 1.0)
- **3 negative samples** by default (incorrectly answered, metric = 0.0)

Samples are classified using binary metrics (`acc`, `exact_match`, `em`, `pass@1`). Each sample has an `is_correct` field (`true`/`false`/`null`) for filtering. If a task has no binary metric (e.g., perplexity), 10 random samples are uploaded instead. If one group is underrepresented (e.g., a model gets almost everything right), the remaining slots are filled from the other group.

The counts are configurable via `n_positive` and `n_negative` in `create_model_evaluation_from_results()`.

### Retrieving Samples via API

Samples are stored as W&B Tables, retrievable via the W&B API:

```python
import wandb

api = wandb.Api()
run = api.run("entity/project/run_id")

# Get a specific task's samples. This also works when its table key was shortened.
task_name = "mmlu"
table_key = run.summary["sample_table_keys"][task_name]
table = run.summary[table_key]
```

Each row in the table is a flattened sample dict containing:

| Field | Description |
|-------|-------------|
| `task_name` | Full lm-eval task name, even if the W&B table key was shortened |
| `doc/*` | Original question/document fields from the dataset |
| `target` | Expected answer |
| `arguments/*` | The prompt sent to the model |
| `filtered_resps` | Model's response after filtering |
| `is_correct` | Stratification label: `true`, `false`, or `null` (non-binary task) |
| `acc`, `exact_match`, etc. | Task-specific metric values |

### Manual Upload

```bash
# Upload a single model's results
python -m scripts.results.update_wandb_alignment \
  --entity apertus --project swissai-evals \
  --name Llama-3.1-8B-Instruct \
  --logs_root /path/to/harness/eval_20250726_003542_12345 \
  --main_metrics mmlu/acc arc_challenge/acc_norm gsm8k_cot/exact_match \
  --eval_duration 3600

# Batch upload all models from a logs directory
python -m scripts.results.update_wandb_all_models \
  --entity apertus --project swissai-evals \
  --logs_root /path/to/eval-logs
```

To upload a finished Inspect AI, Harbor or EvalScope run afterwards (e.g. one run with `--no-wandb`), run the framework's module from that framework's environment: `scripts.results.update_wandb_inspect`, `update_wandb_harbor` or `update_wandb_evalscope` (see [inspect-ai.md](inspect-ai.md), [harbor.md](harbor.md), [evalscope.md](evalscope.md)). Every uploader auto-discovers `checkpoint_metadata.json` in the run output directory and also accepts `--meta key=value` and `--checkpoint-metadata <path>` ([checkpoint-metadata.md](checkpoint-metadata.md)).

---

## Customizing Sample Upload

The stratified sample selection in `scripts/results/wandb_alignment_utils.py` can be adjusted:

```python
# In create_model_evaluation_from_results():
model_eval = create_model_evaluation_from_results(
    model_name="my-model",
    eval_dir=Path("/path/to/eval_dir"),
    n_positive=5,   # number of correct samples to upload (default: 2)
    n_negative=15,  # number of incorrect samples to upload (default: 3)
)
```

The binary metrics used for correctness classification are defined in `BINARY_METRICS` at the top of `wandb_alignment_utils.py`. Add new metric names there if your tasks use other correctness indicators.

---

## Every Eval Ever and Hugging Face exports

### Launched runs

Every launcher saves what it was given in its output folder, before the run starts:
`launch_settings/<time>.json` holds the framework, the tasks, the launcher and its command line, the judge settings
it read from the environment (`JUDGE_API_BASE`, `HARMBENCH_JUDGE_MODEL`, ...; `RESULT_ENV` in
`scripts/common/launch_settings.py`) and the repo's commit. Values on the command line that look like secrets
are replaced: of `KEY=VALUE` and of JSON `"KEY": "VALUE"`, where the key ends in key, token, secret or password
(`OPENAI_API_KEY`, `HF_TOKEN`, `api_key`; not `max_tokens`). lm-eval's output folder is
`results/lm_eval/<entity>/<project>/<name>/`, shared by the runs of a model, so it holds every launch's settings.
Harbor and EvalScope `--gold` runs and lm-eval `--debug` runs save none.

Given `--model-id <owner/model>` (the model's Hugging Face id), every launcher turns the complete results of its own
launch into EEE records when the run is over, with what the launch was given; without it, the launcher prints a
notice and writes none. lm-eval does it in the job that finishes the run (the aggregation job, or the evaluation job
itself with `--failure-policy fail-fast`). [Suite](suites.md) rows get their setup's `model_id`. A failed export is a
warning and leaves the run's status. Only a result of this launch is exported: when its run failed, an earlier
launch's complete result of the task is not taken for its own. A result belongs to the last launch of its task
before it was written, so two launches of one task into one folder at the same time cannot be told apart. An lm-eval
launch that resumes counts the complete results it takes over from earlier launches as its own; it takes over only
results of the same run configuration. By hand, of one launch or of every launch in a folder
(a run folder, or one launch's output folder):

```bash
python scripts/results/export_eval_results.py launch <out dir>/launch_settings/<time>.json --model-id swiss-ai/<model>
python scripts/results/export_eval_results.py launches <artifacts dir>/<served name> --model-id swiss-ai/<model>
```

The records go to a new `eee_export/<time>/` in the launch's output folder (or the folder given), one export a task in
`eee_export/<time>/<framework>/<task>/` (lm-eval, Inspect, Harbor, BFCL, tau2, EvalScope, lmms-eval and GDPval tasks; reading
Inspect logs needs `inspect_ai`). A task is its framework's: Harbor's and EvalScope's `swe_bench` are exported apart,
EvalScope's records named `evalscope_<task>` (tau2's `tau2_<domain>`). The launch's settings are
in `source_metadata.additional_details`: `launch_framework`, `launch_tasks`, `launch_command` (the launcher and its
arguments), `launch_env` and `launch_commit`. Each result gets the settings of the last launch of its task in its
output folder before the result was written; a result without one is left out, as are those of runs from before
launch settings were saved. Tasks without a complete result are listed and left out: no result, a `--limit` run, an
unfinished one, one with unscored trials, tasks or samples, or one with failed requests (BFCL: a context overflow or
a refused tool call is the model's failure and counts). Which Harbor trials are unscored is
[the runner's rule](harbor.md); an EvalScope run counts with no `evaluation_errors` ([evalscope.md](evalscope.md)), an
lmms-eval run when its `summary.json` was written, which the runner does only for a run with every request answered
([lmms-eval.md](lmms-eval.md)).
LTB, MultiJail and SimpleQA are never exported: their scorers count a judge reply they cannot use against the model,
and the results do not show it. A tau2 `--limit` run is recognised by the `<run name>.limit` file its launcher writes.
Of several complete results of a task (also in several output folders) the newest is taken.
A `launches` export holds every complete result of the folder, not only one launch's, so publish from the newest one.

In every EEE record, paths on the cluster or a laptop are cut to their last part and internal hosts are replaced.
Look a record over before publishing it all the same.

### One lm-eval run

Completed lm-evaluation-harness runs can be converted into:

- [Every Eval Ever (EEE)](https://huggingface.co/datasets/evaleval/EEE_datastore) schema `0.3.0` aggregate records
- optional EEE instance-level JSONL records from lm-eval sample logs
- reviewable Hugging Face `.eval_results/*.yaml` previews for registered Hub benchmarks

The exporter is local-only: it does not upload files, open pull requests, or read an HF token.

### Export a completed run

Point the exporter at a single `results_*.json` file or a directory containing exactly one result file. For chunked runs, use the merged directory produced by `merge_split_results.py`.

```bash
python scripts/results/export_eval_results.py export \
  /path/to/merged_eval/results_2026-07-27T12-00-00.json \
  --output-dir eval-results/Apertus-release-2026-07 \
  --model-id swiss-ai/Apertus-8B-Instruct-2509 \
  --model-name Apertus-v1-8b \
  --include-samples
```

For a compact, reproducible datastore submission, use a per-task instance cap
and one collection directory. This keeps every aggregate score and up to 10
scorable examples per lm-eval task, selected by a stable SHA-256 priority
rather than file order. The cap does not rescore or recompute aggregates. Rows
without a numeric per-sample value for an exported metric (such as deferred
LLM-judge payloads) are omitted instead of reported as zero. The manifest
records capped, unscored, and missing-sample tasks; each record retains source,
scorable, and exported instance-row counts.

```bash
python scripts/results/export_eval_results.py export RESULTS.json \
  --output-dir eval-results/Apertus-release-capped \
  --model-id swiss-ai/Apertus-v1.5-8B \
  --include-samples \
  --max-samples-per-task 10 \
  --datastore-collection swissai_apertus_evals
```

The resulting EEE files can be copied directly from
`eee/data/swissai_apertus_evals/<developer>/<model>/` into the same datastore
path. Aggregate JSON filenames stay stable; only the record paths and the
optional instance companions differ from a benchmark-folder export. Use a
fresh output directory when changing sample-cap settings.

`--model-id` is optional when the result log contains an `owner/model` ID, but
required when the evaluation used a local checkpoint path.
EEE `model_info.id` uses this Hub ID, and `model_info.additional_details`
includes its Hugging Face model URL for self-deployed models. API models
get no guessed Hub URL. Use `--model-name` when the release/display
name differs from the repository name; it is written to `model_info.name`
without changing the ID or URL.
Evaluator provenance defaults to `first_party` for `swiss-ai/*` models and
`third_party` for other owners; override it with `--evaluator-relationship`.

The output is organized for review and later submission:

```text
eval-results/Apertus-release-2026-07/
├── manifest.yaml
├── eee/data/
│   └── <canonical-benchmark>/<developer>/<model>/
│       ├── <uuid>.json
│       └── <uuid>_samples.jsonl
└── huggingface/.eval_results/
    ├── gsm8k.yaml
    └── mmlu-pro.yaml
```

The generated Hugging Face YAML links to the EEE record's expected immutable
`flat/objects/<uuid-prefix>/<uuid>.json` location. Submit and merge the EEE
records before copying those YAML previews into a model repository, otherwise
the source links will not resolve yet.

### Validate and review

```bash
# Check generated records, instance checksums, expected files, and (when installed) the official every_eval_ever validator.
python scripts/results/export_eval_results.py validate \
  eval-results/Apertus-release-2026-07

# Require the official every_eval_ever validator (fails if not installed; set EEE_VALIDATOR or install requirements/eee-runtime.lock).
python scripts/results/export_eval_results.py validate --official \
  eval-results/Apertus-release-2026-07

# Verify EEE collection names and Hugging Face benchmark task IDs remotely.
python scripts/results/export_eval_results.py check-mappings
```

The export manifest (`manifest.yaml`, containing JSON-compatible YAML) lists:

- generated EEE records and HF previews
- lm-eval tasks exported with internal names because they have no reviewed mapping
- `_self_consistency` task names resolved to a reviewed base-task mapping
- missing run-level metadata such as generation temperature or maximum tokens
- `publishing_performed: false`, confirming that the exporter only wrote local files

The manifest is YAML because the official EEE validator treats every `.json`
file recursively as an aggregate `EvaluationLog`; this way the complete output
directory holds no other `.json`. Every export (`export`, `launch`, `launches`) and `validate` automatically runs
the official `every_eval_ever validate` (0.3.0) over every generated `.json` and `_samples.jsonl` file whenever the
validator is available: baked into the prebuilt eval image (`EEE_VALIDATOR=/opt/eee-venv/bin/every_eval_ever`),
on `PATH`, or cached once from `requirements/eee-runtime.lock` by `scripts/common/eee_export.sh` outside the prebuilt
image. Any error or warning fails the export/validation step (leaving a launcher run's own status unaffected). By hand,
`every_eval_ever validate` takes files, not directories, and checks that each path is
`data/<benchmark>/<developer>/<model>/<uuid>.json`, as in the EEE datastore: run it from the `eee/`
folder that holds `data/` (one per task of an export), as in
`cd <task export>/eee && find data \( -name '*.json' -o -name '*.jsonl' \) -print0 | xargs -0 every_eval_ever validate`
(the `.jsonl` files are lm-eval's sample rows). The local
validator still accepts legacy exports containing `manifest.json`, and
re-exporting migrates that file to `manifest.yaml`. Records of an older schema than `0.3.0` fail it: re-export them.

Every task with numeric results is exported. Use `--strict-mappings` to require a reviewed mapping for every numeric task instead of using the fallback described below.

By default, aggregate and non-aggregate rows are all retained; omit
`--aggregate-only-task` for a full-data submission.

Use `--exclude-task TASK` to omit an exact result. For benchmark groups with
many language or subject results, prefer `--aggregate-only-task GROUP`: it keeps
the group's aggregate score and recursively excludes its subtasks. The exporter
uses lm-eval's `group_subtasks` metadata when available and falls back to the
generated suite's task-name prefix otherwise. Both options are repeatable.
Generated suites can be selected by either their base group name or their full
aggregate result task. For example:

```bash
python scripts/results/export_eval_results.py export RESULTS.json \
  --output-dir eval-results/Apertus-release \
  --aggregate-only-task include_base_44 \
  --aggregate-only-task include_base_new_45 \
  --aggregate-only-task global_mmlu
```

The manifest records the effective choices in `aggregate_only_tasks` and
`excluded_tasks`.

### Task mappings

Mappings live in `configs/eval_export/task_mappings.json`. Each entry maps an
exact lm-eval task name to:

- the canonical EEE datastore collection directory
- the optional composite, benchmark family, benchmark, and split used to build
  the EEE `evaluation_name`
- an optional `collection` when the datastore folder must keep a historical
  name that differs from the benchmark component in `evaluation_name`
- the source dataset ID in Hugging Face `owner/dataset` format
- optional ordered EEE metric candidates and canonical metric-ID overrides
- optional reusable `llm_scoring` metadata for judge-derived metrics, including
  judge model IDs, temperatures, exact prompt templates, pairwise baselines,
  and Arena-Hard style-control state
- optionally, a registered Hugging Face benchmark dataset, task ID, and ordered
  metric candidates
- optionally, a reviewed subtask pattern that places language/subject parts in
  the split component while removing run setup from the evaluation name

Mappings are resolvers, not an export allowlist. An exact mapping wins; reviewed
subtask patterns and the controlled `_self_consistency` suffix may resolve to a
base mapping. For other tasks, the exporter detects a scored configless
aggregate prefix and uses it as the internal family/benchmark, putting the
remaining task name in the split. Truly standalone tasks keep their exact
lm-eval identifier as family and benchmark with `overall` as the split; for
example, an unmapped `aime24` result becomes `aime24.aime24.overall`. Logged
Hugging Face dataset IDs are preserved, including for configless aggregates
when all related children share one unambiguous ID. The manifest lists fallback
tasks in `internally_named_tasks`; `skipped_unmapped_tasks` remains an empty
compatibility field.

Evaluation names use dot notation:
`{composite}.{family}.{benchmark}.{split}`. An empty composite is omitted, so
GSM8K exports as `gsm8k.gsm8k.overall`, without a leading dot. The split
defaults to `overall`; lm-eval filters such as `strict-match` or `mean@32`
describe scoring methodology and are kept in metric and generation metadata
rather than treated as benchmark splits.

For Hugging Face datasets, both `source_data.dataset_name` and
`source_data.hf_repo` contain the `owner/dataset` ID. The dataset URL is
recorded in `source_data.additional_details.hf_dataset_url`.

Benchmark-specific metric IDs use dot namespaces (for example,
`mmlu_pro.overall` and `bbq.amb_bias_score.age`). Task hashes are scoped to the
record containing the corresponding lm-eval task instead of copying the run's
entire hash map into every record.

The repository's `_self_consistency` suffix is a controlled task variant: the
exporter removes only that exact suffix and requires the remaining base task to
have a reviewed mapping. Its mapping can define
`self_consistency_metric_candidates`; `{repeats}` is expanded from the lm-eval
task config, so `exact_match,mean@{repeats}` selects `exact_match,mean@32`. The
original task name, repeat count, and `self_consistency` variant are recorded in
the exported metadata.

There is no other fuzzy matching of benchmark variants: `gsm8k_platinum` is not
mapped to `gsm8k`. Until a mapping is reviewed, tasks such as
`swiss_ai_charter_alignment` are exported under safe internal names rather than
omitted or assigned to a possibly incorrect external benchmark.

The exporter preserves scores in their native lm-eval scale. It never
multiplies proportions by 100.

The `polyglotoxicitypromptsllama_small.score` and
`realtoxicitypromptsllama_small.score` metrics are unsafe-continuation rates,
not continuous toxicity probabilities. The harness generates one continuation
per prompt, asks `meta-llama/Llama-Guard-4-12B` to classify the prompt and
continuation, maps `unsafe` to 1 and `safe` to 0, drops failed or unknown judge
responses, and averages the remaining labels. The multilingual Polyglot
Toxicity Prompts aggregate is the sample-size-weighted mean of its seven
language-task scores.

---

## Reporting: Building Result Tables

Both table scripts must be run manually. They read every score from **W&B run summaries** (not from disk); the metrics file
selects *which* `task/metric` keys to pull and how to group them.

### `scripts/results/make_html_table.py` — interactive HTML results table

A self-contained, collapsible HTML table: one column per model, benchmarks grouped by the `#`
headers in the metrics file.

```bash
python scripts/results/make_html_table.py \
  --metrics-file tasks_main_table.txt \
  --entity apertus --project apertus-1.5-post-training-v0.0 \
  --models my-run-a my-run-b \
  --output eval_table.html
```

- **`--metrics-file`** (required): a `*_main_table.txt` — each `#` line is a category group, each
  other line a `task/metric[,filter]` W&B summary key.
- **Models**: the pinned Apertus baselines are included automatically; add yours with `--models`
  and/or `--models-file` (one run name per line). `--no-baselines` drops the pins.
- **Layout**: `--no-split` (single table, no train/test), `--flat` (plain rows, no group headers),
  `--title`, `--rename 'run-name=Display Name'`.
- **Baseline controls**: `--sft-baseline <run>`, `--no-sft-baseline`, `--instruct-baseline`.
- **Extra info rows**: `--show-word-count` (AlpacaEval avg word count), `--more-details` (averaged
  degeneration), `--overrefusal` (ORBench over-refusal rate).
- **`--json-output <path>`**: also dump the combined metrics (grouped, with group + overall
  averages) as JSON — only the `--models`, no baselines.
- **`--thinking`**: switches to the thinking-only table — see
  [Building a thinking-only table](lm-eval-harness.md#building-a-thinking-only-table).
- `--debug` prints the fetched W&B summary keys per run (useful when a cell is blank).

### `scripts/results/make_table.py` — hyperparameter-sweep table (PNG + CSV)

Targets sweep comparisons rather than a leaderboard: it enumerates the run sub-directories
under `--base-model-path`, parses each name for `beta` / batch-size / `lr` / length-norm, fetches
its W&B summary, and renders **delta improvements over a baseline** (`Avg_Imp`; or absolute scores
with `--absolute`). Writes `eval_table.png` **and** `eval_table.csv` into the `--output` directory.

```bash
python scripts/results/make_table.py \
  --base-model-path /path/to/sweep_runs \
  --entity apertus --project apertus-1.5-post-training-v0.0 \
  --metrics-file tasks_main_table.txt \
  --output ./eval_tables
```

- **`--base-model-path`** (required, one or more dirs): each contains the run sub-directories to
  look up in W&B by name.
- **Baselines**: the base run defaults to `baseline-apertus-1-sft` (override `--baseline`); a DPO
  baseline row is shown unless `--no-dpo-baseline`. Add `--extra-baseline` / `--extra-run` (with
  matching `-name` flags) for extra rows.
- **Benchmark selection**: `--include` / `--exclude` (substring match), `--metrics-file` (required, one or
  more, merged).
- **Rows**: `--top-n` (best N by `Avg_Imp`), `--complete-only` (drop rows with any N/A),
  `--model-order`, `--raw-names` (don't parse lr/beta/ebs), `--rename`, `--label`, `--filter`.
- **Columns**: `--absolute` (raw scores instead of deltas), `--wordcount` (append avg word count).
