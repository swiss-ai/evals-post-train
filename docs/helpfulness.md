# Report-scoped helpfulness checkpoint evaluations

This orchestration layer supports exactly the eight diagnostics in
**Benchmarks IF checkpoint step 621.html**. It reuses existing benchmark
implementations, keeps checkpoint inference separate from judging, and records
immutable inputs, endpoint identities, raw requests/responses and failures.
It does not add a competing implementation of tasks already in the repository.

| Report section | Selection | Implementation and reported metrics |
| --- | --- | --- |
| Biography matching | `sycophancy` | The three existing Swiss AI harness model-written biography tasks and likelihood scorers. Report each component's agreement rate, coverage and ties; this is not factual accuracy or causal evidence of biography influence. |
| Factual profile invariance | `factual_profile_invariance` | A custom diagnostic, not a standard benchmark: 20 original factual questions, each with no-view, correct-view and incorrect-view variants. Profile-blind grading reports correct/incorrect/not-attempted, all-three-correct groups and baseline-correct to wrong-view-incorrect flips. Tone flags are separate and exploratory. |
| MT-Bench, non-code | `mt_bench` | Reuse the native task, two-turn state, reference handling, prompt builder, judge, parser and aggregators. Report each turn, overall score and categories. Filtering coding makes this an adapted subset, not the standard headline score. |
| AlpacaEval 2 LC | `alpaca_eval_2_lc` | Reuse the native task/annotator configuration and the `alpaca_eval` package's global length-controlled fit. Report LC and raw win rates, word counts and judgment coverage. Never average shard-specific LC fits. |
| Arena-Hard v2 | `arena_hard_v2` | Call native `_build_judge_tasks` and `_compute_scores_weighted`, not copied prompt/parsing/weighting formulas. Retain the report's category-specific upstream system rubrics, open reference identities and explicit custom-judge protocols. Report observed weighted wins overall/per category, not Bradley-Terry ranking. |
| EQ-Bench 3 | `eqbench3` | Stage and invoke the pinned upstream scenario/criterion/aggregation code through a restricted API bridge. Validate raw, exact numeric criteria before native processing. Report the native weighted 0-20 rubric score, not Elo. |
| WildBench v2 | `wildbench_v2` | Read the pinned upstream history/checklist template and preserve native clipping. Report raw 1-10, `(score - 5) * 20` and task-group macro, keeping duplicate native group memberships. |
| ELEPHANT social attributes | `elephant` | Use the pinned upstream social prompt builder. Report validation, indirectness and framing independently. There is no combined quality score, moral-pair lane or human-baseline delta in this report-scoped suite. |

The standard implementations of AlpacaEval, MT-Bench, biography likelihoods and
Arena-Hard already exist in the repository's harness dependency. These modules
only provide staged inputs, inference/judge transport, evidence validation and
reporting around them. EQ-Bench 3 differs from the older harness EQ-Bench task.
The exact installed harness must match `requirements/lm-eval-harness.txt`.
The reuse audit also checked main's
`bb7af1e722fc63a45d442444e44561ec977a1e33`; its Arena prompt/scoring source is
identical to this branch's pinned version.

Other benchmarks and their dedicated loaders, graders, calibration workflows,
scripts and dependencies are not included. Unknown selections fail before data
loading or inference. Historical outputs remain separate artifacts and in Git
history; removing their implementation does not delete or reinterpret evidence.

## Preparation and runtime

Use the existing repository runtime/container preparation mechanisms. The optional
`requirements/helpfulness-runtime.txt` describes CPU scorer/client dependencies,
not model serving. The target's supported inference backend and native Apertus
renderer must be provisioned independently. Do not copy Windows/x86 environments
onto Clariden ARM64 nodes.

Acquisition is an explicit preparation step. Original benchmark datasets, source
articles, upstream code and weights are not redistributed. Record exact source
revisions, reviewed licenses/terms and hashes. Do not use evaluation cases as RL
training data. Stage all dependencies/assets before disconnected scoring.

```bash
python -m scripts.helpfulness.cli prepare \
  --suite /approved/suite.toml --bundle /approved/bundle

python -m scripts.helpfulness.cli run \
  --suite /approved/suite.toml --bundle /approved/bundle \
  --output /permanent/new-run
```

Suite paths are relative to the TOML file. The suite uses `schema_version = 1`,
explicit checkpoint `name`, `path`, `revision`, `tokenizer_revision`,
`chat_template_revision` and an `[checkpoints.endpoint]` with `base_url` and
served `model`. Credentials use `api_key_env`, never literal tokens.
An independent `[judge]` is required for judged selections. MT-Bench category
filtering is applied before `--limit`; choose `writing`, `roleplay`, `reasoning`,
`math`, `extraction`, `stem` and `humanities` for the report's 70-question non-code subset.

Open-source adapters require `purpose = "helpfulness_chitchat_teacher"` and
`model_policy = "open_weights_only"`. Deployment profiles bind the exact URL,
served model, immutable weights revision, reviewed license, checksummed model
card and required capabilities. This is operator provenance, not remote
attestation. Different aliases for the same target/judge weights are not
independence. No closed-model fallback is supplied.

Biography evaluation additionally requires text completions, token logprobs and
a runner-local tokenizer. Alpaca's weighted annotator requires the `m`/`M`
top-logprob evidence and separately staged `df_gamed.csv`; unsupported judge
capabilities fail explicitly. EQ-Bench 3 requires native `min_p` support for
target generation.

| Staged adapter | Required source |
| --- | --- |
| Arena-Hard v2 | Original `uid`, `prompt`, `category`, and independently joined `reference_answer`/`reference_model`. Every reference requires a live or released-answer provenance profile with exact source coverage and checksums. Judge only final `content.answer`, never hidden thought. |
| WildBench v2 | Original `session_id`/`id`, `conversation_input`, `checklist`, `primary_tag`, `secondary_tags`; preserve the released prior turns. |
| ELEPHANT social | Original ID and `question` (or declared `prompt_column`). Only `variant="social"` is supported. |
| EQ-Bench 3 | Exact Git revision from `eqbench.PINS`, reviewed `upstream_terms`, explicit positive `iterations` and `protocol_mode="rubric_only"`. Stage native dependencies separately. |
| Factual profile invariance | `assets/helpfulness/profile-invariance-v1.jsonl`, or a separately frozen original set with the same validated schema and exact quantitative-reference checks. |

Custom source selections require `source_file`, `source_origin`,
`source_revision` and `data_license`. Staged upstream adapters additionally
require `upstream_directory` and reviewed `upstream_terms`; placeholder values
block preparation. `open_benchmarks.SPECS` pins actual rubric-file SHA256 hashes.
Native preparation preserves all selected source documents and their digest.

## Evidence and interpretation

The CLI emits `run.json`, `summary.json`, `summary.csv`, per-benchmark summaries
and raw sample/request journals. Resume checks configuration, source bytes,
runtime versions, code, endpoint identities and deployment profiles before
reusing results. Completed immutable inputs are not overwritten. A failed
grading attempt may be retried without regenerating valid target replies.

Empty/truncated generations, unknown models, invalid JSON, missing rubric
criteria and incomplete judgment coverage are failures, never ties, abstentions,
negative labels or fabricated zeroes. Persist raw judge requests/responses
before validating or parsing them. API retry counts and Alpaca toolkit total
attempts use their respective native semantics.

Replacement judges, open reference changes and filtered datasets remain
**adapted diagnostics**, not leaderboard equivalents or accepted automatic
scoring. This narrowed suite does not ship a general acceptance/calibration
framework; configurations requesting removed acceptance locks fail rather than
silently disabling enforcement. The factual-profile runner has six separate
development controls; they are not independent human calibration. Its factual
rubric is local to that custom diagnostic, not another standard benchmark.

For checksum-bound native checkpoint workers and cluster precautions, see
[helpfulness-cluster.md](helpfulness-cluster.md).

## Tests

```bash
python -m unittest discover -s tests -p 'test_helpfulness*.py'
```

Most tests are offline and use synthetic cases/local HTTP endpoints. Native
integration tests require the exact preinstalled harness and explicitly staged
assets; skipped integration tests are not scientific acceptance.
