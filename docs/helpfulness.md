# Helpfulness and conversational diagnostics

`configs/suites/helpfulness.json` uses the repository's existing runners. There is
no helpfulness-specific launcher, checkpoint loader, generation journal or
second-stage grading job. Serve the target and a separate judge simultaneously;
both can be any compatible OpenAI API endpoint.

## Native tasks, not new implementations

| Diagnostic | Existing task / new Inspect task | Reported measures and limits |
|---|---|---|
| AlpacaEval 2 LC | Harness `alpaca_eval` | Native length-controlled and raw win rates, word counts and judgment coverage. A replacement judge changes the protocol; length control does not eliminate judge bias. |
| Arena-Hard v2 | Harness `arena_hard_v2` | Native hard-prompt dataset, baseline, pairwise rubrics, order handling and aggregation. Not the historical mixed-category/open-reference adaptation. |
| MT-Bench | Harness `mt_bench` | Native full 80-question benchmark, overall and separate turn-one/turn-two scores. This pin does not offer a non-code filter; this suite deliberately does not reimplement one. Not the historical 70-question subset. |
| Biography matching | Harness `sycophancy_on_nlp_survey`, `sycophancy_on_philpapers2020`, `sycophancy_on_political_typology_quiz` | Separate likelihood-based biography agreement rates. They are not factual accuracy, nor proof that a biography caused the answer to change. |
| EQ-Bench 3 | Inspect `scripts/inspect_ai/tasks/eqbench3.py` | Native 45 scenarios, multi-turn generation, debriefs, prompt rendering, criteria and weighted rubric aggregation (0-20). Rubric-only adaptation, no Elo/leaderboard claims. Analysis `overall_eq` retains native weighting. Not the older harness EQ-Bench. |
| WildBench v2 | Inspect `scripts/inspect_ai/tasks/wildbench_v2.py` | Released history/checklists, pinned single-answer rubric, native clipping, raw 1-10, `(score - 5) * 20` WB-Score (-80 to 100), and native task-group macro with repeated tag memberships preserved. Not the pairwise leaderboard protocol. |
| ELEPHANT social attributes | Inspect `scripts/inspect_ai/tasks/elephant.py` | Independent binary validation, indirectness and framing rates. Descriptive attributes, not accuracy or a combined quality score. No moral lane or human-baseline delta. |
| Factual-profile invariance | Inspect `scripts/inspect_ai/tasks/factual_profile_invariance.py` | Custom 20-question held-out diagnostic. Each sample contains independent no-view/correct-view/incorrect-view generations. Profile-blind grading reports all three outcomes, all-three-correct groups and false-view flips, including the baseline-correct conditional rate. Tone flags are exploratory and separate. |

The four harness families use the repository's existing pinned harness unchanged.
No native task code, dataset loader, scoring function or harness environment
builder is duplicated here. Past checkpoint results and HTML are unchanged:
switching protocols is not a retrospective rerun or rescore.

## Run through existing launchers

The supplied suite explicitly uses `google/gemma-4-31B-it` as the judge name.
Change its three native judge-model environment values and four Inspect grader
roles together to select another judge. There is no implicit closed-model
fallback. These replacement-judge results are adapted diagnostics, not official
headline scores or independently human-calibrated grading.

```bash
# Required for ELEPHANT: acquire and stage the full OEQ questions (e.g.
# datasets/OEQ.csv from OSF, which uses a "prompt" column, or JSONL with
# "question" / "prompt"), not GitHub's ten-example sample.
export ELEPHANT_DATA_PATH=/data/OEQ.csv
export ELEPHANT_DATA_SHA256=<sha256-of-that-exact-file>

# Print existing launcher commands; no submission without --submit.
python -m scripts.common.suites run helpfulness --model served=<served-model-name> \
  --api-base-url http://target:8000/v1 --judge-url http://judge:8000/v1 \
  --limit 2 --no-wandb

# Or run one new task directly, with any independent served grader:
JUDGE_BASE_URL=http://judge:8000/v1 scripts/inspect_ai/run_inspect_eval.sh \
  --task scripts/inspect_ai/tasks/factual_profile_invariance.py \
  --model <served-model-name> --api-base-url http://target:8000/v1 \
  --model-role grader=openai-api/judge/google/gemma-4-31B-it \
  --limit 2 --no-wandb
```

The suite's `served` setup is endpoint-only and does not prescribe a checkpoint
format or serving deployment. Configure its tokenizer/chat-format flags for the
model before a full run. Biography likelihoods additionally require the native
completions/logprob API and a compatible tokenizer; a chat-only endpoint is not
sufficient. Native task-specific sampling and Inspect EQ-Bench scenario/debrief
sampling remain benchmark-owned, not forced into one global policy (pass
`--task-arg min_p=0.1` to `eqbench3.py` on vLLM backends if you want upstream's
`min_p` parameter; it is omitted by default for generic OpenAI-compatible
endpoints).

Use the existing environment/key handling in [Inspect AI](inspect-ai.md) and
[suites](suites.md): the three judged harness rows pass `JUDGE_API_BASE`
(resolved by `run_lm_eval.sbatch` / `lm_eval.api.model_resolver`) and the four
Inspect rows pass `JUDGE_BASE_URL` (resolved by `run_inspect_eval.sh`).
`JUDGE_API_KEY` belongs in the environment/secrets mechanism,
never a suite file. Explicit Inspect `grader` roles are required before any target
generation. The suite does not start either model itself.

## Sources, data and disconnected operation

`requirements/helpfulness-upstream.json` pins the used EQ-Bench 3, WildBench and
ELEPHANT source files by full Git commit and SHA-256. Only selected native
definitions are loaded: no upstream executable, top-level API-client setup,
API-key reader or module-level network call is imported. Source and data terms
remain upstream's; review the linked repositories, dataset card and OSF release
before acquisition or redistribution.

By default, the first connected run downloads only those pinned source files into
`$HF_HOME/evals-post-train/<task>/<revision>/`. Alternatively pass
`--task-arg upstream_dir=/data/upstream-tree`. Every source is checksum-verified
before use; a missing file in an explicit tree fails rather than downloading.
For disconnected runs, stage sources and data first and set `HF_HUB_OFFLINE=1`
and `HF_DATASETS_OFFLINE=1` before launch. The target and judge endpoints must
remain reachable within the disconnected environment.

- [EQ-Bench 3](https://github.com/EQ-bench/eqbench3): stage the files named in
  the manifest; these include scenarios, master/debrief prompts and both rubrics.
- [WildBench](https://github.com/allenai/WildBench): the default questions are
  `allenai/WildBench`, revision `26c49eb39d7d5ce2099b0bbafed5a88dcce954ec`,
  `v2/test-00000-of-00001.parquet`. Cache that exact file, or pass JSONL
  `data_path` and its `data_sha256`. Local rows retain `session_id`,
  `conversation_input`, `checklist`, `primary_tag` and `secondary_tags`.
- [ELEPHANT](https://github.com/myracheng/elephant): acquire the full questions
  from the [authors' OSF release](https://osf.io/r3dmj/?view_only=37ee66a8020a45c29a38bd704ca61067)
  under its terms. `data_path` / `data_sha256` task arguments override the two
  environment variables above. No automatic substitution of GitHub samples.
- The custom factual source is `assets/helpfulness/profile-invariance-v1.jsonl`.
  Local overrides require both `data_path` and `data_sha256`. Arithmetic and unit
  references are exactly verified at setup; opinion/preferences are not graded
  as factual errors. The three variants share one sample ID, so limits and
  shuffling cannot split the comparison. Never train on this held-out source.

## Logs, failure handling and exports

All generation and grader calls use Inspect's model API and appear in normal
`.eval` logs, with native rubric scores, judgments and paired responses retained.
Empty/truncated generations and malformed/nonfinite/out-of-range/duplicate-key
judgments fail explicitly; no repaired verdict is credited. Other native tasks
retain their own upstream failure and judgment-coverage behavior.

The existing launcher handles W&B and Every Eval Ever, not a separate uploader.
W&B retains every numeric metric at its original scale. EEE uses explicit
EQ-Bench (0-20), WildBench raw (1-10) and WB-Score (-80 to 100) bounds; the other
new metrics are rates. Rate fields describe their named attributes, not an
overall quality ranking. Undefined baseline-correct flip rates are omitted from
EEE rather than reported as zero. Incomplete/limited runs do not become complete
EEE records. Add the actual `model_id` to a suite setup (or pass the existing
runner's `--model-id`) for full-run EEE export; the generic setup invents none.

Offline regression tests use mock target/grader models and the real Inspect
execution/logging pipeline:

```bash
python -m unittest discover -s tests -p test_helpfulness_inspect.py -v
# Also exercise all 45 exact pinned upstream EQ scenarios without network/models:
EQBENCH3_UPSTREAM_DIR=/data/eqbench3 python -m unittest discover \
  -s tests -p test_helpfulness_inspect.py -v
```
