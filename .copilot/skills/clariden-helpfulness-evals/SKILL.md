---
name: clariden-helpfulness-evals
description: Run the eight report-scoped helpfulness diagnostics on Clariden using existing native scorers and immutable evidence.
---

# Report-scoped helpfulness jobs

Read `docs/helpfulness.md` and `docs/helpfulness-cluster.md`. Support only biography
matching, factual-profile invariance, non-code MT-Bench, AlpacaEval 2 LC,
Arena-Hard v2, EQ-Bench 3, WildBench v2 and ELEPHANT social attributes.
Reuse existing harness/upstream implementations; do not introduce parallel
standard benchmark implementations or reintroduce removed evaluation families.

Confirm allocation authorization, account/partition, resource caps, ARM64
runtime/EDF, native checkpoint backend, independent open judge and permanent
output paths before submitting. An example command is not authorization.
Do not install/download/start servers or allocate additional resources without
permission. Do not inspect credentials or unrelated users' storage.

Use prepared, isolated repository runtimes and exact staged source/rubric hashes.
Separate generation from judging and global Alpaca LC aggregation. Give each
disjoint shard a unique output directory. Preserve native rendering, decoding,
raw requests/responses, failures and explicit denominators. Missing or malformed
outputs are failures, not zeroes, abstentions or successful repaired verdicts.

`scripts.helpfulness.full_checkpoint` runs the seven full-retained families;
`scripts.helpfulness.profile_invariance` runs the separate factual diagnostic.
Replacement judges and adapted subsets are diagnostics, not leaderboard scores
or accepted calibration. Do not resurrect removed acceptance wrappers.

Monitor exact job IDs with Slurm accounting. Never duplicate an uncertain
submission, relax a failed check, overwrite historical evidence or cancel jobs
without authorization. Keep permanent artifacts separate from disposable scratch.
Credentials belong in protected runtime mechanisms, not files committed here.
