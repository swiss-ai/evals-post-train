# Artifacts: where a run's files go

Everything of one served model is in one folder:

```
<artifacts dir>/<model serve id>/
├── logs/<job id>/                  Slurm output of the job; of a direct-serving job also the server's logs,
│                                   its endpoint_url, the submitted job.sh and the eval image's file
└── results/<framework>/<run>/      each framework's own output, which resuming reads
    ├── checkpoint_metadata.json    optional checkpoint metadata, when provided (checkpoint-metadata.md)
    ├── launch_settings/<time>.json what each launch there was given, for the EEE export (results.md)
    └── eee_export/<time>/<framework>/<task>/   its Every Eval Ever records, with --model-id (results.md)
```

| | Chosen by, first match wins |
|---|---|
| artifacts dir | `--artifacts-dir`; a suite's `artifacts_dir` (suite commands and `--suite`); `ARTIFACTS_DIR`; `$SCRATCH/evals-post-train/artifacts`; `<repo>/artifacts` without `$SCRATCH`. A suite without `artifacts_dir` gets a folder named after it under the last three. |
| model serve id | `--model-serve-id`; `MODEL_SERVE_ID`; the name the model is served under (`--served-model-name` of a direct-serving job, `--api-model-name` of lm-eval, `--model` of the other runners), with `/` and the like replaced by `-`. A checkpoint path counts by its last part. Suite commands always use the served name (the setup's name, or the one given). |

The id stays the same when you launch again, so a rerun finds the earlier results and resumes, and each job adds its own `logs/<job id>/`. Give another `--model-serve-id` or `--artifacts-dir` for a fresh start.

| Framework | Results (without `--out-dir`) |
|---|---|
| lm-eval | `results/lm_eval/<W&B entity>/<W&B project>/<run name>/` |
| Inspect, Harbor, EvalScope | `results/<framework>/<run name>/` (a suite row: `results/<framework>/<task>/`) |
| BFCL | `results/bfcl/<model>-<version>/` (a suite row: `results/bfcl/<task>/`) |
| tau2 | `results/tau2/<job id, or date and time>/` (a suite row: `results/tau2/<domain>/`) |

**Keep results you need.** Scratch is purged: point runs worth keeping at the store, as the suites' `artifacts_dir` does. The home directory is small, and a full one fails jobs: a run whose artifacts dir is in it warns.

**Outside the run folder:**

- A script you `sbatch` yourself, without a suite or the lm-eval launcher, writes its Slurm files where its `#SBATCH` lines say (`logs/` in the checkout); pass `sbatch --output=... --error=...` to put them elsewhere. Its results still go to the run folder.
- Direct serving: `model-launch` writes the serving ranks' start scripts to `$HOME/.sml/job-<job id>/`, and `env_resolved_<job id>_<arch>.toml` to the top of the run folder.
- A judge that lm-eval's `--judge` launches keeps its own logs.
- Caches and environments stay on scratch; they are rebuilt when purged.

**Earlier runs** wrote to `<repo>/logs` (`LOGS_ROOT`, `--logs-root`) or to a suite's `results_dir`. Those folders are left as they are, and a new launch does not resume from them. `LOGS_ROOT`, `--logs-root` and `results_dir` are refused. A `serve --serve-only` job submitted earlier can still be evaluated: the eval job asks Slurm where it runs.
