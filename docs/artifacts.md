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
| artifacts dir | `--artifacts-dir`; `ARTIFACTS_DIR`; `$SCRATCH/evals-post-train/artifacts`; `<repo>/artifacts` without `$SCRATCH`. |
| model serve id | `--model-serve-id`; `MODEL_SERVE_ID`; the name the model is served under (`--served-model-name` of a direct-serving job, `--api-model-name` of lm-eval, `--model` of the other runners), with `/` and the like replaced by `-`. A checkpoint path counts by its last part. |

The id stays the same when you launch again, so a rerun finds the earlier results and resumes, and each job adds its own `logs/<job id>/`. Give another `--model-serve-id` or `--artifacts-dir` for a fresh start.

| Framework | Results (without `--out-dir`) |
|---|---|
| lm-eval | `results/lm_eval/<W&B entity>/<W&B project>/<run name>/` |
| Inspect, Harbor, EvalScope | `results/<framework>/<run name>/` |
| BFCL | `results/bfcl/<model>-<version>/` |
| tau2 | `results/tau2/<job id, or date and time>/` |

**Keep results you need.** Scratch is purged: point runs worth keeping at the store via `--artifacts-dir` / `ARTIFACTS_DIR`. The home directory is small, and a full one fails jobs: a run whose artifacts dir is in it warns.

**Outside the run folder:**

- A script you `sbatch` yourself, without the lm-eval launcher, writes its Slurm files where its `#SBATCH` lines say (`logs/` in the checkout); pass `sbatch --output=... --error=...` to put them elsewhere. Its results still go to the run folder.
- Direct serving: `model-launch` writes the serving ranks' start scripts to `$HOME/.sml/job-<job id>/`, and `env_resolved_<job id>_<arch>.toml` to the top of the run folder.
- A judge that lm-eval's `--judge` launches keeps its own logs.
- Caches and environments stay on scratch; they are rebuilt when purged.

**Earlier runs** wrote to `<repo>/logs` (`LOGS_ROOT`, `--logs-root`). Those folders are left as they are, and a new launch does not resume from them. `LOGS_ROOT` and `--logs-root` are refused. A `--serve-only` job submitted earlier can still be evaluated: `eval_job.py` asks Slurm where it runs.
