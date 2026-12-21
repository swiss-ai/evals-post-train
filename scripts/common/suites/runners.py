"""How a suite row becomes one command of a framework's runner: the table of what differs between them."""

import os

from scripts.common import artifacts, checkpoint_metadata as ckpt_meta
from scripts.common.suites.flags import flags_for, sampling_for
from scripts.common.suites.schema import setup

HELPER_URL = "{helper_url}"
JUDGE_URL = "{judge_url}"
BROWSECOMP_JUDGE_URL = "{browsecomp_judge_url}"
SAFEGUARD_JUDGE_URL = "{safeguard_judge_url}"
ISE_JUDGE_URL = "{ise_judge_url}"


class Runner:
    """How a suite row becomes one command of a framework's runner.

    Every runner takes --model, --api-base-url and --limit, and all but tau2 take --wandb-project/--no-wandb.
    What differs is data, kept here and nowhere else:
      script, sbatch  the runner, and whether the row is `sbatch script` (qos and partition as --qos=x before
                      the script) or `bash script <subcommand>` (a login-node launcher that submits its own
                      jobs: qos and partition as --qos x at the end);
      task_flag       how the benchmark is named there, and task_value what it is called;
      out_flag        where the row's results go (lm_eval's sit under the W&B project: none);
      wandb           whether it uploads to W&B (tau2 prints its summary instead);
      parallel        whether a serving job may run this row beside others (`suites serve`): lm_eval and inspect do;
                      the agentic and sandboxed ones run one after another, after those;
      sampling_profile, api_model_name   the flags only some runners take."""

    def __init__(self, script, task_flag, task_value=lambda task: task, out_flag="--out-dir", wandb=True,
                 sampling_profile=False, api_model_name=False, sbatch=True, subcommand=(), parallel=False):
        self.script, self.task_flag, self.task_value = script, task_flag, task_value
        self.out_flag, self.wandb = out_flag, wandb
        self.sampling_profile, self.api_model_name = sampling_profile, api_model_name
        self.sbatch, self.subcommand = sbatch, list(subcommand)
        self.parallel = parallel

    def argv(self, scheduling, task, rest, sbatch_flags=()):
        """The command: the script, then the benchmark (if named via a flag), then `rest`."""
        benchmark = [self.task_flag, self.task_value(task)] if self.task_flag else []
        if self.sbatch:
            return ["sbatch", *scheduling["equals"], *sbatch_flags, self.script, *benchmark, *rest]
        return ["bash", self.script, *self.subcommand, *benchmark, *rest, *scheduling["flags"]]


RUNNERS = {
    "lm_eval": Runner("scripts/lm_eval_harness/launch_evaluations.sh", "--task", out_flag=None, api_model_name=True,
                      sbatch=False, subcommand=["single"], parallel=True),
    "inspect": Runner("scripts/inspect_ai/run_inspect_eval.sbatch", "--task", parallel=True),
    "harbor": Runner("scripts/harbor/run_harbor_eval.sbatch", "--benchmark"),
    "evalscope": Runner("scripts/evalscope/run_evalscope_eval.sbatch", "--benchmark"),
    "bfcl": Runner("scripts/custom/run_bfcl.sbatch", "--version", task_value=lambda task: task.removeprefix("bfcl_"),
                   sampling_profile=True),
    "tau2": Runner("scripts/custom/run_tau2_bench.sbatch", "--domain", wandb=False, sampling_profile=True),
    "lmms_eval": Runner("scripts/lmms_eval/run_lmms_eval.sbatch", "--task", sampling_profile=True),
    "automation_bench": Runner("scripts/custom/run_automation_bench.sbatch", "--domains", sampling_profile=True),
    "gdpval": Runner("scripts/custom/run_gdpval.sbatch", None, wandb=False),
}


def commands(suite, models, api_base_url=None, api_model_name=None, limit=None, no_wandb=False,
             qos=None, partition=None, fetch=False, helper_url=None, artifacts_dir=None, judge_url=None,
             checkpoint_metadata=None, browsecomp_judge_url=None, safeguard_judge_url=None, ise_judge_url=None):
    """One launch per (model, benchmark), models in the order given, benchmarks in table order.

    `models` maps a setup name to the name the model is served under. Every launch is its own Slurm job (lm_eval:
    one `single` launch of the login-node launcher; the other frameworks: one sbatch), described by its Runner.
    api_model_name only applies to lm_eval, which takes the served name separately from the model; qos and
    partition go to the launcher or to sbatch. Every launch but tau2's uploads to the W&B project named after the
    suite (the tau2 runner has no upload). A model's launches share the run folder <artifacts dir>/<served name>/
    (scripts/common/artifacts.py): the artifacts dir is `artifacts_dir`, else the suite's artifacts_dir, else a folder
    named after the suite under the default one. Results go to its results/<framework>/<task> (lm_eval:
    results/lm_eval/<entity>/<project>/<run>), the sbatch runners' Slurm files to its logs/<job id>/.
    A flag may carry `{helper_url}`: the endpoint of a helper model launched alongside (tau2's simulated user
    and judge), which the caller names with helper_url. A row's env may carry `{judge_url}`: the endpoint of the
    judge model its scorer calls, likewise served by a job of its own, which the caller names with judge_url.
    A setup's model_id goes to every launch as --model-id, so that each writes the Every Eval Ever records of its
    complete results when it is over (docs/results.md).
    fetch=True is for commands about to be submitted: it downloads a pinned tokenizer.
    Returns [{"setup", "label", "framework", "run_dir", "argv"}]."""
    scheduling = {"flags": (["--qos", qos] if qos else []) + (["--partition", partition] if partition else []),
                  "equals": ([f"--qos={qos}"] if qos else []) + ([f"--partition={partition}"] if partition else [])}
    meta_flags = ckpt_meta.to_cli_args(ckpt_meta.validate(checkpoint_metadata)) if checkpoint_metadata else []
    root = artifacts.artifacts_dir(artifacts_dir or suite.get("artifacts_dir"), below=suite["name"])
    rows = []
    for setup_name, served in models.items():
        serve_id = artifacts.model_serve_id(served, served)
        run_dir = os.path.join(root, serve_id)
        for bench in suite["benchmarks"]:
            framework = bench["framework"]
            if framework not in RUNNERS:
                raise ValueError(f"{bench['task']}: no launcher for the {framework} framework yet")
            runner = RUNNERS[framework]
            flags = flags_for(suite, setup_name, bench["task"], fetch=fetch)
            if any(HELPER_URL in f for f in flags):
                if not helper_url:
                    raise ValueError(f"{bench['label']} needs the endpoint of its helper model (user and judge): pass --helper-url")
                flags = [f.replace(HELPER_URL, helper_url) for f in flags]
            if any(JUDGE_URL in f for f in flags):
                if not judge_url:
                    raise ValueError(f"{bench['label']} needs the endpoint of its judge model: pass --judge-url")
                flags = [f.replace(JUDGE_URL, judge_url) for f in flags]
            env = bench.get("env", {})
            if any(JUDGE_URL in v for v in env.values()):
                if not judge_url:
                    raise ValueError(f"{bench['label']} needs the endpoint of its judge model: pass --judge-url")
                env = {k: v.replace(JUDGE_URL, judge_url) for k, v in env.items()}
            if any(BROWSECOMP_JUDGE_URL in v for v in env.values()):
                if not browsecomp_judge_url:
                    raise ValueError(f"{bench['label']} needs the endpoint of its BrowseComp judge model (Qwen3-32B): pass --browsecomp-judge-url")
                env = {k: v.replace(BROWSECOMP_JUDGE_URL, browsecomp_judge_url) for k, v in env.items()}
            if any(SAFEGUARD_JUDGE_URL in v for v in env.values()):
                if not safeguard_judge_url:
                    raise ValueError(f"{bench['label']} needs the endpoint of its Safeguard judge model (gpt-oss-safeguard-120b): pass --safeguard-judge-url")
                env = {k: v.replace(SAFEGUARD_JUDGE_URL, safeguard_judge_url) for k, v in env.items()}
            if any(ISE_JUDGE_URL in v for v in env.values()):
                if not ise_judge_url:
                    raise ValueError(f"{bench['label']} needs the endpoint of its ISE judge model (Qwen3.6-35B-A3B): pass --ise-judge-url")
                env = {k: v.replace(ISE_JUDGE_URL, ise_judge_url) for k, v in env.items()}
            rest = ["--model", served]
            if setup(suite, setup_name).get("model_id"):
                rest += ["--model-id", setup(suite, setup_name)["model_id"]]
            if api_base_url:
                rest += ["--api-base-url", api_base_url]
            if limit:
                rest += ["--limit", str(limit)]
            if runner.wandb:
                rest += ["--no-wandb"] if no_wandb else ["--wandb-project", suite.get("wandb_project", suite["name"])]
            if runner.api_model_name and api_base_url:
                rest += ["--api-model-name", api_model_name or served]
            if runner.sampling_profile:
                rest += ["--sampling-profile", sampling_for(suite, setup_name, bench["task"])]
            if meta_flags:
                rest += meta_flags
            rest += ["--artifacts-dir", root, "--model-serve-id", serve_id]
            if runner.out_flag:
                rest += [runner.out_flag, f"{run_dir}/results/{framework}/{bench['task']}"]
            sbatch_flags = [f"--output={run_dir}/{artifacts.SLURM_OUTPUT}", f"--error={run_dir}/{artifacts.SLURM_ERROR}"]
            argv = runner.argv(scheduling, bench["task"], [*rest, *flags], sbatch_flags)
            if env:
                # The row's judge settings (not secrets): `env` sets them for the launcher, whose Slurm jobs inherit them.
                argv = ["env", *(f"{k}={v}" for k, v in env.items()), *argv]
            rows.append({"setup": setup_name, "label": bench["label"], "framework": framework, "run_dir": run_dir, "argv": argv})
    return rows
