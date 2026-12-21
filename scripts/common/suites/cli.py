"""`python -m scripts.common.suites`: list, show, plan, flags, run, serve and evaluate."""

import argparse
import os
import shlex
import subprocess
import sys

from scripts.common import artifacts, checkpoint_metadata as ckpt_meta
from scripts.common.suites.flags import flags_for, sampling_for
from scripts.common.suites.runners import (
    BROWSECOMP_JUDGE_URL,
    HELPER_URL,
    ISE_JUDGE_URL,
    JUDGE_URL,
    SAFEGUARD_JUDGE_URL,
    commands,
)
from scripts.common.suites.serve import check_frameworks, eval_commands, evaluate_argv, job_argv
from scripts.common.suites.schema import REPO_ROOT, launch_for, load, served_name, setup, suite_names


def plan(suite, setup_name):
    """One row per benchmark: what a run under this setup is and what it reports."""
    return [{"label": b["label"], "group": b.get("group", ""), "task": b["task"], "framework": b["framework"],
             "flags": flags_for(suite, setup_name, b["task"]),
             "sampling": sampling_for(suite, setup_name, b["task"]), "metric": b["metric"]["label"],
             "key": b["metric"]["key"]} for b in suite["benchmarks"]]


def _table(rows, headers):
    widths = [max(len(str(r[i])) for r in [headers] + rows) for i in range(len(headers))]
    return "\n".join("  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip() for r in [headers] + rows)


def _job_options(parser, time):
    """The options `serve` and `evaluate` share: which rows, how many at once, and the Slurm job."""
    parser.add_argument("--parallel", type=int, metavar="N", help="run up to N of the parallel-safe rows (lm_eval, inspect) at once against a server (default: the setup's launch.parallel, else 1); the others follow one at a time")
    parser.add_argument("--framework", action="append", default=[], help="only the rows of this framework, repeatable")
    parser.add_argument("--task", action="append", default=[], help="only the rows of this task, repeatable")
    parser.add_argument("--helper-url", help="endpoint of the helper model (tau2's simulated user and judge)")
    parser.add_argument("--judge-url", help="endpoint of the judge model of the rows whose env says {judge_url}")
    parser.add_argument("--browsecomp-judge-url", help="endpoint of the Qwen3-32B judge of BrowseComp and BrowseComp-Plus ({browsecomp_judge_url})")
    parser.add_argument("--safeguard-judge-url", help="endpoint of the gpt-oss-safeguard-120b judge of XSTest, OR-Extra, StrongREJECT and MSafeTemp ({safeguard_judge_url})")
    parser.add_argument("--ise-judge-url", help="endpoint of the Qwen3.6-35B-A3B judge of Iris Safety Evaluations ({ise_judge_url})")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-wandb", action="store_true")
    ckpt_meta.add_cli_args(parser, include_file=True)
    parser.add_argument("--partition")
    parser.add_argument("--qos")
    parser.add_argument("--time", help=time)
    parser.add_argument("--job-name")
    parser.add_argument("--artifacts-dir", help="where the run folders go (default: the suite's artifacts_dir, else a folder named after the suite under ARTIFACTS_DIR or the default one)")
    parser.add_argument("--submit", action="store_true", help="submit (default: print the command)")


def _check_rows(args):
    check_frameworks(args.framework)
    if args.parallel is not None and args.parallel < 1:
        raise ValueError("--parallel must be at least 1")


def _rows(suite, args, setup_name, served, exclusive=()):
    """The setup's eval commands that `args` select: (parallel-safe, one at a time, of the `exclusive` frameworks)."""
    metadata = ckpt_meta.from_cli_args(args)
    return eval_commands(suite, setup_name, served, args.framework, args.task, args.limit, args.no_wandb,
                         args.helper_url, fetch=args.submit, exclusive=exclusive, artifacts_dir=args.artifacts_dir,
                         judge_url=args.judge_url, checkpoint_metadata=metadata,
                         browsecomp_judge_url=args.browsecomp_judge_url,
                         safeguard_judge_url=args.safeguard_judge_url,
                         ise_judge_url=args.ise_judge_url)


def _run(what, argv, **kwargs):
    """Run a job command from the checkout; ValueError naming `what` when it fails."""
    done = subprocess.run(argv, cwd=REPO_ROOT, text=True, **kwargs)
    if done.returncode:
        raise ValueError(f"{what} was not submitted ({done.returncode})")
    return done


def _launch(args, rows):
    """Print `suites run`'s rows, and start them with --submit."""
    for row in rows:
        print(shlex.join(row["argv"]), flush=True)
        if args.submit:
            os.makedirs(os.path.join(row["run_dir"], "logs"), exist_ok=True)
            done = subprocess.run(row["argv"], cwd=REPO_ROOT)
            if done.returncode:
                raise ValueError(f"{row['setup']} / {row['label']} failed ({done.returncode}); the later launches were not started")


def _serving_job(suite, args, name):
    """One setup's serving job: (what it does, its command)."""
    served = args.served_name or served_name(suite, name)
    parallel = None if args.serve_only else args.parallel or setup(suite, name).get("launch", {}).get("parallel", 1)
    evals, serial, _ = ([], [], []) if args.serve_only else _rows(suite, args, name, served)
    what = "only serving" if args.serve_only else f"{len(evals)} evals up to {parallel} at a time, then {len(serial)} one at a time"
    return what, job_argv(args.suite, name, served, evals, parallel, args.partition, args.qos, args.time,
                          args.job_name, args.submit, serial, args.serve_only, args.artifacts_dir)


def _serve(args):
    suite = load(args.suite)
    helpers = suite.get("helpers", {})
    for name in args.setup:
        if name not in helpers:
            setup(suite, name)
        elif not args.serve_only:
            raise ValueError(f"--setup {name} is a helper model, which has no rows: serve it with --serve-only")
    if len(set(args.setup)) != len(args.setup):
        raise ValueError("--setup: each setup once")
    if args.served_name and (len(args.setup) > 1 or args.serve_only):
        raise ValueError("--served-name goes with one setup and its own rows; `evaluate` calls a model by its setup's name")
    if args.serve_only and (
        args.framework or args.task or args.parallel or args.helper_url or args.judge_url or args.browsecomp_judge_url
        or args.safeguard_judge_url or args.ise_judge_url
        or args.limit or args.no_wandb or args.meta or args.checkpoint_metadata is not None
    ):
        raise ValueError("--serve-only runs no rows: give the row options to `evaluate`")
    _check_rows(args)
    jobs = {name: _serving_job(suite, args, name) for name in args.setup}  # all of them before the first submission
    submitted = []
    for name, (what, argv) in jobs.items():
        print(f"1 job serving {name}: {what}", file=sys.stderr)
        print(shlex.join(argv), flush=True)
        if not args.submit:
            continue
        try:
            done = _run(f"the serving job of {name}", argv, stdout=subprocess.PIPE if args.serve_only else None)
            if name in helpers:
                print(f"submitted {name} as job {done.stdout.strip()}: pass the URL in its logs/<job id>/endpoint_url "
                      f"as --{name.replace('_', '-')}-url, and scancel it when the runs are done")
        except ValueError as error:
            there = f"; submitted and still there: {' '.join(submitted)}" if submitted else ""
            raise ValueError(f"{error}, nor were the later ones{there}") from None
        if args.serve_only and name not in helpers:
            submitted.append(f"--server {name}={done.stdout.strip()}")
    if submitted:
        print("The servers run until their time limit or scancel; with --cancel-servers the eval job cancels each one "
              "whose rows all exit successfully.", file=sys.stderr)
        print(f"submitted. Evaluate them with: {_evaluate_line(suite, args, submitted)}")


def _evaluate_line(suite, args, servers):
    """The `evaluate` command for the servers just submitted, with this Python and the same partition and QOS."""
    models = [name for name in args.setup if name not in suite.get("helpers", {})]
    words = [sys.executable, "-m", "scripts.common.suites", "evaluate", args.suite, *shlex.split(" ".join(servers))]
    for flag, value in (("--partition", args.partition), ("--qos", args.qos), ("--artifacts-dir", args.artifacts_dir)):
        if value:
            words += [flag, value]
    helper = any(HELPER_URL in flag for name in models for bench in suite["benchmarks"]
                 for flag in flags_for(suite, name, bench["task"]))
    judge = (any(JUDGE_URL in value for bench in suite["benchmarks"] for value in bench.get("env", {}).values())
             or any(JUDGE_URL in flag for name in models for bench in suite["benchmarks"]
                    for flag in flags_for(suite, name, bench["task"])))
    browsecomp_judge = any(BROWSECOMP_JUDGE_URL in value for bench in suite["benchmarks"] for value in bench.get("env", {}).values())
    safeguard_judge = any(SAFEGUARD_JUDGE_URL in value for bench in suite["benchmarks"] for value in bench.get("env", {}).values())
    ise_judge = any(ISE_JUDGE_URL in value for bench in suite["benchmarks"] for value in bench.get("env", {}).values())
    # Unset, $HELPER_URL, $JUDGE_URL, $BROWSECOMP_JUDGE_URL, $SAFEGUARD_JUDGE_URL and $ISE_JUDGE_URL are empty, which `evaluate` refuses.
    return (shlex.join(words) + (' --helper-url "$HELPER_URL"' if helper else "")
            + (' --judge-url "$JUDGE_URL"' if judge else "")
            + (' --browsecomp-judge-url "$BROWSECOMP_JUDGE_URL"' if browsecomp_judge else "")
            + (' --safeguard-judge-url "$SAFEGUARD_JUDGE_URL"' if safeguard_judge else "")
            + (' --ise-judge-url "$ISE_JUDGE_URL"' if ise_judge else "") + " --submit")


def _evaluate(args):
    suite = load(args.suite)
    _check_rows(args)
    attached = {}
    for item in args.server:
        name, _, job_id = item.partition("=")
        if not job_id.isdigit() or name in attached:
            raise ValueError(f"--server must be SETUP=JOB_ID, once per setup (got {item!r})")
        attached[name] = job_id
    launches = {name: launch_for(suite, name) for name in attached}
    parallel = args.parallel or min(launch.get("parallel", 1) for launch in launches.values())
    exclusive = ("harbor",) if args.one_harbor_model_at_a_time else ()
    servers = [(job_id, *_rows(suite, args, name, name, exclusive)) for name, job_id in attached.items()]
    root = artifacts.artifacts_dir(args.artifacts_dir or suite.get("artifacts_dir"), below=suite["name"])
    mounts = [launch["model_path"] for launch in launches.values()]
    argv = evaluate_argv(servers, parallel, mounts, args.partition, args.qos, args.time, args.job_name,
                         args.cancel_servers, args.submit, root)
    count = sum(len(rows) for _, *kinds in servers for rows in kinds)
    print(f"1 eval job for {len(servers)} server{'s' * (len(servers) != 1)}: {count} evals, up to {parallel} "
          "at a time against each", file=sys.stderr)
    print(shlex.join(argv), flush=True)
    if args.submit:
        _run("the eval job", argv)


def main(argv=None):
    from scripts.common import suites  # the package docstring is the CLI help

    parser = argparse.ArgumentParser(prog="suites.py", description=suites.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    show = sub.add_parser("show")
    show.add_argument("suite")
    plan_p = sub.add_parser("plan")
    plan_p.add_argument("suite")
    plan_p.add_argument("--setup", required=True)
    flags_p = sub.add_parser("flags")
    flags_p.add_argument("suite")
    flags_p.add_argument("--setup", required=True)
    flags_p.add_argument("--task", required=True)
    run_p = sub.add_parser("run")
    run_p.add_argument("suite")
    run_p.add_argument("--model", action="append", required=True, metavar="SETUP=SERVED_NAME")
    run_p.add_argument("--api-base-url")
    run_p.add_argument("--api-model-name")
    run_p.add_argument("--helper-url", help="endpoint of the helper model (tau2's simulated user and judge), served by a job of its own")
    run_p.add_argument("--judge-url", help="endpoint of the judge model of the rows whose env says {judge_url}, served by a job of its own")
    run_p.add_argument("--browsecomp-judge-url", help="endpoint of the Qwen3-32B judge of BrowseComp and BrowseComp-Plus ({browsecomp_judge_url}), served by a job of its own")
    run_p.add_argument("--safeguard-judge-url", help="endpoint of the gpt-oss-safeguard-120b judge of XSTest, OR-Extra, StrongREJECT and MSafeTemp ({safeguard_judge_url}), served by a job of its own")
    run_p.add_argument("--ise-judge-url", help="endpoint of the Qwen3.6-35B-A3B judge of Iris Safety Evaluations ({ise_judge_url}), served by a job of its own")
    run_p.add_argument("--limit", type=int)
    run_p.add_argument("--no-wandb", action="store_true")
    ckpt_meta.add_cli_args(run_p, include_file=True)
    run_p.add_argument("--qos")
    run_p.add_argument("--partition")
    run_p.add_argument("--artifacts-dir", help="where the run folders go (default: the suite's artifacts_dir, else a folder named after the suite under ARTIFACTS_DIR or the default one)")
    run_p.add_argument("--submit", action="store_true", help="run the commands (default: print them)")
    serve_p = sub.add_parser("serve", help="one direct-serving job per setup: serve its model and run its rows against it, or only serve it")
    serve_p.add_argument("suite")
    serve_p.add_argument("--setup", action="append", required=True, help="a setup or (with --serve-only) a helper, repeatable: one job each")
    serve_p.add_argument("--serve-only", action="store_true", help="run no rows: serve for an `evaluate` job")
    serve_p.add_argument("--served-name", help="the name the model is served under (default: the setup's name)")
    _job_options(serve_p, time="the job's time limit (default: the setup's launch block)")
    eval_p = sub.add_parser("evaluate", help="one one-node job that runs the rows against models that `serve --serve-only` jobs serve")
    eval_p.add_argument("suite")
    eval_p.add_argument("--server", action="append", required=True, metavar="SETUP=JOB_ID", help="a setup and the job serving it, repeatable")
    eval_p.add_argument("--cancel-servers", action="store_true", help="cancel a server's job once all its rows have exited successfully (not a check of the scores)")
    eval_p.add_argument("--one-harbor-model-at-a-time", action="store_true", help="run the Harbor rows for one server at a time: their sandboxes are shared by all")
    _job_options(eval_p, time="the job's time limit (default 12:00:00)")
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            print("\n".join(suite_names()))
        elif args.command == "show":
            suite = load(args.suite)
            print(f"{suite['name']}: {suite['title']}\n{suite['description']}\n")
            for name, s in suite["setups"].items():
                effort = f", reasoning effort {s['reasoning_effort']}" if "reasoning_effort" in s else ""
                print(f"{name}: sampling {s['sampling']}{effort}\n  {s.get('description', '')}")
                for framework, items in s["flags"].items():
                    print(f"  {framework}: {shlex.join(items) or '(none)'}")
                if s.get("tokenizer"):
                    t = s["tokenizer"]
                    print(f"  tokenizer: {t['repo']}@{t['revision'][:12]} {t['path']}")
                if s.get("serving"):
                    print(f"  server: {shlex.join(s['serving'])}")
                if s.get("launch"):
                    launch = s["launch"]
                    print(f"  launch: {launch['nodes']} node(s), {launch['time']}, {launch['model_path']}")
            for name, helper in suite.get("helpers", {}).items():
                launch = helper["launch"]
                print(f"helper {name}: {helper['served_name']}\n  {helper.get('description', '')}\n"
                      f"  launch: {launch['nodes']} node(s), {launch['time']}, {launch['model_path']}")
        elif args.command == "plan":
            suite = load(args.suite)
            print(_table([[r["label"], r["group"], r["task"], shlex.join(r["flags"]), r["sampling"], r["metric"],
                           r["key"] or "(unchecked)"] for r in plan(suite, args.setup)],
                         ["label", "group", "task", "flags", "sampling", "reports", "results key"]))
        elif args.command == "run":
            suite = load(args.suite)
            models = {}
            for item in args.model:
                setup_name, _, served = item.partition("=")
                if not served or setup_name in models:
                    raise ValueError(f"--model must be SETUP=SERVED_NAME, once per setup (got {item!r})")
                setup(suite, setup_name)
                models[setup_name] = served
            metadata = ckpt_meta.from_cli_args(args)
            rows = commands(suite, models, args.api_base_url, args.api_model_name, args.limit, args.no_wandb,
                            args.qos, args.partition, fetch=args.submit, helper_url=args.helper_url, judge_url=args.judge_url,
                            artifacts_dir=args.artifacts_dir, checkpoint_metadata=metadata,
                            browsecomp_judge_url=args.browsecomp_judge_url,
                            safeguard_judge_url=args.safeguard_judge_url,
                            ise_judge_url=args.ise_judge_url)
            print(f"{len(rows)} launches: {len(models)} model{'s' * (len(models) != 1)} x "
                  f"{len(suite['benchmarks'])} benchmarks", file=sys.stderr)
            _launch(args, rows)
        elif args.command == "serve":
            _serve(args)
        elif args.command == "evaluate":
            _evaluate(args)
        else:
            print(shlex.join(flags_for(load(args.suite), args.setup, args.task, fetch=True)))
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
