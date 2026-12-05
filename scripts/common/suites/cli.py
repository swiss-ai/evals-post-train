"""`python -m scripts.common.suites`: list, show, plan, flags, run, serve and evaluate."""

import argparse
import os
import shlex
import subprocess
import sys

from scripts.common.suites.flags import flags_for, sampling_for
from scripts.common.suites.runners import commands
from scripts.common.suites.serve import check_frameworks, eval_commands, evaluate_argv, job_argv
from scripts.common.suites.schema import REPO_ROOT, launch_for, load, setup, suite_names


def plan(suite, setup_name):
    """One row per benchmark: what a run under this setup is and what it reports."""
    return [{"label": b["label"], "group": b.get("group", ""), "task": b["task"], "framework": b["framework"],
             "flags": flags_for(suite, setup_name, b["task"]),
             "sampling": sampling_for(suite, setup_name, b["task"]), "metric": b["metric"]["label"],
             "key": b["metric"]["key"]} for b in suite["benchmarks"]]


def _table(rows, headers):
    widths = [max(len(str(r[i])) for r in [headers] + rows) for i in range(len(headers))]
    return "\n".join("  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip() for r in [headers] + rows)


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
    run_p.add_argument("--limit", type=int)
    run_p.add_argument("--no-wandb", action="store_true")
    run_p.add_argument("--qos")
    run_p.add_argument("--partition")
    run_p.add_argument("--submit", action="store_true", help="run the commands (default: print them)")
    serve_p = sub.add_parser("serve", help="one direct-serving job per setup: serve its model and run its rows against it, or only serve it")
    serve_p.add_argument("suite")
    serve_p.add_argument("--setup", action="append", required=True, help="repeatable: one job each")
    serve_p.add_argument("--serve-only", action="store_true", help="run no rows: serve for an `evaluate` job")
    serve_p.add_argument("--served-name", help="the name the model is served under (default: the setup's name)")
    serve_p.add_argument("--parallel", type=int, metavar="N", help="run up to N of the parallel-safe rows (lm_eval, inspect) at once (default: the setup's launch.parallel, else 1); the others follow one at a time")
    serve_p.add_argument("--framework", action="append", default=[], help="only the rows of this framework, repeatable")
    serve_p.add_argument("--task", action="append", default=[], help="only the rows of this task, repeatable")
    serve_p.add_argument("--helper-url", help="endpoint of the helper model (tau2's simulated user and judge)")
    serve_p.add_argument("--limit", type=int)
    serve_p.add_argument("--no-wandb", action="store_true")
    serve_p.add_argument("--partition")
    serve_p.add_argument("--qos")
    serve_p.add_argument("--time", help="the job's time limit (default: the setup's launch block)")
    serve_p.add_argument("--job-name")
    serve_p.add_argument("--submit", action="store_true", help="submit the job (default: print the command)")
    eval_p = sub.add_parser("evaluate", help="one one-node job that runs the rows against models that `serve --serve-only` jobs serve")
    eval_p.add_argument("suite")
    eval_p.add_argument("--server", action="append", required=True, metavar="SETUP=JOB_ID", help="a setup and the job serving it, repeatable")
    eval_p.add_argument("--parallel", type=int, metavar="N", help="run up to N of the parallel-safe rows (lm_eval, inspect) at once against each server (default: the setups' launch.parallel, else 1)")
    eval_p.add_argument("--framework", action="append", default=[], help="only the rows of this framework, repeatable")
    eval_p.add_argument("--task", action="append", default=[], help="only the rows of this task, repeatable")
    eval_p.add_argument("--helper-url", help="endpoint of the helper model (tau2's simulated user and judge)")
    eval_p.add_argument("--limit", type=int)
    eval_p.add_argument("--no-wandb", action="store_true")
    eval_p.add_argument("--partition")
    eval_p.add_argument("--qos")
    eval_p.add_argument("--time", help="the job's time limit (default 12:00:00)")
    eval_p.add_argument("--job-name")
    eval_p.add_argument("--cancel-servers", action="store_true", help="cancel a server's job once all its rows have succeeded")
    eval_p.add_argument("--submit", action="store_true", help="submit the job (default: print the command)")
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
            rows = commands(suite, models, args.api_base_url, args.api_model_name, args.limit, args.no_wandb,
                            args.qos, args.partition, fetch=args.submit, helper_url=args.helper_url)
            print(f"{len(rows)} launches: {len(models)} model{'s' * (len(models) != 1)} x "
                  f"{len(suite['benchmarks'])} benchmarks", file=sys.stderr)
            if args.submit and suite.get("results_dir"):
                os.makedirs(os.path.join(suite["results_dir"], "slurm"), exist_ok=True)
            for row in rows:
                print(shlex.join(row["argv"]))
                if args.submit:
                    done = subprocess.run(row["argv"], cwd=REPO_ROOT)
                    if done.returncode:
                        raise ValueError(f"{row['setup']} / {row['label']} failed ({done.returncode}); the later launches were not started")
        elif args.command == "serve":
            suite = load(args.suite)
            for name in args.setup:
                setup(suite, name)
            if len(set(args.setup)) != len(args.setup):
                raise ValueError("--setup: each setup once")
            if args.served_name and (len(args.setup) > 1 or args.serve_only):
                raise ValueError("--served-name goes with one setup and its own rows; `evaluate` calls a model by its setup's name")
            if args.serve_only and (args.framework or args.task or args.parallel or args.helper_url or args.limit or args.no_wandb):
                raise ValueError("--serve-only runs no rows: give the row options to `evaluate`")
            check_frameworks(args.framework)
            if args.parallel is not None and args.parallel < 1:
                raise ValueError("--parallel must be at least 1")
            jobs = []
            for name in args.setup:
                served = args.served_name or name
                parallel = args.parallel or setup(suite, name).get("launch", {}).get("parallel", 1)
                evals, serial = ([], []) if args.serve_only else eval_commands(
                    suite, name, served, args.framework, args.task, args.limit, args.no_wandb, args.helper_url, fetch=args.submit)
                job = job_argv(args.suite, name, served, evals, parallel, args.partition, args.qos, args.time,
                               args.job_name, args.submit, serial, args.serve_only)
                what = "only serving" if args.serve_only else f"{len(evals)} evals up to {parallel} at a time, then {len(serial)} one at a time"
                jobs.append((name, job, what))
            ids = []
            for name, job, what in jobs:
                print(f"1 job serving {name}: {what}", file=sys.stderr)
                print(shlex.join(job), flush=True)
                if args.submit:
                    done = subprocess.run(job, cwd=REPO_ROOT, stdout=subprocess.PIPE if args.serve_only else None, text=True)
                    if done.returncode:
                        running = f"; submitted and still there: {' '.join(ids)}" if ids else ""
                        raise ValueError(f"the serving job of {name} was not submitted ({done.returncode}); the later ones were not either{running}")
                    if args.serve_only:
                        ids.append(f"--server {name}={done.stdout.strip()}")
            if ids:
                print(f"submitted. Evaluate them with: python -m scripts.common.suites evaluate {args.suite} {' '.join(ids)} --submit")
        elif args.command == "evaluate":
            suite = load(args.suite)
            check_frameworks(args.framework)
            if args.parallel is not None and args.parallel < 1:
                raise ValueError("--parallel must be at least 1")
            attached = {}
            for item in args.server:
                name, _, job_id = item.partition("=")
                if not job_id.isdigit() or name in attached:
                    raise ValueError(f"--server must be SETUP=JOB_ID, once per setup (got {item!r})")
                setup(suite, name)
                attached[name] = job_id
            launches = {name: launch_for(suite, name) for name in attached}
            parallel = args.parallel or min(launch.get("parallel", 1) for launch in launches.values())
            servers, count = [], 0
            for name, job_id in attached.items():
                evals, serial = eval_commands(suite, name, name, args.framework, args.task, args.limit, args.no_wandb,
                                              args.helper_url, fetch=args.submit)
                servers.append((job_id, evals, serial))
                count += len(evals) + len(serial)
            results_dir = suite.get("results_dir")
            mounts = [launch["model_path"] for launch in launches.values()] + ([results_dir] if results_dir else [])
            job = evaluate_argv(servers, parallel, mounts, args.partition, args.qos, args.time, args.job_name,
                                args.cancel_servers, args.submit)
            print(f"1 eval job for {len(attached)} server{'s' * (len(attached) != 1)}: {count} evals, up to {parallel} "
                  "at a time against each", file=sys.stderr)
            print(shlex.join(job), flush=True)
            if args.submit:
                if results_dir:
                    os.makedirs(results_dir, exist_ok=True)  # a mount whose source is missing fails the job at start
                done = subprocess.run(job, cwd=REPO_ROOT)
                if done.returncode:
                    raise ValueError(f"the eval job was not submitted ({done.returncode})")
        else:
            print(shlex.join(flags_for(load(args.suite), args.setup, args.task, fetch=True)))
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
