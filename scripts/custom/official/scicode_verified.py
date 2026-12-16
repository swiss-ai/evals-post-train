"""SciCode-Verified in AMD's setup (the default SciCode protocol of the STEM suite): EvalScope's scicode_verified
adapter at the commit AMD's Mistral-Large-4 results name (modelscope/evalscope PR #1978, 701e8ea; installed from
requirements/scicode-verified-official.lock), run with AMD's task settings
(huggingface.co/amd/Mistral-Large-4-1T-A52B-Quark-MXFP4, EVALUATION.md):

  dataset   shhu2001/SciCode-Verified @ eea11a866be6860725258702b39ef8651ed26abd (64 problems, 287 graded steps)
  args      provide_background=true, prompt_mode=official, grading_envs=or (a step passes if its tests pass under
            Python 3.11 / numpy 1.26.4 / scipy 1.13.1 or Python 3.12 / numpy 2.4.2 / scipy 1.17.1; 1800 s each)
  run       --repeats 4, max_tokens 65536 per step, timeout 5400 s, stream; pass@1 averaged over the repeats, main
            problem (every graded step passes) and subproblem rates
  sampling  the model's own defaults (AMD used the evaluated checkpoint's: temperature 1.0, top_p 0.95, effort medium
            for Mistral): here --request-json, the setup's sampling profile and reasoning effort

What differs from AMD's run, and only this: EvalScope runs the grading script (the adapter's own OR wrapper, unchanged)
in a Docker image it builds; Clariden has no Docker, so the same script runs in bubblewrap on a minimal root (no
network, environment cleared, nothing of the job visible) with the two grading environments mounted where the image
has them (/opt/env2024, /opt/env2025: requirements/scicode-verified-grading-202{4,5}.lock, the image's packages) and the
adapter's own build context (process_data.py, test_util.py, the cleaned test_data.h5) at /workspace.

  python -m scripts.custom.official.scicode_verified --model M --api-base-url U --out-dir D --env2024 PY --env2025 PY
         [--repeats 4] [--limit N | --problem-ids 5,12] [--request-json '{...}'] [--concurrency 128]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import signal
import subprocess
import threading
import sys
import tempfile
from pathlib import Path

DATASET_REVISION = "eea11a866be6860725258702b39ef8651ed26abd"
AMD_GENERATION = {"max_tokens": 65536, "timeout": 5400, "stream": True}
SYSTEM_RO = ("/usr", "/bin", "/lib", "/lib64", "/sbin", "/etc")
WORKSPACE_FILES = ("process_data.py", "test_util.py", "test_data.h5")


def bwrap_command(env2024: str, env2025: str, workspace_src: Path, run_dir: Path) -> list:
    """bubblewrap around /opt/env2025/bin/python (the image's base interpreter for the wrapper script)."""
    staged = os.environ.get("OFFICIAL_BWRAP_DIR", "")   # the host copy scripts/custom/official/stage_bwrap.sh stages
    if shutil.which("bwrap"):
        prefix = [shutil.which("bwrap")]
    elif staged and os.access(os.path.join(staged, "bin", "bwrap"), os.X_OK):
        prefix = ["env", f"LD_LIBRARY_PATH={staged}/lib", os.path.join(staged, "bin", "bwrap")]
    else:
        raise SystemExit("no bwrap (PATH or OFFICIAL_BWRAP_DIR; scripts/custom/official/stage_bwrap.sh): refusing to "
                         "run the model's code unsandboxed")
    args = [*prefix, "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--unshare-net", "--unshare-pid",
            "--unshare-ipc", "--die-with-parent", "--new-session", "--clearenv"]
    seen = set()

    def ro(path: str, target: str = None):
        if not os.path.exists(path):
            return
        real = os.path.realpath(path)
        for src, dst in ((real, real), (real, target or path)):
            if (src, dst) not in seen:
                seen.add((src, dst))
                args.extend(["--ro-bind", src, dst])

    for d in SYSTEM_RO:
        ro(d)
    for label, py in (("2024", env2024), ("2025", env2025)):
        venv = os.path.dirname(os.path.dirname(os.path.abspath(py)))
        ro(venv, f"/opt/env{label}")
        base = subprocess.run([py, "-I", "-c", "import sys; print(sys.base_prefix)"], capture_output=True, text=True,
                              check=True).stdout.strip()
        ro(base)   # the interpreter the venv links to
        exe = os.path.join(venv, "bin", "python")
        for _ in range(8):   # every link on the way (uv names its Pythons through alias folders)
            if not os.path.islink(exe):
                break
            t = os.readlink(exe)
            t = t if os.path.isabs(t) else os.path.join(os.path.dirname(exe), t)
            ro(os.path.dirname(os.path.dirname(t)))
            exe = t
    args += ["--bind", str(run_dir), "/workspace"]
    for name in WORKSPACE_FILES:
        args += ["--ro-bind", str(workspace_src / name), f"/workspace/{name}"]
    args += ["--chdir", "/workspace", "--setenv", "PATH", "/opt/env2025/bin:/usr/bin:/bin", "--setenv", "HOME", "/tmp",
             "--setenv", "TMPDIR", "/tmp", "--setenv", "MPLCONFIGDIR", "/tmp", "--setenv", "LANG", "C.UTF-8",
             "--setenv", "PYTHONPATH", "/workspace"]
    return args


def install_local_backend(env2024: str, env2025: str, max_running: int = 0):
    """EvalScope's code execution (CodeExecutionSandboxMixin, the documented plug-in point for non-ms_enclave
    backends) runs each python_executor call in bubblewrap instead of a Docker pool."""
    import threading
    from evalscope.api.mixin import code_execution_sandbox_mixin as mixin

    # steps of a problem are graded in parallel (scicode_verified_phases): at most this many sandboxes at once here
    RUNNING = threading.BoundedSemaphore(max_running or max(1, (os.cpu_count() or 8) // 2))

    class BwrapBackend(mixin.CodeExecutionBackend):
        def __init__(self, adapter):
            self.adapter = adapter

        def start(self):
            pass

        def is_ready(self):
            return True

        def stop(self):
            pass

        def execute(self, code, timeout, language):
            from scripts.custom.official.scicode_verified_osb import GradingAborted, wrapper_verdict_ok
            if language.lower() != "python" or not isinstance(code, str):
                raise GradingAborted(f"bwrap backend: only python code, got {language}")
            workspace = Path(self.adapter.docker_path)
            # Anything but the wrapper's own verdict is the sandbox's failure, never the step's: the adapter would
            # score an error result or an exception 0.0. The outer timeout is past the wrapper's own per-environment
            # limits (it reports those itself), so reaching it means the sandbox, not the model's code, is stuck.
            try:
                with RUNNING, tempfile.TemporaryDirectory(prefix="scv-") as tmp:
                    run_dir = Path(tmp)
                    (run_dir / "_scv_step.py").write_text(code)
                    cmd = bwrap_command(env2024, env2025, workspace, run_dir) + ["/opt/env2025/bin/python", "/workspace/_scv_step.py"]
                    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 10)
            except subprocess.TimeoutExpired:
                raise GradingAborted(f"the local sandbox did not finish within {timeout + 10} s (the wrapper's own "
                                     "limits are shorter): not a verdict") from None
            except Exception as exc:   # the sandbox could not be started (bwrap missing, no space, ...)
                raise GradingAborted(f"the local sandbox could not run the step: {exc!r}") from None
            if not wrapper_verdict_ok(code, p.returncode, p.stdout):   # killed, out of memory, ...: not a verdict
                raise GradingAborted(f"no complete verdict from the grading wrapper (exit {p.returncode}): "
                                     f"{(p.stdout + p.stderr)[-300:]!r}")
            return {"status": "success" if p.returncode == 0 else "error", "output": p.stdout, "error": p.stderr}

    def _get_backend(self):
        if not getattr(self, "_bwrap_backend", None):
            self._bwrap_backend = BwrapBackend(self)
        return self._bwrap_backend

    mixin.CodeExecutionSandboxMixin._get_backend = _get_backend
    mixin.CodeExecutionSandboxMixin.ensure_sandbox_ready = lambda self: True


def sandbox_selftest(env2024: str, env2025: str) -> None:
    """Before any model call: both environments run in the sandbox with their pinned versions, and neither the network
    nor this checkout is visible from inside."""
    probe = ("import json, os, socket, subprocess\n"
             "out = {}\n"
             "for label, py in (('2024', '/opt/env2024/bin/python'), ('2025', '/opt/env2025/bin/python')):\n"
             "    out[label] = subprocess.run([py, '-c', 'import platform, numpy, scipy, h5py, sympy, matplotlib; "
             "print(platform.python_version_tuple()[0] + \".\" + platform.python_version_tuple()[1], numpy.__version__, "
             "scipy.__version__)'], capture_output=True, text=True).stdout.strip()\n"
             f"out['checkout_visible'] = os.path.exists({os.getcwd()!r})\n"
             "try:\n    socket.create_connection(('1.1.1.1', 53), timeout=3); out['network'] = True\n"
             "except OSError:\n    out['network'] = False\n"
             "print(json.dumps(out))\n")
    with tempfile.TemporaryDirectory(prefix="scv-probe-") as tmp:
        ws = Path(tmp, "ws"); ws.mkdir()
        for name in WORKSPACE_FILES:
            (ws / name).write_text("")
        run = Path(tmp, "run"); run.mkdir()
        (run / "probe.py").write_text(probe)
        p = subprocess.run(bwrap_command(env2024, env2025, ws, run) + ["/opt/env2025/bin/python", "/workspace/probe.py"],
                           capture_output=True, text=True, timeout=900)   # cold imports on a busy shared filesystem
    if p.returncode:
        raise SystemExit(f"SciCode-Verified sandbox does not run: {p.stderr[-2000:]}")
    got = json.loads(p.stdout.strip().splitlines()[-1])
    want = {"2024": "3.11 1.26.4 1.13.1", "2025": "3.12 2.4.2 1.17.1"}   # the adapter's image: python:3.11 / 3.12
    if got["2024"] != want["2024"] or got["2025"] != want["2025"] or got["checkout_visible"] or got["network"]:
        raise SystemExit(f"SciCode-Verified sandbox self-test failed: {got} (want python numpy scipy {want}, no checkout, no network)")
    print(f"sandbox self-test: env2024 python/numpy/scipy {got['2024']}, env2025 {got['2025']}, no network, checkout invisible",
          flush=True)


def grading_identity(a) -> dict:
    """What grades the steps: OpenSandbox and the image digest, or bubblewrap and the two environments' locks."""
    if a.sandbox == "opensandbox":
        from scripts.custom.official.scicode_verified_osb import pinned_image
        return {"sandbox": "opensandbox", "image": pinned_image()}
    import hashlib
    root = Path(__file__).resolve().parents[3] / "requirements"
    return {"sandbox": "bwrap", **{f"env{y}_lock_sha256": hashlib.sha256((root / f"scicode-verified-grading-{y}.lock")
                                                                          .read_bytes()).hexdigest() for y in (2024, 2025)}}


FULL_SPLIT_STEPS = 287   # graded steps of SciCode-Verified's 64 test problems


def summarize(review_files: list, repeats: int) -> dict:
    """pass@1 averaged over the repeats, as AMD reports: per repeat, the share of problems whose every graded step
    passed and the share of graded steps that passed; then the mean (and range) over the repeats."""
    per = {}
    for f in review_files:
        for line in open(f):
            sample = json.loads(line).get("sample_score") or {}
            value = (sample.get("score") or {}).get("value") or {}
            if "main_problem" not in value:
                continue
            problem = str((sample.get("sample_metadata") or {}).get("problem_id", sample.get("group_id")))
            repeat = int(sample.get("generation_index") or 0)   # EvalScope's index of the repeat
            per.setdefault(repeat, {})[problem] = value
    rows = []
    for rep, samples in sorted(per.items()):
        steps = [v for value in samples.values() for k, v in value.items() if k != "main_problem"]
        rows.append({"repeat": rep, "problems": len(samples), "steps": len(steps),
                     "main_problem_pass_rate": sum(v["main_problem"] for v in samples.values()) / len(samples),
                     "subproblem_pass_rate": sum(steps) / len(steps) if steps else None})
    mean = lambda k: sum(r[k] for r in rows) / len(rows) if rows else None
    # the graded (problem, step) ids of each repeat: a repeat missing a verdict would shrink its denominator unnoticed
    ids = [frozenset((p, k) for p, value in samples.items() for k in value if k != "main_problem")
           for _, samples in sorted(per.items())]
    return {"per_repeat": rows, "repeats_found": len(rows), "repeats_expected": repeats,
            "step_ids_identical_across_repeats": len(set(ids)) <= 1,
            "main_problem_pass_rate": mean("main_problem_pass_rate"),
            "subproblem_pass_rate": mean("subproblem_pass_rate"),
            "main_problem_range": [min(r["main_problem_pass_rate"] for r in rows), max(r["main_problem_pass_rate"] for r in rows)] if rows else None,
            "subproblem_range": [min(r["subproblem_pass_rate"] for r in rows), max(r["subproblem_pass_rate"] for r in rows)] if rows else None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-base-url", required=True)
    ap.add_argument("--api-key", default=os.environ.get("TARGET_API_KEY", "local"))
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--sandbox", choices=("bwrap", "opensandbox"), default="bwrap",
                    help="bwrap: the two locked venvs in bubblewrap here; opensandbox: the adapter's own image on "
                         "OpenSandbox (scripts/custom/official/scicode_verified_osb.py)")
    ap.add_argument("--pods", type=int, default=64, help="--sandbox opensandbox: pods grading at once")
    ap.add_argument("--env2024", help="--sandbox bwrap: python of requirements/scicode-verified-grading-2024.lock")
    ap.add_argument("--env2025", help="--sandbox bwrap: python of requirements/scicode-verified-grading-2025.lock")
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--problem-ids", default="", help="comma-separated problem ids (the adapter's problem_ids)")
    ap.add_argument("--concurrency", type=int, default=128, help="AMD's --eval-batch-size")
    ap.add_argument("--request-json", default="{}", help="sampling and thinking settings of the model under test")
    ap.add_argument("--phase", choices=("all", "handoff", "generate", "grade"), default="all",
                    help="all: generate and grade; handoff (OpenSandbox): generate and grade on the fly, and when "
                         "every prediction is saved stop, leaving the problems still being graded to --phase grade "
                         "(summary.json says graded false); generate: predictions only (graded false); grade: the "
                         "saved predictions of --out-dir only (no model call)")
    ap.add_argument("--handoff-grace", type=float, default=float(os.environ.get("OFFICIAL_SCV_HANDOFF_GRACE", 120)),
                    help="--phase handoff: seconds the grading may still finish in after the last prediction")
    ap.add_argument("--serial-steps", action="store_true",
                    help="grade a problem's steps one after another, as the adapter does (default: in parallel)")
    a = ap.parse_args(argv)
    from scripts.custom.official import scicode_verified_phases as phases

    run_args = a.out_dir / "scv_run.json"   # what the generate phase ran with: the grade phase must match it
    keys = ("model", "api_base_url", "repeats", "limit", "problem_ids", "request_json", "concurrency")
    if a.phase == "grade":
        if not run_args.exists():
            ap.error(f"--phase grade: {run_args} is missing (run --phase generate into this --out-dir first)")
        for k, v in json.loads(run_args.read_text()).items():   # EvalScope reuses the cache only with the same settings
            setattr(a, k, v)
    else:
        if a.phase == "handoff":
            if a.sandbox != "opensandbox":
                ap.error("--phase handoff needs --sandbox opensandbox")
            # one EvalScope slot per problem-repeat: a slot holds its problem from generation through grading, so
            # with fewer slots a slow grading would hold back generation. Concurrency only, no result changes;
            # the operator's limit (OFFICIAL_CONCURRENCY) stays the limit on concurrent model calls.
            n_items = (a.limit or (len(a.problem_ids.split(",")) if a.problem_ids else 64)) * a.repeats
            a.model_calls = a.concurrency
            a.concurrency = max(a.concurrency, n_items)
        if run_args.exists():   # resuming: the run's settings are EvalScope's cache key, so they must not change
            saved = json.loads(run_args.read_text())
            differ = {k: (saved.get(k), getattr(a, k)) for k in keys if saved.get(k) != getattr(a, k)}
            if differ:   # the file stays as it is: refused before anything ran
                ap.error(f"{run_args} holds the settings this run was generated with; these differ "
                         f"(saved, given): {differ}. Resume with the same settings, or start a fresh --out-dir.")
        else:
            a.out_dir.mkdir(parents=True, exist_ok=True)
            tmp_args = run_args.with_suffix(".json.tmp")
            tmp_args.write_text(json.dumps({k: getattr(a, k) for k in keys}, indent=1))
            tmp_args.replace(run_args)

    def stop(signum, frame):   # scancel / kill: leave through `finally` / the pool's own clean-up, deleting its pods
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)

    grading = None
    if a.phase != "generate":   # what grades this run: recorded with its first review, never changed afterwards
        grading = grading_identity(a)
        record = a.out_dir / "scv_grading.json"
        work_dir = a.out_dir / "evalscope"
        if record.exists() and phases.reviews(work_dir) and json.loads(record.read_text()) != grading:
            raise SystemExit(f"{record} says this run's saved reviews were graded with {record.read_text()}, not with "
                             f"{json.dumps(grading)}: grade it with the same backend, or start a fresh --out-dir")
        record.write_text(json.dumps(grading, indent=1))

    pool = None
    if a.phase == "generate":   # no grading here: nothing may run model code
        from evalscope.api.mixin import code_execution_sandbox_mixin as mixin
        mixin.CodeExecutionSandboxMixin.ensure_sandbox_ready = lambda self: True
        phases.install_generate_only()
    elif a.sandbox == "opensandbox":
        from scripts.custom.official.scicode_verified_osb import install_opensandbox_backend
        pool = install_opensandbox_backend(a.pods)
    else:
        if not (a.env2024 and a.env2025):
            ap.error("--sandbox bwrap needs --env2024 and --env2025")
        sandbox_selftest(a.env2024, a.env2025)
        install_local_backend(a.env2024, a.env2025)
    if a.phase == "grade":
        phases.install_grade_only()
    if a.phase != "generate" and not a.serial_steps:
        # as many steps at once as there are graders: the pods, or the local sandbox's cap (install_local_backend)
        phases.install_parallel_steps(a.pods if a.sandbox == "opensandbox" else max(1, (os.cpu_count() or 8) // 2))
    from evalscope import run_task
    from evalscope.config import TaskConfig

    request = json.loads(a.request_json)
    request.pop("max_tokens", None)   # AMD's 65536 per step
    generation = {**AMD_GENERATION, **request}
    extra = {"provide_background": True, "prompt_mode": "official", "grading_envs": "or"}
    if a.problem_ids:
        extra["problem_ids"] = a.problem_ids.split(",")
    work = a.out_dir / "evalscope"
    work.mkdir(parents=True, exist_ok=True)
    cfg = TaskConfig(
        model=a.model, eval_type="openai_api", api_url=a.api_base_url, api_key=a.api_key,
        datasets=["scicode_verified"],
        dataset_args={"scicode_verified": {"hf_dataset_revision": DATASET_REVISION, "extra_params": extra}},
        generation_config=generation, repeats=a.repeats, eval_batch_size=a.concurrency, limit=a.limit,
        sandbox={"enabled": True, "engine": "docker", "default_config": {"network_enabled": False}},
        # a stopped run resumes from the predictions and reviews it saved (EvalScope's cache); a fresh one has none
        work_dir=str(work), no_timestamp=True, use_cache=str(work) if (work / "predictions").is_dir() else None,
    )
    print(f"SciCode-Verified (AMD setup): generation {json.dumps(generation)}, args {json.dumps(extra)}, "
          f"repeats {a.repeats}, dataset revision {DATASET_REVISION[:8]}", flush=True)
    expected_problems = a.limit or (len(extra["problem_ids"]) if "problem_ids" in extra else 64)
    if a.phase == "grade" and phases.predictions(work) != expected_problems * a.repeats:
        raise SystemExit(f"--phase grade: {phases.predictions(work)} of {expected_problems * a.repeats} predictions saved; "
                         "finish --phase generate first")
    from scripts.custom.official.scicode_verified_osb import GradingAborted
    target, ended, handed_off = expected_problems * a.repeats, threading.Event(), threading.Event()

    def hand_off():
        """--phase handoff: once every prediction is saved (and a grace period has passed), close the pod pool: the
        gradings still running end with GradingAborted, which saves nothing for their problems."""
        while not ended.wait(15):
            if phases.predictions(work) >= target:
                if ended.wait(a.handoff_grace):
                    return
                handed_off.set()
                print(f"handoff: all {target} predictions saved; the problems still being graded go to the grade "
                      "phase", flush=True)
                pool.close()
                return
    if a.phase == "handoff":
        phases.install_model_call_limit(a.model_calls)
        threading.Thread(target=hand_off, daemon=True, name="scv-handoff").start()
    if a.phase != "generate":
        phases.install_keep_completed_reviews()
    try:
        run_task(cfg)
    except GradingAborted as exc:
        if not handed_off.is_set():
            print(f"SciCode-Verified grading stopped: {exc} (resume with --phase grade on this --out-dir)", flush=True)
            return 1
        n, graded = phases.predictions(work), phases.reviews(work)   # reviews: published by install_keep_completed_reviews
        summary = {"benchmark": "scicode_verified", "phase": "handoff", "graded": False, "predictions": n,
                   "reviews_saved": graded, "expected": target, "complete": n == target}
        (a.out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
        print("OFFICIAL_SCICODE_VERIFIED " + json.dumps(summary), flush=True)
        return 0 if summary["complete"] else 1
    except phases.GenerationDone:
        n = phases.predictions(work)
        summary = {"benchmark": "scicode_verified", "phase": "generate", "graded": False, "predictions": n,
                   "expected": expected_problems * a.repeats, "complete": n == expected_problems * a.repeats}
        (a.out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
        print("OFFICIAL_SCICODE_VERIFIED " + json.dumps(summary), flush=True)
        return 0 if summary["complete"] else 1
    finally:
        ended.set()
        if pool is not None:   # explicitly: at interpreter exit the OpenSandbox client can no longer send requests
            pool.close()
    reviews = sorted(glob.glob(str(work / "reviews" / "*" / "*.jsonl")))
    sampling = ", ".join(f"{k} {request[k]}" for k in ("temperature", "top_p", "top_k", "reasoning_effort") if k in request)
    summary = {"benchmark": "scicode_verified", "protocol": "AMD task and grading (EvalScope PR #1978 701e8ea, SciCode-Verified "
               f"{DATASET_REVISION[:8]}, with background, official prompts, grading_envs=or, {a.repeats} repeats), "
               f"sampling of the model under test ({sampling or 'server defaults'}; AMD: temperature 1.0, top_p 0.95, "
               "reasoning_effort medium)",
               "phase": a.phase, "graded": True, "grading_sandbox": grading["sandbox"], "grading": grading,
               "steps_in_parallel": not a.serial_steps, "generation": generation, "extra_params": extra, "limit": a.limit,
               **summarize(reviews, a.repeats)}
    full = not a.limit and "problem_ids" not in extra
    summary["complete"] = (summary["repeats_found"] == a.repeats
                           and all(r["problems"] == expected_problems for r in summary["per_repeat"])
                           and summary["step_ids_identical_across_repeats"]
                           # the full test split grades 287 steps per repeat (1,148 verdicts over AMD's 4 repeats)
                           and (not full or all(r["steps"] == FULL_SPLIT_STEPS for r in summary["per_repeat"])))
    (a.out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print("OFFICIAL_SCICODE_VERIFIED " + json.dumps(summary), flush=True)
    return 0 if summary["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
