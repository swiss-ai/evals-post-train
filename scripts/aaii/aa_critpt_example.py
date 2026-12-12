"""CritPt's public example challenge, graded locally: `inspect eval scripts/aaii/aa_critpt_example.py`.

The 70 test challenges of scripts/aaii/aa_critpt.py have private answers (grading only through Artificial Analysis's
API). The reference repository (github.com/CritPt-Benchmark/CritPt, pinned below) also ships one worked example with
its answer: `data/example_challenges/json/quantum_error_correction_main.json` (the [[4,2,2]] error-detection
challenge; answer: the post-selected logical fidelity, a rational function of the gate error rate p). This task runs
it through the SAME pipeline as aa_critpt.py -- its system prompt, its two-step solver (solve, then fill the code
template; critpt_two_step_solver, imported) -- and grades the filled template here, so prompt formatting, code
extraction and grading can be checked end to end without an API key:

- the last ```python block of the parse-step reply is the generated code (as the reference client extracts it)
- it runs alone in a process of its own (`sys.executable`, timeout `timeout` s), inside bubblewrap (read-only
  filesystem, no network; without a working bwrap the check refuses to run unless CRITPT_EXAMPLE_ALLOW_UNSANDBOXED=1),
  and returns only `answer(p)` as text, p a SymPy symbol; that text is parsed here only if it is plain arithmetic in p
- the reference is evaluated here, never in that process, and the two are compared: correct when
  sympy.simplify(answer - reference) == 0, or when they agree to a relative 1e-9 at 7 points of p in (0, 0.3)
  (CritPt's own grader checks symbolic answers by SymPy equivalence; the numeric check catches equivalent forms
  simplify misses); an answer with nan or an infinity anywhere, or a non-finite value at a point, is wrong

One sample; repeat it with `-- --epochs n` (the stem_sft suite: 5, like CritPt). Importing aa_critpt.py also
registers its grading-server hook, which writes this run's one-sample batch to a local JSON file and posts nothing
(only complete 70-challenge batches are posted).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Scorer, Target, accuracy, scorer, stderr
from inspect_ai.solver import TaskState

try:   # as a package (tests, the repo root on sys.path)
    from scripts.aaii.aa_critpt import critpt_two_step_solver
except ModuleNotFoundError:   # `inspect eval scripts/aaii/aa_critpt_example.py` puts only this file's folder in reach
    import importlib.util

    _spec = importlib.util.spec_from_file_location("aa_critpt", Path(__file__).with_name("aa_critpt.py"))
    _aa_critpt = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_aa_critpt)
    critpt_two_step_solver = _aa_critpt.critpt_two_step_solver

REPO_COMMIT = "c998cd7658795ceaea7230ad0928a2061cc583e3"
EXAMPLE_PATH = "data/example_challenges/json/quantum_error_correction_main.json"
EXAMPLE_URL = f"https://raw.githubusercontent.com/CritPt-Benchmark/CritPt/{REPO_COMMIT}/{EXAMPLE_PATH}"
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "critpt" / REPO_COMMIT / Path(EXAMPLE_PATH).name

# Runs in its own process, alone: exec the generated code and print its answer(p) as text. The process sees no
# reference and decides nothing; it runs inside bubblewrap (read-only filesystem, no network) when bwrap works here.
_RUN_GENERATED = r"""
import json, sys
import sympy as sp
p = sp.symbols("p")
ns = {}
try:
    exec(open(sys.argv[1]).read(), ns)
    print(json.dumps({"ok": True, "expr": str(sp.sympify(ns["answer"](p)))}))
except Exception as e:
    print(json.dumps({"ok": False, "why": f"generated code failed: {type(e).__name__}: {e}"[:500]}))
"""
# what may appear in the text the generated code's process returns before it is parsed here: numbers, p, operators
# and a few named functions and constants (no attribute access, strings, brackets or other names)
_EXPR_OK = re.compile(r"^[0-9p+\-*/().\s]*$")
_NAMES_OK = {"p", "sqrt", "exp", "log", "pi", "I", "E", "sin", "cos", "tan", "Abs"}


def load_example() -> dict:
    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(EXAMPLE_URL, timeout=60) as r:
            data = r.read()
        tmp = CACHE.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(CACHE)
    problems = json.loads(CACHE.read_text())["problems"]
    return next(p for p in problems if p["problem_type"] == "main")


def extract_code(reply: str) -> str | None:
    """The last ```python block of the reply (else the last ``` block)."""
    blocks = re.findall(r"```python\s*\n(.*?)```", reply, re.S) or re.findall(r"```\s*\n(.*?)```", reply, re.S)
    return blocks[-1] if blocks else None


def _bwrap() -> list[str] | None:
    """bwrap on PATH, else the host copy staged by scripts/custom/official/stage_bwrap.sh (the eval image has none)."""
    import shutil
    root = os.environ.get("EVAL_ENV_CACHE_ROOT") or str(Path(os.environ.get("SCRATCH") or Path(
        os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "evals-post-train") / "eval-envs")   # locked_venv.sh root
    staged = Path(os.environ.get("OFFICIAL_BWRAP_DIR") or Path(root) / "bwrap-host")
    for cmd in (["bwrap"] if shutil.which("bwrap") else [],
                ["env", f"LD_LIBRARY_PATH={staged / 'lib'}", str(staged / "bin" / "bwrap")] if (staged / "bin" / "bwrap").exists() else []):
        if cmd and subprocess.run([*cmd, "--ro-bind", "/", "/", "--dev", "/dev", "true"], capture_output=True).returncode == 0:
            return cmd
    return None


def _sandboxed(argv: list[str], cwd: str) -> list[str]:
    bwrap = _bwrap()
    if bwrap:
        return [*bwrap, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--bind", cwd, cwd,
                "--chdir", cwd, "--unshare-net", "--unshare-pid", "--unshare-ipc", "--die-with-parent", "--new-session",
                "--setenv", "HOME", "/tmp", "--unsetenv", "LD_LIBRARY_PATH", *argv]
    if os.environ.get("CRITPT_EXAMPLE_ALLOW_UNSANDBOXED") == "1":
        return argv
    raise RuntimeError("no usable bwrap: refusing to run generated code unsandboxed (CRITPT_EXAMPLE_ALLOW_UNSANDBOXED=1 to override)")


def run_generated(code: str, timeout: int = 60) -> dict:
    """The generated code's answer(p) as text, from a process of its own: {"ok": True, "expr"} or {"ok": False, "why"}."""
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "generated.py"
        src.write_text(code)
        try:
            done = subprocess.run(_sandboxed([sys.executable, "-c", _RUN_GENERATED, str(src)], tmp), capture_output=True,
                                  text=True, timeout=timeout, cwd=tmp)
        except subprocess.TimeoutExpired:
            return {"ok": False, "why": f"timed out after {timeout} s"}
    lines = done.stdout.strip().splitlines()
    try:
        out = json.loads(lines[-1])
    except (IndexError, ValueError):
        return {"ok": False, "why": f"generated code crashed: {done.stderr.strip()[-500:]}"}
    return out if isinstance(out, dict) else {"ok": False, "why": "unexpected output"}


def parse_answer(text: str):
    """The returned expression, parsed only if it is plain arithmetic in p (else None)."""
    import sympy as sp
    names = set(re.findall(r"[A-Za-z_]\w*", text))
    if not isinstance(text, str) or len(text) > 20000 or names - _NAMES_OK or not _EXPR_OK.match(re.sub(r"[A-Za-z]+", "", text)):
        return None
    try:
        return sp.sympify(text, locals={"p": sp.symbols("p")})
    except Exception:  # noqa: BLE001
        return None


def compare(got, expected) -> dict:
    """SymPy equivalence, else agreement to a relative 1e-9 at 7 points of p; a non-finite value is never correct."""
    import cmath
    import sympy as sp
    p = sp.symbols("p")
    if got.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
        return {"correct": False, "why": "the answer is not finite"}
    why = ""
    try:
        if sp.simplify(got - expected) == 0:
            return {"correct": True, "why": "symbolically equal"}
    except Exception as e:  # noqa: BLE001
        why = f"simplify failed: {e}; "
    for x in [sp.Rational(k, 70) for k in (1, 3, 5, 8, 11, 15, 20)]:
        try:
            a, b = complex(got.subs(p, x).evalf(30)), complex(expected.subs(p, x).evalf(30))
        except Exception as e:  # noqa: BLE001
            return {"correct": False, "why": why + f"evaluation failed: {e}"}
        if not (cmath.isfinite(a) and cmath.isfinite(b)):
            return {"correct": False, "why": why + f"not finite at p={x}: {a} vs {b}"}
        if abs(a - b) > 1e-9 * max(1.0, abs(b)):
            return {"correct": False, "why": why + f"differs at p={x}: {a} vs {b}"}
    return {"correct": True, "why": why + "numerically equal at 7 points"}


def check(code: str, reference: str, timeout: int = 60) -> dict:
    """Grade generated code against the reference: the generated code runs alone in a sandboxed process and returns
    only its expression; the reference (from the pinned repository) is evaluated and compared here."""
    import sympy as sp
    out = run_generated(code, timeout)
    if not out.get("ok"):
        return {"correct": False, "why": out.get("why", "generated code failed")}
    got = parse_answer(out.get("expr", ""))
    if got is None:
        return {"correct": False, "why": "the answer is not a plain expression in p", "got": str(out.get("expr"))[:500]}
    ns = {}
    exec(reference, ns)   # noqa: S102 - the published reference of the pinned CritPt commit
    result = compare(got, sp.sympify(ns["real_answer"](sp.symbols("p"))))
    return {**result, "got": str(got)[:500]}


@scorer(metrics=[accuracy(), stderr()])
def critpt_example_scorer(timeout: int = 60) -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        code = extract_code(state.output.completion or "")
        if code is None:
            return Score(value=INCORRECT, answer="", explanation="no ```python block in the parse-step reply")
        result = check(code, target.text, timeout)
        return Score(value=CORRECT if result["correct"] else INCORRECT, answer=code, explanation=result["why"],
                     metadata={"got": result.get("got")})
    return score


@task
def critpt_example(timeout: int = 60) -> Task:
    ex = load_example()
    sample = Sample(id=ex["problem_id"], input=ex["problem_description"], target=ex["answer_code"],
                    metadata={"code_template": ex["code_template"]})
    return Task(dataset=MemoryDataset([sample]), solver=critpt_two_step_solver(),
                scorer=critpt_example_scorer(int(timeout)))
