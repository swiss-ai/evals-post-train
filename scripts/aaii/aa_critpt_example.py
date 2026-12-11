"""CritPt's public example challenge, graded locally: `inspect eval scripts/aaii/aa_critpt_example.py`.

The 70 test challenges of scripts/aaii/aa_critpt.py have private answers (grading only through Artificial Analysis's
API). The reference repository (github.com/CritPt-Benchmark/CritPt, pinned below) also ships one worked example with
its answer: `data/example_challenges/json/quantum_error_correction_main.json` (the [[4,2,2]] error-detection
challenge; answer: the post-selected logical fidelity, a rational function of the gate error rate p). This task runs
it through the SAME pipeline as aa_critpt.py -- its system prompt, its two-step solver (solve, then fill the code
template; critpt_two_step_solver, imported) -- and grades the filled template here, so prompt formatting, code
extraction and grading can be checked end to end without an API key:

- the last ```python block of the parse-step reply is the generated code (as the reference client extracts it)
- it is run in a separate Python process (`sys.executable`, timeout `timeout` s; the inspect environment has sympy),
  `answer(p)` is called with p a SymPy symbol, and the result is compared with the reference expression:
  correct when sympy.simplify(answer - reference) == 0, or when the two agree to a relative 1e-9 at 7 points of
  p in (0, 0.3) (CritPt's own grader checks symbolic answers by SymPy equivalence; the numeric check catches
  equivalent forms simplify misses)
- the generated code runs unisolated: run this on a job node, not a login node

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

# Runs in a child process: exec the generated code and the reference, compare the two expressions of p.
_CHECK = r'''
import json, random, sys
import sympy as sp
gen, ref = json.load(open(sys.argv[1]))
p = sp.symbols("p")
g_ns, r_ns = {}, {}
exec(ref, r_ns)
expected = r_ns["real_answer"](p)
try:
    exec(gen, g_ns)
    got = sp.sympify(g_ns["answer"](p))
except Exception as e:
    print(json.dumps({"correct": False, "why": f"generated code failed: {type(e).__name__}: {e}"[:500]})); sys.exit()
why = ""
try:
    if sp.simplify(got - expected) == 0:
        print(json.dumps({"correct": True, "why": "symbolically equal"})); sys.exit()
except Exception as e:
    why = f"simplify failed: {e}; "
ok = True
for x in [sp.Rational(k, 70) for k in (1, 3, 5, 8, 11, 15, 20)]:
    try:
        a, b = complex(got.subs(p, x).evalf(30)), complex(expected.subs(p, x).evalf(30))
    except Exception as e:
        ok = False; why += f"evaluation failed: {e}"; break
    if abs(a - b) > 1e-9 * max(1.0, abs(b)):
        ok = False; why += f"differs at p={x}: {a} vs {b}"; break
print(json.dumps({"correct": ok, "why": why or "numerically equal at 7 points", "got": str(got)[:500]}))
'''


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


def check(code: str, reference: str, timeout: int = 60) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        args = Path(tmp) / "args.json"
        args.write_text(json.dumps([code, reference]))
        try:
            done = subprocess.run([sys.executable, "-c", _CHECK, str(args)], capture_output=True, text=True,
                                  timeout=timeout, cwd=tmp)
        except subprocess.TimeoutExpired:
            return {"correct": False, "why": f"timed out after {timeout} s"}
    lines = done.stdout.strip().splitlines()
    try:
        return json.loads(lines[-1])
    except (IndexError, ValueError):
        return {"correct": False, "why": f"checker crashed: {done.stderr.strip()[-500:]}"}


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
