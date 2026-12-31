"""Agentic miniF2F and ProofNet. The model edits Main.lean with bash. Lean checks the saved proof."""

from base64 import b64decode
from pathlib import Path
from typing import Literal

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageSystem, ChatMessageUser
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Scorer, Target, accuracy, scorer, stderr
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import ToolDef, bash
from inspect_ai.util import ComposeConfig, ComposeService, SandboxEnvironmentSpec, sandbox

from scripts.common.endpoints import endpoint
from scripts.inspect_ai.search_agent import tool_agent

IMAGE = endpoint("opensandbox_kata")["image_copies"] + "/lean-mathlib:v4.36.0"
Split = Literal["test", "validation"]
MAX_REC_DEPTH = {"imosl_2007_algebra_p6": 2000, "algebra_sum1onsqrt2to1onsqrt10000lt198": 100000}

# Adapted from minileanagent/config/lean.yaml as used by Goedel-Prover-V3.
# Copyright (c) 2026 Tomas Ortega, MIT (github.com/TomasOrtega/mini-lean-agent, 7911810e).
SYSTEM = "You are a helpful Lean 4 theorem-proving assistant that can interact with a computer shell."
PROMPT = """Please solve this Lean theorem-proving task: Replace the sorry in Main.lean with a complete proof.

You can execute bash commands and edit files in /workspace. The fixed target file is Main.lean.
The protected declaration is {name}. Its statement must match the original when your proof is verified.
Use the definitions, lemmas, and tactics available through the target's imports.

## Recommended Workflow
1. Read Main.lean and its imports. Search /opt/mathlib with rg and use small scratch Lean files to check names.
2. Edit Main.lean with a complete proof.
3. Run `lean Main.lean` after each proof attempt.
4. Read every error or warning, revise the proof, and check it again.
5. Once the check succeeds, leave the complete proof in Main.lean and reply without a tool call to finish.

## Correctness Rules
- Do not change or weaken the theorem statement, or replace it with an easier statement.
- Do not use `sorry`, `admit`, or `sorryAx`, introduce new axioms, or otherwise bypass the proof.
- Fix every compiler error. Treat any warning that a declaration uses `sorry` as a failed proof.

Each bash command runs in a fresh shell. Use non-interactive commands and combine dependent operations with `&&`."""


def _with_recursion_limit(name: str, code: str) -> str:
    # Two miniF2F problems need a higher limit on Lean 4.36. Keep `open ... in` next to the theorem.
    if name not in MAX_REC_DEPTH:
        return code
    header = "set_option maxHeartbeats"
    return code.replace(header, f"set_option maxRecDepth {MAX_REC_DEPTH[name]}\n{header}", 1)


def _sample(row: dict) -> Sample:
    name = row["name"]
    statement = _with_recursion_limit(name, row["formal_statement"]).rstrip() + " sorry\n"
    return Sample(
        id=name,
        input=[ChatMessageSystem(content=SYSTEM), ChatMessageUser(content=PROMPT.format(name=name))],
        target=_with_recursion_limit(name, row["lean_code"]),
        files={"Main.lean": statement},
        metadata={"statement": statement},
    )


@solver
def lean_reference() -> Solver:
    """Check the dataset's proof through the same sandbox and judge, without calling a model."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        await sandbox().write_file("Main.lean", state.target.text)
        return state

    return solve


@scorer(metrics=[accuracy(), stderr()])
def lean_proof() -> Scorer:
    judge = Path(__file__).with_name("lean_judge.sh").read_text()

    async def score(state: TaskState, target: Target) -> Score:
        result = await sandbox().exec(
            ["/bin/bash", "-c", judge, "lean_judge", str(state.sample_id)],
            input=state.metadata["statement"], user="root", timeout=1200, timeout_retry=False,
        )
        verdict, separator, submission = result.stdout.partition("\n")
        if not result.success or not separator or verdict not in ("proved", "rejected"):
            raise RuntimeError(f"Lean judge failed (exit {result.returncode}): {result.stderr or result.stdout}")
        return Score(
            value=CORRECT if verdict == "proved" else INCORRECT,
            answer=b64decode(submission).decode(errors="replace"),
            explanation=result.stderr.strip(),
        )

    return score


def _task(repo: str, revision: str, split: Split, image: str) -> Task:
    path = hf_hub_download(repo, f"data/{split}.parquet", repo_type="dataset", revision=revision)
    rows = pq.read_table(path, columns=["name", "formal_statement", "lean_code"]).to_pylist()
    # One ProofNet validation statement uses notation that changed in Lean 4.36.
    samples = [_sample(row) for row in rows if row["name"] != "Ireland_Rosen_exercise_18_4"]
    # Keep sleep as Docker's PID 1 so the judge can kill the agent's leftover processes.
    service = ComposeService(
        image=image, command=["sleep", "infinity"], init=False, stop_grace_period="1s",
        working_dir="/workspace", user="agent", network_mode="none", cpus=2, mem_limit="12g",
        environment={"HOME": "/home/agent"},  # OpenSandbox keeps HOME=/root when switching users.
    )
    shell = ToolDef(bash(timeout=300), max_output=16 * 1024).as_tool()
    return Task(
        dataset=MemoryDataset(samples, name=repo),
        sandbox=SandboxEnvironmentSpec("docker", ComposeConfig(services={"default": service})),
        solver=tool_agent([shell], max_calls=96),
        token_limit="output:98304",
        scorer=lean_proof(),
    )


@task
def minif2f_agentic(split: Split = "test", image: str = IMAGE) -> Task:
    return _task("EPFL-LARA/minif2f-solutions", "3cc980d4fe8c032fb5ec4dece2569e42450576de", split, image)


@task
def proofnet_agentic(split: Split = "test", image: str = IMAGE) -> Task:
    return _task("EPFL-LARA/proofnet-solutions", "4cdd8813960e65086df29e4071fee59e051e162a", split, image)
