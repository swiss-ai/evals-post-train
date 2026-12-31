"""The Lean tasks through Inspect's eval() with mockllm, a toy theorem and no container."""

import tempfile
import unittest
from base64 import b64encode
from unittest.mock import patch

from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.scorer import CORRECT, INCORRECT
from inspect_ai.util import ExecResult, SandboxEnvironment, sandboxenv

from scripts.inspect_ai import opensandbox_sandbox
from scripts.inspect_ai.tasks import lean_agentic as lean

STATEMENT = "import Mathlib\n\ntheorem toy : True := by"
PROOF = STATEMENT + " trivial\n"
ROW = {"name": "toy", "formal_statement": STATEMENT, "lean_code": PROOF}


def _task(make=lean.minif2f_agentic, rows=(ROW,)):
    with patch.object(lean, "hf_hub_download"), patch.object(lean.pq, "read_table") as table:
        table.return_value.to_pylist.return_value = rows
        return make(split="validation", image="local:lean")


@sandboxenv(name="lean-test")
class _Sandbox(SandboxEnvironment):
    @classmethod
    async def sample_init(cls, *args):
        return {"default": cls()}

    @classmethod
    async def sample_cleanup(cls, *args):
        pass

    async def write_file(self, file, contents):
        if file == "Main.lean":
            self.proof = contents.decode() if isinstance(contents, bytes) else contents

    async def read_file(self, file, text=True):
        raise AssertionError(file)

    async def exec(self, cmd, **kwargs):
        if cmd[0] == "bash":
            assert kwargs["user"] is None and kwargs["timeout"] == 300
            self.proof = PROOF
        if cmd[:2] == ["/bin/bash", "-c"]:
            assert kwargs["user"] == "root" and cmd[-1] == "toy"
            assert kwargs["input"] == STATEMENT + " sorry\n"
            return self.judge()
        return ExecResult(True, 0, "", "")

    def judge(self):
        verdict = "proved" if self.proof == PROOF else "rejected"
        return ExecResult(True, 0, verdict + "\n" + b64encode(self.proof.encode()).decode(), "")


class LeanTests(unittest.TestCase):
    def test_pinned_dataset_revisions(self):
        for fn, repo, rev in (
            (lean.minif2f_agentic, "EPFL-LARA/minif2f-solutions", "595ea714bc545c2cfaf8c5d0a80c6c4023dd4903"),
            (lean.proofnet_agentic, "EPFL-LARA/proofnet-solutions", "4cdd8813960e65086df29e4071fee59e051e162a"),
        ):
            with patch.object(lean, "hf_hub_download") as dl, patch.object(lean.pq, "read_table") as table:
                table.return_value.to_pylist.return_value = [ROW]
                fn(split="test", image="local:lean")
            dl.assert_called_once_with(repo, "data/test.parquet", repo_type="dataset", revision=rev)

    def test_proofnet_validation_and_sandbox(self):
        task = _task(lean.proofnet_agentic, [ROW, ROW | {"name": "Ireland_Rosen_exercise_18_4"}])
        (sample,) = task.dataset
        self.assertEqual(sample.files, {"Main.lean": STATEMENT + " sorry\n"})
        self.assertNotIn("trivial", " ".join(m.text for m in sample.input))
        self.assertEqual(sample.target, PROOF)
        (service,) = opensandbox_sandbox.service_specs(task.sandbox.config)
        self.assertEqual((service.image, service.user, service.network_none), ("local:lean", "agent", True))

    def test_recursion_depth_in_statement_and_reference_proof(self):
        for name, depth in lean.MAX_REC_DEPTH.items():
            header = "import Mathlib\nset_option maxHeartbeats 0\n"
            statement = f"theorem {name} : True :="
            proof = f"open Nat in\n{statement} True.intro\n"
            sample = lean._sample({"name": name, "formal_statement": header + statement, "lean_code": header + proof})
            expected = f"import Mathlib\nset_option maxRecDepth {depth}\nset_option maxHeartbeats 0\n"
            self.assertEqual(sample.target, expected + proof)
            self.assertEqual(sample.files["Main.lean"], expected + statement + " sorry\n")

    def evaluate(self, outputs, **kwargs):
        logs = self.enterContext(tempfile.TemporaryDirectory())
        return inspect_eval(
            _task(), model=get_model("mockllm/lean", custom_outputs=outputs), sandbox="lean-test",
            display="none", log_dir=logs, **kwargs,
        )[0]

    def test_only_the_saved_proof_counts(self):
        edit = ModelOutput.for_tool_call("mockllm", "bash", {"command": "edit Main.lean"})
        reply = ModelOutput.from_content("mockllm", PROOF)
        log = self.evaluate([edit, reply, reply], epochs=2, max_samples=1)
        self.assertEqual(log.status, "success", log.error)
        proved, rejected = [s.scores["lean_proof"] for s in log.samples]
        self.assertEqual((proved.value, proved.answer), (CORRECT, PROOF))
        self.assertEqual((rejected.value, rejected.answer), (INCORRECT, STATEMENT + " sorry\n"))

    def test_judge_errors_are_unscored(self):
        with patch.object(_Sandbox, "judge", return_value=ExecResult(False, 2, "", "could not run")):
            log = self.evaluate([], solver=lean.lean_reference())
        self.assertEqual(log.status, "error")
        self.assertIn("Lean judge failed", log.error.message)
