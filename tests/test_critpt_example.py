"""CritPt example challenge (scripts/aaii/aa_critpt_example.py), offline: code extraction, the SymPy/numeric check
against a stand-in for the reference, and one two-step run through inspect_ai's eval() with mockllm."""

import tempfile
import unittest
from unittest import mock

from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ModelOutput, get_model

try:
    import sympy  # noqa: F401  (requirements/inspect-runtime.txt; not in the CI extras)
except ImportError:
    raise unittest.SkipTest("needs sympy (the Inspect runtime's)")

from scripts.aaii import aa_critpt_example as ex

TEMPLATE = "import sympy as sp\n\np = sp.symbols('p')\n\ndef answer(p):\n    F_logical = ...\n    return F_logical\n"
REFERENCE = ("import sympy as sp\n\np = sp.symbols('p')\n\ndef real_answer(p):\n"
             "    F_logical = 1 - (sp.Rational(16, 25)*p**2) / (1 - sp.Rational(68, 15)*p)\n    return F_logical\n")


def filled(expr):
    return f"```python\nimport sympy as sp\n\np = sp.symbols('p')\n\ndef answer(p):\n    F_logical = {expr}\n    return F_logical\n```"


class CheckTests(unittest.TestCase):
    def test_extracts_the_last_python_block(self):
        self.assertEqual(ex.extract_code("a\n```python\nx = 1\n```\nb\n```python\nx = 2\n```"), "x = 2\n")
        self.assertIsNone(ex.extract_code("Final Answer: 3"))

    def test_equal_forms_pass_and_wrong_or_broken_ones_fail(self):
        same = ex.extract_code(filled("1 - sp.Rational(16, 25)*p**2 / (1 - sp.Rational(68, 15)*p)"))
        rewritten = ex.extract_code(filled("(1 - 68*p/15 - 16*p**2/25) / (1 - 68*p/15)"))
        wrong = ex.extract_code(filled("1 - p**2"))
        broken = ex.extract_code(filled("undefined_name * p"))
        self.assertTrue(ex.check(same, REFERENCE)["correct"])
        self.assertTrue(ex.check(rewritten, REFERENCE)["correct"])
        self.assertFalse(ex.check(wrong, REFERENCE)["correct"])
        self.assertIn("generated code failed", ex.check(broken, REFERENCE)["why"])


class AstraReviewTests(unittest.TestCase):
    """CPTL-415 review: a non-finite answer is never correct, and what the generated code's process returns cannot
    smuggle code into the grading process."""

    def test_non_finite_answers_are_wrong(self):
        import sympy as sp
        p = sp.symbols("p")
        expected = 1 - sp.Rational(16, 25) * p**2 / (1 - sp.Rational(68, 15) * p)
        for bad in (sp.nan, sp.nan * p, sp.zoo, sp.oo * p):
            self.assertFalse(ex.compare(bad, expected)["correct"], bad)
        for code in ("float('nan')", "sp.nan", "sp.oo"):
            self.assertFalse(ex.check(ex.extract_code(filled(code)), REFERENCE)["correct"], code)

    def test_only_plain_arithmetic_in_p_is_parsed(self):
        self.assertIsNotNone(ex.parse_answer("1 - 16*p**2/(25*(1 - 68*p/15))"))
        self.assertIsNotNone(ex.parse_answer("sqrt(2)*p + pi"))
        for text in ("__import__('os').system('x')", "p.__class__", "open('f')", "[p]", "exec('1')", "nan"):
            self.assertIsNone(ex.parse_answer(text), text)


class TwoStepRunTests(unittest.TestCase):
    def _run(self, parse_reply):
        sample = Sample(id="ex", input="Problem", target=REFERENCE, metadata={"code_template": TEMPLATE})
        model = get_model("mockllm/model", custom_outputs=[
            ModelOutput.from_content("mockllm/model", "Derivation ... Final Answer: F = ..."),
            ModelOutput.from_content("mockllm/model", parse_reply)])
        task = Task(dataset=MemoryDataset([sample]), solver=ex.critpt_two_step_solver(),
                    scorer=ex.critpt_example_scorer())
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)   # the CritPt hook reads the log after eval() returns
        with mock.patch.dict("os.environ", {"CRITPT_API_KEY": ""}):
            log = inspect_eval(task, model=model, display="none", log_dir=tmp.name)[0]
        self.assertEqual(log.status, "success")
        return log

    def test_a_correct_fill_scores_1_and_a_missing_block_0(self):
        ok = self._run(filled("1 - sp.Rational(16, 25)*p**2 / (1 - sp.Rational(68, 15)*p)"))
        self.assertEqual(ok.results.scores[0].metrics["accuracy"].value, 1.0)
        # the parse step got the template, after the solve step's reply
        msgs = ok.samples[0].messages
        self.assertEqual([m.role for m in msgs], ["system", "user", "assistant", "user", "assistant"])
        self.assertIn("F_logical = ...", msgs[3].text)
        self.assertEqual(self._run("F = 1").results.scores[0].metrics["accuracy"].value, 0.0)


if __name__ == "__main__":
    unittest.main()
