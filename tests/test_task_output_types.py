import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

from scripts.lm_eval_harness.task_output_types import (GENERATES, PREFILLS, SCORES, Classifier,
                                                       replays_reasoning)

REPO_ROOT = Path(__file__).resolve().parents[1]

# A stand-in lm_eval package for the command line: two tasks, one scored by log-likelihood.
_FAKE_LM_EVAL = {
    "lm_eval/__init__.py": "",
    "lm_eval/tasks/_yaml_loader.py": "load_yaml = None\n",
    "lm_eval/tasks/__init__.py": (
        "from types import SimpleNamespace as N\n"
        "class TaskManager:\n"
        "    def __init__(self, include_path=None): pass\n"
        "    task_index = {name: N(kind=N(name='TASK'), yaml_path=None, cfg={'output_type': kind}, tags=())\n"
        "                  for name, kind in [('gsm8k', 'generate_until'), ('hellaswag', 'multiple_choice')]}\n"
    ),
}


def _entry(kind, cfg=None, tags=()):
    return SimpleNamespace(kind=SimpleNamespace(name=kind), yaml_path=None, cfg=cfg, tags=set(tags))


class _TaskManager:
    task_index = {
        "arc_easy": _entry("TASK", {"output_type": "multiple_choice"}, tags=["ai2_arc"]),
        "arc_challenge": _entry("TASK", {"output_type": "multiple_choice"}, tags=["ai2_arc"]),
        "wikitext": _entry("TASK", {"output_type": "loglikelihood_rolling"}),
        "gsm8k": _entry("TASK", {"output_type": "generate_until"}),
        "ifeval": _entry("TASK", {"dataset_path": "x"}),  # no output_type: lm-eval's default
        "ai2_arc": _entry("TAG"),
        "mc_group": _entry("GROUP", {"task": ["arc_easy", {"task": "arc_challenge"}]}),
        "mixed_group": _entry("GROUP", {"task": ["arc_easy", "gsm8k"]}),
        "inline_group": _entry("GROUP", {"task": ["gsm8k", {"task": "custom", "dataset_path": "x"}]}),
        "bbh_cot": _entry("TASK", {"output_type": "generate_until", "gen_prefix": "Let's think."}),
        "cot_group": _entry("GROUP", {"task": ["gsm8k", "bbh_cot"]}),
        "py_task": _entry("PY_TASK"),
        "squadv2": _entry("PY_TASK", {"task": "squadv2", "requires_completions": True}),
    }


class ClassifierTests(unittest.TestCase):
    def setUp(self) -> None:
        self.classifier = Classifier(_TaskManager(), load_yaml=None)

    def test_kinds_follow_the_task(self) -> None:
        self.assertEqual(self.classifier.kinds("gsm8k"), {GENERATES})
        self.assertEqual(self.classifier.kinds("arc_easy"), {SCORES})
        self.assertEqual(self.classifier.kinds("bbh_cot"), {PREFILLS})
        self.assertEqual(self.classifier.kinds("mixed_group"), {SCORES, GENERATES})
        self.assertEqual(self.classifier.kinds("not_a_task"), set())

    def test_auto_sends_the_generative_tasks_to_chat(self) -> None:
        commands = self.classifier.split(["gsm8k", "arc_easy", "ifeval", "bbh_cot", "wikitext"], "auto", "true")
        self.assertEqual(commands, {"chat": ["gsm8k", "ifeval"], "template": ["arc_easy", "bbh_cot", "wikitext"],
                                    "raw": []})
        commands = self.classifier.split(["gsm8k", "arc_easy", "bbh_cot", "wikitext"], "auto", "by-type")
        self.assertEqual(commands, {"chat": ["gsm8k"], "template": ["bbh_cot"], "raw": ["arc_easy", "wikitext"]})

    def test_with_a_known_close_token_auto_sends_the_prefill_tasks_to_chat_too(self) -> None:
        tasks = ["bbh_cot", "cot_group", "arc_easy", "mixed_group", "squadv2", "not_a_task"]
        commands = self.classifier.split(tasks, "auto", "true", prefills_on_chat=True)
        self.assertEqual(commands["chat"], ["bbh_cot", "cot_group"])
        self.assertEqual(commands["template"], ["arc_easy", "mixed_group", "squadv2", "not_a_task"])
        # Only auto has a chat command.
        self.assertEqual(self.classifier.split(["bbh_cot"], "false", "by-type", prefills_on_chat=True)["chat"], [])

    def test_by_type_on_completions_takes_the_template_off_the_loglikelihood_tasks(self) -> None:
        commands = self.classifier.split(["gsm8k", "arc_easy", "bbh_cot", "wikitext"], "false", "by-type")
        self.assertEqual(commands, {"chat": [], "template": ["gsm8k", "bbh_cot"], "raw": ["arc_easy", "wikitext"]})

    def test_groups_and_tags_follow_their_members(self) -> None:
        commands = self.classifier.split(["mc_group", "ai2_arc", "mixed_group", "cot_group"], "auto", "by-type")
        self.assertEqual(commands["raw"], ["mc_group", "ai2_arc"])
        # A group whose members differ stays whole on completions with the template, which runs every kind.
        self.assertEqual(commands["template"], ["mixed_group", "cot_group"])
        self.assertEqual(commands["chat"], [])

    def test_inline_group_tasks_take_lm_evals_names(self) -> None:
        self.assertEqual(self.classifier.leaves("inline_group"), {"gsm8k", "inline_group::custom"})

    def test_unknown_names_stay_on_completions_with_the_template(self) -> None:
        commands = self.classifier.split(["not_a_task", "py_task", "arc_easy"], "auto", "by-type")
        self.assertEqual(commands["template"], ["not_a_task", "py_task"])
        self.assertEqual(commands["raw"], ["arc_easy"])

    def test_a_task_that_requires_completions_stays_there_with_the_template(self) -> None:
        for endpoint, template in (("auto", "true"), ("auto", "by-type"), ("false", "by-type")):
            self.assertEqual(self.classifier.split(["squadv2"], endpoint, template)["template"], ["squadv2"])
        self.assertEqual(self.classifier.with_loglikelihood(["squadv2"]), ["squadv2"])

    def test_any_loglikelihood_member_is_reported(self) -> None:
        # A generative-only model (CHAT_FORMAT=apertus2) cannot run a mixed group either.
        tasks = ["gsm8k", "ifeval", "mc_group", "mixed_group", "ai2_arc", "wikitext", "not_a_task"]
        self.assertEqual(
            self.classifier.with_loglikelihood(tasks),
            ["mc_group", "mixed_group", "ai2_arc", "wikitext"],
        )


class RequireGenerativeTests(unittest.TestCase):
    def _run(self, *arguments: str) -> subprocess.CompletedProcess:
        with tempfile.TemporaryDirectory() as tmp:
            for path, text in _FAKE_LM_EVAL.items():
                (Path(tmp) / path).parent.mkdir(parents=True, exist_ok=True)
                (Path(tmp) / path).write_text(text)
            return subprocess.run(
                [sys.executable, "-m", "scripts.lm_eval_harness.task_output_types", *arguments],
                cwd=REPO_ROOT, env={"PYTHONPATH": tmp}, capture_output=True, text=True,
            )

    def test_prefills_need_a_template_the_harness_can_hand_the_reasoning_back_to(self) -> None:
        # The rule itself is the harness's (and tested there); here, what it is asked and what each answer means.
        tokenizer = SimpleNamespace(chat_template="template")

        def refuses():
            raise ValueError("no")

        for form, tokens, expected in (
            (lambda: False, ("<w>", "<x>"), True), (lambda: True, ("<w>", "<x>"), True),
            (lambda: None, ("<w>", "<x>"), False), (refuses, ("<w>", "<x>"), False),
            (lambda: True, ("<w>", ""), False),  # no close token: not asked
        ):
            asked = []
            modules = {
                "transformers": SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer)),
                "lm_eval": SimpleNamespace(), "lm_eval.models": SimpleNamespace(),
                "lm_eval.models.api_models": SimpleNamespace(PrefixedChat=lambda prompt, head, markers: markers),
                "lm_eval.models.openai_completions": SimpleNamespace(LocalChatCompletion=SimpleNamespace(
                    _client_render=lambda *a, **k: "",
                    _replay_form=lambda model, held, render, form=form: asked.append(held) or form())),
                "lm_eval.models.utils": SimpleNamespace(
                    resolve_think_tokens=lambda template, autodetect, start, end: (start, end)),
            }
            with self.subTest(tokens=tokens, expected=expected), unittest.mock.patch.dict(sys.modules, modules):
                self.assertEqual(replays_reasoning("/ckpt", *tokens, False), expected)
                self.assertEqual(asked, [tokens] if tokens[1] else [])

    def test_stops_on_a_loglikelihood_task(self) -> None:
        refused = self._run("--tasks", "gsm8k,hellaswag", "--require-generative")
        self.assertEqual(refused.returncode, 1)
        self.assertIn("cannot do: hellaswag", refused.stderr)
        accepted = self._run("--tasks", "gsm8k", "--require-generative")
        self.assertEqual(accepted.returncode, 0, accepted.stderr)

    def test_writes_the_tasks_of_each_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kinds = Path(tmp) / "kinds.sh"
            done = self._run("--tasks", "gsm8k,hellaswag", "--endpoint", "auto", "--output", str(kinds))
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(kinds.read_text(), "CHAT_TASKS=gsm8k\nTEMPLATE_TASKS=hellaswag\nRAW_TASKS=''\n")

    def test_checking_and_writing_are_exclusive(self) -> None:
        self.assertEqual(self._run("--tasks", "gsm8k", "--require-generative", "--output", "x").returncode, 2)


if __name__ == "__main__":
    unittest.main()
