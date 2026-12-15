"""Sort lm-eval tasks by the lm-eval command that can run them.

run_lm_eval.sbatch needs this for API_CHAT_ENDPOINT=auto (launch_evaluations.sh --api-endpoint auto, the
default) and for APPLY_CHAT_TEMPLATE=by-type (--chat-template-by-type). Up to three commands:

  chat      /v1/chat/completions, the server's template: generative tasks (auto only), including those with an
            answer prefill (gen_prefix) if the server takes the reasoning back before it
  template  /v1/completions, the chat template rendered client-side: under auto the tasks chat cannot run,
            otherwise every task the template applies to
  raw       /v1/completions without the template: by-type's log-likelihood tasks (multiple_choice,
            loglikelihood, loglikelihood_rolling), which score each choice as a raw continuation

chat/completions cannot score log-likelihood. An answer prefill goes after the model's reasoning, which on chat
means handing that reasoning back to the server. Apertus 2 runs' server does (its apertus-common plugin). For any
other run prefill tasks go there only if the close token is known (THINK_END_TOKEN, or auto-detected) and the
harness finds a way for the tokenizer's chat template to take the reasoning back: in the message's ``reasoning``
field (Qwen3, GLM), or written into its text, which also needs the open token (Apertus 1.5). Otherwise (neither, as
DeepSeek-R1 distills; no reasoning) they stay on completions.

Reads each task's yaml (following ``include:``) through the harness's own task index, so it must run where
lm_eval is importable (the evaluation container). A group or tag whose members differ stays whole, on
/v1/completions with the template, which runs every kind; so does any name the index doesn't know (a path,
a Python-only task).

    python -m scripts.lm_eval_harness.task_output_types --tasks a,b,c --endpoint auto --template true --output kinds.sh

writes CHAT_TASKS=..., TEMPLATE_TASKS=... and RAW_TASKS=... (comma-separated, input order) for the caller to
source. With ``--require-generative`` (CHAT_FORMAT=apertus2, whose model only generates) it instead fails,
naming every task, group or tag with a log-likelihood member. Only yaml is read: a Python task class whose requests
need completions although its yaml declares no log-likelihood output_type says so with ``requires_completions: true``
(the harness's squadv2).
"""

from __future__ import annotations

import argparse
import json
import fnmatch
import shlex
from functools import partial
from pathlib import Path
from types import SimpleNamespace

LOGLIKELIHOOD = frozenset({"multiple_choice", "loglikelihood", "loglikelihood_rolling"})
# What a task needs: kinds() returns the set of its members'.
SCORES = "loglikelihood"
PREFILLS = "prefill"  # generates, from an answer prefill
GENERATES = "generate"


def _members(value, out: list) -> None:
    """Task names a group's ``task:`` list mentions, however nested."""
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, list):
        for item in value:
            _members(item, out)
    elif isinstance(value, dict):
        _members(value.get("task"), out)


class Classifier:
    def __init__(self, task_manager, load_yaml) -> None:
        self._index = task_manager.task_index
        self._load_yaml = load_yaml
        self._cache: dict[str, set[str]] = {}
        self._tag_members: dict[str, list[str]] = {}
        for name, entry in self._index.items():
            for tag in getattr(entry, "tags", None) or ():
                self._tag_members.setdefault(tag, []).append(name)

    def _config(self, entry) -> dict:
        if getattr(entry, "yaml_path", None):
            return self._load_yaml(entry.yaml_path, resolve_func=False)
        return dict(getattr(entry, "cfg", None) or {})

    def kinds(self, name: str, seen: frozenset[str] = frozenset()) -> set[str]:
        """What the task, or the members of the group or tag, need; empty when unknown."""
        if name in self._cache:
            return self._cache[name]
        entry = self._index.get(name)
        if entry is None or name in seen:
            return set()
        members = self._children(name, entry)
        found: set[str] = set()
        if members is not None:
            for member in members:
                found |= self.kinds(member, seen | {name})
        elif cfg := self._config(entry):
            if cfg.get("requires_completions"):
                # A Python class making log-likelihood requests: like a mixed group, on completions as it is.
                found = {SCORES, GENERATES}
            elif cfg.get("output_type", "generate_until") in LOGLIKELIHOOD:
                found = {SCORES}
            else:
                found = {PREFILLS if cfg.get("gen_prefix") else GENERATES}
        self._cache[name] = found
        return found

    def leaves(self, name: str, seen: frozenset[str] = frozenset()) -> set[str]:
        if name in seen:
            raise ValueError(f"Cyclic task specification: {name}")
        entry = self._index.get(name)
        if entry is None and (matches := fnmatch.filter(self._index, name)):
            return set().union(*(self.leaves(match, seen | {name}) for match in matches))
        # A path or an unindexed task stays as named: lm_eval resolves it.
        members = None if entry is None else self._children(name, entry)
        if members is None:
            return {name}
        # lm_eval names a group's inline tasks group::task.
        members = [m if m in self._index else f"{name}::{m}" for m in members]
        return set().union(*(self.leaves(member, seen | {name}) for member in members))

    def _children(self, name: str, entry) -> list[str] | None:
        """Members of a group or tag; None for a task."""
        kind = getattr(entry.kind, "name", str(entry.kind)).upper()
        if kind == "TAG":
            return self._tag_members.get(name, [])
        if kind != "GROUP":
            return None
        members: list = []
        _members(self._config(entry).get("task"), members)
        return members

    def split(self, tasks: list[str], endpoint: str, template: str,
              prefills_on_chat: bool = False) -> dict[str, list[str]]:
        """The tasks of each command, "chat", "template" and "raw", in input order. ``endpoint`` is
        API_CHAT_ENDPOINT (auto or false), ``template`` APPLY_CHAT_TEMPLATE (true or by-type); ``prefills_on_chat``
        whether auto sends answer-prefill tasks to chat too."""
        on_chat = {GENERATES, PREFILLS} if prefills_on_chat else {GENERATES}
        commands: dict[str, list[str]] = {"chat": [], "template": [], "raw": []}
        for task in tasks:
            kinds = self.kinds(task)
            if template == "by-type" and kinds == {SCORES}:
                command = "raw"
            elif endpoint == "auto" and kinds and kinds <= on_chat:
                command = "chat"
            else:
                command = "template"
            commands[command].append(task)
        return commands

    def with_loglikelihood(self, tasks: list[str]) -> list[str]:
        """Tasks, groups and tags with at least one log-likelihood member."""
        return [task for task in tasks if SCORES in self.kinds(task)]


def replays_reasoning(tokenizer: str, open_token: str, close_token: str, autodetect: bool) -> bool:
    """Whether chat/completions can hand a prefill task its reasoning back: the check the harness makes on the
    server before such a task's second request, here on the tokenizer's chat template."""
    from lm_eval.models.api_models import PrefixedChat
    from lm_eval.models.openai_completions import LocalChatCompletion
    from lm_eval.models.utils import resolve_think_tokens
    from transformers import AutoTokenizer

    loaded = AutoTokenizer.from_pretrained(tokenizer, trust_remote_code=True)
    start, close = resolve_think_tokens(loaded.chat_template, autodetect, open_token or None, close_token or None)
    if not close:
        return False
    messages = [{"role": "user", "content": "Question?"}, {"role": "assistant", "content": "lm_eval_prefix_probe"}]
    held = PrefixedChat(json.dumps(messages), json.dumps(messages[:1]), (start or "", close))
    # The harness's two methods read nothing else of the model they belong to.
    model = SimpleNamespace(tokenizer_backend="huggingface", tokenizer=loaded, chat_template_args={},
                            replay_reasoning=False)
    render = partial(LocalChatCompletion._client_render, model)
    try:
        # False: the reasoning field; True: in the text; None: neither.
        form = LocalChatCompletion._replay_form(model, held, render)
    except Exception as error:  # a template can raise anything
        print(f"The chat template cannot continue an assistant message ({error}).")
        return False
    return form is not None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tasks", required=True, help="comma-separated lm-eval task names")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="shell file to write")
    mode.add_argument(
        "--require-generative",
        action="store_true",
        help="fail if any task is scored by log-likelihood",
    )
    parser.add_argument("--endpoint", choices=("auto", "false"), default="false", help="API_CHAT_ENDPOINT")
    parser.add_argument("--template", choices=("true", "by-type"), default="true", help="APPLY_CHAT_TEMPLATE")
    parser.add_argument("--prefills-on-chat", action="store_true",
                        help="auto: answer-prefill tasks go to chat/completions too (the server takes the reasoning back)")
    parser.add_argument("--prefill-tokenizer", metavar="TOKENIZER",
                        help="auto: answer-prefill tasks go to chat/completions too, if its template takes the reasoning back")
    parser.add_argument("--open-token", default="", help="THINK_START_TOKEN")
    parser.add_argument("--close-token", default="", help="THINK_END_TOKEN")
    parser.add_argument("--autodetect", default="", help="AUTODETECT_THINK_TOKENS")
    args = parser.parse_args()

    from lm_eval.tasks import TaskManager
    from scripts.lm_eval_harness import local_tasks
    from lm_eval.tasks._yaml_loader import load_yaml

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    classifier = Classifier(local_tasks.task_manager(TaskManager), load_yaml)
    if args.require_generative:
        refused = classifier.with_loglikelihood(tasks)
        if refused:
            raise SystemExit(
                f"Scored by log-likelihood, which this model cannot do: {','.join(refused)}"
            )
        print(f"All {len(tasks)} tasks are generative.")
        return
    prefills_on_chat = args.prefills_on_chat or (bool(args.prefill_tokenizer) and replays_reasoning(
        args.prefill_tokenizer, args.open_token, args.close_token, args.autodetect == "True"))
    commands = classifier.split(tasks, args.endpoint, args.template, prefills_on_chat)
    args.output.write_text(
        "".join(f"{name.upper()}_TASKS={shlex.quote(','.join(found))}\n" for name, found in commands.items())
    )
    titles = {
        "chat": "chat/completions",
        "template": "completions with the chat template",
        "raw": "completions without the chat template",
    }
    for name, found in commands.items():
        print(f"On {titles[name]}: {','.join(found) or '(none)'}")


if __name__ == "__main__":
    main()
