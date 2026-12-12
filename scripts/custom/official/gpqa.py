"""GPQA Diamond with the GPQA authors' baseline code: idavidrein/gpqa baselines/utils.py and run_baseline.py, unmodified,
from a pinned checkout (scripts/custom/run_official.sh), prompt type zero_shot_chain_of_thought.

What the authors' code does for each question, and what runs here, function by function:
  - examples: utils.load_examples(dataset/gpqa_diamond.csv, seed=0), the choices shuffled with their seed (the csv is in
    their password-protected dataset.zip; the password is in their README)
  - prompt: utils.zero_shot_chain_of_thought_prompt(): base_prompt() ("What is the correct answer to this question: ...
    Choices: (A) ...") + "\\nLet's think step by step: ", a first call for the reasoning, then the reasoning and
    "Based on the above, what is the single, most likely answer choice? Answer in the format \\"The correct answer is
    (insert answer here)\\"." for a second call (utils.call_model_with_retries, call_type 'sample')
  - each call: utils.select_and_call_model's chat path, unmodified (system "You are a very intelligent assistant, who
    follows instructions directly.", the prompt as the user message)
  - answer: run_baseline.AnswerPredictor.parse_sampled_answer() of the second reply; correct when its letter is the
    shuffled correct choice; question 69 is counted wrong without a call, as their main() does ("Choices too long")
What is set from outside: the model's name is added to their CHAT_MODELS so their chat path runs; utils.client is an
OpenAI client for the served model that replaces the call's temperature (their 0.0) and max_tokens (their 1000, too
few for a reasoning model) with the run's settings (--request-json: sampling profile, reasoning effort, reply cap).
Questions run in parallel (their loop is sequential and caches to a pickle; neither changes an answer). --epochs
repeats the whole set with fresh samples: accuracy per epoch and their mean.

  python -m scripts.custom.official.gpqa --checkout DIR --model M --api-base-url U --out-dir D [--epochs 4] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
import threading
import types
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

DATASET_PASSWORD = b"deserted-untie-orchid"   # idavidrein/gpqa README
SKIPPED_ID = 69                               # run_baseline.AnswerPredictor.main: "Couldn't find an answer choice!"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_CURRENT = threading.local()   # the question a worker thread is asking about, for the per-call record


def _reasoning_of(message) -> str:
    for name in ("reasoning_content", "reasoning"):
        value = getattr(message, name, None) or (getattr(message, "model_extra", None) or {}).get(name)
        if value:
            return value
    return ""


class _Completions:
    """Their client's chat.completions: the run's request settings instead of their temperature and max_tokens, and a
    record per call. With a reasoning parser on the server, the reply's thinking arrives in a field of its own and
    `message.content` holds only the visible reply; their prompt builder forwards `message.content` (the visible reply)
    as the reasoning of the second call, and so does this runner. A reply whose content is None is passed on as "" (their
    code would write the text "None" into the second prompt), and every call's content and reasoning lengths are kept so
    an empty first-stage reply is counted in the summary, not hidden."""

    def __init__(self, inner, extra):
        self._inner, self._extra = inner, extra
        self.calls = []
        self._lock = threading.Lock()

    def create(self, **kwargs):
        kwargs.pop("temperature", None)
        kwargs.pop("max_tokens", None)
        if kwargs.get("stop") is None:
            kwargs.pop("stop", None)
        extra = dict(self._extra)
        body = extra.pop("extra_body", None)
        if "reasoning_effort" in extra:   # the OpenAI client of their lock may predate the keyword
            body = {**(body or {}), "reasoning_effort": extra.pop("reasoning_effort")}
        resp = self._inner.create(**kwargs, **extra, **({"extra_body": body} if body else {}))
        message = resp.choices[0].message
        last = (kwargs.get("messages") or [{}])[-1].get("content") or ""
        stage = "answer" if "Based on the above, what is the single, most likely answer choice?" in last else "reasoning"
        record = {"qid": getattr(_CURRENT, "qid", None), "stage": stage, "content_chars": len(message.content or ""),
                  "reasoning_chars": len(_reasoning_of(message)), "finish": resp.choices[0].finish_reason}
        if message.content is None:
            message.content = ""
        with self._lock:
            self.calls.append(record)
        return resp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkout", required=True, type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-base-url", required=True)
    ap.add_argument("--api-key", default=os.environ.get("TARGET_API_KEY", "local"))
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--request-json", default="{}")
    a = ap.parse_args(argv)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    # the authors keep the questions in a password-protected zip so they are not crawled: decrypt into a private
    # temporary folder (removed at exit), never into the results
    import atexit, shutil, tempfile
    tmp = Path(tempfile.mkdtemp(prefix="gpqa-"))
    atexit.register(shutil.rmtree, tmp, True)
    data = tmp / "gpqa_diamond.csv"
    with zipfile.ZipFile(a.checkout / "dataset.zip") as z:
        data.write_bytes(z.read("dataset/gpqa_diamond.csv", pwd=DATASET_PASSWORD))

    os.environ.setdefault("OPENAI_API_KEY", a.api_key)
    os.environ.setdefault("ANTHROPIC_API_KEY", "unused")
    baselines = a.checkout / "baselines"
    sys.path.insert(0, str(baselines))
    utils = load_module(baselines / "utils.py", "utils")
    sys.modules.setdefault("open_book", types.SimpleNamespace(answer_single_question=None))   # retrieval only
    run_baseline = load_module(baselines / "run_baseline.py", "run_baseline")

    from openai import OpenAI
    client = OpenAI(base_url=a.api_base_url, api_key=a.api_key, timeout=21600.0, max_retries=1)
    completions = _Completions(client.chat.completions, json.loads(a.request_json))
    utils.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    utils.CHAT_MODELS.append(a.model)
    utils.OPENAI_MODELS.append(a.model)
    parse = run_baseline.AnswerPredictor.parse_sampled_answer
    letter_to_index = run_baseline.AnswerPredictor.LETTER_TO_INDEX

    examples = utils.load_examples(str(data), seed=0)
    if a.limit:
        examples = examples[:a.limit]

    def one(item):
        qid, example = item
        if qid == SKIPPED_ID:
            return qid, None, "", False
        _CURRENT.qid = qid
        prompt = utils.zero_shot_chain_of_thought_prompt(qid, example, a.model)
        resp = utils.call_model_with_retries(prompt, a.model, call_type="sample", temperature=0.0)
        answer = resp.choices[0].message.content or ""
        letter = parse(answer)
        return qid, letter, answer, letter is not None and letter_to_index[letter] == example.correct_index

    per_epoch = []
    for epoch in range(1, a.epochs + 1):
        epoch_start = len(completions.calls)
        with ThreadPoolExecutor(a.workers) as pool:
            rows = sorted(pool.map(one, enumerate(examples)))
        calls = {(c["qid"], c["stage"]): c for c in completions.calls[epoch_start:]}
        # no benchmark text in the results (the authors keep the questions encrypted, and a reply may quote them): the
        # question id, the predicted letter, whether it is right and the call record
        with open(a.out_dir / f"epoch{epoch}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Question id", "Predicted letter", "Correct", "First reply chars", "First reasoning chars",
                        "Second reply chars"])
            for qid, letter, answer, ok in rows:
                first, second = calls.get((qid, "reasoning"), {}), calls.get((qid, "answer"), {})
                w.writerow([qid, letter or "", ok, first.get("content_chars", ""), first.get("reasoning_chars", ""),
                            second.get("content_chars", "")])
        empty_first = sum(1 for (q, st), c in calls.items() if st == "reasoning" and c["content_chars"] == 0)
        acc = sum(ok for *_, ok in rows) / len(examples)
        per_epoch.append({"epoch": epoch, "accuracy": acc, "no_answer": sum(1 for _, l, *_ in rows if l is None),
                          "empty_first_replies": empty_first})
        if empty_first:
            print(f"WARNING epoch {epoch}: {empty_first} first-stage replies had no visible content (reasoning only): "
                  "their second prompt carried an empty rationale", flush=True)
        print(f"epoch {epoch}: accuracy {acc:.4f}", flush=True)
    summary = {"benchmark": "gpqa_diamond", "protocol": "idavidrein/gpqa zero_shot_chain_of_thought", "questions": len(examples),
               "epochs": a.epochs, "per_epoch": per_epoch, "accuracy_mean": sum(e["accuracy"] for e in per_epoch) / len(per_epoch),
               # beside mean@4 on purpose: an answer call made on an empty rationale (the server's reasoning parser left
               # the first reply's visible content empty) still counts, so compare checkpoints with this in view
               "empty_first_replies_total": sum(e["empty_first_replies"] for e in per_epoch),
               "calls_total": len(completions.calls)}   # made, not planned: question 69 is never asked
    (a.out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print("OFFICIAL_GPQA " + json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
