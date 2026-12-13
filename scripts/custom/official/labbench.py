"""LAB-Bench with the official harness: Future-House/LAB-Bench's labbench.Evaluator and its zero-shot OpenAI agent
(labbench.OpenAIZeroShotAgent, the agent of its scripts/score_baseline.py), from a pinned checkout
(scripts/custom/run_official.sh; the Evaluator reads the questions from the checkout's own <subset>/ folders).

As score_baseline.py runs it: Evaluator(Eval.<subset>), agent.run_task scored with score_agent(n_threads), multiple
choice with chain of thought (the agent's MCQ prompt, its [ANSWER]X[/ANSWER] parsing through chembench, and the
"Insufficient information" choice counting as unsure). Metrics are the Evaluator's: accuracy, precision and coverage
over the subset (metrics_all) and per sub-subset. The agent's AsyncOpenAI reads OPENAI_BASE_URL / OPENAI_API_KEY
(the model under test); --request-json adds the run's sampling and thinking settings to its model_kwargs, which it
passes to every chat.completions.create call. --limit keeps the first N questions (the Evaluator's own debug switch
keeps 8).

  python -m scripts.custom.official.labbench --checkout DIR --subset SeqQA --model M --out-dir D [--limit N]
         [--request-json '{"temperature": 0.6, "top_p": 0.95, "reasoning_effort": "high", "max_tokens": 131072}']
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

TEXT_ONLY = ("LitQA2", "SuppQA", "DbQA", "ProtocolQA", "SeqQA", "CloningScenarios")   # FigQA and TableQA need images


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items() if k != "instance"}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def choice_text(choices: list[str], letter):
    """The text of choice `letter` among the Evaluator's "(X) text" lines (None for no parsed answer)."""
    for c in choices:
        if letter and c.startswith(f"({letter}) "):
            return c[len(letter) + 3:]
    return None


class Resumable:
    """The agent's run_task, with each answer kept in `path` as it arrives (at most every 30 s), so a run stopped by its
    job's time limit continues where it was (OFFICIAL_RESUME_DIR) without asking the model again. The Evaluator shuffles
    the choices anew on every run, so the answer is kept as the chosen choice's text and given back as that choice's
    letter in the new order: the official scoring (letter == the ideal's letter; the refusal choice is unsure) is the
    same as if the answer had been given in this run."""

    def __init__(self, agent, path: Path, every: float = 30.0, unanswerable=None):
        self.agent, self.path, self.every = agent, path, every
        self.unanswerable = unanswerable   # labbench's UnanswerableError: the Evaluator scores it unsure (and not correct)
        self.saved = json.loads(path.read_text()) if path.exists() else {}
        self.resumed: list[dict] = []
        self._last = 0.0

    def flush(self):
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.saved, indent=1))
        tmp.replace(self.path)

    async def run_task(self, input):  # noqa: A002
        import time
        key = str(input.id)
        if key in self.saved:
            entry = self.saved[key]
            self.resumed.append({**entry, "id": key, "resumed": True})
            if entry.get("unanswerable") and self.unanswerable:
                raise self.unanswerable(entry["unanswerable"])
            if entry["choice"] is None:
                return None
            letters = [c[1:c.index(")")] for c in input.choices if choice_text(input.choices, c[1:c.index(")")]) == entry["choice"]]
            return letters[0] if letters else None
        try:
            answer = await self.agent.run_task(input)
        except Exception as e:
            if self.unanswerable is None or not isinstance(e, self.unanswerable):
                raise
            self.saved[key] = {"choice": None, "raw_output": None, "unanswerable": str(e)}
            self.flush()
            raise
        raw = next((e["raw_output"] for e in reversed(self.agent.task_buffer) if str(e["id"]) == key), None)
        self.saved[key] = {"choice": choice_text(input.choices, answer), "raw_output": raw}
        if time.monotonic() - self._last >= self.every:
            self.flush()
            self._last = time.monotonic()
        return answer


async def run(a):
    sys.path.insert(0, str(a.checkout))
    import labbench

    evaluator = labbench.Evaluator(labbench.Eval(a.subset))
    if a.limit:
        evaluator.eval_set.instances = evaluator.eval_set.instances[:a.limit]
    agent = labbench.OpenAIZeroShotAgent({"model": a.model, **json.loads(a.request_json)}, use_cot=True, open_answer=False)
    # the agent's AsyncOpenAI keeps openai's 600 s default: a thinking model's reply on a loaded server can take longer, and
    # three timed-out attempts end the whole run (tenacity RetryError). Only the client timeout changes, not the protocol.
    import openai
    agent.client = openai.AsyncOpenAI(timeout=float(os.environ.get("OFFICIAL_REQUEST_TIMEOUT", "21600")))
    # A reply without a final answer (content None: the whole budget went to reasoning) makes the official MCQ parser
    # raise TypeError and end the run; it is scored as the official agent scores an unanswerable question: unsure.
    complete = agent.get_completion

    async def get_completion(*args, **kwargs):
        out = await complete(*args, **kwargs)
        if out is None:
            raise labbench.evaluator.UnanswerableError("the reply has no final answer (content None)")
        return out
    agent.get_completion = get_completion
    task = Resumable(agent, a.out_dir / "answers.partial.json", unanswerable=labbench.evaluator.UnanswerableError)
    results = await evaluator.score_agent(task.run_task, n_threads=a.n_threads)
    task.flush()
    return results, agent.task_buffer + task.resumed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkout", required=True, type=Path)
    ap.add_argument("--subset", required=True, choices=TEXT_ONLY)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-threads", type=int, default=64)
    ap.add_argument("--request-json", default="{}")
    a = ap.parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    results, buffer = asyncio.run(run(a))
    (a.out_dir / "results.json").write_text(json.dumps(jsonable(results), indent=1))
    (a.out_dir / "agent_outputs.json").write_text(json.dumps(jsonable(buffer), indent=1))
    summary = {"benchmark": f"labbench_{a.subset.lower()}", "subset": a.subset,
               "n": len(results.get("results", [])), **{k: v for k, v in results.items() if k.startswith("metrics")}}
    (a.out_dir / "summary.json").write_text(json.dumps(jsonable(summary), indent=1))
    print("OFFICIAL_LABBENCH " + json.dumps(jsonable(summary)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
