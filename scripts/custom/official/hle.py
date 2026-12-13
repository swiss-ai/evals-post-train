"""HLE-Diamond (text-only) with the official HLE scripts, unmodified: centerforaisafety/hle hle_eval/
run_model_predictions.py and run_judge_results.py, from a pinned checkout (scripts/custom/run_official.sh).

Each script is loaded as a module and run through its own main(); only what it cannot be told on its command line is
set from outside, nothing in its logic:
  - the dataset: its `load_dataset(args.dataset, split="test")` gets cais/hle-diamond at a pinned revision and keeps
    the text-only rows (`image` empty), the subset the stem suite reports (the scripts send images otherwise);
  - the client: each script makes one global AsyncOpenAI() at import, read from OPENAI_BASE_URL / OPENAI_API_KEY.
    Predictions talk to the model under test, the judge to the judge server. The prediction client adds the run's
    sampling and thinking settings to every request (the official call sends none: its temperature is commented
    out), as the suite's other runners do;
  - the working directory: both scripts write their JSON into the current directory (the run's --out-dir).
The judge is the official prompt with its structured output (`client.beta.chat.completions.parse`, response_format
= ExtractedAnswer), at the judge server named by --judge-model (the official default is o3-mini-2025-01-31), with
--judge-max-tokens (default 16384, inspect_evals' HLE judge budget) in place of the script's hard-coded 4096. A run where
not every answer was judged exits non-zero and marks its summary incomplete.
Metrics are the official dump_metrics (accuracy over all questions, Wald 95 % half width, calibration error), also
written to summary.json.

  python -m scripts.custom.official.hle --checkout DIR --model M --api-base-url U --judge-model J --judge-base-url V
         --out-dir D [--limit N] [--request-json '{"temperature": 0.6, "extra_body": {...}}'] [--max-tokens N]
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

DATASET = "cais/hle-diamond"
REVISION = "04eeb7efa7e3e4f83a00cbd5ce436a38fd5dda23"


def load_script(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def text_only_loader(revision: str):
    """A stand-in for the scripts' `load_dataset`: the pinned revision, rows without an image."""
    from datasets import load_dataset

    def load(path, split="test", **kwargs):
        ds = load_dataset(path, split=split, revision=revision, **kwargs)
        return ds.filter(lambda row: not (row["image"] or "").strip())
    return load


class _Completions:
    def __init__(self, inner, extra):
        self._inner, self._extra = inner, extra

    async def create(self, **kwargs):
        body = {**(self._extra.get("extra_body") or {}), **(kwargs.pop("extra_body", None) or {})}
        merged = {**{k: v for k, v in self._extra.items() if k != "extra_body"}, **kwargs}
        if body:
            merged["extra_body"] = body
        return await self._inner.create(**merged)


class SamplingClient:
    """An AsyncOpenAI whose chat.completions.create adds the run's request settings."""

    def __init__(self, client, extra):
        self._client = client
        self.chat = SimpleNamespace(completions=_Completions(client.chat.completions, extra))

    def __getattr__(self, name):
        return getattr(self._client, name)


class _JudgeParse:
    def __init__(self, inner, max_tokens):
        self._inner, self._max = inner, max_tokens

    async def parse(self, **kwargs):
        if self._max:
            kwargs["max_completion_tokens"] = self._max
        return await self._inner.parse(**kwargs)


class JudgeClient:
    """An AsyncOpenAI whose beta.chat.completions.parse (the official judge call) gets --judge-max-tokens instead of
    the script's hard-coded max_completion_tokens=4096: a served judge's structured answer can run past 4096 and is
    then lost ("length limit was reached"), as inspect_evals' HLE notes for its 16384 default."""

    def __init__(self, client, max_tokens):
        self._client = client
        self.beta = SimpleNamespace(chat=SimpleNamespace(completions=_JudgeParse(client.beta.chat.completions, max_tokens)))

    def __getattr__(self, name):
        return getattr(self._client, name)


def parse_metrics(text: str) -> dict:
    out = {}
    m = re.search(r"Accuracy: ([\d.]+)% \+/- ([\d.]+)% \| n = (\d+)", text)
    if m:
        out.update(accuracy=float(m.group(1)), ci95=float(m.group(2)), n=int(m.group(3)))
    m = re.search(r"Calibration Error: ([-\d.e]+|nan)", text)
    if m:
        out["calibration_error"] = float(m.group(1))
    return out


def checkpointed(attempt, path: Path, model: str, every: float = 30.0):
    """attempt_question that also keeps each answer in `path` (the official predictions file and entry format)."""
    import time
    pending, last = {}, [0.0]

    def flush():
        saved = json.loads(path.read_text()) if path.exists() else {}
        saved.update(pending)
        tmp = path.with_name(path.name + ".partial")
        tmp.write_text(json.dumps(saved, indent=4))
        os.replace(tmp, path)
        pending.clear()
        last[0] = time.monotonic()

    async def attempt_question(question):
        result = await attempt(question)
        if result is not None:
            unique_id, response, usage = result
            pending[unique_id] = {"model": model, "response": response, "usage": usage}
            if time.monotonic() - last[0] >= every:
                flush()
        return result
    attempt_question.flush = flush
    return attempt_question


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkout", required=True, type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-base-url", required=True)
    ap.add_argument("--api-key", default=os.environ.get("TARGET_API_KEY", "local"))
    ap.add_argument("--judge-model", required=True)
    ap.add_argument("--judge-base-url", required=True)
    ap.add_argument("--judge-api-key", default=os.environ.get("JUDGE_API_KEY_VALUE", "local"))
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=None, help="the scripts' --max_completion_tokens")
    ap.add_argument("--num-workers", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=3, help="runs of each official script, for failed requests (it redoes only those)")
    ap.add_argument("--judge-max-tokens", type=int, default=16384, help="replaces the judge call's hard-coded 4096 (0 keeps it)")
    ap.add_argument("--request-json", default="{}", help="sampling and thinking settings added to each prediction request")
    ap.add_argument("--revision", default=REVISION)
    a = ap.parse_args(argv)

    from openai import AsyncOpenAI

    # the scripts build their AsyncOpenAI() at import (from these variables); it is replaced below, per script
    os.environ.setdefault("OPENAI_API_KEY", a.api_key)
    os.environ.setdefault("OPENAI_BASE_URL", a.api_base_url)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(a.out_dir)
    loader = text_only_loader(a.revision)
    scripts = a.checkout / "hle_eval"

    pred = load_script(scripts / "run_model_predictions.py", "hle_run_model_predictions")
    pred.load_dataset = loader
    pred.client = SamplingClient(AsyncOpenAI(base_url=a.api_base_url, api_key=a.api_key, timeout=21600.0, max_retries=1),
                                 json.loads(a.request_json))
    pred.args = SimpleNamespace(dataset=DATASET, model=a.model, max_completion_tokens=a.max_tokens, temperature=0.0,
                                num_workers=a.num_workers, max_samples=a.limit)
    # The official script writes its predictions file once, after every question of the run is back: a job that hits
    # its time limit would lose them all. Each answer the official attempt_question returns is also written to that
    # file, in the official entry format, at most every 30 s (atomic replace); the official script reads the file on
    # its next run and asks only for the questions without an answer, so a stopped run resumes (OFFICIAL_RESUME_DIR).
    pred.attempt_question = checkpointed(pred.attempt_question, Path(f"hle_{os.path.basename(a.model)}.json"), a.model)
    expected = [row["id"] for row in loader(DATASET, split="test")]
    if a.limit:
        expected = expected[:a.limit]
    expected_set = set(expected)
    predictions = Path(f"hle_{os.path.basename(a.model)}.json")

    def ids(path):
        return set(json.loads(path.read_text())) if path.exists() else set()

    # The official script drops a request that fails and asks again, on its next run, only for the questions without
    # an answer ("You can rerun this script multiple times if there are failed API calls"): run it until every
    # expected question has one, at most --rounds times.
    print(f"predictions: {DATASET}@{a.revision[:8]} text-only ({len(expected)} questions), model {a.model} at "
          f"{a.api_base_url}", flush=True)
    for round_ in range(1, a.rounds + 1):
        pred.main(pred.args)
        missing = expected_set - ids(predictions)
        print(f"predictions round {round_}: {len(expected_set) - len(missing)}/{len(expected)} answered", flush=True)
        if not missing:
            break

    judge = load_script(scripts / "run_judge_results.py", "hle_run_judge_results")
    judge.load_dataset = loader
    judge.client = JudgeClient(AsyncOpenAI(base_url=a.judge_base_url, api_key=a.judge_api_key, timeout=600.0, max_retries=1),
                               a.judge_max_tokens)
    judge.args = SimpleNamespace(dataset=DATASET, predictions=str(predictions), num_workers=a.num_workers,
                                 judge=a.judge_model)
    if a.limit:   # the official metrics divide by every question of the dataset: with --limit, by the ones asked
        full = judge.load_dataset

        def limited(path, split="test", **kwargs):
            return full(path, split=split, **kwargs).select(range(a.limit))
        judge.load_dataset = limited
    judged_file = Path(f"judged_{predictions.name}.json")
    print(f"judging with {a.judge_model} at {a.judge_base_url}", flush=True)
    text = ""
    for round_ in range(1, a.rounds + 1):   # the judge script likewise judges only what is not judged yet
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                judge.main(judge.args)
        except IndexError:
            # the official calib_err bins by 100: with under 100 judged answers it fails after the judgements are
            # saved; the accuracy line is then the official formula over every expected question (not over the judged
            # ones), without a calibration error
            import math
            judged_now = json.loads(judged_file.read_text()) if judged_file.exists() else {}
            n = len(expected)
            acc = round(100 * sum("yes" in v["judge_response"]["correct"] for k, v in judged_now.items() if k in expected_set) / n, 2)
            buf.write(f"Accuracy: {acc}% +/- {round(1.96 * math.sqrt(acc * (100 - acc) / n), 2)}% | n = {n}\n"
                      "Calibration Error: nan (needs 100 judged answers)\n")
        text = buf.getvalue()
        if not (ids(predictions) & expected_set) - ids(judged_file):
            break
    print(text, flush=True)

    predicted, judged = ids(predictions) & expected_set, ids(judged_file) & expected_set
    summary = {"benchmark": "hle_diamond_text_only", "dataset": DATASET, "revision": a.revision, "model": a.model,
               "judge": a.judge_model, "expected": len(expected), "answered": len(predicted), "judged": len(judged),
               **parse_metrics(text)}
    problems = []
    if expected_set - predicted:
        problems.append(f"{len(expected_set - predicted)} of {len(expected)} questions have no answer after {a.rounds} rounds "
                        f"(failed requests): {sorted(expected_set - predicted)[:10]}")
    if predicted - judged:
        problems.append(f"{len(predicted - judged)} answers not judged: {sorted(predicted - judged)[:10]}")
    if summary.get("n") != len(expected):
        problems.append(f"the official metrics divided by n = {summary.get('n')}, not by the {len(expected)} expected questions")
    if problems:
        summary["incomplete"] = "; ".join(problems) + ": the score is not valid"
    Path("summary.json").write_text(json.dumps(summary, indent=1))
    print("OFFICIAL_HLE " + json.dumps(summary), flush=True)
    if problems:
        print(f"OFFICIAL_HLE_INCOMPLETE {summary['incomplete']}", flush=True)
        return 1
    return 0 if "accuracy" in summary else 1


if __name__ == "__main__":
    sys.exit(main())
