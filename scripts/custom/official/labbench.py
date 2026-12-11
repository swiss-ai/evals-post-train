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


async def run(a):
    sys.path.insert(0, str(a.checkout))
    import labbench

    evaluator = labbench.Evaluator(labbench.Eval(a.subset))
    if a.limit:
        evaluator.eval_set.instances = evaluator.eval_set.instances[:a.limit]
    agent = labbench.OpenAIZeroShotAgent({"model": a.model, **json.loads(a.request_json)}, use_cot=True, open_answer=False)
    results = await evaluator.score_agent(agent.run_task, n_threads=a.n_threads)
    return results, agent.task_buffer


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
