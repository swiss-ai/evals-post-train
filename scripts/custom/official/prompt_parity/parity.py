"""Prompt parity: rebuild each captured request with the pinned upstream code alone, on the same question,
and compare the strings exactly. argv: <benchmark> <upstream checkout> <captured requests jsonl>"""
import json, sys, importlib, types, os, zipfile, tempfile
bench, checkout, log = sys.argv[1], sys.argv[2], sys.argv[3]
REPLY = "Explanation: stub\nAnswer: A\nConfidence: 50%\nThe correct answer is (A)\n[ANSWER]A[/ANSWER]\n```python\ndef stub():\n    return 0\n```"
reqs = [json.loads(l)["body"] for l in open(log)]
def check(name, got, want):
    ok = got == want
    print(f"{bench} {name}: {'IDENTICAL' if ok else 'DIFFERENT'}")
    if not ok:
        import difflib; print("\n".join(list(difflib.unified_diff(want.splitlines(), got.splitlines(), "upstream", "captured", lineterm=""))[:30]))
    return ok
if bench == "gpqa_diamond":
    sys.path.insert(0, f"{checkout}/baselines")
    import utils
    tmp = tempfile.mkdtemp()
    with zipfile.ZipFile(f"{checkout}/dataset.zip") as z:
        open(f"{tmp}/d.csv", "wb").write(z.read("dataset/gpqa_diamond.csv", pwd=b"deserted-untie-orchid"))
    ex = utils.load_examples(f"{tmp}/d.csv", seed=0)[0]
    p1 = utils.base_prompt(ex) + "\nLet's think step by step: "
    p2 = p1 + f"{REPLY}\n\nBased on the above, what is the single, most likely answer choice? Answer in the format \"The correct answer is (insert answer here)\"."
    src = open(f"{checkout}/baselines/utils.py").read(); sysmsg = "You are a very intelligent assistant, who follows instructions directly."
    assert sysmsg in src
    check("system message", reqs[0]["messages"][0]["content"], sysmsg)
    check("reasoning call (user)", reqs[0]["messages"][1]["content"], p1)
    check("answer call (user)", reqs[1]["messages"][1]["content"], p2)
elif bench == "hle_diamond":
    sys.path.insert(0, f"{checkout}/hle_eval"); os.environ.setdefault("OPENAI_API_KEY", "x")
    pred = importlib.import_module("run_model_predictions"); judge = importlib.import_module("run_judge_results")
    pred.args = types.SimpleNamespace(model="stub")
    from datasets import load_dataset
    ds = load_dataset("cais/hle-diamond", split="test", revision="04eeb7efa7e3e4f83a00cbd5ce436a38fd5dda23")
    q = next(r for r in ds if not (r["image"] or "").strip())
    want = pred.format_message(q)
    check("prediction messages", json.dumps(reqs[0]["messages"]), json.dumps(want))
    check("judge prompt", reqs[1]["messages"][0]["content"], judge.JUDGE_PROMPT.format(question=q["question"], correct_answer=q["answer"], response=REPLY))
elif bench == "labbench_litqa2":
    sys.path.insert(0, checkout)
    import labbench
    from labbench.zero_shot import MCQ_INSTRUCT_TEMPLATE, COT_PROMPT
    from labbench.zero_shot import post_process_prompts
    ev = labbench.Evaluator(labbench.Eval("LitQA2")); inst = ev.eval_set.instances[0][1]
    got = reqs[0]["messages"][0]["content"]
    # the Evaluator shuffles the choices anew on each run: take their order from the captured prompt, check the set
    opts = [l for l in got.split("Options:\n", 1)[1].split("\n\n", 1)[0].split("\n")]
    shown = sorted(o.split(") ", 1)[1] for o in opts)
    expected = sorted([inst.ideal, *inst.distractors, "Insufficient information to answer the question"])
    print(f"{bench} choice set (question's choices + refusal option): {'IDENTICAL' if shown == expected else 'DIFFERENT'}")
    want = post_process_prompts(MCQ_INSTRUCT_TEMPLATE.format(question=inst.question, cot="\n" + COT_PROMPT, answers="\n".join(opts)))
    check("prompt", got, want)
