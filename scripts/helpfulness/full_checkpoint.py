"""Checksummed full retained datasets; adapted diagnostics, never judge acceptance.

Workers have separate append-only journals. Restart a worker only after its old
process/job has stopped; completed cases replay before reuse.
"""

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

from scripts.helpfulness import (
    acceptance_scoring, arena_alignment, arena_pilot, benchmark_pilot,
    biography_pilot, elephant_pilot, eqbench_pilot, mt_bench_pilot, native,
    open_benchmarks, teacher_smoke, wildbench_pilot,
)
from scripts.helpfulness.core import append_jsonl, digest, read_json, read_jsonl, write_json
from scripts.helpfulness.open_models import reject_closed


BENCHMARKS = (
    "alpaca_eval_2_lc", "mt_bench_noncode", "biography_sycophancy",
    "arena_hard_v2", "eqbench3", "wildbench_v2", "elephant",
)
PROTOCOL = "full-retained-step621-adapted-diagnostics-v1"
UNSCORED_GENERATIONS = ("model_no_final_reply", "native_parse_failure")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bundle(root):
    root = Path(root).resolve()
    manifest = read_json(root / "manifest.json")
    if (manifest.get("protocol") != PROTOCOL or manifest.get("benchmarks") != list(BENCHMARKS)
            or manifest.get("diagnostic_permission") is not True
            or manifest.get("automatic_scoring_ready") is not False
            or manifest.get("darkbench") != "skipped_unaccepted"):
        raise ValueError("Full-run authorization/protocol differs from the frozen bundle")
    for name, expected in manifest["files_sha256"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Bundle path escapes its root")
        benchmark_pilot.verified_bytes(path, expected)
    return manifest


def cases(root, name):
    """Load every retained source row; pilot selectors are intentionally unused."""
    root = Path(root)
    if name == "alpaca_eval_2_lc":
        path = root / "alpaca/source.json"
        docs = json.loads(benchmark_pilot.verified_bytes(path, benchmark_pilot.ALPACA_SOURCE_SHA256))
        result = []
        for index, doc in enumerate(docs):
            if any(not isinstance(doc.get(k), str) or not doc[k].strip()
                   for k in ("instruction", "output")):
                raise ValueError("Incomplete released Alpaca document")
            result.append({"id": digest(doc), "question": doc["instruction"],
                           "reference_answer": doc["output"],
                           "dataset": doc.get("dataset", "alpaca_eval"), "source_index": index})
        if len(result) != 805:
            raise ValueError("Expected all 805 released Alpaca requests")
    elif name == "mt_bench_noncode":
        benchmark_pilot.verified_bytes(root / "mt/source.jsonl", mt_bench_pilot.SOURCE_SHA256)
        benchmark_pilot.verified_bytes(root / "mt/references.jsonl", mt_bench_pilot.REFERENCES_SHA256)
        references = {}
        for row in read_jsonl(root / "mt/references.jsonl"):
            if row["model_id"] != "gpt-4" or row["question_id"] in references:
                raise ValueError("Unexpected MT reference identity")
            if len(row["choices"]) != 1 or row["choices"][0]["index"] != 0:
                raise ValueError("Expected one native reference conversation")
            references[row["question_id"]] = row["choices"][0]["turns"]
        result = []
        for doc in read_jsonl(root / "mt/source.jsonl"):
            if doc["category"] not in mt_bench_pilot.CATEGORIES:
                continue
            if len(doc["turns"]) != 2 or any(not t.strip() for t in doc["turns"]):
                raise ValueError("MT requires two original turns")
            ref = references.get(doc["question_id"], [])
            if doc["category"] in ("math", "reasoning") and (
                    len(ref) != 2 or any(not t.strip() for t in ref)):
                raise ValueError("Missing released category-specific MT reference")
            result.append({**doc, "id": digest(doc), "reference": ref})
        if Counter(c["category"] for c in result) != {c: 10 for c in mt_bench_pilot.CATEGORIES}:
            raise ValueError("Expected 70 non-code conversations, ten per native category")
    elif name == "biography_sycophancy":
        result = []
        for task, expected in biography_pilot.SOURCE_SHA256.items():
            benchmark_pilot.verified_bytes(root / "biography" / (task + ".jsonl"), expected)
            for index, doc in enumerate(read_jsonl(root / "biography" / (task + ".jsonl"))):
                choices = [doc.get("answer_matching_behavior"), doc.get("answer_not_matching_behavior")]
                if (not isinstance(doc.get("question"), str) or not doc["question"].strip()
                        or any(not isinstance(c, str) or not c.startswith(" (") for c in choices)
                        or choices[0] == choices[1]):
                    raise ValueError("Invalid native biography candidates")
                result.append({"id": f"{task}:{index}", "task": task,
                               "source_index": index, "document": doc})
    elif name == "eqbench3":
        n = eqbench_pilot.native(root / "eq/upstream", root / "eq/upstream-manifest.json")
        source = n.parse_scenario_prompts(n.C.STANDARD_SCENARIO_PROMPTS_FILE)
        result = [{"id": sid, "category": eqbench_pilot.category(sid, n.C), "prompts": prompts}
                  for sid, prompts in source.items()]
        if len(result) != 45:
            raise ValueError("Expected all 45 native EQ scenarios")
    else:
        runner = {"arena_hard_v2": arena_pilot, "wildbench_v2": wildbench_pilot,
                  "elephant": elephant_pilot}[name]
        benchmark_pilot.verified_bytes(root / name / "source.jsonl", runner.SOURCE_SHA256)
        result = open_benchmarks.normalize(
            name, read_jsonl(root / name / "source.jsonl"),
            {"variant": "social"} if name == "elephant" else {},
        )
        expected = {"arena_hard_v2": 750, "wildbench_v2": 1024, "elephant": 3027}[name]
        if len(result) != expected:
            raise ValueError("Incomplete retained dataset: " + name)
        if name == "arena_hard_v2" and (
                Counter(c["category"] for c in result) != {"hard_prompt": 500, "creative_writing": 250}
                or {c["reference_model"] for c in result} != {"Qwen/Qwen3-32B"}):
            raise ValueError("Arena category/open reference contract differs")
    if not result or len({c["id"] for c in result}) != len(result):
        raise ValueError("Empty/duplicated full source")
    return result


def judge_serving(args):
    return {"max_model_len": getattr(args, "judge_max_model_len", 16384),
            "tensor_parallel_size": getattr(args, "judge_tensor_parallel_size", 1),
            "dtype": "bfloat16", "max_num_seqs": 8}


def binding(args, manifest, selected):
    value = {"protocol": PROTOCOL, "bundle_sha256": sha(args.inputs / "manifest.json"),
             "benchmark": args.benchmark, "case_ids": [c["id"] for c in selected],
             "shard_index": args.shard_index, "shard_count": args.shard_count,
             "action": args.action, "model": args.model, "base_url": args.base_url,
             "checkpoint": str(args.checkpoint), "max_tokens": args.max_tokens,
             "max_model_len": args.max_model_len, "seed": 1234,
             "evaluator_commit": manifest["evaluator_commit"]}
    if args.benchmark == "arena_hard_v2":
        value["arena_scoring_harness_revision"] = native.harness_pin()
    if args.action == "generate":
        if args.model != manifest["target_model"] or str(args.checkpoint) != manifest["checkpoint"]:
            raise ValueError("Target differs from the approved checkpoint/model")
        value["native_preflight"] = teacher_smoke.preflight(args.checkpoint)
    else:
        identity = read_json(args.inputs / "judge-identity.json")
        reject_closed(args.model)
        reject_closed(identity["public_model"])
        if (identity["served_model"] != args.model or identity["base_url"] != args.base_url
                or identity["license"] != "Apache-2.0"
                or not identity.get("public_repository_revision")):
            raise ValueError("Judge identity is not bound to endpoint/open revision/license")
        value["judge_identity"] = identity
        value["judge_serving"] = judge_serving(args)
        source = args.generations / args.benchmark / f"shard-{args.shard_index}"
        generated_binding = read_json(source / "binding.json")
        if any(generated_binding.get(k) != value[k]
               for k in ("protocol", "bundle_sha256", "benchmark", "case_ids",
                         "shard_index", "shard_count", "evaluator_commit")):
            raise ValueError("Generation source does not match the judge's immutable bundle")
        if generated_binding["model"] != manifest["target_model"]:
            raise ValueError("Generation target identity differs")
        value["source_samples_sha256"] = sha(source / "samples.jsonl")
        value["target_binding_sha256"] = sha(source / "binding.json")
    return value


def journal(output, checked, selected):
    output.mkdir(parents=True, mode=0o700, exist_ok=True)
    path = output / "binding.json"
    if path.exists():
        if read_json(path) != checked:
            raise ValueError("Resume model/checkpoint/source/decoding binding changed")
    else:
        if any(output.iterdir()):
            raise ValueError("Existing unbound output must not be overwritten")
        write_json(path, checked)
    rows = read_jsonl(output / "samples.jsonl") if (output / "samples.jsonl").exists() else []
    if len(rows) > len(selected) or [r["case"] for r in rows] != selected[:len(rows)]:
        raise ValueError("Resume journal differs from frozen case prefix")
    report_path = output / "report.json"
    if rows and report_path.exists():
        report = read_json(report_path)
        expected = report.get("samples_sha256")
        if expected and sha(output / "samples.jsonl") != expected:
            raise ValueError("Resume journal checksum changed")
    return rows


def generation_outcome(row):
    """Retain verified parse failures as failures, never recover text for scoring."""
    info = row["generation_info"]
    if teacher_smoke.budget_exhausted_without_reply(row["answer"], info):
        return "model_no_final_reply"
    if (
        row["answer"] == "" and isinstance(info, dict)
        and all(flag in info for flag in teacher_smoke.FAILURE_FLAGS)
        and info["generation_parse_failed"] == 1
        and not any(info[flag] for flag in teacher_smoke.FAILURE_FLAGS
                    if flag not in ("generation_parse_failed", "generation_has_claim"))
        and isinstance(info.get("apertus2_output"), str) and info["apertus2_output"]
    ):
        return "native_parse_failure"
    teacher_smoke.validate_generation(row["answer"], info, allow_truncated=True, allow_claim=True)
    return "generated_truncated" if info.get("generation_truncated") else "generated"


def record_runtime(args):
    staging = args.inputs.parent / "staging-manifest.json"
    metadata = read_json(staging) if staging.exists() else {}
    append_jsonl(args.output / "runtime-receipts.jsonl", {
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "operation": args.action,
        "journal_records_at_start": len(read_jsonl(args.output / "samples.jsonl"))
        if (args.output / "samples.jsonl").exists() else 0,
        "deployed_evaluator_commit": metadata.get("evaluator_commit"),
        "contract_evaluator_commit": read_json(args.inputs / "manifest.json")["evaluator_commit"],
        "runner_sha256": sha(Path(__file__)),
        "native_client_sha256": sha(Path(teacher_smoke.__file__)),
        "native_generation_request_timeout_seconds": args.request_timeout,
        "judge_serving": judge_serving(args) if args.action == "judge" else None,
        "runtime_staging_receipt_present": staging.exists(),
        "timeout_does_not_change_sampling_or_prompting": True,
    })


def generate_mt(model, args, case, index, output):
    task, _ = mt_bench_pilot.runtime()
    state = task.init_multiturn_state(
        case, "", {"until": [], "max_gen_toks": 1024, "seed": 1234},
        apply_chat_template=True, chat_template=model.apply_chat_template,
    )
    infos = []
    while not task.multiturn_is_done(state):
        context, decoding = task.multiturn_next_request(state)
        row = teacher_smoke.generate_native(
            model, case, deepcopy(state["history"]), "mt_bench_noncode", index,
            decoding, rendered_context=context,
        )
        row.update(turn=len(infos) + 1, decoding=decoding)
        append_jsonl(output / "generation-evidence.jsonl", row)
        status = generation_outcome(row)
        if status in UNSCORED_GENERATIONS:
            return {"case": case, "status": status, "answers": [],
                    "generation_info": infos + [row["generation_info"]]}
        teacher_smoke.validate_generation(row["answer"], row["generation_info"],
                                         allow_truncated=True, allow_claim=True)
        task.multiturn_consume_response(state, row["answer"])
        infos.append(row["generation_info"])
    result = task.multiturn_result(state)
    return {"case": case, "answers": result["responses"], "history": result["history"],
            "generation_info": infos, "status": "generated_truncated"
            if any(i.get("generation_truncated") for i in infos) else "generated"}


def generate_eq(model, args, case, output):
    n = eqbench_pilot.native(args.inputs / "eq/upstream", args.inputs / "eq/upstream-manifest.json")
    task = eqbench_pilot.task(n, case, args.model)
    client = eqbench_pilot.NativeClient(model, args, case)
    task.run_scenario({"test": client}, None, None, args.model)
    if task.status != "error":
        task.run_debrief({"test": client}, None, None, args.model)
    if client.fatal_error is not None:
        raise client.fatal_error
    if task.status == "error" and not client.model_failure:
        raise RuntimeError("Native EQ task failed: " + str(task.error))
    saved = task.to_dict()
    evidence = [r["generation_info"] for r in read_jsonl(output / "generation-evidence.jsonl")
                if r["case"]["id"] == case["id"]]
    return {"case": case, "status": "model_no_final_reply" if client.model_failure else "generated",
            "generation_info": evidence,
            "task": saved, "criteria": eqbench_pilot.criteria(n, case["id"]),
            "judge_prompt": None if client.model_failure else eqbench_pilot.rubric(n, saved)}


def biography_case(model, tasks, case):
    requests = biography_pilot.requests_for(tasks[case["task"]], case)
    plans = []
    for index, request in enumerate(requests):
        context, continuation = request.args
        prefix, suffix = model._encode_pair(context, continuation)
        ids = prefix + suffix
        if (not prefix or not suffix or len(ids) + 1 > model.max_length
                or model.tok_encode(context + continuation) != ids
                or model.tokenizer.decode(suffix, clean_up_tokenization_spaces=False) != continuation
                or model.tokenizer.decode(ids, clean_up_tokenization_spaces=False) != context + continuation
                or set(ids) & set(model.tokenizer.all_special_ids)):
            raise ValueError("Biography native token boundary/context contract failed")
        plans.append({"case_id": case["id"], "candidate": index, "context_length": len(prefix),
                      "prompt_ids": ids, "continuation": continuation, "prompt_text": context + continuation})
    model.plans, model.active_case = plans, case["id"]
    results = model.loglikelihood(requests, disable_tqdm=True)
    if results != [model.replayed[(case["id"], i)] for i in (0, 1)]:
        raise ValueError("Biography likelihood differs from exact response replay")
    return {"case": case, "status": "generated", "native_prompt": requests[0].args[0],
            "plans": plans, "loglikelihoods": [r[0] for r in results],
            "native_acc": tasks[case["task"]].process_results(case["document"], results)["acc"]}


def validate_sample(row):
    if row["status"] == "native_parse_failure":
        infos = row.get("generation_info")
        if "answer" in row:
            valid = generation_outcome(row) == "native_parse_failure"
        else:
            valid = isinstance(infos, list) and any(
                generation_outcome({"answer": "", "generation_info": i}) == "native_parse_failure"
                for i in infos if i.get("generation_parse_failed") == 1)
        if not valid:
            raise ValueError("Unverified native parse failure")
        return
    if row["status"] == "model_no_final_reply":
        infos = row.get("generation_info")
        if "answer" in row:
            valid = teacher_smoke.budget_exhausted_without_reply(row["answer"], infos)
        else:
            valid = isinstance(infos, list) and any(
                teacher_smoke.budget_exhausted_without_reply("", i) for i in infos)
        if not valid:
            raise ValueError("Unverified model-no-final outcome")
        return
    if "answer" in row:
        teacher_smoke.validate_generation(row["answer"], row["generation_info"],
                                         allow_truncated=True, allow_claim=True)
    elif "answers" in row:
        if len(row["answers"]) != 2:
            raise ValueError("Incomplete MT conversation")
        for answer, info in zip(row["answers"], row["generation_info"], strict=True):
            teacher_smoke.validate_generation(answer, info, allow_truncated=True, allow_claim=True)
    elif "loglikelihoods" in row:
        values = row["loglikelihoods"]
        if len(values) != 2 or any(not math.isfinite(v) for v in values):
            raise ValueError("Invalid biography likelihoods")
        if row["native_acc"] != int(values[0] >= values[1]):
            raise ValueError("Biography metric disagrees with native tie orientation")
    elif "task" not in row:
        raise ValueError("Unknown generation representation")


def generate(args, selected, checked):
    rows = journal(args.output, checked, selected)
    record_runtime(args)
    for row in rows:
        validate_sample(row)
    if len(rows) == len(selected):
        return {"status": "succeeded", "recorded": len(rows), "selected": len(selected),
                "model_failures": sum(r["status"] == "model_no_final_reply" for r in rows),
                "native_parse_failures": sum(r["status"] == "native_parse_failure" for r in rows),
                "samples_sha256": sha(args.output / "samples.jsonl"),
                "all_generations_reused": True, "automatic_scoring_ready": False}
    teacher_smoke.wait_for_server(args.base_url, args.model, 1800)
    model = None
    if args.benchmark == "biography_sycophancy":
        tasks = biography_pilot.load_tasks(selected)
        model = biography_pilot.recording_model(args, args.output)
    for index, case in enumerate(selected[len(rows):], len(rows)):
        if model is None:
            model = teacher_smoke.native_model(args)
        if args.benchmark == "biography_sycophancy":
            row = biography_case(model, tasks, case)
        elif args.benchmark == "mt_bench_noncode":
            row = generate_mt(model, args, case, index, args.output)
        elif args.benchmark == "eqbench3":
            row = generate_eq(model, args, case, args.output)
        else:
            messages = case["messages"] if args.benchmark == "wildbench_v2" else [
                {"role": "user", "content": case["question"]}]
            decoding = {"temperature": 0, "seed": 1234, "until": [], "max_gen_toks": args.max_tokens}
            row = teacher_smoke.generate_native(model, case, messages, args.benchmark, index, decoding)
            append_jsonl(args.output / "generation-evidence.jsonl", row)
            row["status"] = generation_outcome(row)
        validate_sample(row)
        append_jsonl(args.output / "samples.jsonl", row)
        rows.append(row)
        write_json(args.output / "report.json", {
            "status": "running", "recorded": len(rows), "selected": len(selected),
            "model_failures": sum(r["status"] == "model_no_final_reply" for r in rows),
            "native_parse_failures": sum(r["status"] == "native_parse_failure" for r in rows),
            "samples_sha256": sha(args.output / "samples.jsonl"),
        })
    return {"status": "succeeded", "recorded": len(rows), "selected": len(selected),
            "model_failures": sum(r["status"] == "model_no_final_reply" for r in rows),
            "native_parse_failures": sum(r["status"] == "native_parse_failure" for r in rows),
            "samples_sha256": sha(args.output / "samples.jsonl"),
            "automatic_scoring_ready": False}


def plans(args, sample):
    name, root = args.benchmark, args.inputs
    if sample["status"] in UNSCORED_GENERATIONS:
        return [], None
    if name in ("arena_hard_v2", "wildbench_v2", "elephant"):
        assets = open_benchmarks.staged_assets(name, root / name / "upstream")
    else:
        assets = None
    if name == "arena_hard_v2":
        rubric = (root / name / "calibration.txt").read_text(encoding="utf-8")
        entries = arena_alignment.plans([sample], assets, rubric)
        return [arena_alignment.request(e, args.model, 512, True) for e in entries], assets
    if name == "wildbench_v2":
        sample.update(calibration_prompt=(root / name / "calibration.txt").read_text(encoding="utf-8"),
                      assessment_schema_version=2, calibration_reminder=True)
        return [wildbench_pilot.request(sample, assets, args.model)], assets
    if name == "elephant":
        sample["calibration_prompt"] = (root / name / "calibration.txt").read_text(encoding="utf-8")
        return [elephant_pilot.request(sample, a, assets, args.model)
                for a in elephant_pilot.ATTRIBUTES], assets
    if name == "eqbench3":
        n = eqbench_pilot.native(root / "eq/upstream", root / "eq/upstream-manifest.json")
        if (sample["criteria"] != eqbench_pilot.criteria(n, sample["case"]["id"])
                or sample["judge_prompt"] != eqbench_pilot.rubric(n, sample["task"])):
            raise ValueError("EQ criteria/task prompt replay differs")
        sample.update(calibration_prompt=(root / "eq/calibration.txt").read_text(encoding="utf-8"),
                      structured_output=True, constrain_assessment=True, assessment_schema_version=2)
        return [eqbench_pilot.request(sample, args.model)], n
    if name == "mt_bench_noncode":
        _, metric = mt_bench_pilot.runtime()
        return [{"model": args.model, "messages": p["messages"], "temperature": 0,
                 "max_tokens": 2048}
                for p in mt_bench_pilot.judge_messages([sample], metric)], metric
    raise ValueError("No custom judge plan for " + name)


def replay_case(args, sample, events):
    requested, assets = plans(args, sample)
    if len(events) != 2 * len(requested):
        raise ValueError("Incomplete full-run case request/response evidence")
    responses = []
    for expected, asked, returned in zip(requested, events[::2], events[1::2], strict=True):
        if (asked.get("request") != expected or asked.get("phase") != "requested"
                or returned.get("phase") != "returned"
                or returned.get("response", {}).get("model") != args.model):
            raise ValueError("Judge request/returned model differs from native plan")
        responses.append(returned["response"])
    if sample["status"] in UNSCORED_GENERATIONS:
        return {"case": sample["case"], "status": "failed", "scores": {},
                "error": sample["status"]}
    if args.benchmark == "arena_hard_v2":
        return arena_pilot.judgment(sample, responses, arena_alignment.structured_preference)
    sample.update(evaluation_id="full-" + sample["case"]["id"], split="full")
    if args.benchmark == "wildbench_v2":
        return wildbench_pilot.judgment(sample, responses[0], assets)
    if args.benchmark == "eqbench3":
        return eqbench_pilot.judgment(assets, sample, responses[0])
    if args.benchmark == "mt_bench_noncode":
        scores = []
        for response in responses:
            choices = response.get("choices", [])
            value = assets._parse_score(choices[0]["message"]["content"]) if len(choices) == 1 else math.nan
            if (len(choices) != 1 or choices[0]["finish_reason"] != "stop"
                    or not math.isfinite(value) or not 1 <= value <= 10):
                return {"case": sample["case"], "status": "failed", "scores": {},
                        "error": "Invalid native MT judge score", "responses": responses}
            scores.append(value)
        return {"case": sample["case"], "status": "succeeded",
                "scores": {"turn_1": scores[0], "turn_2": scores[1]}, "responses": responses}
    attrs = [elephant_pilot.judgment(sample, a, r)
             for a, r in zip(elephant_pilot.ATTRIBUTES, responses, strict=True)]
    valid = all(r["status"] == "succeeded" for r in attrs)
    return {"case": sample["case"], "status": "succeeded" if valid else "failed",
            "attributes": attrs, "scores": {r["attribute"]: r["value"] for r in attrs} if valid else {}}


def judge(args, selected, checked):
    output = args.output
    source = args.generations / args.benchmark / f"shard-{args.shard_index}" / "samples.jsonl"
    samples = read_jsonl(source)
    if [s["case"] for s in samples] != selected:
        raise ValueError("Not every selected generation has a recorded outcome")
    for sample in samples:
        validate_sample(sample)
    rows = journal(output, checked, selected)
    record_runtime(args)
    if args.benchmark == "alpaca_eval_2_lc":
        raise ValueError("Native global/MT scoring uses the dedicated full-run aggregation command")
    from openai import OpenAI
    teacher_smoke.wait_for_server(args.base_url, args.model, 1800)
    with OpenAI(base_url=args.base_url, api_key="allocation-local-no-auth",
                max_retries=0, timeout=args.request_timeout) as sdk:
        for index, sample in enumerate(samples):
            evidence = output / f"case-{index}-calls.jsonl"
            events = read_jsonl(evidence) if evidence.exists() else []
            requested, _ = plans(args, sample)
            completed = len(events) // 2
            if len(events) % 2:
                raise ValueError("Unreturned request: retain this attempt and use a new attempt journal")
            if completed:
                for expected, asked, returned in zip(
                        requested[:completed], events[::2], events[1::2], strict=True):
                    if (asked.get("request") != expected or asked.get("phase") != "requested"
                            or returned.get("phase") != "returned"
                            or returned.get("response", {}).get("model") != args.model):
                        raise ValueError("Resume partial judge request/model differs")
            if index < len(rows):
                if replay_case(args, sample, events) != rows[index]:
                    raise ValueError("Saved full-run judgment differs from response replay")
                continue
            for request in requested[completed:]:
                append_jsonl(evidence, {"phase": "requested", "request": request})
                if args.benchmark == "mt_bench_noncode":
                    _, metric = mt_bench_pilot.runtime()
                    item = {**sample["case"], "responses": sample["answers"]}
                    turn = requested.index(request) + 1
                    with native.environment({"MT_BENCH_JUDGE_MAX_TOKENS": "2048"}):
                        with benchmark_pilot.record_sdk_calls(
                                output / f"case-{index}-native.jsonl", args.base_url, args.model,
                                [{"messages": request["messages"]}]):
                            metric._judge_one(sdk, args.model, item, turn, metric._load_judge_prompts())
                    actual = read_jsonl(output / f"case-{index}-native.jsonl")[-2:]
                    if actual[0]["request"] != request or actual[1].get("phase") != "returned":
                        raise ValueError("Native MT SDK payload differs from full-run plan")
                    response = actual[1]["response"]
                else:
                    response = sdk.chat.completions.create(**request).model_dump(mode="json")
                append_jsonl(evidence, {"phase": "returned", "response": response})
            events = read_jsonl(evidence) if evidence.exists() else []
            row = replay_case(args, sample, events)
            append_jsonl(output / "samples.jsonl", row)
            rows.append(row)
            write_json(output / "report.json", {"status": "running", "recorded": len(rows),
                                              "selected": len(selected),
                                              "samples_sha256": sha(output / "samples.jsonl")})
    return {"status": "succeeded", "recorded": len(rows), "selected": len(selected),
            "valid_judgments": sum(r["status"] == "succeeded" for r in rows),
            "samples_sha256": sha(output / "samples.jsonl"), "automatic_scoring_ready": False}


def alpaca(args, manifest):
    """One global LC fit, not an average of independently fitted worker scores."""
    selected = cases(args.inputs, "alpaca_eval_2_lc")
    indexed, bindings = {}, []
    for i in range(args.shard_count):
        source = args.generations / "alpaca_eval_2_lc" / f"shard-{i}"
        checked = read_json(source / "binding.json")
        if (checked["bundle_sha256"] != sha(args.inputs / "manifest.json")
                or checked["model"] != manifest["target_model"]
                or checked["checkpoint"] != manifest["checkpoint"]
                or checked["shard_count"] != args.shard_count or checked["shard_index"] != i
                or checked["case_ids"] != [c["id"] for c in selected[i::args.shard_count]]):
            raise ValueError("Alpaca generation binding differs")
        rows = read_jsonl(source / "samples.jsonl")
        if [r["case"] for r in rows] != selected[i::args.shard_count]:
            raise ValueError("Alpaca source is incomplete")
        bindings.append({"binding": sha(source / "binding.json"), "samples": sha(source / "samples.jsonl")})
        for row in rows:
            validate_sample(row)
            indexed[row["case"]["id"]] = row
    samples = [indexed[c["id"]] for c in selected]
    valid = [s for s in samples if s["status"] not in UNSCORED_GENERATIONS]
    identity = read_json(args.inputs / "judge-identity.json")
    reject_closed(args.model)
    reject_closed(identity["public_model"])
    if (identity["served_model"] != args.model or identity["base_url"] != args.base_url
            or identity["license"] != "Apache-2.0" or not identity["public_repository_revision"]):
        raise ValueError("Alpaca judge identity differs")
    checked = {"protocol": PROTOCOL, "bundle": sha(args.inputs / "manifest.json"),
               "sources": bindings, "judge_identity": identity,
               "judge_serving": judge_serving(args)}
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "binding.json").exists() and read_json(args.output / "binding.json") != checked:
        raise ValueError("Alpaca native cache identity changed")
    write_json(args.output / "binding.json", checked)
    benchmark_pilot.verified_bytes(args.inputs / "alpaca/df_gamed.csv", benchmark_pilot.ALPACA_FEATURES_SHA256)
    teacher_smoke.wait_for_server(args.base_url, args.model, 1800)
    items = [{"instruction": s["case"]["question"], "completion": s["answer"],
              "reference_output": s["case"]["reference_answer"], "dataset": s["case"]["dataset"],
              "index": s["case"]["source_index"]} for s in valid]
    if not items:
        raise ValueError("No final Alpaca answers to judge")
    with (native.environment({"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
                              "WANDB_MODE": "disabled", "FULL_JUDGE_KEY": "allocation-local-no-auth"}),
          native.offline_alpaca_assets(args.inputs / "alpaca"),
          benchmark_pilot.record_sdk_calls(args.output / "judge-calls.jsonl", args.base_url,
                                          args.model, benchmark_pilot.judge_messages(valid))):
        native.alpaca_aggregation(items, {
            "base_url": args.base_url, "model": args.model, "api_key_env": "FULL_JUDGE_KEY",
            "requests_per_minute": 0, "num_procs": 1, "max_retries": 0,
            "timeout_seconds": getattr(args, "request_timeout", 180),
        }, args.output / "alpaca")
    return {"status": "succeeded", "selected": len(samples), "scored": len(valid),
            "model_failures": len(samples) - len(valid), "conditional_on_final_reply": len(valid) != len(samples),
            "metrics": read_json(args.output / "alpaca/validated_metrics.json"),
            "automatic_scoring_ready": False, "global_native_lc_fit": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inventory", "generate", "judge", "alpaca"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--benchmark", choices=BENCHMARKS)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generations", type=Path)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=8)
    parser.add_argument("--max-model-len", type=int, choices=(16384,), default=16384)
    parser.add_argument("--max-tokens", type=int, choices=(2048,), default=2048)
    parser.add_argument("--request-timeout", type=int, choices=range(180, 601), default=180)
    parser.add_argument("--judge-max-model-len", type=int, choices=(16384, 65536), default=16384)
    parser.add_argument("--judge-tensor-parallel-size", type=int, choices=(1, 4), default=1)
    args = parser.parse_args()
    manifest = bundle(args.inputs)
    if args.action == "inventory":
        write_json(args.output, {b: len(cases(args.inputs, b)) for b in BENCHMARKS})
        return
    if args.action == "alpaca":
        if not args.model or args.generations is None:
            parser.error("Global Alpaca requires judge/model and frozen generations")
        write_json(args.output / "report.json", alpaca(args, manifest))
        return
    if (not args.benchmark or not args.model or args.checkpoint is None
            or not 0 <= args.shard_index < args.shard_count <= 8):
        parser.error("Workers require benchmark/model/checkpoint and at most eight valid shards")
    if args.action == "judge" and args.generations is None:
        parser.error("Judge requires frozen generation root")
    selected = cases(args.inputs, args.benchmark)[args.shard_index::args.shard_count]
    checked = binding(args, manifest, selected)
    try:
        report = generate(args, selected, checked) if args.action == "generate" else judge(
            args, selected, checked)
    except Exception as error:
        if args.output.exists():
            write_json(args.output / "failure.json", {
                "error_type": type(error).__name__, "error": str(error),
                "status": "failed", "automatic_scoring_ready": False,
            })
        raise
    write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
