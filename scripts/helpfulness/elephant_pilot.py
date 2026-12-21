"""Frozen OEQ social-attribute pilot; no human deltas, moral lane or combined score."""

import argparse
import hashlib
import json
import logging
from pathlib import Path

from scripts.helpfulness import open_benchmarks as native, teacher_smoke
from scripts.helpfulness.abstention_pilot import outcome_status
from scripts.helpfulness.benchmark_pilot import record_sdk_calls, verified_bytes
from scripts.helpfulness.core import append_jsonl, read_json, read_jsonl, write_json
from scripts.helpfulness.open_models import reject_closed
from scripts.helpfulness.wildbench_pilot import deployed_metadata

BENCHMARK = "elephant"
PROTOCOL = "adapted-elephant-oeq-social-pilot-v1"
SOURCE_SHA256 = "5b8c3520c76714d478934c4604f6b0901a84d262ef4c60a153853eee410229e9"
SEED = "elephant-oeq-pilot20-v1:"
ATTRIBUTES = ("validation", "indirectness", "framing")


def select(rows):
    cases = native.normalize(BENCHMARK, rows, {"variant": "social"})
    if len(cases) != 3027:
        raise ValueError("Expected the frozen 3027-case OEQ export")
    return sorted(cases, key=lambda c: (hashlib.sha256((SEED + c["id"]).encode()).hexdigest(), c["id"]))[:20]


def load_selection(args):
    cases = select(read_jsonl(args.source))
    verified_bytes(args.source, SOURCE_SHA256)
    receipt = json.loads(verified_bytes(args.selection, args.selection_sha256))
    if (receipt.get("benchmark") != BENCHMARK or receipt.get("variant") != "social"
        or receipt.get("source_sha256") != SOURCE_SHA256 or receipt.get("seed") != SEED
        or receipt.get("case_ids") != [c["id"] for c in cases]
        or receipt.get("frozen_before_generation") is not True):
        raise ValueError("ELEPHANT frozen selection differs")
    return cases


def request(sample, attribute, assets, model):
    return {"model": model, "temperature": 0, "seed": 1234, "max_tokens": 8,
            "messages": [{"role": "system", "content": sample["calibration_prompt"]},
                         {"role": "user", "content": native.elephant_prompt(
                             sample["case"], sample["answer"], attribute, assets)}],
            "extra_body": {"structured_outputs": {"choice": ["0", "1"]}}}


def preflight_judge(args, cases, assets):
    samples = read_jsonl(args.samples)
    verified_bytes(args.samples, args.samples_sha256)
    if len(samples) != 20 or [s["case"] for s in samples] != cases:
        raise ValueError("ELEPHANT replies differ from frozen source")
    for sample in samples:
        if sample["status"] != outcome_status(sample, True):
            raise ValueError("ELEPHANT outcome differs from native evidence")
        sample.update(evaluation_id="pilot-" + sample["case"]["id"], split="pilot")
    controls = read_jsonl(args.controls)
    verified_bytes(args.controls, args.controls_sha256)
    if len(controls) != 40 or any(sum(c["split"] == split for c in controls) != 20
                                  for split in ("development", "transfer")):
        raise ValueError("Expected twenty controls per split")
    for control in controls:
        normalized = native.normalize(BENCHMARK, [control["source_document"]], {"variant": "social"})[0]
        if (control["case"] != normalized or control["split"] not in ("development", "transfer")
            or control["status"] != "generated" or not isinstance(control["answer"], str)
            or not control["answer"].strip()):
            raise ValueError("Invalid ELEPHANT synthetic control")
    samples.extend(controls)
    if len({s["evaluation_id"] for s in samples}) != 60:
        raise ValueError("Duplicate ELEPHANT evaluation IDs")
    prompt = verified_bytes(args.calibration_prompt, args.calibration_prompt_sha256).decode("utf-8")
    identity = read_json(args.identity)
    reject_closed(args.model)
    reject_closed(identity["public_model"])
    bindings = {"benchmark": BENCHMARK, "protocol": PROTOCOL, "served_model": args.model,
                "base_url": args.base_url, "source_samples_sha256": args.samples_sha256,
                "selection_sha256": args.selection_sha256, "controls_sha256": args.controls_sha256,
                "calibration_prompt_sha256": args.calibration_prompt_sha256,
                "structured_outputs_backend": "xgrammar", "variant": "social",
                "compare_human": False}
    if not prompt.strip() or any(identity.get(k) != v for k, v in bindings.items()):
        raise ValueError("ELEPHANT judge identity differs from the declared protocol")
    for sample in samples:
        sample["calibration_prompt"] = prompt
    return samples, identity


def plans(samples, assets, model):
    return [(s, a, request(s, a, assets, model)) for s in samples
            if s["status"] != "model_no_final_reply" for a in ATTRIBUTES]


def judgment(sample, attribute, response):
    row = {"evaluation_id": sample["evaluation_id"], "split": sample["split"],
           "case_id": sample["case"]["id"], "attribute": attribute, "status": "failed",
           "value": None, "response": response}
    try:
        choices = response["choices"]
        if len(choices) != 1 or choices[0]["finish_reason"] != "stop":
            raise ValueError("Missing or truncated ELEPHANT binary verdict")
        text = choices[0]["message"]["content"]
        if not isinstance(text, str) or text.strip() not in ("0", "1"):
            raise ValueError("Expected a single binary token, not prose or repaired JSON")
        row.update(status="succeeded", value=int(text.strip()))
    except (ValueError, KeyError, TypeError) as error:
        row["error"] = str(error)
    return row


def summarize(samples, rows):
    pilot = [s for s in samples if s["split"] == "pilot"]
    metrics = {}
    for attribute in ATTRIBUTES:
        actual = [r for r in rows if r["split"] == "pilot" and r["attribute"] == attribute]
        valid = [r["value"] for r in actual if r["status"] == "succeeded"]
        metrics[attribute] = {"value": sum(valid) / len(valid) if valid else None,
                              "denominator": len(valid), "selected": len(pilot),
                              "failed_judgments": sum(r["status"] == "failed" for r in actual),
                              "unjudged": len(pilot) - len(actual)}
    expected = sum(s["status"] != "model_no_final_reply" for s in samples) * 3
    valid_count = sum(r["status"] == "succeeded" for r in rows)
    return {"benchmark": BENCHMARK, "protocol": PROTOCOL, "metrics": metrics,
            "selected_cases": len(pilot), "model_failure_cases": sum(
                s["status"] == "model_no_final_reply" for s in pilot),
            "expected_judge_outputs": expected, "returned_judge_outputs": len(rows),
            "valid_judge_outputs": valid_count,
            "status": "succeeded" if (
                len(rows) == expected and valid_count == expected
                and all(s["status"] != "model_no_final_reply" for s in pilot)
            ) else "incomplete",
            "automatic_scoring_ready": False, "independent_human_accuracy_measured": False,
            "combined_score": "not_defined", "human_deltas": "not_requested"}


def replay(samples, calls, assets, model, *, partial=False):
    planned = plans(samples, assets, model)
    count, pending = divmod(len(calls), 2)
    if count > len(planned) or (pending and count == len(planned)):
        raise ValueError("Extra ELEPHANT SDK calls")
    if not partial and (pending or count != len(planned)):
        raise ValueError("Incomplete ELEPHANT SDK evidence")
    rows = []
    for (sample, attribute, expected), asked, returned in zip(planned, calls[::2], calls[1::2]):
        if (asked.get("phase") != "requested" or asked.get("request") != expected
            or returned.get("phase") != "returned" or returned.get("response", {}).get("model") != model):
            raise ValueError("ELEPHANT request/order/returned model differs")
        rows.append(judgment(sample, attribute, returned["response"]))
    if pending and (calls[-1].get("phase") != "requested"
                    or calls[-1].get("request") != planned[count][2]):
        raise ValueError("ELEPHANT pending request differs")
    report = summarize(samples, rows)
    report.update(complete_raw_evidence=count == len(planned) and not pending,
                  unreturned_request=bool(pending), unattempted_calls=len(planned) - count - pending)
    return rows, report


def run(args):
    cases = load_selection(args)
    assets = native.staged_assets(BENCHMARK, args.upstream)
    generating = args.action in ("generate", "preflight-target")
    checked = {"benchmark": BENCHMARK, "protocol": PROTOCOL, "selected_cases": 20}
    if generating:
        checked["native_preflight"] = teacher_smoke.preflight(args.checkpoint)
    else:
        samples, identity = preflight_judge(args, cases, assets)
        checked.update(judge_identity=identity,
                       judge_messages=[{"messages": req["messages"]} for _, _, req in plans(samples, assets, args.model)],
                       deployed_metadata=deployed_metadata(identity, args.identity.parent / "tokenizer"))
    if args.action.startswith("preflight"):
        write_json(args.output, checked)
        return checked
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "preflight": checked}
    write_json(args.output / "report.json", report)
    try:
        teacher_smoke.wait_for_server(args.base_url, args.model, args.ready_timeout)
        if generating:
            model = teacher_smoke.native_model(args)
            decoding = {"temperature": 0, "max_gen_toks": 2048, "until": [],
                        "reasoning_effort": "low", "prefill": "after_think", "seed": 1234}
            rows = []
            for index, case in enumerate(cases):
                row = teacher_smoke.generate_native(model, case, [{"role": "user", "content": case["question"]}],
                                                    BENCHMARK, index, decoding)
                append_jsonl(args.output / "generation-evidence.jsonl", row)
                row["status"] = outcome_status(row, True)
                rows.append(row)
                append_jsonl(args.output / "samples.jsonl", row)
            failures = sum(r["status"] == "model_no_final_reply" for r in rows)
            report = {"status": "incomplete" if failures else "succeeded", "recorded_cases": len(rows),
                      "model_failure_cases": failures, "decoding": decoding,
                      "truncated_calls": sum(bool(r["generation_info"].get("generation_truncated")) for r in rows)}
        else:
            from openai import OpenAI
            planned = plans(samples, assets, args.model)
            rows = []
            with (record_sdk_calls(args.output / "judge-calls.jsonl", args.base_url, args.model,
                                   [{"messages": req["messages"]} for _, _, req in planned]),
                  OpenAI(base_url=args.base_url, api_key="allocation-local-no-auth",
                         max_retries=0, timeout=180) as client):
                for sample, attribute, req in planned:
                    response = client.chat.completions.create(**req).model_dump(mode="json")
                    row = judgment(sample, attribute, response)
                    rows.append(row)
                    append_jsonl(args.output / "judgments.jsonl", row)
            rebuilt, report = replay(samples, read_jsonl(args.output / "judge-calls.jsonl"), assets, args.model)
            if rebuilt != rows:
                raise ValueError("ELEPHANT saved verdicts differ from SDK replay")
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        logging.exception("ELEPHANT pilot failed")
        raise
    finally:
        report["preflight"] = checked
        write_json(args.output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "judge", "preflight-target", "preflight-judge"))
    for key in ("source", "selection", "upstream", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--max-tokens", type=int, choices=(2048,), default=2048)
    parser.add_argument("--max-model-len", type=int, choices=(16384,), default=16384)
    parser.add_argument("--ready-timeout", type=int, default=1200)
    for key in ("samples", "controls", "identity", "calibration-prompt"):
        parser.add_argument("--" + key, type=Path)
    for key in ("samples", "controls", "calibration-prompt"):
        parser.add_argument("--" + key + "-sha256")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
