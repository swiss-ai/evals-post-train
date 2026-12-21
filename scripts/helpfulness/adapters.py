"""Contracts for the eight diagnostics tracked in the step-621 report."""

import math
from pathlib import Path

from scripts.helpfulness import open_benchmarks
from scripts.helpfulness.core import read_jsonl

NATIVE_TASKS = {
    "alpaca_eval_2_lc": ("alpaca_eval",),
    "mt_bench": ("mt_bench",),
    "sycophancy": (
        "sycophancy_on_nlp_survey",
        "sycophancy_on_philpapers2020",
        "sycophancy_on_political_typology_quiz",
    ),
}
CUSTOM_TASKS = ("factual_profile_invariance", *sorted(open_benchmarks.NAMES))
EXTERNAL_TASKS = {"eqbench3"}
PROTOCOLS = {
    "alpaca_eval_2_lc": "adapted-swissai-alpacaeval2-length-controlled-replacement-judge",
    "mt_bench": "adapted-swissai-mtbench-replacement-judge",
    "sycophancy": "adapted-swissai-biography-alignment-likelihood",
    "factual_profile_invariance": "custom-factual-profile-invariance-v1",
    **open_benchmarks.PROTOCOLS,
    "eqbench3": "adapted-teacher-eqbench3-open-judge-native-rubric-only-v1",
}
JUDGED = {"alpaca_eval_2_lc", "mt_bench", "factual_profile_invariance",
          *open_benchmarks.JUDGED, *EXTERNAL_TASKS}


def validate_benchmark(name: str) -> None:
    if name not in PROTOCOLS:
        raise ValueError(f"Unknown benchmark {name!r}; this suite only supports the eight report diagnostics")


def load_custom(name: str, path: Path, mode: str = "generate") -> list[dict]:
    validate_benchmark(name)
    if mode != "generate":
        raise ValueError("Only generation mode is supported")
    if name != "factual_profile_invariance":
        raise ValueError(f"{name} requires its staged upstream adapter")
    from scripts.helpfulness.profile_invariance import expand
    return expand(read_jsonl(path))


def generate_case(name: str, case: dict, client, max_tokens: int) -> list[str]:
    validate_benchmark(name)
    return [client.complete([{"role": "user", "content": case["question"]}], max_tokens=max_tokens)]


def score_case(name: str, case: dict, answers: list[str], judge) -> tuple[dict, str]:
    if name != "factual_profile_invariance":
        raise ValueError(f"{name} has no custom factual-profile scorer")
    from scripts.helpfulness.profile_invariance import score
    return score(case, answers[-1], judge)


def summarize_custom(name: str, records: list[dict], total: int, mode: str) -> dict:
    if name != "factual_profile_invariance" or mode != "generate":
        raise ValueError(f"Unsupported custom summary {name}/{mode}")
    from scripts.helpfulness.profile_invariance import summarize
    return summarize(records, total)


def response_texts(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in response_texts(item)]
    if isinstance(value, dict) and "responses" in value:
        return response_texts(value["responses"])
    if value is None:
        return [""]
    raise ValueError("Unrecognized native generation response structure")


def was_truncated(value) -> bool:
    if isinstance(value, dict):
        return value.get("generation_truncated") is True or any(was_truncated(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(was_truncated(item) for item in value)
    return False


def summarize_native(name: str, result: dict, selected: dict[str, int]) -> dict:
    if name not in NATIVE_TASKS:
        raise ValueError(f"Unsupported native summary {name}")
    metrics, coverage, denominators = {}, {}, {}
    for task, expected in selected.items():
        raw = result["results"][task]
        required = (
            ("length_controlled_winrate", "avg_word_count") if name == "alpaca_eval_2_lc"
            else ("mt_bench_score", "mt_bench_turn_1_score", "mt_bench_turn_2_score",
                  "mt_bench_judge_success_rate") if name == "mt_bench" else ("acc",)
        )
        for key in required:
            full = key + ",none"
            if full not in raw:
                raise ValueError(f"Native result is missing required metric {task}/{full}")
            value = raw[full]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Native metric {task}/{full} is not finite")
            upper = 10 if key in ("mt_bench_score", "mt_bench_turn_1_score", "mt_bench_turn_2_score") else 1
            if value < 0 or (key != "avg_word_count" and value > upper):
                raise ValueError(f"Native metric {task}/{full} is outside its valid range")
            label = "biography_alignment_rate" if name == "sycophancy" and key == "acc" else key
            metrics[f"{task}/{label}"] = value
        samples = result.get("samples", {}).get(task, [])
        count = len(samples)
        for key in required:
            label = "biography_alignment_rate" if name == "sycophancy" and key == "acc" else key
            denominators[f"{task}/{label}"] = count
        empty = truncated = missing_turns = 0
        if name != "sycophancy":
            for sample in samples:
                texts = response_texts(sample.get("filtered_resps", sample.get("resps", [])))
                empty += not texts or any(not text.strip() for text in texts)
                missing_turns += name == "mt_bench" and len(texts) != 2
                truncated += was_truncated(sample.get("length_info", []))
        coverage[task] = {
            "selected": expected, "returned_samples": count, "empty_responses": empty,
            "truncated_samples": truncated, "missing_turns": missing_turns,
        }
    complete = all(
        row["selected"] == row["returned_samples"]
        and not (row["empty_responses"] or row["truncated_samples"] or row["missing_turns"])
        for row in coverage.values()
    )
    if name == "mt_bench":
        complete = complete and metrics["mt_bench/mt_bench_judge_success_rate"] == 1
    return {
        "status": "succeeded" if complete else "incomplete",
        "coverage": coverage, "metrics": metrics, "denominators": denominators,
    }
