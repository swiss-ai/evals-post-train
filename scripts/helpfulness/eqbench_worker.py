"""Private subprocess entrypoint for native EQ rubrics with a restricted API bridge."""

import importlib
import math
import os
from pathlib import Path
import runpy
import sys
import types

from scripts.helpfulness.core import ChatClient, append_jsonl, endpoint_model, read_json, write_json
from scripts.helpfulness.open_benchmarks import strict_json
from scripts.helpfulness.open_models import provenance


def bridge(target: dict, judge: dict, trace: Path, name: str = "eqbench3"):
    if name != "eqbench3":
        raise ValueError("Only EQ-Bench 3 is tracked")
    configs = {"test": target, "judge": judge}
    call_log = trace.with_name(f"{trace.stem}-raw{trace.suffix}")
    clients = {key: ChatClient(config, call_log=call_log) for key, config in configs.items()}

    class APIClient:
        def __init__(self, model_type=None, **kwargs):
            if model_type not in configs:
                raise ValueError("EQ-Bench must explicitly select the test or judge connection")
            self.role = model_type

        def request(self, model, messages, temperature, max_tokens, min_p):
            if model != endpoint_model(configs[self.role]):
                raise ValueError("Native EQ-Bench attempted an undeclared model")
            decoding = {"temperature": temperature, "max_tokens": max_tokens}
            if min_p is not None:
                decoding["min_p"] = min_p
            row = {"role": self.role, "model": model, "messages": messages, "decoding": decoding}
            try:
                response = clients[self.role].generate({"messages": messages}, decoding)
            except (ValueError, RuntimeError) as error:
                append_jsonl(trace, {**row, "error": str(error)})
                raise
            append_jsonl(trace, {**row, "response": response})
            return response

    class ConversationAPIClient(APIClient):
        def generate(self, model, messages, temperature=0.7, max_tokens=4000, min_p=0.1):
            return self.request(
                model, messages, temperature, max_tokens, min_p if self.role == "test" else None,
            )

    return ConversationAPIClient


def eqbench3_criteria(constants, case_ids) -> dict[str, set[str]]:
    by_analysis = {}
    for analysis, filename in (
        (False, constants.STANDARD_RUBRIC_CRITERIA_FILE),
        (True, constants.ANALYSIS_RUBRIC_CRITERIA_FILE),
    ):
        by_analysis[analysis] = {
            line for line in map(str.strip, Path(filename).read_text(encoding="utf-8").splitlines())
            if line and not line.startswith("#")
        }
        if not by_analysis[analysis]:
            raise ValueError(f"Native EQ-Bench criteria file is empty: {filename}")
    return {case_id: by_analysis[case_id in constants.ANALYSIS_SCENARIO_IDS] for case_id in case_ids}


def eqbench3_raw_scores(text: str | None, criteria: set[str]) -> dict | None:
    if not isinstance(text, str):
        return None
    try:
        scores = strict_json(text)
    except (ValueError, RecursionError):
        return None
    reasoning = scores.pop("chain_of_thought_reasoning", "")
    if isinstance(reasoning, str) and scores.keys() == criteria and all(
        type(value) in (int, float) and 0 <= value <= 20 for value in scores.values()
    ):
        return scores
    return None


def validate_eqbench3_responses(task_class, criteria_by_case: dict[str, set[str]]) -> None:
    process_response = task_class.process_rubric_response

    def process_validated_response(task, text):
        if eqbench3_raw_scores(text, criteria_by_case[task.scenario_id]) is not None:
            process_response(task, text)
            return
        task.raw_rubric_judge_text = text
        task.rubric_scores = None
        task.status = "error"
        task.error = task.rubric_run_error = "Judge must supply every exact native criterion with a finite 0–20 score"

    task_class.process_rubric_response = process_validated_response


def valid_native_cases(name: str, runs: dict, native, expected_ids: set[str], *,
                       criteria_by_case: dict[str, set[str]] | None = None) -> list[str]:
    if name != "eqbench3":
        raise ValueError("Only EQ-Bench 3 is tracked")
    valid = []
    key = "scenario_tasks"
    if len(runs) != 1:
        raise ValueError("Native output must contain exactly one isolated run")
    for iteration, tasks in next(iter(runs.values())).get(key, {}).items():
        for case_id, task in tasks.items():
            identity = f"{iteration}/{case_id}"
            if identity not in expected_ids:
                raise ValueError("Native output contains an unplanned scenario/iteration")
            if criteria_by_case is None:
                raise ValueError("Validate EQ-Bench scores with the pinned native criteria")
            scores = eqbench3_raw_scores(task.get("raw_rubric_judge_text"), criteria_by_case[case_id])
            if task.get("status") != "rubric_scored" or scores is None or scores != task.get("rubric_scores"):
                continue
            raw = [task["rubric_scores"]]
            score, _ = native.calculate_final_rubric_score({key: {iteration: {case_id: task}}})
            if raw and all(scores and all(
                type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 20
                for value in scores.values()
            ) for scores in raw) and type(score) in (float, int) and math.isfinite(score) and 0 <= score <= 20:
                valid.append(identity)
    return valid


def main(path: Path) -> None:
    config = read_json(path)
    provenance(config["target"], {"chat", "min_p"})
    if config["name"] != "eqbench3":
        raise ValueError("Only EQ-Bench 3 is tracked")
    provenance(config["judge"], {"chat"})
    working = Path(config["working"])
    os.chdir(working)
    sys.path.insert(0, str(working))
    module = types.ModuleType("utils.api")
    module.APIClient = bridge(config["target"], config["judge"], working / "requests.jsonl", config["name"])
    sys.modules["utils.api"] = module
    name, data = config["name"], config["data"]
    native = importlib.import_module("core.benchmark")
    case_ids = native.parse_scenario_prompts(native.C.STANDARD_SCENARIO_PROMPTS_FILE).keys()
    criteria_by_case = eqbench3_criteria(native.C, case_ids)
    validate_eqbench3_responses(native.ScenarioTask, criteria_by_case)
    expected_ids = {f"{iteration}/{case_id}" for iteration in range(1, data["iterations"] + 1) for case_id in case_ids}
    write_json(working / "coverage.json", {"expected_cases": len(expected_ids)})
    for filename in ("empty-leaderboard.json", "native-runs.json"):
        if not (working / filename).exists():
            write_json(working / filename, {})
    sys.argv = [
        data["entrypoint"], "--test-model", endpoint_model(config["target"]),
        "--judge-model", endpoint_model(config["judge"]), "--threads", "1",
        "--iterations", str(data["iterations"]), "--no-elo", "--run-id", "teacher-rubric",
        "--runs-file", str(working / "native-runs.json"),
    ]
    sys.argv += ["--leaderboard-runs-file", str(working / "empty-leaderboard.json"),
                 "--leaderboard-elo-file", str(working / "empty-leaderboard.json")]
    try:
        runpy.run_path(str(working / data["entrypoint"]), run_name="__main__")
    except SystemExit as error:
        if error.code not in (None, 0):
            raise
    native = importlib.import_module("core.benchmark")
    valid = valid_native_cases(
        name, read_json(working / "native-runs.json"), native, expected_ids,
        criteria_by_case=criteria_by_case,
    )
    write_json(working / "coverage.json", {"expected_cases": len(expected_ids), "valid_case_ids": valid})


if __name__ == "__main__":
    main(Path(sys.argv[1]))
