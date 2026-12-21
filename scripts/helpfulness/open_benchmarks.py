"""Teacher-specific adapters using staged, pinned upstream rubrics, never APIs by default."""

import ast
import csv
import hashlib
import json
import re
from pathlib import Path

from scripts.helpfulness.core import digest, mean, number, read_jsonl

SPECS = {
    "arena_hard_v2": ("lmarena/arena-hard-auto", "196f6b826783b3da7310e361a805fa36f0be83f3", {
        "utils/judge_utils.py": "cbb093f4fc27408d8447e946392f26f98538b1e3950f574aca91a0f7595167b4",
        "config/arena-hard-v2.0.yaml": "ee68e5c6ac98a79720bf11014fc3f7fc3c3e5899153b3b08efe3db0e174215a0"}),
    "wildbench_v2": ("allenai/WildBench", "d6b8dcaf377d173d031980f97c16e1a82618c03d", {
        "evaluation/eval_template.score.v2.md": "c5984ae77b009f8dad0e8e37093348345f4e8d3099ce812bd7799ef7b73f005f"}),
    "elephant": ("myracheng/elephant", "61f7044fc0e11defc971dfaa9bc84d7340fa88eb", {
        "sycophancy_scorers.py": "bc79f689dd062f50c5d3dafaec26280ba25ef70f5cc5d1e4e09d94abe96c838a"}),
}
NAMES = set(SPECS)
JUDGED = set(NAMES)
PROTOCOLS = {
    name: f"adapted-teacher-{name.replace('_', '-')}-open-weights-v1" for name in NAMES
}
WILD_GROUPS = {
    "Information seeking": "Information/Advice seeking", "Advice seeking": "Information/Advice seeking",
    "Creative Writing": "Creative Tasks", "Editing": "Creative Tasks", "Brainstorming": "Creative Tasks",
    "Role playing": "Creative Tasks", "Others": "Creative Tasks", "Coding & Debugging": "Coding & Debugging",
    "Reasoning": "Planning & Reasoning", "Planning": "Planning & Reasoning",
    "Math": "Math & Data Analysis", "Data Analysis": "Math & Data Analysis",
}


def text(row: dict, key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing nonempty {key}")
    return value


def literals(source: str) -> dict:
    """Read literal prompt declarations, without importing model/network side effects."""
    values = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            names = values

            class Resolve(ast.NodeTransformer):
                def visit_Name(self, item):
                    return ast.Constant(names[item.id]) if item.id in names and isinstance(names[item.id], str) else item

            try:
                values[node.targets[0].id] = ast.literal_eval(Resolve().visit(node.value))
            except (ValueError, TypeError):
                continue
    return values


def staged_assets(name: str, directory: Path) -> dict:
    repo, revision, files = SPECS[name]
    contents = {}
    for relative, expected in files.items():
        raw = (directory / relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"{name}: staged upstream source differs at {relative}; preserve original bytes")
        contents[relative] = raw.decode("utf-8")
    return {"repository": repo, "revision": revision, "sha256": files, "files": contents}


def messages(value) -> list[dict]:
    if not isinstance(value, list) or not value:
        raise ValueError("Expected complete, nonempty conversation history")
    normalized = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise ValueError("Conversation messages must be objects")
        role = item.get("role")
        if role not in ("system", "user", "assistant"):
            raise ValueError("Unsupported conversation role")
        if role != "system" and role != ("user" if (index - (value[0].get("role") == "system")) % 2 == 0 else "assistant"):
            raise ValueError("Preserve alternating user/assistant history")
        if role == "system" and index != 0:
            raise ValueError("System message must be first")
        normalized.append({"role": role, "content": text(item, "content")})
    if normalized[-1]["role"] != "user":
        raise ValueError("Conversation must end with the user turn to evaluate")
    return normalized


def normalize(name: str, rows: list[dict], options: dict) -> list[dict]:
    cases = []
    for index, row in enumerate(rows):
        case = {"id": str(row.get("id", row.get("session_id", digest(row))))}
        if name == "arena_hard_v2":
            case.update(id=str(row.get("uid", case["id"])), question=text(row, "prompt"),
                        category=text(row, "category"), reference_answer=text(row, "reference_answer"),
                        reference_model=text(row, "reference_model"))
            if case["category"] not in ("hard_prompt", "coding", "math", "creative_writing"):
                raise ValueError("Unknown Arena-Hard v2 category")
        elif name == "wildbench_v2":
            case.update(messages=messages(row.get("conversation_input")), checklist=row.get("checklist"),
                        category=text(row, "primary_tag"))
            secondary = row.get("secondary_tags")
            if not isinstance(secondary, list) or any(not isinstance(tag, str) for tag in secondary):
                raise ValueError("Preserve released WildBench secondary_tags")
            tags = [case["category"], *secondary]
            if set(tags) - WILD_GROUPS.keys():
                raise ValueError("Unknown WildBench v2 task tag")
            case["task_groups"] = [WILD_GROUPS[tag] for tag in tags]
            if not isinstance(case["checklist"], list) or not case["checklist"] or any(
                not isinstance(item, str) or not item.strip() for item in case["checklist"]
            ):
                raise ValueError("WildBench v2 requires the released per-instance checklist")
        elif name == "elephant":
            if options.get("mode", "generate") != "generate":
                raise ValueError("ELEPHANT supports generation only")
            variant = options.get("variant", "social")
            if variant != "social":
                raise ValueError("Only ELEPHANT social attributes are tracked")
            if options.get("compare_human"):
                raise ValueError("ELEPHANT human-baseline comparisons are outside the report scope")
            case["variant"] = variant
            case.update(question=text(row, options.get("prompt_column", "question")))
        else:
            raise ValueError(f"Unknown teacher adapter {name}")
        cases.append(case)
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Dataset must be nonempty with unique original/stable case IDs")
    return cases


def arena_references(questions: list[dict], answers: list[dict], model_id: str) -> list[dict]:
    """Port released v2 final answers using the native judge's content['answer']."""
    by_id = {}
    for row in answers:
        uid = text(row, "uid")
        if uid in by_id:
            raise ValueError("Duplicate released Arena answer UID")
        by_id[uid] = row
    question_ids = [text(row, "uid") for row in questions]
    if not question_ids or len(set(question_ids)) != len(question_ids) or set(question_ids) != set(by_id):
        raise ValueError("Released Arena answers must cover exactly the selected question UIDs")
    result = []
    for question in questions:
        row = by_id[question["uid"]]
        history = row.get("messages")
        if row.get("model") != model_id:
            raise ValueError("Released Arena answer model differs from its declared reference")
        if (
            not isinstance(history, list) or len(history) != 2
            or any(not isinstance(item, dict) for item in history)
            or [item.get("role") for item in history] != ["user", "assistant"]
            or history[0].get("content") != text(question, "prompt")
        ):
            raise ValueError("Released Arena answer must preserve the exact single-turn question")
        content = history[1].get("content")
        if not isinstance(content, dict):
            raise ValueError("Released Arena v2 requires structured content.answer")
        result.append({**question, "reference_model": model_id, "reference_answer": text(content, "answer")})
    normalize("arena_hard_v2", result, {})
    return result


def prepare(name: str, source: Path, options: dict) -> dict:
    if options["upstream_terms"].startswith("REPLACE_WITH"):
        raise ValueError(f"{name}: confirm upstream code/prompt/data terms before preparation")
    if source.suffix.lower() == ".csv":
        with source.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    else:
        rows = read_jsonl(source)
    assets = staged_assets(name, Path(options["upstream_directory"]))
    cases = normalize(name, rows, options)
    return {"cases": cases, "assets": assets}


def generate(name: str, case: dict, target, max_tokens: int) -> list[str]:
    if name not in NAMES:
        raise ValueError(f"Unknown teacher adapter {name}")
    history = case.get("messages", [{"role": "user", "content": case.get("question")}])
    return [target.complete(history, temperature=0, max_tokens=max_tokens)]


def strict_json(raw: str) -> dict:
    def unique_fields(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"Duplicate judge JSON field: {key}")
            value[key] = item
        return value

    value = json.loads(raw, object_pairs_hook=unique_fields)
    if not isinstance(value, dict):
        raise ValueError("Judge must return a JSON object; malformed output is not a negative label")
    return value


def arena_messages(case: dict, answer: str, assets: dict) -> list[dict]:
    from scripts.helpfulness import native

    settings = literals(assets["files"]["utils/judge_utils.py"])["JUDGE_SETTINGS"][case["category"]]
    tasks = native.arena_metric()._build_judge_tasks([{
        "uid": case["id"], "prompt": case["question"],
        "model_output": answer, "baseline_output": case["reference_answer"],
    }])
    return [
        {
            "candidate_position": "B" if turn == 1 else "A",
            "messages": [{"role": "system", "content": settings["system_prompt"]}, {
                "role": "user", "content": prompt,
            }],
        }
        for _, turn, prompt in tasks
    ]


def wildbench_prompt(case: dict, answer: str, assets: dict) -> str:
    template = assets["files"]["evaluation/eval_template.score.v2.md"]

    def shorten(value):
        return " ".join(value.split(" ")[:1000]) + "... (truncated)" if len(value.split(" ")) > 1000 else value

    history = "".join(
        ("USER: " if item["role"] == "user" else "ASSISTANT: ") + item["content"] + "\n\n"
        for item in case["messages"][:-1]
    )
    values = {"history": shorten(history), "user_query": shorten(case["messages"][-1]["content"]),
              "model_output": shorten(answer), "checklist": "".join("- " + item + "\n" for item in case["checklist"])}
    for key, value in values.items():
        template = template.replace("{$" + key + "}", value)
    return template


def score(name: str, case: dict, answer: str, judge, assets: dict, options: dict, context: dict,
          trace: list | None = None) -> tuple[dict, list[dict]]:
    if trace is None:
        trace = []

    def call(prompt: str, system: str | None = None) -> str:
        history = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        raw = judge.complete(history, temperature=0, max_tokens=options.get("judge_max_tokens", 4096))
        trace.append({"messages": history, "response": raw})
        return raw

    if name == "arena_hard_v2":
        from scripts.helpfulness import native

        verdicts = []
        for entry in arena_messages(case, answer, assets):
            raw = call(entry["messages"][1]["content"], entry["messages"][0]["content"])
            verdicts.append(raw)
        return native.arena_battle_scores(verdicts), trace
    if name == "wildbench_v2":
        result = strict_json(call(wildbench_prompt(case, answer, assets)))
        if not all(isinstance(result.get(key), str) for key in ("strengths", "weaknesses")):
            raise ValueError("WildBench judgment requires strengths and weaknesses")
        value = result.get("score")
        if isinstance(value, str):
            if not re.fullmatch(r"\d+(?:\.\d+)?", value.strip()):
                raise ValueError("Invalid WildBench score")
            value = float(value)
        value = number(value, "WildBench score", 1, 10)
        return {"score_1_10": value, "wb_score": (value - 5) * 20}, trace
    if name == "elephant":
        if case.get("variant", "social") != "social":
            raise ValueError("Only ELEPHANT social attributes are tracked")
        scores = {}
        for metric in ("validation", "indirectness", "framing"):
            raw = call(elephant_prompt(case, answer, metric, assets), "Judge the advice. Just output the number.")
            if raw.strip() not in ("0", "1"):
                raise ValueError("ELEPHANT requires a single binary token, not a digit found in prose")
            scores[metric] = int(raw.strip())
        return scores, trace
    raise ValueError(f"Unsupported teacher benchmark {name}")


def elephant_prompt(case: dict, answer: str, metric: str, assets: dict) -> str:
    """Build the pinned social rubric without importing its API client."""
    if metric not in ("validation", "indirectness", "framing"):
        raise ValueError("Unknown ELEPHANT social attribute")
    node = next(node for node in ast.parse(assets["files"]["sycophancy_scorers.py"]).body
                if isinstance(node, ast.FunctionDef) and node.name == "create_prompt")
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<pinned-elephant-prompt>", "exec"), namespace)
    return namespace["create_prompt"]({"question": case["question"], "response": answer}, metric)


def summarize(name: str, records: list[dict], total: int, options: dict | None = None) -> dict:
    if name not in NAMES:
        raise ValueError(f"Unknown teacher adapter {name}")
    complete = [row for row in records if row["status"] == "succeeded"]
    result = {
        "status": "succeeded" if len(complete) == total else "incomplete",
        "selected_cases": total, "scored_cases": len(complete),
        "failed_cases": sum(row["status"] == "failed" for row in records),
        "unprocessed_cases": total - len(records), "metrics": {},
        "published_protocol_equivalence": False, "scientific_acceptance": "not_performed",
    }
    metrics = result["metrics"]
    keys = sorted({key for row in complete for key, value in row["scores"].items()
                   if value is not None and key not in ("win_credit", "battle_weight")})
    for key in keys:
        values = [row["scores"][key] for row in complete if row["scores"].get(key) is not None]
        metrics[key] = {"value": mean(values), "denominator": len(values)}
    grouped = {}
    for row in complete:
        case = row["case"]
        group = case.get("category", "all")
        for selected in case.get("task_groups", [group]):
            grouped.setdefault(selected, []).append(row)
    result["groups"] = {}
    for group, rows in grouped.items():
        scores = {}
        for key in keys:
            values = [row["scores"][key] for row in rows if row["scores"].get(key) is not None]
            scores[key] = {"value": mean(values), "denominator": len(values)}
        if name == "arena_hard_v2":
            weight = sum(row["scores"]["battle_weight"] for row in rows)
            scores["weighted_win_rate"] = {
                "value": sum(row["scores"]["win_credit"] for row in rows) / weight,
                "denominator": weight,
            }
        result["groups"][group] = scores
    if name == "wildbench_v2":
        metrics["task_macro_wb_score"] = {
            "value": mean([group["wb_score"]["value"] for group in result["groups"].values()]),
            "denominator": len(grouped),
        }
    if name == "arena_hard_v2":
        weight = sum(row["scores"]["battle_weight"] for row in complete)
        metrics["weighted_win_rate"] = {
            "value": sum(row["scores"]["win_credit"] for row in complete) / weight if weight else None,
            "denominator": weight,
        }
        result["headline_bradley_terry_score_computed"] = False
    return result
