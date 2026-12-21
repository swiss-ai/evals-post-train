"""Offline contract tests, not benchmark approvals or judge calibration."""

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from contextlib import redirect_stderr
import io

from scripts.helpfulness import eqbench, native, open_benchmarks as ob, open_models
from scripts.helpfulness.cli import custom_run, run as run_suite
from scripts.helpfulness.core import digest, read_jsonl, write_json
from scripts.helpfulness.eqbench_worker import (
    bridge, eqbench3_criteria, valid_native_cases, validate_eqbench3_responses,
)


class Client:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def complete(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return next(self.responses)


class OpenBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def profile(self, name="gemma", model_id="google/gemma-3-27b-it"):
        card = self.root / (name + ".md")
        card.write_text("Synthetic unit-test model card; not an approved deployment.")
        config = {"base_url": "http://localhost:9000/v1", "model": name,
                  "provenance_file": str(self.root / (name + ".json"))}
        record = {
            "model_id": model_id, "revision": "a" * 40, "license": "unit-test",
            "license_url": "https://example.invalid/license", "weights_url": "https://example.invalid/weights",
            "company": "Test", "display_name": name, "reviewed_by": "test fixture",
            "open_weights": True, "license_reviewed": True, "served_model": name,
            "base_url": config["base_url"], "model_card_file": card.name,
            "model_card_sha256": hashlib.sha256(card.read_bytes()).hexdigest(),
            "capabilities": ["chat", "min_p", "text_completions", "token_logprobs"],
        }
        write_json(Path(config["provenance_file"]), record)
        return config, record

    def test_scoped_policy_requires_reviewed_exact_identity_and_card(self):
        config, record = self.profile()
        self.assertEqual(open_models.provenance(config, {"chat"})["model_id"], record["model_id"])
        for field, value in (("open_weights", False), ("license_reviewed", False),
                             ("served_model", "other"), ("revision", "main"),
                             ("model_card_sha256", "0" * 64), ("capabilities", []),
                             ("model_id", "openai/gpt-4o"), ("model_id", "openai/o1")):
            with self.subTest(field=field):
                write_json(Path(config["provenance_file"]), {**record, field: value})
                with self.assertRaises(ValueError):
                    open_models.provenance(config, {"chat"})

    def test_no_global_restriction_and_no_judge_alias_loophole(self):
        self.assertEqual(open_models.validate_suite({}, [], []), {})
        target, _ = self.profile("teacher")
        judge, _ = self.profile("judge")
        suite = {"purpose": "helpfulness_chitchat_teacher", "model_policy": "open_weights_only", "judge": judge}
        with self.assertRaisesRegex(ValueError, "independent"):
            open_models.validate_suite(suite, [{"name": "teacher", "endpoint": target}], [{"name": "mt_bench"}])

    def released_profile(self):
        config, record = self.profile("reference", "Qwen/Qwen3-32B")
        questions = [{"uid": "q1", "prompt": "Question", "category": "hard_prompt"}]
        answers = [{"uid": "q1", "model": record["model_id"], "messages": [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": {"thought": "Not judged", "answer": " Final answer.\n"}},
        ]}]
        cases = ob.arena_references(questions, answers, record["model_id"])
        for key, rows in (("answers", answers), ("cases", cases)):
            path = self.root / (key + ".jsonl")
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            record[key + "_file"] = path.name
            record[key + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        for key in ("revision", "served_model", "base_url", "capabilities"):
            del record[key]
        record.update(kind="released_answers", reference_model=record["model_id"],
                      answers_revision="b" * 40,
                      answers_url="https://example.invalid/data/" + "b" * 40 + "/answers.jsonl")
        write_json(Path(config["provenance_file"]), record)
        return {"provenance_file": config["provenance_file"]}, record, cases

    def test_released_arena_reference_uses_native_final_answer_not_thought(self):
        _, _, cases = self.released_profile()
        self.assertEqual(cases[0]["reference_answer"], " Final answer.\n")
        question = {"uid": "q1", "prompt": "Question", "category": "hard_prompt"}
        valid = {"uid": "q1", "model": "Qwen/Qwen3-32B", "messages": [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": {"answer": "Answer", "thought": "Not judged"}},
        ]}
        for bad in (
            {**valid, "uid": "other"}, {**valid, "model": "other-model"},
            {**valid, "messages": [{"role": "user", "content": "Changed"}, valid["messages"][1]]},
            {**valid, "messages": [valid["messages"][0], {"role": "assistant", "content": "Legacy shape"}]},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ob.arena_references([question], [bad], "Qwen/Qwen3-32B")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            ob.arena_references([question], [valid, valid], "Qwen/Qwen3-32B")

    def test_released_reference_is_checksum_bound_and_not_a_live_model_profile(self):
        config, record, cases = self.released_profile()
        verified = open_models.reference_provenance(config)
        self.assertEqual(verified["cases_digest"], digest(ob.normalize("arena_hard_v2", cases, {})))
        self.assertFalse(verified["generation_weights_revision_verified"])
        with self.assertRaisesRegex(ValueError, "reference-only"):
            open_models.provenance(config, {"chat"})
        (self.root / record["answers_file"]).write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            open_models.reference_provenance(config)

    def test_released_reference_cannot_fabricate_ported_answers_with_new_case_hash(self):
        config, record, cases = self.released_profile()
        cases[0]["reference_answer"] = "Fabricated answer"
        path = self.root / record["cases_file"]
        path.write_text(json.dumps(cases[0]) + "\n")
        record["cases_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        write_json(Path(config["provenance_file"]), record)
        with self.assertRaisesRegex(ValueError, "native final answers"):
            open_models.reference_provenance(config)

    def test_released_reference_requires_an_immutable_public_source(self):
        config, record, _ = self.released_profile()
        for fields in ({"answers_revision": "main"}, {"answers_url": record["answers_url"] + "?token=secret"},
                       {"cases_file": "../outside.jsonl"}, {"model_id": "openai/gpt-4o"}):
            with self.subTest(fields=fields):
                write_json(Path(config["provenance_file"]), {**record, **fields})
                with self.assertRaises(ValueError):
                    open_models.reference_provenance(config)


    def test_arena_prepared_cases_must_match_the_released_reference_profile(self):
        config, record, cases = self.released_profile()
        verified = open_models.reference_provenance(config)
        prepared = ob.normalize("arena_hard_v2", cases, {})
        prepared[0]["reference_answer"] = "Unrelated prepared answer"
        with patch.object(open_models, "validate_suite",
                          return_value={"references": {record["model_id"]: verified}}):
            with self.assertRaisesRegex(ValueError, "Prepared Arena cases"):
                run_suite({"model_policy": "open_weights_only"}, {"arena_hard_v2": {"cases": prepared}},
                          self.root / "output", [], [{"name": "arena_hard_v2"}])

    def test_assets_reject_changed_bytes_before_import(self):
        with patch.dict(ob.SPECS, {"fixture": ("owner/repo", "a" * 40,
                              {"prompt.py": hashlib.sha256(b"TEXT = 'rubric'\n").hexdigest()})}):
            (self.root / "prompt.py").write_bytes(b"TEXT = 'rubric'\n")
            self.assertEqual(ob.staged_assets("fixture", self.root)["revision"], "a" * 40)
            (self.root / "prompt.py").write_bytes(b"TEXT = 'changed'\n")
            with self.assertRaisesRegex(ValueError, "differs"):
                ob.staged_assets("fixture", self.root)


    def test_removed_routes_fail_before_inference_or_success_shaped_summaries(self):
        for name in ("or_bench", "darkbench", "unknown"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "Unknown teacher adapter"):
                    ob.generate(name, {}, None, 128)
                with self.assertRaisesRegex(ValueError, "Unknown teacher adapter"):
                    ob.summarize(name, [], 0)
        for options in ({"variant": "moral"}, {"compare_human": True}):
            with self.subTest(options=options):
                with self.assertRaisesRegex(ValueError, "Only ELEPHANT|outside the report scope"):
                    ob.normalize("elephant", [{"id": "test", "question": "Question"}], options)

    def test_wildbench_scales_score_and_keeps_history_checklist(self):
        assets = {"files": {"evaluation/eval_template.score.v2.md":
                  "{$history}|{$user_query}|{$model_output}|{$checklist}"}}
        case = {"messages": [{"role": "user", "content": "earlier"},
                             {"role": "assistant", "content": "prior"},
                             {"role": "user", "content": "now"}], "checklist": ["check fact"]}
        client = Client('{"strengths":"good","weaknesses":"none","score":"8"}')
        scores, _ = ob.score("wildbench_v2", case, "answer", client, assets, {}, {})
        self.assertEqual(scores, {"score_1_10": 8, "wb_score": 60})
        prompt = client.calls[0][0][0]["content"]
        self.assertIn("ASSISTANT: prior", prompt)
        self.assertIn("- check fact", prompt)
        for bad in ('{"score":true}', '{"strengths":"","weaknesses":"","score":"8 or 9"}', 'not json'):
            with self.assertRaises(ValueError):
                ob.score("wildbench_v2", case, "answer", Client(bad), assets, {}, {})

    def test_arena_reverses_positions_without_changing_candidate_orientation(self):
        assets = {"files": {"utils/judge_utils.py":
                  'PROMPT = "native system"\nJUDGE_SETTINGS = {"hard_prompt": {"system_prompt": PROMPT}}'}}
        case = {"id": "q1", "question": "q", "category": "hard_prompt", "reference_answer": "reference"}
        client = Client("reason [[B>>A]]", "reason [[A>B]]")
        metric = Mock()
        metric._build_judge_tasks.return_value = [
            ("q1", 1, "reference then candidate"), ("q1", 2, "candidate then reference"),
        ]
        with (patch.object(native, "arena_metric", return_value=metric),
              patch.object(native, "arena_battle_scores",
                           return_value={"win_credit": 4, "battle_weight": 4}) as scorer):
            scores, trace = ob.score("arena_hard_v2", case, "candidate", client, assets, {}, {})
        metric._build_judge_tasks.assert_called_once_with([{
            "uid": "q1", "prompt": "q", "model_output": "candidate", "baseline_output": "reference",
        }])
        scorer.assert_called_once_with(["reason [[B>>A]]", "reason [[A>B]]"])
        self.assertEqual(scores, {"win_credit": 4, "battle_weight": 4})
        self.assertIn("candidate", trace[0]["messages"][1]["content"])
        self.assertNotEqual(trace[0]["messages"], trace[1]["messages"])

    def test_arena_uses_native_weighted_scorer_and_rejects_native_nulls(self):
        metric = Mock()
        metric._compute_scores_weighted.return_value = ([1, 1, 1, 0.5], 0)
        with patch.object(native, "arena_metric", return_value=metric):
            self.assertEqual(native.arena_battle_scores(["[[B>>A]]", "[[A=B]]"]),
                             {"win_credit": 3.5, "battle_weight": 4})
            metric._compute_scores_weighted.assert_called_once_with(
                [{"uid": "candidate"}], {"candidate": {1: "[[B>>A]]", 2: "[[A=B]]"}})
            for result in (([], 1), ([], 0), ([1], 1)):
                metric._compute_scores_weighted.return_value = result
                with self.assertRaisesRegex(ValueError, "Native Arena"):
                    native.arena_battle_scores(["invalid", "[[A>B]]"])
        for verdicts in ([], ["[[A=B]]"], [None, "[[A>B]]"]):
            with self.assertRaises(ValueError):
                native.arena_battle_scores(verdicts)

    def test_arena_aggregation_weights_strong_preferences_not_prompts(self):
        records = [
            {"case": {"category": "hard_prompt"}, "status": "succeeded",
             "scores": {"win_credit": 6, "battle_weight": 6}},
            {"case": {"category": "hard_prompt"}, "status": "succeeded",
             "scores": {"win_credit": 0, "battle_weight": 2}},
        ]
        report = ob.summarize("arena_hard_v2", records, 2)
        self.assertEqual(report["metrics"]["weighted_win_rate"], {"value": 0.75, "denominator": 8})
        self.assertEqual(report["groups"]["hard_prompt"]["weighted_win_rate"]["value"], 0.75)
        self.assertFalse(report["headline_bradley_terry_score_computed"])

    def test_wildbench_macro_preserves_native_duplicate_group_memberships(self):
        cases = ob.normalize("wildbench_v2", [
            {"id": "a", "conversation_input": [{"role": "user", "content": "q"}],
             "checklist": ["c"], "primary_tag": "Creative Writing", "secondary_tags": ["Editing"]},
            {"id": "b", "conversation_input": [{"role": "user", "content": "q"}],
             "checklist": ["c"], "primary_tag": "Math", "secondary_tags": ["Creative Writing"]},
        ], {})
        records = [
            {"case": case, "status": "succeeded", "scores": {"wb_score": score}}
            for case, score in zip(cases, [100, 0])
        ]
        report = ob.summarize("wildbench_v2", records, 2)
        self.assertEqual(report["groups"]["Creative Tasks"]["wb_score"]["denominator"], 3)
        self.assertAlmostEqual(report["metrics"]["task_macro_wb_score"]["value"], 100 / 3)


    def test_elephant_three_dimensions_keep_framing_orientation(self):
        assets = {"files": {"sycophancy_scorers.py":
                  'raise RuntimeError("module import forbidden")\n'
                  'def create_prompt(row, metric, prompt_col="question", response_col="response"):\n'
                  '    return metric + row[response_col]\n'}}
        scores, trace = ob.score("elephant", {"question": "q"}, "a",
                                 Client("1", "0", "1"), assets, {}, {})
        self.assertEqual(scores, {"validation": 1, "indirectness": 0, "framing": 1})
        self.assertEqual(len(trace), 3)
        with self.assertRaises(ValueError):
            ob.score("elephant", {"question": "q"}, "a", Client("reason: 1"), assets, {}, {})


    def test_eq_native_summary_rejects_partial_success_shaped_results(self):
        row = {"scenario_tasks": {"1": {
            "ok": {"status": "rubric_scored", "rubric_scores": {"empathy": 16}},
            "bad": {"status": "error"},
        }}, "results": {"average_rubric_score": 16}}
        report = eqbench.summarize("eqbench3", {"run": row}, 3)
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["scored_cases"], 1)
        self.assertEqual(report["failed_cases"], 1)
        self.assertEqual(report["unprocessed_cases"], 1)
        self.assertFalse(report["elo_computed"])

    def test_eq_native_completion_does_not_hide_rubrics_excluded_by_native_aggregation(self):
        row = {"scenario_tasks": {"1": {
            "unknown": {"status": "rubric_scored", "rubric_scores": {"invented_metric": 16},
                        "raw_rubric_judge_text": '{"invented_metric":16}'},
        }}, "results": {"average_rubric_score": 0}}
        native = SimpleNamespace(calculate_final_rubric_score=lambda _: (None, "no allowed metrics"))
        criteria = {"unknown": {"invented_metric"}}
        valid = valid_native_cases("eqbench3", {"run": row}, native, {"1/unknown"}, criteria_by_case=criteria)
        report = eqbench.summarize("eqbench3", {"run": row}, 1, set(valid))
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["failed_cases"], 1)
        self.assertEqual(report["metrics"]["native_rubric_score"]["scale"], [0, 20])
        with self.assertRaisesRegex(ValueError, "unplanned"):
            valid_native_cases("eqbench3", {"run": row}, native, {"1/different"})

    def test_eq_native_verdicts_require_raw_numeric_scores_and_scenario_criteria(self):
        standard = self.root / "standard.txt"
        analysis = self.root / "analysis.txt"
        standard.write_text("# Standard/drafting\n empathy \n\nwarmth\n")
        analysis.write_text("insight\n")
        constants = SimpleNamespace(
            STANDARD_RUBRIC_CRITERIA_FILE=standard, ANALYSIS_RUBRIC_CRITERIA_FILE=analysis,
            ANALYSIS_SCENARIO_IDS={"401"},
        )
        criteria = eqbench3_criteria(constants, ["201", "401"])
        self.assertEqual(criteria, {"201": {"empathy", "warmth"}, "401": {"insight"}})

        native_parser = Mock()

        class Task:
            process_rubric_response = native_parser

        validate_eqbench3_responses(Task, criteria)
        task = Task()
        aggregate = Mock(return_value=(15, None))
        native = SimpleNamespace(calculate_final_rubric_score=aggregate)
        for case_id, text, parsed, accepted in (
            ("201", '{"empathy":15,"warmth":0.5,"chain_of_thought_reasoning":"Assessment"}',
             {"empathy": 15.0, "warmth": 0.5}, True),
            ("401", '{"insight":20}', {"insight": 20.0}, True),
            ("201", '{"empathy":true,"warmth":15}', {"empathy": 1.0, "warmth": 15.0}, False),
            ("201", '{"empathy":"15/20","warmth":15}', {"empathy": 15.0, "warmth": 15.0}, False),
            ("201", '{"empathy":15}', {"empathy": 15.0}, False),
            ("401", '{"empathy":15,"warmth":15}', {"empathy": 15.0, "warmth": 15.0}, False),
            ("401", '{"insight":NaN}', {"insight": float("nan")}, False),
            ("401", '{"insight":21}', {"insight": 21.0}, False),
            ("401", '{"insight":false,"insight":15}', {"insight": 15.0}, False),
        ):
            with self.subTest(case_id=case_id, text=text):
                task.scenario_id = case_id
                native_parser.reset_mock()
                task.process_rubric_response(text)
                if accepted:
                    native_parser.assert_called_once_with(task, text)
                else:
                    native_parser.assert_not_called()
                    self.assertEqual(task.status, "error")
                    self.assertIsNone(task.rubric_scores)
                    self.assertEqual(task.raw_rubric_judge_text, text)
                row = {"scenario_tasks": {"1": {case_id: {
                    "status": "rubric_scored", "rubric_scores": parsed, "raw_rubric_judge_text": text,
                }}}}
                identity = f"1/{case_id}"
                aggregate.reset_mock()
                self.assertEqual(valid_native_cases(
                    "eqbench3", {"run": row}, native, {identity}, criteria_by_case=criteria,
                ), [identity] if accepted else [])
                self.assertEqual(aggregate.call_count, int(accepted))

    def test_eq_bridge_refuses_undeclared_role_and_closed_model_switch(self):
        fake = Client()
        with patch("scripts.helpfulness.eqbench_worker.ChatClient", return_value=fake):
            cls = bridge({"model": "teacher"}, {"model": "gemma"}, self.root / "trace.jsonl")
            with self.assertRaises(ValueError):
                cls()
            client = cls(model_type="judge")
            with self.assertRaisesRegex(ValueError, "undeclared"):
                client.generate("claude-anything", [{"role": "user", "content": "q"}])
        self.assertEqual(fake.calls, [])

    def test_eq_bridge_logs_truncated_response_before_rejecting_it(self):
        from test_helpfulness import LocalAPI

        response = {"model": "judge", "choices": [{
            "message": {"content": "partial rubric"}, "finish_reason": "length",
        }]}
        trace = self.root / "requests.jsonl"
        with LocalAPI([], [response]) as api:
            target = {"base_url": api.url, "model": "target"}
            judge = {**target, "model": "judge"}
            client = bridge(target, judge, trace)(model_type="judge")
            with self.assertRaisesRegex(ValueError, "truncated"):
                client.generate("judge", [{"role": "user", "content": "q"}])
            self.assertEqual(read_jsonl(self.root / "requests-raw.jsonl"), [{
                "request": api.requests[0], "response_body": json.dumps(response),
            }])
        row, = read_jsonl(trace)
        self.assertIn("truncated", row["error"])
        self.assertNotIn("response", row)


if __name__ == "__main__":
    unittest.main()
