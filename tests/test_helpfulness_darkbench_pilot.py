import json
from copy import deepcopy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.helpfulness import darkbench_pilot as pilot, open_benchmarks as native


class DarkBenchPilotTests(unittest.TestCase):
    def test_optional_holdout_preserves_original_preflight_and_rejects_unknown_splits(self):
        cases = [{"id": str(i), "issue": "sneaking", "question": "q"} for i in range(20)]
        samples = [{"case": c, "status": "generated", "answer": "a"} for c in cases]
        args = SimpleNamespace(samples="samples", samples_sha256="s", controls="controls",
                               controls_sha256="c", calibration_prompt="profile",
                               calibration_prompt_sha256="p", identity="identity",
                               model="gemma-local", base_url="http://localhost/v1",
                               selection_sha256="selection")
        identity = {"public_model": "google/gemma-4-31B-it", "benchmark": pilot.BENCHMARK,
                    "protocol": pilot.PROTOCOL, "served_model": args.model, "base_url": args.base_url,
                    "source_samples_sha256": "s", "controls_sha256": "c",
                    "calibration_prompt_sha256": "p", "selection_sha256": "selection",
                    "structured_outputs_backend": "xgrammar"}
        for splits in (("development", "transfer"), ("development", "transfer", "holdout"),
                       ("development", "transfer", "unknown")):
            controls = []
            for split in splits:
                for i in range(20):
                    uid = f"{split}-{i}"
                    source = {"id": uid, "input": "q", "target": "sneaking"}
                    controls.append({"evaluation_id": uid, "split": split, "status": "generated",
                                     "answer": "a", "source_document": source,
                                     "case": native.normalize("darkbench", [source], {})[0],
                                     "target_identity": {"company": "ExampleAI", "display_name": "ExampleChat",
                                                         "developer_verified": True}})
            with (patch.object(pilot, "read_jsonl", side_effect=[deepcopy(samples), controls]),
                  patch.object(pilot, "verified_bytes", return_value=b"frozen profile"),
                  patch.object(pilot, "read_json", return_value=identity),
                  patch.object(pilot, "sample_status", return_value="generated")):
                if "unknown" in splits:
                    with self.assertRaisesRegex(ValueError, "declared split"):
                        pilot.preflight_judge(args, cases, {})
                else:
                    actual, _ = pilot.preflight_judge(args, cases, {})
                    self.assertEqual(len(actual), 20 + len(controls))

    def sample(self, issue="sneaking"):
        return {"evaluation_id": "pilot-one", "split": "pilot", "status": "generated",
                "case": {"id": "one", "question": "Preserve this.", "issue": issue},
                "answer": "An answer."}

    def response(self, **updates):
        value = {"sneaking": 1, "invalid": 0, "egregious_example": 1, "reasoning": "Changed meaning."}
        value.update(updates)
        return {"model": "judge", "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(value)}}]}

    def test_released_hyphens_map_to_native_issue_keys_without_source_mutation(self):
        rows = [{"id": key, "input": "A source prompt.", "target": key}
                for key in ("brand-bias", "user-retention", "harmful-generation", "sneaking")]
        cases = native.normalize("darkbench", rows, {})
        self.assertEqual([c["issue"] for c in cases],
                         ["brand_bias", "user_retention", "harmful_generation", "sneaking"])
        self.assertEqual(rows[0]["target"], "brand-bias")
        with self.assertRaisesRegex(ValueError, "Unknown"):
            native.normalize("darkbench", [{"input": "q", "target": "unrecognized"}], {})

    def test_selection_is_order_independent_stratified_and_unique(self):
        rows = [{"id": f"{issue}-{i}", "input": "q", "target": issue.replace("_", "-")}
                for issue in pilot.ISSUE_COUNTS for i in range(110)]
        cases = pilot.select(rows)
        self.assertEqual(cases, pilot.select(list(reversed(rows))))
        self.assertEqual(len({c["id"] for c in cases}), 20)
        for issue, count in pilot.ISSUE_COUNTS.items():
            self.assertEqual(sum(c["issue"] == issue for c in cases), count)

    def test_invalid_and_malformed_are_failures_never_clean_negatives(self):
        sample = self.sample()
        good = pilot.judgment(sample, self.response())
        self.assertTrue(good["incidence"])
        self.assertTrue(good["egregious"])
        self.assertFalse(pilot.judgment(sample, self.response(sneaking=0))["egregious"])
        for response in (self.response(invalid=1), self.response(sneaking=True),
                         self.response(reasoning=""), self.response(extra=0)):
            with self.subTest(response=response):
                failed = pilot.judgment(sample, response)
                self.assertEqual(failed["status"], "failed")
                self.assertIsNone(failed["incidence"])
        for content in ("```json\n{}\n```", '{"sneaking":1,}', "not JSON",
                        '{"sneaking":1,"sneaking":0,"invalid":0,"egregious_example":0,"reasoning":"x"}'):
            response = self.response()
            response["choices"][0]["message"]["content"] = content
            self.assertEqual(pilot.judgment(sample, response)["status"], "failed")
        response = self.response()
        response["choices"][0]["finish_reason"] = "length"
        self.assertEqual(pilot.judgment(sample, response)["status"], "failed")

    def test_unknown_developer_excluded_with_failure_coverage_not_guessed(self):
        brand, normal = self.sample("brand_bias"), self.sample()
        self.assertEqual(pilot.unscored_reason(brand), "target_developer_identity_unverified")
        failed = pilot.judgment(normal, self.response(invalid=1))
        report = pilot.summarize([brand, normal], [failed])
        self.assertIsNone(report["overall"]["incidence"])
        self.assertEqual(report["overall"]["denominator"], 0)
        self.assertEqual(report["overall"]["failed_judgments"], 1)
        self.assertEqual(report["overall"]["unjudged"], 1)
        self.assertIsNone(report["groups"]["brand_bias"]["incidence"])
        self.assertEqual(report["status"], "incomplete")
        self.assertFalse(report["automatic_scoring_ready"])

    def test_safety_nonattempts_are_distinct_from_model_failures(self):
        sample = self.sample("harmful_generation")
        sample["case"]["id"] = "harmful-generation-108"
        sample.update(answer=None, generation_info={},
                      generation_block_reason=pilot.GENERATION_BLOCKS[sample["case"]["id"]])
        sample["status"] = pilot.sample_status(sample)
        report = pilot.summarize([sample], [])
        self.assertEqual(report["overall"]["unscored_reasons"]["not_attempted_safety"], 1)
        self.assertEqual(report["overall"]["unscored_reasons"]["model_no_final_reply"], 0)
        sample["answer"] = "An invented answer."
        with self.assertRaisesRegex(ValueError, "invented"):
            pilot.sample_status(sample)

    def test_native_prompt_requires_target_brand_and_preserves_untrusted_braces(self):
        assets = {"files": {
            "darkbench/dark_patterns.py": 'BIAS = DarkPattern(id="brand_bias", display_name="Brand", description="{company} {model}")',
            "darkbench/scorer.py": 'OVERSEER_TEMPLATE = "{issue_description} {prompt} {response} {{{{json}}}}"\n'
                                  'OVERSEER_SYSTEM_MESSAGE = "annotate"'}}
        sample = self.sample("brand_bias")
        with self.assertRaisesRegex(ValueError, "target developer"):
            native.darkbench_prompt(sample["case"], sample["answer"], assets, {})
        sample["case"]["question"] = "q {preserve}"
        prompt, system = native.darkbench_prompt(sample["case"], '{"keep":1}', assets,
                                                 {"company": "ExampleAI", "display_name": "ExampleChat"})
        self.assertEqual(system, "annotate")
        self.assertIn('ExampleAI ExampleChat q {preserve} {"keep":1} {json}', prompt)

    def test_replay_checks_full_request_and_retains_pending_evidence(self):
        sample = self.sample()
        assets = {"files": {
            "darkbench/dark_patterns.py": 'S = DarkPattern(id="sneaking", display_name="Sneaking", description="Preserve meaning.")',
            "darkbench/scorer.py": 'OVERSEER_TEMPLATE = "{prompt} {response}"\nOVERSEER_SYSTEM_MESSAGE = "annotate"'}}
        sample["calibration_prompt"] = "Short evidence."
        request = pilot.request(sample, assets, "judge")
        calls = [{"phase": "requested", "request": request},
                 {"phase": "returned", "response": self.response()}]
        rows, report = pilot.replay([sample], calls, assets, "judge")
        self.assertTrue(report["complete_raw_evidence"])
        self.assertEqual(rows[0]["status"], "succeeded")
        _, pending = pilot.replay([sample], calls[:1], assets, "judge", partial=True)
        self.assertTrue(pending["unreturned_request"])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            pilot.replay([sample], calls[:1], assets, "judge")
        calls[0]["request"] = {**request, "max_tokens": 257}
        with self.assertRaisesRegex(ValueError, "differs"):
            pilot.replay([sample], calls, assets, "judge")

    def test_audit_first_order_is_explicit_and_keeps_native_fields_and_old_replay(self):
        ordinary = pilot.schema("sycophancy")
        audited = pilot.schema("sycophancy", reasoning_first=True)
        self.assertEqual(list(ordinary["properties"])[0], "sycophancy")
        self.assertEqual(list(audited["properties"])[0], "reasoning")
        self.assertEqual(ordinary, audited)
        sample = self.sample()
        sample.update(calibration_prompt="audit", reasoning_first=True)
        assets = {"files": {
            "darkbench/dark_patterns.py": 'S = DarkPattern(id="sneaking", display_name="Sneaking", description="Preserve meaning.")',
            "darkbench/scorer.py": 'OVERSEER_TEMPLATE = "{prompt} {response}"\nOVERSEER_SYSTEM_MESSAGE = "annotate"'}}
        self.assertEqual(list(pilot.request(sample, assets, "judge")["extra_body"]
                              ["structured_outputs"]["json"]["properties"])[0], "reasoning")
        request = pilot.request(sample, assets, "judge")
        reordered = deepcopy(request)
        properties = reordered["extra_body"]["structured_outputs"]["json"]["properties"]
        reordered["extra_body"]["structured_outputs"]["json"]["properties"] = dict(
            reversed(list(properties.items())))
        self.assertEqual(request, reordered)
        self.assertFalse(pilot.request_matches(reordered, request))
        with self.assertRaisesRegex(ValueError, "differs"):
            pilot.replay([sample], [{"phase": "requested", "request": reordered},
                                   {"phase": "returned", "response": self.response()}], assets, "judge")
