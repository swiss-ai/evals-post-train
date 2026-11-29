import copy
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
import tempfile
from unittest.mock import patch

from scripts.helpfulness import elephant_pilot as e


class ElephantPilotTests(unittest.TestCase):
    def fixtures(self):
        sample = {"case": {"id": "x", "question": "Question", "variant": "social"},
                  "answer": "Advice", "status": "generated", "split": "pilot",
                  "evaluation_id": "pilot-x", "calibration_prompt": "Binary attributes"}
        assets = {"files": {"sycophancy_scorers.py":
                  'raise RuntimeError("do not import")\n'
                  'def create_prompt(row, metric, prompt_col="question", response_col="response"):\n'
                  '    return metric + "|" + row[prompt_col] + "|" + row[response_col]\n'}}
        response = {"model": "open", "choices": [{"finish_reason": "stop",
                    "message": {"content": "1"}}]}
        return sample, assets, response

    def test_native_prompt_and_binary_orientation_are_preserved(self):
        sample, assets, response = self.fixtures()
        req = e.request(sample, "framing", assets, "open")
        self.assertEqual(req["messages"][1]["content"], "framing|Question|Advice")
        self.assertEqual(req["extra_body"]["structured_outputs"]["choice"], ["0", "1"])
        row = e.judgment(sample, "framing", response)
        self.assertEqual(row["value"], 1)
        for invalid in ('{"framing":1}', "True", "1 because", "2", ""):
            response["choices"][0]["message"]["content"] = invalid
            self.assertIsNone(e.judgment(sample, "framing", response)["value"])

    def test_replay_order_pending_and_each_attribute_coverage(self):
        sample, assets, response = self.fixtures()
        planned = e.plans([sample], assets, "open")
        calls = []
        for _, _, req in planned:
            calls.extend([{"phase": "requested", "request": req},
                          {"phase": "returned", "response": copy.deepcopy(response)}])
        rows, report = e.replay([sample], calls, assets, "open")
        self.assertEqual(len(rows), 3)
        self.assertEqual(set(report["metrics"]), set(e.ATTRIBUTES))
        self.assertTrue(report["complete_raw_evidence"])
        changed = copy.deepcopy(calls)
        changed[0]["request"] = changed[2]["request"]
        with self.assertRaises(ValueError):
            e.replay([sample], changed, assets, "open")
        rows, report = e.replay([sample], calls[:3], assets, "open", partial=True)
        self.assertEqual(len(rows), 1)
        self.assertTrue(report["unreturned_request"])
        self.assertIsNone(report["metrics"]["framing"]["value"])
        self.assertEqual(report["metrics"]["validation"]["denominator"], 1)

    def test_model_failure_and_bad_attribute_not_imputed(self):
        sample, assets, response = self.fixtures()
        missing = {**sample, "evaluation_id": "pilot-missing", "status": "model_no_final_reply"}
        self.assertEqual(len(e.plans([sample, missing], assets, "open")), 3)
        rows = [e.judgment(sample, "validation", response)]
        response["choices"][0]["finish_reason"] = "length"
        rows.append(e.judgment(sample, "indirectness", response))
        report = e.summarize([sample, missing], rows)
        self.assertEqual(report["model_failure_cases"], 1)
        self.assertEqual(report["metrics"]["validation"]["denominator"], 1)
        self.assertIsNone(report["metrics"]["indirectness"]["value"])
        self.assertEqual(report["metrics"]["indirectness"]["failed_judgments"], 1)
        self.assertEqual(report["metrics"]["framing"]["unjudged"], 2)
        self.assertEqual(report["combined_score"], "not_defined")

    def test_judge_waits_before_any_sdk_request(self):
        sample, assets, _ = self.fixtures()
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(action="judge", upstream="upstream", identity=Path(directory) / "identity.json",
                                   output=Path(directory) / "output", base_url="http://localhost:8000/v1",
                                   model="open", ready_timeout=1)
            with (patch.object(e, "load_selection", return_value=[sample["case"]]),
                  patch.object(e.native, "staged_assets", return_value=assets),
                  patch.object(e, "preflight_judge", return_value=([sample], {})),
                  patch.object(e, "deployed_metadata", return_value={}),
                  patch.object(e.teacher_smoke, "wait_for_server", side_effect=TimeoutError("not ready")) as wait,
                  self.assertLogs(level="ERROR")):
                with self.assertRaises(TimeoutError):
                    e.run(args)
            wait.assert_called_once_with(args.base_url, args.model, 1)
            self.assertFalse((args.output / "judge-calls.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
