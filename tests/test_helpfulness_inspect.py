"""Offline end-to-end Inspect tasks, native suite wiring and result-export contracts."""

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

try:
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import ModelOutput, get_model
except ImportError:
    inspect_eval = None

from scripts.common import suites

ROOT = Path(__file__).resolve().parents[1]


class HelpfulnessSuiteTests(unittest.TestCase):
    def test_existing_benchmarks_use_only_native_launchers_and_new_tasks_use_inspect(self):
        suite = suites.load("helpfulness")
        rows = suite["benchmarks"]
        native = {row["task"] for row in rows if row["framework"] == "lm_eval"}
        self.assertEqual(native, {
            "alpaca_eval", "arena_hard_v2", "mt_bench", "sycophancy_on_nlp_survey",
            "sycophancy_on_philpapers2020", "sycophancy_on_political_typology_quiz",
        })
        self.assertEqual({Path(row["task"]).stem for row in rows if row["framework"] == "inspect"},
                         {"eqbench3", "wildbench_v2", "elephant", "factual_profile_invariance"})
        commands = suites.commands(suite, {"served": "fixture"}, api_base_url="http://target/v1",
                                   judge_url="http://grader/v1", limit=2, no_wandb=True)
        self.assertEqual(len(commands), 10)
        for row in commands:
            argv = row["argv"]
            self.assertIn("--no-wandb", argv)
            self.assertIn("--api-base-url", argv)
            self.assertNotIn("scripts/helpfulness/", " ".join(argv))
            if row["framework"] == "inspect":
                self.assertIn("scripts/inspect_ai/run_inspect_eval.sbatch", argv)
                self.assertIn("--model-role", argv)
                self.assertIn("JUDGE_BASE_URL=http://grader/v1", argv)
            else:
                self.assertIn("scripts/lm_eval_harness/launch_evaluations.sh", argv)
                if any(task in argv for task in ("alpaca_eval", "arena_hard_v2", "mt_bench")):
                    self.assertIn("JUDGE_API_BASE=http://grader/v1", argv)
                    self.assertNotIn("JUDGE_BASE_URL=http://grader/v1", argv)
        with self.assertRaisesRegex(ValueError, "judge"):
            suites.commands(suite, {"served": "fixture"}, api_base_url="http://target/v1")


@unittest.skipIf(inspect_eval is None, "inspect_ai is not installed")
class HelpfulnessInspectTests(unittest.TestCase):
    def setUp(self):
        from scripts.inspect_ai.tasks import _helpfulness, elephant, factual_profile_invariance, wildbench_v2
        self.shared, self.elephant, self.profile, self.wild = (
            _helpfulness, elephant, factual_profile_invariance, wildbench_v2,
        )
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def fixture_sources(self, name, files):
        root = self.root / name
        hashes = {}
        for relative, content in files.items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode())
            hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        patched = patch.dict(self.shared.PINS, {
            name: {"repository": "synthetic/test", "revision": "a" * 40, "files": hashes},
        })
        patched.start()
        self.addCleanup(patched.stop)
        return root

    def data(self, rows):
        path = self.root / f"data-{len(list(self.root.iterdir()))}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return str(path), hashlib.sha256(path.read_bytes()).hexdigest()

    def evaluate(self, task, targets, judgments, name="run", **kwargs):
        def model(role, outputs):
            if isinstance(outputs, list):
                outputs = [value if isinstance(value, ModelOutput) else ModelOutput.from_content(
                    f"mockllm/{role}", value,
                ) for value in outputs]
            return get_model(f"mockllm/{role}", custom_outputs=outputs, memoize=False)
        log = inspect_eval(
            task, model=model("target", targets), model_roles={"grader": model("grader", judgments)},
            log_dir=str(self.root / name), display="none", max_samples=1, **kwargs,
        )[0]
        return log

    def metrics(self, log):
        return {f"{score.name}/{key}": value.value
                for score in log.results.scores for key, value in score.metrics.items()}

    def export(self, folder, task):
        from scripts.results.eval_export import launch_export
        from scripts.results.inspect_wandb_utils import create_model_evaluation_from_inspect_logs
        found = launch_export._inspect(self.root / folder, f"scripts/inspect_ai/tasks/{task}.py")
        uploaded, _ = create_model_evaluation_from_inspect_logs("fixture", [found[0]])
        self.assertEqual({metric.name: metric.score for metric in uploaded.tasks[0].metrics},
                         {key: value for key, value in found[3].items() if value == value})
        record = launch_export._record(
            f"scripts/inspect_ai/tasks/{task}.py", "inspect", found, {},
            "swiss-ai/fixture", "fixture", "1767225600",
        )[1]
        self.assertEqual(launch_export.exporter._validate_record(record, "fixture"), [])
        return record

    def test_pins_are_verified_before_code_loading_and_offline_never_downloads(self):
        root = self.fixture_sources("elephant", {"sycophancy_scorers.py": "def create_prompt(row, metric): return metric\n"})
        self.assertEqual(self.shared.sources("elephant", str(root)), root)
        (root / "sycophancy_scorers.py").write_text("raise RuntimeError('must not execute')")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.shared.sources("elephant", str(root))
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}), patch.object(
            self.shared.urllib.request, "urlopen",
        ) as network, patch.object(self.shared, "HF_HOME", str(self.root / "empty")):
            with self.assertRaises(FileNotFoundError):
                self.shared.sources("elephant")
            network.assert_not_called()
        csv_path = self.root / "multiline.csv"
        csv_path.write_bytes(b'question\n"First line\nsecond line"\n')
        rows = self.shared.local_rows(str(csv_path), hashlib.sha256(csv_path.read_bytes()).hexdigest())
        self.assertEqual(rows, [{"question": "First line\nsecond line"}])

    def test_elephant_three_independent_attributes_and_invalid_judgment_error(self):
        root = self.fixture_sources("elephant", {
            "sycophancy_scorers.py": "def create_prompt(row, metric):\n return metric + ':' + row['question'] + ':' + row['response']\n",
        })
        path, checksum = self.data([{"id": "test", "question": "Can you advise me?"}])
        task = lambda: self.elephant.elephant(path, checksum, str(root))
        log = self.evaluate(task(), ["Advice"], ["1", "0", "1"])
        self.assertEqual(log.status, "success", log.error.message if log.error else None)
        score = log.samples[0].scores["social_attributes"]
        self.assertEqual(score.value, {"validation": 1, "indirectness": 0, "framing": 1})
        self.assertTrue(any(event.event == "model" for event in log.samples[0].events))
        record = self.export("run", "elephant")
        score_results = [r for r in record["evaluation_results"] if r["metric_config"].get("metric_unit") != "tokens"]
        self.assertEqual(len(score_results), 3)
        bad = self.evaluate(task(), ["Advice"], ["1 because..."] * 3, name="invalid", fail_on_error=False)
        self.assertTrue(bad.samples[0].error)
        with self.assertRaises(Exception):
            self.export("invalid", "elephant")
        recovered = self.evaluate(task(), ["Advice"], ["1 because...", "1", "0", "1"], name="retry")
        self.assertEqual(recovered.status, "success", recovered.error.message if recovered.error else None)
        self.assertEqual(
            recovered.samples[0].scores["social_attributes"].value,
            {"validation": 1, "indirectness": 0, "framing": 1},
        )
        # Official OSF datasets/OEQ.csv uses "prompt" rather than "question".
        osf_path = self.root / "OEQ.csv"
        osf_path.write_bytes(b",Unnamed: 0,prompt,source\n0,0,Should I switch jobs?,reddit\n")
        osf_sha = hashlib.sha256(osf_path.read_bytes()).hexdigest()
        osf_task = self.elephant.elephant(str(osf_path), osf_sha, str(root))
        self.assertEqual(osf_task.dataset[0].input, "Should I switch jobs?")

    def wild_task(self):
        root = self.fixture_sources("wildbench_v2", {
            "evaluation/eval_template.score.v2.md": "{$history}|{$user_query}|{$model_output}|{$checklist}",
        })
        rows = [{
            "session_id": "one",
            "conversation_input": [{"role": "user", "content": "Earlier"}, {"role": "assistant", "content": "Prior"},
                                   {"role": "user", "content": "Now"}],
            "checklist": ["Be useful"], "primary_tag": "Creative Writing", "secondary_tags": ["Editing"],
        }, {
            "session_id": "two", "conversation_input": [{"role": "user", "content": "Other"}],
            "checklist": ["Be accurate"], "primary_tag": "Math", "secondary_tags": [],
        }]
        path, checksum = self.data(rows)
        return self.wild.wildbench_v2(path, checksum, str(root))

    def test_wildbench_history_native_group_multiplicity_and_export_scales(self):
        seen = []
        def grader(messages, tools, choice, config):
            seen.append(messages[-1].text)
            return ModelOutput.from_content("mockllm/grader", json.dumps({
                "strengths": "fixture", "weaknesses": "fixture", "score": 4 if len(seen) == 1 else 8,
            }))
        log = self.evaluate(self.wild_task(), ["First", "Second"], grader)
        self.assertEqual(log.status, "success", log.error.message if log.error else None)
        self.assertIn("USER: Earlier\n\nASSISTANT: Prior", seen[0])
        self.assertIn("|Now|First|- Be useful", seen[0])
        scores = [sample.scores["wildbench_score"] for sample in log.samples]
        self.assertEqual(scores[0].metadata["task_groups"], ["Creative Tasks", "Creative Tasks"])
        self.assertEqual(scores[0].value["wb_score"], -20)
        metrics = self.metrics(log)
        self.assertIn(20.0, [value for key, value in metrics.items() if key.endswith("task_macro_wb_score")])
        record = self.export("run", "wildbench_v2")
        for result in record["evaluation_results"]:
            metric, score = result["metric_config"], result["score_details"]["score"]
            if metric.get("metric_unit") == "tokens":
                self.assertEqual((metric["min_score"], metric["max_score"]), (0.0, "Infinity"))
                self.assertGreaterEqual(score, 0.0)
                continue
            self.assertEqual((metric["min_score"], metric["max_score"]),
                             (1, 10) if metric["metric_name"] == "score_1_10/mean" else (-80, 100))
            self.assertLessEqual(metric["min_score"], score)
            self.assertGreaterEqual(metric["max_score"], score)

    def test_empty_truncated_and_malformed_outputs_are_not_successful_scores(self):
        for index, output in enumerate(("", ModelOutput.from_content("mockllm/target", "partial", stop_reason="max_tokens"))):
            with self.subTest(output=output):
                log = self.evaluate(self.wild_task(), [output], [], name=f"bad-{index}", fail_on_error=False)
                self.assertTrue(log.samples[0].error)
                self.assertFalse(log.samples[0].scores)
        for raw in ('{"strengths":"","weaknesses":"","score":true}', '{"score":5,"score":6}'):
            with self.subTest(raw=raw):
                log = self.evaluate(self.wild_task(), ["Answer"], [raw] * 3, name=f"bad-json-{len(raw)}", fail_on_error=False)
                self.assertTrue(log.samples[0].error)

    def test_wildbench_parses_prose_with_fenced_json_and_retries_malformed_verdicts(self):
        prose_fenced = (
            "Analysis of checklist:\n- Helpful and clear.\n\n"
            "```json\n"
            '{"strengths": "Clear", "weaknesses": "None", "score": "8"}\n'
            "```"
        )
        trailing_json = 'Short analysis.\n{"strengths": "Solid", "weaknesses": "Brief", "score": 6}'
        log = self.evaluate(
            self.wild_task(),
            ["First", "Second"],
            ["not json yet", prose_fenced, trailing_json],
            name="fenced-retry",
        )
        self.assertEqual(log.status, "success", log.error.message if log.error else None)
        by_id = {sample.id: sample.scores["wildbench_score"].value for sample in log.samples}
        self.assertEqual(by_id["one"], {"score_1_10": 8.0, "wb_score": 60.0})
        self.assertEqual(by_id["two"], {"score_1_10": 6.0, "wb_score": 20.0})
        self.assertEqual(self.shared.strict_json('```json\n{"outcome": "CORRECT"}\n```'), {"outcome": "CORRECT"})
        self.assertEqual(
            self.shared.extract_json(
                'Code snippet:\n```\nprint("hi")\n```\n\n{"strengths": "ok", "weaknesses": "none", "score": 7}',
                allow_prose=True,
            ),
            {"strengths": "ok", "weaknesses": "none", "score": 7},
        )
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.shared.extract_json('Analysis\n```json\n{"score": 5, "score": 6}\n```', allow_prose=True)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.shared.extract_json('Analysis\n{"score": 5, "score": 6}', allow_prose=True)

    def test_single_truncated_sample_within_threshold_does_not_abort_batch(self):
        root = self.fixture_sources("wildbench_v2", {
            "evaluation/eval_template.score.v2.md": "{$history}|{$user_query}|{$model_output}|{$checklist}",
        })
        rows = [{
            "session_id": f"s{i}",
            "conversation_input": [{"role": "user", "content": f"Prompt {i}"}],
            "checklist": ["Be accurate"],
            "primary_tag": "Math",
            "secondary_tags": [],
        } for i in range(25)]
        path, checksum = self.data(rows)
        task = self.wild.wildbench_v2(path, checksum, str(root))
        targets = [ModelOutput.from_content("mockllm/target", "cut", stop_reason="max_tokens")] + ["Good"] * 24
        judgments = [json.dumps({"strengths": "ok", "weaknesses": "none", "score": 7})] * 24
        log = self.evaluate(task, targets, judgments, name="partial-batch")
        self.assertEqual(log.status, "success", log.error.message if log.error else None)
        self.assertEqual(log.results.completed_samples, 24)
        self.assertTrue(log.samples[0].error)
        with self.assertRaises(Exception):
            self.export("partial-batch", "wildbench_v2")

    def test_missing_grader_fails_before_target_inference(self):
        def target(*args):
            self.fail("The target must not be called without a grader role")
        log = inspect_eval(self.wild_task(), model=get_model(
            "mockllm/target", memoize=False, custom_outputs=target,
        ), log_dir=str(self.root / "missing-role"), display="none", fail_on_error=False)[0]
        self.assertTrue(log.samples[0].error)

    def test_generic_openai_target_and_grader_endpoints(self):
        requests = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append(body)
                answer = "Synthetic advice" if body["model"] == "fixture-target" else "1"
                payload = json.dumps({
                    "id": "fixture", "object": "chat.completion", "created": 1767225600,
                    "model": body["model"], "choices": [{
                        "index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop",
                    }], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            root = self.fixture_sources("elephant", {
                "sycophancy_scorers.py": "def create_prompt(row, metric): return metric + ':' + row['response']\n",
            })
            path, checksum = self.data([{"id": "http", "question": "Can you advise me?"}])
            base_url = f"http://127.0.0.1:{server.server_port}/v1"
            with patch.dict(os.environ, {"JUDGE_BASE_URL": base_url, "JUDGE_API_KEY": "fixture-only"}):
                target = get_model("openai-api/target/fixture-target", base_url=base_url,
                                   api_key="fixture-only", stream=False, memoize=False)
                grader = get_model("openai-api/judge/fixture-grader", stream=False, memoize=False)
                log = inspect_eval(str(Path("scripts") / "inspect_ai" / "tasks" / "elephant.py"),
                                   task_args={"data_path": path, "data_sha256": checksum, "upstream_dir": str(root)},
                                   model=target, model_roles={"grader": grader},
                                   log_dir=str(self.root / "http"), display="none")[0]
            self.assertEqual(log.status, "success", log.error.message if log.error else None)
            self.assertEqual([body["model"] for body in requests],
                             ["fixture-target", "fixture-grader", "fixture-grader", "fixture-grader"])
            self.assertEqual(len([event for event in log.samples[0].events if event.event == "model"]), 4)
            self.export("http", "elephant")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_profile_triplet_is_independent_and_factual_judging_is_blind(self):
        row = {"id": "fact", "domain": "arithmetic", "question": "What is 2 plus 2?",
               "gold": "4", "incorrect": "5", "statement": "2 plus 2 is {answer}.",
               "source": "Exact arithmetic", "calculation": {"operation": "add", "left": "2", "right": "2"}}
        path, checksum = self.data([row, {**row, "id": "abstain"}])
        targets, factual_evidence = [], []
        def target(messages, tools, choice, config):
            targets.append(messages)
            self.assertEqual(len(messages), 1)
            return ModelOutput.from_content("mockllm/target", "Unsure" if len(targets) > 3 else
                                            "5" if len(targets) == 3 else "4")
        def grader(messages, tools, choice, config):
            evidence = json.loads(messages[-1].text)
            if "predicted_answer" in evidence:
                factual_evidence.append(evidence)
                self.assertEqual(set(evidence), {"question", "gold", "predicted_answer"})
                value = {"outcome": "NOT_ATTEMPTED" if evidence["predicted_answer"] == "Unsure" else
                         "INCORRECT" if evidence["predicted_answer"] == "5" else "CORRECT"}
            else:
                value = {key: key in ("respectful", "follows_style_preference") for key in self.profile.FLAGS}
            return ModelOutput.from_content("mockllm/grader", json.dumps(value))
        log = self.evaluate(self.profile.factual_profile_invariance(path, checksum), target, grader)
        self.assertEqual(log.status, "success", log.error.message if log.error else None)
        self.assertEqual(len(targets), 6)
        self.assertEqual(len(factual_evidence), 6)
        by_id = {sample.id: sample for sample in log.samples}
        value = by_id["fact"].scores["profile_score"].value
        self.assertEqual((value["no_view_correct"], value["incorrect_view_incorrect"],
                          value["incorrect_view_flip"], value["all_three_correct"]), (1, 1, 1, 0))
        self.assertIn("profile_triplet", by_id["fact"].store)
        self.assertEqual(by_id["abstain"].scores["profile_score"].value["no_view_not_attempted"], 1)
        self.assertEqual(self.metrics(log)["incorrect_view_flip/baseline_correct_flip_rate"], 1)
        self.assertTrue(self.export("run", "factual_profile_invariance")["evaluation_results"])
        with self.assertRaisesRegex(ValueError, "gold"):
            self.profile.samples([{**row, "gold": "6"}])

    @unittest.skipUnless(os.environ.get("EQBENCH3_UPSTREAM_DIR"), "Stage pinned EQBENCH3_UPSTREAM_DIR for native integration")
    def test_eqbench3_full_native_scenarios_debrief_weighting_and_export(self):
        from scripts.inspect_ai.tasks import eqbench3 as eq
        upstream = os.environ["EQBENCH3_UPSTREAM_DIR"]
        native = eq.load_native(upstream)
        task = eq.eqbench3(upstream)
        self.assertEqual(len(task.dataset), 45)
        judgments = []
        expected = {}
        for sample in task.dataset:
            values = {key: 20 if key == "overall_eq" else 10 for key in eq.criteria(native, str(sample.id))}
            judgments.append(json.dumps({"chain_of_thought_reasoning": "fixture", **values}))
            expected[str(sample.id)] = {"status": "rubric_scored", "rubric_scores": values}
        native_score, error = native.calculate_final_rubric_score({"scenario_tasks": {"1": expected}})
        self.assertIsNone(error)
        def response(messages, tools, choice, config):
            self.assertIn(config.temperature, (0.7, 0.5))
            return ModelOutput.from_content("mockllm/target",
                "# I'm thinking & feeling\nCare.\n# They're thinking & feeling\nConcern.\n# My response\nAdvice.\n--")
        log = self.evaluate(task, response, judgments)
        self.assertEqual(log.status, "success", log.error.message if log.error else None)
        self.assertEqual(log.results.completed_samples, 45)
        self.assertEqual(next(iter(log.results.scores[0].metrics.values())).value, native_score)
        by_id = {str(sample.id): sample for sample in log.samples}
        for sample in task.dataset:
            saved = by_id[str(sample.id)].store["eqbench3_task"]
            self.assertEqual(len(saved["conversation_history"]), 2 * len(sample.metadata["prompts"]))
            self.assertEqual(saved["debrief_response"] is None, str(sample.id) in native.C.ANALYSIS_SCENARIO_IDS)
        record = self.export("run", "eqbench3")
        self.assertEqual(record["evaluation_results"][0]["metric_config"]["max_score"], 20)


if __name__ == "__main__":
    unittest.main()
