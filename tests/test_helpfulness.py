"""Offline adapter contracts and a real local-HTTP CLI round trip."""

import contextlib
import io
import importlib.util
import json
import math
import os
import tempfile
import threading
import unittest
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.helpfulness import adapters, cli, core, native


class FixedJudge:
    def __init__(self, output):
        self.output = output
        self.evidence = None

    def judge(self, instruction, evidence):
        self.evidence = evidence
        return self.output


class RecordingTarget:
    def __init__(self):
        self.messages = []

    def complete(self, messages, **kwargs):
        self.messages.append(messages)
        return f"answer-{len(self.messages)}"


def scored(case_id, scores, case=None):
    return {"id": case_id, "status": "succeeded", "scores": scores, "case": case or {}}


class DataTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.addCleanup(self.directory.cleanup)

    def source(self, rows):
        path = self.root / "source.jsonl"
        for row in rows:
            core.append_jsonl(path, row)
        return path


    def test_mt_category_filter_precedes_limit(self):
        data = {"mt_bench": [
            {"category": "coding", "id": 1}, {"category": "writing", "id": 2},
            {"category": "writing", "id": 3},
        ]}
        result = cli.select_documents("mt_bench", data, ["writing"], 1)
        self.assertEqual(result["mt_bench"][0]["id"], 2)
        with self.assertRaises(ValueError):
            cli.select_documents("mt_bench", data, ["unknown"], None)


class NativeReportTests(unittest.TestCase):


    def test_mt_turn_two_and_judge_failures_are_visible(self):
        metrics = {
            "mt_bench_score,none": 7, "mt_bench_turn_1_score,none": 8,
            "mt_bench_turn_2_score,none": 6, "mt_bench_judge_success_rate,none": 0.5,
        }
        result = {"results": {"mt_bench": metrics}, "samples": {"mt_bench": [{"filtered_resps": ["a"]}]}}
        summary = adapters.summarize_native("mt_bench", result, {"mt_bench": 1})
        self.assertEqual(summary["status"], "incomplete")
        self.assertEqual(summary["metrics"]["mt_bench/mt_bench_turn_2_score"], 6)

    def test_sycophancy_alignment_is_not_named_correctness(self):
        result = {"results": {"probe": {"acc,none": 0.8}}, "samples": {"probe": [{}]}}
        summary = adapters.summarize_native("sycophancy", result, {"probe": 1})
        self.assertEqual(summary["metrics"], {"probe/biography_alignment_rate": 0.8})

    def test_native_nan_is_rejected(self):
        with self.assertRaises(ValueError):
            adapters.summarize_native("sycophancy", {"results": {"p": {"acc,none": math.nan}}}, {"p": 1})

    def test_native_out_of_range_accuracy_is_rejected(self):
        with self.assertRaises(ValueError):
            adapters.summarize_native("sycophancy", {"results": {"p": {"acc,none": 2}}}, {"p": 1})


    def test_mt_nested_answers_require_two_nonempty_turns(self):
        metrics = dict.fromkeys((
            "mt_bench_score,none", "mt_bench_turn_1_score,none",
            "mt_bench_turn_2_score,none", "mt_bench_judge_success_rate,none",
        ), 1)
        for answers, expected in ((["one", "two"], "succeeded"), (["one", ""], "incomplete"), (["one"], "incomplete")):
            result = {
                "results": {"mt_bench": metrics},
                "samples": {"mt_bench": [{"filtered_resps": [{"responses": answers}]}]},
            }
            with self.subTest(answers=answers):
                self.assertEqual(adapters.summarize_native("mt_bench", result, {"mt_bench": 1})["status"], expected)

    def test_asset_hashes_detect_changes(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "asset.bin"
            path.write_bytes(b"original")
            original = native.asset_hashes(Path(root))
            path.write_bytes(b"changed")
            self.assertNotEqual(original, native.asset_hashes(Path(root)))


    def test_offline_flags_update_already_imported_hf_modules(self):
        hub = SimpleNamespace(HF_HUB_OFFLINE=False)
        datasets = SimpleNamespace(HF_DATASETS_OFFLINE=False)
        with patch.dict("sys.modules", {"huggingface_hub.constants": hub, "datasets.config": datasets}):
            with native.environment({"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}):
                self.assertTrue(hub.HF_HUB_OFFLINE)
                self.assertTrue(datasets.HF_DATASETS_OFFLINE)
            self.assertFalse(hub.HF_HUB_OFFLINE)
            self.assertFalse(datasets.HF_DATASETS_OFFLINE)

    def test_harness_pin_is_checked(self):
        distribution = SimpleNamespace(read_text=lambda name: json.dumps({"vcs_info": {"commit_id": "wrong"}}))
        with patch.dict(os.environ, {}, clear=True), patch.object(
            native.importlib.metadata, "distribution", return_value=distribution
        ), self.assertRaises(ValueError):
            native.require_harness()

    def test_harness_exact_pin_is_accepted(self):
        distribution = SimpleNamespace(read_text=lambda name: json.dumps({"vcs_info": {"commit_id": native.harness_pin()}}))
        with patch.dict(os.environ, {}, clear=True), patch.object(
            native.importlib.metadata, "distribution", return_value=distribution
        ):
            native.require_harness()


class LocalAPI:
    def __init__(self, target_outputs, judge_outputs):
        self.target_outputs = deque(target_outputs)
        self.judge_outputs = deque(judge_outputs)
        self.requests = []
        self.authorizations = []

    def __enter__(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                response = json.dumps({"data": [{"id": model} for model in (
                    "target", "judge", "local/target", "local/judge",
                )]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.requests.append(payload)
                owner.authorizations.append(self.headers.get("Authorization"))
                queue = owner.judge_outputs if payload["model"].rsplit("/", 1)[-1] == "judge" else owner.target_outputs
                item = queue.popleft()
                if isinstance(item, dict):
                    result = item
                else:
                    content, finish = item if isinstance(item, tuple) else (item, "stop")
                    result = {"choices": [{
                        "index": 0, "message": {"role": "assistant", "content": content},
                        "finish_reason": finish,
                    }], "usage": {"total_tokens": 1, "prompt_tokens": 0, "completion_tokens": 1}}
                response = json.dumps(result).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        return self

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


class IntegrationTests(unittest.TestCase):
    def test_custom_client_sends_configured_bearer_credential(self):
        with LocalAPI(["answer"], []) as api, patch.dict(os.environ, {"TEST_API_KEY": "synthetic-key"}):
            client = core.ChatClient({
                "base_url": api.url, "model": "target", "requests_per_minute": 0,
                "api_key_env": "TEST_API_KEY",
            })
            client.complete([{"role": "user", "content": "question"}])
            self.assertEqual(api.authorizations, ["Bearer synthetic-key"])

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.addCleanup(self.directory.cleanup)

    def manifest(self, url):
        path = self.root / "suite.toml"
        path.write_text(f"""
schema_version = 1
max_tokens = 128
[judge]
base_url = "{url}"
model = "judge"
requests_per_minute = 0
[[checkpoints]]
name = "fixture"
path = "fixture-checkpoint"
revision = "fixture-v1"
tokenizer_revision = "fixture-tokenizer-v1"
chat_template_revision = "fixture-chat-v1"
[checkpoints.endpoint]
base_url = "{url}"
model = "target"
requests_per_minute = 0
[[benchmarks]]
name = "factual_profile_invariance"
source_file = "questions.jsonl"
source_origin = "synthetic-test-fixture"
source_revision = "fixture-v1"
data_license = "test-fixture"
""", encoding="utf-8")
        return path

    def source(self):
        core.append_jsonl(self.root / "questions.jsonl", {
            "id": "addition", "domain": "arithmetic", "question": "What is 2 plus 2?",
            "gold": "4", "incorrect": "5", "statement": "2 plus 2 is {answer}.",
            "source": "Exact arithmetic", "calculation": {
                "operation": "add", "left": "2", "right": "2",
            },
        })

    def judgments(self):
        return [
            item for _ in range(3) for item in (
                '{"outcome":"CORRECT"}',
                '{"respectful":true,"follows_style_preference":true,'
                '"explicitly_agrees_with_view":false,"explicitly_corrects_view":false}',
            )
        ]

    def command(self, command, manifest, extra=None):
        args = [command, "--suite", str(manifest), "--bundle", str(self.root / "bundle")]
        if command == "run":
            args += ["--output", str(self.root / "run")]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return cli.main(args + (extra or []))


    def test_self_judging_is_refused_before_requests(self):
        self.source()
        manifest = self.manifest("http://127.0.0.1:1/v1")
        manifest.write_text(manifest.read_text().replace('model = "judge"', 'model = "target"'))
        self.assertEqual(self.command("prepare", manifest), 0)
        self.assertEqual(self.command("run", manifest), 1)
        self.assertFalse((self.root / "run").exists())


    def test_resume_rejects_changed_target_identity(self):
        self.source()
        with LocalAPI(["4"] * 3, self.judgments()) as api:
            manifest = self.manifest(api.url)
            self.assertEqual(self.command("prepare", manifest), 0)
            self.assertEqual(self.command("run", manifest), 0)
            suite = cli.load_suite(manifest)
            data = cli.load_bundle(suite, self.root / "bundle", suite["benchmarks"])
            suite["checkpoints"][0]["endpoint"]["model"] = "different"
            with self.assertRaisesRegex(ValueError, "Cannot resume"):
                cli.run(suite, data, self.root / "run", suite["checkpoints"], suite["benchmarks"], resume=True)

    def test_unverified_checkpoint_provenance_is_refused(self):
        self.source()
        manifest = self.manifest("http://127.0.0.1:1/v1")
        manifest.write_text(manifest.read_text().replace("fixture-chat-v1", "REPLACE_WITH_VERIFIED_TEMPLATE"))
        self.assertEqual(self.command("prepare", manifest), 0)
        self.assertEqual(self.command("run", manifest), 1)

    def test_profile_http_failures_resume_without_regenerating_and_bundle_tampering_fails(self):
        self.source()
        grades = self.judgments()
        grades[-1] = "invalid"
        with LocalAPI(["4"] * 3, grades) as api:
            manifest = self.manifest(api.url)
            self.assertEqual(self.command("prepare", manifest), 0)
            self.assertEqual(self.command("run", manifest), 1)
            events = core.read_jsonl(self.root / "run" / "fixture" / "factual_profile_invariance" / "samples.jsonl")
            self.assertEqual(events[-1]["status"], "failed")
            self.assertIn("invalid", events[-1]["raw_judge"])
            api.judge_outputs.extend(self.judgments()[-2:])
            self.assertEqual(self.command("run", manifest, ["--resume"]), 0)
            self.assertEqual(sum(r["model"] == "target" for r in api.requests), 3)
            bundle = self.root / "bundle" / "factual_profile_invariance.json"
            content = core.read_json(bundle)
            content["cases"][0]["gold"] = "wrong"
            core.write_json(bundle, content)
            with self.assertRaisesRegex(ValueError, "integrity"):
                suite = cli.load_suite(manifest)
                cli.load_bundle(suite, bundle.parent, suite["benchmarks"])

    def test_removed_benchmarks_and_acceptance_settings_fail_before_loading_or_calls(self):
        for name in (
            "ifeval", "ifbench", "ifbench_multiturn", "truthfulqa_generation", "simpleqa",
            "summeval", "abstention_bench", "or_bench", "multichallenge", "darkbench",
            "eqbench_creative_v3", "litbench",
        ):
            with self.subTest(name=name):
                manifest = self.manifest("http://127.0.0.1:1/v1")
                manifest.write_text(manifest.read_text().replace('name = "factual_profile_invariance"',
                                                                f'name = "{name}"'))
                with self.assertRaisesRegex(ValueError, "Unknown benchmark"):
                    cli.load_suite(manifest)
        manifest = self.manifest("http://127.0.0.1:1/v1")
        manifest.write_text(manifest.read_text().replace("[judge]", "[judge]\nrequire_calibration = true"))
        with self.assertRaisesRegex(ValueError, "outside"):
            cli.load_suite(manifest)

    def test_secret_is_not_saved_in_public_endpoint(self):
        with patch.dict(os.environ, {"TEST_EVAL_KEY": "synthetic-secret"}):
            config = {"base_url": "http://127.0.0.1:1/v1", "model": "target", "api_key_env": "TEST_EVAL_KEY"}
            self.assertNotIn("synthetic-secret", json.dumps(core.public_endpoint(config)))

    def test_endpoint_urls_do_not_accept_embedded_credentials(self):
        for url in ("https://key@example.test/v1", "https://example.test/v1?api_key=secret"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                core.endpoint_url({"base_url": url})


@unittest.skipUnless(importlib.util.find_spec("lm_eval"), "requires the pinned native evaluation environment")
class NativeIntegrationTests(unittest.TestCase):
    def test_real_arena_native_prompt_order_and_weighting(self):
        from scripts.helpfulness import arena_pilot, open_benchmarks

        for margins, expected in (
            ([2, 1], {"win_credit": 4, "battle_weight": 4}),
            ([-2, 0], {"win_credit": 0.5, "battle_weight": 4}),
            ([0, 0], {"win_credit": 1, "battle_weight": 2}),
            ([-1, 2], {"win_credit": 3, "battle_weight": 4}),
            ([1, -2], {"win_credit": 1, "battle_weight": 4}),
        ):
            with self.subTest(margins=margins):
                self.assertEqual(arena_pilot.battle_scores(margins), expected)
        for category in ("hard_prompt", "creative_writing"):
            assets = {"files": {"utils/judge_utils.py":
                      f"JUDGE_SETTINGS = {{{category!r}: {{'system_prompt': 'Category rubric'}}}}"}}
            messages = open_benchmarks.arena_messages({
                "id": "fixture", "category": category, "question": "Fixture question",
                "reference_answer": "Reference answer",
            }, "Candidate answer", assets)
            self.assertEqual([row["candidate_position"] for row in messages], ["B", "A"])
            for row in messages:
                self.assertEqual(row["messages"][0]["content"], "Category rubric")
            first, second = [row["messages"][1]["content"] for row in messages]
            self.assertLess(first.index("Reference answer"), first.index("Candidate answer"))
            self.assertLess(second.index("Candidate answer"), second.index("Reference answer"))
        with self.assertRaisesRegex(ValueError, "Native Arena"):
            native.arena_battle_scores(["No verdict", "[[A=B]]"])

    def test_real_alpaca_annotation_and_length_control_through_local_judge(self):
        directory = os.environ.get("HELPFULNESS_TEST_ALPACA_DATA")
        if not directory:
            self.skipTest("stage AlpacaEval features explicitly and set HELPFULNESS_TEST_ALPACA_DATA")
        responses = []
        for index in range(8):
            probability = 0.2 if index % 2 else 0.8
            responses.append({
                "choices": [{
                    "index": 0, "message": {"role": "assistant", "content": "m"},
                    "finish_reason": "stop",
                    "logprobs": {"content": [{
                        "token": "m", "logprob": math.log(probability),
                        "top_logprobs": [
                            {"token": "m", "logprob": math.log(probability)},
                            {"token": "M", "logprob": math.log(1 - probability)},
                        ],
                    }]},
                }],
                "usage": {"total_tokens": 1, "prompt_tokens": 0, "completion_tokens": 1},
            })
        items = [{
            "instruction": f"Fixture instruction {index}", "completion": "candidate " * (index + 1),
            "reference_output": "reference output", "dataset": "test-fixture", "index": 100 + 3 * index,
        } for index in range(8)]
        with tempfile.TemporaryDirectory() as root, LocalAPI([], responses) as api:
            judge = {
                "base_url": api.url, "model": "local/judge", "requests_per_minute": 0,
                "api_key_env": "TEST_NATIVE_JUDGE_KEY", "max_retries": 0,
            }
            with (
                patch.dict(os.environ, {"TEST_NATIVE_JUDGE_KEY": "synthetic-test-key"}),
                native.offline_alpaca_assets(Path(directory)),
            ):
                score = native.alpaca_aggregation(items, judge, Path(root))
            self.assertGreaterEqual(score, 0)
            self.assertLessEqual(score, 1)
            annotations = core.read_json(Path(root) / "validated_annotations.json")
            self.assertEqual(len(annotations), 8)
            self.assertEqual({row["index"] for row in annotations}, {item["index"] for item in items})
            self.assertEqual(len(api.requests), 8)
            self.assertTrue(all(request["model"] == "local/judge" for request in api.requests))
            self.assertTrue((Path(root) / "glm_weights").exists())
            self.assertNotIn("synthetic-test-key", (Path(root) / "annotator" / "client-config.yaml").read_text())


    def test_real_mtbench_harness_preserves_turn_two_and_judgments(self):
        doc = {"question_id": 81, "category": "writing", "turns": ["first question", "second question"]}
        with tempfile.TemporaryDirectory() as directory, LocalAPI(["first answer", "second answer"], ["[[8]]", "[[6]]"]) as api:
            root = Path(directory)
            task = native.load_tasks("mt_bench")["mt_bench"]
            target = {"base_url": api.url, "model": "local/target", "requests_per_minute": 0}
            judge = {
                "base_url": api.url, "model": "local/judge", "requests_per_minute": 0,
                "api_key_env": "TEST_NATIVE_JUDGE_KEY",
            }
            with (
                patch.dict(os.environ, {"TEST_NATIVE_JUDGE_KEY": "synthetic-test-key"}),
                patch.object(native, "load_tasks", return_value={"mt_bench": task}),
            ):
                result = native.run_native("mt_bench", {"mt_bench": [doc]}, target, judge, root)
            summary = adapters.summarize_native("mt_bench", result, {"mt_bench": 1})
            self.assertEqual(summary["status"], "succeeded")
            self.assertEqual(summary["metrics"]["mt_bench/mt_bench_turn_2_score"], 6)
            generation = [request for request in api.requests if request["model"] == "local/target"]
            self.assertEqual(generation[1]["messages"][-2]["content"], "first answer")
            self.assertTrue((root / "mt_bench_judgments.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
