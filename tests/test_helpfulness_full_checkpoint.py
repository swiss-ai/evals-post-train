import json
from pathlib import Path
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

from scripts.helpfulness import full_checkpoint as full
from scripts.helpfulness.core import write_json, append_jsonl


class FullCheckpointTests(unittest.TestCase):
    def test_native_alpaca_zero_sdk_retries_still_attempts_every_annotation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            calls = []
            alpaca = ModuleType("alpaca_eval")
            metric = ModuleType("lm_eval.tasks.alpaca_eval.metric")
            metric._annotator_config = lambda model: {
                "fixture": {"prompt_template": "prompt", "completions_kwargs": {}},
            }
            metric._rate_limited_openai_resources = lambda model: full.native.environment({})
            alpaca.constants = full.SimpleNamespace(EVALUATORS_CONFIG_DIR=root)
            alpaca.utils = full.SimpleNamespace(convert_to_dataframe=lambda rows:
                full.SimpleNamespace(to_json=lambda **kwargs: json.dumps(rows)))

            def evaluate(**kwargs):
                options = kwargs["annotation_kwargs"]
                self.assertEqual(options["client_kwargs"]["max_retries"], 0)
                annotations = []
                for candidate in kwargs["model_outputs"]:
                    preference = None
                    for _ in range(options["n_retries"]):
                        calls.append(candidate["instruction"])
                        preference = 1.5
                        break
                    annotations.append({**candidate, "preference": preference})
                return {
                    "win_rate": full.SimpleNamespace(iloc=[50.0]),
                    "length_controlled_winrate": full.SimpleNamespace(iloc=[40.0]),
                }, annotations

            alpaca.evaluate = evaluate
            modules = {"alpaca_eval": alpaca, "lm_eval.tasks.alpaca_eval.metric": metric}
            for name in ("lm_eval", "lm_eval.tasks", "lm_eval.tasks.alpaca_eval"):
                modules[name] = ModuleType(name)
                modules[name].__path__ = []
            items = [{"instruction": str(i), "completion": "candidate", "reference_output": "reference",
                      "dataset": "fixture", "index": i} for i in range(2)]
            with patch.dict("sys.modules", modules):
                score = full.native.alpaca_aggregation(items, {
                    "base_url": "http://127.0.0.1:8000/v1", "model": "judge", "max_retries": 0,
                }, root / "output")
            self.assertEqual(calls, ["0", "1"])
            self.assertEqual(score, 0.4)

    def test_mt_keeps_every_noncode_conversation_and_references(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "mt").mkdir()
            docs = [{"question_id": i * 10 + j, "category": category,
                     "turns": ["first", "second"]}
                    for i, category in enumerate(full.mt_bench_pilot.CATEGORIES) for j in range(10)]
            docs.append({"question_id": 999, "category": "coding", "turns": ["code", "more"]})
            for doc in docs:
                append_jsonl(root / "mt/source.jsonl", doc)
                append_jsonl(root / "mt/references.jsonl", {
                    "question_id": doc["question_id"], "model_id": "gpt-4",
                    "choices": [{"index": 0, "turns": ["reference one", "reference two"]}],
                })
            with patch.object(full.benchmark_pilot, "verified_bytes"):
                selected = full.cases(root, "mt_bench_noncode")
            self.assertEqual({c["question_id"] for c in selected}, {d["question_id"] for d in docs[:-1]})
            self.assertTrue(all(c["reference"] == ["reference one", "reference two"] for c in selected))

    def test_unverified_no_final_is_not_an_infrastructure_failure_score(self):
        with self.assertRaisesRegex(ValueError, "Unverified"):
            full.validate_sample({"status": "model_no_final_reply", "answer": "", "generation_info": {}})

    def test_native_parse_failure_stays_unscored_and_does_not_abort_coverage(self):
        info = {flag: 0 for flag in full.teacher_smoke.FAILURE_FLAGS}
        info.update(generation_parse_failed=1, apertus2_output="unparsed native response")
        sample = {"case": {"id": "source"}, "answer": "", "generation_info": info,
                  "status": "native_parse_failure"}
        self.assertEqual(full.generation_outcome(sample), "native_parse_failure")
        full.validate_sample(sample)
        args = full.SimpleNamespace(inputs=Path("unused"), benchmark="arena_hard_v2", model="judge")
        self.assertEqual(full.plans(args, sample), ([], None))
        result = full.replay_case(args, sample, [])
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error"], "native_parse_failure")
        self.assertEqual(result["scores"], {})
        info["generation_request_failed"] = 1
        with self.assertRaises(ValueError):
            full.generation_outcome(sample)

    def test_transport_timeout_changes_without_changing_model_decoding(self):
        module = ModuleType("lm_eval.models.apertus2")
        module.Apertus2Completions = Mock()
        args = full.SimpleNamespace(
            base_url="http://127.0.0.1:8000/v1", model="ifgym__step621_20261117",
            checkpoint=Path("checkpoint"), max_model_len=16384, max_tokens=2048,
            request_timeout=360,
        )
        with patch.dict("sys.modules", {"lm_eval.models.apertus2": module}):
            full.teacher_smoke.native_model(args)
        config = module.Apertus2Completions.call_args.kwargs
        self.assertEqual(config["timeout"], 360)
        self.assertEqual(config["max_gen_toks"], 2048)
        self.assertEqual(config["reasoning_effort"], "low")
        self.assertEqual(config["max_retries"], 1)

    def test_resume_rejects_changed_binding_without_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_json(output / "binding.json", {"model": "previous-checkpoint"})
            with self.assertRaisesRegex(ValueError, "binding changed"):
                full.journal(output, {"model": "new-checkpoint"}, [])
            self.assertEqual(json.loads((output / "binding.json").read_text()), {"model": "previous-checkpoint"})

    def test_replay_rejects_wrong_response_model_and_marks_invalid_binary_failed(self):
        args = full.SimpleNamespace(benchmark="elephant", model="open-judge")
        sample = {"case": {"id": "source"}, "status": "generated"}
        requests = [{"model": args.model, "messages": [{"role": "user", "content": a}]}
                    for a in full.elephant_pilot.ATTRIBUTES]
        events = []
        for request in requests:
            events.extend([{"phase": "requested", "request": request}, {
                "phase": "returned", "response": {"model": args.model, "choices": [
                    {"finish_reason": "stop", "message": {"content": "not a binary verdict"}}]},
            }])
        with patch.object(full, "plans", return_value=(requests, {})):
            row = full.replay_case(args, sample, events)
            self.assertEqual(row["status"], "failed")
            self.assertEqual(row["scores"], {})
            events[-1]["response"]["model"] = "other-model"
            with self.assertRaisesRegex(ValueError, "returned model"):
                full.replay_case(args, sample, events)

    def test_alpaca_does_not_average_shard_lc_fits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            generations = root / "generations"
            args = full.SimpleNamespace(inputs=root, generations=generations, output=root / "judge",
                                        shard_count=2, model="judge", base_url="http://127.0.0.1:8000/v1")
            write_json(root / "manifest.json", {})
            write_json(root / "judge-identity.json", {
                "served_model": "judge", "base_url": args.base_url, "license": "Apache-2.0",
                "public_model": "google/gemma-open", "public_repository_revision": "pinned",
            })
            selected = [{"id": str(i), "question": str(i), "reference_answer": "reference",
                         "dataset": "alpaca_eval", "source_index": i} for i in range(4)]
            for i in range(2):
                source = generations / "alpaca_eval_2_lc" / f"shard-{i}"
                write_json(source / "binding.json", {
                    "bundle_sha256": full.sha(root / "manifest.json"), "model": "target",
                    "checkpoint": "/checkpoint", "shard_count": 2, "shard_index": i,
                    "case_ids": [c["id"] for c in selected[i::2]],
                })
                for case in selected[i::2]:
                    append_jsonl(source / "samples.jsonl", {"case": case, "status": "generated", "answer": "candidate"})

            def aggregate(items, config, output):
                self.assertEqual([i["index"] for i in items], list(range(4)))
                self.assertEqual(config["num_procs"], 1)
                write_json(output / "validated_metrics.json", {"length_controlled_winrate": 0.42})

            with (patch.object(full, "cases", return_value=selected),
                  patch.object(full, "validate_sample"),
                  patch.object(full.teacher_smoke, "wait_for_server"),
                  patch.object(full.benchmark_pilot, "verified_bytes"),
                  patch.object(full.benchmark_pilot, "judge_messages", return_value=[]),
                  patch.object(full.benchmark_pilot, "record_sdk_calls", return_value=full.native.environment({})),
                  patch.object(full.native, "offline_alpaca_assets", return_value=full.native.environment({})),
                  patch.object(full.native, "alpaca_aggregation", side_effect=aggregate) as scorer):
                result = full.alpaca(args, {"target_model": "target", "checkpoint": "/checkpoint"})
            scorer.assert_called_once()
            self.assertTrue(result["global_native_lc_fit"])
            self.assertEqual(result["metrics"]["length_controlled_winrate"], 0.42)

    def test_judge_context_or_parallelism_change_requires_new_bound_journal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = full.SimpleNamespace(
                inputs=root, benchmark="arena_hard_v2", action="generate", model="target",
                checkpoint=Path("checkpoint"), base_url="http://127.0.0.1:8000/v1",
                max_tokens=2048, max_model_len=16384, shard_index=0, shard_count=1,
                generations=root / "generations")
            manifest = {"target_model": "target", "checkpoint": "checkpoint", "evaluator_commit": "source"}
            write_json(root / "manifest.json", manifest)
            selected = [{"id": "source-case"}]
            with patch.object(full.teacher_smoke, "preflight", return_value={}):
                source_binding = full.binding(args, manifest, selected)
            source = args.generations / args.benchmark / "shard-0"
            write_json(source / "binding.json", source_binding)
            append_jsonl(source / "samples.jsonl", {"case": selected[0]})
            write_json(root / "judge-identity.json", {
                "served_model": "judge", "base_url": args.base_url, "license": "Apache-2.0",
                "public_model": "google/gemma-open", "public_repository_revision": "pinned"})
            args.action, args.model = "judge", "judge"
            checked = full.binding(args, manifest, selected)
            full.journal(root / "judge", checked, selected)
            args.judge_max_model_len = 65536
            with self.assertRaisesRegex(ValueError, "binding changed"):
                full.journal(root / "judge", full.binding(args, manifest, selected), selected)
            args.judge_max_model_len = 16384
            args.judge_tensor_parallel_size = 4
            with self.assertRaisesRegex(ValueError, "binding changed"):
                full.journal(root / "judge", full.binding(args, manifest, selected), selected)


if __name__ == "__main__":
    unittest.main()
