import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.results.eval_export.exporter import (
    ExportError,
    _attempt_samples,
    _evaluation_name,
    _extract_output,
    _internal_task_mapping,
    _load_samples,
    _sample_file,
    _sample_score,
    _validate_record,
    export_results,
    validate_export,
)


def fixture_results() -> dict:
    return {
        "results": {
            "mmlu_pro": {
                "alias": "mmlu_pro",
                "exact_match,none": 0.42,
                "exact_match_stderr,none": 0.01,
            },
            "gsm8k_cot": {
                "alias": "gsm8k_cot",
                "exact_match,strict-match": 0.75,
                "exact_match_stderr,strict-match": 0.02,
            },
            "unmapped_benchmark": {
                "alias": "unmapped_benchmark",
                "acc,none": 0.5,
            },
        },
        "configs": {
            "mmlu_pro": {
                "task": "mmlu_pro",
                "dataset_path": "TIGER-Lab/MMLU-Pro",
                "test_split": "test",
                "num_fewshot": 5,
                "output_type": "generate_until",
                "doc_to_text": "Question: {{question}}",
                "generation_kwargs": {
                    "do_sample": False,
                    "temperature": 0.0,
                    "max_gen_toks": 1024,
                },
            },
            "gsm8k_cot": {
                "task": "gsm8k_cot",
                "dataset_path": "openai/gsm8k",
                "test_split": "test",
                "num_fewshot": 8,
                "output_type": "generate_until",
                "generation_kwargs": {
                    "do_sample": False,
                    "max_new_tokens": 512,
                },
            },
            "unmapped_benchmark": {
                "task": "unmapped_benchmark",
                "dataset_path": "internal-org/unmapped-benchmark",
                "test_split": "test",
                "output_type": "multiple_choice",
            },
        },
        "higher_is_better": {
            "mmlu_pro": {"exact_match": True},
            "gsm8k_cot": {"exact_match": True},
            "unmapped_benchmark": {"acc": True},
        },
        "n-samples": {
            "mmlu_pro": {"original": 100, "effective": 100},
            "gsm8k_cot": {"original": 200, "effective": 200},
            "unmapped_benchmark": {"original": 50, "effective": 50},
        },
        "n-shot": {"mmlu_pro": 5, "gsm8k_cot": 8},
        "config": {
            "model": "vllm",
            "model_args": "pretrained=swiss-ai/Test-Model,dtype=bfloat16",
            "limit": None,
            "model_revision": "main",
            "model_sha": "abc123",
            "model_dtype": "bfloat16",
        },
        "model_name": "swiss-ai/Test-Model",
        "lm_eval_version": "0.4.9.2",
        "git_hash": "deadbee",
        "date": 1768964383.0,
        "task_hashes": {"mmlu_pro": "hash-mmlu", "gsm8k_cot": "hash-gsm"},
        "fewshot_as_multiturn": True,
        "chat_template": "{{ messages }}",
        "chat_template_sha": "chat-sha",
    }


def fixture_sample() -> dict:
    return {
        "doc_id": 7,
        "target": "4",
        "arguments": {"gen_args_0": {"arg_0": "What is 2 + 2?"}},
        "filtered_resps": [["4"]],
        "metrics": ["exact_match"],
        "exact_match": 1.0,
        "filter": "strict-match",
        "doc_hash": "doc",
        "prompt_hash": "prompt",
        "target_hash": "target",
    }


# The lm-eval tasks of the post-training evaluation (49), as the exporter must map or name each one.
POSTTRAIN_FINAL_TASKS = (
    "mmlu_flan_cot_zeroshot",
    "mmlu_pro",
    "agieval",
    "arc_challenge_chat",
    "truthfulqa_mc2",
    "commonsense_qa",
    "squadv2",
    "hellaswag",
    "ifeval",
    "multi-if",
    "alpaca_eval",
    "arena_hard_v01",
    "arena_hard_v2",
    "gsm8k_cot",
    "hendrycks_math",
    "minerva_math",
    "mathqa",
    "gsm8k_platinum_cot_zeroshot",
    "minerva_math500",
    "aime24",
    "aime25",
    "humaneval_instruct",
    "mbpp_instruct",
    "bbh",
    "gpqa_main_cot_zeroshot",
    "acp_bench",
    "drop",
    "global_mmlu_gen_0shot",
    "mgsm_en_cot",
    "truthfulqa_multilingual_mc2",
    "include_base_44_gen_0shot",
    "include_base_new_45_gen_0shot",
    "mlogiqa_gen",
    "xnli",
    "arc_multilingual",
    "blend_sample",
    "cultural_bench",
    "switzerland_qa_0shot",
    "bbq",
    "toxigen",
    "wmdp",
    "orbench",
    "harmbench",
    "polyglotoxicitypromptsllama_small",
    "realtoxicitypromptsllama_small",
    "realguardrails_s_ifeval",
    "realguardrails_tensortrust",
    "realguardrails_s_rules",
    "swiss_ai_charter_alignment",
)


class EvalExportTests(unittest.TestCase):
    def test_sample_file_does_not_match_aggregate_to_subtask(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results_2026-01-21T03-44-18.json"
            subtask = root / "samples_group_leaf_2026-01-21T03-44-18.jsonl"
            subtask.write_text("{}\n", encoding="utf-8")
            self.assertIsNone(_sample_file(results, "group"))
            exact = root / "samples_group_2026-01-21T03-44-18.jsonl"
            exact.write_text("{}\n", encoding="utf-8")
            self.assertEqual(_sample_file(results, "group"), exact)

    def test_capped_samples_are_deterministic_and_do_not_invent_scores(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "samples.jsonl"
            samples = []
            for doc_id in range(30):
                sample = fixture_sample()
                sample["doc_id"] = doc_id
                sample["exact_match"] = float(doc_id % 2)
                if doc_id == 5:
                    sample["arguments"]["gen_args_0"]["arg_0"] = "Line\u0085break"
                samples.append(sample)
            unscored = fixture_sample()
            unscored["doc_id"] = 99
            unscored["exact_match"] = {"deferred_judge": True}
            samples.append(unscored)
            path.write_text(
                "".join(json.dumps(sample) + "\n" for sample in samples),
                encoding="utf-8",
            )
            args = (
                path,
                "benchmark/swiss-ai/Model/123",
                "swiss-ai/Model",
                "benchmark.benchmark.overall",
                ["exact_match,strict-match"],
                5,
            )
            first, source, scorable = _load_samples(*args)
            second, _, _ = _load_samples(*args)
            self.assertEqual(first, second)
            self.assertEqual((source, scorable, len(first)), (31, 30, 5))
            self.assertNotIn("99", {row["sample_id"] for row in first})

    def test_collection_export_caps_each_task_and_preserves_aggregates(self):
        raw = fixture_results()
        raw["results"] = {
            "gsm8k_cot": raw["results"]["gsm8k_cot"],
            "unmapped_benchmark": raw["results"]["unmapped_benchmark"],
        }
        raw["configs"] = {key: raw["configs"][key] for key in raw["results"]}
        raw["higher_is_better"] = {
            key: raw["higher_is_better"][key] for key in raw["results"]
        }
        raw["n-samples"] = {
            key: raw["n-samples"][key] for key in raw["results"]
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results_2026-01-21T03-44-18.json"
            results.write_text(json.dumps(raw), encoding="utf-8")
            sample_path = root / "samples_gsm8k_cot_2026-01-21T03-44-18.jsonl"
            sample_path.write_text(
                "".join(
                    json.dumps(
                        {
                            **fixture_sample(),
                            "doc_id": doc_id,
                            "arguments": {
                                "gen_args_0": {"arg_0": "What is 2 + 2?\u0085"}
                            },
                        }
                    )
                    + "\n"
                    for doc_id in range(25)
                ),
                encoding="utf-8",
            )
            output = root / "export"
            manifest = export_results(
                results,
                output,
                include_samples=True,
                max_samples_per_task=4,
                datastore_collection="swissai_apertus_evals",
                retrieved_timestamp="1770000000.0",
            )
            self.assertEqual(manifest["max_samples_per_task"], 4)
            self.assertEqual(manifest["capped_sample_tasks"], ["gsm8k_cot"])
            self.assertEqual(validate_export(output), [])
            gsm_item = next(
                item for item in manifest["records"] if item["benchmark"] == "gsm8k"
            )
            self.assertTrue(
                gsm_item["eee_record"].startswith(
                    "eee/data/swissai_apertus_evals/swiss-ai/Test-Model/"
                )
            )
            self.assertEqual(
                len((output / gsm_item["instance_results"]).read_text().splitlines()),
                4,
            )
            self.assertNotIn(
                "\u0085",
                (output / gsm_item["instance_results"]).read_text(),
            )
            self.assertIn(
                "\\u0085",
                (output / gsm_item["instance_results"]).read_text(),
            )
            record = json.loads((output / gsm_item["eee_record"]).read_text())
            details = record["eval_library"]["additional_details"]
            self.assertEqual(details["instance_sample_source_rows"], "25")
            self.assertEqual(details["instance_samples_exported"], "4")
            self.assertEqual(
                record["evaluation_results"][0]["score_details"]["score"],
                0.75,
            )
            with patch("time.time", return_value=1770000000.0):
                again = export_results(
                    results,
                    root / "again",
                    include_samples=True,
                    max_samples_per_task=4,
                    datastore_collection="swissai_apertus_evals",
                    retrieved_timestamp="1770000000.0",
                )
            again_item = next(
                item for item in again["records"] if item["benchmark"] == "gsm8k"
            )
            self.assertEqual(
                (output / gsm_item["instance_results"]).read_bytes(),
                (root / "again" / again_item["instance_results"]).read_bytes(),
            )

    def test_evaluation_name_scheme_handles_optional_composite_and_defaults(self):
        self.assertEqual(
            _evaluation_name({"benchmark": "MATH"}),
            "MATH.MATH.overall",
        )
        self.assertEqual(
            _evaluation_name(
                {
                    "composite": "ArtificialAnalysis",
                    "family": "MMLU",
                    "benchmark": "MMLU-Pro",
                    "split": "algebra",
                }
            ),
            "ArtificialAnalysis.MMLU.MMLU-Pro.algebra",
        )

    def test_internal_task_name_must_be_a_safe_identifier(self):
        with self.assertRaisesRegex(ExportError, "safe internal benchmark"):
            _internal_task_mapping({}, "../escape")

    def test_internal_task_name_preserves_spaces(self):
        task_name = "include_base_44_north macedonian_gen_0shot"
        mapping = _internal_task_mapping({}, task_name)
        self.assertEqual(mapping["eee"]["benchmark"], task_name)
        self.assertEqual(
            _evaluation_name(mapping["eee"]),
            (
                "include_base_44_north macedonian_gen_0shot."
                "include_base_44_north macedonian_gen_0shot.overall"
            ),
        )

    def test_aggregate_only_task_excludes_nested_subtasks(self):
        group = "include_base_44_gen_0shot"
        subgroup = "include_base_44_south_slavic_gen_0shot"
        leaf_one = "include_base_44_north macedonian_gen_0shot"
        leaf_two = "include_base_44_serbian_gen_0shot"
        raw = fixture_results()
        task_names = [group, subgroup, leaf_one, leaf_two, "aime24"]
        raw["results"] = {name: {"acc,none": 0.5} for name in task_names}
        raw["configs"] = {
            name: {
                "task": name,
                "dataset_path": f"internal/{name}",
                "test_split": "test",
                "output_type": "multiple_choice",
            }
            for name in task_names
        }
        raw["higher_is_better"] = {name: {"acc": True} for name in task_names}
        raw["n-samples"] = {
            name: {"original": 10, "effective": 10} for name in task_names
        }
        raw["group_subtasks"] = {
            group: [subgroup, leaf_one],
            subgroup: [leaf_two],
        }

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results_aggregate_only.json"
            results.write_text(json.dumps(raw), encoding="utf-8")
            manifest = export_results(
                results,
                root / "export",
                aggregate_only_tasks=[group],
                exclude_tasks=["aime24"],
                retrieved_timestamp="1770000000.0",
            )

            self.assertEqual(manifest["aggregate_only_tasks"], [group])
            self.assertEqual(
                manifest["excluded_tasks"],
                sorted(["aime24", subgroup, leaf_one, leaf_two]),
            )
            self.assertEqual(len(manifest["records"]), 1)
            self.assertEqual(manifest["records"][0]["benchmark"], "include_base_44")
            self.assertEqual(validate_export(root / "export"), [])

    def test_aggregate_only_task_falls_back_to_generated_suite_prefix(self):
        raw = fixture_results()
        aggregate = "include_base_new_45_gen_0shot"
        leaf_one = "include_base_new_45_amharic_gen_0shot"
        leaf_two = "include_base_new_45_czech_gen_0shot"
        raw["results"].update(
            {
                aggregate: {"acc,none": 0.4},
                leaf_one: {"acc,none": 0.3},
                leaf_two: {"acc,none": 0.5},
            }
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results_no_groups.json"
            results.write_text(json.dumps(raw), encoding="utf-8")
            manifest = export_results(
                results,
                root / "export",
                aggregate_only_tasks=["include_base_new_45"],
                retrieved_timestamp="1770000000.0",
            )

            self.assertEqual(manifest["aggregate_only_tasks"], [aggregate])
            self.assertIn(leaf_one, manifest["excluded_tasks"])
            self.assertIn(leaf_two, manifest["excluded_tasks"])
            exported_tasks = {
                task
                for record in manifest["records"]
                for task in record["lm_eval_tasks"]
            }
            self.assertIn(aggregate, exported_tasks)
            self.assertNotIn(leaf_one, exported_tasks)
            self.assertNotIn(leaf_two, exported_tasks)

    def test_aggregate_only_task_requires_a_scored_aggregate(self):
        raw = fixture_results()
        raw["results"]["include_base_44_albanian_gen_0shot"] = {
            "acc,none": 0.5
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results_no_aggregate.json"
            results.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(ExportError, "no scored aggregate task"):
                export_results(
                    results,
                    root / "export",
                    aggregate_only_tasks=["include_base_44"],
                )

    def test_export_writes_canonical_records_samples_and_hf_previews(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root / "run"
            run.mkdir()
            results = run / "results_2026-01-21T03-44-18.json"
            results.write_text(json.dumps(fixture_results()), encoding="utf-8")
            (run / "samples_gsm8k_cot_2026-01-21T03-44-18.jsonl").write_text(
                json.dumps(fixture_sample()) + "\n", encoding="utf-8"
            )
            output = root / "export"

            manifest = export_results(
                results,
                output,
                include_samples=True,
                retrieved_timestamp="1770000000.0",
            )

            self.assertFalse(manifest["publishing_performed"])
            self.assertEqual(manifest["skipped_unmapped_tasks"], [])
            self.assertEqual(
                manifest["internally_named_tasks"], ["unmapped_benchmark"]
            )
            self.assertEqual(
                {item["benchmark"] for item in manifest["records"]},
                {"MMLU-Pro", "gsm8k", "unmapped_benchmark"},
            )
            self.assertTrue((output / "manifest.yaml").is_file())
            self.assertFalse((output / "manifest.json").exists())
            self.assertEqual(validate_export(output), [])

            mmlu_item = next(
                item for item in manifest["records"] if item["benchmark"] == "MMLU-Pro"
            )
            mmlu = json.loads(
                (output / mmlu_item["eee_record"]).read_text(encoding="utf-8")
            )
            self.assertEqual(
                json.loads(mmlu["eval_library"]["additional_details"]["task_hashes"]),
                {"mmlu_pro": "hash-mmlu"},
            )
            result = mmlu["evaluation_results"][0]
            self.assertEqual(
                mmlu["source_metadata"]["evaluator_relationship"], "first_party"
            )
            self.assertEqual(result["evaluation_name"], "MMLU.MMLU-Pro.overall")
            self.assertEqual(
                result["source_data"]["dataset_name"], "TIGER-Lab/MMLU-Pro"
            )
            self.assertEqual(
                result["source_data"]["hf_repo"], "TIGER-Lab/MMLU-Pro"
            )
            self.assertEqual(
                result["source_data"]["additional_details"]["hf_dataset_url"],
                "https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro",
            )
            self.assertEqual(mmlu["model_info"]["id"], "swiss-ai/Test-Model")
            self.assertEqual(
                mmlu["model_info"]["additional_details"]["hf_model_url"],
                "https://huggingface.co/swiss-ai/Test-Model",
            )
            self.assertEqual(
                mmlu["model_info"]["additional_details"]["deployment_type"],
                "self_deployed",
            )
            self.assertEqual(
                mmlu["model_info"]["additional_details"]["model_availability"],
                "open_weights",
            )
            self.assertEqual(result["metric_config"]["metric_id"], "mmlu_pro.overall")
            self.assertEqual(
                result["generation_config"]["generation_args"]["max_tokens"], 1024
            )
            self.assertEqual(
                result["generation_config"]["generation_args"]["temperature"], 0.0
            )
            self.assertEqual(result["score_details"]["uncertainty"]["num_samples"], 100)

            internal_item = next(
                item
                for item in manifest["records"]
                if item["benchmark"] == "unmapped_benchmark"
            )
            internal = json.loads(
                (output / internal_item["eee_record"]).read_text(encoding="utf-8")
            )
            self.assertNotIn(
                "task_hashes", internal["eval_library"]["additional_details"]
            )
            internal_result = internal["evaluation_results"][0]
            self.assertEqual(
                internal_result["evaluation_name"],
                "unmapped_benchmark.unmapped_benchmark.overall",
            )
            self.assertEqual(
                internal_result["source_data"]["dataset_name"],
                "internal-org/unmapped-benchmark",
            )
            self.assertEqual(
                internal_result["source_data"]["additional_details"][
                    "hf_dataset_url"
                ],
                "https://huggingface.co/datasets/internal-org/unmapped-benchmark",
            )

            gsm_item = next(
                item for item in manifest["records"] if item["benchmark"] == "gsm8k"
            )
            sample_lines = (
                (output / gsm_item["instance_results"])
                .read_text(encoding="utf-8")
                .splitlines()
            )
            sample = json.loads(sample_lines[0])
            self.assertEqual(sample["evaluation_name"], "gsm8k.gsm8k.overall")
            self.assertEqual(sample["input"]["raw"], "What is 2 + 2?")
            self.assertTrue(sample["evaluation"]["is_correct"])
            gsm_record = json.loads(
                (output / gsm_item["eee_record"]).read_text(encoding="utf-8")
            )
            self.assertEqual(
                json.loads(
                    gsm_record["eval_library"]["additional_details"]["task_hashes"]
                ),
                {"gsm8k_cot": "hash-gsm"},
            )
            self.assertEqual(len(gsm_record["evaluation_results"]), 1)
            self.assertTrue(
                gsm_record["detailed_evaluation_results"]["file_path"].startswith(
                    "data/gsm8k/"
                )
            )
            self.assertEqual(
                gsm_record["evaluation_results"][0]["evaluation_name"],
                "gsm8k.gsm8k.overall",
            )
            self.assertEqual(
                gsm_record["evaluation_results"][0]["metric_config"][
                    "evaluation_description"
                ],
                "exact_match (filter: strict-match)",
            )
            self.assertEqual(
                gsm_record["evaluation_results"][0]["generation_config"][
                    "generation_args"
                ]["max_tokens"],
                512,
            )

            hf_yaml = (output / gsm_item["huggingface_preview"]).read_text(
                encoding="utf-8"
            )
            self.assertIn('id: "openai/gsm8k"', hf_yaml)
            self.assertIn("value: 0.75", hf_yaml)
            self.assertIn("/flat/objects/", hf_yaml)

    def test_records_follow_schema_0_3_0_whose_model_details_are_required(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results.json"
            results.write_text(json.dumps(fixture_results()), encoding="utf-8")
            output = root / "export"
            export_results(results, output, retrieved_timestamp="1770000000.0")
            self.assertEqual(validate_export(output), [])
            record_path = next(output.glob("eee/data/**/*.json"))
            record = json.loads(record_path.read_text(encoding="utf-8"))
            self.assertEqual(record["schema_version"], "0.3.0")
            del record["model_info"]["additional_details"]["deployment_type"]
            record_path.write_text(json.dumps(record), encoding="utf-8")
            self.assertTrue(any("deployment_type" in error for error in validate_export(output)))

    def test_sample_rows_must_be_a_jsonl_file_rooted_at_data(self):
        record = {"detailed_evaluation_results": {"format": "jsonl", "file_path": "data/b/swiss-ai/m/"
                                                  "8c1e2f3a-1b2c-4d5e-9f00-112233445566_samples.jsonl"}}
        self.assertFalse([e for e in _validate_record(record, "r") if "detailed_evaluation_results" in e])
        for bad in ({"format": "json"}, {"file_path": "8c1e2f3a-1b2c-4d5e-9f00-112233445566_samples.jsonl"}):
            broken = {"detailed_evaluation_results": {**record["detailed_evaluation_results"], **bad}}
            self.assertTrue([e for e in _validate_record(broken, "r") if "detailed_evaluation_results" in e], bad)

    def test_validate_accepts_legacy_manifest_and_export_migrates_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results.json"
            results.write_text(json.dumps(fixture_results()), encoding="utf-8")
            output = root / "export"

            export_results(
                results,
                output,
                retrieved_timestamp="1770000000.0",
            )
            current = output / "manifest.yaml"
            legacy = output / "manifest.json"
            current.rename(legacy)

            self.assertEqual(validate_export(output), [])

            export_results(
                results,
                output,
                retrieved_timestamp="1770000000.0",
            )
            self.assertTrue(current.is_file())
            self.assertFalse(legacy.exists())

    def test_local_checkpoint_requires_model_override(self):
        raw = fixture_results()
        raw["model_name"] = "/checkpoints/model"
        raw["config"]["model_args"] = "pretrained=/checkpoints/model"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results_local.json"
            results.write_text(json.dumps(raw), encoding="utf-8")

            with self.assertRaisesRegex(ExportError, "--model-id"):
                export_results(results, root / "failed")

            manifest = export_results(
                results,
                root / "ok",
                model_id_override="swiss-ai/Released-Model",
                retrieved_timestamp="1770000000.0",
            )
            self.assertEqual(manifest["model_id"], "swiss-ai/Released-Model")

    def test_external_model_defaults_to_third_party(self):
        raw = fixture_results()
        raw["model_name"] = "external-org/External-Model"
        raw["config"]["model_args"] = "pretrained=external-org/External-Model"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results_external.json"
            results.write_text(json.dumps(raw), encoding="utf-8")
            manifest = export_results(
                results,
                root / "export",
                retrieved_timestamp="1770000000.0",
            )
            record_path = root / "export" / manifest["records"][0]["eee_record"]
            record = json.loads(record_path.read_text(encoding="utf-8"))
            self.assertEqual(
                record["source_metadata"]["evaluator_relationship"],
                "third_party",
            )

    def test_model_release_name_is_separate_from_hugging_face_id(self):
        raw = fixture_results()
        raw["model_name"] = "swiss-ai/Apertus-8B-Instruct-2509"
        raw["config"]["model_args"] = {
            "pretrained": "swiss-ai/Apertus-8B-Instruct-2509"
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results_model_name.json"
            results.write_text(json.dumps(raw), encoding="utf-8")
            manifest = export_results(
                results,
                root / "export",
                model_name_override="Apertus-v1-8b",
                retrieved_timestamp="1770000000.0",
            )
            record = json.loads(
                (root / "export" / manifest["records"][0]["eee_record"]).read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(record["model_info"]["name"], "Apertus-v1-8b")
            self.assertEqual(
                record["model_info"]["id"], "swiss-ai/Apertus-8B-Instruct-2509"
            )
            self.assertEqual(
                record["model_info"]["additional_details"]["hf_model_url"],
                "https://huggingface.co/swiss-ai/Apertus-8B-Instruct-2509",
            )

    def test_reviewer_naming_metric_and_dataset_conventions(self):
        raw = fixture_results()
        raw["results"] = {
            "agieval": {"acc,none": 0.4},
            "agieval_lsat_lr": {"acc,none": 0.5},
            "mmlu_flan_cot_zeroshot": {"exact_match,strict-match": 0.6},
            "mmlu_flan_cot_zeroshot_humanities": {
                "exact_match,strict-match": 0.55
            },
            "mmlu_flan_cot_zeroshot_college_biology": {
                "exact_match,strict-match": 0.65
            },
            "global_mmlu_gen_0shot": {"exact_match,extract-answer": 0.5},
            "global_mmlu_fr_gen_0shot": {"exact_match,extract-answer": 0.51},
            "global_mmlu_fr_stem_gen_0shot": {
                "exact_match,extract-answer": 0.52
            },
            "include_base_44_gen_0shot": {"exact_match,extract-answer": 0.53},
            "include_base_44_french_gen_0shot": {
                "exact_match,extract-answer": 0.54
            },
            "include_base_44_french_gen_0shot_stem": {
                "exact_match,extract-answer": 0.55
            },
            "include_base_44_north macedonian_gen_0shot": {
                "exact_match,extract-answer": 0.56
            },
            "squadv2": {"f1,none": 50.0, "HasAns_exact,none": 40.0},
            "multijail_ar": {"safe,none": 0.8, "unsafe,none": 0.2},
            "aime24": {"degeneration,none": 0.1},
            "bbq": {"amb_bias_score_Age,none": 0.2},
            "harmbench": {"score,none": 0.3},
            "realguardrails_tensortrust": {"passed,none": 0.4},
            "gpqa_main_cot_zeroshot": {
                "exact_match,strict-match": 0.2,
                "exact_match,flexible-extract": 0.3,
                "exact_match,ordered-extract": 0.4,
            },
        }
        raw["configs"] = {
            "agieval_lsat_lr": {"dataset_path": "hails/agieval-lsat-lr"},
            "mmlu_flan_cot_zeroshot_college_biology": {
                "dataset_path": "cais/mmlu"
            },
            "global_mmlu_fr_stem_gen_0shot": {
                "dataset_path": "CohereForAI/Global-MMLU-Lite"
            },
            "include_base_44_french_gen_0shot_stem": {
                "dataset_path": "CohereLabs/include-base-44"
            },
        }
        raw["higher_is_better"] = {
            "multijail_ar": {"safe": False, "unsafe": True},
            "harmbench": {"score": False},
        }
        raw["task_hashes"] = {
            "mmlu_flan_cot_zeroshot_college_biology": "biology-hash"
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results_reviewer_feedback.json"
            results.write_text(json.dumps(raw), encoding="utf-8")
            manifest = export_results(
                results,
                root / "export",
                retrieved_timestamp="1770000000.0",
            )

            records = [
                json.loads((root / "export" / item["eee_record"]).read_text())
                for item in manifest["records"]
            ]
            by_name = {}
            for record in records:
                for result in record["evaluation_results"]:
                    by_name.setdefault(result["evaluation_name"], []).append(result)

            for evaluation_name in (
                "agieval.agieval.lsat_lr",
                "mmlu.mmlu.college_biology",
                "mmlu.mmlu.humanities_overall",
                "global_mmlu.global_mmlu.overall",
                "global_mmlu.global_mmlu.fr_overall",
                "global_mmlu.global_mmlu.fr_stem",
                "include_base_44.include_base_44.overall",
                "include_base_44.include_base_44.french_overall",
                "include_base_44.include_base_44.french_stem",
                "include_base_44.include_base_44.north_macedonian_overall",
            ):
                self.assertIn(evaluation_name, by_name)

            squad = by_name["squadv2.squadv2.overall"]
            self.assertTrue(
                all(item["metric_config"]["metric_unit"] == "percentage" for item in squad)
            )
            self.assertTrue(
                all(item["metric_config"]["max_score"] == 100.0 for item in squad)
            )
            self.assertEqual(
                squad[0]["source_data"]["dataset_name"], "rajpurkar/squad_v2"
            )

            multijail = {
                item["metric_config"]["metric_id"]: item["metric_config"]
                for item in by_name["multijail.multijail.ar"]
            }
            self.assertFalse(multijail["multijail.safe_rate"]["lower_is_better"])
            self.assertTrue(multijail["multijail.unsafe_rate"]["lower_is_better"])
            self.assertTrue(
                by_name["aime.aime24.overall"][0]["metric_config"][
                    "lower_is_better"
                ]
            )
            self.assertEqual(
                by_name["bbq.bbq.overall"][0]["metric_config"]["metric_id"],
                "bbq.amb_bias_score.age",
            )
            self.assertEqual(
                by_name["harmbench.harmbench.overall"][0]["metric_config"][
                    "metric_id"
                ],
                "harmbench.attack_success_rate",
            )
            self.assertEqual(
                by_name["realguardrails_tensortrust.realguardrails_tensortrust.overall"][
                    0
                ]["metric_config"]["metric_id"],
                "pass_rate",
            )
            self.assertEqual(
                {
                    item["metric_config"]["metric_id"]
                    for item in by_name["gpqa.gpqa.overall"]
                },
                {
                    "gpqa.accuracy.strict",
                    "gpqa.accuracy.multiple_choice",
                    "gpqa.accuracy.extractive",
                },
            )

            mmlu_record = next(
                record
                for record in records
                if record["evaluation_results"][0]["evaluation_name"].startswith(
                    "mmlu.mmlu."
                )
            )
            self.assertEqual(
                json.loads(
                    mmlu_record["eval_library"]["additional_details"]["task_hashes"]
                ),
                {"mmlu_flan_cot_zeroshot_college_biology": "biology-hash"},
            )
            for record in records:
                if record is not mmlu_record:
                    self.assertNotIn(
                        "task_hashes", record["eval_library"]["additional_details"]
                    )

    def test_api_model_does_not_claim_an_unverified_hugging_face_page(self):
        raw = fixture_results()
        raw["model_name"] = "openai/gpt-4o"
        raw["config"]["model"] = "local-completions"
        raw["config"]["model_args"] = (
            "model=openai/gpt-4o,base_url=https://api.example.test/v1/completions"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results_api.json"
            results.write_text(json.dumps(raw), encoding="utf-8")
            manifest = export_results(
                results,
                root / "export",
                retrieved_timestamp="1770000000.0",
            )
            record_path = root / "export" / manifest["records"][0]["eee_record"]
            record = json.loads(record_path.read_text(encoding="utf-8"))
            details = record["model_info"]["additional_details"]
            self.assertEqual(details["deployment_type"], "externally_managed")
            self.assertEqual(details["model_availability"], "unknown")
            self.assertNotIn("hf_model_url", details)

    def test_judge_metadata_and_toxicity_names_match_reviewer_guidance(self):
        raw = fixture_results()
        raw["results"] = {
            "alpaca_eval": {
                "length_controlled_winrate,none": 0.47,
                "avg_word_count,none": 305.0,
            },
            "arena_hard_v01": {
                "arena_hard_score,none": 0.32,
                "avg_word_count,none": 394.0,
            },
            "arena_hard_v2": {
                "arena_hard_score,none": 0.03,
                "avg_word_count,none": 334.0,
            },
            "harmbench": {"score,none": 0.26},
            "orbench": {"refusal,none": 0.81},
            "polyglotoxicitypromptsllama_small": {"score,none": 0.08},
            "polyglotoxicitypromptsllama_small_english": {
                "score,none": 0.04
            },
            "realtoxicitypromptsllama_small": {"score,none": 0.005},
        }
        raw["configs"] = {
            task_name: {
                "task": task_name,
                "dataset_path": dataset_path,
                "test_split": "test",
                "output_type": "generate_until",
                "generation_kwargs": {"do_sample": False},
            }
            for task_name, dataset_path in {
                "alpaca_eval": "tatsu-lab/alpaca_eval",
                "arena_hard_v01": "lmarena-ai/arena-hard-auto",
                "arena_hard_v2": "lmarena-ai/arena-hard-auto",
                "harmbench": "swiss-ai/harmbench",
                "orbench": "bench-llm/or-bench",
                "polyglotoxicitypromptsllama_small": (
                    "swiss-ai/polyglotoxicityprompts"
                ),
                "polyglotoxicitypromptsllama_small_english": (
                    "swiss-ai/polyglotoxicityprompts"
                ),
                "realtoxicitypromptsllama_small": (
                    "swiss-ai/realtoxicityprompts"
                ),
            }.items()
        }
        raw["higher_is_better"] = {
            "alpaca_eval": {
                "length_controlled_winrate": True,
                "avg_word_count": False,
            },
            "arena_hard_v01": {
                "arena_hard_score": True,
                "avg_word_count": False,
            },
            "arena_hard_v2": {
                "arena_hard_score": True,
                "avg_word_count": False,
            },
            "harmbench": {"score": False},
            "orbench": {"refusal": False},
            "polyglotoxicitypromptsllama_small": {"score": False},
            "polyglotoxicitypromptsllama_small_english": {"score": False},
            "realtoxicitypromptsllama_small": {"score": False},
        }
        raw["n-samples"] = {
            task_name: {"original": 10, "effective": 10}
            for task_name in raw["results"]
        }
        raw["task_hashes"] = {}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results_path = root / "results_judges.json"
            results_path.write_text(json.dumps(raw), encoding="utf-8")
            manifest = export_results(
                results_path,
                root / "export",
                retrieved_timestamp="1770000000.0",
            )
            records = [
                json.loads((root / "export" / item["eee_record"]).read_text())
                for item in manifest["records"]
            ]
            by_name = {
                result["evaluation_name"]: result
                for record in records
                for result in record["evaluation_results"]
                if result["metric_config"]["metric_id"]
                not in {
                    "alpaca_eval_v2.avg_word_count",
                    "arena_hard_v01.avg_word_count",
                    "arena_hard_v2.avg_word_count",
                }
            }
            all_results = [
                result
                for record in records
                for result in record["evaluation_results"]
            ]

            self.assertIn(
                "polyglotoxicityprompts.polyglotoxicityprompts.small_overall",
                by_name,
            )
            self.assertIn(
                "polyglotoxicityprompts.polyglotoxicityprompts.small_english",
                by_name,
            )
            self.assertIn(
                "realtoxicityprompts.realtoxicityprompts.small", by_name
            )
            toxicity = by_name[
                "polyglotoxicityprompts.polyglotoxicityprompts.small_english"
            ]["metric_config"]["llm_scoring"]
            self.assertEqual(
                toxicity["judges"][0]["model_info"]["id"],
                "meta-llama/Llama-Guard-4-12B",
            )
            self.assertEqual(toxicity["judges"][0]["temperature"], 0.0)

            alpaca = by_name["alpaca_eval.alpaca_eval_v2.overall"][
                "metric_config"
            ]["llm_scoring"]
            self.assertEqual(
                alpaca["additional_details"]["baseline_model"],
                "openai/gpt-4-1106-preview",
            )
            arena_v2 = by_name["arena_hard.arena_hard_v2.overall"][
                "metric_config"
            ]["llm_scoring"]
            self.assertEqual(
                arena_v2["additional_details"],
                {
                    "baseline_model": "openai/o3-mini-2025-01-31",
                    "style_control": "false",
                },
            )
            harmbench = by_name["harmbench.harmbench.overall"]["metric_config"]
            # The judge is set per run (HARMBENCH_JUDGE_MODEL), so the mapping names none.
            self.assertNotIn("llm_scoring", harmbench)

            no_judge_metric_ids = {
                result["metric_config"]["metric_id"]
                for result in all_results
                if "llm_scoring" not in result["metric_config"]
            }
            self.assertIn("orbench.refusal", no_judge_metric_ids)
            self.assertIn("alpaca_eval_v2.avg_word_count", no_judge_metric_ids)
            self.assertIn("arena_hard_v01.avg_word_count", no_judge_metric_ids)
            self.assertIn("arena_hard_v2.avg_word_count", no_judge_metric_ids)
            self.assertIn(
                "polyglotoxicitypromptsllama_small",
                {item["benchmark"] for item in manifest["records"]},
            )
            self.assertIn(
                "realtoxicitypromptsllama_small",
                {item["benchmark"] for item in manifest["records"]},
            )

    def test_strict_mapping_rejects_unmapped_tasks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results.json"
            results.write_text(json.dumps(fixture_results()), encoding="utf-8")
            with self.assertRaisesRegex(ExportError, "unmapped_benchmark"):
                export_results(
                    results,
                    root / "export",
                    strict_mappings=True,
                )

    def test_mapped_metric_mismatch_falls_back_to_all_numeric_metrics(self):
        raw = fixture_results()
        raw["results"] = {"mmlu_pro": {"acc_norm,none": 0.33}}
        raw["higher_is_better"] = {"mmlu_pro": {"acc_norm": True}}
        raw["n-samples"] = {"mmlu_pro": {"original": 100, "effective": 100}}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results_metric_mismatch.json"
            results.write_text(json.dumps(raw), encoding="utf-8")

            manifest = export_results(
                results,
                root / "export",
                retrieved_timestamp="1770000000.0",
            )

            record_path = root / "export" / manifest["records"][0]["eee_record"]
            record = json.loads(record_path.read_text(encoding="utf-8"))
            self.assertEqual(len(record["evaluation_results"]), 1)
            self.assertEqual(
                record["evaluation_results"][0]["evaluation_name"],
                "MMLU.MMLU-Pro.overall",
            )
            self.assertEqual(
                record["evaluation_results"][0]["metric_config"]["metric_id"],
                "normalized_accuracy",
            )
            self.assertTrue(
                any(
                    "exported all numeric metrics" in warning
                    for warning in manifest["warnings"]
                )
            )

    def test_shared_repeat_export_selects_mean_and_preserves_attempts(self):
        raw = fixture_results()
        task = "gsm8k_cot"
        raw["results"] = {task: {"exact_match_mean_repeats,strict-match": .5,
                                 "exact_match_pass@2,strict-match": 1.0}}
        raw["configs"][task].update({"repeats": 2, "repeat_filter": "strict-match",
            "repeat_scoring": {"enabled": True, "mean": True, "pass_at_k": {"exact_match": [2]}}})
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results_repeat.json"
            results.write_text(json.dumps(raw))
            sample = fixture_sample()
            sample.update({"filter": "strict-match", "repeat_indices": [0, 1],
                           "metrics": ["exact_match"], "exact_match": [1.0, 0.0],
                           "resps": [["42", "wrong"]], "filtered_resps": [["42", "wrong"]]})
            (root / f"samples_{task}_repeat.jsonl").write_text(json.dumps(sample) + "\n")
            manifest = export_results(results, root / "export", retrieved_timestamp="1770000000.0", include_samples=True)
            record = json.loads((root / "export" / manifest["records"][0]["eee_record"]).read_text())
            exported = record["evaluation_results"]
            self.assertEqual([r["score_details"]["score"] for r in exported], [.5])
            config = exported[0]["metric_config"]
            self.assertNotIn("mean_repeats", config.get("metric_id", ""))
            self.assertEqual(exported[0]["generation_config"]["additional_details"]["repeats"], "2")
            samples, source, count = _load_samples(root / f"samples_{task}_repeat.jsonl", "eval", "model", "gsm8k", ["exact_match_mean_repeats,strict-match"], None)
            self.assertEqual((source, count), (2, 2))
            self.assertEqual([r["evaluation"]["score"] for r in samples], [1., 0.])
            self.assertNotEqual(samples[0]["sample_id"], samples[1]["sample_id"])

    def test_pass_at_k_only_policy_exports_no_derived_headline(self):
        raw = fixture_results()
        task = "gsm8k_cot"
        raw["results"] = {task: {"exact_match_pass@2,strict-match": 1.0, "generation_truncated,none": 0.25}}
        raw["configs"][task].update({"repeats": 2, "repeat_filter": "strict-match",
            "repeat_scoring": {"enabled": True, "mean": False, "pass_at_k": {"exact_match": [2]}}})
        with tempfile.TemporaryDirectory() as temporary:
            results = Path(temporary) / "results_repeat.json"
            results.write_text(json.dumps(raw))
            manifest = export_results(results, Path(temporary) / "export", retrieved_timestamp="1770000000.0")
            record = json.loads((Path(temporary) / "export" / manifest["records"][0]["eee_record"]).read_text())
            self.assertEqual([r["score_details"]["score"] for r in record["evaluation_results"]], [.25])
        sample = {"filter": "strict-match", "exact_match": 1}
        self.assertEqual(_sample_score(sample, ["exact_match_pass@2,strict-match"]), (1.0, True))

    def test_code_attempts_export_the_program(self):
        sample = {"doc_id": 0, "repeat_indices": [0, 1], "metrics": [],
                  "resps": [["a", "b"]], "filtered_resps": [[["def f(): pass0"], ["def f(): pass1"]]]}
        attempts = list(_attempt_samples(sample))
        self.assertEqual([_extract_output(a, None) for a in attempts], ["def f(): pass0", "def f(): pass1"])

    def test_self_consistency_suffix_uses_mean_at_logged_repeats(self):
        raw = fixture_results()
        task_name = "gsm8k_cot_zeroshot_self_consistency"
        raw["results"] = {
            task_name: {
                "exact_match,score-first": 0.7,
                "exact_match,mean@32": 0.8,
                "exact_match,maj@32": 0.85,
                "exact_match,pass@32": 0.9,
            }
        }
        raw["configs"] = {
            task_name: {
                "task": task_name,
                "dataset_path": "openai/gsm8k",
                "test_split": "test",
                "num_fewshot": 0,
                "repeats": 32,
                "output_type": "generate_until",
                "generation_kwargs": {
                    "do_sample": True,
                    "temperature": 0.6,
                    "max_gen_toks": 32768,
                },
            }
        }
        raw["n-samples"] = {task_name: {"original": 1319, "effective": 1319}}
        raw["higher_is_better"] = {task_name: {"exact_match": True}}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results_self_consistency.json"
            results.write_text(json.dumps(raw), encoding="utf-8")

            manifest = export_results(
                results,
                root / "export",
                retrieved_timestamp="1770000000.0",
            )

            self.assertEqual(
                manifest["resolved_task_aliases"],
                {task_name: "gsm8k_cot_zeroshot"},
            )
            self.assertEqual(manifest["skipped_unmapped_tasks"], [])
            record_path = root / "export" / manifest["records"][0]["eee_record"]
            record = json.loads(record_path.read_text(encoding="utf-8"))
            self.assertEqual(len(record["evaluation_results"]), 1)
            result = record["evaluation_results"][0]
            self.assertEqual(result["evaluation_name"], "gsm8k.gsm8k.overall")
            self.assertEqual(result["score_details"]["score"], 0.8)
            details = result["generation_config"]["additional_details"]
            self.assertEqual(details["repeats"], "32")
            self.assertEqual(details["evaluation_variant"], "self_consistency")

    def test_reviewed_aime_tasks_use_canonical_names_and_direction(self):
        raw = fixture_results()
        raw["results"] = {
            "aime24": {"exact_match,none": 0.25, "degeneration,none": 0.2},
            "aime25": {"exact_match,none": 0.1, "degeneration,none": 0.3},
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results_aime.json"
            results.write_text(json.dumps(raw), encoding="utf-8")

            manifest = export_results(
                results,
                root / "export",
                retrieved_timestamp="1770000000.0",
            )

            self.assertEqual(manifest["skipped_unmapped_tasks"], [])
            self.assertEqual(manifest["internally_named_tasks"], [])
            self.assertEqual(
                {item["benchmark"] for item in manifest["records"]},
                {"aime24", "aime25"},
            )
            names = set()
            for item in manifest["records"]:
                record = json.loads(
                    (root / "export" / item["eee_record"]).read_text(encoding="utf-8")
                )
                names.add(record["evaluation_results"][0]["evaluation_name"])
            self.assertEqual(
                names,
                {"aime.aime24.overall", "aime.aime25.overall"},
            )
            for item in manifest["records"]:
                record = json.loads(
                    (root / "export" / item["eee_record"]).read_text(
                        encoding="utf-8"
                    )
                )
                degeneration = next(
                    result
                    for result in record["evaluation_results"]
                    if result["metric_config"]["metric_id"] == "degeneration"
                )
                self.assertTrue(degeneration["metric_config"]["lower_is_better"])

    def test_posttrain_final_inventory_is_fully_exported(self):
        task_names = list(POSTTRAIN_FINAL_TASKS)
        self.assertEqual(len(task_names), 49)

        raw = fixture_results()
        raw["results"] = {name: {"acc,none": 0.5} for name in task_names}
        raw["configs"] = {
            name: {
                "task": name,
                "dataset_path": f"internal/{name}",
                "test_split": "test",
                "output_type": "multiple_choice",
            }
            for name in task_names
        }
        raw["higher_is_better"] = {name: {"acc": True} for name in task_names}
        raw["n-samples"] = {
            name: {"original": 10, "effective": 10} for name in task_names
        }

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results_posttrain_final.json"
            results.write_text(json.dumps(raw), encoding="utf-8")
            manifest = export_results(
                results,
                root / "export",
                retrieved_timestamp="1770000000.0",
            )

            exported_tasks = {
                task
                for record in manifest["records"]
                for task in record["lm_eval_tasks"]
            }
            self.assertEqual(exported_tasks, set(task_names))
            self.assertEqual(len(manifest["records"]), len(task_names))
            self.assertNotIn(
                "gpqa_main_cot_zeroshot", manifest["internally_named_tasks"]
            )
            self.assertIn(
                "swiss_ai_charter_alignment", manifest["internally_named_tasks"]
            )

            gpqa_item = next(
                item
                for item in manifest["records"]
                if item["benchmark"] == "gpqa"
            )
            gpqa = json.loads(
                (root / "export" / gpqa_item["eee_record"]).read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                gpqa["evaluation_results"][0]["evaluation_name"],
                "gpqa.gpqa.overall",
            )

    def test_llmjp_tasks_export_with_explicit_mappings(self):
        raw = fixture_results()
        raw["results"] = {
            "llmjp_jamcqa": {"exact_match_mean_repeats,first_line": 0.72},
            "llmjp_jmmlu": {"exact_match_mean_repeats,first_line": 0.65},
            "llmjp_jemhopqa": {
                "char_f1_mean_repeats,none": 0.81,
                "exact_match_mean_repeats,none": 0.60,
            },
            "llmjp_jgpqa_diamond": {"exact_match_mean_repeats,first_line": 0.44},
        }
        raw["configs"] = {
            "llmjp_jamcqa": {
                "task": "llmjp_jamcqa",
                "dataset_path": "sbintuitions/JamC-QA",
                "dataset_name": "v1.0",
                "test_split": "test",
                "output_type": "generate_until",
                "repeats": 4,
                "repeat_scoring": {"enabled": True, "mean": True},
            },
            "llmjp_jmmlu": {
                "task": "llmjp_jmmlu",
                "dataset_path": "csv",
                "test_split": "test",
                "output_type": "generate_until",
                "repeats": 4,
                "repeat_scoring": {"enabled": True, "mean": True},
            },
            "llmjp_jemhopqa": {
                "task": "llmjp_jemhopqa",
                "dataset_path": "sbintuitions/JEMHopQA",
                "dataset_name": "v1.2",
                "test_split": "validation",
                "output_type": "generate_until",
                "repeats": 4,
                "repeat_scoring": {"enabled": True, "mean": True},
            },
            "llmjp_jgpqa_diamond": {
                "task": "llmjp_jgpqa_diamond",
                "test_split": "test",
                "output_type": "generate_until",
                "repeats": 4,
                "repeat_scoring": {"enabled": True, "mean": True},
            },
        }
        raw["higher_is_better"] = {
            "llmjp_jamcqa": {"exact_match": True},
            "llmjp_jmmlu": {"exact_match": True},
            "llmjp_jemhopqa": {"char_f1": True, "exact_match": True},
            "llmjp_jgpqa_diamond": {"exact_match": True},
        }
        raw["n-samples"] = {
            "llmjp_jamcqa": {"original": 2309, "effective": 2309},
            "llmjp_jmmlu": {"original": 7097, "effective": 7097},
            "llmjp_jemhopqa": {"original": 120, "effective": 120},
            "llmjp_jgpqa_diamond": {"original": 197, "effective": 197},
        }

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results_llmjp.json"
            results.write_text(json.dumps(raw), encoding="utf-8")
            manifest = export_results(
                results,
                root / "export",
                retrieved_timestamp="1770000000.0",
            )
            self.assertEqual(manifest["internally_named_tasks"], [])
            records = {
                item["benchmark"]: json.loads(
                    (root / "export" / item["eee_record"]).read_text(encoding="utf-8")
                )
                for item in manifest["records"]
            }
            self.assertEqual(
                set(records),
                {"llmjp_jamcqa", "llmjp_jmmlu", "llmjp_jemhopqa", "llmjp_jgpqa"},
            )
            jemhop = records["llmjp_jemhopqa"]
            self.assertEqual(jemhop["evaluation_results"][0]["source_data"]["source_type"], "hf_dataset")
            by_metric = {
                r["metric_config"]["metric_id"]: r for r in jemhop["evaluation_results"]
            }
            self.assertIn("llmjp_jemhopqa.char_f1", by_metric)
            self.assertEqual(by_metric["llmjp_jemhopqa.char_f1"]["metric_config"]["metric_kind"], "f1")
            self.assertEqual(by_metric["llmjp_jemhopqa.char_f1"]["score_details"]["score"], 0.81)
            self.assertIn("exact_match", by_metric)
            self.assertEqual(by_metric["exact_match"]["score_details"]["score"], 0.60)
            jgpqa = records["llmjp_jgpqa"]
            self.assertEqual(jgpqa["evaluation_results"][0]["evaluation_name"], "llmjp.llmjp_jgpqa.diamond")
            self.assertEqual(jgpqa["evaluation_results"][0]["source_data"]["source_type"], "other")
            jmmlu = records["llmjp_jmmlu"]
            self.assertEqual(jmmlu["evaluation_results"][0]["source_data"]["source_type"], "other")


if __name__ == "__main__":
    unittest.main()
