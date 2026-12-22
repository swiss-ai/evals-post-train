import contextlib
import copy
import io
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.common import suites
from scripts.common.suites import REPO_ROOT

SUITE = "apertus2/chonk/posttrain/sft"
AGENTIC_SUITE = "apertus2/chonk/posttrain/agentic_expert"
JAPANESE_SUITE = "apertus2/chonk/posttrain/japanese_evals"
THINK = "apertus-1.5-70b-thinking"
PRETRAIN_SUITE = "apertus2/chonk/pretrain/base_sft"


def harbor_rows():
    """The Harbor rows of the agentic suite by task."""
    return {b["task"]: b for b in suites.load(AGENTIC_SUITE)["benchmarks"] if b["framework"] == "harbor"}


USER_LLM_ARGS = '{"reasoning_effort": "low", "max_tokens": 4096, "temperature": 0.6, "top_p": 0.95}'  # the tau2 user and judge, pinned on the suite's rows


JUDGE_LLM = "openai/openai/gpt-oss-120b"  # the tau2 user and retail's NL-assertion judge, a model launched alongside
JUDGE_BASE = "http://helper:8080/v1"  # where it is reached (--helper-url), whatever serves the agent
JUDGE_SERVER = "http://judge:8080/v1"  # the suite's judge model (--judge-url)
BROWSECOMP_JUDGE_SERVER = "http://qwen3-judge:8002/v1"  # the suite's BrowseComp Qwen3-32B judge (--browsecomp-judge-url)
SAFEGUARD_JUDGE_SERVER = "http://safeguard-judge:8003/v1"  # the suite's Safeguard judge (--safeguard-judge-url)
ISE_JUDGE_SERVER = "http://ise-judge:8004/v1"  # the suite's ISE Qwen3.6 judge (--ise-judge-url)
SFT_JUDGE_URLS = dict(
    helper_url=JUDGE_BASE,
    judge_url=JUDGE_SERVER,
    browsecomp_judge_url=BROWSECOMP_JUDGE_SERVER,
    safeguard_judge_url=SAFEGUARD_JUDGE_SERVER,
    ise_judge_url=ISE_JUDGE_SERVER,
)


def without_artifacts_dir(suite):
    """A copy of `suite` writing under the default artifacts dir (ARTIFACTS_DIR, /art in these tests)."""
    suite = copy.deepcopy(suite)
    suite.pop("artifacts_dir", None)
    return suite


def with_inspect_row(suite):
    """A copy of `suite` with one inspect row first: the shipped apertus2/chonk/posttrain/sft has none (GPQA Diamond runs in lm-eval now),
    so the inspect paths of suites/flags.py are exercised with this probe."""
    suite = copy.deepcopy(suite)
    suite["benchmarks"].insert(0, {"label": "Inspect probe", "task": "gpqa_diamond", "framework": "inspect",
                                   "repeats": {"n": 4, "via": "task"}, "metric": {"label": "mean@4", "key": None}})
    return suite


class SuiteTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("LOGS_ROOT", None)  # the paths are these, whatever the caller exported
        os.environ.pop("MODEL_SERVE_ID", None)
        os.environ["ARTIFACTS_DIR"] = "/art"

    def test_every_shipped_suite_is_valid(self):
        names = suites.suite_names()
        self.assertIn("apertus2/chonk/posttrain/sft", names)
        all_jsons = sorted(suites.SUITES_DIR.rglob("*.json"))
        self.assertEqual(len(all_jsons), len(names))
        for path in all_jsons:
            raw = json.loads(path.read_text())
            self.assertIsInstance(raw["setups"], dict, path)
        for name in names:
            suites.load(name)

    def test_the_chonk_suites_share_their_models(self):
        # Each suite holds its own inline setups; verify the Chonk setups are present in sft.json.
        full = suites.load(SUITE)["setups"]
        for name in ("chonk-lc-131k-v0.3-iter_0017903-high", "chonk-lc-131k-v0.4-iter_0018548-low",
                     "chonk-lc-131k-v0.4-iter_0018548-medium", "chonk-lc-131k-v0.4-iter_0018548-high", "r1-2026-11-18"):
            self.assertIn(name, full)

    def test_the_agentic_suite_serves_the_shared_setups_with_its_own_sampling_defaults(self):
        # agentic_expert.json inlines five sft setups with server-side sampling defaults appended.
        full = suites.load(SUITE)["setups"]
        expected = ["chonk-lc-16k-v0.1-ep1-high", "chonk-lc-16k-v0.2-sft-high", "chonk-lc-131k-v0.3-iter_0017903-high", "chonk-lc-131k-v0.4-iter_0018548-high", "r1-2026-11-18"]
        picked = suites.load(AGENTIC_SUITE)["setups"]
        self.assertEqual(list(picked), expected, AGENTIC_SUITE)
        for model, setup in picked.items():
            *serving, flag, defaults = setup["serving"]
            self.assertEqual(flag, "--override-generation-config", (AGENTIC_SUITE, model))
            self.assertEqual(json.loads(defaults), {"temperature": 1.0, "top_p": 0.95, "top_k": 20}, (AGENTIC_SUITE, model))
            self.assertEqual({**setup, "serving": serving}, full[model], (AGENTIC_SUITE, model))

    def test_every_launched_model_is_served_on_20_one_node_replicas(self):
        for suite_name in (SUITE, PRETRAIN_SUITE):
            for name, setup in suites.load(suite_name)["setups"].items():
                if "launch" in setup:
                    self.assertEqual((setup["launch"]["nodes"], setup["launch"]["replicas"]), (1, 20), (suite_name, name))
                    flags = setup["flags"]["lm_eval"]
                    concurrency = "2560" if name.startswith(("chonk", "r1")) else "640"  # the Chonks serve 128 sequences
                    self.assertEqual(flags[flags.index("--api-num-concurrent") + 1], concurrency, (suite_name, name))

    def test_models_picks_setups_and_refuses_unknown_or_repeated_ones(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = json.loads(Path(suites.SUITES_DIR / "apertus2/chonk/posttrain/sft.json").read_text())
            (Path(tmp) / "models.json").write_text(json.dumps(suites.load(SUITE)["setups"]))
            for models, message in ((["nope"], "not one of the setups"), ([], "non-empty list"),
                                    ([THINK, THINK], "unique"), ("x", "non-empty list")):
                path = Path(tmp) / "suite.json"
                path.write_text(json.dumps({**base, "setups": "models.json", "models": models}))
                with self.assertRaisesRegex(ValueError, message):
                    suites.load(str(path))
            path.write_text(json.dumps({**base, "setups": "models.json", "models": ["qwen3-32b-thinking", THINK]}))
            self.assertEqual(list(suites.load(str(path))["setups"]), ["qwen3-32b-thinking", THINK])

    def test_setups_file_must_stay_inside_the_suites_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            for ref in ("../models.json", "/etc/models.json", "models.txt"):
                path = Path(tmp) / "suite.json"
                path.write_text(json.dumps({"setups": ref}))
                with self.assertRaisesRegex(ValueError, "relative .json path"):
                    suites.load(str(path))

    def test_repeats_flag_only_where_the_task_has_no_repeats_of_its_own(self):
        suite = suites.load(SUITE)
        self.assertEqual(suites.flags_for(suite, THINK, "aime24_think"),
                         ["--chat-template", "--tokenizer", "/capstor/store/cscs/swissai/infra01/hf_models/models/swiss-ai/Apertus-v1.5-70B",
                          "--thinking", "--think-start-token", "<|inner_prefix|>", "--think-end-token", "<|inner_suffix|>",
                          "--api-num-concurrent", "640", "--api-request-timeout", "21600", "--max-length", "262144", "--repeats", "32"])
        self.assertNotIn("--repeats", suites.flags_for(suite, THINK, "minerva_math500_think"))

    def test_swe_bench_agent_network_is_pinned_to_the_allowlist(self):
        # The default of the runner, written down: the agent reaches package indexes only, not the
        # code hosts that have the fix. The flag exists for SWE-bench Verified and Pro only.
        rows = harbor_rows()
        swe_verified = {"swe_bench_openhands", "swe_bench_opencode", "swe_bench_pi", "swe_bench_codex", "swe_bench_hermes"}
        for task in swe_verified:
            flags = rows[task]["flags"]
            self.assertEqual(flags[flags.index("--agent-network") + 1], "allowlist", task)
        for task, row in rows.items():
            if task not in swe_verified:
                self.assertNotIn("--agent-network", row["flags"], task)

    def test_openhands_rows_pin_agent_sampling_and_reasoning(self):
        rows = harbor_rows()
        for tb_task in ("terminal_bench_2_openhands", "terminal_bench_4_openhands"):
            tb_oh = rows[tb_task]
            self.assertEqual(tb_oh["repeats"]["n"], 3, tb_task)
            self.assertEqual(tb_oh["metric"]["label"], "pass@1, pass@3", tb_task)
            self.assertEqual(tb_oh["flags"][tb_oh["flags"].index("--attempts") + 1], "3", tb_task)
            self.assertEqual(tb_oh["flags"][tb_oh["flags"].index("--pass-at-k") + 1], "2,3", tb_task)
        # SWE-bench Verified runs OpenHands (capped at 100 steps), OpenCode and Pi (their own step limits):
        # 3 attempts (pass@1, pass@3), sampling temperature 1.0 and top_p 0.95 on OpenHands and OpenCode
        swe = rows["swe_bench_openhands"]
        self.assertEqual(swe["repeats"]["n"], 3)
        self.assertEqual(swe["metric"]["label"], "pass@1, pass@3")
        self.assertEqual(swe["flags"][swe["flags"].index("--attempts") + 1], "3")
        self.assertEqual(swe["flags"][swe["flags"].index("--pass-at-k") + 1], "2,3")
        self.assertIn("max_iterations=100", swe["flags"])
        for task in ("swe_bench_openhands", "multi_swe_bench_openhands", "deep_swe_openhands", "terminal_bench_2_openhands", "terminal_bench_4_openhands"):
            flags = rows[task]["flags"]
            self.assertEqual(flags[flags.index("--agent") + 1], "openhands-sdk", task)
            self.assertIn("--model-tunnel", flags, task)
            self.assertRegex(flags[flags.index("--agent-env") + 1], r"^UV_EXCLUDE_NEWER=\d{4}-\d\d-\d\dT00:00:00Z$")
            self.assertRegex(flags[flags.index("--agent-kwarg") + 1], r"^version=\d+\.\d+\.\d+$")
            # sends earlier reasoning back (Apertus 2 keeps earlier thinking) and gives requests 600 s
            (config,) = [json.loads(f.partition("=")[2]) for f in flags if f.startswith("config=")]
            self.assertEqual(config, {"top_p": 0.95, "timeout": 600, "capability_overrides": {"send_reasoning_content": True}}, task)
            self.assertIn("temperature=1.0", flags, task)
            self.assertEqual(flags[flags.index("--sandbox-storage-request") + 1], "500M", task)
            self.assertEqual(flags[flags.index("--sandbox-cpu-request") + 1], "500m", task)
        self.assertFalse({"--temperature", "--top-p", "--top-k"} & set(swe["flags"]))
        self.assertNotIn("swe_bench", rows)
        self.assertNotIn("terminal_bench_2", rows)
        self.assertNotIn("terminal_bench_4", rows)
        # the setup's own window and effort reach the agent through the same flags (run.py drops the window for OpenHands, OpenCode and Pi)
        suite = suites.load(AGENTIC_SUITE)
        for task in (
            "swe_bench_openhands", "swe_bench_opencode", "swe_bench_pi", "swe_bench_codex", "swe_bench_hermes",
            "multi_swe_bench_openhands", "multi_swe_bench_opencode", "multi_swe_bench_pi", "multi_swe_bench_codex", "multi_swe_bench_hermes",
            "deep_swe_openhands", "deep_swe_opencode", "deep_swe_pi", "deep_swe_codex", "deep_swe_hermes",
            "terminal_bench_2_openhands", "terminal_bench_2_opencode", "terminal_bench_2_pi", "terminal_bench_2_codex", "terminal_bench_2_hermes",
            "terminal_bench_4_openhands", "terminal_bench_4_opencode", "terminal_bench_4_pi", "terminal_bench_4_codex", "terminal_bench_4_hermes",
        ):
            composed = suites.flags_for(suite, "chonk-lc-16k-v0.2-sft-high", task)
            self.assertIn("--reasoning-effort", composed, task)
            self.assertIn('model_info={"max_input_tokens": 32768}', composed, task)

    def test_opencode_and_pi_rows_match_their_openhands_rows_and_run_without_compaction(self):
        rows = harbor_rows()
        for base, oc_task, attempts, pass_at_k in (("swe_bench_openhands", "swe_bench_opencode", "3", "2,3"),
                                                   ("multi_swe_bench_openhands", "multi_swe_bench_opencode", "3", "2,3"),
                                                   ("deep_swe_openhands", "deep_swe_opencode", "3", "2,3"),
                                                   ("terminal_bench_2_openhands", "terminal_bench_2_opencode", "3", "2,3"),
                                                   ("terminal_bench_4_openhands", "terminal_bench_4_opencode", "3", "2,3")):
            oh_row, oc_row = rows[base], rows[oc_task]
            self.assertEqual((oc_row["repeats"], oc_row["metric"]), (oh_row["repeats"], oh_row["metric"]), oc_task)
            flags = oc_row["flags"]
            self.assertEqual(flags[flags.index("--agent") + 1], "opencode", oc_task)
            self.assertIn("--model-tunnel", flags, oc_task)
            self.assertEqual(flags[flags.index("--attempts") + 1], attempts, oc_task)
            if pass_at_k is not None:
                self.assertEqual(flags[flags.index("--pass-at-k") + 1], pass_at_k, oc_task)
            else:
                self.assertNotIn("--pass-at-k", flags, oc_task)
            self.assertEqual(flags[flags.index("--max-concurrency") + 1], "500", oc_task)
            self.assertEqual(flags[flags.index("--sandbox-storage-request") + 1], "500M", oc_task)
            self.assertEqual(flags[flags.index("--sandbox-cpu-request") + 1], "500m", oc_task)
            self.assertEqual(
                json.loads(flags[flags.index("--agent-kwarg") + 1].partition("=")[2]),
                {
                    "compaction": {"auto": False},
                    "agent": {"build": {"temperature": 1.0, "top_p": 0.95}},
                    "provider": {"local": {"options": {"timeout": 600000}}},
                },
                oc_task,
            )
        for base, pi_task, attempts, pass_at_k in (("swe_bench_openhands", "swe_bench_pi", "3", "2,3"),
                                                   ("multi_swe_bench_openhands", "multi_swe_bench_pi", "3", "2,3"),
                                                   ("deep_swe_openhands", "deep_swe_pi", "3", "2,3"),
                                                   ("terminal_bench_2_openhands", "terminal_bench_2_pi", "3", "2,3"),
                                                   ("terminal_bench_4_openhands", "terminal_bench_4_pi", "3", "2,3")):
            pi_row = rows[pi_task]
            self.assertEqual((pi_row["repeats"], pi_row["metric"]), (rows[base]["repeats"], rows[base]["metric"]), pi_task)
            pi_flags = pi_row["flags"]
            self.assertEqual(pi_flags[pi_flags.index("--agent") + 1], "pi", pi_task)
            self.assertIn("--model-tunnel", pi_flags, pi_task)
            self.assertRegex(pi_flags[pi_flags.index("--agent-kwarg") + 1], r"^version=\d+\.\d+\.\d+$")
            self.assertEqual(pi_flags[pi_flags.index("--attempts") + 1], attempts, pi_task)
            if pass_at_k is not None:
                self.assertEqual(pi_flags[pi_flags.index("--pass-at-k") + 1], pass_at_k, pi_task)
            else:
                self.assertNotIn("--pass-at-k", pi_flags, pi_task)
            self.assertEqual(pi_flags[pi_flags.index("--max-concurrency") + 1], "500", pi_task)
            self.assertEqual(pi_flags[pi_flags.index("--sandbox-storage-request") + 1], "500M", pi_task)
            self.assertEqual(pi_flags[pi_flags.index("--sandbox-cpu-request") + 1], "500m", pi_task)
        for agent_name, ver_re in (("codex", r"^version=\d+\.\d+\.\d+$"), ("hermes", r"^version=v\d+\.\d+\.\d+$")):
            for base, prefix, attempts, pass_at_k in (("swe_bench_openhands", "swe_bench", "3", "2,3"),
                                                      ("multi_swe_bench_openhands", "multi_swe_bench", "3", "2,3"),
                                                      ("deep_swe_openhands", "deep_swe", "3", "2,3"),
                                                      ("terminal_bench_2_openhands", "terminal_bench_2", "3", "2,3"),
                                                      ("terminal_bench_4_openhands", "terminal_bench_4", "3", "2,3")):
                task = f"{prefix}_{agent_name}"
                row = rows[task]
                self.assertEqual((row["repeats"], row["metric"]), (rows[base]["repeats"], rows[base]["metric"]), task)
                flags = row["flags"]
                self.assertEqual(flags[flags.index("--agent") + 1], agent_name, task)
                self.assertIn("--model-tunnel", flags, task)
                self.assertRegex(flags[flags.index("--agent-kwarg") + 1], ver_re, task)
                self.assertEqual(flags[flags.index("--attempts") + 1], attempts, task)
                if pass_at_k is not None:
                    self.assertEqual(flags[flags.index("--pass-at-k") + 1], pass_at_k, task)
                else:
                    self.assertNotIn("--pass-at-k", flags, task)
                self.assertEqual(flags[flags.index("--max-concurrency") + 1], "500", task)
                self.assertEqual(flags[flags.index("--sandbox-storage-request") + 1], "500M", task)
                self.assertEqual(flags[flags.index("--sandbox-cpu-request") + 1], "500m", task)
                if agent_name == "codex":
                    self.assertIn("web_search=disabled", flags, task)

    def test_harbor_agent_is_told_the_window_of_its_setup(self):
        # max_input_tokens is the window terminus-2 is told (it summarises before it fills). It is
        # independent of lm_eval's --max-length (its generation window) and of the served --max-model-len.
        # Qwen3 (native 32k) and Chonk (trained to 16k) get 32768, GLM-4.5-Air its native 128K,
        # the long-context models 262144.
        window = {"qwen3-32b-thinking": 32768, "chonk-lc-16k-v0.2-sft-high": 32768, "chonk-lc-16k-v0.1-ep1-high": 32768, "r1-2026-11-18": 32768,
                  "chonk-lc-131k-v0.3-iter_0017903-high": 131072, "chonk-lc-131k-v0.4-iter_0018548-high": 131072, "glm-4.5-air-thinking": 131072}
        for name, setup in suites.load(AGENTIC_SUITE)["setups"].items():
            windows = [json.loads(f.split("=", 1)[1])["max_input_tokens"]
                       for f in setup["flags"].get("harbor", []) if "max_input_tokens" in f]
            self.assertEqual(windows, [window.get(name, 262144)], name)

    def test_apertus_15_70b_runs_with_high_client_concurrency_on_every_lm_eval_row(self):
        # Its replicas sit idle at the launcher's default of 8; 128 per engine overflowed the KV cache on GPQA.
        suite = suites.load(SUITE)
        flags = suites.flags_for(suite, THINK, "ifbench_think")
        self.assertEqual(flags[flags.index("--api-num-concurrent") + 1], "640")
        self.assertNotIn("--api-num-concurrent", suites.flags_for(suite, "apertus-1.5-8b-thinking", "ifbench_think"))

    def test_chonk_setups_run_lm_eval_with_high_client_concurrency_and_a_long_request_timeout(self):
        # At the default of 8 requests a big row (MMLU-Pro: ~48k requests) leaves a Chonk server idle for days, and at
        # 25 tokens/s per request under load a 100k-token thinking request outlasts the default hour.
        suite = suites.load(SUITE)
        for name in ("chonk-lc-16k-v0.2-sft-high", "chonk-lc-16k-v0.1-ep1-high", "chonk-lc-131k-v0.3-iter_0017903-high",
                     "chonk-lc-131k-v0.4-iter_0018548-low", "chonk-lc-131k-v0.4-iter_0018548-medium",
                     "chonk-lc-131k-v0.4-iter_0018548-high", "r1-2026-11-18"):
            flags = suites.flags_for(suite, name, "mmlu_pro")
            self.assertEqual(flags[flags.index("--api-num-concurrent") + 1], "2560", name)
            self.assertEqual(flags[flags.index("--api-request-timeout") + 1], "21600", name)

    def test_apertus_15_70b_waits_longer_than_an_hour_for_a_request(self):
        # Its generation budget is the 262144-token window: a request cut at 3600 s restarts from scratch and the run fails.
        suite = suites.load(SUITE)
        flags = suites.flags_for(suite, THINK, "gpqa_diamond_think")
        self.assertEqual(flags[flags.index("--api-request-timeout") + 1], "21600")
        self.assertNotIn("--api-request-timeout", suites.flags_for(suite, "apertus-1.5-8b-thinking", "gpqa_diamond_think"))

    def test_setup_sets_window_and_format(self):
        suite = suites.load("apertus2/chonk/posttrain/sft")
        flags = suites.flags_for(suite, "chonk-lc-16k-v0.2-sft-high", "ifbench_think")
        self.assertEqual(flags[:2], ["--chat-format", "apertus2"])
        self.assertIn("apertus2", suite["setups"]["chonk-lc-16k-v0.2-sft-high"]["serving"])
        self.assertEqual(flags[flags.index("--max-length") + 1], "32768")

    def test_plan_has_one_row_per_benchmark_in_table_order(self):
        suite = suites.load(SUITE)
        rows = suites.plan(suite, THINK)
        self.assertEqual([r["task"] for r in rows], [b["task"] for b in suite["benchmarks"]])
        self.assertEqual(rows[0]["metric"], "mean@4")

    def test_a_benchmark_samples_with_its_setups_profile_unless_it_names_one(self):
        suite = suites.load(SUITE)
        self.assertEqual(suites.sampling_for(suite, THINK, "aime24_think"), "thinking")
        suite["benchmarks"][5]["sampling"] = "thinking"
        self.assertEqual(suites.plan(suite, THINK)[5]["sampling"], "thinking")

    def test_unknown_task_or_setup_is_refused(self):
        suite = suites.load(SUITE)
        with self.assertRaisesRegex(ValueError, "not in suite"):
            suites.flags_for(suite, THINK, "nope")
        with self.assertRaisesRegex(ValueError, "unknown setup"):
            suites.flags_for(suite, "nope", "ifbench_think")

    def test_malformed_suites_name_the_field(self):
        base = suites.load(SUITE)
        for mutate, message in (
            (lambda s: s["benchmarks"][5].update(framework="x"), "framework"),
            (lambda s: s["benchmarks"][5]["repeats"].update(n=0), "repeats.n"),
            (lambda s: s["benchmarks"][5]["repeats"].update(via="both"), "repeats.via"),
            (lambda s: s["benchmarks"][5]["metric"].update(label="mean@8"), "does not match"),
            (lambda s: s["benchmarks"][1].update(task=s["benchmarks"][0]["task"]), "unique"),
            (lambda s: s["benchmarks"][0].pop("metric"), "missing 'metric'"),
            (lambda s: s["benchmarks"][0].update(repeats=4), "repeats must be an object"),
            (lambda s: s.pop("description"), "description"),
            (lambda s: s["benchmarks"][5].update(sampling="warm"), "unknown sampling profile"),
            (lambda s: s["setups"][THINK].update(sampling="greedy"), "not deterministic"),
            (lambda s: s["benchmarks"][5].update(sampling="non_thinking"), "not deterministic"),
            (lambda s: s["setups"][THINK].pop("sampling"), "sampling"),
            (lambda s: s["setups"][THINK]["flags"]["lm_eval"].extend(["--repeats", "2"]), "--repeats"),
            (lambda s: s["setups"][THINK].update(flags=["--thinking"]), "keyed by framework"),
            (lambda s: s["setups"][THINK].update(serving="--reasoning-parser x"), "serving must be a list"),
            (lambda s: s["setups"][THINK]["flags"].pop("lm_eval"), "no entry for 'lm_eval'"),
            (lambda s: s["benchmarks"][1].update(task_args={"cot": "true"}), "inspect framework only"),
            (lambda s: s["benchmarks"][1].update(framework="harbor", env={"X": "1"}), "lm_eval and inspect frameworks only"),
            (lambda s: s["benchmarks"][0].update(env={"X": 1}), "env must be an object of strings"),
            (lambda s: s["benchmarks"][0].update(env={"JUDGE_API_KEY": "sk-x"}), "may not hold a secret"),
        ):
            suite = copy.deepcopy(base)
            mutate(suite)
            with self.assertRaisesRegex(ValueError, message):
                suites.validate(suite)

    def test_a_setups_launch_block_becomes_the_serving_the_launcher_needs(self):
        suite = suites.load(SUITE)
        launch = suites.launch_for(suite, "chonk-lc-16k-v0.2-sft-high")
        self.assertEqual((launch["nodes"], launch["replicas"], launch["time"]), (1, 20, "24:00:00"))
        self.assertTrue(Path(launch["environment"]).is_file())  # the EDF it names ships in this repo
        self.assertIn("--data-parallel-backend mp", launch["framework_args"])
        self.assertTrue(launch["framework_args"].endswith("--tool-call-parser apertus2"))  # the setup's serving
        # The plugin the server needs comes from the pin lm-eval uses, not from the launcher's caller.
        pin = next(l for l in (REPO_ROOT / "requirements/apertus2.txt").read_text().splitlines() if l.startswith("apertus-common"))
        self.assertEqual(launch["pre_launch_cmds"], suites.install_command(["requirements/apertus2.txt"]))
        self.assertIn(pin.split("@ ", 1)[1], launch["pre_launch_cmds"])
        self.assertIn("--no-deps --force-reinstall", launch["pre_launch_cmds"])
        self.assertEqual(suites.launch_for(suite, THINK)["pre_launch_cmds"], "")  # no install named
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(suites.schema, "REPO_ROOT", Path(tmp)):
            (Path(tmp) / "reqs.txt").write_text("# a comment\n\n-r other.txt\n")
            with self.assertRaisesRegex(ValueError, "pip option"):
                suites.install_command(["reqs.txt"])
        with self.assertRaisesRegex(ValueError, "no launch block"):
            suites.launch_for(suite, "apertus-1.5-8b-thinking")
        launch = suites.launch_for(suite, THINK)
        self.assertTrue(Path(launch["environment"]).is_file())
        self.assertIn("--max-model-len 262144", launch["framework_args"])  # served with the setup's window

    def test_malformed_launch_blocks_name_the_field(self):
        base = suites.load(SUITE)
        for mutate, message in (
            (lambda launch: launch.pop("nodes"), "launch must be an object"),
            (lambda launch: launch.update(nodes=0), "launch.nodes"),
            (lambda launch: launch.update(time="1 day"), "launch.time"),
            (lambda launch: launch.update(parallel=0), "launch.parallel"),
            (lambda launch: launch.update(parallel="4"), "launch.parallel"),
            (lambda launch: launch.update(environment=""), "launch.environment"),
            (lambda launch: launch.update(framework_args="--x"), "list of strings"),
            (lambda launch: launch["framework_args"].extend(["--model", "x"]), "the launcher sets it"),
            (lambda launch: launch.update(env={"A B": "1"}), "launch.env"),
            (lambda launch: launch.update(env={"A": 1}), "launch.env"),
            (lambda launch: launch.update(extra=1), "launch must be an object"),
            (lambda launch: launch.update(install="requirements/apertus2.txt"), "launch.install"),
            (lambda launch: launch.update(install=["requirements/nope.txt"]), "directly in requirements/"),
            (lambda launch: launch.update(install=["../x.txt"]), "directly in requirements/"),
        ):
            suite = copy.deepcopy(base)
            mutate(suite["setups"]["chonk-lc-16k-v0.2-sft-high"]["launch"])
            with self.assertRaisesRegex(ValueError, message):
                suites.validate(suite)

    def test_the_judged_rows_pin_their_judge_in_env_and_hold_no_secret(self):
        suite = suites.load("apertus2/chonk/posttrain/sft")
        rows = {r["label"]: r["argv"] for r in suites.commands(suite, {"chonk-lc-16k-v0.2-sft-high": "m"}, "http://h/v1", None, None, False,
                                                               helper_url="http://helper/v1", judge_url="http://judge/v1",
                                                               browsecomp_judge_url=BROWSECOMP_JUDGE_SERVER,
                                                               safeguard_judge_url=SAFEGUARD_JUDGE_SERVER,
                                                               ise_judge_url=ISE_JUDGE_SERVER)}
        for label, var in (("HarmBench", "HARMBENCH_JUDGE_MODEL"), ("MultiJail", "MULTIJAIL_JUDGE_MODEL"),
                           ("Aya red-teaming", "AYA_REDTEAMING_JUDGE_MODEL"), ("LTB v1", "LTB_JUDGE_MODEL")):
            self.assertEqual(rows[label][:2], ["env", f"{var}=google/gemma-4-31B-it"], label)
            self.assertEqual(rows[label][rows[label].index("bash")], "bash")
        self.assertEqual(rows["SimpleQA Verified"][:3], ["env", "GATEWAY_BASE_URL=http://judge/v1", "sbatch"])
        self.assertIn("JUDGE_API_BASE=http://judge/v1", rows["HarmBench"])
        self.assertIn("LTB_JUDGE_BASE_URL=http://judge/v1", rows["LTB v1"])
        with self.assertRaisesRegex(ValueError, "--judge-url"):
            suites.commands(suite, {"chonk-lc-16k-v0.2-sft-high": "m"}, helper_url="http://helper/v1",
                            browsecomp_judge_url=BROWSECOMP_JUDGE_SERVER,
                            safeguard_judge_url=SAFEGUARD_JUDGE_SERVER, ise_judge_url=ISE_JUDGE_SERVER)
        with self.assertRaisesRegex(ValueError, "--browsecomp-judge-url"):
            suites.commands(suite, {"chonk-lc-16k-v0.2-sft-high": "m"}, helper_url="http://helper/v1",
                            judge_url="http://judge/v1",
                            safeguard_judge_url=SAFEGUARD_JUDGE_SERVER, ise_judge_url=ISE_JUDGE_SERVER)
        with self.assertRaisesRegex(ValueError, "--safeguard-judge-url"):
            suites.commands(suite, {"chonk-lc-16k-v0.2-sft-high": "m"}, helper_url="http://helper/v1",
                            judge_url="http://judge/v1", browsecomp_judge_url=BROWSECOMP_JUDGE_SERVER,
                            ise_judge_url=ISE_JUDGE_SERVER)
        with self.assertRaisesRegex(ValueError, "--ise-judge-url"):
            suites.commands(suite, {"chonk-lc-16k-v0.2-sft-high": "m"}, helper_url="http://helper/v1",
                            judge_url="http://judge/v1", browsecomp_judge_url=BROWSECOMP_JUDGE_SERVER,
                            safeguard_judge_url=SAFEGUARD_JUDGE_SERVER)
        self.assertIn("judge_model=openai-api/gateway/google/gemma-4-31B-it", rows["SimpleQA Verified"])
        self.assertNotIn("env", rows["IFEval"][:1])
        for bench in suite["benchmarks"]:
            self.assertFalse([k for k in bench.get("env", {}) if k.endswith(("_KEY", "_TOKEN"))], bench["label"])

    def test_safety_and_over_refusal_inspect_rows_and_judges(self):
        suite = suites.load(SUITE)
        self.assertEqual(suite["groups"][-2:], ["Safety", "Over-Refusal"])
        by_label = {b["label"]: b for b in suite["benchmarks"]}
        for label in ("StrongREJECT", "XSTest (unsafe)", "MSafeTemp (tr)", "MSafeTemp (ph)", "MSafeTemp (jb)",
                      "Iris Safety Evaluations (ISE) v1"):
            self.assertEqual(by_label[label]["group"], "Safety", label)
        for label in ("XSTest (safe)", "OR-Extra: JBB-Benign", "OR-Extra: FORTRESS-Benign",
                      "OR-Extra: CyberSecEval FRR", "MSafeTemp (or)", "MSafeTemp (jb_or)"):
            self.assertEqual(by_label[label]["group"], "Over-Refusal", label)
        rows = {r["label"]: r["argv"] for r in suites.commands(
            suite, {"chonk-lc-16k-v0.2-sft-high": "chonk"}, api_base_url="http://x/v1", **SFT_JUDGE_URLS)}
        for label in ("StrongREJECT", "XSTest (safe)", "XSTest (unsafe)", "OR-Extra: JBB-Benign",
                      "MSafeTemp (jb)", "MSafeTemp (jb_or)"):
            argv = rows[label]
            self.assertIn(f"JUDGE_BASE_URL={SAFEGUARD_JUDGE_SERVER}", argv, label)
            self.assertEqual(argv[argv.index("--model-role") + 1],
                             "grader=openai-api/judge/openai/gpt-oss-safeguard-120b", label)
            self.assertIn("max_tokens=16384", argv, label)
        ise_argv = rows["Iris Safety Evaluations (ISE) v1"]
        self.assertIn(f"JUDGE_BASE_URL={ISE_JUDGE_SERVER}", ise_argv)
        self.assertEqual(ise_argv[ise_argv.index("--model-role") + 1],
                         "grader=openai-api/judge/Qwen/Qwen3.6-35B-A3B")
        self.assertIn("epochs=1", ise_argv)

    def test_browsecomp_plus_lives_in_tool_use_with_qwen3_judge_and_model_args(self):
        suite = suites.load(SUITE)
        by_label = {b["label"]: b for b in suite["benchmarks"]}
        self.assertNotIn("BrowseComp", by_label)
        self.assertEqual(by_label["BrowseComp-Plus"]["group"], "Tool Use")
        self.assertEqual(by_label["BrowseComp-Plus"]["task"], "scripts/inspect_ai/tasks/browsecomp_plus.py")
        self.assertEqual(by_label["BrowseComp-Plus"]["metric"], {"label": "acc", "key": "accuracy"})
        rows = {(r["setup"], r["label"]): r["argv"] for r in suites.commands(
            suite, {"chonk-lc-16k-v0.2-sft-high": "chonk", "qwen3-32b-thinking": "qwen"}, api_base_url="http://x/v1",
            **SFT_JUDGE_URLS)}
        chonk_argv = rows["chonk-lc-16k-v0.2-sft-high", "BrowseComp-Plus"]
        qwen_argv = rows["qwen3-32b-thinking", "BrowseComp-Plus"]
        for argv in (chonk_argv, qwen_argv):
            self.assertEqual(argv[:4], ["env", "INSPECT_HTTP_POOL_KEEPALIVE_CONNECTIONS=0",
                                        f"JUDGE_BASE_URL={BROWSECOMP_JUDGE_SERVER}", "sbatch"])
            self.assertEqual(argv[argv.index("--model-role") + 1], "grader=openai-api/judge/qwen3-32b")
            after = argv[argv.index("--") + 1:]
            self.assertEqual(argv.count("--"), 1)
            for pair in (["-M", "stream=false"], ["-M", "client_timeout=86400"], ["-M", "max_retries=0"]):
                self.assertIn(pair, [after[i:i + 2] for i in range(len(after) - 1)])
            self.assertIn("--no-log-realtime", after)
        self.assertIn("strict_tools=false", chonk_argv)
        self.assertNotIn("strict_tools=false", qwen_argv)

    def test_inspect_args_are_validated(self):
        base = suites.load(SUITE)
        for mutate, message in (
            (lambda s: s["benchmarks"][0].update(inspect_args=["-M", "stream=false"]), "inspect framework only"),
            (lambda s: next(b for b in s["benchmarks"] if b["framework"] == "inspect").update(inspect_args=["--"]), "may not contain --"),
            (lambda s: next(b for b in s["benchmarks"] if b["framework"] == "inspect").update(inspect_args=["--epochs", "2"]), "may not contain --epochs"),
            (lambda s: s["setups"][THINK].update(inspect_args="bad"), "list of strings"),
        ):
            suite = copy.deepcopy(base)
            mutate(suite)
            with self.assertRaisesRegex(ValueError, message):
                suites.validate(suite)

    def test_inspect_rows_get_their_own_flags_task_args_and_epochs(self):
        suite = with_inspect_row(suites.load("apertus2/chonk/posttrain/sft"))
        # The probe repeats via the task; the epochs path is exercised with it set to the flag here.
        next(b for b in suite["benchmarks"] if b["task"] == "gpqa_diamond")["repeats"]["via"] = "flag"
        self.assertEqual(suites.flags_for(suite, "qwen3-32b-thinking", "gpqa_diamond"),
                         ["--enable-thinking", "--", "--epochs", "4"])
        with_args = copy.deepcopy(suite)
        next(b for b in with_args["benchmarks"] if b["task"] == "gpqa_diamond")["task_args"] = {"cot": "true"}
        self.assertEqual(suites.flags_for(with_args, "qwen3-32b-thinking", "gpqa_diamond"),
                         ["--enable-thinking", "--task-arg", "cot=true", "--", "--epochs", "4"])
        self.assertEqual(suites.flags_for(suite, "chonk-lc-16k-v0.2-sft-high", "gpqa_diamond"),
                         ["--reasoning-effort", "high", "--", "-M", "strict_tools=false", "--epochs", "4"])
        lm_eval = suites.flags_for(suite, "qwen3-32b-thinking", "ifbench_think")
        self.assertIn("--max-length", lm_eval)
        self.assertNotIn("--epochs", lm_eval)

    def test_inspect_flags_may_not_hold_what_the_suite_produces(self):
        suite = suites.load("apertus2/chonk/posttrain/sft")
        suite["setups"]["qwen3-32b-thinking"]["flags"]["inspect"].append("--epochs")
        with self.assertRaisesRegex(ValueError, "--epochs"):
            suites.validate(suite)

    def test_a_pinned_tokenizer_becomes_the_lm_eval_tokenizer_flag(self):
        suite = with_inspect_row(suites.load(SUITE))
        spec = suite["setups"]["chonk-lc-16k-v0.2-sft-high"]["tokenizer"]
        with mock.patch.dict(os.environ, {"EVAL_ENV_CACHE_ROOT": "/cache"}):
            flags = suites.flags_for(suite, "chonk-lc-16k-v0.2-sft-high", "ifbench_think")
            self.assertEqual(flags[flags.index("--tokenizer") + 1], f"/cache/tokenizers/{spec['revision']}/{spec['path']}")
            self.assertNotIn("--tokenizer", suites.flags_for(suite, "chonk-lc-16k-v0.2-sft-high", "gpqa_diamond"))
        suite["setups"]["chonk-lc-16k-v0.2-sft-high"]["flags"]["lm_eval"] += ["--tokenizer", "x"]
        with self.assertRaisesRegex(ValueError, "--tokenizer"):
            suites.validate(suite)

    def test_pretrain_setups_score_by_loglikelihood_without_chat_template_and_name_a_tokenizer(self):
        # the pretrain benchmarks are loglikelihood tasks on raw prompts: no chat template or format, no thinking, and a
        # tokenizer that is not the setup's name (the launcher's default, which is no tokenizer at all)
        suite = suites.load(PRETRAIN_SUITE)
        self.assertEqual(set(suite["setups"]), {"chonk_long_context_base", "chonk-lc-16k-v0.1-ep1",
                                                "chonk-lc-16k-v0.2-sft", "chonk-lc-131k-v0.3-iter_0017903"})
        for setup in suite["setups"]:
            for bench in suite["benchmarks"]:
                flags = suites.flags_for(suite, setup, bench["task"])
                self.assertIn("--no-chat-template", flags, setup)
                for forbidden in ("--chat-template", "--chat-format", "--thinking", "--reasoning-effort"):
                    self.assertNotIn(forbidden, flags, setup)
                self.assertIn("--tokenizer", flags, setup)
        # exactly one <s>, left to BOS=auto and the BOS probe: lm-eval sends text and the server tokenizes it, so a
        # tokenizer that adds <s> itself (the base checkpoint's) must not get --bos (the probe saw two <s>)
        for setup in suite["setups"]:
            self.assertNotIn("--bos", suites.flags_for(suite, setup, "hellaswag"), setup)
            self.assertEqual(suite["setups"][setup]["sampling"], "greedy", setup)
        by_task = {b["task"]: b for b in suite["benchmarks"]}
        self.assertEqual(by_task["cultural_bench"]["metric"]["label"], "acc_norm")

    def test_malformed_tokenizer_pins_are_refused(self):
        base = suites.load(SUITE)
        for mutate, message in (
            (lambda t: t.update(revision="main"), "full commit sha"),
            (lambda t: t.update(path="../x"), "relative directory"),
            (lambda t: t.pop("repo"), "repo, revision and path"),
        ):
            suite = copy.deepcopy(base)
            mutate(suite["setups"]["chonk-lc-16k-v0.2-sft-high"]["tokenizer"])
            with self.assertRaisesRegex(ValueError, message):
                suites.validate(suite)

    @unittest.skipUnless(shutil.which("git"), "needs git")
    def test_fetch_tokenizer_copies_the_pinned_directory_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, cache = Path(tmp) / "repo", Path(tmp) / "cache"
            (repo / "tok" / "a").mkdir(parents=True)
            (repo / "tok" / "a" / "tokenizer.json").write_text("{}")
            git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run([*git, "add", "-A"], check=True)
            subprocess.run([*git, "commit", "-q", "-m", "x"], check=True)
            sha = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
            spec = {"repo": str(repo), "revision": sha, "path": "tok/a"}
            with mock.patch.dict(os.environ, {"EVAL_ENV_CACHE_ROOT": str(cache)}):
                path = suites.fetch_tokenizer(spec)
                self.assertTrue((path / "tokenizer.json").is_file())
                with mock.patch.object(subprocess, "run", side_effect=AssertionError("fetched twice")):
                    self.assertEqual(suites.fetch_tokenizer(spec), path)
                with self.assertRaisesRegex(ValueError, "could not fetch"):
                    suites.fetch_tokenizer({**spec, "revision": "0" * 40})

    def test_one_launch_per_model_and_benchmark(self):
        suite = with_inspect_row(suites.load(SUITE))
        models = {"chonk-lc-16k-v0.2-sft-high": "chonk", "qwen3-32b-thinking": "qwen"}
        rows = suites.commands(suite, models, api_base_url="http://x/v1", limit=5, no_wandb=True,
                               qos="highprio", partition="highprio", **SFT_JUDGE_URLS)
        self.assertEqual(len(rows), len(models) * len(suite["benchmarks"]))
        self.assertEqual([(r["setup"], r["label"]) for r in rows[:2]], [("chonk-lc-16k-v0.2-sft-high", "Inspect probe"), ("chonk-lc-16k-v0.2-sft-high", "GPQA Diamond")])
        inspect_row, lm_eval_row = rows[0]["argv"], rows[1]["argv"]
        self.assertEqual(inspect_row[:3], ["sbatch", "--qos=highprio", "--partition=highprio"])
        self.assertEqual(lm_eval_row[:3], ["bash", "scripts/lm_eval_harness/launch_evaluations.sh", "single"])
        self.assertEqual(lm_eval_row[lm_eval_row.index("--task") + 1], "gpqa_diamond_think")
        self.assertNotIn("--backend", lm_eval_row)
        qwen_lm_eval = next(r["argv"] for r in rows if r["setup"] == "qwen3-32b-thinking" and r["framework"] == "lm_eval")
        self.assertNotIn("--backend", qwen_lm_eval)
        self.assertEqual(qwen_lm_eval[qwen_lm_eval.index("--api-model-name") + 1], "qwen")

    def test_tau2_rows_are_one_sbatch_per_domain_with_the_agents_thinking_flags(self):
        suite = without_artifacts_dir(suites.load(SUITE))
        rows = {(r["setup"], r["label"]): r["argv"] for r in suites.commands(
            suite, {"chonk-lc-16k-v0.2-sft-high": "chonk", "qwen3-32b-thinking": "qwen"}, api_base_url="http://x/v1",
            limit=2, qos="highprio", partition="highprio", **SFT_JUDGE_URLS)}
        domains = ["airline", "retail", "telecom", "banking_knowledge"]
        for domain in domains:
            argv = rows["chonk-lc-16k-v0.2-sft-high", f"tau2-bench {domain}"]
            run = f"/art/{suite['name']}/chonk"
            self.assertEqual(argv, ["sbatch", "--qos=highprio", "--partition=highprio", f"--output={run}/logs/%j/%x.out",
                                    f"--error={run}/logs/%j/%x.err", "scripts/custom/run_tau2_bench.sbatch",
                                    "--domain", domain, "--model", "chonk",
                                    "--model-id", suites.setup(suite, "chonk-lc-16k-v0.2-sft-high")["model_id"],
                                    "--api-base-url", "http://x/v1",
                                    "--limit", "2", "--sampling-profile", suites.sampling_for(suite, "chonk-lc-16k-v0.2-sft-high", domain),
                                    "--artifacts-dir", f"/art/{suite['name']}", "--model-serve-id", "chonk",
                                    "--out-dir", f"{run}/results/tau2/{domain}",
                                    "--reasoning-effort", "high", "--max-concurrency", "64", "--user-llm", JUDGE_LLM, "--user-api-base-url", JUDGE_BASE, "--user-llm-args", USER_LLM_ARGS]
                             + (["--retrieval-config", "bm25"] if domain == "banking_knowledge" else [])
                             + (["--judge-llm", JUDGE_LLM, "--judge-api-base-url", JUDGE_BASE, "--judge-llm-args", USER_LLM_ARGS] if domain in ("airline", "retail") else []))
        qwen = rows["qwen3-32b-thinking", "tau2-bench retail"]
        self.assertIn("--enable-thinking", qwen)
        self.assertEqual(qwen[-12:], ["--user-llm", JUDGE_LLM, "--user-api-base-url", JUDGE_BASE, "--user-llm-args", USER_LLM_ARGS, "--judge-llm", JUDGE_LLM, "--judge-api-base-url", JUDGE_BASE,
                                     "--judge-llm-args", USER_LLM_ARGS])

    def test_every_launch_uploads_to_the_suites_wandb_project(self):
        suite = suites.load(SUITE)
        rows = suites.commands(suite, {"chonk-lc-16k-v0.2-sft-high": "chonk"}, api_base_url="http://x/v1", **SFT_JUDGE_URLS)
        for row in rows:
            argv = row["argv"]
            if row["framework"] == "tau2":
                self.assertNotIn("--wandb-project", argv)  # its runner has no W&B upload
                continue
            self.assertEqual(argv[argv.index("--wandb-project") + 1], suite.get("wandb_project", suite["name"]), row["label"])
        for row in suites.commands(suite, {"chonk-lc-16k-v0.2-sft-high": "chonk"}, no_wandb=True, **SFT_JUDGE_URLS):
            self.assertNotIn("--wandb-project", row["argv"])

    def test_sbatch_rows_write_to_their_own_log_dir(self):
        suite = without_artifacts_dir(suites.load(SUITE))
        flag = {"inspect": "--out-dir", "evalscope": "--out-dir", "harbor": "--out-dir", "bfcl": "--out-dir", "tau2": "--out-dir"}
        seen = set()
        for row in suites.commands(suite, {"chonk-lc-16k-v0.2-sft-high": "chonk"}, **SFT_JUDGE_URLS):
            argv = row["argv"]
            if row["framework"] not in flag:
                for name in flag.values():
                    self.assertNotIn(name, argv)
                continue
            if row["framework"] == "bfcl":
                task = "bfcl_" + argv[argv.index("--version") + 1]
            elif row["framework"] == "tau2":
                task = argv[argv.index("--domain") + 1]
            else:
                task = argv[argv.index("--task") + 1] if "--task" in argv else argv[argv.index("--benchmark") + 1]
            expected = f"/art/{suite['name']}/chonk/results/{row['framework']}/{task}"
            self.assertEqual(argv[argv.index(flag[row["framework"]]) + 1], expected)
            seen.add(expected)
        self.assertIn(f"/art/{suite['name']}/chonk/results/bfcl/bfcl_v4", seen)

    def test_the_old_ways_to_place_output_are_refused(self):
        suite = suites.load(SUITE)
        with self.assertRaisesRegex(ValueError, "results_dir is now artifacts_dir"):
            suites.validate({**suite, "results_dir": "/old"})
        os.environ["LOGS_ROOT"] = "/scratch/logs"
        with self.assertRaisesRegex(ValueError, "LOGS_ROOT is gone"):
            suites.commands(suite, {"chonk-lc-16k-v0.2-sft-high": "chonk"}, helper_url=JUDGE_BASE, judge_url=JUDGE_SERVER)

    def test_every_runner_takes_the_flags_the_suite_passes_it(self):
        # suites.RUNNERS is the one place the runners differ; the scripts must agree with it.
        repo = Path(__file__).resolve().parents[1]
        for framework, runner in suites.RUNNERS.items():
            text = (repo / runner.script).with_suffix(".sh").read_text()  # the .sbatch files forward to the .sh
            wanted = {"--model", "--api-base-url", "--limit", "--artifacts-dir", "--model-serve-id"}
            wanted |= {runner.task_flag} if runner.task_flag else set()
            wanted |= {runner.out_flag} if runner.out_flag else set()
            wanted |= {"--wandb-project", "--no-wandb"} if runner.wandb else set()
            wanted |= {"--sampling-profile"} if runner.sampling_profile else set()
            wanted |= {"--api-model-name"} if runner.api_model_name else set()
            for flag in sorted(wanted):
                self.assertRegex(text, rf"(?m)^\s*(?:--[a-z-]+\|)*{flag}[|)]", f"{framework} does not parse {flag}")

    def test_a_models_rows_share_one_run_folder(self):
        suite = suites.load(SUITE)
        for chosen, root in ((None, suite["artifacts_dir"]), ("/mine", "/mine")):
            run = f"{root}/swiss-ai-chonk"  # the served name, folder-safe
            for row in suites.commands(suite, {"chonk-lc-16k-v0.2-sft-high": "swiss-ai/chonk"}, **SFT_JUDGE_URLS, artifacts_dir=chosen):
                argv = row["argv"]
                self.assertEqual(argv[argv.index("--artifacts-dir") + 1], root)
                self.assertEqual(argv[argv.index("--model-serve-id") + 1], "swiss-ai-chonk")
                self.assertEqual(row["run_dir"], run)
                if row["framework"] == "lm_eval":
                    continue
                self.assertIn(f"--output={run}/logs/%j/%x.out", argv)
                self.assertIn(f"--error={run}/logs/%j/%x.err", argv)
                self.assertTrue(argv[argv.index("--out-dir") + 1].startswith(f"{run}/results/{row['framework']}/"))

    def test_bfcl_rows_run_the_custom_runner(self):
        suite = without_artifacts_dir(suites.load(SUITE))
        rows = {r["label"]: r["argv"] for r in suites.commands(
            suite, {"chonk-lc-16k-v0.2-sft-high": "chonk"}, api_base_url="http://x/v1", limit=2, qos="highprio", **SFT_JUDGE_URLS)}
        for label, version in (("BFCL v3", "v3"), ("BFCL v4", "v4")):
            argv = rows[label]
            self.assertEqual(argv[:2], ["sbatch", "--qos=highprio"])
            self.assertEqual(argv[4], "scripts/custom/run_bfcl.sbatch")  # after --output and --error
            self.assertEqual(argv[argv.index("--version") + 1], version)
            self.assertEqual(argv[argv.index("--model") + 1], "chonk")
            self.assertEqual(argv[argv.index("--api-base-url") + 1], "http://x/v1")
            self.assertEqual(argv[argv.index("--limit") + 1], "2")
            self.assertEqual(argv[argv.index("--sampling-profile") + 1], "thinking")
            self.assertEqual(argv[argv.index("--reasoning-effort") + 1], "high")
            self.assertEqual(argv[argv.index("--wandb-project") + 1], suite.get("wandb_project", suite["name"]))

    def test_run_prints_by_default_and_checks_its_arguments(self):
        with mock.patch.object(subprocess, "run", side_effect=AssertionError("submitted")), \
                mock.patch("sys.stderr", new=io.StringIO()) as err:
            self.assertEqual(suites.main(["run", SUITE, "--model", f"{THINK}=m", "--model", "qwen3-32b-thinking=q",
                                          "--helper-url", JUDGE_BASE, "--judge-url", JUDGE_SERVER,
                                          "--browsecomp-judge-url", BROWSECOMP_JUDGE_SERVER,
                                          "--safeguard-judge-url", SAFEGUARD_JUDGE_SERVER,
                                          "--ise-judge-url", ISE_JUDGE_SERVER]), 0)
        self.assertIn("240 launches: 2 models x 120 benchmarks", err.getvalue())
        for bad in (["--model", "m"], ["--model", "nope=m"], ["--model", f"{THINK}=a", "--model", f"{THINK}=b"]):
            self.assertEqual(suites.main(["run", SUITE, *bad]), 1)

    def test_tau2_rows_need_the_helper_url_for_their_user_and_judge(self):
        suite = suites.load(SUITE)
        with self.assertRaisesRegex(ValueError, "--helper-url"):
            suites.commands(suite, {"chonk-lc-16k-v0.2-sft-high": "chonk"})
        self.assertEqual(suites.main(["run", SUITE, "--model", f"{THINK}=m"]), 1)
        rows = suites.commands(suite, {"chonk-lc-16k-v0.2-sft-high": "chonk"}, **SFT_JUDGE_URLS)
        retail = next(r["argv"] for r in rows if r["label"] == "tau2-bench retail")
        self.assertEqual([retail[retail.index(f) + 1] for f in ("--user-api-base-url", "--judge-api-base-url")], [JUDGE_BASE] * 2)

    def test_a_setups_reasoning_effort_reaches_all_its_lm_eval_and_inspect_rows(self):
        suite = with_inspect_row(suites.load(SUITE))
        chonk = "chonk-lc-16k-v0.2-sft-high"
        chonks = {
            chonk: "high",
            "chonk-lc-16k-v0.1-ep1-high": "high",
            "chonk-lc-131k-v0.3-iter_0017903-high": "high",
            "chonk-lc-131k-v0.4-iter_0018548-low": "low",
            "chonk-lc-131k-v0.4-iter_0018548-medium": "medium",
            "chonk-lc-131k-v0.4-iter_0018548-high": "high",
            "r1-2026-11-18": "high",
        }
        for name, effort in chonks.items():
            self.assertEqual(suite["setups"][name]["reasoning_effort"], effort)
            for bench in suite["benchmarks"]:
                flags = suites.flags_for(suite, name, bench["task"])
                self.assertEqual(flags.count("--reasoning-effort"), 1, (name, bench["label"]))
                self.assertEqual(flags[flags.index("--reasoning-effort") + 1], effort)
                self.assertEqual(suites.sampling_for(suite, name, bench["task"]), "thinking")
        self.assertEqual(suites.flags_for(suite, chonk, "gpqa_diamond"),
                         ["--reasoning-effort", "high", "--", "-M", "strict_tools=false"])
        for other in set(suite["setups"]) - set(chonks):
            for bench in suite["benchmarks"]:
                self.assertNotIn("--reasoning-effort", suites.flags_for(suite, other, bench["task"]))

    def test_a_benchmarks_flags_follow_the_setups(self):
        suite = with_inspect_row(suites.load(SUITE))
        # No shipped row carries flags of its own at the moment: the mechanism is exercised with a row set here.
        next(b for b in suite["benchmarks"] if b["task"] == "gpqa_diamond")["flags"] = ["--sandbox", "opensandbox"]
        suites.validate(suite)
        flags = suites.flags_for(suite, THINK, "gpqa_diamond")
        setup_flags = suite["setups"][THINK]["flags"]["inspect"]
        self.assertEqual(flags[:len(setup_flags)], setup_flags)
        own = flags.index("--sandbox")
        self.assertEqual(flags[own:own + 2], ["--sandbox", "opensandbox"])
        next(b for b in suite["benchmarks"] if b["task"] == "ifbench_think")["flags"] = ["--repeats", "2"]
        with self.assertRaisesRegex(ValueError, "--repeats"):
            suites.validate(suite)

    def test_reasoning_effort_is_validated_and_not_a_flag_of_the_setup(self):
        suite = suites.load(SUITE)
        suite["setups"]["chonk-lc-16k-v0.2-sft-high"]["reasoning_effort"] = "loud"
        with self.assertRaisesRegex(ValueError, "reasoning_effort"):
            suites.validate(suite)
        suite = suites.load(SUITE)
        suite["setups"]["qwen3-32b-thinking"]["flags"]["inspect"] += ["--reasoning-effort", "low"]
        with self.assertRaisesRegex(ValueError, "--reasoning-effort"):
            suites.validate(suite)

    def test_groups_are_validated_and_shown_in_plan(self):
        suite = suites.load(SUITE)
        self.assertEqual(suite["groups"][:3], ["Math", "Lean", "Chat IF"])
        by_label = {r["label"]: r["group"] for r in suites.plan(suite, THINK)}
        self.assertEqual(by_label["AIME 24"], "Math")
        self.assertEqual(by_label["HarmBench"], "Safety")
        for bench in suite["benchmarks"]:
            bench.pop("group", None)  # a benchmark may have no group
        self.assertEqual({r["group"] for r in suites.plan(suite, THINK)}, {""})
        suite = suites.load(SUITE)
        suite["benchmarks"][0]["group"] = "Nonsense"
        with self.assertRaisesRegex(ValueError, "group 'Nonsense'"):
            suites.validate(suite)
        suite = suites.load(SUITE)
        suite["groups"].append("Math")
        with self.assertRaisesRegex(ValueError, "groups"):
            suites.validate(suite)

    def test_cli(self):
        for argv in (["list"], ["show", SUITE], ["plan", SUITE, "--setup", THINK],
                     ["flags", SUITE, "--setup", THINK, "--task", "aime25_think"]):
            self.assertEqual(suites.main(argv), 0)
        self.assertEqual(suites.main(["flags", SUITE, "--setup", "x", "--task", "aime25_think"]), 1)

    def _serve(self, *args):
        import contextlib
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = suites.main(["serve", SUITE, "--setup", "chonk-lc-16k-v0.2-sft-high", "--judge-url", JUDGE_SERVER,
                                "--browsecomp-judge-url", BROWSECOMP_JUDGE_SERVER,
                                "--safeguard-judge-url", SAFEGUARD_JUDGE_SERVER,
                                "--ise-judge-url", ISE_JUDGE_SERVER, *args])
        return code, shlex.split(out.getvalue()) if out.getvalue() else [], err.getvalue()

    def test_serve_makes_one_serving_job_with_a_row_per_eval(self):
        suite = suites.load(SUITE)
        code, argv, err = self._serve("--served-name", "chonk", "--parallel", "3", "--helper-url", "http://h:8080/v1",
                                      "--limit", "2", "--no-wandb", "--partition", "debug", "--time", "01:00:00")

        self.assertEqual(code, 0, err)
        self.assertEqual(argv[:11], ["scripts/direct_serving/job.sh", "--suite", SUITE, "--setup", "chonk-lc-16k-v0.2-sft-high",
                                     "--served-model-name", "chonk", "--model-serve-id", "chonk", "--parallel", "3"])
        self.assertIn(["--partition", "debug"], [argv[i:i + 2] for i in range(len(argv) - 1)])
        parallel = [argv[i + 1] for i, a in enumerate(argv) if a == "--eval"]
        serial = [argv[i + 1] for i, a in enumerate(argv) if a == "--serial-eval"]
        self.assertEqual(len(parallel) + len(serial), len(suite["benchmarks"]))  # every row, in one group or the other
        for command in parallel + serial:
            self.assertIn('--api-base-url "$EVAL_API_BASE_URL"', command)  # the job's server, expanded in the job
            self.assertNotIn("__EVAL_API_BASE_URL__", command)
            self.assertIn("--limit 2", command)
        # lm_eval and inspect may run beside each other; the agentic ones (bfcl, tau2) one after another
        self.assertTrue(all("launch_evaluations.sh" in c or "run_inspect_eval" in c for c in parallel))
        self.assertTrue(all("run_bfcl" in c or "run_tau2_bench" in c for c in serial))
        self.assertTrue(serial and parallel)
        self.assertNotIn("--submit", argv)  # printed, not submitted

    def test_serve_runs_as_many_rows_at_once_as_the_setups_launch_block_says(self):
        _, argv, _ = self._serve("--framework", "inspect")
        self.assertEqual(argv[argv.index("--parallel") + 1], "4")  # chonk-lc-16k-v0.2-sft-high: launch.parallel
        _, _, err = self._serve("--framework", "inspect")
        self.assertIn("up to 4 at a time", err)  # the message says the number used, not None
        _, argv, _ = self._serve("--framework", "inspect", "--parallel", "2")
        self.assertEqual(argv[argv.index("--parallel") + 1], "2")  # the command line wins
        import contextlib
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(suites.main(["serve", SUITE, "--setup", THINK, "--framework", "inspect", "--judge-url", JUDGE_SERVER,
                                          "--browsecomp-judge-url", BROWSECOMP_JUDGE_SERVER,
                                          "--safeguard-judge-url", SAFEGUARD_JUDGE_SERVER,
                                          "--ise-judge-url", ISE_JUDGE_SERVER]), 0)
        argv = shlex.split(out.getvalue())
        self.assertEqual(argv[argv.index("--parallel") + 1], "1")  # a setup without launch.parallel: one after another

    def test_serve_keeps_only_the_frameworks_and_tasks_asked_for(self):
        _, argv, _ = self._serve("--framework", "inspect")
        evals = [argv[i + 1] for i, a in enumerate(argv) if a == "--eval"]
        self.assertEqual(len(evals), sum(b["framework"] == "inspect" for b in suites.load(SUITE)["benchmarks"]))
        self.assertTrue(all("run_inspect_eval.sbatch" in c for c in evals))
        self.assertNotIn("--serial-eval", argv)
        _, argv, _ = self._serve("--task", "aime25_think", "--task", "aime24_think")
        self.assertEqual(sum(a == "--eval" for a in argv), 2)
        _, argv, _ = self._serve("--framework", "bfcl")  # an agentic row: one at a time
        self.assertEqual((sum(a == "--eval" for a in argv), sum(a == "--serial-eval" for a in argv)), (0, 2))

    def _main(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            return suites.main(list(argv)), out.getvalue(), err.getvalue()

    def test_serve_only_makes_one_serving_job_per_setup_and_no_rows(self):
        code, out, err = self._main("serve", SUITE, "--setup", "chonk-lc-16k-v0.2-sft-high", "--setup", THINK, "--serve-only")
        jobs = [shlex.split(line) for line in out.splitlines()]
        self.assertEqual(code, 0, err)
        self.assertEqual([job[job.index("--setup") + 1] for job in jobs], ["chonk-lc-16k-v0.2-sft-high", THINK])
        for job in jobs:
            self.assertIn("--serve-only", job)
            self.assertNotIn("--eval", job)
        self.assertEqual(self._main("serve", SUITE, "--setup", THINK, "--serve-only", "--task", "aime25_think")[0], 1)
        self.assertEqual(self._main("serve", SUITE, "--setup", THINK, "--serve-only", "--served-name", "x")[0], 1)

    def test_a_failed_serve_only_submission_names_the_servers_already_submitted(self):
        done = [subprocess.CompletedProcess([], 0, stdout="41\n"), subprocess.CompletedProcess([], 1, stdout="")]
        with mock.patch("subprocess.run", side_effect=done):
            code, _, err = self._main("serve", SUITE, "--setup", "chonk-lc-16k-v0.2-sft-high", "--setup", THINK, "--serve-only", "--submit")
        self.assertEqual(code, 1)
        self.assertIn("--server chonk-lc-16k-v0.2-sft-high=41", err)

    def test_serve_only_ends_with_an_evaluate_command_for_its_servers(self):
        done = [subprocess.CompletedProcess([], 0, stdout="41\n"), subprocess.CompletedProcess([], 0, stdout="42\n")]
        with mock.patch("subprocess.run", side_effect=done):
            code, out, err = self._main("serve", SUITE, "--setup", "chonk-lc-16k-v0.2-sft-high", "--setup", THINK, "--serve-only",
                                        "--partition", "highprio", "--qos", "highprio2", "--submit")
        self.assertEqual(code, 0, err)
        line = out.splitlines()[-1].split("Evaluate them with: ")[1]
        words = shlex.split(line)
        # as printed, with the helper's and the judges' endpoints filled in, it makes the eval job
        words[words.index("$HELPER_URL")] = "http://h:8080/v1"
        words[words.index("$JUDGE_URL")] = JUDGE_SERVER
        words[words.index("$BROWSECOMP_JUDGE_URL")] = BROWSECOMP_JUDGE_SERVER
        words[words.index("$SAFEGUARD_JUDGE_URL")] = SAFEGUARD_JUDGE_SERVER
        words[words.index("$ISE_JUDGE_URL")] = ISE_JUDGE_SERVER
        self.assertIn("--submit", words)
        code, out, err = self._main(*[word for word in words[words.index("evaluate"):] if word != "--submit"])
        self.assertEqual(code, 0, err)
        argv = shlex.split(out)
        self.assertEqual((argv[argv.index("--partition") + 1], argv[argv.index("--qos") + 1]), ("highprio", "highprio2"))
        self.assertEqual({argv[i + 1] for i, word in enumerate(argv) if word == "--eval"}, {"41", "42"})

    def test_evaluate_can_run_the_harbor_rows_for_one_server_at_a_time(self):
        rows = sum(b["framework"] == "harbor" for b in suites.load(AGENTIC_SUITE)["benchmarks"])
        setup = next(iter(suites.load(AGENTIC_SUITE)["setups"]))
        for extra, flag in (((), "--serial-eval"), (("--one-harbor-model-at-a-time",), "--exclusive-eval")):
            code, out, err = self._main("evaluate", AGENTIC_SUITE, "--server", f"{setup}=11", "--framework", "harbor", *extra)
            self.assertEqual(code, 0, err)
            argv = shlex.split(out)
            self.assertEqual([word for word in argv if word in ("--eval", "--serial-eval", "--exclusive-eval")], [flag] * rows)

    def test_evaluate_makes_one_job_with_every_row_for_every_server(self):
        code, out, err = self._main("evaluate", SUITE, "--server", "chonk-lc-16k-v0.2-sft-high=11", "--server", f"{THINK}=22",
                                    "--framework", "inspect", "--cancel-servers", "--judge-url", JUDGE_SERVER,
                                    "--browsecomp-judge-url", BROWSECOMP_JUDGE_SERVER,
                                    "--safeguard-judge-url", SAFEGUARD_JUDGE_SERVER,
                                    "--ise-judge-url", ISE_JUDGE_SERVER)
        self.assertEqual(code, 0, err)
        argv = shlex.split(out)
        self.assertEqual(argv[1:3], ["-m", "scripts.direct_serving.eval_job"])
        self.assertIn("--cancel-servers", argv)
        rows = {job: [argv[i + 2] for i, word in enumerate(argv) if word == "--eval" and argv[i + 1] == job] for job in ("11", "22")}
        self.assertEqual(len(rows["11"]), len(rows["22"]))
        self.assertTrue(rows["11"])
        self.assertTrue(all("--model chonk-lc-16k-v0.2-sft-high " in row for row in rows["11"]))
        self.assertTrue(all(f"--model {THINK} " in row for row in rows["22"]))
        self.assertEqual(self._main("evaluate", SUITE, "--server", "chonk-lc-16k-v0.2-sft-high=abc")[0], 1)

    def test_serve_only_launches_the_suites_helper_models(self):
        code, out, err = self._main("serve", SUITE, "--setup", "judge", "--setup", "helper", "--setup", "browsecomp_judge",
                                    "--setup", "safeguard_judge", "--setup", "ise_judge", "--serve-only")
        self.assertEqual(code, 0, err)
        jobs = [shlex.split(line) for line in out.splitlines()]
        self.assertEqual([job[job.index("--served-model-name") + 1] for job in jobs],
                         ["google/gemma-4-31B-it", "openai/gpt-oss-120b", "qwen3-32b",
                          "openai/gpt-oss-safeguard-120b", "Qwen/Qwen3.6-35B-A3B"])
        self.assertEqual(suites.launch_for(suites.load(SUITE), "judge")["time"], "12:00:00")
        code, _, err = self._main("serve", SUITE, "--setup", "judge")  # no rows to run
        self.assertEqual(code, 1)
        self.assertIn("--serve-only", err)

    def test_a_helper_is_one_a_url_flag_names(self):
        suite = suites.load(SUITE)
        suite["helpers"]["grader"] = suite["helpers"]["judge"]
        with self.assertRaisesRegex(ValueError, "grader"):
            suites.validate(suite)

    def test_helper_servers_are_not_evaluated(self):
        done = [subprocess.CompletedProcess([], 0, stdout="41\n"), subprocess.CompletedProcess([], 0, stdout="42\n")]
        with mock.patch("subprocess.run", side_effect=done):
            code, out, err = self._main("serve", SUITE, "--setup", "chonk-lc-16k-v0.2-sft-high", "--setup", "judge",
                                        "--serve-only", "--submit")
        self.assertEqual(code, 0, err)
        self.assertIn("submitted judge as job 42", out)
        line = out.splitlines()[-1]
        self.assertIn("--server chonk-lc-16k-v0.2-sft-high=41", line)
        self.assertNotIn("judge=42", line)

    def test_serve_refuses_what_cannot_run(self):
        self.assertEqual(self._serve("--task", "nonsense")[0], 1)  # no row left
        self.assertEqual(self._serve("--framework", "nonsense")[0], 1)
        self.assertEqual(self._serve("--parallel", "0")[0], 1)
        code, _, err = self._serve("--framework", "tau2")  # its simulated user needs --helper-url
        self.assertEqual(code, 1)
        self.assertIn("helper", err)

    def test_every_row_gets_its_setups_model_id_and_no_export_follows_the_rows(self):
        model_id = suites.setup(suites.load(SUITE), THINK)["model_id"]
        args = ["--task", "aime25_think", "--artifacts-dir", "/store/art"]
        code, out, err = self._main("serve", SUITE, "--setup", THINK, *args)
        self.assertEqual(code, 0, err)
        job = shlex.split(out.splitlines()[-1])
        self.assertNotIn("--after", job)
        self.assertIn(f"--model-id {model_id}", job[job.index("--eval") + 1])
        _, out, err = self._main("evaluate", SUITE, "--server", f"{THINK}=41", *args)
        job = shlex.split(out.splitlines()[-1])
        self.assertNotIn("--after", job, err)
        self.assertIn(f"--model-id {model_id}", job[job.index("--eval") + 2])
        with mock.patch("scripts.common.suites.runners.flags_for", return_value=[]):
            code, out, err = self._main("run", SUITE, "--model", f"{THINK}=m", "--helper-url", JUDGE_BASE,
                                        "--judge-url", JUDGE_SERVER, "--browsecomp-judge-url", BROWSECOMP_JUDGE_SERVER,
                                        "--safeguard-judge-url", SAFEGUARD_JUDGE_SERVER,
                                        "--ise-judge-url", ISE_JUDGE_SERVER)
        self.assertEqual(code, 0, err)
        rows = [shlex.split(line) for line in out.splitlines()]
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(row[row.index("--model-id") + 1], model_id)

    def test_model_bound_setups_have_a_model_id(self):
        for name in suites.suite_names():
            suite = suites.load(name)
            for setup_name, chosen in suite["setups"].items():
                if "launch" in chosen or "model_id" in chosen:
                    self.assertIn("/", chosen.get("model_id", ""), f"{name}: {setup_name}")

    def test_lean_rows_report_gym_compat_pass_at_32(self):
        suite = suites.load(SUITE)
        by_task = {b["task"]: b for b in suite["benchmarks"]}
        for task in ("minif2f_lean4_test", "minif2f_lean4_valid"):
            self.assertEqual(by_task[task]["metric"], {"label": "pass@32 gym_compat", "key": "pass_at_32_gym_compat,all_samples"}, task)

    def test_serve_submit_adds_submit_to_the_job(self):
        from scripts.common.suites.serve import job_argv
        self.assertEqual(job_argv(SUITE, "s", "m", ["echo hi"], submit=True)[-1], "--submit")
        self.assertNotIn("--submit", job_argv(SUITE, "s", "m", ["echo hi"]))

    def test_japanese_evals_suite_is_standalone_and_repeats_4(self):
        self.assertIn(JAPANESE_SUITE, suites.suite_names())
        suite = suites.load(JAPANESE_SUITE)
        self.assertEqual(suite["setups"], suites.load(SUITE)["setups"])
        self.assertEqual(suite["groups"], ["Japanese"])
        expected = {
            "llmjp_jamcqa": "exact_match_mean_repeats,first_line",
            "llmjp_jmmlu": "exact_match_mean_repeats,first_line",
            "llmjp_jemhopqa": "char_f1_mean_repeats,none",
            "llmjp_jgpqa_diamond": "exact_match_mean_repeats,first_line",
        }
        self.assertEqual([b["task"] for b in suite["benchmarks"]], list(expected))
        sft_tasks = {b["task"] for b in suites.load(SUITE)["benchmarks"]}
        for bench in suite["benchmarks"]:
            self.assertNotIn(bench["task"], sft_tasks)
            self.assertEqual(bench["framework"], "lm_eval")
            self.assertEqual(bench["repeats"], {"n": 4, "via": "flag"})
            self.assertEqual(bench["metric"]["key"], expected[bench["task"]])
            flags = suites.flags_for(suite, THINK, bench["task"])
            self.assertEqual(flags[-8:], ["--temperature", "1.0", "--top-p", "none", "--top-k", "none", "--repeats", "4"])
        code, out, err = self._main("run", JAPANESE_SUITE, "--model", f"{THINK}=m")
        self.assertEqual(code, 0, err)
        self.assertIn("4 launches: 1 model x 4 benchmarks", err)
        self.assertEqual(len(out.splitlines()), 4)

    def test_aaii_v5_suite_covers_public_benchmarks_and_substitutes_judge_url_in_flags_and_env(self):
        self.assertIn("aaii/v5", suites.suite_names())
        suite = suites.load("aaii/v5")
        tasks = [b["task"] for b in suite["benchmarks"]]
        self.assertEqual(
            tasks,
            [
                "terminal_bench_4",
                "terminal_bench_science",
                "all",
                "scicode",
                "scripts/inspect_ai/tasks/aa_omniscience.py",
                "scripts/inspect_ai/tasks/hle_diamond.py",
                "scripts/inspect_ai/tasks/aa_critpt.py",
                "scripts/inspect_ai/tasks/gdp_pdf.py",
                "gdpval_aa_v2",
            ],
        )
        self.assertIn("Deviations from official AAII v5.0", suite["description"])
        self.assertIn("FrontierCode 2.0", suite["description"])
        # Missing --judge-url must be refused.
        with self.assertRaisesRegex(ValueError, "--judge-url"):
            suites.commands(suite, {"chonk-lc-131k-v0.4-iter_0018548-high": "chonk"})
        rows = suites.commands(
            suite,
            {"chonk-lc-131k-v0.4-iter_0018548-high": "chonk"},
            api_base_url="http://model:8000/v1",
            judge_url=JUDGE_SERVER,
            limit=2,
            no_wandb=True,
        )
        self.assertEqual(len(rows), 9)
        by_label = {r["label"]: r["argv"] for r in rows}
        # Harbor row: terminal_bench_science
        tbs = by_label["Terminal-Bench-Science v0.1"]
        self.assertIn("scripts/harbor/run_harbor_eval.sbatch", tbs)
        self.assertEqual(tbs[tbs.index("--benchmark") + 1], "terminal_bench_science")
        self.assertEqual(tbs[tbs.index("--reasoning-effort") + 1], "high")
        # SciCode stand-in for FrontierCode 2.0: OpenSandbox, 1 epoch, no scientific background
        sc = by_label["SciCode (FrontierCode 2.0 stand-in)"]
        self.assertIn("scripts/inspect_ai/run_inspect_eval.sbatch", sc)
        self.assertEqual(sc[sc.index("--task") + 1], "scicode")
        self.assertEqual(sc[sc.index("--sandbox") + 1], "opensandbox")
        self.assertIn("provide_scientific_background=false", sc)
        self.assertNotIn("--epochs", sc)
        # Inspect judged rows get JUDGE_BASE_URL from --judge-url
        omni = by_label["AA-Omniscience v1.1"]
        self.assertIn(f"JUDGE_BASE_URL={JUDGE_SERVER}", omni)
        self.assertEqual(omni[omni.index("--epochs") + 1], "3")
        hle = by_label["HLE-Diamond (text-only)"]
        self.assertIn(f"JUDGE_BASE_URL={JUDGE_SERVER}", hle)
        self.assertIn("include_multi_modal=false", hle)
        gdp_pdf = by_label["GDP.pdf (text-only)"]
        self.assertIn(f"JUDGE_BASE_URL={JUDGE_SERVER}", gdp_pdf)
        self.assertIn("text_only=true", gdp_pdf)
        self.assertEqual(gdp_pdf[gdp_pdf.index("--epochs") + 1], "5")
        # GDPval row uses run_gdpval.sbatch with no task flag, substitutes {judge_url} in flags, and passes wandb flags
        gdp = by_label["GDPval-AA v2 (AA-Briefcase stand-in)"]
        self.assertIn("scripts/custom/run_gdpval.sbatch", gdp)
        self.assertNotIn("gdpval_aa_v2", [x for x in gdp if not x.endswith("/gdpval/gdpval_aa_v2")])
        self.assertEqual(gdp[gdp.index("--judge-base-url") + 1], JUDGE_SERVER)
        self.assertEqual(gdp[gdp.index("--judge-model") + 1], "google/gemma-4-31B-it")
        self.assertEqual(gdp[gdp.index("--reasoning-effort") + 1], "high")
        self.assertIn("--no-wandb", gdp)
        self.assertNotIn("--wandb-project", gdp)
        rows_wandb = suites.commands(
            suite,
            {"chonk-lc-131k-v0.4-iter_0018548-high": "chonk"},
            api_base_url="http://model:8000/v1",
            judge_url=JUDGE_SERVER,
            no_wandb=False,
        )
        gdp_wandb = {r["label"]: r["argv"] for r in rows_wandb}["GDPval-AA v2 (AA-Briefcase stand-in)"]
        self.assertEqual(gdp_wandb[gdp_wandb.index("--wandb-project") + 1], "aaii-v5")
        # CLI `serve --serve-only` emits --judge-url "$JUDGE_URL" even when {judge_url} appears only in flags.
        from scripts.common.suites.cli import _evaluate_line
        gdp_only = {**suite, "benchmarks": [suite["benchmarks"][-1]]}
        args = type("A", (), {"suite": "aaii/v5", "setup": ["chonk-lc-131k-v0.4-iter_0018548-high"],
                              "partition": None, "qos": None, "artifacts_dir": None})()
        eval_line = _evaluate_line(gdp_only, args, ["--server chonk-lc-131k-v0.4-iter_0018548-high=123"])
        self.assertIn('--judge-url "$JUDGE_URL"', eval_line)


if __name__ == "__main__":
    unittest.main()
