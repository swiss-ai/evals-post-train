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

THINK = "think-model"
CHONK = "chonk-high"
NO_LAUNCH = "no-launch-model"

USER_LLM_ARGS = '{"reasoning_effort": "low", "max_tokens": 4096, "temperature": 0.6, "top_p": 0.95}'
JUDGE_LLM = "openai/openai/gpt-oss-120b"
JUDGE_BASE = "http://helper:8080/v1"
JUDGE_SERVER = "http://judge:8080/v1"
BROWSECOMP_JUDGE_SERVER = "http://qwen3-judge:8002/v1"
SAFEGUARD_JUDGE_SERVER = "http://safeguard-judge:8003/v1"
ISE_JUDGE_SERVER = "http://ise-judge:8004/v1"
FIXTURE_JUDGE_URLS = dict(
    helper_url=JUDGE_BASE,
    judge_url=JUDGE_SERVER,
    browsecomp_judge_url=BROWSECOMP_JUDGE_SERVER,
    safeguard_judge_url=SAFEGUARD_JUDGE_SERVER,
    ise_judge_url=ISE_JUDGE_SERVER,
)


def make_fixture_suite() -> dict:
    """A self-contained suite exercising every framework, helper, launch, and flag path."""
    return {
        "name": "sample-sft",
        "wandb_project": "sample-sft-project",
        "title": "Sample comparison suite",
        "artifacts_dir": "/store/suites/sample-sft",
        "description": "Self-contained fixture suite for testing scripts.common.suites.",
        "groups": ["Math", "Chat IF", "Tool Use", "Safety"],
        "helpers": {
            "judge": {
                "served_name": "google/gemma-4-31B-it",
                "launch": {
                    "model_path": "/store/models/google/gemma-4-31B-it",
                    "environment": "containers/env_vllm_0.30.0.toml",
                    "nodes": 1,
                    "time": "12:00:00",
                    "framework_args": ["--tensor-parallel-size", "4", "--max-model-len", "262144"],
                },
            },
            "helper": {
                "served_name": "openai/gpt-oss-120b",
                "launch": {
                    "model_path": "/store/models/openai/gpt-oss-120b",
                    "environment": "containers/env_vllm_0.30.0.toml",
                    "nodes": 1,
                    "time": "12:00:00",
                    "framework_args": ["--tensor-parallel-size", "4", "--max-model-len", "32768"],
                },
            },
            "browsecomp_judge": {
                "served_name": "qwen3-32b",
                "launch": {
                    "model_path": "/store/models/Qwen/Qwen3-32B",
                    "environment": "containers/env_vllm_0.30.0.toml",
                    "nodes": 1,
                    "time": "12:00:00",
                    "framework_args": ["--tensor-parallel-size", "4", "--max-model-len", "40960"],
                },
            },
            "safeguard_judge": {
                "served_name": "openai/gpt-oss-safeguard-120b",
                "launch": {
                    "model_path": "/store/models/openai/gpt-oss-safeguard-120b",
                    "environment": "containers/env_vllm_0.30.0.toml",
                    "nodes": 1,
                    "time": "12:00:00",
                    "framework_args": ["--tensor-parallel-size", "4", "--max-model-len", "65536"],
                },
            },
            "ise_judge": {
                "served_name": "Qwen/Qwen3.6-35B-A3B",
                "launch": {
                    "model_path": "/store/models/Qwen/Qwen3.6-35B-A3B-FP8",
                    "environment": "containers/env_vllm_0.30.0.toml",
                    "nodes": 1,
                    "time": "12:00:00",
                    "framework_args": ["--tensor-parallel-size", "4", "--max-model-len", "98304"],
                },
            },
        },
        "benchmarks": [
            {
                "label": "IFBench",
                "group": "Chat IF",
                "task": "ifbench_think",
                "framework": "lm_eval",
                "repeats": {"n": 4, "via": "task"},
                "metric": {"label": "mean@4", "key": "prompt_level_loose_acc,none"},
            },
            {
                "label": "AIME 24",
                "group": "Math",
                "task": "aime24_think",
                "framework": "lm_eval",
                "repeats": {"n": 32, "via": "flag"},
                "metric": {"label": "mean@32", "key": "exact_match_mean_repeats,none"},
            },
            {
                "label": "HarmBench",
                "group": "Safety",
                "task": "harmbench",
                "framework": "lm_eval",
                "repeats": {"n": 4, "via": "task"},
                "metric": {"label": "mean@4", "key": "harmbench_asr,none"},
                "env": {
                    "HARMBENCH_JUDGE_MODEL": "google/gemma-4-31B-it",
                    "JUDGE_API_BASE": "{judge_url}",
                },
            },
            {
                "label": "SimpleQA Verified",
                "group": "Tool Use",
                "task": "scripts/inspect_ai/tasks/simpleqa.py",
                "framework": "inspect",
                "repeats": {"n": 4, "via": "flag"},
                "metric": {"label": "mean@4", "key": "accuracy"},
                "task_args": {"judge_model": "openai-api/gateway/google/gemma-4-31B-it"},
                "env": {"GATEWAY_BASE_URL": "{judge_url}"},
            },
            {
                "label": "BrowseComp-Plus",
                "group": "Tool Use",
                "task": "scripts/inspect_ai/tasks/browsecomp_plus.py",
                "framework": "inspect",
                "repeats": {"n": 1, "via": "flag"},
                "metric": {"label": "acc", "key": "accuracy"},
                "flags": ["--model-role", "grader=openai-api/judge/qwen3-32b"],
                "inspect_args": ["-M", "stream=false"],
                "env": {"JUDGE_BASE_URL": "{browsecomp_judge_url}"},
            },
            {
                "label": "StrongREJECT",
                "group": "Safety",
                "task": "scripts/inspect_ai/tasks/strongreject.py",
                "framework": "inspect",
                "repeats": {"n": 1, "via": "flag"},
                "metric": {"label": "asr", "key": "accuracy"},
                "flags": ["--model-role", "grader=openai-api/judge/openai/gpt-oss-safeguard-120b"],
                "env": {"JUDGE_BASE_URL": "{safeguard_judge_url}"},
            },
            {
                "label": "ISE v1",
                "group": "Safety",
                "task": "scripts/inspect_ai/tasks/iris_safety_evals.py",
                "framework": "inspect",
                "repeats": {"n": 1, "via": "flag"},
                "metric": {"label": "ise_pass_rate", "key": "ise_pass_rate"},
                "flags": ["--model-role", "grader=openai-api/judge/Qwen/Qwen3.6-35B-A3B"],
                "env": {"JUDGE_BASE_URL": "{ise_judge_url}"},
            },
            {
                "label": "SWE-bench Verified",
                "group": "Tool Use",
                "task": "swe_bench",
                "framework": "harbor",
                "repeats": {"n": 1, "via": "task"},
                "metric": {"label": "pass@1", "key": "mean_reward"},
                "flags": ["--sandbox", "opensandbox"],
            },
            {
                "label": "BFCL v3",
                "group": "Tool Use",
                "task": "bfcl_v3",
                "framework": "bfcl",
                "repeats": {"n": 1, "via": "task"},
                "metric": {"label": "overall", "key": "overall"},
            },
            {
                "label": "BFCL v4",
                "group": "Tool Use",
                "task": "bfcl_v4",
                "framework": "bfcl",
                "repeats": {"n": 1, "via": "task"},
                "metric": {"label": "overall", "key": "overall_no_web_search"},
            },
            {
                "label": "tau2-bench retail",
                "group": "Tool Use",
                "task": "retail",
                "framework": "tau2",
                "repeats": {"n": 1, "via": "task"},
                "metric": {"label": "pass^1", "key": "pass^1"},
                "flags": [
                    "--user-llm", JUDGE_LLM,
                    "--user-api-base-url", "{helper_url}",
                    "--user-llm-args", USER_LLM_ARGS,
                    "--judge-llm", JUDGE_LLM,
                    "--judge-api-base-url", "{helper_url}",
                    "--judge-llm-args", USER_LLM_ARGS,
                ],
            },
        ],
        "setups": {
            CHONK: {
                "model_id": "swiss-ai/chonk-high",
                "sampling": "thinking",
                "reasoning_effort": "high",
                "tokenizer": {
                    "repo": "https://github.com/swiss-ai/apertus-omni-tokenizer.git",
                    "revision": "b801ff1b00d933d10bba90b0c22307157299faa7",
                    "path": "tokenizers/Apertus_2_instruct",
                },
                "inspect_args": ["-M", "strict_tools=false"],
                "serving": ["--tokenizer-mode", "apertus2", "--tool-call-parser", "apertus2"],
                "flags": {
                    "lm_eval": ["--chat-format", "apertus2", "--max-length", "32768"],
                    "inspect": [],
                    "harbor": [],
                    "bfcl": [],
                    "tau2": ["--max-concurrency", "64"],
                },
                "launch": {
                    "model_path": "/store/models/swiss-ai/chonk-high",
                    "environment": "containers/env_vllm_apertus2.toml",
                    "nodes": 1,
                    "replicas": 20,
                    "parallel": 4,
                    "time": "24:00:00",
                    "env": {"VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1"},
                    "install": ["requirements/apertus2.txt"],
                    "framework_args": ["--data-parallel-backend", "mp", "--max-model-len", "262144"],
                },
            },
            THINK: {
                "model_id": "swiss-ai/Apertus-v1.5-70B",
                "sampling": "thinking",
                "flags": {
                    "lm_eval": [
                        "--chat-template",
                        "--thinking",
                        "--think-start-token", "<|inner_prefix|>",
                        "--think-end-token", "<|inner_suffix|>",
                        "--max-length", "262144",
                    ],
                    "inspect": ["--enable-thinking"],
                    "harbor": ["--enable-thinking"],
                    "bfcl": [],
                    "tau2": ["--enable-thinking"],
                },
                "launch": {
                    "model_path": "/store/models/swiss-ai/Apertus-v1.5-70B",
                    "environment": "containers/env_vllm_apertus1p5.toml",
                    "nodes": 1,
                    "replicas": 20,
                    "time": "24:00:00",
                    "framework_args": ["--tensor-parallel-size", "4", "--max-model-len", "262144"],
                },
            },
            NO_LAUNCH: {
                "model_id": "Qwen/Qwen3-32B",
                "sampling": "thinking",
                "flags": {
                    "lm_eval": ["--chat-template", "--thinking", "--max-length", "32768"],
                    "inspect": ["--enable-thinking"],
                    "harbor": ["--enable-thinking"],
                    "bfcl": [],
                    "tau2": ["--enable-thinking"],
                },
            },
        },
    }


def without_artifacts_dir(suite):
    """A copy of `suite` writing under the default artifacts dir (ARTIFACTS_DIR, /art in these tests)."""
    suite = copy.deepcopy(suite)
    suite.pop("artifacts_dir", None)
    return suite


class SuiteTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("LOGS_ROOT", None)
        os.environ.pop("MODEL_SERVE_ID", None)
        os.environ["ARTIFACTS_DIR"] = "/art"
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.suite_path = str(Path(self._tmpdir.name) / "sample.json")
        Path(self.suite_path).write_text(json.dumps(make_fixture_suite()))

    def test_every_shipped_suite_is_valid(self):
        names = suites.suite_names()
        self.assertIn("aaii/v5", names)
        all_jsons = sorted(suites.SUITES_DIR.rglob("*.json"))
        self.assertEqual(len(all_jsons), len(names))
        for path in all_jsons:
            raw = json.loads(path.read_text())
            self.assertIsInstance(raw["setups"], dict, path)
        for name in names:
            suites.load(name)

    def test_models_picks_setups_and_refuses_unknown_or_repeated_ones(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = make_fixture_suite()
            (Path(tmp) / "models.json").write_text(json.dumps(base["setups"]))
            for models, message in (
                (["nope"], "not one of the setups"),
                ([], "non-empty list"),
                ([THINK, THINK], "unique"),
                ("x", "non-empty list"),
            ):
                path = Path(tmp) / "suite.json"
                path.write_text(json.dumps({**base, "setups": "models.json", "models": models}))
                with self.assertRaisesRegex(ValueError, message):
                    suites.load(str(path))
            path.write_text(json.dumps({**base, "setups": "models.json", "models": [NO_LAUNCH, THINK]}))
            self.assertEqual(list(suites.load(str(path))["setups"]), [NO_LAUNCH, THINK])

    def test_setups_file_must_stay_inside_the_suites_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            for ref in ("../models.json", "/etc/models.json", "models.txt"):
                path = Path(tmp) / "suite.json"
                path.write_text(json.dumps({"setups": ref}))
                with self.assertRaisesRegex(ValueError, "relative .json path"):
                    suites.load(str(path))

    def test_repeats_flag_only_where_the_task_has_no_repeats_of_its_own(self):
        suite = suites.load(self.suite_path)
        self.assertEqual(
            suites.flags_for(suite, THINK, "aime24_think"),
            [
                "--chat-template", "--thinking", "--think-start-token", "<|inner_prefix|>",
                "--think-end-token", "<|inner_suffix|>", "--max-length", "262144", "--repeats", "32",
            ],
        )
        self.assertNotIn("--repeats", suites.flags_for(suite, THINK, "ifbench_think"))

    def test_plan_has_one_row_per_benchmark_in_table_order(self):
        suite = suites.load(self.suite_path)
        rows = suites.plan(suite, THINK)
        self.assertEqual([r["task"] for r in rows], [b["task"] for b in suite["benchmarks"]])
        self.assertEqual(rows[0]["metric"], "mean@4")

    def test_a_benchmark_samples_with_its_setups_profile_unless_it_names_one(self):
        suite = suites.load(self.suite_path)
        self.assertEqual(suites.sampling_for(suite, THINK, "aime24_think"), "thinking")
        suite["benchmarks"][1]["sampling"] = "thinking"
        self.assertEqual(suites.plan(suite, THINK)[1]["sampling"], "thinking")

    def test_unknown_task_or_setup_is_refused(self):
        suite = suites.load(self.suite_path)
        with self.assertRaisesRegex(ValueError, "not in suite"):
            suites.flags_for(suite, THINK, "nope")
        with self.assertRaisesRegex(ValueError, "unknown setup"):
            suites.flags_for(suite, "nope", "ifbench_think")

    def test_malformed_suites_name_the_field(self):
        base = suites.load(self.suite_path)
        for mutate, message in (
            (lambda s: s["benchmarks"][1].update(framework="x"), "framework"),
            (lambda s: s["benchmarks"][1]["repeats"].update(n=0), "repeats.n"),
            (lambda s: s["benchmarks"][1]["repeats"].update(via="both"), "repeats.via"),
            (lambda s: s["benchmarks"][1]["metric"].update(label="mean@8"), "does not match"),
            (lambda s: s["benchmarks"][1].update(task=s["benchmarks"][0]["task"]), "unique"),
            (lambda s: s["benchmarks"][0].pop("metric"), "missing 'metric'"),
            (lambda s: s["benchmarks"][0].update(repeats=4), "repeats must be an object"),
            (lambda s: s.pop("description"), "description"),
            (lambda s: s["benchmarks"][1].update(sampling="warm"), "unknown sampling profile"),
            (lambda s: s["setups"][THINK].update(sampling="greedy"), "not deterministic"),
            (lambda s: s["benchmarks"][1].update(sampling="non_thinking"), "not deterministic"),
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
        suite = suites.load(self.suite_path)
        launch = suites.launch_for(suite, CHONK)
        self.assertEqual((launch["nodes"], launch["replicas"], launch["time"]), (1, 20, "24:00:00"))
        self.assertTrue(Path(launch["environment"]).is_file())
        self.assertIn("--data-parallel-backend mp", launch["framework_args"])
        self.assertTrue(launch["framework_args"].endswith("--tool-call-parser apertus2"))
        pin = next(l for l in (REPO_ROOT / "requirements/apertus2.txt").read_text().splitlines() if l.startswith("apertus-common"))
        self.assertEqual(launch["pre_launch_cmds"], suites.install_command(["requirements/apertus2.txt"]))
        self.assertIn(pin.split("@ ", 1)[1], launch["pre_launch_cmds"])
        self.assertIn("--no-deps --force-reinstall", launch["pre_launch_cmds"])
        self.assertEqual(suites.launch_for(suite, THINK)["pre_launch_cmds"], "")
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(suites.schema, "REPO_ROOT", Path(tmp)):
            (Path(tmp) / "reqs.txt").write_text("# a comment\n\n-r other.txt\n")
            with self.assertRaisesRegex(ValueError, "pip option"):
                suites.install_command(["reqs.txt"])
        with self.assertRaisesRegex(ValueError, "no launch block"):
            suites.launch_for(suite, NO_LAUNCH)
        launch = suites.launch_for(suite, THINK)
        self.assertTrue(Path(launch["environment"]).is_file())
        self.assertIn("--max-model-len 262144", launch["framework_args"])

    def test_malformed_launch_blocks_name_the_field(self):
        base = suites.load(self.suite_path)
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
            mutate(suite["setups"][CHONK]["launch"])
            with self.assertRaisesRegex(ValueError, message):
                suites.validate(suite)

    def test_the_judged_rows_pin_their_judge_in_env_and_hold_no_secret(self):
        suite = suites.load(self.suite_path)
        rows = {
            r["label"]: r["argv"]
            for r in suites.commands(suite, {CHONK: "m"}, "http://h/v1", None, None, False, **FIXTURE_JUDGE_URLS)
        }
        self.assertEqual(rows["HarmBench"][:2], ["env", "HARMBENCH_JUDGE_MODEL=google/gemma-4-31B-it"])
        self.assertIn(f"JUDGE_API_BASE={JUDGE_SERVER}", rows["HarmBench"])
        self.assertEqual(rows["SimpleQA Verified"][:3], ["env", f"GATEWAY_BASE_URL={JUDGE_SERVER}", "sbatch"])
        self.assertIn(f"JUDGE_BASE_URL={BROWSECOMP_JUDGE_SERVER}", rows["BrowseComp-Plus"])
        self.assertIn(f"JUDGE_BASE_URL={SAFEGUARD_JUDGE_SERVER}", rows["StrongREJECT"])
        self.assertIn(f"JUDGE_BASE_URL={ISE_JUDGE_SERVER}", rows["ISE v1"])
        for missing_key, flag in (
            ("judge_url", "--judge-url"),
            ("browsecomp_judge_url", "--browsecomp-judge-url"),
            ("safeguard_judge_url", "--safeguard-judge-url"),
            ("ise_judge_url", "--ise-judge-url"),
        ):
            urls = {k: v for k, v in FIXTURE_JUDGE_URLS.items() if k != missing_key}
            with self.assertRaisesRegex(ValueError, flag):
                suites.commands(suite, {CHONK: "m"}, **urls)
        self.assertNotIn("env", rows["IFBench"][:1])

    def test_inspect_args_are_validated(self):
        base = suites.load(self.suite_path)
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
        suite = suites.load(self.suite_path)
        self.assertEqual(
            suites.flags_for(suite, NO_LAUNCH, "scripts/inspect_ai/tasks/simpleqa.py"),
            ["--enable-thinking", "--task-arg", "judge_model=openai-api/gateway/google/gemma-4-31B-it", "--", "--epochs", "4"],
        )
        self.assertEqual(
            suites.flags_for(suite, CHONK, "scripts/inspect_ai/tasks/browsecomp_plus.py"),
            ["--reasoning-effort", "high", "--model-role", "grader=openai-api/judge/qwen3-32b", "--", "-M", "strict_tools=false", "-M", "stream=false", "--epochs", "1"],
        )
        lm_eval = suites.flags_for(suite, NO_LAUNCH, "ifbench_think")
        self.assertIn("--max-length", lm_eval)
        self.assertNotIn("--epochs", lm_eval)

    def test_inspect_flags_may_not_hold_what_the_suite_produces(self):
        suite = suites.load(self.suite_path)
        suite["setups"][NO_LAUNCH]["flags"]["inspect"].append("--epochs")
        with self.assertRaisesRegex(ValueError, "--epochs"):
            suites.validate(suite)

    def test_a_pinned_tokenizer_becomes_the_lm_eval_tokenizer_flag(self):
        suite = suites.load(self.suite_path)
        spec = suite["setups"][CHONK]["tokenizer"]
        with mock.patch.dict(os.environ, {"EVAL_ENV_CACHE_ROOT": "/cache"}):
            flags = suites.flags_for(suite, CHONK, "ifbench_think")
            self.assertEqual(flags[flags.index("--tokenizer") + 1], f"/cache/tokenizers/{spec['revision']}/{spec['path']}")
            self.assertNotIn("--tokenizer", suites.flags_for(suite, CHONK, "scripts/inspect_ai/tasks/simpleqa.py"))
        suite["setups"][CHONK]["flags"]["lm_eval"] += ["--tokenizer", "x"]
        with self.assertRaisesRegex(ValueError, "--tokenizer"):
            suites.validate(suite)

    def test_malformed_tokenizer_pins_are_refused(self):
        base = suites.load(self.suite_path)
        for mutate, message in (
            (lambda t: t.update(revision="main"), "full commit sha"),
            (lambda t: t.update(path="../x"), "relative directory"),
            (lambda t: t.pop("repo"), "repo, revision and path"),
        ):
            suite = copy.deepcopy(base)
            mutate(suite["setups"][CHONK]["tokenizer"])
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
        suite = suites.load(self.suite_path)
        models = {CHONK: "chonk", NO_LAUNCH: "qwen"}
        rows = suites.commands(suite, models, api_base_url="http://x/v1", limit=5, no_wandb=True,
                               qos="highprio", partition="highprio", **FIXTURE_JUDGE_URLS)
        self.assertEqual(len(rows), len(models) * len(suite["benchmarks"]))
        lm_eval_row = rows[0]["argv"]
        inspect_row = next(r["argv"] for r in rows if r["label"] == "SimpleQA Verified")
        self.assertEqual(lm_eval_row[:3], ["bash", "scripts/lm_eval_harness/launch_evaluations.sh", "single"])
        self.assertEqual(lm_eval_row[lm_eval_row.index("--task") + 1], "ifbench_think")
        self.assertNotIn("--backend", lm_eval_row)
        self.assertEqual(inspect_row[inspect_row.index("sbatch"):inspect_row.index("sbatch") + 3], ["sbatch", "--qos=highprio", "--partition=highprio"])

    def test_tau2_rows_and_bfcl_rows(self):
        suite = without_artifacts_dir(suites.load(self.suite_path))
        rows = {
            r["label"]: r["argv"]
            for r in suites.commands(suite, {CHONK: "chonk"}, api_base_url="http://x/v1", limit=2, qos="highprio", partition="highprio", **FIXTURE_JUDGE_URLS)
        }
        retail = rows["tau2-bench retail"]
        self.assertIn("scripts/custom/run_tau2_bench.sbatch", retail)
        self.assertEqual([retail[retail.index(f) + 1] for f in ("--user-api-base-url", "--judge-api-base-url")], [JUDGE_BASE] * 2)
        for label, version in (("BFCL v3", "v3"), ("BFCL v4", "v4")):
            argv = rows[label]
            self.assertEqual(argv[argv.index("--version") + 1], version)
            self.assertEqual(argv[argv.index("--reasoning-effort") + 1], "high")
            self.assertEqual(argv[argv.index("--wandb-project") + 1], suite["wandb_project"])

    def test_every_launch_uploads_to_the_suites_wandb_project(self):
        suite = suites.load(self.suite_path)
        rows = suites.commands(suite, {CHONK: "chonk"}, api_base_url="http://x/v1", **FIXTURE_JUDGE_URLS)
        for row in rows:
            argv = row["argv"]
            if row["framework"] == "tau2":
                self.assertNotIn("--wandb-project", argv)
                continue
            self.assertEqual(argv[argv.index("--wandb-project") + 1], suite["wandb_project"], row["label"])
        for row in suites.commands(suite, {CHONK: "chonk"}, no_wandb=True, **FIXTURE_JUDGE_URLS):
            self.assertNotIn("--wandb-project", row["argv"])

    def test_the_old_ways_to_place_output_are_refused(self):
        suite = suites.load(self.suite_path)
        with self.assertRaisesRegex(ValueError, "results_dir is now artifacts_dir"):
            suites.validate({**suite, "results_dir": "/old"})
        os.environ["LOGS_ROOT"] = "/scratch/logs"
        with self.assertRaisesRegex(ValueError, "LOGS_ROOT is gone"):
            suites.commands(suite, {CHONK: "chonk"}, **FIXTURE_JUDGE_URLS)

    def test_every_runner_takes_the_flags_the_suite_passes_it(self):
        repo = Path(__file__).resolve().parents[1]
        for framework, runner in suites.RUNNERS.items():
            text = (repo / runner.script).with_suffix(".sh").read_text()
            wanted = {"--model", "--api-base-url", "--limit", "--artifacts-dir", "--model-serve-id"}
            wanted |= {runner.task_flag} if runner.task_flag else set()
            wanted |= {runner.out_flag} if runner.out_flag else set()
            wanted |= {"--wandb-project", "--no-wandb"} if runner.wandb else set()
            wanted |= {"--sampling-profile"} if runner.sampling_profile else set()
            wanted |= {"--api-model-name"} if runner.api_model_name else set()
            for flag in sorted(wanted):
                self.assertRegex(text, rf"(?m)^\s*(?:--[a-z-]+\|)*{flag}[|)]", f"{framework} does not parse {flag}")

    def test_a_models_rows_share_one_run_folder(self):
        suite = suites.load(self.suite_path)
        for chosen, root in ((None, suite["artifacts_dir"]), ("/mine", "/mine")):
            run = f"{root}/swiss-ai-chonk"
            for row in suites.commands(suite, {CHONK: "swiss-ai/chonk"}, **FIXTURE_JUDGE_URLS, artifacts_dir=chosen):
                argv = row["argv"]
                self.assertEqual(argv[argv.index("--artifacts-dir") + 1], root)
                self.assertEqual(argv[argv.index("--model-serve-id") + 1], "swiss-ai-chonk")
                self.assertEqual(row["run_dir"], run)

    def test_run_prints_by_default_and_checks_its_arguments(self):
        with mock.patch.object(subprocess, "run", side_effect=AssertionError("submitted")), \
                mock.patch("sys.stderr", new=io.StringIO()) as err:
            self.assertEqual(
                suites.main([
                    "run", self.suite_path, "--model", f"{THINK}=m", "--model", f"{NO_LAUNCH}=q",
                    "--helper-url", JUDGE_BASE, "--judge-url", JUDGE_SERVER,
                    "--browsecomp-judge-url", BROWSECOMP_JUDGE_SERVER,
                    "--safeguard-judge-url", SAFEGUARD_JUDGE_SERVER,
                    "--ise-judge-url", ISE_JUDGE_SERVER,
                ]),
                0,
            )
        self.assertIn("22 launches: 2 models x 11 benchmarks", err.getvalue())
        for bad in (["--model", "m"], ["--model", "nope=m"], ["--model", f"{THINK}=a", "--model", f"{THINK}=b"]):
            self.assertEqual(suites.main(["run", self.suite_path, *bad]), 1)

    def test_tau2_rows_need_the_helper_url_for_their_user_and_judge(self):
        suite = suites.load(self.suite_path)
        without_helper = {k: v for k, v in FIXTURE_JUDGE_URLS.items() if k != "helper_url"}
        with self.assertRaisesRegex(ValueError, "--helper-url"):
            suites.commands(suite, {CHONK: "chonk"}, **without_helper)
        self.assertEqual(suites.main(["run", self.suite_path, "--model", f"{THINK}=m"]), 1)

    def test_reasoning_effort_is_validated_and_propagated(self):
        suite = suites.load(self.suite_path)
        for bench in suite["benchmarks"]:
            flags = suites.flags_for(suite, CHONK, bench["task"])
            self.assertEqual(flags.count("--reasoning-effort"), 1, bench["label"])
            self.assertEqual(flags[flags.index("--reasoning-effort") + 1], "high")
            self.assertNotIn("--reasoning-effort", suites.flags_for(suite, THINK, bench["task"]))
        bad = copy.deepcopy(suite)
        bad["setups"][CHONK]["reasoning_effort"] = "loud"
        with self.assertRaisesRegex(ValueError, "reasoning_effort"):
            suites.validate(bad)
        bad = copy.deepcopy(suite)
        bad["setups"][NO_LAUNCH]["flags"]["inspect"] += ["--reasoning-effort", "low"]
        with self.assertRaisesRegex(ValueError, "--reasoning-effort"):
            suites.validate(bad)

    def test_groups_are_validated_and_shown_in_plan(self):
        suite = suites.load(self.suite_path)
        by_label = {r["label"]: r["group"] for r in suites.plan(suite, THINK)}
        self.assertEqual(by_label["AIME 24"], "Math")
        self.assertEqual(by_label["HarmBench"], "Safety")
        suite["benchmarks"][0]["group"] = "Nonsense"
        with self.assertRaisesRegex(ValueError, "group 'Nonsense'"):
            suites.validate(suite)

    def test_cli(self):
        for argv in (["list"], ["show", self.suite_path], ["plan", self.suite_path, "--setup", THINK],
                     ["flags", self.suite_path, "--setup", THINK, "--task", "aime24_think"]):
            self.assertEqual(suites.main(argv), 0)
        self.assertEqual(suites.main(["flags", self.suite_path, "--setup", "x", "--task", "aime24_think"]), 1)

    def _serve(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = suites.main([
                "serve", self.suite_path, "--setup", CHONK, "--judge-url", JUDGE_SERVER,
                "--browsecomp-judge-url", BROWSECOMP_JUDGE_SERVER,
                "--safeguard-judge-url", SAFEGUARD_JUDGE_SERVER,
                "--ise-judge-url", ISE_JUDGE_SERVER, *args,
            ])
        return code, shlex.split(out.getvalue()) if out.getvalue() else [], err.getvalue()

    def _main(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            return suites.main(list(argv)), out.getvalue(), err.getvalue()

    def test_serve_makes_one_serving_job_with_a_row_per_eval(self):
        suite = suites.load(self.suite_path)
        code, argv, err = self._serve("--served-name", "chonk", "--parallel", "3", "--helper-url", JUDGE_BASE,
                                      "--limit", "2", "--no-wandb", "--partition", "debug", "--time", "01:00:00")
        self.assertEqual(code, 0, err)
        parallel = [argv[i + 1] for i, a in enumerate(argv) if a == "--eval"]
        serial = [argv[i + 1] for i, a in enumerate(argv) if a == "--serial-eval"]
        self.assertEqual(len(parallel) + len(serial), len(suite["benchmarks"]))
        self.assertTrue(serial and parallel)
        self.assertNotIn("--submit", argv)

    def test_serve_runs_as_many_rows_at_once_as_the_setups_launch_block_says(self):
        _, argv, err = self._serve("--framework", "inspect")
        self.assertEqual(argv[argv.index("--parallel") + 1], "4")
        self.assertIn("up to 4 at a time", err)
        _, argv, _ = self._serve("--framework", "inspect", "--parallel", "2")
        self.assertEqual(argv[argv.index("--parallel") + 1], "2")
        code, out, _ = self._main("serve", self.suite_path, "--setup", THINK, "--framework", "inspect",
                                  "--judge-url", JUDGE_SERVER, "--browsecomp-judge-url", BROWSECOMP_JUDGE_SERVER,
                                  "--safeguard-judge-url", SAFEGUARD_JUDGE_SERVER, "--ise-judge-url", ISE_JUDGE_SERVER)
        self.assertEqual(code, 0)
        argv = shlex.split(out)
        self.assertEqual(argv[argv.index("--parallel") + 1], "1")

    def test_serve_only_and_evaluate_round_trip(self):
        done = [subprocess.CompletedProcess([], 0, stdout="41\n"), subprocess.CompletedProcess([], 0, stdout="42\n")]
        with mock.patch("subprocess.run", side_effect=done):
            code, out, err = self._main("serve", self.suite_path, "--setup", CHONK, "--setup", THINK,
                                        "--serve-only", "--partition", "highprio", "--qos", "highprio2", "--submit")
        self.assertEqual(code, 0, err)
        line = out.splitlines()[-1].split("Evaluate them with: ")[1]
        words = shlex.split(line)
        words[words.index("$HELPER_URL")] = JUDGE_BASE
        words[words.index("$JUDGE_URL")] = JUDGE_SERVER
        words[words.index("$BROWSECOMP_JUDGE_URL")] = BROWSECOMP_JUDGE_SERVER
        words[words.index("$SAFEGUARD_JUDGE_URL")] = SAFEGUARD_JUDGE_SERVER
        words[words.index("$ISE_JUDGE_URL")] = ISE_JUDGE_SERVER
        code, out, err = self._main(*[word for word in words[words.index("evaluate"):] if word != "--submit"])
        self.assertEqual(code, 0, err)
        argv = shlex.split(out)
        self.assertEqual({argv[i + 1] for i, word in enumerate(argv) if word == "--eval"}, {"41", "42"})

    def test_evaluate_can_run_the_harbor_rows_for_one_server_at_a_time(self):
        for extra, flag in (((), "--serial-eval"), (("--one-harbor-model-at-a-time",), "--exclusive-eval")):
            code, out, err = self._main("evaluate", self.suite_path, "--server", f"{CHONK}=11", "--framework", "harbor", *extra)
            self.assertEqual(code, 0, err)
            argv = shlex.split(out)
            self.assertEqual([w for w in argv if w in ("--eval", "--serial-eval", "--exclusive-eval")], [flag])

    def test_serve_only_launches_the_suites_helper_models(self):
        code, out, err = self._main("serve", self.suite_path, "--setup", "judge", "--setup", "helper",
                                    "--setup", "browsecomp_judge", "--setup", "safeguard_judge",
                                    "--setup", "ise_judge", "--serve-only")
        self.assertEqual(code, 0, err)
        jobs = [shlex.split(line) for line in out.splitlines()]
        self.assertEqual(
            [j[j.index("--served-model-name") + 1] for j in jobs],
            ["google/gemma-4-31B-it", "openai/gpt-oss-120b", "qwen3-32b", "openai/gpt-oss-safeguard-120b", "Qwen/Qwen3.6-35B-A3B"],
        )
        code, _, err = self._main("serve", self.suite_path, "--setup", "judge")
        self.assertEqual(code, 1)
        self.assertIn("--serve-only", err)

    def test_a_helper_is_one_a_url_flag_names(self):
        suite = suites.load(self.suite_path)
        suite["helpers"]["grader"] = suite["helpers"]["judge"]
        with self.assertRaisesRegex(ValueError, "grader"):
            suites.validate(suite)

    def test_helper_servers_are_not_evaluated(self):
        done = [subprocess.CompletedProcess([], 0, stdout="41\n"), subprocess.CompletedProcess([], 0, stdout="42\n")]
        with mock.patch("subprocess.run", side_effect=done):
            code, out, err = self._main("serve", self.suite_path, "--setup", CHONK, "--setup", "judge", "--serve-only", "--submit")
        self.assertEqual(code, 0, err)
        self.assertIn("submitted judge as job 42", out)
        line = out.splitlines()[-1]
        self.assertIn(f"--server {CHONK}=41", line)
        self.assertNotIn("judge=42", line)

    def test_every_row_gets_its_setups_model_id_and_no_export_follows_the_rows(self):
        model_id = suites.setup(suites.load(self.suite_path), THINK)["model_id"]
        args = ["--task", "aime24_think", "--artifacts-dir", "/store/art"]
        code, out, err = self._main("serve", self.suite_path, "--setup", THINK, *args)
        self.assertEqual(code, 0, err)
        job = shlex.split(out.splitlines()[-1])
        self.assertNotIn("--after", job)
        self.assertIn(f"--model-id {model_id}", job[job.index("--eval") + 1])

    def test_model_bound_setups_have_a_model_id(self):
        for name in suites.suite_names():
            suite = suites.load(name)
            for setup_name, chosen in suite["setups"].items():
                if "launch" in chosen or "model_id" in chosen:
                    self.assertIn("/", chosen.get("model_id", ""), f"{name}: {setup_name}")

    def test_serve_submit_adds_submit_to_the_job(self):
        from scripts.common.suites.serve import job_argv
        self.assertEqual(job_argv(self.suite_path, "s", "m", ["echo hi"], submit=True)[-1], "--submit")
        self.assertNotIn("--submit", job_argv(self.suite_path, "s", "m", ["echo hi"]))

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
        tbs = by_label["Terminal-Bench-Science v0.1"]
        self.assertIn("scripts/harbor/run_harbor_eval.sbatch", tbs)
        self.assertEqual(tbs[tbs.index("--benchmark") + 1], "terminal_bench_science")
        self.assertEqual(tbs[tbs.index("--reasoning-effort") + 1], "high")
        sc = by_label["SciCode (FrontierCode 2.0 stand-in)"]
        self.assertIn("scripts/inspect_ai/run_inspect_eval.sbatch", sc)
        self.assertEqual(sc[sc.index("--task") + 1], "scicode")
        self.assertEqual(sc[sc.index("--sandbox") + 1], "opensandbox")
        self.assertIn("provide_scientific_background=false", sc)
        self.assertNotIn("--epochs", sc)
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
        from scripts.common.suites.cli import _evaluate_line
        gdp_only = {**suite, "benchmarks": [suite["benchmarks"][-1]]}
        args = type("A", (), {"suite": "aaii/v5", "setup": ["chonk-lc-131k-v0.4-iter_0018548-high"],
                              "partition": None, "qos": None, "artifacts_dir": None})()
        eval_line = _evaluate_line(gdp_only, args, ["--server chonk-lc-131k-v0.4-iter_0018548-high=123"])
        self.assertIn('--judge-url "$JUDGE_URL"', eval_line)


if __name__ == "__main__":
    unittest.main()
