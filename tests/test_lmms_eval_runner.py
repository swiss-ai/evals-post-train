"""scripts/lmms_eval/: what the runner asks lmms-eval for, and when a run counts as failed.

lmms-eval itself is a stand-in that writes the files it would: no cluster, network or model."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.common import suites

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "scripts" / "lmms_eval" / "run_lmms_eval.sh"

# `python -m lmms_eval ...` records its arguments and writes results; anything else is the real Python.
FAKE = """#!{python}
import json, os, sys
if sys.argv[1:3] != ["-m", "lmms_eval"]:
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
args = sys.argv[3:]
with open(os.environ["FAKE_ARGV"], "w") as handle:
    json.dump({{"argv": args, "key": os.environ["OPENAI_API_KEY"]}}, handle)
mode = os.environ.get("FAKE_MODE", "ok")
if mode == "crash":
    sys.exit(0)  # as lmms-eval does when an evaluation fails
task = args[args.index("--tasks") + 1]
out = os.path.join(args[args.index("--output_path") + 1], "model")
os.makedirs(out)
answer = "[LMMS_EVAL_REQUEST_FAILED after 5 retries] 503" if mode == "failed" else "A"
with open(os.path.join(out, "t_" + task + "_results.json"), "w") as handle:
    json.dump({{"results": {{task: {{"alias": task, "average,none": 0.5, "average_stderr,none": "N/A"}}}},
               "n-samples": {{task: {{"effective": 2}}}}}}, handle)
with open(os.path.join(out, "t_samples_" + task + ".jsonl"), "w") as handle:
    for text, tokens in (("B", 16384), (answer, 2)):
        handle.write(json.dumps({{"filtered_resps": text, "token_counts": [{{"output_tokens": tokens}}]}}) + "\\n")
"""


class RunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.fake = self.tmp / "python"
        self.fake.write_text(FAKE.format(python=sys.executable))
        self.fake.chmod(0o755)
        # an lmms-eval checkout that is already fetched
        pin = (REPO_ROOT / "requirements" / "lmms-eval.txt").read_text().split()[-1]
        checkout = self.tmp / "cache" / "lmms-eval" / pin
        checkout.mkdir(parents=True)
        (checkout / ".complete").touch()

    def run_runner(self, *args, model="apertus-1.5-8b", mode="ok", **env):
        environment = {
            **os.environ, "LMMS_EVAL_PYTHON": str(self.fake), "EVAL_ENV_CACHE_ROOT": str(self.tmp / "cache"),
            "HF_TOKEN": "hf_test", "TARGET_API_KEY": "secret-key", "FAKE_ARGV": str(self.tmp / "argv.json"),
            "FAKE_MODE": mode, **env,
        }
        for name in ("ARTIFACTS_DIR", "MODEL_SERVE_ID", "LOGS_ROOT", "EVAL_PREFLIGHT"):
            if name not in env:
                environment.pop(name, None)
        return subprocess.run(
            ["bash", str(RUNNER), "--task", "mmstar", "--model", model, "--api-base-url", "http://node:8080",
             "--artifacts-dir", str(self.tmp / "artifacts"), *args],
            env=environment, capture_output=True, text=True,
        )

    def sent(self):
        recorded = json.loads((self.tmp / "argv.json").read_text())
        argv = recorded["argv"]
        return argv, recorded["key"], {flag: argv[argv.index(flag) + 1] for flag in argv if flag.startswith("--") and flag != "--log_samples"}

    def summaries(self):
        return list((self.tmp / "artifacts").rglob("summary.json"))

    def test_the_default_decoding_profile_and_per_example_logging(self):
        done = self.run_runner()
        self.assertEqual(done.returncode, 0, done.stderr)
        argv, key, flags = self.sent()
        self.assertEqual(flags["--gen_kwargs"], "max_new_tokens=16384,temperature=0.0")
        self.assertEqual(flags["--seed"], "1234")
        self.assertEqual(flags["--model"], "openai")
        self.assertEqual(flags["--model_args"], "model=apertus-1.5-8b,base_url=http://node:8080/v1,num_concurrent=64")
        self.assertIn("--log_samples", argv)
        self.assertNotIn("--limit", argv)
        # the key reaches lmms-eval, but not its arguments (it writes them into the results)
        self.assertEqual(key, "secret-key")
        self.assertNotIn("secret-key", " ".join(argv))
        (summary,) = self.summaries()
        data = json.loads(summary.read_text())
        self.assertEqual(data["scores"], {"average,none": 0.5})
        self.assertEqual((data["examples"], data["at_max_new_tokens"]), (2, 1))

    def test_a_run_without_results_or_with_unanswered_requests_fails(self):
        for mode, message in (("crash", "expected one"), ("failed", "got no answer")):
            with self.subTest(mode=mode):
                done = self.run_runner(mode=mode)
                self.assertNotEqual(done.returncode, 0)
                self.assertIn(message, done.stderr)
                self.assertEqual(self.summaries(), [])

    def test_bad_arguments_are_refused_before_lmms_eval_starts(self):
        for kwargs, message in (
            ({"model": "swiss-o3-model"}, "would ignore the decoding settings"),
            ({"model": "a,b"}, "comma"),
            ({"HF_TOKEN": ""}, "HF_TOKEN"),
        ):
            with self.subTest(message=message):
                done = self.run_runner(**kwargs)
                self.assertNotEqual(done.returncode, 0)
                self.assertIn(message, done.stderr)
        self.assertFalse((self.tmp / "argv.json").exists())


class SuiteTests(unittest.TestCase):
    def test_the_smoke_suite_is_the_full_one_with_a_limit(self):
        smoke, full = suites.load("multimodal/smoke"), suites.load("multimodal/full")
        self.assertEqual([b["task"] for b in full["benchmarks"]], ["mmstar", "mmmu_val", "chartqa"])
        self.assertEqual([{**b, "flags": ["--limit", "8"]} for b in full["benchmarks"]], smoke["benchmarks"])
        self.assertEqual(smoke["setups"], full["setups"])

    def test_one_launch_per_benchmark_with_the_decoding_profile(self):
        rows = suites.commands(suites.load("multimodal/full"), {"apertus-1.5-8b": "served"}, api_base_url="http://x/v1",
                               artifacts_dir="/art")
        self.assertEqual(len(rows), 3)
        for row in rows:
            argv = row["argv"]
            self.assertIn("scripts/lmms_eval/run_lmms_eval.sbatch", argv)
            for flag, value in (("--api-base-url", "http://x/v1"), ("--sampling-profile", "greedy"),
                                ("--max-new-tokens", "16384"), ("--seed", "1234")):
                self.assertEqual(argv[argv.index(flag) + 1], value)
            self.assertNotIn("--wandb-project", argv)


if __name__ == "__main__":
    unittest.main()
