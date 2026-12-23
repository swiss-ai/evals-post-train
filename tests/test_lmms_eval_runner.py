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
if sys.argv[1:3] == ["-m", "scripts.results.update_wandb_lmms_eval"]:
    with open(os.environ["FAKE_ARGV"] + ".upload", "w") as handle:
        json.dump(sys.argv[3:], handle)
    sys.exit(0)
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
        for name in ("ARTIFACTS_DIR", "MODEL_SERVE_ID", "LOGS_ROOT", "EVAL_PREFLIGHT",
                     "WANDB_API_KEY", "WANDB_ENTITY", "WANDB_PROJECT", "WANDB_MODE"):
            if name not in env:
                environment.pop(name, None)
        # Disabled unless the test gives a key: one in scripts/secrets.env must not upload from here.
        if "WANDB_API_KEY" not in env:
            environment["WANDB_MODE"] = "disabled"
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

    def uploaded(self):
        path = self.tmp / "argv.json.upload"
        if not path.exists():
            return None
        argv = json.loads(path.read_text())
        return dict(zip(argv[::2], argv[1::2]))

    def test_a_successful_run_is_uploaded_to_wandb_without_printing_the_key(self):
        done = self.run_runner(model="swiss-ai/Apertus-v1.5-8B", WANDB_API_KEY="wandb-secret")
        self.assertEqual(done.returncode, 0, done.stderr)
        (summary,) = self.summaries()
        self.assertEqual(self.uploaded(), {
            "--entity": "apertus", "--project": "e-p-t-pool", "--name": "swiss-ai-Apertus-v1.5-8B",
            "--run-dir": str(summary.parent),
        })
        self.assertNotIn("wandb-secret", done.stdout + done.stderr)

    def test_the_wandb_destination_and_run_name_can_be_chosen(self):
        done = self.run_runner("--wandb-entity", "e", "--wandb-project", "p", "--name", "n", WANDB_API_KEY="k")
        self.assertEqual(done.returncode, 0, done.stderr)
        flags = self.uploaded()
        self.assertEqual((flags["--entity"], flags["--project"], flags["--name"]), ("e", "p", "n"))

    def test_nothing_is_uploaded_without_a_key_or_with_no_wandb_or_after_a_failure(self):
        for args, kwargs in (((), {}), (("--no-wandb",), {"WANDB_API_KEY": "k"}),
                             ((), {"WANDB_API_KEY": "k", "mode": "failed"})):
            with self.subTest(args=args, kwargs=kwargs):
                self.run_runner(*args, **kwargs)
                self.assertIsNone(self.uploaded())

    def test_an_upload_that_was_asked_for_without_a_key_fails_before_the_run(self):
        done = self.run_runner("--wandb-project", "p", WANDB_API_KEY="")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("WANDB_API_KEY is not set", done.stderr)
        self.assertFalse((self.tmp / "argv.json").exists())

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
    def test_one_launch_per_benchmark_with_the_decoding_profile(self):
        suite = suites.validate({
            "name": "multimodal",
            "title": "Multimodal",
            "description": "Fixture multimodal suite.",
            "benchmarks": [
                {"label": "MMStar", "task": "mmstar", "framework": "lmms_eval",
                 "repeats": {"n": 1, "via": "task"}, "metric": {"label": "average", "key": "average,none"}},
                {"label": "MMMU (val)", "task": "mmmu_val", "framework": "lmms_eval",
                 "repeats": {"n": 1, "via": "task"}, "metric": {"label": "mmmu_acc", "key": "mmmu_acc,none"}},
                {"label": "ChartQA", "task": "chartqa", "framework": "lmms_eval",
                 "repeats": {"n": 1, "via": "task"}, "metric": {"label": "relaxed_overall", "key": "relaxed_overall,none"}},
            ],
            "setups": {
                "apertus-1.5-8b": {
                    "model_id": "swiss-ai/Apertus-v1.5-8B",
                    "sampling": "greedy",
                    "flags": {"lmms_eval": ["--max-new-tokens", "16384", "--seed", "1234"]},
                },
            },
        })
        rows = suites.commands(suite, {"apertus-1.5-8b": "served"}, api_base_url="http://x/v1",
                               artifacts_dir="/art")
        self.assertEqual(len(rows), 3)
        for row in rows:
            argv = row["argv"]
            self.assertIn("scripts/lmms_eval/run_lmms_eval.sbatch", argv)
            for flag, value in (("--api-base-url", "http://x/v1"), ("--sampling-profile", "greedy"),
                                ("--max-new-tokens", "16384"), ("--seed", "1234")):
                self.assertEqual(argv[argv.index(flag) + 1], value)
            self.assertEqual(argv[argv.index("--wandb-project") + 1], "multimodal")


if __name__ == "__main__":
    unittest.main()
