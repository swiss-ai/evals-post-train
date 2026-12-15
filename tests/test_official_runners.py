"""The official-repository runners (framework `official`, scripts/custom/run_official.sh): the suite command each row
becomes, and the parts of the HLE shim that are ours (request settings, metrics parsing), offline."""

import asyncio
import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from scripts.common import suites
from scripts.common.suites.runners import commands
from scripts.custom.official import hle

STEM = "apertus2/chonk/posttrain/stem_sft"
REPO = Path(__file__).resolve().parents[1]


class SuiteCommandTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ, {"ARTIFACTS_DIR": "/art"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_each_official_row_is_one_sbatch_of_run_official_with_its_benchmark(self):
        suite = suites.load(STEM)
        rows = [r for r in commands(suite, {"sftv03-stem-64k-49n-high": "m"}, api_base_url="http://h:8000/v1",
                                    judge_url="http://judge:8080/v1", artifacts_dir="/art") if r["framework"] == "official"]
        benchmarks = [r["argv"][r["argv"].index("--benchmark") + 1] for r in rows]
        self.assertEqual(benchmarks, ["gpqa_diamond", "hle_diamond", "critpt", "scicode_verified", "labbench_litqa2", "labbench_suppqa",
                                      "labbench_dbqa", "labbench_protocolqa", "labbench_seqqa", "labbench_cloningscenarios"])
        for r in rows:
            argv = r["argv"]
            self.assertIn("scripts/custom/run_official.sbatch", argv)
            self.assertEqual(argv[argv.index("--reasoning-effort") + 1], "high")
            self.assertEqual(argv[argv.index("--sampling-profile") + 1], "thinking")
            self.assertNotIn("--wandb-project", argv)
        hle_row = rows[1]["argv"]
        self.assertEqual(hle_row[:3], ["env", "OFFICIAL_JUDGE_BASE_URL=http://judge:8080/v1", "OFFICIAL_JUDGE_MODEL=google/gemma-4-31B-it"])
        critpt = rows[2]["argv"]
        self.assertEqual(critpt[critpt.index("--max-tokens") + 1], "122880")
        self.assertEqual(critpt[critpt.index("--epochs") + 1], "5")

    def test_every_official_benchmark_has_a_pinned_commit_and_a_lock(self):
        for name in ("gpqa", "hle", "scicode", "scicode-verified", "critpt", "labbench"):
            repo, commit = [l for l in (REPO / f"requirements/{name}_official.commit").read_text().splitlines()
                            if l and not l.startswith("#")][0].split()
            self.assertRegex(commit, r"^[0-9a-f]{40}$", name)
            self.assertTrue((REPO / f"requirements/{name}-official.lock").exists(), name)


class SciCodeSummaryTests(unittest.TestCase):
    def test_skipped_given_steps_are_reported_both_ways(self):
        from scripts.custom.official.scicode_summary import summarize
        rows = [("62", {"Problem Correctness": 0, "Total Correct": 4, "Total Steps": 5}),   # all tested steps pass
                ("1", {"Problem Correctness": 1, "Total Correct": 3, "Total Steps": 3}),
                ("2", {"Problem Correctness": 0, "Total Correct": 1, "Total Steps": 4})]
        s = summarize(rows)
        self.assertEqual((s["upstream_inspect"]["steps_correct"], s["upstream_inspect"]["steps_total"],
                          s["upstream_inspect"]["problems_solved"]), (8, 12, 1))
        self.assertEqual((s["script_consistent"]["steps_tested"], s["script_consistent"]["problems_solved"]), (11, 2))
        self.assertNotIn("complete", s)   # decided in main() from coverage (CPTL-415 review)


class GpqaReasoningFieldTests(unittest.TestCase):
    """CPTL-415 review: with the server's reasoning parser the first reply may have its thinking in a field of its own
    and no visible content; the authors' prompt builder forwards message.content."""

    @staticmethod
    def _reply(content, reasoning=""):
        message = SimpleNamespace(content=content, reasoning_content=reasoning, model_extra={})
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

    def test_an_empty_first_reply_is_passed_on_as_empty_text_and_counted(self):
        from scripts.custom.official import gpqa
        replies = [self._reply(None, "long thinking"), self._reply("The correct answer is (B)")]
        sent = []

        class Inner:
            def create(self, **kwargs):
                sent.append(kwargs)
                return replies.pop(0)
        comp = gpqa._Completions(Inner(), {"temperature": 0.6, "reasoning_effort": "high", "max_tokens": 10})
        first = comp.create(model="m", temperature=0.0, max_tokens=1000, stop=None,
                            messages=[{"role": "user", "content": "Q ... Let's think step by step: "}])
        self.assertEqual(first.choices[0].message.content, "")   # never the text "None" in the second prompt
        comp.create(model="m", temperature=0.0, max_tokens=1000, stop=None, messages=[{"role": "user", "content":
                    "Q ...\n\nBased on the above, what is the single, most likely answer choice? Answer in the format x"}])
        self.assertEqual([(c["stage"], c["content_chars"], c["reasoning_chars"]) for c in comp.calls],
                         [("reasoning", 0, 13), ("answer", 25, 0)])
        self.assertEqual((sent[0]["temperature"], sent[0]["max_tokens"], sent[0]["extra_body"]),
                         (0.6, 10, {"reasoning_effort": "high"}))   # the run's settings, not their 0.0 / 1000

    @unittest.skipUnless(os.environ.get("GPQA_CHECKOUT"), "GPQA_CHECKOUT (an idavidrein/gpqa checkout) not given")
    def test_the_authors_code_end_to_end_with_a_reasoning_only_first_reply(self):
        import csv
        import tempfile
        from scripts.custom.official import gpqa
        seen = []

        class FakeCompletions:
            def create(self, **kwargs):
                text = kwargs["messages"][-1]["content"]
                seen.append(text)
                if "Based on the above" in text:
                    return GpqaReasoningFieldTests._reply("The correct answer is (A)")
                return GpqaReasoningFieldTests._reply(None, "hidden reasoning")

        fake = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        with tempfile.TemporaryDirectory() as out, mock.patch("openai.OpenAI", return_value=fake):
            gpqa.main(["--checkout", os.environ["GPQA_CHECKOUT"], "--model", "m", "--api-base-url", "http://x/v1",
                       "--out-dir", out, "--epochs", "1", "--limit", "2", "--workers", "1"])
            summary = json.loads(Path(out, "summary.json").read_text())
            header, *rows = list(csv.reader(open(Path(out, "epoch1.csv"))))
        second = [t for t in seen if "Based on the above" in t]
        self.assertEqual(len(second), 2)
        self.assertTrue(all("Let's think step by step: \n\nBased on the above" in t for t in second))   # empty, not None
        self.assertFalse(any("None\n\nBased on the above" in t for t in second))
        self.assertEqual(summary["per_epoch"][0]["empty_first_replies"], 2)
        self.assertEqual(header, ["Question id", "Predicted letter", "Correct", "First reply chars",
                                  "First reasoning chars", "Second reply chars"])   # no question, choice, gold or reply text
        self.assertEqual(summary["empty_first_replies_total"], 2)
        self.assertEqual([r[1] for r in rows], ["A", "A"])


class SciCodeFailureTests(unittest.TestCase):
    def test_failed_generations_are_found_in_the_log_and_as_dummy_code(self):
        import tempfile
        from scripts.custom.official.scicode_summary import generation_failures
        with tempfile.TemporaryDirectory() as out:
            Path(out, "inspect.log").write_text("x\nFailed to generate response for problem 12 step 3.\ny\n")
            code = Path(out, "code", "m", "generated_code", "without_background")
            code.mkdir(parents=True)
            (code / "7.2.py").write_text("def f():\n    return 1\n\nprint('Hello, World!')\n")   # earlier step + dummy
            (code / "7.1.py").write_text("def f():\n    return 1\n")
            self.assertEqual(generation_failures(out), ["12.3", "7.2"])


class SciCodeCoverageTests(unittest.TestCase):
    def _sample(self, sid, epoch=1, scored=True, error=None):
        return SimpleNamespace(id=sid, epoch=epoch, scores={"s": 1} if scored else None, error=error)

    def test_a_run_missing_a_problem_or_an_epoch_or_with_an_error_is_not_complete(self):
        from scripts.custom.official.scicode_summary import coverage
        full = [self._sample(str(i)) for i in range(1, 66)]
        self.assertEqual(coverage(full, 65, 1), [])
        self.assertTrue(coverage(full[:64], 65, 1))   # 64 of 65 (Astra's fixture): not complete
        self.assertTrue(coverage(full[:63] + [self._sample("64", scored=False, error="x")], 65, 1))
        self.assertTrue(coverage(full, 65, 2))        # one epoch of two
        self.assertEqual(coverage(full[:2], 2, 1), [])  # an intentional --limit 2 smoke
        two = [self._sample(str(i), e) for i in range(1, 3) for e in (1, 2)]
        self.assertEqual(coverage(two, 2, 2), [])
        dup = [self._sample("1", 1), self._sample("1", 1), self._sample("2", 1), self._sample("2", 2)]   # A/1 twice, no A/2
        self.assertTrue(coverage(dup, 2, 2))
        shard = [self._sample("2"), self._sample("5")]
        self.assertEqual(coverage(shard, 2, 1, ["2", "5"]), [])
        self.assertTrue(coverage(shard, 2, 1, ["2", "8"]))   # a shard must score exactly its own problems


class LabBenchResumeTests(unittest.TestCase):
    def test_a_saved_answer_is_given_back_as_its_choice_in_the_new_order(self):
        import tempfile
        from scripts.custom.official.labbench import Resumable
        calls = []

        class Agent:
            task_buffer = []

            async def run_task(self, inp):
                calls.append(inp.id)
                self.task_buffer.append({"id": inp.id, "raw_output": "[ANSWER]B[/ANSWER]"})
                return "B"
        with tempfile.TemporaryDirectory() as t:
            path = Path(t, "answers.partial.json")
            first = Resumable(Agent(), path, every=0)
            run1 = SimpleNamespace(id="q1", choices=["(A) cat", "(B) dog", "(C) Insufficient information"])
            self.assertEqual(asyncio.run(first.run_task(run1)), "B")
            again = Resumable(Agent(), path)
            run2 = SimpleNamespace(id="q1", choices=["(A) Insufficient information", "(B) cat", "(C) dog"])   # reshuffled
            self.assertEqual(asyncio.run(again.run_task(run2)), "C")   # still "dog", not the model asked again
        self.assertEqual(calls, ["q1"])


class SciCodeVerifiedSummaryTests(unittest.TestCase):
    def test_pass_rates_are_per_repeat_then_averaged(self):
        import tempfile
        from scripts.custom.official.scicode_verified import summarize

        def rec(problem, rep, steps):
            value = {**steps, "main_problem": float(all(v == 1.0 for v in steps.values()))}
            return json.dumps({"sample_score": {"score": {"value": value}, "group_id": 0, "generation_index": rep,
                                                "sample_metadata": {"problem_id": problem}}})
        lines = [rec("5", 0, {"5.1": 1.0}), rec("7", 0, {"7.1": 1.0, "7.2": 0.0}),
                 rec("5", 1, {"5.1": 0.0}), rec("7", 1, {"7.1": 1.0, "7.2": 1.0})]
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            f.write("\n".join(lines) + "\n")
        s = summarize([f.name], 2)
        os.unlink(f.name)
        self.assertEqual([(r["problems"], r["steps"]) for r in s["per_repeat"]], [(2, 3), (2, 3)])
        self.assertAlmostEqual(s["main_problem_pass_rate"], 0.5)          # (1/2 + 1/2) / 2
        self.assertAlmostEqual(s["subproblem_pass_rate"], 2 / 3)          # (2/3 + 2/3) / 2
        self.assertEqual(s["main_problem_range"], [0.5, 0.5])

    def test_a_repeat_missing_a_step_verdict_is_flagged(self):
        import tempfile
        from scripts.custom.official.scicode_verified import summarize

        def rec(problem, rep, steps):
            value = {**steps, "main_problem": float(all(v == 1.0 for v in steps.values()))}
            return json.dumps({"sample_score": {"score": {"value": value}, "group_id": 0, "generation_index": rep,
                                                "sample_metadata": {"problem_id": problem}}})
        lines = [rec("7", 0, {"7.1": 1.0, "7.2": 0.0}), rec("7", 1, {"7.1": 1.0})]   # repeat 1 lost 7.2's verdict
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            f.write("\n".join(lines) + "\n")
        s = summarize([f.name], 2)
        os.unlink(f.name)
        self.assertFalse(s["step_ids_identical_across_repeats"])


class RunnerFolderTests(unittest.TestCase):
    def test_scicode_refuses_resume_and_latest_moves_only_on_success(self):
        text = (REPO / "scripts/custom/run_official.sh").read_text()
        self.assertIn('[[ "$BENCH" != scicode ]] || die "OFFICIAL_RESUME_DIR is refused for scicode', text)
        self.assertIn('die "scicode runs one epoch only', text)
        self.assertIn('mv -T "$tmp" "$BASE_DIR/latest"', text)          # one atomic switch
        self.assertIn('ln -sfn latest/summary.json "$tmps" && mv -T "$tmps" "$BASE_DIR/summary.json"', text)   # follows it
        self.assertNotIn('cp "$WORKDIR/summary.json"', text)
        scicode = text[text.index("    scicode)\n"):text.index("    critpt)\n")]
        self.assertIn("--epochs 1 ", scicode)                # INSPECT_EVAL_EPOCHS cannot add epochs either
        self.assertNotIn('--epochs "$EPOCHS"', scicode)

    def test_a_relative_out_dir_publishes_links_that_resolve(self):
        import subprocess
        import tempfile
        text = (REPO / "scripts/custom/run_official.sh").read_text()
        head = text[text.index("CALLER_DIR=$PWD"):text.index("cd \"$(dirname")]
        finish = text[text.index("finish() {"):text.index("trap finish EXIT")]
        with tempfile.TemporaryDirectory() as t:
            Path(t, "caller").mkdir()
            Path(t, "repo").mkdir()
            script = (f"set -euo pipefail\ncd {t}/caller\n{head}\ncd {t}/repo\n"
                      'BASE_DIR=$(abspath rel); WORKDIR="$BASE_DIR/run-1"; mkdir -p "$WORKDIR"\n'
                      'echo "{}" > "$WORKDIR/summary.json"; CHECKOUT=/nonexistent\n'
                      f"{finish}\ntrue; finish\n")
            subprocess.run(["bash", "-c", script], check=True)
            rel = Path(t, "caller", "rel")
            self.assertEqual(rel.joinpath("latest").resolve(), rel.joinpath("run-1").resolve())
            self.assertEqual(rel.joinpath("summary.json").read_text(), "{}\n")   # not dangling
        finish = text[text.index("finish() {"):text.index("trap finish EXIT")]
        self.assertIn("(( rc == 0 ))", finish)
        self.assertLess(finish.index("(( rc == 0 ))"), finish.index('mv -T "$tmp" "$BASE_DIR/latest"'))


class HleShimTests(unittest.TestCase):
    def test_the_request_settings_are_added_to_every_prediction_call(self):
        seen = {}

        class Inner:
            async def create(self, **kwargs):
                seen.update(kwargs)
                return "ok"
        client = hle.SamplingClient(SimpleNamespace(chat=SimpleNamespace(completions=Inner())),
                                    {"temperature": 0.6, "top_p": 0.95, "reasoning_effort": "high",
                                     "extra_body": {"a": 1}})
        asyncio.run(client.chat.completions.create(model="m", messages=[], max_completion_tokens=5))
        self.assertEqual(seen, {"model": "m", "messages": [], "max_completion_tokens": 5, "temperature": 0.6,
                                "top_p": 0.95, "reasoning_effort": "high", "extra_body": {"a": 1}})

    def test_the_judge_call_gets_our_budget_instead_of_the_hard_coded_4096(self):
        seen = {}

        class Parse:
            async def parse(self, **kwargs):
                seen.update(kwargs)
                return "ok"
        inner = SimpleNamespace(beta=SimpleNamespace(chat=SimpleNamespace(completions=Parse())))
        asyncio.run(hle.JudgeClient(inner, 16384).beta.chat.completions.parse(model="j", max_completion_tokens=4096))
        self.assertEqual(seen, {"model": "j", "max_completion_tokens": 16384})
        asyncio.run(hle.JudgeClient(inner, 0).beta.chat.completions.parse(model="j", max_completion_tokens=4096))
        self.assertEqual(seen["max_completion_tokens"], 4096)

    def test_the_official_metrics_lines_are_read(self):
        text = "*** Metrics ***\nAccuracy: 12.5% +/- 2.4% | n = 728\nCalibration Error: 61.0\n"
        self.assertEqual(hle.parse_metrics(text), {"accuracy": 12.5, "ci95": 2.4, "n": 728, "calibration_error": 61.0})
        self.assertEqual(hle.parse_metrics("Accuracy: 0.0% +/- 0.0% | n = 5\nCalibration Error: nan (needs 100 judged answers)")["n"], 5)

    def test_answers_are_kept_in_the_official_file_as_they_arrive(self):
        import tempfile
        answers = {"q1": ("q1", "A", {"t": 1}), "q2": None, "q3": ("q3", "C", {"t": 3})}

        async def attempt(question):
            return answers[question["id"]]
        with tempfile.TemporaryDirectory() as t:
            path = Path(t, "hle_m.json")
            path.write_text(json.dumps({"q0": {"model": "m", "response": "Z", "usage": {}}}))
            wrapped = hle.checkpointed(attempt, path, "m", every=0)
            for q in ("q1", "q2", "q3"):
                asyncio.run(wrapped({"id": q}))
            saved = json.loads(path.read_text())
        self.assertEqual(sorted(saved), ["q0", "q1", "q3"])   # earlier answers kept, failed request left out
        self.assertEqual(saved["q3"], {"model": "m", "response": "C", "usage": {"t": 3}})

    def test_the_dataset_is_the_pinned_text_only_diamond(self):
        self.assertEqual((hle.DATASET, len(hle.REVISION)), ("cais/hle-diamond", 40))


if __name__ == "__main__":
    unittest.main()
