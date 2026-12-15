"""scicode_verified --phase and parallel steps, offline: grading a problem's steps in parallel gives exactly the
adapter's own (sequential) match_score; the generate phase saves predictions and reviews nothing; the grade phase
never calls the model."""

import threading
import time
import types
import unittest

try:
    from evalscope.api.metric import Score
    from evalscope.benchmarks.scicode_verified import scicode_verified_adapter as m
    from evalscope.evaluator import evaluator as ev
    from scripts.custom.official import scicode_verified_phases as phases
except ImportError:
    m = None


def fake_adapter(verdicts, delay=0.05):
    """An adapter object whose _verify_subproblem answers from `verdicts` (step -> 0/1), slowly, recording overlap."""
    seen = {"running": 0, "peak": 0}
    lock = threading.Lock()

    def verify(self, subproblem, state):   # noqa: the adapter passes state=
        with lock:
            seen["running"] += 1
            seen["peak"] = max(seen["peak"], seen["running"])
        time.sleep(delay)
        with lock:
            seen["running"] -= 1
        step = subproblem["step_number"]
        return Score(value={step: float(verdicts[step])}, metadata={"step": step})

    obj = types.SimpleNamespace()
    obj._verify_subproblem = types.MethodType(verify, obj)
    return obj, seen


@unittest.skipIf(m is None, "needs EvalScope's scicode_verified adapter (requirements/scicode-verified-official.lock)")
class PhaseTests(unittest.TestCase):
    def setUp(self):
        self.original = m.SciCodeVerifiedAdapter.match_score
        self.addCleanup(setattr, m.SciCodeVerifiedAdapter, "match_score", self.original)

    def task_state(self, steps):
        return types.SimpleNamespace(metadata={"sub_steps": [{"step_number": s} for s in steps]})

    def test_parallel_steps_score_exactly_as_the_adapter(self):
        steps = ["13.1", "13.6", "13.2", "13.3"]   # 13.6 is one the adapter skips
        for verdicts in ({"13.1": 1, "13.2": 1, "13.3": 1}, {"13.1": 1, "13.2": 0, "13.3": 1}):
            serial_obj, serial_state = fake_adapter(verdicts)
            serial = self.original(serial_obj, "p", "f", None, self.task_state(steps))
            phases.install_parallel_steps(8)
            par_obj, par_state = fake_adapter(verdicts)
            parallel = m.SciCodeVerifiedAdapter.match_score(par_obj, "p", "f", None, self.task_state(steps))
            self.assertEqual(parallel.value, serial.value)
            self.assertEqual(list(parallel.value), list(serial.value))   # same step order
            self.assertEqual(parallel.metadata, serial.metadata)
            self.assertEqual(parallel.main_score_name, serial.main_score_name)
            self.assertEqual(serial_state["peak"], 1)
            self.assertEqual(par_state["peak"], 3)   # the three graded steps at once
            m.SciCodeVerifiedAdapter.match_score = self.original

    def test_generate_saves_the_prediction_and_reviews_nothing(self):
        saved_process, saved_aggregate = ev.DefaultEvaluator._process_work_item, ev.DefaultEvaluator._aggregate_scores
        self.addCleanup(setattr, ev.DefaultEvaluator, "_process_work_item", saved_process)
        self.addCleanup(setattr, ev.DefaultEvaluator, "_aggregate_scores", saved_aggregate)
        phases.install_generate_only()
        saved = []
        self_ = types.SimpleNamespace(
            _predict_sample=lambda sample, d: ("state", sample), _prediction_cache_lock=threading.Lock(),
            cache_manager=types.SimpleNamespace(save_prediction_cache=lambda subset, ts, meta: saved.append(ts)),
            benchmark=types.SimpleNamespace(save_metadata=True),
            _review_task_state=lambda ts: self.fail("reviewed in the generate phase"))
        item = types.SimpleNamespace(sample="s1", needs_predict=True, subset="default", prediction_persisted=False)
        self.assertEqual(ev.DefaultEvaluator._process_work_item(self_, item, "/d"), (("state", "s1"), None))
        self.assertEqual(saved, [("state", "s1")])
        with self.assertRaises(phases.GenerationDone):
            ev.DefaultEvaluator._aggregate_scores(self_, {}, None, {})

    def test_handoff_keeps_the_operators_model_call_limit(self):
        import concurrent.futures as cf
        saved = ev.DefaultEvaluator._predict_sample
        self.addCleanup(setattr, ev.DefaultEvaluator, "_predict_sample", saved)
        seen, lock = {"now": 0, "peak": 0}, threading.Lock()

        def predict(self_, sample, d):
            with lock:
                seen["now"] += 1
                seen["peak"] = max(seen["peak"], seen["now"])
            time.sleep(0.05)
            with lock:
                seen["now"] -= 1
            return sample
        ev.DefaultEvaluator._predict_sample = predict
        phases.install_model_call_limit(3)
        with cf.ThreadPoolExecutor(16) as ex:   # 16 slots, as handoff gives every problem-repeat one
            list(ex.map(lambda i: ev.DefaultEvaluator._predict_sample(None, i, "/d"), range(16)))
        self.assertEqual(seen["peak"], 3)

    def test_completed_reviews_are_published_when_grading_is_aborted(self):
        from scripts.custom.official.scicode_verified_osb import GradingAborted
        saved = ev.DefaultEvaluator.eval
        self.addCleanup(setattr, ev.DefaultEvaluator, "eval", saved)
        committed = []

        def aborting_eval(self_):
            raise GradingAborted("hand-off")
        ev.DefaultEvaluator.eval = aborting_eval
        phases.install_keep_completed_reviews()
        for rerun_review, expected in ((False, ["commit"]), (True, [])):
            committed.clear()
            evaluator = types.SimpleNamespace(
                task_config=types.SimpleNamespace(rerun_review=rerun_review),
                cache_manager=types.SimpleNamespace(commit_review_reruns=lambda: committed.append("commit")))
            with self.assertRaises(GradingAborted):
                ev.DefaultEvaluator.eval(evaluator)
            self.assertEqual(committed, expected)

    def test_grade_never_calls_the_model(self):
        saved = ev.DefaultEvaluator._predict_sample
        self.addCleanup(setattr, ev.DefaultEvaluator, "_predict_sample", saved)
        phases.install_grade_only()
        with self.assertRaisesRegex(RuntimeError, "without a saved prediction"):
            ev.DefaultEvaluator._predict_sample(None, "sample", "/d")


if __name__ == "__main__":
    unittest.main()
