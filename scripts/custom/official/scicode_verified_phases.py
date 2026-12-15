"""Generation and grading of SciCode-Verified as separate phases, and a problem's steps graded in parallel. Neither
changes what is generated or how a step is graded; only when and in what order (scicode_verified.py --phase).

- generate: EvalScope's evaluator predicts every problem-repeat and saves the prediction (as it always does, before
  its review), but the review is skipped: no grading, no review file. It stops before aggregating scores.
- grade: the same run folder, every prediction already saved, reviews only. The model is never called (a prediction
  the run lacks stops it instead), so it needs no GPU and no model endpoint.
- parallel steps: the adapter's match_score grades a problem's steps one after another; here they are submitted at
  once. Each step's script is self-contained (the code of steps 1..k plus step k's tests, run in a fresh process by
  the adapter's own _verify_subproblem), so its verdict does not depend on the order. The verdicts are aggregated as
  the adapter does (main_problem: every graded step passes).
"""

from __future__ import annotations

import concurrent.futures as cf
import glob
import json
from pathlib import Path


class GenerationDone(Exception):
    """Raised after the prediction pool in --phase generate, instead of aggregating scores."""


def install_generate_only() -> None:
    from evalscope.evaluator import evaluator as ev

    def process_work_item(self, item, model_prediction_dir):
        task_state = self._predict_sample(item.sample, model_prediction_dir) if item.needs_predict else item.task_state
        if item.needs_predict:
            with self._prediction_cache_lock:
                self.cache_manager.save_prediction_cache(item.subset, task_state, self.benchmark.save_metadata)
            item.prediction_persisted = True
        return task_state, None   # no review: graded later by --phase grade

    def aggregate_scores(self, *args, **kwargs):
        raise GenerationDone()

    ev.DefaultEvaluator._process_work_item = process_work_item
    ev.DefaultEvaluator._aggregate_scores = aggregate_scores


def install_grade_only() -> None:
    """Every prediction must come from the cache: a model call in the grade phase is an error."""
    from evalscope.evaluator import evaluator as ev

    def predict_sample(self, sample, model_prediction_dir):
        raise RuntimeError("--phase grade found a problem-repeat without a saved prediction: run --phase generate "
                           "(the same run folder) to completion first")

    ev.DefaultEvaluator._predict_sample = predict_sample


def install_parallel_steps(max_workers: int) -> None:
    """Steps go to ONE pool of max_workers threads shared by all problems (EvalScope grades up to eval_batch_size
    problems at once; a pool per problem would multiply threads: "can't start new thread" on a login node)."""
    from evalscope.api.metric import Score
    from evalscope.benchmarks.scicode_verified import scicode_verified_adapter as m

    steps_pool = cf.ThreadPoolExecutor(max(1, max_workers), thread_name_prefix="scv-step")

    def match_score(self, original_prediction, filtered_prediction, reference, task_state):
        steps = [s for s in task_state.metadata["sub_steps"] if s["step_number"] not in m.SKIPPED_STEPS]
        futures = [steps_pool.submit(self._verify_subproblem, subproblem=s, state=task_state) for s in steps]
        scores = [f.result() for f in futures]
        result, meta = {}, {}
        for score in scores:   # in step order, as the adapter's loop fills them
            for k, v in score.value.items():
                result[k] = v
                meta[k] = score.metadata
        main_problem = bool(result) and all(v == 1 for v in result.values())
        return Score(value={"main_problem": 1.0 if main_problem else 0.0, **result}, metadata=meta,
                     prediction=original_prediction, extracted_prediction=filtered_prediction,
                     main_score_name="main_problem")

    m.SciCodeVerifiedAdapter.match_score = match_score


def _indices(files) -> set:
    seen = set()
    for f in files:
        for line in open(f):
            try:
                seen.add(json.loads(line)["index"])
            except (ValueError, KeyError):   # a line being written right now
                pass
    return seen


def predictions(work: Path) -> int:
    """Distinct problem-repeats with a saved prediction."""
    return len(_indices(glob.glob(str(work / "predictions" / "*" / "*.jsonl"))))


def reviews(work: Path) -> int:
    """Distinct problem-repeats with a saved review (graded)."""
    return len(_indices(glob.glob(str(work / "reviews" / "*" / "*.jsonl"))))
