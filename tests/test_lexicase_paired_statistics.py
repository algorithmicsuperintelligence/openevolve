"""Regression tests for the paired-experiment first-hit statistics (round 3).

The round-2 harness computed evals_to_target only from programs still present
in the final capacity-limited database, missing early hits that were later
evicted (MAD seed 2 hit at evaluation 170 but reported 271). These tests pin
the corrected semantics: first hit is the 1-based position in ACTUAL EVALUATION
ORDER over the full per-evaluation history, independent of population survival;
failed evaluations never hit; the initial program is extra and excluded; final
database best and whole-run best are distinguished.
"""

import asyncio
import importlib.util
import os
import unittest
from pathlib import Path

os.environ.setdefault("OPENAI_API_KEY", "test-key-for-unit-tests")

EXAMPLE_DIR = Path(__file__).resolve().parent.parent / "examples" / "lexicase_parent_selection"


def load_paired():
    spec = importlib.util.spec_from_file_location(
        "lexicase_paired_experiment", EXAMPLE_DIR / "paired_experiment.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rec(iteration, train_mean, failed=False, pid=None):
    return {
        "iteration": iteration,
        "island": 0,
        "parent_id": "initial",
        "id": pid or f"child_{iteration}",
        "w": [0.0] * 6,
        "train_mean": train_mean,
        "combined_score": 1.0 / (1.0 + train_mean),
        "failed": failed,
    }


class TestFirstHitFromHistory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pe = load_paired()

    def test_early_hit_counts_even_if_later_records_worse(self):
        # The early hit (step 2) is "evicted" in the sense that later records are
        # worse; position-based first hit must still return 2.
        history = [rec(1, 3.0), rec(2, 1.0), rec(3, 4.0), rec(4, 5.0)]
        self.assertEqual(self.pe.first_hit_from_history(history, 1.5), 2)

    def test_not_hit_returns_none(self):
        history = [rec(1, 3.0), rec(2, 2.0), rec(3, 4.0)]
        self.assertIsNone(self.pe.first_hit_from_history(history, 1.5))

    def test_boundary_equal_to_target_hits(self):
        history = [rec(1, 2.0), rec(2, 1.5)]
        self.assertEqual(self.pe.first_hit_from_history(history, 1.5), 2)

    def test_failed_evaluation_never_hits(self):
        history = [rec(1, 0.0, failed=True), rec(2, 3.0), rec(3, 1.0)]
        self.assertEqual(self.pe.first_hit_from_history(history, 1.5), 3)

    def test_all_failed_returns_none(self):
        history = [rec(1, 0.0, failed=True), rec(2, 0.0, failed=True)]
        self.assertIsNone(self.pe.first_hit_from_history(history, 1.5))

    def test_position_order_not_iteration_sort(self):
        # Evaluation order is the list position, NOT sorted iteration numbers.
        history = [rec(5, 3.0), rec(2, 1.0), rec(9, 4.0)]
        self.assertEqual(self.pe.first_hit_from_history(history, 1.5), 2)

    def test_empty_history_returns_none(self):
        self.assertIsNone(self.pe.first_hit_from_history([], 1.5))


class TestWholeRunBest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pe = load_paired()

    def test_picks_min_including_evicted(self):
        history = [rec(1, 3.0), rec(2, 0.5), rec(3, 2.0)]
        best = self.pe.whole_run_best(history)
        self.assertEqual(best["iteration"], 2)
        self.assertEqual(best["train_mean"], 0.5)

    def test_tie_resolves_to_earliest(self):
        history = [rec(1, 1.0), rec(2, 1.0), rec(3, 2.0)]
        self.assertEqual(self.pe.whole_run_best(history)["iteration"], 1)

    def test_skips_failed(self):
        history = [rec(1, 0.0, failed=True), rec(2, 2.0)]
        self.assertEqual(self.pe.whole_run_best(history)["iteration"], 2)

    def test_all_failed_returns_none(self):
        history = [rec(1, 0.0, failed=True), rec(2, 0.0, failed=True)]
        self.assertIsNone(self.pe.whole_run_best(history))


class TestEvaluateCodeFailureHandling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pe = load_paired()

    def test_valid_code_returns_metrics_not_failed(self):
        metrics, failed = self.pe.evaluate_code(self.pe.INITIAL_CODE)
        self.assertFalse(failed)
        self.assertEqual(set(metrics), {f"case_{i:02d}" for i in range(12)} | {"combined_score"})
        self.assertFalse(any("holdout" in k for k in metrics))

    def test_broken_code_is_failure(self):
        metrics, failed = self.pe.evaluate_code("this is not python (\n")
        self.assertTrue(failed)
        self.assertEqual(metrics["combined_score"], 0.0)
        self.assertTrue(
            all(metrics[f"case_{i:02d}"] == self.pe.FAILURE_CASE_ERROR for i in range(12))
        )

    def test_nonfinite_training_result_is_failure(self):
        for value in ("float('nan')", "float('inf')", "1e308"):
            with self.subTest(value=value):
                metrics, failed = self.pe.evaluate_code("W = [" + ", ".join([value] * 6) + "]")
                self.assertTrue(failed)
                self.assertEqual(metrics["combined_score"], 0.0)

    def test_wrong_length_w_is_failure(self):
        metrics, failed = self.pe.evaluate_code("W = [1.0, 2.0]\n")
        self.assertTrue(failed)
        self.assertEqual(metrics["combined_score"], 0.0)


class TestPairedRunFirstHitIntegration(unittest.TestCase):
    """End-to-end: an early hit evicted from the final population still counts."""

    @classmethod
    def setUpClass(cls):
        cls.pe = load_paired()

    def test_mad_seed2_early_hit_survives_eviction(self):
        # Reviewer evidence: MAD seed 2, 400 evals, target 1.5 -> actual first
        # hit 170, survivor-only (deprecated) 271. The corrected statistic must
        # report 170 and match an independent recomputation from the history.
        r = asyncio.run(self.pe.run_one("mad", 2, 400, 1.5))
        history = r["history"]
        self.assertEqual(len(history), 400)
        independent = next(
            (i + 1 for i, x in enumerate(history) if not x["failed"] and x["train_mean"] <= 1.5),
            None,
        )
        self.assertEqual(r["evals_to_target"], independent)
        self.assertEqual(r["evals_to_target"], 170)
        self.assertTrue(r["hit_target"])
        # The deprecated survivor-only definition over-reports (early hit evicted).
        self.assertEqual(r["survivor_first_hit_evals"], 271)
        self.assertLess(r["evals_to_target"], r["survivor_first_hit_evals"])
        # Whole-run best is at least as good as the final-survivor best.
        self.assertLessEqual(r["run_best_train_mean"], r["best_train_mean"])
        # Holdout keys never appear in search history.
        self.assertTrue(all("holdout" not in x for x in history))

    def test_not_hit_within_budget(self):
        # A tiny budget on the default arm cannot reach a tight target.
        r = asyncio.run(self.pe.run_one("default", 1, 5, 0.01))
        self.assertIsNone(r["evals_to_target"])
        self.assertFalse(r["hit_target"])
        self.assertEqual(len(r["history"]), 5)
        # Initial program is extra: not part of the 5-child history.
        self.assertGreater(r["initial_train_mean"], 0.0)


if __name__ == "__main__":
    unittest.main()
