"""Regression tests for ProgramDatabase.get_island_stats() score aggregation.

Failed, timed-out, and non-finite evaluations must not poison island best_score or
average_score (nor overflow finite averages to infinity).
"""

import math
import unittest

from openevolve.config import DatabaseConfig
from openevolve.database import Program, ProgramDatabase


class TestIslandStatsRanking(unittest.TestCase):
    def _make_db(self, num_islands: int = 1) -> ProgramDatabase:
        return ProgramDatabase(
            DatabaseConfig(
                in_memory=True,
                num_islands=num_islands,
                feature_dimensions=["complexity"],
            )
        )

    def test_failed_evaluations_do_not_outscore_valid_negative_solution(self):
        db = self._make_db()
        db.add(
            Program(id="valid-1", code="x = 'a'", metrics={"combined_score": -5.0}),
            target_island=0,
        )
        db.add(
            Program(id="valid-2", code="x = 'bb'", metrics={"combined_score": -3.0}),
            target_island=0,
        )
        db.add(
            Program(
                id="timeout",
                code="x = 'ccc'",
                metrics={"combined_score": 0.0, "timeout": True},
            ),
            target_island=0,
        )
        db.add(
            Program(
                id="stage-fail",
                code="x = 'dddd'",
                metrics={"combined_score": 0.0, "stage2_passed": 0.0, "error": 0.0},
            ),
            target_island=0,
        )
        db.add(
            Program(
                id="str-err",
                code="x = 'eeeee'",
                metrics={"combined_score": 0.0, "error": "SyntaxError"},
            ),
            target_island=0,
        )

        stat = db.get_island_stats()[0]
        self.assertEqual(stat["population_size"], 5)
        self.assertAlmostEqual(stat["best_score"], -3.0)
        self.assertAlmostEqual(stat["average_score"], -4.0)

    def test_non_finite_scores_do_not_produce_inf_or_nan_stats(self):
        db = self._make_db()
        db.add(
            Program(id="valid", code="x = 'a'", metrics={"combined_score": 0.75}),
            target_island=0,
        )
        db.add(
            Program(id="pos-inf", code="x = 'bb'", metrics={"combined_score": float("inf")}),
            target_island=0,
        )
        db.add(
            Program(id="neg-inf", code="x = 'ccc'", metrics={"combined_score": float("-inf")}),
            target_island=0,
        )
        db.add(
            Program(id="nan-prog", code="x = 'dddd'", metrics={"combined_score": float("nan")}),
            target_island=0,
        )

        stat = db.get_island_stats()[0]
        self.assertEqual(stat["population_size"], 4)
        self.assertTrue(math.isfinite(stat["best_score"]))
        self.assertTrue(math.isfinite(stat["average_score"]))
        self.assertAlmostEqual(stat["best_score"], 0.75)
        self.assertAlmostEqual(stat["average_score"], 0.75)

    def test_all_failed_island_reports_zero_scores(self):
        db = self._make_db()
        db.add(
            Program(
                id="fail-1",
                code="x = 'a'",
                metrics={"combined_score": 0.0, "timeout": True},
            ),
            target_island=0,
        )
        db.add(
            Program(
                id="fail-2",
                code="x = 'bb'",
                metrics={"combined_score": float("nan")},
            ),
            target_island=0,
        )

        stat = db.get_island_stats()[0]
        self.assertEqual(stat["population_size"], 2)
        self.assertEqual(stat["best_score"], 0.0)
        self.assertEqual(stat["average_score"], 0.0)

    def test_large_finite_scores_do_not_overflow_average(self):
        db = self._make_db()
        db.add(
            Program(id="big-1", code="x = 'a'", metrics={"combined_score": 1e308}),
            target_island=0,
        )
        db.add(
            Program(id="big-2", code="x = 'bb'", metrics={"combined_score": 1e308}),
            target_island=0,
        )

        stat = db.get_island_stats()[0]
        self.assertTrue(math.isfinite(stat["best_score"]))
        self.assertTrue(math.isfinite(stat["average_score"]))
        self.assertAlmostEqual(stat["best_score"], 1e308)
        self.assertAlmostEqual(stat["average_score"], 1e308)


if __name__ == "__main__":
    unittest.main()
