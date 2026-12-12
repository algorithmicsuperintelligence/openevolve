"""
Non-finite feature values must not poison MAP-Elites feature_stats
"""

import math
import unittest

from openevolve.config import Config
from openevolve.database import Program, ProgramDatabase


class TestNonFiniteFeatureStats(unittest.TestCase):
    def make_db(self, dims):
        config = Config()
        config.database.in_memory = True
        config.database.feature_dimensions = dims
        config.database.feature_bins = 10
        return ProgramDatabase(config.database)

    def coords(self, db, metrics, n=0):
        program = Program(id=f"p{n}", code=f"x = {n}", language="python", metrics=metrics)
        return db._calculate_feature_coords(program)

    def assert_stats_finite(self, db, dim):
        stats = db.feature_stats[dim]
        self.assertTrue(math.isfinite(stats["min"]), stats)
        self.assertTrue(math.isfinite(stats["max"]), stats)
        self.assertTrue(all(math.isfinite(v) for v in stats["values"]), stats)

    def test_nan_combined_score_does_not_collapse_score_bins(self):
        db = self.make_db(["score"])
        self.coords(db, {"combined_score": 1.0}, 0)
        self.coords(db, {"combined_score": 5.5}, 1)
        self.coords(db, {"combined_score": float("nan")}, 2)

        self.assert_stats_finite(db, "score")
        bins = [self.coords(db, {"combined_score": 1.0 + i * 0.5}, 10 + i)[0] for i in range(10)]
        self.assertGreater(len(set(bins)), 5, bins)

    def test_non_finite_custom_feature_does_not_collapse_bins(self):
        for bad in (float("nan"), float("-inf"), float("inf")):
            with self.subTest(bad=bad):
                db = self.make_db(["quality"])
                self.coords(db, {"quality": 0.05}, 0)
                self.coords(db, {"quality": 0.95}, 1)
                self.assertEqual(self.coords(db, {"quality": bad}, 2), [0])

                self.assert_stats_finite(db, "quality")
                bins = [self.coords(db, {"quality": 0.05 + i * 0.1}, 10 + i)[0] for i in range(10)]
                self.assertEqual(bins, sorted(set(bins)), bins)

    def test_first_value_nan_does_not_create_stats(self):
        db = self.make_db(["quality"])
        self.assertEqual(self.coords(db, {"quality": float("nan")}, 0), [0])
        self.assertNotIn("quality", db.feature_stats)

        self.coords(db, {"quality": 0.05}, 1)
        self.coords(db, {"quality": 0.95}, 2)
        self.assert_stats_finite(db, "quality")
        self.assertGreater(self.coords(db, {"quality": 0.95}, 3)[0], 0)


if __name__ == "__main__":
    unittest.main()
