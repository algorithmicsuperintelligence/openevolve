"""Non-finite fitness or feature values must not poison MAP-Elites feature_stats (#673).

Before the fix, one NaN combined_score (mapped to -inf by get_fitness_score) or
one NaN/inf custom feature value went into feature_stats min/max. Min-max
scaling then returned NaN for every later value, which clamps to 0, so every
later program landed in bin 0 of that dimension.
"""

import math
import shutil
import tempfile
import unittest

from openevolve.config import DatabaseConfig
from openevolve.database import Program, ProgramDatabase


class TestNonFiniteFeatureStats(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.db = ProgramDatabase(
            DatabaseConfig(
                db_path=self.tmp,
                in_memory=True,
                feature_dimensions=["score", "custom"],
                feature_bins=10,
            )
        )

    def _coords(self, pid, score, custom):
        program = Program(
            id=pid, code=f"# {pid}", metrics={"combined_score": score, "custom": custom}
        )
        return dict(zip(["score", "custom"], self.db._calculate_feature_coords(program)))

    def _assert_stats_finite(self):
        for name, stats in self.db.feature_stats.items():
            self.assertTrue(math.isfinite(stats["min"]), (name, stats))
            self.assertTrue(math.isfinite(stats["max"]), (name, stats))
            self.assertTrue(all(math.isfinite(v) for v in stats["values"]), name)

    def test_nan_score_mid_run_does_not_collapse_later_programs(self):
        self._coords("a", 0.1, 1.0)
        self._coords("b", 0.9, 9.0)
        self._coords("bad", float("nan"), 5.0)
        self._assert_stats_finite()
        high = self._coords("c", 0.85, 8.5)
        self.assertGreater(high["score"], 0, "a finite score after a NaN must not fall into bin 0")
        self.assertGreater(high["custom"], 0)

    def test_infinite_custom_feature_does_not_collapse_later_programs(self):
        self._coords("a", 0.1, 1.0)
        self._coords("b", 0.9, 9.0)
        self._coords("inf", 0.5, float("inf"))
        self._coords("ninf", 0.5, float("-inf"))
        self._assert_stats_finite()
        self.assertGreater(self._coords("c", 0.5, 8.5)["custom"], 0)

    def test_nan_custom_feature_as_first_value_is_not_recorded(self):
        self._coords("first", 0.5, float("nan"))
        self.assertNotIn("custom", self.db.feature_stats)
        self._coords("a", 0.1, 1.0)
        self._coords("b", 0.9, 9.0)
        self._assert_stats_finite()
        self.assertEqual(self._coords("c", 0.9, 9.0)["custom"], 9)

    def test_non_finite_values_go_to_the_ends_of_the_dimension(self):
        self._coords("a", 0.1, 1.0)
        self._coords("b", 0.9, 9.0)
        self.assertEqual(self._coords("pinf", 0.5, float("inf"))["custom"], 9)
        self.assertEqual(self._coords("ninf", 0.5, float("-inf"))["custom"], 0)
        self.assertEqual(self._coords("nan", 0.5, float("nan"))["custom"], 0)

    def test_programs_with_nan_metrics_can_still_be_added(self):
        self.db.add(Program(id="ok", code="x = 1", metrics={"combined_score": 0.5, "custom": 2.0}))
        self.db.add(
            Program(id="nan", code="x = 2", metrics={"combined_score": float("nan"), "custom": 3.0})
        )
        self.assertIn("nan", self.db.programs)
        self._assert_stats_finite()

    def test_poisoned_checkpoint_stats_are_repaired_on_load(self):
        restored = self.db._deserialize_feature_stats(
            {
                "score": {"min": float("-inf"), "max": 0.9, "values": [0.1, float("nan"), 0.9]},
                "custom": {"min": float("nan"), "max": float("inf"), "values": []},
            }
        )
        self.assertEqual(restored["score"], {"min": 0.1, "max": 0.9, "values": [0.1, 0.9]})
        self.assertNotIn("custom", restored, "no finite values left to restore")


if __name__ == "__main__":
    unittest.main()
