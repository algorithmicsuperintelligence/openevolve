"""Feature statistics must stay JSON-serializable for numpy metric values.

``ProgramDatabase.save()`` writes ``feature_stats`` to ``metadata.json`` with
``json.dumps``. ``_serialize_feature_stats()`` converted numpy scalars for the
min/max keys but not for the recent-values list, so a MAP-Elites feature metric
that is a numpy scalar (common when a Program is built outside the evaluator)
crashed checkpointing with ``TypeError: Object of type int64 is not JSON
serializable``.
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from openevolve.config import Config
from openevolve.database import Program, ProgramDatabase


def make_database(db_path):
    config = Config()
    config.database.db_path = str(db_path)
    config.database.feature_dimensions = ["score", "length", "ratio"]
    return ProgramDatabase(config.database)


class TestFeatureStatsSerialization(unittest.TestCase):
    def test_save_with_numpy_feature_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            db = make_database(directory)
            db.add(
                Program(
                    id="p1",
                    code="x = 1",
                    metrics={
                        "combined_score": np.float64(0.5),
                        "length": np.int64(3),
                        "ratio": np.float32(0.25),
                    },
                )
            )

            db.save()

            metadata = json.loads((Path(directory) / "metadata.json").read_text())

        stats = metadata["feature_stats"]
        self.assertEqual(stats["length"]["values"], [3])
        self.assertIs(type(stats["length"]["values"][0]), int)
        self.assertEqual(stats["length"]["min"], 3)
        self.assertIs(type(stats["length"]["min"]), int)
        self.assertIs(type(stats["length"]["max"]), int)
        self.assertAlmostEqual(stats["ratio"]["values"][0], 0.25)
        self.assertIs(type(stats["ratio"]["values"][0]), float)
        self.assertAlmostEqual(stats["ratio"]["min"], 0.25)
        self.assertIs(type(stats["ratio"]["min"]), float)

    def test_saved_statistics_load_back(self):
        with tempfile.TemporaryDirectory() as directory:
            db = make_database(directory)
            db.add(
                Program(
                    id="p1",
                    code="x = 1",
                    metrics={"combined_score": 0.5, "length": np.int64(3), "ratio": 0.25},
                )
            )
            db.save()

            restored = ProgramDatabase(Config().database)
            restored.load(directory)

        self.assertEqual(restored.feature_stats["length"]["values"], [3])
        self.assertIs(type(restored.feature_stats["length"]["values"][0]), int)

    def test_recent_values_are_capped_and_still_native(self):
        with tempfile.TemporaryDirectory() as directory:
            db = make_database(directory)
            db.feature_stats["length"] = {
                "min": 0,
                "max": 150,
                "values": [np.int64(i) for i in range(150)],
            }

            db.save()

            metadata = json.loads((Path(directory) / "metadata.json").read_text())

        values = metadata["feature_stats"]["length"]["values"]
        self.assertEqual(len(values), 100)
        self.assertEqual(values[0], 50)
        self.assertEqual(values[-1], 149)
        self.assertIs(type(values[0]), int)


if __name__ == "__main__":
    unittest.main()
