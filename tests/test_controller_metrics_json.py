"""best_program_info.json must stay writable for numpy metric values.

Controller writes ``program.metrics`` directly with ``json.dump``. ``Program.to_dict()``
normalizes numpy scalars/arrays (see the checkpoint fix for evaluators), but these
two controller writers bypassed it, so a Program added through the library API with
numpy metrics crashed the final save with ``TypeError: Object of type int64 is not
JSON serializable``.
"""

import json
import os
import tempfile
import unittest

import numpy as np

from openevolve.config import Config
from openevolve.controller import OpenEvolve
from openevolve.database import Program


class TestControllerMetricsJson(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("OPENAI_API_KEY", "test")
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = self.temp.name
        initial_path = os.path.join(root, "initial.py")
        with open(initial_path, "w", encoding="utf-8") as f:
            f.write("# EVOLVE-BLOCK-START\nx = 1\n# EVOLVE-BLOCK-END\n")
        evaluator_path = os.path.join(root, "evaluator.py")
        with open(evaluator_path, "w", encoding="utf-8") as f:
            f.write("def evaluate(program_path):\n    return {}\n")

        config = Config()
        config.database.in_memory = True
        self.controller = OpenEvolve(
            initial_path, evaluator_path, config, os.path.join(root, "output")
        )
        self.program = Program(
            id="best",
            code="x = 1\n",
            metrics={
                "combined_score": np.float32(0.5),
                "count": np.int64(3),
                "values": np.array([1.0, 2.0]),
            },
        )
        self.controller.database.add(self.program)

    def tearDown(self):
        self.temp.cleanup()

    def assert_native_metrics(self, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        metrics = data["metrics"]
        self.assertEqual(metrics["combined_score"], 0.5)
        self.assertIs(type(metrics["combined_score"]), float)
        self.assertEqual(metrics["count"], 3)
        self.assertIs(type(metrics["count"]), int)
        self.assertEqual(metrics["values"], [1.0, 2.0])

    def test_save_best_program_info_is_json_serializable(self):
        self.controller._save_best_program(self.program)

        self.assert_native_metrics(
            os.path.join(self.controller.output_dir, "best", "best_program_info.json")
        )

    def test_checkpoint_best_program_info_is_json_serializable(self):
        self.controller._save_checkpoint(1)

        self.assert_native_metrics(
            os.path.join(
                self.controller.output_dir,
                "checkpoints",
                "checkpoint_1",
                "best_program_info.json",
            )
        )


if __name__ == "__main__":
    unittest.main()
