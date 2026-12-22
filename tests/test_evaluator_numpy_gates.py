"""Numpy metric values must be native before evaluator-internal decisions.

``_process_evaluation_result()`` is the single entry point for direct and cascade
results, but it used to hand numpy scalars straight through. ``np.float32`` is not
an ``int``/``float`` subclass, so a ``combined_score`` of that type failed the
cascade threshold (later stages were silently skipped), ``np.int64``/``np.float32``
metrics were dropped when stages were merged, and an ``np.int64(0)`` ``error`` was
treated as a failure by the failure gate, skipping LLM feedback.
"""

import asyncio
import json
import os
import tempfile
import unittest
from unittest.mock import AsyncMock

from openevolve.config import Config
from openevolve.evaluator import Evaluator

PROGRAM = "def f():\n    return 1\n"


def make_evaluator(source, **config_overrides):
    workdir = tempfile.mkdtemp()
    eval_file = os.path.join(workdir, "myeval.py")
    with open(eval_file, "w", encoding="utf-8") as f:
        f.write(source)
    config = Config()
    config.evaluator.timeout = 10
    for key, value in config_overrides.items():
        setattr(config.evaluator, key, value)
    return Evaluator(config.evaluator, eval_file)


class TestNumpyFailureGates(unittest.TestCase):
    def test_numpy_zero_error_does_not_skip_llm_feedback(self):
        evaluator = make_evaluator(
            "import numpy as np\n"
            "def evaluate(program_path):\n"
            "    return {'error': np.int64(0), 'combined_score': np.float32(0.9),"
            " 'accuracy': np.float32(0.9)}\n",
            cascade_evaluation=False,
            use_llm_feedback=True,
            llm_feedback_weight=0.3,
        )
        evaluator.llm_ensemble = object()
        evaluator._llm_evaluate = AsyncMock(return_value={"quality": 1.0})

        metrics = asyncio.run(evaluator.evaluate_program(PROGRAM, "p1"))

        self.assertIn("llm_quality", metrics)
        self.assertIn("llm_average", metrics)
        self.assertAlmostEqual(metrics["combined_score"], 0.9 * 0.7 + 1.0 * 0.3)

    def test_numpy_timeout_flag_still_records_artifacts(self):
        evaluator = make_evaluator(
            "import numpy as np\n"
            "def evaluate(program_path):\n"
            "    return {'timeout': np.bool_(True), 'combined_score': np.float32(0.0)}\n",
            cascade_evaluation=False,
        )

        metrics = asyncio.run(evaluator.evaluate_program(PROGRAM, "p2"))

        self.assertIs(metrics["timeout"], True)
        self.assertIs(evaluator.get_pending_artifacts("p2").get("timeout"), True)

    def test_nested_numpy_metrics_are_native(self):
        evaluator = make_evaluator(
            "import numpy as np\n"
            "def evaluate(program_path):\n"
            "    return {'combined_score': np.float32(0.9),\n"
            "            'case_scores': [np.float32(0.1), np.int64(2)],\n"
            "            'breakdown': {'error': np.float32(0.0)},\n"
            "            'pair': (np.int64(1), np.float32(0.5))}\n",
            cascade_evaluation=False,
        )

        metrics = asyncio.run(evaluator.evaluate_program(PROGRAM, "p5"))

        self.assertEqual(len(metrics["case_scores"]), 2)
        self.assertAlmostEqual(metrics["case_scores"][0], 0.1, places=5)
        self.assertIs(type(metrics["case_scores"][0]), float)
        self.assertEqual(metrics["case_scores"][1], 2)
        self.assertIs(type(metrics["case_scores"][1]), int)
        self.assertEqual(metrics["breakdown"], {"error": 0.0})
        self.assertIs(type(metrics["breakdown"]["error"]), float)
        self.assertEqual(metrics["pair"], [1, 0.5])
        # Trace export json.dumps() the metrics; nested numpy used to escape it.
        json.dumps(metrics)


class TestNumpyCascadeMetrics(unittest.TestCase):
    STAGES = (
        "import numpy as np\n"
        "def evaluate(program_path):\n"
        "    return {'combined_score': 0.0}\n"
        "def evaluate_stage1(program_path):\n"
        "    return {'combined_score': np.float32(0.9), 'stage1_passed': True,"
        " 'count': np.int64(3)}\n"
        "def evaluate_stage2(program_path):\n"
        "    return {'score': np.int64(7), 'ratio': np.float32(0.5)}\n"
    )

    def test_numpy_combined_score_passes_cascade_threshold(self):
        evaluator = make_evaluator(
            self.STAGES,
            cascade_evaluation=True,
            cascade_thresholds=[0.5],
        )

        metrics = asyncio.run(evaluator.evaluate_program(PROGRAM, "p3"))

        # Stage 2 only runs when stage 1 passes its threshold.
        self.assertIn("score", metrics)
        self.assertEqual(metrics["score"], 7)
        self.assertIs(type(metrics["score"]), float)
        self.assertAlmostEqual(metrics["combined_score"], 0.9)
        self.assertIs(type(metrics["combined_score"]), float)
        self.assertEqual(metrics["count"], 3)
        self.assertIs(type(metrics["count"]), float)
        self.assertAlmostEqual(metrics["ratio"], 0.5)
        self.assertIs(type(metrics["ratio"]), float)

    def test_numpy_metrics_survive_failed_later_stage(self):
        evaluator = make_evaluator(
            self.STAGES.replace(
                "    return {'score': np.int64(7), 'ratio': np.float32(0.5)}\n",
                "    raise RuntimeError('stage 2 boom')\n",
            ),
            cascade_evaluation=True,
            cascade_thresholds=[0.5],
        )

        metrics = asyncio.run(evaluator.evaluate_program(PROGRAM, "p4"))

        self.assertEqual(metrics["stage2_passed"], 0.0)
        # Prior stage metrics survive the failure; the score falls back to the
        # non-negative failure sentinel (0.0).
        self.assertEqual(metrics["count"], 3)
        self.assertIs(type(metrics["count"]), float)
        self.assertEqual(metrics["combined_score"], 0.0)

    def test_finite_fallback_average_controls_stage_two(self):
        stages = (
            "def evaluate_stage1(program_path):\n"
            "    return {'a': 1e308, 'b': 1e308}\n"
            "def evaluate_stage2(program_path):\n"
            "    return {'evaluated_stage_two': 1.0}\n"
            "def evaluate(program_path):\n"
            "    return evaluate_stage1(program_path)\n"
        )
        for threshold, expected in [(1.5e308, False), (1e308, True)]:
            with self.subTest(threshold=threshold):
                evaluator = make_evaluator(
                    stages, cascade_evaluation=True, cascade_thresholds=[threshold]
                )
                metrics = asyncio.run(evaluator.evaluate_program(PROGRAM, "fallback-average"))
                self.assertEqual("evaluated_stage_two" in metrics, expected)


if __name__ == "__main__":
    unittest.main()
