"""
The R robust-regression evaluator must hand R the CSV files it writes.

The script used to interpolate the numpy arrays into read.csv(), and the CSV
files were created afterwards and never referenced.
"""

import asyncio
import importlib.util
import json
import math
import os
import re
import subprocess
import unittest
from unittest.mock import patch

import numpy as np

from openevolve.utils.metrics_utils import get_fitness_score, is_failed_evaluation

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EVALUATOR_PATH = os.path.join(REPO_ROOT, "examples", "r_robust_regression", "evaluator.py")


def load_evaluator():
    spec = importlib.util.spec_from_file_location("r_robust_regression_evaluator", EVALUATOR_PATH)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    return evaluator


class TestRRobustRegressionRunner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evaluator = load_evaluator()

    def test_windows_paths_are_quoted_for_r(self):
        script = self.evaluator._r_runner_script(
            r"C:\Users\alice\program.r",
            r"C:\Users\alice\X.csv",
            r"C:\Users\alice\y.csv",
        )
        self.assertIn('source("C:/Users/alice/program.r")', script)
        self.assertIn('read.csv("C:/Users/alice/X.csv", header=FALSE)', script)
        self.assertIn('read.csv("C:/Users/alice/y.csv", header=FALSE)', script)
        self.assertIn("robust_regression(X, y)", script)

    def test_evaluate_script_reads_the_csv_files_and_fails_with_finite_zero_fitness(self):
        """Failed runs must never emit +inf metrics and must return combined_score=0.0."""
        scripts = []

        def fake_run(cmd, **kwargs):
            script_path = cmd[1]
            with open(script_path, "r", encoding="utf-8") as handle:
                script = handle.read()
            scripts.append(script)
            for csv_path in re.findall(r'read\.csv\("([^"]+\.csv)"', script):
                self.assertTrue(os.path.isfile(csv_path), csv_path)
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Rscript not run")

        program_path = r"C:\Users\alice\program.r"
        with patch.object(self.evaluator.subprocess, "run", fake_run):
            result = asyncio.run(self.evaluator.evaluate(program_path))

        self.assertEqual(len(scripts), 4)
        self.assertIn('source("C:/Users/alice/program.r")', scripts[0])
        self.assertNotIn("[[", scripts[0])
        self.assertEqual(result.metrics["combined_score"], 0.0)
        self.assertEqual(result.metrics["score"], 0.0)
        self.assertIn("error", result.metrics)
        self.assertTrue(is_failed_evaluation(result.metrics))
        self.assertEqual(get_fitness_score(result.metrics), 0.0)
        for key, value in result.metrics.items():
            if isinstance(value, (int, float)):
                self.assertTrue(math.isfinite(value), f"Expected finite {key}, got {value}")

    def test_outer_exception_returns_finite_zero_fitness(self):
        with patch.object(
            self.evaluator, "generate_regression_data", side_effect=RuntimeError("boom")
        ):
            result = asyncio.run(self.evaluator.evaluate(r"C:\Users\alice\program.r"))

        self.assertEqual(result.metrics["combined_score"], 0.0)
        self.assertEqual(result.metrics["score"], 0.0)
        self.assertEqual(result.metrics["error"], "boom")
        self.assertTrue(is_failed_evaluation(result.metrics))
        self.assertEqual(get_fitness_score(result.metrics), 0.0)

    def test_evaluator_computes_metrics_on_heldout_data_ignoring_candidate_claims(self):
        """Candidate-claimed errors/scores are ignored; fitness uses combined_score."""
        seen_train_shapes = []

        def fake_run(cmd, **kwargs):
            script_path = cmd[1]
            with open(script_path, "r", encoding="utf-8") as handle:
                script = handle.read()
            csv_paths = re.findall(r'read\.csv\("([^"]+\.csv)"', script)
            X_train = np.loadtxt(csv_paths[0], delimiter=",")
            y_train = np.loadtxt(csv_paths[1], delimiter=",")
            seen_train_shapes.append((X_train.shape, y_train.shape))

            # Fit simple OLS on the training split and also inject bogus self-reported metrics
            # that the evaluator must ignore.
            X_design = np.column_stack([np.ones(X_train.shape[0]), X_train])
            coeffs, *_ = np.linalg.lstsq(X_design, y_train, rcond=None)
            results_path = os.path.join(kwargs["cwd"], "results.json")
            with open(results_path, "w", encoding="utf-8") as out:
                json.dump(
                    {
                        "coefficients": coeffs.tolist(),
                        "mse": 9999.0,
                        "mae": 9999.0,
                        "score": 0.0,
                        "execution_time": 0.05,
                    },
                    out,
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with patch.object(self.evaluator.subprocess, "run", fake_run):
            result = asyncio.run(self.evaluator.evaluate(r"C:\Users\alice\program.r"))

        self.assertEqual(len(seen_train_shapes), 4)
        self.assertNotIn("error", result.metrics)
        self.assertIn("combined_score", result.metrics)
        self.assertGreater(result.metrics["combined_score"], 0.0)
        self.assertLessEqual(result.metrics["combined_score"], 1.0)
        self.assertLess(result.metrics["mse"], 10.0)
        # Fitness must equal combined_score and not be polluted by mse/mae.
        self.assertEqual(get_fitness_score(result.metrics), result.metrics["combined_score"])

        # A zero-coefficient dishonest candidate must score worse on held-out test data
        # than the OLS fit, even if it claims perfect metrics.
        def zero_run(cmd, **kwargs):
            script_path = cmd[1]
            with open(script_path, "r", encoding="utf-8") as handle:
                script = handle.read()
            csv_paths = re.findall(r'read\.csv\("([^"]+\.csv)"', script)
            X_train = np.loadtxt(csv_paths[0], delimiter=",")
            results_path = os.path.join(kwargs["cwd"], "results.json")
            with open(results_path, "w", encoding="utf-8") as out:
                json.dump(
                    {
                        "coefficients": [0.0] * (X_train.shape[1] + 1),
                        "mse": 0.0,
                        "mae": 0.0,
                        "r_squared": 1.0,
                        "score": 1.0,
                        "execution_time": 0.01,
                    },
                    out,
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with patch.object(self.evaluator.subprocess, "run", zero_run):
            zero_result = asyncio.run(self.evaluator.evaluate(r"C:\Users\alice\program.r"))

        self.assertLess(zero_result.metrics["combined_score"], result.metrics["combined_score"])
        self.assertGreater(zero_result.metrics["mse"], result.metrics["mse"])

    def test_invalid_coefficients_are_rejected(self):
        def bad_run(cmd, **kwargs):
            results_path = os.path.join(kwargs["cwd"], "results.json")
            with open(results_path, "w", encoding="utf-8") as out:
                json.dump({"coefficients": [1.0, float("nan")], "execution_time": 0.1}, out)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with patch.object(self.evaluator.subprocess, "run", bad_run):
            result = asyncio.run(self.evaluator.evaluate(r"C:\Users\alice\program.r"))

        self.assertEqual(result.metrics["combined_score"], 0.0)
        self.assertIn("error", result.metrics)
        self.assertTrue(is_failed_evaluation(result.metrics))


if __name__ == "__main__":
    unittest.main()
