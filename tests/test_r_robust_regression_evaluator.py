"""
Tests for the R robust-regression evaluator (examples/r_robust_regression).

Covers issue #631:
- failed evaluations get zero fitness with a string error, never the old
  ``float("inf")`` sentinels that scored crashed candidates at +inf;
- valid runs carry an explicit ``combined_score`` so the lower-is-better
  error metrics cannot inflate fitness;
- the candidate is scored on a clean held-out split from its returned
  coefficients only - it never sees the evaluation targets, and any
  self-reported metrics are ignored;
- ``evaluate()`` is synchronous so the framework actually runs it (an
  ``async def`` entry point returns a coroutine the framework converts to
  ``{"error": 0.0}`` without ever calling R);
- failed results still carry every MAP-Elites feature dimension so
  database insertion works.

Also keeps the earlier regression: the R script must reference the CSV
files the evaluator writes (previously the arrays were interpolated into
read.csv() and the CSVs were never used).
"""

import asyncio
import importlib.util
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Optional
from unittest.mock import patch

import numpy as np

from openevolve.utils.metrics_utils import get_fitness_score, is_failed_evaluation

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EVALUATOR_PATH = os.path.join(REPO_ROOT, "examples", "r_robust_regression", "evaluator.py")
EXAMPLE_DIR = os.path.join(REPO_ROOT, "examples", "r_robust_regression")

SEED_PROGRAM = (
    "robust_regression <- function(X, y) {\n"
    "  A <- cbind(1, X)\n"
    "  list(coefficients = solve(t(A) %*% A, t(A) %*% y))\n"
    "}\n"
)


def load_evaluator():
    spec = importlib.util.spec_from_file_location("r_robust_regression_evaluator", EVALUATOR_PATH)
    assert spec is not None and spec.loader is not None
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
            r"C:\Users\alice\X_train.csv",
            r"C:\Users\alice\y_train.csv",
        )
        self.assertIn('source("C:/Users/alice/program.r")', script)
        self.assertIn('read.csv("C:/Users/alice/X_train.csv", header=FALSE)', script)
        self.assertIn('read.csv("C:/Users/alice/y_train.csv", header=FALSE)', script)

    def test_evaluate_script_reads_the_csv_files(self):
        """The script passed to Rscript must name the CSV paths, not the arrays."""
        scripts = []
        csv_checks = []

        def fake_run(cmd, **kwargs):
            script_path = cmd[1]
            with open(script_path, "r", encoding="utf-8") as handle:
                script = handle.read()
            scripts.append(script)
            # Capture (not assert) here: the evaluator's per-case cleanup
            # removes the directory, and an assertion inside this callback
            # could be swallowed by the per-case exception handler.
            csv_paths = re.findall(r'read\.csv\("([^"]+\.csv)"', script)
            csv_checks.append((len(csv_paths), [os.path.isfile(p) for p in csv_paths]))
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Rscript not run")

        program_path = r"C:\Users\alice\program.r"
        with patch.object(self.evaluator.subprocess, "run", fake_run):
            result = self.evaluator.evaluate(program_path)

        self.assertEqual(len(scripts), 4)
        self.assertIn('source("C:/Users/alice/program.r")', scripts[0])
        self.assertNotIn("[[", scripts[0])
        # Only the training split reaches R: exactly X_train and y_train,
        # both existing when Rscript was invoked.
        for count, exist_flags in csv_checks:
            self.assertEqual(count, 2)
            self.assertTrue(all(exist_flags), exist_flags)
        # Every case failed: zero fitness, string error, no inf sentinels,
        # and every MAP-Elites feature dimension still present.
        self.assertEqual(result.metrics["combined_score"], 0.0)
        self.assertEqual(result.metrics["score"], 0.0)
        self.assertEqual(result.metrics["outlier_robustness"], 0.0)
        self.assertEqual(result.metrics["execution_time"], 0.0)
        self.assertTrue(is_failed_evaluation(result.metrics))
        self.assertEqual(get_fitness_score(result.metrics), 0.0)
        self.assertNotIn("inf", json.dumps(result.metrics))


class TestHeldOutProtocol(unittest.TestCase):
    """The candidate is scored in Python on data it never sees."""

    @classmethod
    def setUpClass(cls):
        cls.evaluator = load_evaluator()

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(lambda: subprocess.run(["rm", "-rf", self.tmp], check=False))
        self.program_path = os.path.join(self.tmp, "program.r")
        Path(self.program_path).write_text(SEED_PROGRAM)

    def _write_rscript_shim(self, body: str) -> None:
        """Install a fake Rscript on PATH.

        The shims run under the current interpreter (``sys.executable``):
        they use numpy, which the system ``python3`` may not have.
        """
        shim = Path(self.tmp) / "Rscript"
        shim.write_text(f"#!{sys.executable}\n" + body)
        shim.chmod(shim.stat().st_mode | stat.S_IEXEC)
        ctx = patch.dict(os.environ, {"PATH": self.tmp + os.pathsep + os.environ.get("PATH", "")})
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def _fit_shim(self, fail_other_than: Optional[int] = None) -> str:
        """A shim that behaves like the seed program: least-squares fit of
        the training CSVs, writing the coefficients to results.json.

        With ``fail_other_than`` set, the shim exits 1 whenever the
        training matrix does not have that many feature columns, so only
        the matching cases succeed.
        """
        guard = ""
        if fail_other_than is not None:
            guard = (
                "if X.shape[1] != " + str(fail_other_than) + ":\n"
                "    import sys as _s\n"
                "    _s.exit(1)\n"
            )
        return (
            "import json, re, sys\n"
            "import numpy as np\n"
            "script = open(sys.argv[1]).read()\n"
            'x_path, y_path = re.findall(r\'read\\.csv\\("([^"]+\\.csv)"\', script)\n'
            "X = np.loadtxt(x_path, delimiter=',')\n"
            "y = np.loadtxt(y_path, delimiter=',')\n"
            + guard
            + "A = np.hstack([np.ones((X.shape[0], 1)), X])\n"
            "coef, *_ = np.linalg.lstsq(A, y, rcond=None)\n"
            "json.dump({'coefficients': [float(c) for c in coef]},"
            " open('results.json', 'w'))\n"
        )

    def test_seed_fit_is_scored_on_held_out_data(self):
        self._write_rscript_shim(self._fit_shim())
        result = self.evaluator.evaluate(self.program_path)

        # Recompute the expected aggregate from the same seeded cases.
        expected_scores, expected_mse = [], []
        for n_samples, n_features, outlier_fraction, noise, seed in self.evaluator.TEST_CASES:
            X_train, y_train, X_test, y_test, true_coeffs = self.evaluator.generate_regression_data(
                n_samples=n_samples,
                n_features=n_features,
                outlier_fraction=outlier_fraction,
                noise=noise,
                seed=seed,
            )
            A = np.hstack([np.ones((X_train.shape[0], 1)), X_train])
            coef, *_ = np.linalg.lstsq(A, y_train, rcond=None)
            metrics = self.evaluator._held_out_metrics(coef, X_test, y_test, true_coeffs)
            expected_scores.append(metrics["case_score"])
            expected_mse.append(metrics["mse"])

        self.assertFalse(is_failed_evaluation(result.metrics))
        self.assertEqual(result.metrics["combined_score"], result.metrics["score"])
        # Python-measured execution time makes the efficiency bonus
        # nondeterministic but bounded by its 0.1 weight.
        base = float(np.mean(expected_scores))
        self.assertGreaterEqual(result.metrics["combined_score"], base - 1e-6)
        self.assertLessEqual(result.metrics["combined_score"], min(1.0, base + 0.1))
        self.assertAlmostEqual(result.metrics["mse"], float(np.mean(expected_mse)), places=4)

    def test_hand_fixture_metrics_are_computed_independently(self):
        """A tiny hand-built case, scored against hand-computed numbers.

        Unlike the seeded-case test above, the expected values here are
        literal arithmetic, independent of the production generator and
        scorer - a formula or leakage regression cannot pass on both
        sides.
        """
        # One case, no contamination; train targets differ from the
        # evaluation targets by construction.
        with (
            patch.object(self.evaluator, "TEST_CASES", [(3, 1, 0.0, 0.0, 1)]),
            patch.object(
                self.evaluator,
                "generate_regression_data",
                return_value=(
                    np.array([[1.0], [2.0], [3.0]]),  # X_train
                    np.array([2.0, 4.0, 7.0]),  # y_train (noisy)
                    np.array([[1.0], [2.0]]),  # X_test
                    np.array([2.1, 3.9]),  # y_test
                    np.array([2.0, 1.0]),  # true_coeffs
                ),
            ),
        ):
            self._write_rscript_shim(
                "import json, sys\n"
                "json.dump({'coefficients': [2.0, 1.0]}, open('results.json', 'w'))\n"
            )
            result = self.evaluator.evaluate(self.program_path)

        # predictions = 2 + 1*x = [3, 4]; residuals = [-0.9, -0.1]
        self.assertAlmostEqual(result.metrics["mse"], 0.41, places=9)
        self.assertAlmostEqual(result.metrics["mae"], 0.5, places=9)
        self.assertAlmostEqual(result.metrics["medae"], 0.5, places=9)
        # r^2 = 1 - 0.82/1.62
        self.assertAlmostEqual(result.metrics["r_squared"], 1 - 0.82 / 1.62, places=9)
        self.assertAlmostEqual(result.metrics["coef_error"], 0.0, places=9)
        # case_score = 0.5*r2 + 0.3*1 + 0.2*(1-0.5); the only tolerance
        # allowed is the bounded efficiency bonus.
        case_score = 0.5 * (1 - 0.82 / 1.62) + 0.3 + 0.1
        self.assertGreaterEqual(result.metrics["combined_score"], case_score - 1e-6)
        self.assertLessEqual(result.metrics["combined_score"], case_score + 0.1)
        # no contaminated cases: robustness falls back to the average r^2
        self.assertAlmostEqual(result.metrics["outlier_robustness"], 1 - 0.82 / 1.62, places=9)
        self.assertFalse(is_failed_evaluation(result.metrics))

    def test_self_reported_metrics_are_ignored(self):
        """A 'cheating' candidate that returns garbage coefficients while
        claiming perfect metrics must score by its coefficients alone."""
        cheat = (
            "import json, re, sys\n"
            "import numpy as np\n"
            "script = open(sys.argv[1]).read()\n"
            'x_path, _ = re.findall(r\'read\\.csv\\("([^"]+\\.csv)"\', script)\n'
            "X = np.loadtxt(x_path, delimiter=',')\n"
            "out = {\n"
            "    'coefficients': [0.0] * (X.shape[1] + 1),\n"
            "    'predictions': 'ignored',\n"
            "    'mse': 0.0, 'mae': 0.0, 'medae': 0.0, 'r_squared': 1.0,\n"
            "    'case_score': 1.0, 'score': 1.0, 'combined_score': 1.0,\n"
            "    'execution_time': 0.0,\n"
            "}\n"
            "json.dump(out, open('results.json', 'w'))\n"
        )
        self._write_rscript_shim(cheat)
        result = self.evaluator.evaluate(self.program_path)

        # Zero coefficients: no held-out predictive power, coef_error = 1.
        # The claimed perfect metrics must not appear anywhere.
        self.assertFalse(is_failed_evaluation(result.metrics))
        self.assertLess(result.metrics["combined_score"], 0.35)
        self.assertGreater(result.metrics["mse"], 1.0)
        self.assertLess(result.metrics["r_squared"], 0.01)

    def test_failing_only_some_cases_lowers_the_score(self):
        """Succeeding on a subset must not outscore succeeding on all of
        them: aggregates divide by the fixed suite size, and a suite where
        every contaminated case failed reports zero robustness."""
        # Clean case has 2 features, contaminated has 3; the shim only
        # succeeds on the 2-feature training matrix. Contamination is kept
        # light so the least-squares fit on the contaminated case still
        # achieves positive held-out r^2.
        cases = [(10, 2, 0.0, 0.1, 201), (10, 3, 0.1, 0.1, 202)]
        with patch.object(self.evaluator, "TEST_CASES", cases):
            self._write_rscript_shim(self._fit_shim())
            all_success = self.evaluator.evaluate(self.program_path)

            self._write_rscript_shim(self._fit_shim(fail_other_than=2))
            partial_success = self.evaluator.evaluate(self.program_path)

        self.assertFalse(is_failed_evaluation(partial_success.metrics))
        self.assertFalse(is_failed_evaluation(all_success.metrics))
        self.assertLess(
            partial_success.metrics["combined_score"],
            all_success.metrics["combined_score"],
        )
        # Every contaminated case failed: no robustness evidence.
        self.assertEqual(partial_success.metrics["outlier_robustness"], 0.0)
        self.assertGreater(all_success.metrics["outlier_robustness"], 0.0)

    def test_failing_a_slow_case_cannot_raise_fitness(self):
        """Deterministic-clock regression: a 4-second fourth case earns no
        efficiency credit whether it succeeds or fails, so flipping it from
        success to failure must not raise combined_score (the old bonus
        averaged time over survivors, so failing the slow case restored a
        0.09 bonus and RAISED fitness)."""

        def run_with(clock_increments, fourth_case_succeeds):
            # one monotonic() call for the suite start, then two per case
            ticks = iter(clock_increments)

            def fake_monotonic():
                return next(ticks)

            if fourth_case_succeeds:
                shim_body = self._fit_shim()
            else:
                shim_body = self._fit_shim(fail_other_than=3)
            self._write_rscript_shim(shim_body)
            with patch("time.monotonic", side_effect=fake_monotonic):
                return self.evaluator.evaluate(self.program_path)

        # suite_start, then (deadline check, start, end) per case: three
        # 0.1s cases and a 4s fourth case.
        clock = [
            0.0,
            1.0,
            1.0,
            1.1,
            2.0,
            2.0,
            2.1,
            3.0,
            3.0,
            3.1,
            4.0,
            4.0,
            8.0,
        ]
        success = run_with(list(clock), fourth_case_succeeds=True)
        failure = run_with(list(clock), fourth_case_succeeds=False)

        self.assertFalse(is_failed_evaluation(success.metrics))
        self.assertFalse(is_failed_evaluation(failure.metrics))
        self.assertGreaterEqual(
            success.metrics["combined_score"], failure.metrics["combined_score"]
        )
        # The bonus above the summed case scores is exactly
        # 3 x 0.9 x 0.1 / 4 = 0.0675 in BOTH runs: the three fast
        # successes earn credit, the slow fourth case earns none whether
        # it succeeds or fails. (The old mean-over-survivors formula gave
        # 0.0 for the success run and 0.09 for the failure run.)
        for run in (success, failure):
            base = sum(
                t["metrics"]["case_score"]
                for t in run.artifacts["test_results"]
                if "error" not in t
            ) / len(self.evaluator.TEST_CASES)
            self.assertAlmostEqual(run.metrics["combined_score"] - base, 0.0675, places=6)

    def test_failing_a_contaminated_case_cannot_raise_robustness(self):
        """With two contaminated cases, one surviving must report half its
        r^2, not its full r^2 (the old mean-over-survivors inflated
        robustness when the worst contaminated case failed)."""
        # 30 samples keep the contaminated least-squares fits above water
        # (on 10 samples the contamination drives held-out r^2 negative).
        cases = [
            (30, 2, 0.0, 0.1, 301),  # clean, 2 features
            (30, 3, 0.1, 0.1, 302),  # contaminated, 3 features
            (30, 4, 0.1, 0.1, 303),  # contaminated, 4 features
        ]
        with patch.object(self.evaluator, "TEST_CASES", cases):
            self._write_rscript_shim(self._fit_shim())
            all_success = self.evaluator.evaluate(self.program_path)

            # Only the 3-feature contaminated case survives.
            self._write_rscript_shim(self._fit_shim(fail_other_than=3))
            partial = self.evaluator.evaluate(self.program_path)

        self.assertLess(
            partial.metrics["outlier_robustness"],
            all_success.metrics["outlier_robustness"],
        )
        # the survivor's r^2 halved, not the survivor's r^2 alone
        survivor = [t for t in all_success.artifacts["test_results"] if t.get("test_case") == 1][0]
        self.assertAlmostEqual(
            partial.metrics["outlier_robustness"],
            survivor["metrics"]["r_squared"] / 2,
            places=9,
        )
        # error diagnostics average over measured fits only
        self.assertAlmostEqual(partial.metrics["mse"], survivor["metrics"]["mse"], places=9)

    def test_suite_deadline_returns_feature_dimensions(self):
        """When the suite deadline hits, remaining cases are errored but
        the result still carries every MAP-Elites dimension (the
        framework's own timeout substitution does not)."""
        cases = [
            (10, 2, 0.0, 0.1, 401),
            (10, 3, 0.0, 0.1, 402),
        ]
        deadline = self.evaluator.SUITE_DEADLINE_S

        def fake_monotonic():
            # suite_start and case 0's deadline check read 0; everything
            # after (case 0's timing and case 1's check) is past the
            # deadline.
            fake_monotonic.calls += 1
            return 0.0 if fake_monotonic.calls <= 2 else deadline + 10.0

        fake_monotonic.calls = 0
        self._write_rscript_shim(self._fit_shim())
        with (
            patch.object(self.evaluator, "TEST_CASES", cases),
            patch("time.monotonic", side_effect=fake_monotonic),
        ):
            result = self.evaluator.evaluate(self.program_path)

        # case 0 ran (its start check passed at t=0); case 1 hit the deadline
        errors = [t.get("error") for t in result.artifacts["test_results"]]
        self.assertIn("suite deadline exceeded", errors)
        self.assertFalse(is_failed_evaluation(result.metrics))
        for dimension in ("combined_score", "score", "outlier_robustness", "execution_time"):
            self.assertIn(dimension, result.metrics)

    def test_wrong_coefficient_count_fails_the_case(self):
        bad = (
            "import json, sys\n"
            "json.dump({'coefficients': [1.0, 2.0]}, open('results.json', 'w'))\n"
        )
        self._write_rscript_shim(bad)
        result = self.evaluator.evaluate(self.program_path)

        # Every case demands intercept + n_features coefficients (4 or 6).
        self.assertEqual(result.metrics["combined_score"], 0.0)
        self.assertTrue(is_failed_evaluation(result.metrics))
        errors = [e["error"] for e in result.artifacts["test_results"]]
        self.assertTrue(all("coefficients" in e for e in errors), errors)

    def test_exception_yields_zero_fitness(self):
        self._write_rscript_shim("import sys\nsys.exit(3)\n")
        result = self.evaluator.evaluate(self.program_path)

        self.assertEqual(result.metrics["combined_score"], 0.0)
        self.assertEqual(get_fitness_score(result.metrics), 0.0)
        self.assertTrue(is_failed_evaluation(result.metrics))
        self.assertNotIn("inf", json.dumps(result.metrics))

    def test_outer_exception_yields_zero_fitness(self):
        """A failure outside the per-case loop reaches the outer handler."""
        with patch.object(
            self.evaluator,
            "generate_regression_data",
            side_effect=RuntimeError("data generation exploded"),
        ):
            result = self.evaluator.evaluate(self.program_path)

        self.assertEqual(result.metrics["combined_score"], 0.0)
        self.assertTrue(result.metrics["error"].startswith("RuntimeError: data generation"))
        self.assertTrue(is_failed_evaluation(result.metrics))


class TestFrameworkIntegration(unittest.TestCase):
    """The framework must actually run the evaluator and admit failures."""

    @classmethod
    def setUpClass(cls):
        cls.evaluator = load_evaluator()

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(lambda: subprocess.run(["rm", "-rf", self.tmp], check=False))
        self.program_path = os.path.join(self.tmp, "program.r")
        Path(self.program_path).write_text(SEED_PROGRAM)

    def _write_rscript_shim(self, body: str) -> None:
        shim = Path(self.tmp) / "Rscript"
        shim.write_text(f"#!{sys.executable}\n" + body)
        shim.chmod(shim.stat().st_mode | stat.S_IEXEC)
        ctx = patch.dict(os.environ, {"PATH": self.tmp + os.pathsep + os.environ.get("PATH", "")})
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def test_framework_scores_the_seed_program(self):
        """End to end through the framework's Evaluator: the synchronous
        entry point must be invoked (an async def would come back as a
        coroutine and score {"error": 0.0} without R ever running)."""
        from openevolve.config import Config
        from openevolve.evaluator import Evaluator

        self._write_rscript_shim(
            "import json, re, sys\n"
            "import numpy as np\n"
            "script = open(sys.argv[1]).read()\n"
            'x_path, y_path = re.findall(r\'read\\.csv\\("([^"]+\\.csv)"\', script)\n'
            "X = np.loadtxt(x_path, delimiter=',')\n"
            "y = np.loadtxt(y_path, delimiter=',')\n"
            "A = np.hstack([np.ones((X.shape[0], 1)), X])\n"
            "coef, *_ = np.linalg.lstsq(A, y, rcond=None)\n"
            "json.dump({'coefficients': [float(c) for c in coef]},"
            " open('results.json', 'w'))\n"
        )
        config = Config()
        config.evaluator.timeout = 60
        config.evaluator.parallel_evaluations = 1
        config.evaluator.cascade_evaluation = False  # no stage functions here
        framework_evaluator = Evaluator(config.evaluator, EVALUATOR_PATH, suffix=".r")
        metrics = asyncio.run(
            framework_evaluator.evaluate_program(Path(self.program_path).read_text(), "seed-test")
        )

        self.assertNotIn("error", metrics)
        self.assertGreater(metrics.get("combined_score", 0.0), 0.0)

    @patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key-for-validation"})
    def test_failure_result_inserts_into_map_elites(self):
        """The failure metrics must carry every configured feature
        dimension or ProgramDatabase.add() raises ValueError."""
        from openevolve.config import load_config
        from openevolve.database import Program, ProgramDatabase

        config = load_config(os.path.join(EXAMPLE_DIR, "config.yaml"))
        database = ProgramDatabase(config.database)

        failure = self.evaluator._failure_result("all test cases failed", {})
        program = Program(
            id="failed-candidate",
            code="robust_regression <- function(X, y) {}",
            language="r",
            metrics=failure.metrics,
            iteration_found=0,
        )
        # Must not raise: feature dimensions all present.
        database.add(program)


if __name__ == "__main__":
    unittest.main()
