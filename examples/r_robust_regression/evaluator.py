"""
Evaluator for R robust regression example

The candidate R program never sees the evaluation targets. For each test
case it receives the outlier-contaminated training data (X_train, y_train)
and must return fitted coefficients; the evaluator scores those
coefficients on a clean held-out split (X_test, y_test) and against the
true coefficients, all in Python outside the candidate (issue #631). This
closes the label-memorization shortcut of the previous protocol, where
the candidate was handed the very y it was scored on.

``evaluate()`` is deliberately synchronous: the framework invokes
evaluator entry points as blocking functions, so an ``async def`` here
would return a coroutine that never scores anything.
"""

import json
import os
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, Tuple

import numpy as np

from openevolve.evaluation_result import EvaluationResult

# Cases: (n_samples, n_features, outlier_fraction, noise, seed)
TEST_CASES = [
    (100, 3, 0.0, 0.1, 101),
    (100, 3, 0.1, 0.1, 102),
    (100, 3, 0.2, 0.1, 103),
    (200, 5, 0.15, 0.2, 104),
]

# Per-case R timeout, and a whole-suite deadline strictly below the
# framework's evaluator timeout (config.yaml sets 150s): if the framework
# times out first it substitutes {"error": 0.0, "timeout": True}, which
# lacks the MAP-Elites feature dimensions and breaks database insertion.
PER_CASE_TIMEOUT_S = 30
SUITE_DEADLINE_S = 120


def _r_string(path: str) -> str:
    """Quote a path for an R double-quoted string.

    Backslashes are turned into forward slashes, which R accepts on Windows,
    so a path such as C:\\Users\\... is not treated as an escape sequence.
    """
    text = os.fspath(path).replace("\\", "/")
    return '"' + text.replace('"', '\\"') + '"'


def _r_runner_script(program_path: str, x_train_path: str, y_train_path: str) -> str:
    """Build the R script that fits the candidate on the training split.

    Only the training data is loaded here. The held-out evaluation split
    never reaches R, so a candidate cannot see the targets it is scored
    against.
    """
    return f"""
# Source the program
source({_r_string(program_path)})

# Load TRAINING data (the evaluation split stays in Python)
X <- as.matrix(read.csv({_r_string(x_train_path)}, header=FALSE))
y <- as.vector(as.matrix(read.csv({_r_string(y_train_path)}, header=FALSE)))

# Fit (timed by the evaluator around this whole script)
fit <- robust_regression(X, y)

coefficients <- as.numeric(fit$coefficients)

# Save results
write(jsonlite::toJSON(
  list(coefficients = coefficients),
  auto_unbox = TRUE, digits = 10
), "results.json")
"""


def generate_regression_data(
    n_samples: int = 100,
    n_features: int = 3,
    outlier_fraction: float = 0.1,
    noise: float = 0.1,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a regression case: outlier-contaminated train split + clean
    held-out evaluation split.

    Returns (X_train, y_train, X_test, y_test, true_coeffs). Only y_train
    carries outlier contamination; the held-out split is clean so that
    held-out error measures resistance to training outliers.
    """
    rng = np.random.RandomState(seed)

    true_coeffs = rng.randn(n_features + 1)  # +1 for intercept

    X_train = rng.randn(n_samples, n_features)
    y_train = true_coeffs[0] + X_train @ true_coeffs[1:] + noise * rng.randn(n_samples)

    n_outliers = int(n_samples * outlier_fraction)
    if n_outliers > 0:
        outlier_indices = rng.choice(n_samples, n_outliers, replace=False)
        y_train[outlier_indices] += rng.choice([-1.0, 1.0], n_outliers) * rng.uniform(
            3, 10, n_outliers
        )

    X_test = rng.randn(n_samples, n_features)
    y_test = true_coeffs[0] + X_test @ true_coeffs[1:] + noise * rng.randn(n_samples)

    return X_train, y_train, X_test, y_test, true_coeffs


def _held_out_metrics(
    coefficients: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, true_coeffs: np.ndarray
) -> Dict[str, float]:
    """Score a fitted coefficient vector on the clean held-out split."""
    predictions = coefficients[0] + X_test @ coefficients[1:]
    residuals = y_test - predictions

    mse = float(np.mean(residuals**2))
    mae = float(np.mean(np.abs(residuals)))
    medae = float(np.median(np.abs(residuals)))
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y_test - np.mean(y_test)) ** 2))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    coef_scale = float(np.mean(np.abs(true_coeffs))) + 1e-12
    coef_error = float(np.mean(np.abs(coefficients - true_coeffs)) / coef_scale)

    # Held-out quality dominates; coefficient recovery rewards identifying
    # the true model rather than fitting the noise.
    case_score = (
        0.5 * max(0.0, r_squared)
        + 0.3 * (1.0 - min(coef_error, 1.0))
        + 0.2 * (1.0 - min(medae, 1.0))
    )

    return {
        "mse": mse,
        "mae": mae,
        "medae": medae,
        "r_squared": r_squared,
        "coef_error": coef_error,
        "case_score": float(case_score),
    }


def _failure_result(error: str, artifacts: Dict[str, Any]) -> EvaluationResult:
    """Failed candidates get zero fitness and a string error.

    ``combined_score: 0.0`` keeps them below every working program, and the
    string error marks the evaluation as failed without an ``inf`` sentinel
    leaking into fitness (issue #631: the old ``float("inf")`` metrics made
    crashed candidates score +inf under ``get_fitness_score``). The MAP-Elites
    feature dimensions named in config.yaml (score, outlier_robustness,
    execution_time) are all present so database insertion still works.
    """
    return EvaluationResult(
        metrics={
            "combined_score": 0.0,
            "score": 0.0,
            "outlier_robustness": 0.0,
            "execution_time": 0.0,
            "error": error,
        },
        artifacts=artifacts,
    )


def evaluate(program_path: str) -> EvaluationResult:
    """Evaluate an R robust-regression program.

    The candidate fits each case's outlier-contaminated training split and
    returns coefficients; those are scored in Python on the clean held-out
    split and against the true coefficients.
    """
    try:
        n_cases = len(TEST_CASES)
        suite_start = time.monotonic()
        total_case_score = 0.0
        total_mse = 0.0
        total_mae = 0.0
        total_medae = 0.0
        total_r_squared = 0.0
        total_coef_error = 0.0
        total_time = 0.0
        total_efficiency = 0.0  # sum over successful cases of max(0, 1 - t)
        outlier_case_r_squared = []  # held-out r^2 for outlier-contaminated cases

        artifacts: Dict[str, Any] = {"test_results": []}
        # Contaminated cases are counted from the suite definition, not
        # from successes: if every contaminated case failed there is no
        # robustness evidence, and the clean-case average must not stand
        # in for it.
        n_contaminated = sum(1 for case in TEST_CASES if case[2] > 0)

        for i, (n_samples, n_features, outlier_fraction, noise, seed) in enumerate(TEST_CASES):
            if time.monotonic() - suite_start > SUITE_DEADLINE_S:
                artifacts["test_results"].append(
                    {"test_case": i, "error": "suite deadline exceeded"}
                )
                continue
            X_train, y_train, X_test, y_test, true_coeffs = generate_regression_data(
                n_samples=n_samples,
                n_features=n_features,
                outlier_fraction=outlier_fraction,
                noise=noise,
                seed=seed,
            )

            # Each case runs in its own directory: the runner writes a fixed
            # results.json name, so a shared directory would let concurrent
            # evaluations read or delete each other's results.
            case_dir = tempfile.mkdtemp(prefix=f"r_robust_case{i}_")
            x_train_path = os.path.join(case_dir, "X_train.csv")
            y_train_path = os.path.join(case_dir, "y_train.csv")
            test_script = os.path.join(case_dir, "runner.r")
            np.savetxt(x_train_path, X_train, delimiter=",", fmt="%.10f")
            np.savetxt(y_train_path, y_train.reshape(-1, 1), delimiter=",", fmt="%.10f")
            with open(test_script, "w") as f:
                f.write(_r_runner_script(program_path, x_train_path, y_train_path))

            try:
                # Wall-clock the script from Python: the candidate must not
                # be able to shrink its own execution_time metric.
                start = time.monotonic()
                result = subprocess.run(
                    ["Rscript", test_script],
                    capture_output=True,
                    text=True,
                    timeout=PER_CASE_TIMEOUT_S,
                    cwd=case_dir,
                )
                execution_time = time.monotonic() - start

                if result.returncode != 0:
                    artifacts["test_results"].append(
                        {"test_case": i, "error": "R execution failed", "stderr": result.stderr}
                    )
                    continue

                results_path = os.path.join(case_dir, "results.json")
                if not os.path.exists(results_path):
                    artifacts["test_results"].append(
                        {"test_case": i, "error": "No results file produced"}
                    )
                    continue

                with open(results_path, "r") as f:
                    fitted = json.load(f)

                coefficients = np.asarray(fitted.get("coefficients", []), dtype=float).reshape(-1)
                if coefficients.shape[0] != n_features + 1:
                    artifacts["test_results"].append(
                        {
                            "test_case": i,
                            "error": (
                                f"Expected {n_features + 1} coefficients "
                                f"(intercept + {n_features} features), got {coefficients.shape[0]}"
                            ),
                        }
                    )
                    continue
                if not np.all(np.isfinite(coefficients)):
                    artifacts["test_results"].append(
                        {"test_case": i, "error": "Non-finite coefficients returned"}
                    )
                    continue

                metrics = _held_out_metrics(coefficients, X_test, y_test, true_coeffs)

                total_case_score += metrics["case_score"]
                total_mse += metrics["mse"]
                total_mae += metrics["mae"]
                total_medae += metrics["medae"]
                total_r_squared += max(0.0, metrics["r_squared"])
                total_coef_error += metrics["coef_error"]
                total_time += execution_time
                # Efficiency accrues per successful case and is divided by
                # the fixed suite size below: a failed case earns zero
                # bonus, so failing a slow case can never raise the score.
                total_efficiency += max(0.0, 1.0 - execution_time)
                if outlier_fraction > 0:
                    outlier_case_r_squared.append(max(0.0, metrics["r_squared"]))

                artifacts["test_results"].append(
                    {
                        "test_case": i,
                        "outlier_fraction": outlier_fraction,
                        "metrics": metrics,
                        "coefficients": coefficients.tolist(),
                        "execution_time": execution_time,
                    }
                )

            except subprocess.TimeoutExpired:
                artifacts["test_results"].append({"test_case": i, "error": "Timeout"})
            except Exception as e:
                artifacts["test_results"].append({"test_case": i, "error": str(e)})
            finally:
                shutil.rmtree(case_dir, ignore_errors=True)

        n_successful = len([r for r in artifacts["test_results"] if "error" not in r])
        if n_successful == 0:
            return _failure_result("all test cases failed", artifacts)

        # Quality scores divide by the fixed suite size: failing a hard
        # case must never raise the average of the easy ones.
        avg_case_score = total_case_score / n_cases
        avg_r_squared = total_r_squared / n_cases
        # Error diagnostics divide by the number of measured fits: a failed
        # case has no measured error and must not count as a perfect (zero)
        # error.
        avg_mse = total_mse / n_successful
        avg_mae = total_mae / n_successful
        avg_medae = total_medae / n_successful
        avg_coef_error = total_coef_error / n_successful
        avg_time = total_time / n_successful

        # Held-out r^2 on the outlier-contaminated cases measures how well
        # the fit resisted training outliers. Dividing by the fixed
        # contaminated-case count (not the survivors) means a failed
        # contaminated case can never raise the reported robustness; if
        # every contaminated case failed, there is no robustness evidence
        # and the value is 0.0.
        if n_contaminated > 0:
            outlier_robustness = float(sum(outlier_case_r_squared) / n_contaminated)
        else:
            outlier_robustness = avg_r_squared

        # Efficiency bonus: per-successful-case credit divided by the fixed
        # suite size (bounded by 0.1), Python-measured so the candidate
        # cannot fake its timing.
        efficiency_bonus = min(0.1, total_efficiency * 0.1 / n_cases)
        final_score = min(1.0, avg_case_score + efficiency_bonus)

        return EvaluationResult(
            metrics={
                # Explicit fitness: without it, get_fitness_score averages
                # the lower-is-better error metrics into the objective and
                # rewards larger errors (issue #631).
                "combined_score": float(final_score),
                "score": float(final_score),
                "mse": float(avg_mse),
                "mae": float(avg_mae),
                "medae": float(avg_medae),
                "r_squared": float(avg_r_squared),
                "coef_error": float(avg_coef_error),
                "outlier_robustness": float(outlier_robustness),
                "execution_time": float(avg_time),
            },
            artifacts=artifacts,
        )

    except Exception as e:
        return _failure_result(
            f"{type(e).__name__}: {e}", {"error": str(e), "type": "evaluation_error"}
        )


# For testing
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        result = evaluate(sys.argv[1])
        print(f"Score: {result.metrics['score']:.4f}")
        if "mse" in result.metrics:
            print(f"MSE: {result.metrics['mse']:.4f}")
            print(f"Outlier Robustness: {result.metrics['outlier_robustness']:.4f}")
        else:
            print(f"Failed: {result.metrics.get('error', 'unknown error')}")
