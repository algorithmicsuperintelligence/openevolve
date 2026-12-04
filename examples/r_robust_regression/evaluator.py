"""
Evaluator for R robust regression example
"""

import asyncio
import json
import math
import os
import subprocess
import tempfile
from typing import Any, Dict, Tuple

import numpy as np

from openevolve.evaluation_result import EvaluationResult


def _r_string(path: str) -> str:
    """Quote a path for an R double-quoted string.

    Backslashes are turned into forward slashes, which R accepts on Windows,
    so a path such as C:\\Users\\... is not treated as an escape sequence.
    """
    text = os.fspath(path).replace("\\", "/")
    return '"' + text.replace('"', '\\"') + '"'


def _r_runner_script(program_path: str, x_path: str, y_path: str) -> str:
    """Build the R script that fits robust_regression on training CSV data."""
    return f"""
# Source the program
source({_r_string(program_path)})

# Load training data
X <- as.matrix(read.csv({_r_string(x_path)}, header=FALSE))
y <- as.vector(as.matrix(read.csv({_r_string(y_path)}, header=FALSE)))

# Time the candidate fit
start_time <- Sys.time()
fit <- robust_regression(X, y)
end_time <- Sys.time()
exec_time <- as.numeric(end_time - start_time, units="secs")

# Export only fitted coefficients and execution time; evaluator computes metrics on held-out data
output <- list(
  coefficients = as.numeric(fit$coefficients),
  execution_time = exec_time
)

# Save results
write(jsonlite::toJSON(output, auto_unbox=TRUE), "results.json")
"""


def _failure_result(error: str, artifacts: Dict[str, Any]) -> EvaluationResult:
    """Return a bounded, finite failure result that never outranks valid runs."""
    return EvaluationResult(
        metrics={
            "combined_score": 0.0,
            "score": 0.0,
            "mse": 0.0,
            "mae": 0.0,
            "medae": 0.0,
            "r_squared": 0.0,
            "outlier_robustness": 0.0,
            "execution_time": 0.0,
            "error": error,
        },
        artifacts=artifacts,
    )


def _compute_heldout_metrics(
    raw_output: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    true_coeffs: np.ndarray,
) -> Tuple[Dict[str, float] | None, str | None]:
    """Validate fitted coefficients from R and evaluate them on clean held-out data."""
    if not isinstance(raw_output, dict):
        return None, "Invalid results payload: expected JSON object"

    raw_coeffs = raw_output.get("coefficients")
    if not isinstance(raw_coeffs, list) or any(isinstance(v, bool) for v in raw_coeffs):
        return None, "Invalid or missing coefficients"

    try:
        coeffs = np.asarray(raw_coeffs, dtype=float).ravel()
    except (TypeError, ValueError):
        return None, "Non-numeric coefficients"

    expected_len = X_test.shape[1] + 1
    if coeffs.shape != (expected_len,) or not np.all(np.isfinite(coeffs)):
        return None, f"Expected {expected_len} finite coefficients, got shape {coeffs.shape}"

    raw_time = raw_output.get("execution_time", 1.0)
    if isinstance(raw_time, bool):
        return None, "Invalid execution_time"
    try:
        exec_time = float(raw_time)
    except (TypeError, ValueError):
        return None, "Non-numeric execution_time"
    if not math.isfinite(exec_time) or exec_time < 0.0:
        return None, "Non-finite or negative execution_time"

    y_pred = coeffs[0] + X_test @ coeffs[1:]
    residuals = y_test - y_pred

    mse = float(np.mean(residuals**2))
    mae = float(np.mean(np.abs(residuals)))
    medae = float(np.median(np.abs(residuals)))
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y_test - np.mean(y_test)) ** 2))
    r_squared = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0.0 else 0.0
    coeff_rmse = float(np.sqrt(np.mean((coeffs - true_coeffs) ** 2)))
    outlier_robustness = float(1.0 / (1.0 + coeff_rmse))

    metrics = {
        "mse": mse,
        "mae": mae,
        "medae": medae,
        "r_squared": r_squared,
        "outlier_robustness": outlier_robustness,
        "execution_time": exec_time,
    }
    if not all(math.isfinite(v) for v in metrics.values()):
        return None, "Non-finite evaluation metrics"
    return metrics, None


async def evaluate(program_path: str) -> EvaluationResult:
    """
    Evaluate an R program implementing robust regression.

    Fits the candidate on outlier-corrupted training splits and evaluates the
    recovered coefficients in Python on clean held-out test splits to measure:
    - Accuracy (MSE, MAE, MedAE, R-squared)
    - Robustness to outliers (coefficient recovery on corrupted training splits)
    - Computational efficiency
    """
    try:
        # Case configs: (n_samples, n_features, outlier_fraction, noise)
        case_configs = [
            (100, 3, 0.0, 0.1),
            (100, 3, 0.1, 0.1),
            (100, 3, 0.2, 0.1),
            (200, 5, 0.15, 0.2),
        ]

        total_score = 0.0
        total_mse = 0.0
        total_mae = 0.0
        total_medae = 0.0
        total_r_squared = 0.0
        total_outlier_robustness = 0.0
        total_time = 0.0

        artifacts: Dict[str, Any] = {"test_results": []}

        for i, (n_samples, n_features, outlier_fraction, noise) in enumerate(case_configs):
            X_train, y_train, true_coeffs = generate_regression_data(
                n_samples=n_samples,
                n_features=n_features,
                outlier_fraction=outlier_fraction,
                noise=noise,
            )
            X_test, y_test = generate_heldout_data(
                true_coeffs=true_coeffs,
                n_samples=n_samples,
                n_features=n_features,
                noise=noise,
                seed=1000 + i,
            )

            # Save training data first so the R script can read the CSV paths.
            X_file = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False)
            y_file = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False)
            np.savetxt(X_file.name, X_train, delimiter=",", fmt="%.6f")
            np.savetxt(y_file.name, y_train, delimiter=",", fmt="%.6f")
            X_file.close()
            y_file.close()

            # Create a temporary R script that sources the program and fits on training data
            with tempfile.NamedTemporaryFile(mode="w", suffix=".r", delete=False) as f:
                f.write(_r_runner_script(program_path, X_file.name, y_file.name))
                test_script = f.name

            # Run the R script
            try:
                result = subprocess.run(
                    ["Rscript", test_script],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    cwd=os.path.dirname(test_script),
                )

                if result.returncode != 0:
                    artifacts["test_results"].append(
                        {"test_case": i, "error": "R execution failed", "stderr": result.stderr}
                    )
                    continue

                # Read results
                results_path = os.path.join(os.path.dirname(test_script), "results.json")
                if not os.path.exists(results_path):
                    artifacts["test_results"].append(
                        {"test_case": i, "error": "No results file produced"}
                    )
                    continue

                with open(results_path, "r", encoding="utf-8") as f:
                    raw_output = json.load(f)

                metrics, err = _compute_heldout_metrics(raw_output, X_test, y_test, true_coeffs)
                if err is not None or metrics is None:
                    artifacts["test_results"].append({"test_case": i, "error": err})
                    continue

                # Calculate case score (emphasize robustness for cases with outliers)
                if outlier_fraction > 0:
                    # For cases with outliers, prioritize robust metrics
                    case_score = (
                        0.2 * (1 - min(metrics["mse"], 1))
                        + 0.3 * (1 - min(metrics["medae"], 1))
                        + 0.4 * metrics["outlier_robustness"]
                        + 0.1 * max(0.0, min(1.0, metrics["r_squared"]))
                    )
                else:
                    # For clean data, prioritize accuracy
                    case_score = (
                        0.4 * (1 - min(metrics["mse"], 1))
                        + 0.3 * (1 - min(metrics["mae"], 1))
                        + 0.2 * max(0.0, min(1.0, metrics["r_squared"]))
                        + 0.1 * metrics["outlier_robustness"]
                    )

                total_score += case_score
                total_mse += metrics["mse"]
                total_mae += metrics["mae"]
                total_medae += metrics["medae"]
                total_r_squared += max(0.0, metrics["r_squared"])
                total_outlier_robustness += metrics["outlier_robustness"]
                total_time += metrics["execution_time"]

                artifacts["test_results"].append(
                    {
                        "test_case": i,
                        "outlier_fraction": outlier_fraction,
                        "metrics": metrics,
                        "case_score": case_score,
                    }
                )

            except subprocess.TimeoutExpired:
                artifacts["test_results"].append({"test_case": i, "error": "Timeout"})
            except Exception as e:
                artifacts["test_results"].append({"test_case": i, "error": str(e)})
            finally:
                # Cleanup
                os.unlink(test_script)
                os.unlink(X_file.name)
                os.unlink(y_file.name)
                results_json = os.path.join(os.path.dirname(test_script), "results.json")
                if os.path.exists(results_json):
                    os.unlink(results_json)

        # Calculate average metrics
        n_successful = len([r for r in artifacts["test_results"] if "error" not in r])
        if n_successful == 0:
            return _failure_result("All test cases failed", artifacts)

        avg_score = total_score / n_successful
        avg_mse = total_mse / n_successful
        avg_mae = total_mae / n_successful
        avg_medae = total_medae / n_successful
        avg_r_squared = total_r_squared / n_successful
        avg_outlier_robustness = total_outlier_robustness / n_successful
        avg_time = total_time / n_successful

        # Add efficiency bonus for faster execution
        efficiency_bonus = max(0.0, 1.0 - avg_time) * 0.1
        final_score = min(1.0, max(0.0, avg_score + efficiency_bonus))

        return EvaluationResult(
            metrics={
                "combined_score": final_score,
                "score": final_score,
                "mse": avg_mse,
                "mae": avg_mae,
                "medae": avg_medae,
                "r_squared": avg_r_squared,
                "outlier_robustness": avg_outlier_robustness,
                "execution_time": avg_time,
            },
            artifacts=artifacts,
        )

    except Exception as e:
        return _failure_result(str(e), {"error": str(e), "type": "evaluation_error"})


def generate_heldout_data(
    true_coeffs: np.ndarray,
    n_samples: int = 100,
    n_features: int = 3,
    noise: float = 0.1,
    seed: int = 1000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate clean held-out test data for the given true coefficients."""
    rng = np.random.default_rng(seed)
    X_test = rng.standard_normal((n_samples, n_features))
    y_test = true_coeffs[0] + X_test @ true_coeffs[1:] + noise * rng.standard_normal(n_samples)
    return X_test, y_test


def generate_regression_data(n_samples=100, n_features=3, outlier_fraction=0.1, noise=0.1):
    """Generate synthetic regression data with outliers."""
    np.random.seed(42)

    # Generate features
    X = np.random.randn(n_samples, n_features)

    # True coefficients
    true_coeffs = np.random.randn(n_features + 1)  # +1 for intercept

    # Generate target values
    y = true_coeffs[0] + X @ true_coeffs[1:] + noise * np.random.randn(n_samples)

    # Add outliers
    n_outliers = int(n_samples * outlier_fraction)
    if n_outliers > 0:
        outlier_indices = np.random.choice(n_samples, n_outliers, replace=False)
        # Make outliers by adding large errors
        y[outlier_indices] += np.random.choice([-1, 1], n_outliers) * np.random.uniform(
            3, 10, n_outliers
        )

    return X, y, true_coeffs


# For testing
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        result = asyncio.run(evaluate(sys.argv[1]))
        print(f"Score: {result.metrics['score']:.4f}")
        print(f"MSE: {result.metrics['mse']:.4f}")
        print(f"Outlier Robustness: {result.metrics['outlier_robustness']:.4f}")
