"""Evaluator for the epsilon-lexicase parent selection example.

Scores one metric per training case (case_00 .. case_11, lower is better),
four independent holdout cases (holdout_00 .. holdout_03), and the usual
combined_score aggregate. Only the case_* metrics are listed in the
lexicase configuration; holdout metrics are never used for selection.
"""

import numpy as np

DIM = 6
N_TRAIN = 12
N_HOLDOUT = 4
TRUE_W = np.array([1.0, -2.0, 0.5, 3.0, -1.0, 2.0])

_rng = np.random.RandomState(20261224)
A_TRAIN = _rng.randn(N_TRAIN, DIM)
A_TRAIN[8:] *= 6.0  # hard cases: large coefficient norms
B_TRAIN = A_TRAIN @ TRUE_W
A_HOLDOUT = _rng.randn(N_HOLDOUT, DIM) * 2.0
B_HOLDOUT = A_HOLDOUT @ TRUE_W


def evaluate(program_path):
    try:
        with open(program_path, "r", encoding="utf-8") as f:
            code = f.read()
        namespace = {}
        exec(code, namespace)
        w = np.asarray(namespace["W"], dtype=float)
        if w.shape != (DIM,) or not np.all(np.isfinite(w)):
            raise ValueError("W must be a finite vector of length 6")
        train_err = np.abs(A_TRAIN @ w - B_TRAIN)
        holdout_err = np.abs(A_HOLDOUT @ w - B_HOLDOUT)
        metrics = {f"case_{i:02d}": float(train_err[i]) for i in range(N_TRAIN)}
        metrics.update({f"holdout_{i:02d}": float(holdout_err[i]) for i in range(N_HOLDOUT)})
        metrics["combined_score"] = float(1.0 / (1.0 + train_err.mean()))
        return metrics
    except Exception:
        metrics = {f"case_{i:02d}": 1e6 for i in range(N_TRAIN)}
        metrics.update({f"holdout_{i:02d}": 1e6 for i in range(N_HOLDOUT)})
        metrics["combined_score"] = 0.0
        return metrics


if __name__ == "__main__":
    import sys

    print(evaluate(sys.argv[1] if len(sys.argv) > 1 else "initial_program.py"))
