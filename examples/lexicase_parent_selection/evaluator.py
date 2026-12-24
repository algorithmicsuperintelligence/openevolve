"""Evaluator for the epsilon-lexicase parent selection example.

Search metrics are training-only: one metric per training case
(case_00 .. case_11, lower is better) plus combined_score computed from the
training errors. The four holdout cases are evaluated separately by
``evaluate_holdout()`` AFTER the search finishes; holdout values never enter
search metrics, prompts, parent selection, inspirations, archive ordering,
or stopping conditions.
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


def _load_w(program_path):
    with open(program_path, "r", encoding="utf-8") as f:
        code = f.read()
    namespace = {}
    exec(code, namespace)
    w = np.asarray(namespace["W"], dtype=float)
    if w.shape != (DIM,) or not np.all(np.isfinite(w)):
        raise ValueError("W must be a finite vector of length 6")
    return w


def evaluate(program_path):
    """Training metrics only — this is what the search loop sees."""
    try:
        w = _load_w(program_path)
        train_err = np.abs(A_TRAIN @ w - B_TRAIN)
        metrics = {f"case_{i:02d}": float(train_err[i]) for i in range(N_TRAIN)}
        metrics["combined_score"] = float(1.0 / (1.0 + train_err.mean()))
        return metrics
    except Exception:
        metrics = {f"case_{i:02d}": 1e6 for i in range(N_TRAIN)}
        metrics["combined_score"] = 0.0
        return metrics


def evaluate_holdout(program_path):
    """Post-hoc independent evaluation of a finished program.

    Call this only after the run (e.g. on the best program); its results must
    not be fed back into the database or any search decision.
    """
    try:
        w = _load_w(program_path)
        err = np.abs(A_HOLDOUT @ w - B_HOLDOUT)
        return {f"holdout_{i:02d}": float(err[i]) for i in range(N_HOLDOUT)}
    except Exception:
        return {f"holdout_{i:02d}": 1e6 for i in range(N_HOLDOUT)}


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "initial_program.py"
    print(evaluate(path))
    print(evaluate_holdout(path))
