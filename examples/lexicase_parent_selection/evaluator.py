"""Evaluator for the epsilon-lexicase parent selection example.

Search metrics are training-only: one metric per training case
(case_00 .. case_11, lower is better) plus combined_score computed from the
training errors. The four holdout cases are evaluated separately by
``evaluate_holdout()`` AFTER the search finishes; holdout values never enter
search metrics, prompts, parent selection, inspirations, archive ordering,
or stopping conditions.
"""

import ast
import math

import numpy as np

DIM = 6
MAX_CODE_LENGTH = 4000  # Matches config.yaml
N_TRAIN = 12
N_HOLDOUT = 4
TRUE_W = np.array([1.0, -2.0, 0.5, 3.0, -1.0, 2.0])

_rng = np.random.RandomState(20261224)
A_TRAIN = _rng.randn(N_TRAIN, DIM)
A_TRAIN[8:] *= 6.0  # hard cases: large coefficient norms
B_TRAIN = A_TRAIN @ TRUE_W
A_HOLDOUT = _rng.randn(N_HOLDOUT, DIM) * 2.0
B_HOLDOUT = A_HOLDOUT @ TRUE_W


def _number(node):
    """Accept a numeric literal with at most one leading sign."""
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if not isinstance(node, ast.Constant) or type(node.value) not in (int, float):
        raise ValueError("Expected a numeric literal")
    value = sign * float(node.value)
    if not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return value


def parse_w(code):
    """Read one literal W assignment, optionally preceded by a module docstring."""
    if len(code) > MAX_CODE_LENGTH:
        raise ValueError("Candidate exceeds the example's code length limit")
    module = ast.parse(code)
    body = module.body[1:] if ast.get_docstring(module, clean=False) is not None else module.body
    if len(body) != 1 or not isinstance(body[0], ast.Assign):
        raise ValueError("Expected only a W assignment")
    targets = body[0].targets
    if len(targets) != 1 or not isinstance(targets[0], ast.Name) or targets[0].id != "W":
        raise ValueError("Expected W as the only target")
    vector = body[0].value
    if not isinstance(vector, (ast.List, ast.Tuple)) or len(vector.elts) != DIM:
        raise ValueError("Expected six literal numbers")
    return [_number(item) for item in vector.elts]


def _load_w(program_path):
    with open(program_path, "r", encoding="utf-8") as f:
        return np.asarray(parse_w(f.read(MAX_CODE_LENGTH + 1)), dtype=float)


def _errors(matrix, target, w):
    with np.errstate(over="raise", invalid="raise"):
        errors = np.abs(matrix @ w - target)
    # Some BLAS implementations return inf or NaN without raising.
    if not np.all(np.isfinite(errors)):
        raise ValueError("Non-finite prediction error")
    return errors


def train_metrics(w):
    errors = _errors(A_TRAIN, B_TRAIN, w)
    metrics = {f"case_{i:02d}": float(errors[i]) for i in range(N_TRAIN)}
    with np.errstate(over="raise", invalid="raise"):
        metrics["combined_score"] = float(1.0 / (1.0 + errors.mean()))
    return metrics


def holdout_errors(w):
    return _errors(A_HOLDOUT, B_HOLDOUT, w)


def evaluate(program_path):
    """Training metrics only — this is what the search loop sees."""
    try:
        return train_metrics(_load_w(program_path))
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
        err = holdout_errors(_load_w(program_path))
        return {f"holdout_{i:02d}": float(err[i]) for i in range(N_HOLDOUT)}
    except Exception:
        return {f"holdout_{i:02d}": 1e6 for i in range(N_HOLDOUT)}


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "initial_program.py"
    print(evaluate(path))
    print(evaluate_holdout(path))
