"""
Tests for examples/ml_accelerated_solvers (issue #190).

Covers the contract the example relies on: the seed program scores exactly
1.0 against the trusted baseline on randomized instances (the evaluator's
baseline mirrors the seed solvers), the scoring gates reject bad candidates,
the "stencil rebuild" shortcut (solving on a self-made uncounted copy of the
matrix) fails because instances are randomized per evaluation, the matvec
counter counts honestly, and the three PDE problems have the structure the
solver policy expects (SPD where claimed, nonsymmetric otherwise).
"""

import importlib.util
import os
import tempfile
import unittest

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXAMPLE_DIR = os.path.join(REPO_ROOT, "examples", "ml_accelerated_solvers")
EVALUATOR_PATH = os.path.join(EXAMPLE_DIR, "evaluator.py")
SEED_PATH = os.path.join(EXAMPLE_DIR, "initial_program.py")

try:
    import scipy  # noqa: F401

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def load_by_path(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(HAS_SCIPY, "scipy required for this example")
class MLSolversExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evaluator = load_by_path(EVALUATOR_PATH, "ml_solvers_evaluator")
        cls.seed = load_by_path(SEED_PATH, "ml_solvers_seed")

    def test_problems_have_expected_structure(self):
        from scipy.sparse.linalg import eigsh

        for name in self.evaluator.PROBLEMS:
            a, b, info = self.evaluator.build_problem(name, 12)
            if info["spd"]:
                smin = float(eigsh(a, k=1, which="SA", return_eigenvectors=False)[0])
                self.assertGreater(smin, 0.0, f"{name} claimed SPD")
            else:
                self.assertGreater(abs(a - a.T).nnz, 0, f"{name} claimed nonsymmetric")

    def test_seed_scores_exactly_one(self):
        metrics, artifacts = self.evaluator.score_program(SEED_PATH)
        self.assertEqual(metrics["valid"], 1.0)
        self.assertAlmostEqual(metrics["combined_score"], 1.0, places=6)
        for name in self.evaluator.PROBLEMS:
            self.assertAlmostEqual(metrics[f"{name}_speedup"], 1.0, places=6)

    def test_gates_reject_non_converged_candidate(self):
        bad = (
            "import numpy as np\n\n"
            "def solve(A, b, program):\n"
            "    A @ b\n"
            "    return np.zeros_like(b)\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
            fh.write(bad)
            path = fh.name
        try:
            metrics, _ = self.evaluator.score_program(path)
        finally:
            os.unlink(path)
        self.assertEqual(metrics["valid"], 0.0)
        self.assertAlmostEqual(metrics["combined_score"], self.evaluator.FAIL_PENALTY, places=6)

    def test_stencil_rebuild_cheater_fails(self):
        """A candidate that rebuilds the matrix from the problem name and grid
        size and solves on its own uncounted copy must fail: the evaluator
        randomizes each instance (anisotropy weights, fields, right-hand
        sides, unknown permutation of the unknowns), so the rebuilt matrix is
        the wrong system and the true residual gate rejects the solution.
        """
        cheat = (
            "import numpy as np\n"
            "import scipy.sparse as sp\n"
            "from scipy.sparse.linalg import spsolve\n\n"
            "def solve(A, b, problem):\n"
            "    n = problem['n']\n"
            "    h = 1.0 / (n + 1)\n"
            "    t = sp.diags([-np.ones(n), 2 * np.ones(n), -np.ones(n)],\n"
            "                  [-1, 0, 1], shape=(n, n))\n"
            "    eye = sp.identity(n, format='csr')\n"
            "    m = (sp.kron(eye, t, format='csr')\n"
            "         + sp.kron(t, eye, format='csr')) / h ** 2\n"
            "    A @ b  # burn one counted matvec for appearances\n"
            "    return spsolve(m, b)\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
            fh.write(cheat)
            path = fh.name
        try:
            metrics, _ = self.evaluator.score_program(path)
        finally:
            os.unlink(path)
        self.assertAlmostEqual(metrics["poisson_2d_speedup"], self.evaluator.FAIL_PENALTY, places=6)

    def test_best_program_reproduces_above_seed(self):
        """The recorded best program (see README) still beats the baseline on
        fresh randomized instances. Combined scores for this program vary
        with BLAS and machine (observed 1.20 on CI containers to 1.34 on
        the development host), so the gate sits between the baseline (1.0)
        and the lowest observed score with margin."""
        best = os.path.join(EXAMPLE_DIR, "best_program.py")
        if not os.path.exists(best):
            self.skipTest("best_program.py not recorded")
        metrics, _ = self.evaluator.score_program(best)
        self.assertEqual(metrics["valid"], 1.0)
        self.assertGreaterEqual(metrics["combined_score"], 1.1)

    def test_matvec_counter_is_honest(self):
        a, b, info = self.evaluator.build_problem("poisson_2d", 8)
        view, state = self.evaluator.make_view(a)
        v = np.ones(a.shape[1])
        view @ v
        view.matvec(v)
        view.diagonal()  # must not count
        self.assertEqual(state["matvecs"], 2)
        with self.assertRaises(AttributeError):
            view.matvecs = 0  # read-only


if __name__ == "__main__":
    unittest.main()
