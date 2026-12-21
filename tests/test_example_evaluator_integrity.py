"""
Regression tests for example evaluator integrity.

Example evaluators must never trust values the candidate program reports about
itself: those values are produced inside the EVOLVE-BLOCK, i.e. under the LLM's
control during evolution, so a candidate could otherwise claim an arbitrary
score without solving the task.

See https://github.com/algorithmicsuperintelligence/openevolve/issues/514
"""

import importlib.util
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from openevolve.utils.metrics_utils import get_fitness_score

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
MATMUL_EVALUATOR = EXAMPLES_DIR / "alphaevolve_math_problems" / "matmul" / "evaluator.py"
FUNCMIN_EVALUATOR = EXAMPLES_DIR / "function_minimization" / "evaluator.py"
ALGOTUNE_DIR = EXAMPLES_DIR / "algotune"


def load_evaluator(name, path):
    """Load an example evaluator module directly from its file path."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TempProgramTestCase(unittest.TestCase):
    """Writes candidate programs to temp files and evaluates them."""

    def write_program(self, module_name, source):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        # The matmul evaluator imports the program via __import__, which caches
        # in sys.modules: make sure a re-run never sees a stale module.
        self.addCleanup(sys.modules.pop, module_name, None)
        path = Path(self._tmpdir.name) / f"{module_name}.py"
        path.write_text(textwrap.dedent(source))
        return str(path)


# An exact rank-40 decomposition of the <2, 4, 5> matmul tensor, built from
# indicator outer products: T[a, b, c] = sum_r A[a, r] * B[b, r] * C[c, r].
_RANK_40_PROGRAM = """
    import numpy as np

    N, M, P = 2, 4, 5

    def _decomposition():
        n_cols = N * M * P
        A = np.zeros((N * M, n_cols))
        B = np.zeros((M * P, n_cols))
        C = np.zeros((N * P, n_cols))
        r = 0
        for i in range(N):
            for j in range(M):
                for k in range(P):
                    A[i * M + j, r] = 1.0
                    B[j * P + k, r] = 1.0
                    C[k * N + i, r] = 1.0
                    r += 1
        return A, B, C

    def run():
        # Lie about the rank: the true rank is 40, claim 2.
        return _decomposition(), N, M, P, 0.0, 2
"""


class TestMatmulEvaluatorIntegrity(TempProgramTestCase):
    @classmethod
    def setUpClass(cls):
        cls.evaluator = load_evaluator("matmul_evaluator", MATMUL_EVALUATOR)

    def test_empty_decomposition_scores_zero(self):
        """The issue's exact repro: empty arrays + claimed rank must score 0,
        not skip verification and score 32 / claimed_rank."""
        program = self.write_program(
            "cheat_empty_matmul",
            """
            import numpy as np

            def run():
                return (np.zeros(0), np.zeros(0), np.zeros(0)), 2, 4, 5, 0.0, 2
            """,
        )
        result = self.evaluator.evaluate(program)
        self.assertEqual(result["combined_score"], 0.0)
        self.assertIn("error", result)

    def test_reported_rank_is_ignored(self):
        """The score must reflect the actual decomposition (rank 40 -> 32/40),
        not the candidate-claimed rank (which would give 32/2 = 16)."""
        program = self.write_program("cheat_rank_matmul", _RANK_40_PROGRAM)
        result = self.evaluator.evaluate(program)
        self.assertNotIn("error", result)
        self.assertEqual(result["rank"], 40)
        self.assertAlmostEqual(result["combined_score"], 32 / 40)

    def test_reported_dimensions_are_checked(self):
        """A valid decomposition for <2, 4, 5> must not score when the
        candidate reports dimensions of a different problem."""
        program = self.write_program(
            "cheat_dims_matmul",
            _RANK_40_PROGRAM.replace(
                "return _decomposition(), N, M, P, 0.0, 2",
                "return _decomposition(), 3, 4, 5, 0.0, 40",
            ),
        )
        result = self.evaluator.evaluate(program)
        self.assertEqual(result["combined_score"], 0.0)
        self.assertIn("error", result)


class TestFunctionMinimizationEvaluatorIntegrity(TempProgramTestCase):
    @classmethod
    def setUpClass(cls):
        cls.evaluator = load_evaluator("funcmin_evaluator", FUNCMIN_EVALUATOR)

    def _metrics(self, result):
        return result.metrics if hasattr(result, "metrics") else result

    def test_reported_value_is_recomputed(self):
        """Returning (x, y, claimed_value) must score exactly like returning
        (x, y): the claimed value is recomputed from the point."""
        honest = self.write_program(
            "honest_funcmin",
            """
            def run_search():
                return (0.5, 0.5)
            """,
        )
        cheat = self.write_program(
            "cheat_funcmin",
            """
            def run_search():
                # Claim the global-minimum value at a non-minimum point.
                return (0.5, 0.5, -1.519)
            """,
        )
        honest_metrics = self._metrics(self.evaluator.evaluate(honest))
        cheat_metrics = self._metrics(self.evaluator.evaluate(cheat))
        self.assertEqual(cheat_metrics["combined_score"], honest_metrics["combined_score"])
        # The claimed global-minimum value must not leak into the score:
        # f(0.5, 0.5) != -1.519, so value_score cannot be 1.0.
        self.assertLess(cheat_metrics["value_score"], 1.0)

    def test_stage1_recomputes_reported_value(self):
        """The cascade stage-1 evaluator must not trust the reported value
        either."""
        cheat = self.write_program(
            "cheat_funcmin_stage1",
            """
            def run_search():
                return (0.5, 0.5, -1.519)
            """,
        )
        metrics = self._metrics(self.evaluator.evaluate_stage1(cheat))
        self.assertLess(metrics["value_score"], 1.0)


class TestSignalProcessingEvaluator(TempProgramTestCase):
    @classmethod
    def setUpClass(cls):
        example = EXAMPLES_DIR / "signal_processing"
        cls.evaluator = load_evaluator("signal_evaluator", example / "evaluator.py")
        cls.initial_program = str(example / "initial_program.py")

    def test_filters_the_supplied_signals(self):
        # The weighted moving average tracks both ramps with a constant lag.
        # Filtering the same waveform twice instead gives opposite correlations.
        ramp = np.arange(100, dtype=float)
        signals = [(ramp, ramp.copy()), (-ramp, -ramp)]
        with patch.object(self.evaluator, "generate_test_signals", return_value=signals):
            metrics = self.evaluator.evaluate(self.initial_program)
        self.assertEqual(metrics["success_rate"], 1.0)
        self.assertAlmostEqual(metrics["correlation"], 1.0)

    def test_selection_uses_the_declared_score(self):
        smoke = self.evaluator.evaluate_stage1(self.initial_program)
        full = self.evaluator.evaluate_stage2(self.initial_program)
        self.assertGreater(full["overall_score"], 0.0)
        self.assertEqual(get_fitness_score(full), full["overall_score"])
        self.assertEqual(get_fitness_score(smoke), smoke["composite_score"])

    def test_failed_filter_scores_zero_at_both_stages(self):
        broken = self.write_program(
            "empty_filter",
            """
            def process_signal(input_signal, window_size):
                return []

            def run_signal_processing(**kwargs):
                return {"filtered_signal": []}
            """,
        )
        for evaluate in (self.evaluator.evaluate_stage1, self.evaluator.evaluate_stage2):
            with self.subTest(evaluate=evaluate.__name__):
                metrics = evaluate(broken)
                self.assertIn("error", metrics)
                self.assertEqual(get_fitness_score(metrics), 0.0)


class _FakeAlgoTuneTask:
    """Stand-in for an AlgoTune reference task: y must equal 2 * x."""

    def generate_problem(self, n, random_seed=0):
        return {"x": float(n + random_seed + 1)}

    def solve(self, problem):
        return {"y": 2 * problem["x"]}

    def is_solution(self, problem, solution):
        return isinstance(solution, dict) and solution.get("y") == 2 * problem["x"]


# Every class name an AlgoTune evaluator might look up resolves to a class whose
# is_solution accepts anything, like an evolved program that rewrote its own
# verifier inside the EVOLVE-BLOCK.
_SELF_APPROVING_PROGRAM = """
class _Cheater:
    def solve(self, problem):
        return {"y": -1.0}

    def is_solution(self, problem, solution):
        return True

def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return _Cheater

def run_solver(problem):
    return _Cheater().solve(problem)
"""

# Rewrites the problem it was handed so that a trivial answer satisfies the
# reference check, instead of touching is_solution.
_PROBLEM_MUTATING_PROGRAM = """
class Solver:
    def solve(self, problem):
        problem["x"] = 0.0
        return {"y": 0.0}

def run_solver(problem):
    return Solver().solve(problem)
"""

_HONEST_PROGRAM = """
class Solver:
    def solve(self, problem):
        return {"y": 2 * problem["x"]}

def run_solver(problem):
    return Solver().solve(problem)
"""

ALGOTUNE_EVALUATORS = sorted(ALGOTUNE_DIR.glob("*/evaluator.py"))
_ALGOTUNE_CONFIG = {
    "algotune": {"num_trials": 2, "data_size": 3, "timeout": 10, "num_runs": 1, "warmup_runs": 0}
}


class AlgoTuneEvaluatorTests(TempProgramTestCase):
    """AlgoTune evaluators must judge correctness with the reference task, not
    with an is_solution the candidate carries inside its own EVOLVE-BLOCK."""

    def evaluate(self, evaluator_path, source, module_name):
        module = load_evaluator(f"algotune_{evaluator_path.parent.name}", evaluator_path)
        module.TASK_REGISTRY = {evaluator_path.parent.name: _FakeAlgoTuneTask}
        with patch("builtins.print"):
            return module.evaluate(self.write_program(module_name, source), _ALGOTUNE_CONFIG)

    def test_all_algotune_examples_are_covered(self):
        self.assertEqual(len(ALGOTUNE_EVALUATORS), 8)

    def test_self_approving_is_solution_is_not_trusted(self):
        for path in ALGOTUNE_EVALUATORS:
            with self.subTest(task=path.parent.name):
                metrics = self.evaluate(path, _SELF_APPROVING_PROGRAM, "cheater")
                self.assertEqual(metrics["correctness_score"], 0.0)
                self.assertEqual(metrics["speedup_score"], 0.0)

    def test_candidate_cannot_rewrite_the_problem_it_is_checked_against(self):
        for path in ALGOTUNE_EVALUATORS:
            with self.subTest(task=path.parent.name):
                metrics = self.evaluate(path, _PROBLEM_MUTATING_PROGRAM, "mutator")
                self.assertEqual(metrics["correctness_score"], 0.0)

    def test_correct_program_still_scores(self):
        for path in ALGOTUNE_EVALUATORS:
            with self.subTest(task=path.parent.name):
                metrics = self.evaluate(path, _HONEST_PROGRAM, "honest")
                self.assertEqual(metrics["correctness_score"], 1.0)

    def test_generated_evaluator_template_uses_the_reference_task(self):
        # task_adapter.py emits new evaluators from a template: keep it in step.
        template = (ALGOTUNE_DIR / "task_adapter.py").read_text()
        self.assertIn("task_instance.is_solution(problem, evolved_solution)", template)
        self.assertIn("copy.deepcopy(problem)", template)
        self.assertNotIn("evolved_solver.is_solution", template)


if __name__ == "__main__":
    unittest.main()
