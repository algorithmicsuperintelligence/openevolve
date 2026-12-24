"""Regression tests: the lexicase example must not leak holdout data into search.

Covers the example evaluator contract (train-only search metrics, separate
post-hoc holdout evaluation), real spawned-worker prompt capture through the
parallel controller, search invariance under changed holdout data, and the
demo's top-level seed wiring.
"""

import importlib.util
import os
import tempfile
import unittest
import uuid
from pathlib import Path

os.environ.setdefault("OPENAI_API_KEY", "test-key-for-unit-tests")

from openevolve.config import Config, LLMModelConfig, LexicaseCase
from openevolve.database import Program, ProgramDatabase
from openevolve.process_parallel import ProcessParallelController

EXAMPLE_DIR = Path(__file__).resolve().parent.parent / "examples" / "lexicase_parent_selection"


def load_example_module(name):
    spec = importlib.util.spec_from_file_location(
        f"lexicase_example_{name}", EXAMPLE_DIR / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakePromptModel:
    """Local stand-in model: records nothing, returns a valid full rewrite.

    Defined at module level so cloudpickle can carry it to spawned workers by
    reference; the worker asserts the nested lexicase config arrived typed.
    """

    def __init__(self, config):
        self.name = "fake"

    async def generate_with_context(self, *args, **kw):
        import multiprocessing as mp

        import openevolve.process_parallel as pp

        from openevolve.config import LexicaseSelectionConfig

        lex = pp._worker_config.database.lexicase_selection
        assert isinstance(lex, LexicaseSelectionConfig)
        assert all(isinstance(c, LexicaseCase) for c in lex.cases)
        assert len(lex.cases) == 12 and lex.seed == 42
        assert mp.get_start_method() == "spawn"
        nonce = uuid.uuid4().hex[:8]
        return (
            "```python\n# EVOLVE-BLOCK-START\nW = [1, 2, 3, 4, 5, 6]  # "
            + nonce
            + "\n# EVOLVE-BLOCK-END\n```"
        )


class TestExampleEvaluatorHoldoutContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evaluator = load_example_module("evaluator")

    def test_evaluate_returns_train_metrics_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "program.py"
            path.write_text("W = [1.0, -2.0, 0.5, 3.0, -1.0, 2.0]\n")
            metrics = self.evaluator.evaluate(str(path))
        expected = {f"case_{i:02d}" for i in range(12)} | {"combined_score"}
        self.assertEqual(set(metrics), expected)
        self.assertFalse(any("holdout" in k for k in metrics))

    def test_evaluate_failure_path_has_no_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.py"
            path.write_text("this is not python (\n")
            metrics = self.evaluator.evaluate(str(path))
        self.assertFalse(any("holdout" in k for k in metrics))
        self.assertEqual(metrics["combined_score"], 0.0)

    def test_evaluate_holdout_is_separate_and_post_hoc(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "program.py"
            path.write_text("W = [1.0, -2.0, 0.5, 3.0, -1.0, 2.0]\n")
            holdout = self.evaluator.evaluate_holdout(str(path))
        self.assertEqual(set(holdout), {f"holdout_{i:02d}" for i in range(4)})
        self.assertTrue(all(v < 1e-9 for v in holdout.values()))

    def test_initial_program_text_mentions_no_holdout(self):
        text = (EXAMPLE_DIR / "initial_program.py").read_text()
        self.assertNotIn("holdout", text.lower())

    def test_example_config_cases_are_train_only(self):
        config = Config.from_yaml(str(EXAMPLE_DIR / "config.yaml"))
        cases = config.database.lexicase_selection.cases
        self.assertEqual([c.metric for c in cases], [f"case_{i:02d}" for i in range(12)])


class TestRealControllerPromptCapture(unittest.TestCase):
    """First and later prompts from real spawned workers must carry no holdout."""

    def test_prompts_have_no_holdout_and_keep_train_metrics(self):
        evaluator = load_example_module("evaluator")
        config = Config.from_yaml(str(EXAMPLE_DIR / "config.yaml"))
        config.llm.models = config.llm.evaluator_models = [
            LLMModelConfig(name="fake", init_client=_FakePromptModel, weight=1)
        ]
        config.language = "python"
        config.diff_based_evolution = False
        config.evaluator.parallel_evaluations = 1
        config.log_level = "WARNING"

        db = ProgramDatabase(config.database)
        initial_code = (EXAMPLE_DIR / "initial_program.py").read_text()
        db.add(
            Program(
                id="initial",
                code=initial_code,
                metrics=evaluator.evaluate(str(EXAMPLE_DIR / "initial_program.py")),
            ),
            target_island=0,
        )

        ctrl = ProcessParallelController(config, str(EXAMPLE_DIR / "evaluator.py"), db)
        ctrl.start()
        try:
            for iteration in (1, 2):
                result = ctrl._submit_iteration(iteration, 0).result(timeout=120)
                self.assertIsNone(result.error, result.error)
                prompt = result.prompt or {}
                text = prompt.get("system", "") + "\n" + prompt.get("user", "")
                self.assertNotIn("holdout", text.lower(), f"iteration {iteration} prompt leaks")
                self.assertIn("case_00", text)
                child = result.child_program_dict
                self.assertFalse(any("holdout" in k for k in child["metrics"]))
                db.add(
                    Program(
                        id=f"child_{iteration}",
                        code=child["code"],
                        metrics=child["metrics"],
                        parent_id=result.parent_id,
                        iteration_found=iteration,
                    ),
                    target_island=0,
                )
        finally:
            ctrl.stop()


class TestSearchInvariantToHoldoutData(unittest.TestCase):
    """Changing holdout data must not change the controlled search trajectory."""

    def test_demo_trajectory_unchanged_when_holdout_changes(self):
        demo = load_example_module("offline_demo")
        import asyncio

        import numpy as np

        baseline = asyncio.run(demo.run_one("mad", 1, 60))
        other_a = np.eye(6) * 3.0
        other_b = np.zeros(6)
        original_a = demo._evaluator.A_HOLDOUT
        original_b = demo._evaluator.B_HOLDOUT
        try:
            demo._evaluator.A_HOLDOUT = other_a
            demo._evaluator.B_HOLDOUT = other_b
            perturbed = asyncio.run(demo.run_one("mad", 1, 60))
        finally:
            demo._evaluator.A_HOLDOUT = original_a
            demo._evaluator.B_HOLDOUT = original_b

        for key in ("train", "hard", "best_code"):
            self.assertEqual(baseline[key], perturbed[key], key)

        # The initial program gets a fresh uuid4 per run; normalize it away so
        # the comparison covers the search trajectory, not ID entropy.
        def normalize(parents):
            return tuple(
                (it, island, pid if pid.startswith("child_") else "initial")
                for it, island, pid in parents
            )

        self.assertEqual(normalize(baseline["parents"]), normalize(perturbed["parents"]))
        self.assertNotEqual(baseline["holdout"], perturbed["holdout"])

    def test_demo_sets_top_level_random_seed(self):
        demo = load_example_module("offline_demo")
        for arm in ("default", "fixed", "mad"):
            config = demo.build_config(arm, 5, 10)
            self.assertEqual(config.random_seed, 5)


if __name__ == "__main__":
    unittest.main()
