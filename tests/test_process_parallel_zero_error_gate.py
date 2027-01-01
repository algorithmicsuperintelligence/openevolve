"""Regression tests for numeric error=0.0 alongside valid scores in process_parallel.

is_failed_evaluation(), Evaluator, ProgramDatabase, and coevolution all treat a
numeric error=0.0 accompanied by a valid numeric score as a successful evaluation.
ProcessParallelController gates (meets_target_score, early stopping, and adaptive
bandit reward attribution) must agree with is_failed_evaluation().
"""

import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("OPENAI_API_KEY", "test")

from openevolve.config import AdaptiveEnsembleConfig, Config, LLMModelConfig
from openevolve.database import Program, ProgramDatabase
from openevolve.process_parallel import (
    ProcessParallelController,
    SerializableResult,
    _is_failed_program_metrics,
    meets_target_score,
)


class TestProcessParallelZeroErrorGate(unittest.TestCase):
    def test_meets_target_score_accepts_valid_score_with_zero_numeric_error(self):
        self.assertFalse(_is_failed_program_metrics({"combined_score": 0.95, "error": 0.0}))
        self.assertTrue(meets_target_score({"combined_score": 0.95, "error": 0.0}, 0.9))
        self.assertTrue(meets_target_score({"combined_score": -5.0, "error": 0.0}, -6.0))

    def test_true_failures_remain_rejected(self):
        for metrics in (
            {},
            {"error": 0.0},
            {"combined_score": 0.0, "timeout": True},
            {"combined_score": 0.95, "timeout": 1},
            {"combined_score": 0.0, "stage2_passed": 0.0, "error": 0.0},
            {"combined_score": 0.95, "error": 1.0},
            {"combined_score": 0.95, "error": "SyntaxError"},
            {"combined_score": 0.95, "error": True},
            {"combined_score": 0.95, "error": float("nan")},
        ):
            with self.subTest(metrics=metrics):
                self.assertTrue(_is_failed_program_metrics(metrics))
                self.assertFalse(meets_target_score(metrics, -100.0))


class TestProcessParallelControllerZeroErrorGate(unittest.IsolatedAsyncioTestCase):
    def _setup_controller(self, tmpdir: str, **cfg_overrides):
        eval_file = Path(tmpdir) / "eval.py"
        eval_file.write_text('def evaluate(path):\n    return {"combined_score": 1.0}\n')
        cfg = Config()
        cfg.llm.models = [
            LLMModelConfig(name="m1", api_key="test", weight=1.0),
            LLMModelConfig(name="m2", api_key="test", weight=1.0),
        ]
        cfg.database.in_memory = True
        cfg.database.num_islands = 1
        cfg.evaluator.cascade_evaluation = False
        cfg.evaluator.parallel_evaluations = 1
        for key, value in cfg_overrides.items():
            setattr(cfg, key, value)

        db = ProgramDatabase(cfg.database)
        db.add(Program(id="seed", code="x = 0", metrics={"combined_score": 0.1}), target_island=0)
        return ProcessParallelController(cfg, str(eval_file), db), db

    def _make_future(self, iteration: int, island_id: int, metrics: dict) -> MagicMock:
        fut = MagicMock()
        fut.done.return_value = True
        fut.cancel.return_value = True
        fut.result.return_value = SerializableResult(
            child_program_dict={
                "id": f"child_{iteration}",
                "code": f"x = {iteration}",
                "language": "python",
                "parent_id": "seed",
                "generation": iteration,
                "metrics": metrics,
                "iteration_found": iteration,
                "metadata": {"changes": "edit", "island": island_id},
            },
            parent_id="seed",
            iteration_time=0.01,
            iteration=iteration,
            target_island=island_id,
        )
        return fut

    async def test_target_score_stops_when_valid_candidate_has_zero_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            controller, db = self._setup_controller(tmpdir)

            def make_future(iteration, island_id):
                return self._make_future(
                    iteration, island_id, {"combined_score": 0.5 + 0.1 * iteration, "error": 0.0}
                )

            controller.executor = MagicMock()
            with patch.object(controller, "_submit_iteration", side_effect=make_future) as sub:
                await controller.run_evolution(
                    start_iteration=1, max_iterations=6, target_score=0.75
                )

            # Iteration 3 hits 0.8 >= 0.75 and must stop immediately (2 initial + 2 refills).
            self.assertEqual(db.last_iteration, 3)
            self.assertEqual(sub.call_count, 4)

    async def test_early_stopping_counts_valid_candidates_with_zero_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            controller, db = self._setup_controller(
                tmpdir, early_stopping_patience=2, convergence_threshold=0.01
            )

            def make_future(iteration, island_id):
                score = 0.6 if iteration == 1 else 0.6
                return self._make_future(
                    iteration, island_id, {"combined_score": score, "error": 0.0}
                )

            controller.executor = MagicMock()
            with patch.object(controller, "_submit_iteration", side_effect=make_future) as sub:
                await controller.run_evolution(
                    start_iteration=1, max_iterations=6, target_score=None
                )

            self.assertTrue(controller.early_stopping_triggered)
            self.assertEqual(db.last_iteration, 3)
            self.assertEqual(sub.call_count, 4)

    async def test_adaptive_bandit_rewards_valid_candidate_with_zero_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            adaptive = AdaptiveEnsembleConfig(strategy="discounted_ucb1", warmup_pulls_per_model=0)
            controller, _ = self._setup_controller(tmpdir)
            controller.config.llm.adaptive_ensemble = adaptive
            controller.bandit_scheduler = MagicMock()
            controller.bandit_scheduler.select_arm.return_value = 0
            controller.bandit_scheduler.update.return_value = 0.5
            controller.bandit_scheduler.config = adaptive
            controller.bandit_scheduler.model_names = ("m1", "m2")
            controller.bandit_scheduler.get_selection_probabilities.return_value = [0.5, 0.5]
            controller.bandit_scheduler.format_status.return_value = "ok"

            controller.executor = MagicMock()
            with patch.object(
                controller,
                "_submit_iteration",
                side_effect=lambda it, isl: (
                    controller._pending_bandit_info.__setitem__(it, (0, 0.1))
                    or self._make_future(it, isl, {"combined_score": 0.8, "error": 0.0})
                ),
            ):
                await controller.run_evolution(
                    start_iteration=1, max_iterations=1, target_score=None
                )

            controller.bandit_scheduler.update.assert_called_once()
            _, reward = controller.bandit_scheduler.update.call_args.args
            self.assertGreater(reward, 0.0)


if __name__ == "__main__":
    unittest.main()
