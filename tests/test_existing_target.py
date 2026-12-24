"""A seed or checkpoint can already satisfy target_score without a model call."""

import tempfile
import unittest
from pathlib import Path

from openevolve.config import Config
from openevolve.controller import OpenEvolve


class TestExistingTarget(unittest.IsolatedAsyncioTestCase):
    def make_controller(self, example):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = Config()
        config.evaluator.parallel_evaluations = 1
        config.checkpoint_interval = 1
        return OpenEvolve(
            str(example / "initial_program.py"),
            str(example / "evaluator.py"),
            config,
            output_dir=directory.name,
        )

    async def test_resume_at_target_keeps_the_solved_program(self):
        example = Path(__file__).resolve().parents[1] / "examples/arc_benchmark"
        checkpoint = example / "outputs/evaluation_task_0/checkpoints/checkpoint_100"
        controller = self.make_controller(example)
        best = await controller.run(iterations=1, target_score=1.0, checkpoint_path=str(checkpoint))

        self.assertEqual(best.metrics["combined_score"], 1.0)
        self.assertEqual(controller.database.last_iteration, 100)
        output = Path(controller.output_dir)
        self.assertEqual((output / "best/best_program.py").read_text(encoding="utf-8"), best.code)
        self.assertFalse((output / "checkpoints").exists())

    async def test_seed_already_above_target(self):
        example = Path(__file__).resolve().parents[1] / "examples/function_minimization"
        controller = self.make_controller(example)
        best = await controller.run(iterations=1, target_score=0.0)

        self.assertGreater(best.metrics["combined_score"], 0.0)
        self.assertEqual(best.iteration_found, 0)
        self.assertFalse((Path(controller.output_dir) / "checkpoints").exists())
