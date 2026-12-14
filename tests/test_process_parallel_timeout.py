"""
Tests for the per-iteration timeout of pending worker futures in
ProcessParallelController.run_evolution (issue #676).
"""

import asyncio
import os
import tempfile
import unittest
from concurrent.futures import Future
from unittest.mock import Mock, patch

os.environ.setdefault("OPENAI_API_KEY", "test")

from openevolve import process_parallel as process_parallel_module
from openevolve.config import Config
from openevolve.database import Program, ProgramDatabase
from openevolve.process_parallel import ProcessParallelController, SerializableResult


def _done_future(iteration):
    future = Future()
    future.set_result(
        SerializableResult(
            child_program_dict={
                "id": f"child_{iteration}",
                "code": f"def evolved(): return {iteration}",
                "language": "python",
                "parent_id": "seed",
                "generation": 1,
                "metrics": {"score": 0.7},
                "iteration_found": iteration,
                "metadata": {"changes": "test", "island": 0},
            },
            parent_id="seed",
            iteration_time=0.1,
            iteration=iteration,
        )
    )
    return future


class TestPendingFutureTimeout(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.TemporaryDirectory()
        self.config = Config()
        self.config.evaluator.parallel_evaluations = 2
        self.config.evaluator.timeout = 0.2
        self.config.database.num_islands = 1
        self.config.database.in_memory = True
        self.config.checkpoint_interval = 1000
        eval_file = os.path.join(self.test_dir.name, "evaluator.py")
        with open(eval_file, "w") as f:
            f.write("def evaluate(program_path):\n    return {'score': 0.5}\n")
        database = ProgramDatabase(self.config.database)
        database.add(Program(id="seed", code="def f(): return 0", metrics={"score": 0.5}))
        self.controller = ProcessParallelController(self.config, eval_file, database)
        # run_evolution only checks that a pool exists; futures come from _submit_iteration.
        self.controller.executor = Mock()

    def tearDown(self):
        self.test_dir.cleanup()

    def _run(self, futures, max_iterations=2):
        async def run():
            with patch.object(process_parallel_module, "_ITERATION_TIMEOUT_BUFFER_SECONDS", 0):
                with patch.object(self.controller, "_submit_iteration", side_effect=futures):
                    await asyncio.wait_for(
                        self.controller.run_evolution(
                            start_iteration=1, max_iterations=max_iterations
                        ),
                        timeout=5,
                    )

        asyncio.run(run())

    def test_stuck_running_future_times_out(self):
        """A worker that never finishes is timed out instead of stalling the run."""
        stuck = Future()
        stuck.set_running_or_notify_cancel()

        with self.assertLogs("openevolve.process_parallel", level="ERROR") as logs:
            self._run([stuck, _done_future(2)])

        self.assertEqual(self.controller.completed_iterations, 2)
        self.assertEqual(self.controller.successful_iterations, 1)
        self.assertIn("timed out", self.controller.last_iteration_error)
        self.assertTrue(any("Iteration 1 timed out" in line for line in logs.output))
        self.assertIn("child_2", self.controller.database.programs)

    def test_queued_future_is_not_timed_out(self):
        """The timeout only counts time a future has been running, not time in the queue."""
        queued = Future()

        async def start_later():
            # Stay queued well past the timeout, then run and finish quickly.
            await asyncio.sleep(0.5)
            queued.set_running_or_notify_cancel()
            queued.set_result(_done_future(1).result())

        def submit(iteration, island_id):
            if iteration == 1:
                asyncio.get_running_loop().create_task(start_later())
                return queued
            return _done_future(iteration)

        async def run():
            with patch.object(process_parallel_module, "_ITERATION_TIMEOUT_BUFFER_SECONDS", 0):
                with patch.object(self.controller, "_submit_iteration", side_effect=submit):
                    await asyncio.wait_for(
                        self.controller.run_evolution(start_iteration=1, max_iterations=2),
                        timeout=5,
                    )

        asyncio.run(run())

        self.assertEqual(self.controller.completed_iterations, 2)
        self.assertEqual(self.controller.successful_iterations, 2)
        self.assertIsNone(self.controller.last_iteration_error)


if __name__ == "__main__":
    unittest.main()
