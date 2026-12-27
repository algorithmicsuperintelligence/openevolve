"""
Tests for process-based parallel controller
"""

import asyncio
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch, MagicMock
import time
from concurrent.futures import Future, ProcessPoolExecutor


def _slow_test_worker(marker_path: str) -> str:
    Path(marker_path).write_text(str(os.getpid()))
    time.sleep(5)
    return "finished"


# Set dummy API key for testing
os.environ["OPENAI_API_KEY"] = "test"

from openevolve.config import (
    Config,
    DatabaseConfig,
    EvaluatorConfig,
    LLMConfig,
    LLMModelConfig,
    PromptConfig,
)
from openevolve.database import Program, ProgramDatabase
from openevolve import process_parallel as process_parallel_module
from openevolve.process_parallel import ProcessParallelController, SerializableResult


class TestProcessParallel(unittest.TestCase):
    """Tests for process-based parallel controller"""

    def setUp(self):
        """Set up test environment"""
        self.test_dir = tempfile.mkdtemp()

        # Create test config
        self.config = Config()
        self.config.max_iterations = 10
        self.config.evaluator.parallel_evaluations = 2
        self.config.evaluator.timeout = 10
        # One island per test program so each owns its MAP-Elites cell and none is
        # displaced (MAP-Elites removes programs displaced from their cell).
        self.config.database.num_islands = 3
        self.config.database.in_memory = True
        self.config.checkpoint_interval = 5

        # Create test evaluation file
        self.eval_content = """
def evaluate(program_path):
    return {"score": 0.5, "performance": 0.6}
"""
        self.eval_file = os.path.join(self.test_dir, "evaluator.py")
        with open(self.eval_file, "w") as f:
            f.write(self.eval_content)

        # Create test database
        self.database = ProgramDatabase(self.config.database)

        # Add some test programs, one per island so each survives as its cell owner
        for i in range(3):
            program = Program(
                id=f"test_{i}",
                code=f"def func_{i}(): return {i}",
                language="python",
                metrics={"score": 0.5 + i * 0.1, "performance": 0.4 + i * 0.1},
                iteration_found=0,
            )
            self.database.add(program, target_island=i)

    def tearDown(self):
        """Clean up test environment"""
        import shutil

        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_controller_initialization(self):
        """Test that controller initializes correctly"""
        controller = ProcessParallelController(self.config, self.eval_file, self.database)

        self.assertEqual(controller.num_workers, 2)
        self.assertIsNone(controller.executor)
        self.assertIsNotNone(controller.shutdown_event)

    def test_controller_start_stop(self):
        """Test starting and stopping the controller"""
        controller = ProcessParallelController(self.config, self.eval_file, self.database)

        # Start controller
        controller.start()
        self.assertIsNotNone(controller.executor)

        # Stop controller
        controller.stop()
        self.assertIsNone(controller.executor)
        self.assertTrue(controller.shutdown_event.is_set())

    def test_shutdown_can_be_requested_during_a_check(self):
        """A signal handler can run while the same thread is inside is_set()"""
        controller = ProcessParallelController(self.config, self.eval_file, self.database)

        def interrupt(frame, event, arg):
            controller.request_shutdown()
            return interrupt

        def check():
            sys.settrace(interrupt)
            controller.shutdown_event.is_set()
            sys.settrace(None)

        thread = threading.Thread(target=check, daemon=True)
        thread.start()
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertTrue(controller.shutdown_event.is_set())

    def test_controller_stop_terminates_running_workers(self):
        """Stopping the controller does not wait for stuck process-pool work."""
        controller = ProcessParallelController(self.config, self.eval_file, self.database)
        executor = ProcessPoolExecutor(max_workers=1)
        controller.executor = executor
        marker_path = os.path.join(self.test_dir, "worker.pid")
        future = executor.submit(_slow_test_worker, marker_path)

        # A spawned worker can take seconds to start on a loaded machine; this
        # only bounds the wait for it, the timing check is on stop() below
        deadline = time.monotonic() + 30
        while not os.path.exists(marker_path) and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(os.path.exists(marker_path))
        worker_pid = int(Path(marker_path).read_text())

        started = time.monotonic()
        controller.stop()
        elapsed = time.monotonic() - started

        self.assertLess(elapsed, 1)
        self.assertIsNone(controller.executor)
        self.assertTrue(controller.shutdown_event.is_set())
        deadline = time.monotonic() + 1
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(future.done())
        with self.assertRaises(ProcessLookupError):
            os.kill(worker_pid, 0)

        # Cleanup is idempotent after the executor reference is cleared.
        controller.stop()

    def test_process_pool_shutdown_escalates_to_kill(self):
        """Workers still alive after terminate are killed before returning."""
        process = Mock()
        process.is_alive.return_value = True
        executor = Mock(spec=["_processes", "shutdown"])
        executor._processes = {123: process}

        with patch.object(
            process_parallel_module,
            "_wait_for_processes",
            side_effect=[[process], []],
        ):
            process_parallel_module._terminate_process_pool(executor)

        executor.shutdown.assert_called_once_with(wait=False, cancel_futures=True)
        process.terminate.assert_called_once_with()
        process.kill.assert_called_once_with()

    def test_database_snapshot_creation(self):
        """Test creating database snapshot for workers"""
        controller = ProcessParallelController(self.config, self.eval_file, self.database)

        snapshot = controller._create_database_snapshot()

        # Verify snapshot structure
        self.assertIn("programs", snapshot)
        self.assertIn("islands", snapshot)
        self.assertIn("current_island", snapshot)
        self.assertIn("artifacts", snapshot)

        # Verify programs are serialized
        self.assertEqual(len(snapshot["programs"]), 3)
        for pid, prog_dict in snapshot["programs"].items():
            self.assertIsInstance(prog_dict, dict)
            self.assertIn("id", prog_dict)
            self.assertIn("code", prog_dict)

    def test_run_evolution_basic(self):
        """Test basic evolution run"""

        async def run_test():
            controller = ProcessParallelController(self.config, self.eval_file, self.database)

            # Mock the executor to avoid actually spawning processes
            with patch.object(controller, "_submit_iteration") as mock_submit:
                # Create mock futures that complete immediately
                mock_future1 = MagicMock()
                mock_result1 = SerializableResult(
                    child_program_dict={
                        "id": "child_1",
                        "code": "def evolved(): return 1",
                        "language": "python",
                        "parent_id": "test_0",
                        "generation": 1,
                        "metrics": {"score": 0.7, "performance": 0.8},
                        "iteration_found": 1,
                        "metadata": {"changes": "test", "island": 0},
                    },
                    parent_id="test_0",
                    iteration_time=0.1,
                    iteration=1,
                )
                mock_future1.done.return_value = True
                mock_future1.result.return_value = mock_result1
                mock_future1.cancel.return_value = True

                mock_submit.return_value = mock_future1

                # Start controller
                controller.start()

                # Run evolution for 1 iteration
                result = await controller.run_evolution(
                    start_iteration=1, max_iterations=1, target_score=None
                )

                # Verify iteration was submitted with island_id
                mock_submit.assert_called_once_with(1, 0)

                # Verify program was added to database
                self.assertIn("child_1", self.database.programs)
                child = self.database.get("child_1")
                self.assertEqual(child.metrics["score"], 0.7)

        # Run the async test
        asyncio.run(run_test())

    def test_token_total_counts_every_llm_call(self):
        """The run's total adds the worker's calls and the novelty judge's calls in add()"""

        class NoveltyLLM:
            def take_usage(self):
                return {
                    "prompt_tokens": 100,
                    "completion_tokens": 10,
                    "total_tokens": 110,
                    "calls": 1,
                }

        self.database.novelty_llm = NoveltyLLM()

        async def run_test():
            controller = ProcessParallelController(self.config, self.eval_file, self.database)
            with patch.object(controller, "_submit_iteration") as mock_submit:
                future = MagicMock()
                future.done.return_value = True
                future.result.return_value = SerializableResult(
                    child_program_dict={
                        "id": "child_1",
                        "code": "def evolved(): return 1",
                        "language": "python",
                        "parent_id": "test_0",
                        "generation": 1,
                        "metrics": {"score": 0.7, "performance": 0.8},
                        "iteration_found": 1,
                        "metadata": {"changes": "test", "island": 0},
                    },
                    parent_id="test_0",
                    iteration_time=0.1,
                    iteration=1,
                    # Generation plus 2 evaluator feedback calls, as the worker sums them
                    token_usage={
                        "prompt_tokens": 16,
                        "completion_tokens": 10,
                        "total_tokens": 26,
                        "calls": 3,
                    },
                )
                mock_submit.return_value = future
                controller.start()
                try:
                    with self.assertLogs("openevolve.process_parallel", level="INFO") as logs:
                        await controller.run_evolution(
                            start_iteration=1, max_iterations=1, target_score=None
                        )
                finally:
                    controller.stop()
            self.assertTrue(
                any(
                    "Total LLM Token Usage (4 calls): total_tokens=136 "
                    "(prompt_tokens=116, completion_tokens=20)" in line
                    for line in logs.output
                ),
                logs.output,
            )

        asyncio.run(run_test())

    def test_checkpoint_on_improvement_only_fires_for_new_best(self):
        """Test checkpoint callback fires on improvement when interval is not reached"""

        async def run_test():
            self.config.checkpoint_on_improvement = True
            self.config.checkpoint_interval = 10000
            controller = ProcessParallelController(self.config, self.eval_file, self.database)
            checkpoint_calls = []

            with patch.object(controller, "_submit_iteration") as mock_submit:
                mock_future1 = MagicMock()
                mock_result1 = SerializableResult(
                    child_program_dict={
                        "id": "child_best",
                        "code": "def evolved(): return 1",
                        "language": "python",
                        "parent_id": "test_0",
                        "generation": 1,
                        "metrics": {"score": 1.0, "performance": 1.0},
                        "iteration_found": 1,
                        "metadata": {"changes": "improved", "island": 0},
                    },
                    parent_id="test_0",
                    iteration_time=0.1,
                    iteration=1,
                    target_island=0,
                )
                mock_future1.done.return_value = True
                mock_future1.result.return_value = mock_result1
                mock_future1.cancel.return_value = True

                mock_future2 = MagicMock()
                mock_result2 = SerializableResult(
                    child_program_dict={
                        "id": "child_not_best",
                        "code": "def evolved(): return 0",
                        "language": "python",
                        "parent_id": "test_0",
                        "generation": 1,
                        "metrics": {"score": 0.1, "performance": 0.1},
                        "iteration_found": 2,
                        "metadata": {"changes": "not improved", "island": 1},
                    },
                    parent_id="test_0",
                    iteration_time=0.1,
                    iteration=2,
                    target_island=1,
                )
                mock_future2.done.return_value = True
                mock_future2.result.return_value = mock_result2
                mock_future2.cancel.return_value = True

                mock_submit.side_effect = [mock_future1, mock_future2]

                controller.start()
                await controller.run_evolution(
                    start_iteration=1,
                    max_iterations=2,
                    target_score=None,
                    checkpoint_callback=checkpoint_calls.append,
                )
                controller.stop()

                self.assertEqual(checkpoint_calls, [1])

        asyncio.run(run_test())

    @staticmethod
    def _success(iteration):
        return SerializableResult(
            child_program_dict={
                "id": f"child_{iteration}",
                "code": f"def evolved(): return {iteration}",
                "language": "python",
                "parent_id": "test_0",
                "metrics": {"score": 0.1, "performance": 0.1},
            },
            parent_id="test_0",
            iteration=iteration,
            target_island=0,
        )

    def _run_with_outcomes(self, outcomes, max_iterations):
        """Run evolution where iteration i completes with outcomes(i); return checkpoint calls"""

        def submit(iteration, island_id=None):
            future = MagicMock()
            future.done.return_value = True
            outcome = outcomes(iteration)
            if isinstance(outcome, Exception):
                future.result.side_effect = outcome
            else:
                future.result.return_value = outcome
            return future

        async def run_test():
            controller = ProcessParallelController(self.config, self.eval_file, self.database)
            controller.executor = MagicMock()
            checkpoint_calls = []
            with patch.object(controller, "_submit_iteration", side_effect=submit):
                await controller.run_evolution(
                    start_iteration=1,
                    max_iterations=max_iterations,
                    target_score=None,
                    checkpoint_callback=checkpoint_calls.append,
                )
            return checkpoint_calls

        return asyncio.run(run_test())

    def test_checkpoint_saved_when_interval_iteration_fails(self):
        """A failed iteration on checkpoint_interval still triggers the checkpoint"""
        calls = self._run_with_outcomes(
            lambda i: (
                SerializableResult(error="No valid diffs found in response", iteration=i)
                if i == 5
                else self._success(i)
            ),
            max_iterations=7,
        )
        self.assertEqual(calls, [5])

    def test_checkpoint_saved_when_interval_iteration_raises(self):
        """An iteration whose future raises on checkpoint_interval still triggers it"""
        calls = self._run_with_outcomes(
            lambda i: RuntimeError("worker died") if i == 5 else self._success(i),
            max_iterations=7,
        )
        self.assertEqual(calls, [5])

    def test_checkpoint_saved_once_for_successful_interval_iteration(self):
        """A successful iteration on checkpoint_interval triggers exactly one checkpoint"""
        calls = self._run_with_outcomes(self._success, max_iterations=7)
        self.assertEqual(calls, [5])

    def test_request_shutdown(self):
        """Test graceful shutdown request"""
        controller = ProcessParallelController(self.config, self.eval_file, self.database)

        # Request shutdown
        controller.request_shutdown()

        # Verify shutdown event is set
        self.assertTrue(controller.shutdown_event.is_set())

    def test_serializable_result(self):
        """Test SerializableResult dataclass"""
        result = SerializableResult(
            child_program_dict={"id": "test", "code": "pass"},
            parent_id="parent",
            iteration_time=1.5,
            iteration=10,
            error=None,
        )

        # Verify attributes
        self.assertEqual(result.child_program_dict["id"], "test")
        self.assertEqual(result.parent_id, "parent")
        self.assertEqual(result.iteration_time, 1.5)
        self.assertEqual(result.iteration, 10)
        self.assertIsNone(result.error)

        # Test with error
        error_result = SerializableResult(error="Test error", iteration=5)
        self.assertEqual(error_result.error, "Test error")
        self.assertIsNone(error_result.child_program_dict)


class TestExecutorStartMethod(unittest.TestCase):
    """The evaluation pool must not fork on Linux (wedged-worker bug)"""

    def test_executor_kwargs_use_spawn_on_linux(self):
        import sys

        from openevolve.process_parallel import _executor_kwargs

        kwargs = _executor_kwargs(4, None)
        self.assertEqual(kwargs["max_workers"], 4)
        if not sys.platform.startswith("linux"):
            self.skipTest("fork-vs-spawn default is a Linux concern")
        self.assertEqual(kwargs["mp_context"].get_start_method(), "spawn")
        # the kwargs are accepted by a real executor and it runs a task
        # in a different process
        pool_kwargs = dict(kwargs)
        pool_kwargs.update(initializer=None, initargs=())
        with ProcessPoolExecutor(**pool_kwargs) as executor:
            worker_pid = executor.submit(os.getpid).result()
        self.assertNotEqual(worker_pid, os.getpid())

    def test_executor_kwargs_pass_through_max_tasks_per_child(self):
        import sys

        from openevolve.process_parallel import _executor_kwargs

        kwargs = _executor_kwargs(2, 7)
        if sys.version_info >= (3, 11):
            self.assertEqual(kwargs["max_tasks_per_child"], 7)
        else:
            self.assertNotIn("max_tasks_per_child", kwargs)


def _probe_worker_factory_result():
    """Call the custom model factory that traveled to this worker."""
    from openevolve import process_parallel as pp

    factory = pp._worker_config.llm.models[0].init_client
    assert factory is not None
    return factory(None)


def _probe_worker_log(message: str) -> str:
    import logging

    logging.getLogger("openevolve.test_probe").info(message)
    return "logged"


class TestSpawnWorkerCompatibility(unittest.TestCase):
    """Workers started via spawn must accept everything fork accepted"""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.eval_file = os.path.join(self.test_dir, "evaluator.py")
        with open(self.eval_file, "w") as f:
            f.write("def evaluate(program_path):\n    return {'score': 0.5}\n")

    def tearDown(self):
        import shutil

        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _start_controller(self, log_file=None, run_id=None):
        """Start a REAL controller so the test exercises the production
        path: start() -> _serialize_config -> cloudpickle initargs ->
        _worker_init."""
        config = Config()
        config.evaluator.parallel_evaluations = 1
        config.evaluator.timeout = 10
        config.llm.models = [LLMModelConfig(name="custom", init_client=lambda c: "SENTINEL")]
        config.logger_prefix = "expA"
        database = ProgramDatabase(config.database)
        controller = ProcessParallelController(
            config, self.eval_file, database, log_file=log_file, run_id=run_id
        )
        controller.start()
        self.addCleanup(controller.stop)
        return controller

    def test_controller_start_passes_factory_to_spawn_worker(self):
        # spawn pickles initargs with the standard pickle, which cannot
        # carry the init_client lambda; the production start() path must
        # deliver it to the worker intact and callable
        import sys

        if not sys.platform.startswith("linux"):
            self.skipTest("spawn path verified on Linux")
        controller = self._start_controller()
        assert controller.executor is not None
        self.assertEqual(
            controller.executor.submit(_probe_worker_factory_result).result(), "SENTINEL"
        )

    def test_worker_records_reach_the_run_log_with_prefix(self):
        # a spawned worker starts with a bare logging tree; worker records
        # must still reach the owning run's log file, rendered with the
        # same logger_prefix the controller applies (issue #290)
        import sys

        if not sys.platform.startswith("linux"):
            self.skipTest("spawn routing verified on Linux")
        log_file = os.path.join(self.test_dir, "run.log")
        controller = self._start_controller(log_file=log_file, run_id="run123")
        assert controller.executor is not None
        self.assertEqual(
            controller.executor.submit(_probe_worker_log, "worker-hello").result(), "logged"
        )
        with open(log_file) as f:
            content = f.read()
        self.assertIn("worker-hello", content)
        self.assertIn("expA.openevolve.test_probe", content)


class _FakeMonotonicClock:
    """Fake time.monotonic: reads a fake ``now``; only sleep() advances it, so
    exactly the idle polling passes of run_evolution move the clock forward
    (issue #676 regression tests)."""

    def __init__(self, step=10.0):
        self.now = 1000.0
        self.step = step

    def monotonic(self):
        return self.now


class _ClockSleepAsyncio:
    """asyncio facade whose sleep() advances the fake clock then delegates to
    the real asyncio.sleep, so the event loop keeps its real scheduling."""

    def __init__(self, clock, on_sleep=None):
        self._clock = clock
        self._on_sleep = on_sleep

    def __getattr__(self, name):
        return getattr(asyncio, name)

    async def sleep(self, delay):
        self._clock.now += self._clock.step
        if self._on_sleep is not None:
            self._on_sleep(self._clock)
        await asyncio.sleep(delay)


class _SpyFuture(Future):
    """Real future recording cancel() attempts (#676: cancel is expected to be
    attempted on expiry and to fail for a still-running worker)."""

    def __init__(self):
        super().__init__()
        self.cancel_attempts = 0

    def cancel(self):
        self.cancel_attempts += 1
        return super().cancel()


class TestResultTimeoutEstimate(unittest.TestCase):
    """Unit tests for the derived watchdog estimate (issue #676). Expected
    values are computed independently from the model/evaluator settings."""

    def _config(self, models, evaluator_timeout=10, **extra_llm):
        cfg = Config.from_dict({"llm": dict({"models": models}, **extra_llm)})
        cfg.evaluator.timeout = evaluator_timeout
        return cfg

    def test_empty_model_list_uses_evaluator_timeout_only(self):
        # Bare Config(): no models -> no LLM budget; one wave, one iteration.
        cfg = Config()
        cfg.evaluator.timeout = 10
        self.assertEqual(process_parallel_module.estimate_result_timeout(cfg, 1, 1, 1), 10 + 30)

    def test_default_model_budget(self):
        # Defaults 60s x (3+1) attempts + 3x5s delay = 255s; one wave with
        # two workers for two slots: 255 + 10 + 30.
        cfg = Config.from_dict({"llm": {"primary_model": "x"}})
        cfg.evaluator.timeout = 10
        self.assertEqual(
            process_parallel_module.estimate_result_timeout(cfg, 2, 1, 2), 255 + 10 + 30
        )

    def test_explicit_zero_retries_are_preserved(self):
        # retries=0 -> exactly one attempt: 60s, no retry delay.
        cfg = self._config([{"name": "m", "timeout": 60, "retries": 0, "retry_delay": 0}])
        self.assertEqual(
            process_parallel_module.estimate_result_timeout(cfg, 1, 1, 1), 60 + 10 + 30
        )

    def test_generation_uses_max_over_positive_weight_models(self):
        models = [
            {"name": "a", "timeout": 120, "retries": 1},  # 2*120 + 1*5 = 245
            {"name": "b"},  # inherits 60/3/5 = 255
            {"name": "disabled", "timeout": 999, "retries": 0, "weight": 0.0},
        ]
        cfg = self._config(models)
        self.assertEqual(
            process_parallel_module.estimate_result_timeout(cfg, 1, 1, 1), 255 + 10 + 30
        )
        # The override alone (245) wins when it is the only model.
        cfg = self._config([{"name": "a", "timeout": 120, "retries": 1}])
        self.assertEqual(
            process_parallel_module.estimate_result_timeout(cfg, 1, 1, 1), 245 + 10 + 30
        )

    def test_feedback_sums_sequential_judges(self):
        # Generation 20s (retries 0); judges 30s and 40s awaited in turn.
        cfg = self._config(
            [{"name": "g", "timeout": 20, "retries": 0, "retry_delay": 0}],
            evaluator_models=[
                {"name": "j1", "timeout": 30, "retries": 0, "retry_delay": 0},
                {"name": "j2", "timeout": 40, "retries": 0, "retry_delay": 0},
            ],
        )
        cfg.evaluator.use_llm_feedback = False
        self.assertEqual(
            process_parallel_module.estimate_result_timeout(cfg, 1, 1, 1), 20 + 10 + 30
        )
        cfg.evaluator.use_llm_feedback = True
        self.assertEqual(
            process_parallel_module.estimate_result_timeout(cfg, 1, 1, 1),
            20 + 30 + 40 + 10 + 30,
        )

    def test_feedback_with_no_judges_falls_back_to_generation_models(self):
        cfg = self._config([{"name": "g", "timeout": 20, "retries": 0, "retry_delay": 0}])
        cfg.llm.evaluator_models = []
        cfg.evaluator.use_llm_feedback = True
        # Generation 20 + judge fallback 20 + eval 10 + buffer 30.
        self.assertEqual(
            process_parallel_module.estimate_result_timeout(cfg, 1, 1, 1),
            20 + 20 + 10 + 30,
        )

    def test_novelty_check_adds_a_second_generation_budget(self):
        cfg = self._config([{"name": "g", "timeout": 20, "retries": 0, "retry_delay": 0}])
        self.assertEqual(
            process_parallel_module.estimate_result_timeout(cfg, 1, 1, 1), 20 + 10 + 30
        )
        cfg.database.embedding_model = "test-embedder"
        cfg.database.similarity_threshold = 0.5
        self.assertEqual(
            process_parallel_module.estimate_result_timeout(cfg, 1, 1, 1),
            20 + 20 + 10 + 30,
        )

    def test_queue_allowance_counts_waves(self):
        # The CI fixture numbers: 120s x (2+1) + 2x1s = 362s per model.
        cfg = self._config([{"name": "m", "timeout": 120, "retries": 2, "retry_delay": 1}])
        # Five islands, two workers, six iterations: batch_size=4,
        # batch_per_island=1, slots=5, waves=ceil(5/2)=3.
        self.assertEqual(
            process_parallel_module.estimate_result_timeout(cfg, 2, 5, 6),
            2 * 372 + 372 + 30,
        )
        # One worker: five waves.
        self.assertEqual(
            process_parallel_module.estimate_result_timeout(cfg, 1, 5, 6),
            4 * 372 + 372 + 30,
        )

    def test_result_timeout_override_validates_positive_finite(self):
        for bad in (0, -1, float("inf"), float("nan"), True, False, "31"):
            with self.assertRaises(ValueError):
                EvaluatorConfig(result_timeout=bad)
        self.assertEqual(EvaluatorConfig(result_timeout=31).result_timeout, 31)
        # The field is appended last: existing positional calls keep their meaning.
        cfg = EvaluatorConfig(10, 2)
        self.assertEqual(cfg.timeout, 10)
        self.assertEqual(cfg.max_retries, 2)
        self.assertIsNone(cfg.result_timeout)
        cfg = EvaluatorConfig(10, 0)
        self.assertEqual(cfg.max_retries, 0)
        self.assertIsNone(cfg.result_timeout)
        # from_dict goes through the same validation (booleans rejected).
        with self.assertRaises(ValueError):
            Config.from_dict({"evaluator": {"result_timeout": True}})
        self.assertEqual(
            Config.from_dict({"evaluator": {"result_timeout": 7.5}}).evaluator.result_timeout,
            7.5,
        )


class TestResultDeadlineEnforcement(unittest.TestCase):
    """The run_evolution polling loop must enforce each future's result
    deadline (issue #676): a worker stalled outside the evaluator's own
    timeout wrapper expires, releases controller-side tracking, and the run
    continues instead of waiting forever.

    With the bare Config() (no LLM models) the derived budget for this
    fixture is evaluator.timeout (1) x waves (2) + buffer (30) = 32 fake
    seconds (batch of 2 slots on 1 worker = 2 waves)."""

    BUDGET = 32.0  # derived deadline for the default fixture config

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.config = Config()
        self.config.evaluator.parallel_evaluations = 1  # a single worker slot
        self.config.evaluator.timeout = 1  # budget = 1*2 waves + 30 = 32 fake s
        self.config.database.num_islands = 1
        self.config.database.in_memory = True
        self.eval_file = os.path.join(self.test_dir, "evaluator.py")
        with open(self.eval_file, "w") as f:
            f.write("def evaluate(program_path):\n    return {'score': 0.5}\n")
        self.database = ProgramDatabase(self.config.database)
        self.database.add(
            Program(
                id="test_0",
                code="def func_0(): return 0",
                language="python",
                metrics={"score": 0.5},
                iteration_found=0,
            )
        )

    def tearDown(self):
        import shutil

        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _controller(self, tracer, island_selector=None):
        controller = ProcessParallelController(
            self.config, self.eval_file, self.database, tracer, island_selector=island_selector
        )
        # _submit_iteration is patched in every test; no real pool is needed.
        controller.executor = object()
        return controller

    @staticmethod
    def _result(iteration):
        return SerializableResult(
            child_program_dict={
                "id": f"child_{iteration}",
                "code": f"def evolved_{iteration}(): return {iteration}",
                "language": "python",
                "parent_id": "test_0",
                "generation": 1,
                "metrics": {"score": 0.7},
                "iteration_found": iteration,
                "metadata": {"changes": "test", "island": 0},
            },
            parent_id="test_0",
            iteration_time=0.1,
            iteration=iteration,
            target_island=0,
        )

    @staticmethod
    def _ready_future(iteration):
        future = _SpyFuture()
        future.set_result(TestResultDeadlineEnforcement._result(iteration))
        return future

    @staticmethod
    def _stuck_future():
        future = _SpyFuture()
        future.set_running_or_notify_cancel()  # running: cancel() cannot stop it
        return future

    def test_expired_futures_release_the_run(self):
        """Stuck iterations expire at their deadline, the run still finishes,
        and the replacement iteration gets a fresh deadline of its own."""
        events = []
        futures = {}
        submit_times = {}
        tracer = MagicMock()

        def timed_fail(iteration, error=None, **kwargs):
            events.append(("fail", iteration, clock.now))

        tracer.log_failure.side_effect = timed_fail

        def submit(iteration, island_id=None):
            events.append(("submit", iteration, clock.now))
            submit_times[iteration] = clock.now
            future = self._stuck_future() if iteration in (1, 2) else self._ready_future(iteration)
            futures[iteration] = future
            return future

        clock = _FakeMonotonicClock(step=10.0)

        async def run_test():
            controller = self._controller(tracer)
            real_add = controller.database.add

            def spy_add(program, *args, **kwargs):
                events.append(("process", program.id, clock.now))
                return real_add(program, *args, **kwargs)

            controller.database.add = spy_add
            with (
                patch.object(controller, "_submit_iteration", side_effect=submit),
                patch.object(process_parallel_module, "time", clock),
                patch.object(process_parallel_module, "asyncio", _ClockSleepAsyncio(clock)),
            ):
                await asyncio.wait_for(
                    controller.run_evolution(
                        start_iteration=1, max_iterations=3, target_score=None
                    ),
                    timeout=10,
                )
            return controller

        controller = asyncio.run(run_test())

        # Initial batch [1, 2]; iteration 3 is a replacement submitted only
        # after iteration 1 expired.
        self.assertEqual([e[1] for e in events if e[0] == "submit"], [1, 2, 3])
        # Both stuck iterations were timed out and traced; the ready
        # replacement succeeded.
        self.assertEqual([e[1] for e in events if e[0] == "fail"], [1, 2])
        self.assertEqual([e[1] for e in events if e[0] == "process"], ["child_3"])
        # No early expiry: every failure is observed at or after that
        # iteration's own deadline (submit time + budget fake seconds).
        for iteration in (1, 2):
            failed_at = next(e[2] for e in events if e[:2] == ("fail", iteration))
            self.assertGreaterEqual(failed_at - submit_times[iteration], self.BUDGET)
        # The replacement got a FRESH deadline: it succeeded even though it was
        # submitted after iteration 1's budget had already elapsed.
        self.assertGreaterEqual(submit_times[3], submit_times[1] + self.BUDGET)
        self.assertIn("child_3", self.database.programs)
        # Cancel was attempted on each stuck future and failed (still running).
        self.assertEqual(futures[1].cancel_attempts, 1)
        self.assertFalse(futures[1].cancelled())
        self.assertEqual(futures[2].cancel_attempts, 1)
        self.assertEqual(controller.completed_iterations, 3)
        self.assertEqual(controller.successful_iterations, 1)
        self.assertIn("timed out", controller.last_iteration_error)
        self.assertFalse(controller.produced_no_candidates)

    def _run_with_late_answer(self):
        """One iteration that finishes long after the derived deadline"""
        tracer = MagicMock()
        future = _SpyFuture()
        future.set_running_or_notify_cancel()
        clock = _FakeMonotonicClock(step=10.0)
        started = clock.now

        def answer_late(c):
            if not future.done() and c.now - started > 10 * self.BUDGET:
                future.set_result(self._result(1))

        async def run_test():
            controller = self._controller(tracer)
            with (
                patch.object(controller, "_submit_iteration", return_value=future),
                patch.object(process_parallel_module, "time", clock),
                patch.object(
                    process_parallel_module, "asyncio", _ClockSleepAsyncio(clock, answer_late)
                ),
            ):
                await asyncio.wait_for(
                    controller.run_evolution(
                        start_iteration=1, max_iterations=1, target_score=None
                    ),
                    timeout=10,
                )
            return controller

        return asyncio.run(run_test())

    def test_manual_mode_waits_for_a_late_answer(self):
        self.config.llm.manual_mode = True
        controller = self._run_with_late_answer()
        self.assertEqual(controller.successful_iterations, 1)
        self.assertIsNone(controller.last_iteration_error)
        self.assertIn("child_1", self.database.programs)

    def test_manual_mode_keeps_an_explicit_result_timeout(self):
        self.config.llm.manual_mode = True
        self.config.evaluator.result_timeout = 7.5
        controller = self._run_with_late_answer()
        self.assertEqual(controller.successful_iterations, 0)
        self.assertIn("timed out after 7.5s", controller.last_iteration_error)

    def test_overdue_future_is_not_starved_by_newer_completions(self):
        """An overdue future must expire before a newer ready one is
        processed, even while ready results keep arriving."""
        events = []
        pending_ready = {}
        tracer = MagicMock()

        def timed_fail(iteration, error=None, **kwargs):
            events.append(("fail", iteration))

        tracer.log_failure.side_effect = timed_fail

        def submit(iteration, island_id=None):
            events.append(("submit", iteration))
            if iteration == 1:
                return self._stuck_future()
            future = _SpyFuture()
            if iteration == 2:
                future.set_result(self._result(2))
            else:
                # iteration 3 becomes ready only after two idle polls
                pending_ready[iteration] = future
            return future

        clock = _FakeMonotonicClock(step=25.0)

        def on_sleep(c):
            if pending_ready and c.now >= 1050:
                for iteration, future in list(pending_ready.items()):
                    future.set_result(self._result(iteration))
                    del pending_ready[iteration]

        async def run_test():
            controller = self._controller(tracer)
            real_add = controller.database.add

            def spy_add(program, *args, **kwargs):
                events.append(("process", program.id))
                return real_add(program, *args, **kwargs)

            controller.database.add = spy_add
            with (
                patch.object(controller, "_submit_iteration", side_effect=submit),
                patch.object(process_parallel_module, "time", clock),
                patch.object(
                    process_parallel_module, "asyncio", _ClockSleepAsyncio(clock, on_sleep)
                ),
            ):
                await asyncio.wait_for(
                    controller.run_evolution(
                        start_iteration=1, max_iterations=3, target_score=None
                    ),
                    timeout=10,
                )
            return controller

        controller = asyncio.run(run_test())

        self.assertEqual([e[1] for e in events if e[0] == "submit"], [1, 2, 3])
        self.assertEqual([e[1] for e in events if e[0] == "fail"], [1])
        # The core starvation guard: iteration 1 expired BEFORE the ready
        # iteration 3 was processed, despite 3 having been ready since the
        # second idle poll.
        order = [(e[0], e[1]) for e in events]
        self.assertLess(order.index(("fail", 1)), order.index(("process", "child_3")))
        self.assertEqual(controller.completed_iterations, 3)
        self.assertEqual(controller.successful_iterations, 2)
        self.assertFalse(controller.produced_no_candidates)

    def _run_all_stuck_scenario(self, island_selector=None):
        """Every iteration stalls. With a one-second clock step, iterations 1
        and 2 (submitted at fake t=1000, deadline 1032) must expire at 1032,
        and the replacement iteration 3 (submitted only after an expiry, so
        at t=1032) must get a FRESH deadline and expire at 1064 - not at
        1032 (shared deadline) and never (missing/infinite deadline)."""
        self.events = []
        self.submit_times = {}
        events = self.events

        tracer = MagicMock()

        def timed_fail(iteration, error=None, **kwargs):
            events.append(("fail", iteration, self.clock.now))

        tracer.log_failure.side_effect = timed_fail

        def submit(iteration, island_id=None):
            events.append(("submit", iteration, self.clock.now))
            self.submit_times[iteration] = self.clock.now
            return self._stuck_future()

        self.clock = _FakeMonotonicClock(step=1.0)

        async def run_test():
            controller = self._controller(tracer, island_selector=island_selector)
            with (
                patch.object(controller, "_submit_iteration", side_effect=submit),
                patch.object(process_parallel_module, "time", self.clock),
                patch.object(process_parallel_module, "asyncio", _ClockSleepAsyncio(self.clock)),
            ):
                await asyncio.wait_for(
                    controller.run_evolution(
                        start_iteration=1, max_iterations=3, target_score=None
                    ),
                    timeout=10,
                )
            return controller

        return asyncio.run(run_test())

    def test_pending_replacement_gets_fresh_deadline_default_scheduler(self):
        """All-stuck run under the default scheduler: the replacement is
        submitted while its predecessors' budget has already elapsed and
        must carry a deadline of its own (#676 review: shared, infinite, or
        missing replacement deadlines all pass a done-at-submit replacement)."""
        controller = self._run_all_stuck_scenario()

        self.assertEqual([e[1] for e in self.events if e[0] == "submit"], [1, 2, 3])
        self.assertEqual(self.submit_times, {1: 1000.0, 2: 1000.0, 3: 1032.0})
        # Each stuck iteration expires exactly at its own deadline: 1 and 2
        # at 1032, the replacement 3 at 1032 + 32 = 1064.
        fail_times = {e[1]: e[2] for e in self.events if e[0] == "fail"}
        self.assertEqual(fail_times, {1: 1032.0, 2: 1032.0, 3: 1064.0})
        self.assertEqual(controller.completed_iterations, 3)
        self.assertEqual(controller.successful_iterations, 0)
        self.assertTrue(controller.produced_no_candidates)
        self.assertIn("timed out", controller.last_iteration_error)

    def test_pending_replacement_gets_fresh_deadline_custom_selector(self):
        """Same all-stuck scenario through the custom island-selector
        replacement path."""
        # The controller calls the selector object itself with an
        # IslandSelectionContext; keep it a plain callable returning island 0.
        selector = MagicMock(return_value=0)
        controller = self._run_all_stuck_scenario(island_selector=selector)

        self.assertEqual([e[1] for e in self.events if e[0] == "submit"], [1, 2, 3])
        self.assertEqual(self.submit_times, {1: 1000.0, 2: 1000.0, 3: 1032.0})
        fail_times = {e[1]: e[2] for e in self.events if e[0] == "fail"}
        self.assertEqual(fail_times, {1: 1032.0, 2: 1032.0, 3: 1064.0})
        # The selector placed every submission (and saw its context).
        self.assertEqual(selector.call_count, 3)
        self.assertEqual(controller.completed_iterations, 3)
        self.assertEqual(controller.successful_iterations, 0)
        self.assertTrue(controller.produced_no_candidates)

    def test_deadline_covers_llm_retry_budget_on_both_sides(self):
        """With a default generation model (60s x 4 attempts + 3x5s = 255s),
        evaluator timeout 10s and one wave, the derived deadline is 295s.
        A future that finishes at fake t=100s (well past the old 40s budget)
        must be processed normally; a separate running future must expire
        exactly at 295s and not before."""
        self.config.evaluator.timeout = 10
        self.config.evaluator.parallel_evaluations = 2
        cfg = Config.from_dict({"llm": {"primary_model": "x"}})
        self.config.llm = cfg.llm
        # 2 workers, 1 island, 2 iterations -> batch 2 slots, waves=1.
        self.assertEqual(
            process_parallel_module.estimate_result_timeout(self.config, 2, 1, 2),
            255 + 10 + 30,
        )
        events = []
        tracer = MagicMock()
        tracer.log_failure.side_effect = lambda iteration, error=None, **kw: events.append(
            ("fail", iteration, clock.now)
        )
        futures = {}
        clock = _FakeMonotonicClock(step=5.0)

        def submit(iteration, island_id=None):
            events.append(("submit", iteration, clock.now))
            future = self._stuck_future()
            futures[iteration] = future
            return future

        def on_sleep(c):
            # iteration 1 becomes ready at fake t=1100 (100s after submit)
            if 1 in futures and not futures[1].done() and c.now >= 1100:
                futures[1].set_result(self._result(1))

        async def run_test():
            controller = self._controller(tracer)
            real_add = controller.database.add

            def spy_add(program, *args, **kwargs):
                events.append(("process", program.id, clock.now))
                return real_add(program, *args, **kwargs)

            controller.database.add = spy_add
            with (
                patch.object(controller, "_submit_iteration", side_effect=submit),
                patch.object(process_parallel_module, "time", clock),
                patch.object(
                    process_parallel_module, "asyncio", _ClockSleepAsyncio(clock, on_sleep)
                ),
            ):
                await asyncio.wait_for(
                    controller.run_evolution(
                        start_iteration=1, max_iterations=2, target_score=None
                    ),
                    timeout=20,
                )
            return controller

        controller = asyncio.run(run_test())

        # The slow-but-legitimate iteration 1 completed and was processed.
        processed = [e for e in events if e[0] == "process"]
        self.assertEqual([e[1] for e in processed], ["child_1"])
        self.assertGreaterEqual(processed[0][2], 1100.0)
        # The still-running iteration 2 expired exactly at 1000 + 295.
        fails = [e for e in events if e[0] == "fail"]
        self.assertEqual(fails, [("fail", 2, 1295.0)])
        self.assertEqual(controller.completed_iterations, 2)
        self.assertEqual(controller.successful_iterations, 1)

    def _run_queue_depth_scenario(self, island_selector=None):
        """Five islands, two workers, six iterations: batch_per_island=1,
        slots=5, waves=ceil(5/2)=3 -> queue allowance 2 x iteration budget.
        With the bare fixture (budget 1s per iteration): deadline = 33s.
        All five initial futures expire together at 1033; the sixth (the
        replacement submitted at 1033) expires at 1066."""
        self.config.database.num_islands = 5
        self.config.evaluator.parallel_evaluations = 2
        # Seed one program per island so the database is consistent.
        for i in range(1, 5):
            self.database.add(
                Program(
                    id=f"test_{i}",
                    code=f"def func_{i}(): return {i}",
                    language="python",
                    metrics={"score": 0.5},
                    iteration_found=0,
                ),
                target_island=i,
            )
        self.events = []
        self.clock = _FakeMonotonicClock(step=1.0)
        events = self.events
        tracer = MagicMock()
        tracer.log_failure.side_effect = lambda iteration, error=None, **kw: events.append(
            ("fail", iteration, self.clock.now)
        )

        def submit(iteration, island_id=None):
            events.append(("submit", iteration, self.clock.now))
            return self._stuck_future()

        async def run_test():
            controller = self._controller(tracer, island_selector=island_selector)
            with (
                patch.object(controller, "_submit_iteration", side_effect=submit),
                patch.object(process_parallel_module, "time", self.clock),
                patch.object(process_parallel_module, "asyncio", _ClockSleepAsyncio(self.clock)),
            ):
                await asyncio.wait_for(
                    controller.run_evolution(
                        start_iteration=1, max_iterations=6, target_score=None
                    ),
                    timeout=20,
                )
            return controller

        return asyncio.run(run_test())

    def test_queue_depth_waves_default_scheduler(self):
        controller = self._run_queue_depth_scenario()
        submits = [e[1] for e in self.events if e[0] == "submit"]
        self.assertEqual(submits, [1, 2, 3, 4, 5, 6])
        fail_times = [(e[1], e[2]) for e in self.events if e[0] == "fail"]
        # Exact events: 1..5 expire at 1033 (one per pass), 6 at 1066.
        self.assertEqual(
            fail_times,
            [(1, 1033.0), (2, 1033.0), (3, 1033.0), (4, 1033.0), (5, 1033.0), (6, 1066.0)],
        )
        self.assertEqual(controller.completed_iterations, 6)
        self.assertEqual(controller.successful_iterations, 0)
        self.assertTrue(controller.produced_no_candidates)

    def test_queue_depth_waves_custom_selector(self):
        selector = MagicMock(return_value=0)
        controller = self._run_queue_depth_scenario(island_selector=selector)
        submits = [e[1] for e in self.events if e[0] == "submit"]
        self.assertEqual(submits, [1, 2, 3, 4, 5, 6])
        fail_times = [(e[1], e[2]) for e in self.events if e[0] == "fail"]
        self.assertEqual(
            fail_times,
            [(1, 1033.0), (2, 1033.0), (3, 1033.0), (4, 1033.0), (5, 1033.0), (6, 1066.0)],
        )
        # Every submission went through the selector.
        self.assertEqual(selector.call_count, 6)
        self.assertEqual(controller.completed_iterations, 6)
        self.assertEqual(controller.successful_iterations, 0)

    def test_result_timeout_override_replaces_the_derived_budget(self):
        """evaluator.result_timeout wins outright: no queue multiplier and no
        buffer on top. One worker, one island, two pending iterations (two
        waves), a 7.5s override and 0.5s clock steps: both futures must expire
        exactly at 1007.5. The old evaluator+30 formula would expire at 1031
        and a wave-multiplied override at 1015, so this distinguishes all
        three behaviors."""
        self.config.evaluator.result_timeout = 7.5
        cfg = Config.from_dict({"llm": {"primary_model": "x"}})
        self.config.llm = cfg.llm  # derived estimate would be 255 + 1 + 30 = 286
        # Derived (unused) estimate for two waves: (255 LLM + 1 eval) x 2 + 30.
        self.assertEqual(
            process_parallel_module.estimate_result_timeout(self.config, 1, 1, 2),
            256 + 256 + 30,
        )
        events = []
        tracer = MagicMock()
        tracer.log_failure.side_effect = lambda iteration, error=None, **kw: events.append(
            ("fail", iteration, clock.now)
        )
        clock = _FakeMonotonicClock(step=0.5)

        def submit(iteration, island_id=None):
            events.append(("submit", iteration, clock.now))
            return self._stuck_future()

        async def run_test():
            controller = self._controller(tracer)
            with (
                patch.object(controller, "_submit_iteration", side_effect=submit),
                patch.object(process_parallel_module, "time", clock),
                patch.object(process_parallel_module, "asyncio", _ClockSleepAsyncio(clock)),
            ):
                await asyncio.wait_for(
                    controller.run_evolution(
                        start_iteration=1, max_iterations=2, target_score=None
                    ),
                    timeout=15,
                )
            return controller

        controller = asyncio.run(run_test())
        # Two waves of one slot; the override is the whole budget (7.5s).
        self.assertEqual(
            [e for e in events if e[0] == "fail"],
            [("fail", 1, 1007.5), ("fail", 2, 1007.5)],
        )
        self.assertEqual(controller.completed_iterations, 2)
        self.assertEqual(controller.successful_iterations, 0)
        self.assertTrue(controller.produced_no_candidates)

    def test_non_finite_override_assigned_after_construction_is_rejected(self):
        """The config is mutable: a NaN override assigned directly must fail
        before the first submission instead of restoring the hang."""
        self.config.evaluator.result_timeout = float("nan")
        submissions = []

        def submit(iteration, island_id=None):
            submissions.append(iteration)
            return self._stuck_future()

        async def run_test():
            controller = self._controller(MagicMock())
            with patch.object(controller, "_submit_iteration", side_effect=submit):
                with self.assertRaises(ValueError):
                    await controller.run_evolution(
                        start_iteration=1, max_iterations=1, target_score=None
                    )

        asyncio.run(run_test())
        self.assertEqual(submissions, [])


if __name__ == "__main__":
    unittest.main()
