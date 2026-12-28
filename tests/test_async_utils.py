"""Regression tests for openevolve.utils.async_utils.

The evaluator runs evaluations through TaskPool and run_in_executor; the other helpers
are exported from openevolve.utils for user code.
"""

import asyncio
import threading
import time
import unittest

from openevolve.utils.async_utils import (
    TaskPool,
    gather_with_concurrency,
    retry_async,
    run_in_executor,
    run_sync_with_timeout,
    run_with_timeout,
)


class _ConcurrencyProbe:
    """Async callable that records how many calls overlap."""

    def __init__(self, delay=0.02):
        self.delay = delay
        self.active = 0
        self.peak = 0

    async def __call__(self, value):
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(self.delay)
            return value
        finally:
            self.active -= 1


class TestRunInExecutor(unittest.IsolatedAsyncioTestCase):
    async def test_runs_sync_function_off_the_event_loop_thread(self):
        loop_thread = threading.get_ident()

        @run_in_executor
        def work(a, b=0):
            return a + b, threading.get_ident()

        result, worker_thread = await work(2, b=3)
        self.assertEqual(result, 5)
        self.assertNotEqual(worker_thread, loop_thread)

    async def test_preserves_metadata_and_propagates_exceptions(self):
        @run_in_executor
        def fail():
            """docstring"""
            raise KeyError("boom")

        self.assertEqual(fail.__name__, "fail")
        self.assertEqual(fail.__doc__, "docstring")
        with self.assertRaises(KeyError):
            await fail()


class TestRunWithTimeout(unittest.IsolatedAsyncioTestCase):
    async def test_returns_result_and_passes_arguments(self):
        async def add(a, b=0):
            return a + b

        self.assertEqual(await run_with_timeout(add, 1.0, 2, b=3), 5)

    async def test_timeout_returns_default_error_value(self):
        async def slow():
            await asyncio.sleep(1)

        start = time.monotonic()
        result = await run_with_timeout(slow, 0.02)
        self.assertEqual(result, {"error": 0.0, "timeout": True})
        self.assertLess(time.monotonic() - start, 0.5)

    async def test_timeout_returns_custom_error_value(self):
        async def slow():
            await asyncio.sleep(1)

        sentinel = object()
        self.assertIs(await run_with_timeout(slow, 0.02, timeout_error_value=sentinel), sentinel)

    async def test_timed_out_coroutine_is_cancelled(self):
        cancelled = asyncio.Event()

        async def slow():
            try:
                await asyncio.sleep(1)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        await run_with_timeout(slow, 0.02)
        self.assertTrue(cancelled.is_set())

    async def test_other_exceptions_propagate(self):
        async def fail():
            raise ValueError("bad")

        with self.assertRaises(ValueError):
            await run_with_timeout(fail, 1.0)

    async def test_default_error_value_is_fresh_each_call(self):
        async def slow():
            await asyncio.sleep(1)

        first = await run_with_timeout(slow, 0.01)
        first["mutated"] = True
        second = await run_with_timeout(slow, 0.01)
        self.assertEqual(second, {"error": 0.0, "timeout": True})


class TestRunSyncWithTimeout(unittest.IsolatedAsyncioTestCase):
    async def test_returns_result_and_passes_arguments(self):
        def mul(a, b=1):
            return a * b

        self.assertEqual(await run_sync_with_timeout(mul, 1.0, 4, b=5), 20)

    async def test_timeout_returns_error_value(self):
        release = threading.Event()

        def blocking():
            release.wait(1)

        try:
            start = time.monotonic()
            self.assertEqual(
                await run_sync_with_timeout(blocking, 0.02),
                {"error": 0.0, "timeout": True},
            )
            self.assertEqual(
                await run_sync_with_timeout(blocking, 0.02, timeout_error_value=-1), -1
            )
            self.assertLess(time.monotonic() - start, 0.5)
        finally:
            release.set()

    async def test_exceptions_propagate(self):
        def fail():
            raise RuntimeError("bad")

        with self.assertRaises(RuntimeError):
            await run_sync_with_timeout(fail, 1.0)


class TestGatherWithConcurrency(unittest.IsolatedAsyncioTestCase):
    async def test_limits_concurrency_and_preserves_order(self):
        probe = _ConcurrencyProbe()
        results = await gather_with_concurrency(2, *(probe(i) for i in range(6)))
        self.assertEqual(results, list(range(6)))
        self.assertEqual(probe.peak, 2)

    async def test_empty_input(self):
        self.assertEqual(await gather_with_concurrency(3), [])

    async def test_exception_propagates_by_default(self):
        async def fail():
            raise ValueError("bad")

        async def ok():
            return 1

        with self.assertRaises(ValueError):
            await gather_with_concurrency(2, ok(), fail())

    async def test_return_exceptions_collects_them_in_place(self):
        async def fail():
            raise ValueError("bad")

        async def ok():
            return 1

        results = await gather_with_concurrency(1, ok(), fail(), ok(), return_exceptions=True)
        self.assertEqual(results[0], 1)
        self.assertIsInstance(results[1], ValueError)
        self.assertEqual(results[2], 1)


class TestRetryAsync(unittest.IsolatedAsyncioTestCase):
    async def test_succeeds_after_transient_failures(self):
        calls = []

        async def flaky(x, y=0):
            calls.append((x, y))
            if len(calls) < 3:
                raise ConnectionError("transient")
            return x + y

        result = await retry_async(flaky, 1, y=2, retries=3, delay=0.001)
        self.assertEqual(result, 3)
        self.assertEqual(calls, [(1, 2)] * 3)

    async def test_raises_last_exception_after_all_attempts(self):
        attempts = []

        async def always_fail():
            attempts.append(1)
            raise ConnectionError(f"attempt {len(attempts)}")

        with self.assertRaises(ConnectionError) as ctx:
            await retry_async(always_fail, retries=2, delay=0.001)
        self.assertEqual(len(attempts), 3)  # first try + 2 retries
        self.assertEqual(str(ctx.exception), "attempt 3")

    async def test_zero_retries_means_single_attempt(self):
        attempts = []

        async def fail():
            attempts.append(1)
            raise ValueError("bad")

        with self.assertRaises(ValueError):
            await retry_async(fail, retries=0, delay=0.001)
        self.assertEqual(len(attempts), 1)

    async def test_unlisted_exceptions_are_not_retried(self):
        attempts = []

        async def fail():
            attempts.append(1)
            raise KeyError("not retryable")

        with self.assertRaises(KeyError):
            await retry_async(fail, retries=3, delay=0.001, exceptions=(ConnectionError,))
        self.assertEqual(len(attempts), 1)

    async def test_backoff_grows_delay(self):
        stamps = []

        async def fail():
            stamps.append(time.monotonic())
            raise ConnectionError("x")

        with self.assertRaises(ConnectionError):
            await retry_async(fail, retries=2, delay=0.02, backoff=4.0)
        first_gap = stamps[1] - stamps[0]
        second_gap = stamps[2] - stamps[1]
        self.assertGreaterEqual(first_gap, 0.015)
        self.assertGreaterEqual(second_gap, 0.06)

    async def test_returns_none_results_unchanged(self):
        async def nothing():
            return None

        self.assertIsNone(await retry_async(nothing, delay=0.001))


class TestTaskPool(unittest.IsolatedAsyncioTestCase):
    async def test_run_respects_max_concurrency(self):
        pool = TaskPool(max_concurrency=2)
        probe = _ConcurrencyProbe()
        results = await asyncio.gather(*(pool.run(probe, i) for i in range(5)))
        self.assertEqual(results, list(range(5)))
        self.assertEqual(probe.peak, 2)

    async def test_create_task_tracks_until_done_and_wait_all(self):
        pool = TaskPool(max_concurrency=3)
        probe = _ConcurrencyProbe()
        tasks = [pool.create_task(probe, value=i) for i in range(6)]
        self.assertEqual(len(pool.tasks), 6)

        await pool.wait_all()
        await asyncio.sleep(0)  # let done callbacks run

        self.assertEqual([t.result() for t in tasks], list(range(6)))
        self.assertEqual(pool.tasks, [])
        self.assertLessEqual(probe.peak, 3)

    async def test_wait_all_on_empty_pool(self):
        await TaskPool().wait_all()

    async def test_wait_all_propagates_task_exception(self):
        pool = TaskPool()

        async def fail():
            raise ValueError("bad")

        pool.create_task(fail)
        with self.assertRaises(ValueError):
            await pool.wait_all()

    async def test_cancel_all_cancels_pending_tasks(self):
        pool = TaskPool(max_concurrency=1)

        async def slow():
            await asyncio.sleep(1)

        tasks = [pool.create_task(slow) for _ in range(3)]
        await asyncio.sleep(0)

        start = time.monotonic()
        await pool.cancel_all()
        await asyncio.sleep(0)

        self.assertLess(time.monotonic() - start, 0.5)
        self.assertTrue(all(t.cancelled() for t in tasks))
        self.assertEqual(pool.tasks, [])


class TestTaskPoolConstructedOutsideLoop(unittest.TestCase):
    def test_pool_reused_across_runs_with_queued_tasks(self):
        pool = TaskPool(max_concurrency=1)
        probe = _ConcurrencyProbe()

        async def batch():
            return await asyncio.gather(*(pool.create_task(probe, i) for i in range(2)))

        for _ in range(2):
            self.assertEqual(asyncio.run(batch()), [0, 1])
        self.assertEqual(probe.peak, 1)

    def test_pool_created_before_loop_runs(self):
        pool = TaskPool(max_concurrency=2)

        async def double(x):
            return 2 * x

        async def main():
            return await asyncio.gather(*(pool.run(double, i) for i in range(4)))

        self.assertEqual(asyncio.run(main()), [0, 2, 4, 6])


if __name__ == "__main__":
    unittest.main()
