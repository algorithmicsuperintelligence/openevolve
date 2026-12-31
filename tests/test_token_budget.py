"""Run-wide token accounting and submission limits without a process pool."""

import asyncio
import json
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from dacite.exceptions import WrongTypeError

from openevolve.config import Config, LLMModelConfig
from openevolve.controller import OpenEvolve
from openevolve.database import Program, ProgramDatabase
from openevolve.llm.ensemble import LLMEnsemble
from openevolve.process_parallel import ProcessParallelController, SerializableResult


class TestTokenBudget(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = Config()
        self.config.database.num_islands = 1
        self.config.evaluator.parallel_evaluations = 1
        self.config.max_total_tokens = 10
        self.db = ProgramDatabase(self.config.database)
        self.db.add(Program(id="seed", code="x = 0", metrics={"combined_score": 0}))
        self.pool = ProcessParallelController(self.config, "evaluate.py", self.db)
        self.pool.executor = object()

    def test_config(self):
        self.assertIsNone(Config().max_total_tokens)
        self.assertEqual(Config.from_dict({"max_total_tokens": 20}).max_total_tokens, 20)
        for value in [0, -1, False, True, 1.5, "12"]:
            with (
                self.subTest(value=value),
                self.assertRaisesRegex((ValueError, WrongTypeError), "max_total_tokens"),
            ):
                Config.from_dict({"max_total_tokens": value})

    def candidate(self, iteration, tokens, score):
        return SerializableResult(
            iteration=iteration,
            parent_id="seed",
            target_island=0,
            child_program_dict=Program(
                id=f"child_{iteration}",
                parent_id="seed",
                iteration_found=iteration,
                code=f"x = {iteration}",
                metrics={"combined_score": score},
            ).to_dict(),
            token_usage={"total_tokens": tokens, "prompt_tokens": tokens},
        )

    async def test_out_of_order_drain_and_resume(self):
        # Iteration 2 reaches both limits. Iteration 1 finishes later and wins.
        first = Future()
        second = Future()
        second.set_result(self.candidate(2, 10, 0.7))
        asyncio.get_running_loop().call_soon(first.set_result, self.candidate(1, 4, 0.9))
        self.config.checkpoint_interval = 2
        with tempfile.TemporaryDirectory() as directory:
            run = OpenEvolve.__new__(OpenEvolve)
            run.database = self.db
            run.config = self.config
            run.parallel_controller = self.pool
            run._save_checkpoint = Mock(side_effect=lambda i: self.db.save(directory, i))
            with patch.object(
                self.pool, "_submit_iteration", side_effect=[first, second]
            ) as submit:
                await run._run_evolution_with_checkpoints(1, 100, 0.7)
            self.assertEqual(submit.call_count, 2)
            self.assertEqual(self.pool.completed_iterations, 2)
            run._save_checkpoint.assert_called_once_with(2)
            self.assertEqual(self.db.best_program_id, "child_1")
            for _ in range(2):
                self.db.load(directory)
                self.assertEqual(self.db.token_usage["total_tokens"], 14)
                self.assertEqual(self.db.last_iteration, 2)
            with patch.object(self.pool, "_submit_iteration") as submit:
                for limit in (10, 14):
                    self.config.max_total_tokens = limit
                    await self.pool.run_evolution(3, 5)
                submit.assert_not_called()
                self.config.max_total_tokens = 15
                third = Future()
                third.set_result(self.candidate(3, 1, 1.0))
                submit.return_value = third
                await self.pool.run_evolution(3, 1)
                submit.assert_called_once()
                self.assertEqual(self.db.token_usage["total_tokens"], 15)

    async def test_custom_policy_failure_and_novelty_usage(self):
        self.pool.island_selector = lambda context: 0
        self.db.novelty_llm = Mock()
        self.db.novelty_llm.take_usage.return_value = {"total_tokens": 5, "calls": 1}
        first, second = Future(), Future()
        first.set_result(self.candidate(1, 5, 0.8))
        second.set_result(
            SerializableResult(error="bad diff", iteration=2, token_usage={"total_tokens": 3})
        )
        with patch.object(self.pool, "_submit_iteration", side_effect=[first, second]) as submit:
            await self.pool.run_evolution(1, 10)
        self.assertEqual(submit.call_count, 2)
        self.assertEqual(self.db.token_usage["total_tokens"], 13)
        self.assertEqual(self.db.token_usage["calls"], 3)

    def migration_pool(self, verdict):
        self.config.database.num_islands = 2
        self.config.database.migration_interval = 1
        db = ProgramDatabase(self.config.database)
        # A resident migrant won't be sent back. Only the child on island 0 migrates.
        seed = Program(id="seed", code="x = 0", embedding=[1.0], metadata={"migrant": True})
        db.add(seed, target_island=1)
        db.embedding_client = Mock()
        db.embedding_client.get_embedding.return_value = [1.0]
        db.similarity_threshold = 0.5
        judge = Mock(last_usage={"total_tokens": 5})
        judge.generate_with_context = AsyncMock(return_value=verdict)
        db.novelty_llm = LLMEnsemble([LLMModelConfig(name="judge", init_client=lambda _: judge)])
        pool = ProcessParallelController(self.config, "evaluate.py", db)
        pool.executor = object()
        return pool, judge

    async def test_migration_judge_reaches_budget_before_next_submission(self):
        pool, judge = self.migration_pool("NOVEL")
        self.config.checkpoint_interval = 1
        first, second, third = Future(), Future(), Future()
        first.set_result(self.candidate(1, 5, 0.8))
        # The in-flight child has already passed its worker's novelty check.
        child = self.candidate(2, 3, 0.9)
        child.target_island = 1
        child.child_program_dict["metadata"]["_novelty_prechecked"] = True
        asyncio.get_running_loop().call_soon(second.set_result, child)
        third.set_result(SerializableResult(iteration=3, error="bad diff"))

        with tempfile.TemporaryDirectory() as directory:
            run = OpenEvolve.__new__(OpenEvolve)
            run.config, run.database, run.parallel_controller = self.config, pool.database, pool
            run._save_checkpoint = Mock(side_effect=lambda i: pool.database.save(directory, i))
            with patch.object(
                pool, "_submit_iteration", side_effect=[first, second, third]
            ) as submit:
                await run._run_evolution_with_checkpoints(1, 3, None)
            judge.generate_with_context.assert_awaited_once()
            self.assertEqual(submit.call_count, 2)
            run._save_checkpoint.assert_called_once_with(2)
            pool.database.load(directory)
            self.assertIn("child_2", pool.database.programs)
            self.assertEqual(pool.database.token_usage["total_tokens"], 13)
            self.assertEqual(pool.database.token_usage["calls"], 3)
            novelty = pool.database.token_usage_by_source["novelty"]
            self.assertEqual(novelty["total_tokens"], 5)
            self.assertEqual(novelty["calls"], 1)
            with patch.object(pool, "_submit_iteration") as submit:
                await pool.run_evolution(3, 1)
                submit.assert_not_called()

    async def test_migration_error_keeps_reported_judge_usage(self):
        pool, judge = self.migration_pool("NOT_NOVEL")
        first = Future()
        first.set_result(self.candidate(1, 5, 0.8))
        with (
            patch.object(pool, "_submit_iteration", return_value=first),
            patch.object(
                pool.database,
                "_validate_migration_results",
                side_effect=RuntimeError("failed validation"),
            ),
        ):
            await pool.run_evolution(1, 1)

        self.assertEqual(pool.last_iteration_error, "failed validation")
        calls = judge.generate_with_context.await_count
        self.assertGreater(calls, 0)
        self.assertEqual(pool.database.token_usage["total_tokens"], 5 + calls * 5)
        self.assertEqual(pool.database.token_usage_by_source["novelty"]["calls"], calls)

    async def test_usage_by_source(self):
        self.config.max_total_tokens = None
        self.db.novelty_llm = Mock()
        self.db.novelty_llm.take_usage.return_value = {"total_tokens": 5, "calls": 1}
        first, second = Future(), Future()
        # 2 of this candidate's 9 tokens are not tagged, so they count as "other".
        tagged = self.candidate(1, 9, 0.8)
        tagged.usage_by_source = {
            "proposal": {"total_tokens": 4},
            "evaluator": {"total_tokens": 3, "calls": 1},
            "unknown": {"total_tokens": 50},
        }
        first.set_result(tagged)
        second.set_result(
            SerializableResult(
                error="bad diff",
                iteration=2,
                token_usage={"total_tokens": 3},
                usage_by_source={"proposal": {"total_tokens": 3}},
            )
        )
        with (
            patch.object(self.pool, "_submit_iteration", side_effect=[first, second]),
            self.assertLogs("openevolve.process_parallel", level="INFO") as logs,
        ):
            await self.pool.run_evolution(1, 2)
        self.assertEqual(self.db.token_usage["total_tokens"], 17)
        by_source = self.db.token_usage_by_source
        self.assertEqual(
            {k: v["total_tokens"] for k, v in by_source.items()},
            {
                "proposal": 7,
                "evaluator": 3,
                "novelty": 5,
            },
        )
        self.assertEqual(
            {k: v["calls"] for k, v in by_source.items()},
            {
                "proposal": 2,
                "evaluator": 1,
                "novelty": 1,
            },
        )
        self.assertIn(
            "Tokens by source: proposal=7, evaluator=3, novelty=5, other=2", " ".join(logs.output)
        )

    async def test_usage_by_source_survives_resume(self):
        self.db.token_usage_by_source["novelty"]["total_tokens"] = 6
        with tempfile.TemporaryDirectory() as directory:
            self.db.save(directory, 1)
            restored = ProgramDatabase(self.config.database)
            restored.load(directory)
            self.assertEqual(restored.token_usage_by_source, self.db.token_usage_by_source)
            path = Path(directory) / "metadata.json"
            metadata = json.loads(path.read_text())
            # A checkpoint saved before the split starts every counter at zero.
            del metadata["token_usage_by_source"]
            path.write_text(json.dumps(metadata))
            restored.load(directory)
            self.assertEqual(restored.token_usage_by_source["novelty"]["total_tokens"], 0)
            for invalid in (None, [], {"proposal": 3}, {"novelty": {"total_tokens": -1}}):
                metadata["token_usage_by_source"] = invalid
                path.write_text(json.dumps(metadata))
                with self.assertRaisesRegex(ValueError, "token_usage_by_source"):
                    restored.load(directory)

    async def test_timeout_during_drain(self):
        first, second = Future(), Future()
        first.set_result(
            SerializableResult(
                iteration=1,
                error="rejected",
                rejected_pre_eval=True,
                token_usage={"total_tokens": 10},
            )
        )
        second.set_exception(TimeoutError())
        with (
            patch.object(self.pool, "_submit_iteration", side_effect=[first, second]) as submit,
            self.assertLogs("openevolve.process_parallel", level="WARNING") as logs,
        ):
            await self.pool.run_evolution(1, 10)
        self.assertEqual(submit.call_count, 2)
        self.assertEqual(self.pool.completed_iterations, 2)
        self.assertEqual(self.db.token_usage["total_tokens"], 10)
        self.assertIn("Missing token totals for 1", " ".join(logs.output))

    async def test_uncapped_usage_survives_resume(self):
        self.config.max_total_tokens = None
        futures = [Future() for _ in range(3)]
        for i, future in enumerate(futures, 1):
            future.set_result(self.candidate(i, 8, i))
        with patch.object(self.pool, "_submit_iteration", side_effect=futures) as submit:
            await self.pool.run_evolution(1, 3)
        self.assertEqual(submit.call_count, 3)
        with tempfile.TemporaryDirectory() as directory:
            self.db.save(directory, 3)
            restored = ProgramDatabase(self.config.database)
            restored.load(directory)
            self.assertEqual(
                restored.token_usage,
                {"total_tokens": 24, "prompt_tokens": 24, "completion_tokens": 0, "calls": 3},
            )

    async def test_legacy_and_invalid_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            self.db.save(directory, 1)
            path = Path(directory) / "metadata.json"
            metadata = json.loads(path.read_text())
            metadata.pop("token_usage")
            path.write_text(json.dumps(metadata))
            self.db.load(directory)
            self.assertEqual(self.db.token_usage["total_tokens"], 0)
            future = Future()
            candidate = self.candidate(2, 0, 0.5)
            candidate.token_usage = None
            future.set_result(candidate)
            with (
                patch.object(self.pool, "_submit_iteration", return_value=future),
                self.assertLogs("openevolve.process_parallel", level="WARNING") as logs,
            ):
                await self.pool.run_evolution(2, 1)
            self.assertIn("Counting from zero", " ".join(logs.output))
            self.assertIn("Missing token totals", " ".join(logs.output))
            self.assertFalse(self.pool.token_budget_exhausted)
            for invalid in (None, {}, {**self.db.token_usage, "total_tokens": -1}):
                metadata["token_usage"] = invalid
                path.write_text(json.dumps(metadata))
                with self.assertRaisesRegex(ValueError, "token_usage"):
                    self.db.load(directory)
