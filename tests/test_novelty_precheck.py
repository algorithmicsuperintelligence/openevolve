"""Tests for the pre-evaluation novelty check (issue #439).

These cover the reusable decision rule (``evaluate_novelty``), the worker-side
helper (``_precheck_novelty``) and the ``database.add()`` fast path that skips a
second embedding/LLM call for candidates already screened before evaluation.
"""

import unittest
from unittest.mock import MagicMock

import openevolve.process_parallel as pp
from openevolve.config import Config
from openevolve.database import Program, ProgramDatabase, evaluate_novelty


class _Judge:
    def __init__(self, answer: str):
        self.answer = answer
        self.calls = 0

    async def generate_with_context(self, system_message: str, messages: list) -> str:
        self.calls += 1
        return self.answer


class TestEvaluateNoveltyRule(unittest.TestCase):
    def _programs(self):
        seed = Program(id="seed", code="x = 0", embedding=[1.0, 0.0])
        return {"seed": seed}

    def test_disabled_returns_novel_without_embedding(self):
        cand = Program(id="c", code="x = 1")
        is_novel, embd = evaluate_novelty(cand, {}, {"seed"}, None, 0.5, None)
        self.assertTrue(is_novel)
        self.assertIsNone(embd)

    def test_below_threshold_is_novel_and_skips_llm(self):
        cand = Program(id="c", code="x = 1")
        client = MagicMock(get_embedding=MagicMock(return_value=[0.0, 1.0]))
        judge = _Judge("NOT_NOVEL")
        is_novel, embd = evaluate_novelty(cand, self._programs(), {"seed"}, client, 0.5, judge)
        self.assertTrue(is_novel)
        self.assertEqual(embd, [0.0, 1.0])
        self.assertEqual(judge.calls, 0)

    def test_above_threshold_uses_llm_verdict(self):
        cand = Program(id="c", code="x = 1")
        client = MagicMock(get_embedding=MagicMock(return_value=[1.0, 0.0]))
        judge = _Judge("NOT_NOVEL")
        is_novel, embd = evaluate_novelty(cand, self._programs(), {"seed"}, client, 0.5, judge)
        self.assertFalse(is_novel)
        self.assertEqual(embd, [1.0, 0.0])
        self.assertEqual(judge.calls, 1)


class TestDatabaseAdmitsPrecheckedProgram(unittest.TestCase):
    """A program screened pre-evaluation must not be judged again in add()."""

    def _make_db(self, judge, embedding=None, num_islands=1):
        from unittest.mock import patch

        config = Config()
        config.database.in_memory = True
        config.database.db_path = None
        config.database.num_islands = num_islands
        config.database.population_size = 5
        config.database.embedding_model = "text-embedding-3-small"
        config.database.similarity_threshold = 0.5
        config.database.novelty_llm = judge
        with patch("openevolve.embedding.EmbeddingClient") as cls:
            cls.return_value = MagicMock(
                get_embedding=MagicMock(return_value=embedding or [1.0, 0.0])
            )
            return ProgramDatabase(config.database)

    def test_prechecked_flag_skips_second_check(self):
        judge = _Judge("NOT_NOVEL")
        db = self._make_db(judge)
        seed = Program(
            id="seed", code="x = 0", embedding=[1.0, 0.0], metrics={"combined_score": 0.1}
        )
        self.assertEqual(db.add(seed), "seed")

        # From here on, touching the embedding client is a test failure.
        db.embedding_client = MagicMock(
            get_embedding=MagicMock(side_effect=AssertionError("embedding must not re-run"))
        )
        admitted = db.add(
            Program(
                id="child",
                code="x = 1",
                parent_id="seed",
                embedding=[1.0, 0.0],
                metrics={"combined_score": 0.9},
                metadata={"_novelty_prechecked": True},
            )
        )
        self.assertEqual(admitted, "child")
        self.assertEqual(judge.calls, 0)

    def _db_with_prechecked_program(self, judge, target_embedding):
        """Two islands: a pre-checked program on island 0, one other program on island 1"""
        db = self._make_db(judge, num_islands=2)
        db.add(
            Program(
                id="evolved",
                code="x = 1",
                embedding=[1.0, 0.0],
                metrics={"combined_score": 0.9},
                metadata={"_novelty_prechecked": True},
            ),
            target_island=0,
        )
        db.add(
            Program(
                id="resident",
                code="x = 2",
                embedding=target_embedding,
                metrics={"combined_score": 0.8},
                metadata={"_novelty_prechecked": True, "migrant": True},
            ),
            target_island=1,
        )
        return db

    def test_migrant_is_checked_against_its_new_island(self):
        judge = _Judge("NOT_NOVEL")
        db = self._db_with_prechecked_program(judge, target_embedding=[1.0, 0.0])

        db.migrate_programs()

        self.assertEqual(db.islands[1], {"resident"})
        self.assertGreater(judge.calls, 0)

    def test_admitted_migrant_is_visible_to_later_checks(self):
        judge = _Judge("NOT_NOVEL")
        db = self._db_with_prechecked_program(judge, target_embedding=[0.0, 1.0])

        db.migrate_programs()

        (migrant_id,) = db.islands[1] - {"resident"}
        self.assertEqual(db.programs[migrant_id].embedding, [1.0, 0.0])
        # The copy is on island 1 now, so a near-duplicate of it is not novel there.
        duplicate = Program(id="duplicate", code="x = 1  # again", metrics={"combined_score": 0.9})
        self.assertIsNone(db.add(duplicate, target_island=1))

    def test_without_flag_program_is_still_rejected(self):
        judge = _Judge("NOT_NOVEL")
        db = self._make_db(judge)
        db.add(
            Program(id="seed", code="x = 0", embedding=[1.0, 0.0], metrics={"combined_score": 0.1})
        )

        rejected = db.add(
            Program(id="child", code="x = 1", parent_id="seed", metrics={"combined_score": 0.9})
        )
        self.assertIsNone(rejected)
        self.assertEqual(judge.calls, 1)


class TestWorkerPrecheckHelper(unittest.TestCase):
    def setUp(self):
        self._saved_config = getattr(pp, "_worker_config", None)
        self._saved_get = pp._get_worker_novelty_components
        self._saved_emb = getattr(pp, "_worker_embedding_client", None)
        self._saved_novelty = getattr(pp, "_worker_novelty_llm", None)
        config = Config()
        config.language = "python"
        config.database.embedding_model = "text-embedding-3-small"
        config.database.similarity_threshold = 0.5
        pp._worker_config = config

    def tearDown(self):
        pp._worker_config = self._saved_config
        pp._get_worker_novelty_components = self._saved_get
        pp._worker_embedding_client = self._saved_emb
        pp._worker_novelty_llm = self._saved_novelty

    def _snapshot(self):
        seed = Program(id="seed", code="x = 0", embedding=[1.0, 0.0])
        return {
            "programs": {"seed": seed.to_dict()},
            "islands": [{"seed"}],
            "current_island": 0,
        }

    def test_rejects_before_evaluation_and_reports_checked(self):
        judge = _Judge("NOT_NOVEL")
        client = MagicMock(get_embedding=MagicMock(return_value=[1.0, 0.0]))
        pp._get_worker_novelty_components = lambda: (client, judge)

        is_novel, embd, checked, usage = pp._precheck_novelty(
            "x = 1", "child-id", 0, self._snapshot(), None
        )
        self.assertFalse(is_novel)
        self.assertTrue(checked)
        self.assertEqual(embd, [1.0, 0.0])
        self.assertEqual(judge.calls, 1)

    def test_disabled_when_no_embedding_model(self):
        pp._worker_config.database.embedding_model = None
        is_novel, embd, checked, usage = pp._precheck_novelty(
            "x = 1", "child-id", 0, self._snapshot(), None
        )
        self.assertTrue(is_novel)
        self.assertIsNone(embd)
        self.assertFalse(checked)

    def test_embedding_failure_defers_to_add(self):
        class BoomClient:
            def get_embedding(self, code):
                raise RuntimeError("embedding backend down")

        pp._get_worker_novelty_components = lambda: (BoomClient(), _Judge("NOT_NOVEL"))
        is_novel, embd, checked, usage = pp._precheck_novelty(
            "x = 1", "child-id", 0, self._snapshot(), None
        )
        # Must not block the iteration; database.add() re-runs the check.
        self.assertTrue(is_novel)
        self.assertIsNone(embd)
        self.assertFalse(checked)

    def test_novelty_llm_usage_is_merged(self):
        class UsageJudge(_Judge):
            def take_usage(self):
                return {
                    "prompt_tokens": 3,
                    "completion_tokens": 2,
                    "total_tokens": 5,
                    "calls": 1,
                }

        client = MagicMock(get_embedding=MagicMock(return_value=[1.0, 0.0]))
        judge = UsageJudge("NOT_NOVEL")
        pp._get_worker_novelty_components = lambda: (client, judge)
        before = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "calls": 1}

        is_novel, embd, checked, usage = pp._precheck_novelty(
            "x = 1", "child-id", 0, self._snapshot(), before
        )
        self.assertFalse(is_novel)
        self.assertEqual(judge.calls, 1)
        self.assertEqual(usage["total_tokens"], 7)
        self.assertEqual(usage["calls"], 2)


class TestWorkerIterationSkipsEvaluation(unittest.TestCase):
    """End-to-end of the worker decision: a rejected candidate must not be evaluated."""

    class _Ensemble:
        def __init__(self, response):
            self.response = response
            self.last_usage = {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
                "calls": 1,
            }
            self.last_model = "fake"

        def reseed(self, iteration):
            pass

        async def generate_with_context(self, system_message, messages):
            return self.response

    class _Sampler:
        def build_prompt(self, **kwargs):
            return {"system": "s", "user": "u"}

    class _Evaluator:
        def __init__(self, reject=True):
            self.calls = 0
            self.reject = reject

        async def evaluate_program(self, code, program_id):
            self.calls += 1
            if self.reject:
                raise AssertionError("evaluate_program must not run for a rejected candidate")
            return {"combined_score": 0.5}

        def get_pending_artifacts(self, program_id):
            return None

    def setUp(self):
        self._saved = (
            getattr(pp, "_worker_config", None),
            getattr(pp, "_worker_llm_ensemble", None),
            getattr(pp, "_worker_prompt_sampler", None),
            getattr(pp, "_worker_evaluator", None),
            pp._get_worker_novelty_components,
        )
        config = Config()
        config.language = "python"
        config.diff_based_evolution = False
        config.enforce_evolve_blocks = False
        config.max_code_length = 10000
        config.database.embedding_model = "text-embedding-3-small"
        config.database.similarity_threshold = 0.5
        pp._worker_config = config
        self.evaluator = self._Evaluator()
        pp._worker_llm_ensemble = self._Ensemble("```python\ny = 1\n```")
        pp._worker_prompt_sampler = self._Sampler()
        pp._worker_evaluator = self.evaluator
        client = MagicMock(get_embedding=MagicMock(return_value=[1.0, 0.0]))
        pp._get_worker_novelty_components = lambda: (client, _Judge("NOT_NOVEL"))

    def tearDown(self):
        (
            pp._worker_config,
            pp._worker_llm_ensemble,
            pp._worker_prompt_sampler,
            pp._worker_evaluator,
            pp._get_worker_novelty_components,
        ) = self._saved

    def test_rejected_candidate_is_not_evaluated(self):
        seed = Program(
            id="seed", code="x = 0", embedding=[1.0, 0.0], metrics={"combined_score": 0.1}
        )
        snapshot = {
            "programs": {"seed": seed.to_dict()},
            "islands": [{"seed"}],
            "current_island": 0,
            "sampling_island": 0,
            "artifacts": {},
            "feature_dimensions": [],
        }
        result = pp._run_iteration(0, snapshot, "seed", [], pp.EVOLUTION_MODE_FULL_REWRITE)
        self.assertEqual(self.evaluator.calls, 0)
        self.assertIn("novelty", (result.error or "").lower())
        # Counted as an expected rejection, not an evaluation failure.
        self.assertTrue(result.rejected_pre_eval)

    def test_novel_candidate_is_evaluated_and_marked(self):
        evaluator = self._Evaluator(reject=False)
        pp._worker_evaluator = evaluator
        self.evaluator = evaluator
        # Orthogonal embedding: similarity 0 < 0.5, so the LLM judge must not run.
        client = MagicMock(get_embedding=MagicMock(return_value=[0.0, 1.0]))
        judge = _Judge("NOT_NOVEL")
        pp._get_worker_novelty_components = lambda: (client, judge)

        seed = Program(
            id="seed", code="x = 0", embedding=[1.0, 0.0], metrics={"combined_score": 0.1}
        )
        snapshot = {
            "programs": {"seed": seed.to_dict()},
            "islands": [{"seed"}],
            "current_island": 0,
            "sampling_island": 0,
            "artifacts": {},
            "feature_dimensions": [],
        }
        result = pp._run_iteration(0, snapshot, "seed", [], pp.EVOLUTION_MODE_FULL_REWRITE)

        self.assertIsNone(result.error)
        self.assertFalse(result.rejected_pre_eval)
        self.assertEqual(evaluator.calls, 1)
        self.assertEqual(judge.calls, 0)
        child = result.child_program_dict
        self.assertEqual(child["embedding"], [0.0, 1.0])
        self.assertTrue(child["metadata"].get("_novelty_prechecked"))

    def test_each_call_site_reports_its_own_usage(self):
        def usage(tokens):
            return {
                "prompt_tokens": tokens,
                "completion_tokens": 0,
                "total_tokens": tokens,
                "calls": 1,
            }

        class UsageJudge(_Judge):
            def take_usage(self):
                return usage(5)

        evaluator = self._Evaluator(reject=False)
        evaluator.llm_ensemble = MagicMock(take_usage=MagicMock(return_value=usage(7)))
        pp._worker_evaluator = evaluator
        # Same direction as the seed, so the judge runs and calls it novel.
        client = MagicMock(get_embedding=MagicMock(return_value=[1.0, 0.0]))
        judge = UsageJudge("NOVEL")
        pp._get_worker_novelty_components = lambda: (client, judge)

        seed = Program(
            id="seed", code="x = 0", embedding=[1.0, 0.0], metrics={"combined_score": 0.1}
        )
        snapshot = {
            "programs": {"seed": seed.to_dict()},
            "islands": [{"seed"}],
            "current_island": 0,
            "sampling_island": 0,
            "artifacts": {},
            "feature_dimensions": [],
        }
        result = pp._run_iteration(0, snapshot, "seed", [], pp.EVOLUTION_MODE_FULL_REWRITE)

        self.assertIsNone(result.error)
        self.assertEqual(judge.calls, 1)
        tokens = {name: part["total_tokens"] for name, part in result.usage_by_source.items()}
        self.assertEqual(tokens, {"proposal": 2, "novelty": 5, "evaluator": 7})
        self.assertEqual(result.token_usage["total_tokens"], sum(tokens.values()))
        self.assertEqual(result.token_usage["calls"], 3)


class TestWorkerConfigCarriesEmbeddingSettings(unittest.TestCase):
    """The worker must receive the embedding config, or the pre-check silently no-ops."""

    def test_serialize_config_keeps_embedding_settings(self):
        import types

        from openevolve.config import DatabaseConfig

        config = Config()
        config.database.embedding_model = "text-embedding-3-small"
        config.database.embedding_api_base = "http://127.0.0.1:9/v1"
        config.database.similarity_threshold = 0.42

        dummy = types.SimpleNamespace(file_suffix=".py")
        data = pp.ProcessParallelController._serialize_config(dummy, config)

        self.assertEqual(data["database"]["embedding_model"], "text-embedding-3-small")
        self.assertEqual(data["database"]["embedding_api_base"], "http://127.0.0.1:9/v1")
        self.assertAlmostEqual(data["database"]["similarity_threshold"], 0.42)

        restored = DatabaseConfig(**data["database"])
        self.assertEqual(restored.embedding_model, "text-embedding-3-small")
        self.assertEqual(restored.embedding_api_base, "http://127.0.0.1:9/v1")


if __name__ == "__main__":
    unittest.main()
