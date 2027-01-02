"""Tests for minimal scoped worker snapshots and lazy worker program reconstruction."""

import unittest
from typing import Optional
from unittest.mock import AsyncMock, MagicMock, patch

import openevolve.process_parallel as pp
from openevolve.config import Config, LLMModelConfig
from openevolve.database import Program, ProgramDatabase
from openevolve.process_parallel import ProcessParallelController, _run_iteration


class TestMinimalScopedSnapshot(unittest.TestCase):
    def _build_controller(
        self,
        n_programs: int = 40,
        num_islands: int = 4,
        *,
        num_top: int = 2,
        num_diverse: int = 1,
        num_previous: Optional[int] = None,
        max_snapshot_artifacts: int = 100,
        embedding_model: Optional[str] = None,
        similarity_threshold: float = 0.0,
    ):
        cfg = Config()
        cfg.database.num_islands = num_islands
        cfg.database.population_size = n_programs + 50
        cfg.database.feature_dimensions = ["score"]
        cfg.database.max_snapshot_artifacts = max_snapshot_artifacts
        cfg.database.embedding_model = embedding_model
        cfg.database.similarity_threshold = similarity_threshold
        cfg.prompt.num_top_programs = num_top
        cfg.prompt.num_diverse_programs = num_diverse
        cfg.prompt.num_previous_attempts = num_previous
        with patch("openevolve.embedding.EmbeddingClient", return_value=MagicMock()):
            db = ProgramDatabase(cfg.database)

        for i in range(n_programs):
            island = i % num_islands
            prog = Program(
                id=f"p_{i:04d}",
                code=f"def f(x):\n    return x + {i}\n",
                metrics={"combined_score": float(i) - 10.0, "score": float(i % 5)},
                metadata={"island": island, "changes": f"iter {i}"},
            )
            db.programs[prog.id] = prog
            db.islands[island].add(prog.id)
            if i % 4 == 0:
                db.store_artifacts(prog.id, {"stderr": f"err_{i}"})

        return ProcessParallelController(cfg, "evaluator.py", db), db

    def test_scoped_snapshot_contains_only_needed_programs_and_parent_artifacts(self) -> None:
        controller, db = self._build_controller(
            n_programs=40, num_islands=4, num_top=2, num_diverse=1
        )
        parent = db.get("p_0000")
        insp_ids = ["p_0004", "p_0008"]

        with patch.object(db, "get_artifacts", wraps=db.get_artifacts) as spy_artifacts:
            snap = controller._create_database_snapshot(
                parent_id=parent.id,
                inspiration_ids=insp_ids,
                target_island=0,
            )

        # Only parent + 2 inspirations + top 3 from island 0 (subset of {p_0000, p_0004, ..., p_0036})
        self.assertLessEqual(len(snap["programs"]), 6)
        self.assertIn("p_0000", snap["programs"])
        self.assertIn("p_0004", snap["programs"])
        self.assertIn("p_0008", snap["programs"])
        # Highest-scored members of island 0 (multiples of 4: 32, 36, 28)
        self.assertEqual(snap["island_top_island_id"], 0)
        self.assertEqual(snap["island_top_program_ids"][:3], ["p_0036", "p_0032", "p_0028"])
        # Only parent's artifacts loaded; unrelated programs are never queried
        self.assertEqual(snap["artifacts"], {"p_0000": {"stderr": "err_0"}})
        spy_artifacts.assert_called_once_with("p_0000")
        # Other islands are not serialized when pre-eval novelty is disabled
        self.assertEqual(snap["islands"], [[], [], [], []])

    def test_scoped_snapshot_respects_zero_artifact_limit(self) -> None:
        controller, _ = self._build_controller(n_programs=20, max_snapshot_artifacts=0)
        snap = controller._create_database_snapshot(
            parent_id="p_0000",
            inspiration_ids=["p_0004"],
            target_island=0,
        )
        self.assertEqual(snap["artifacts"], {})

    def test_scoped_snapshot_includes_only_precheck_island_when_novelty_enabled(self) -> None:
        controller, _ = self._build_controller(
            n_programs=40,
            num_islands=4,
            embedding_model="text-embedding-3-small",
            similarity_threshold=0.85,
        )
        snap = controller._create_database_snapshot(
            parent_id="p_0000",
            inspiration_ids=["p_0004"],
            target_island=2,
        )
        # Island 2 has p_0002, p_0006, ..., p_0038 (10 programs); other islands remain empty
        self.assertEqual(len(snap["islands"][2]), 10)
        self.assertEqual(snap["islands"][0], [])
        self.assertEqual(snap["islands"][1], [])
        self.assertEqual(snap["islands"][3], [])
        for pid in snap["islands"][2]:
            self.assertIn(pid, snap["programs"])
        # Programs from other non-top islands are excluded
        self.assertNotIn("p_0001", snap["programs"])
        self.assertNotIn("p_0003", snap["programs"])

    def test_scoped_snapshot_uses_parent_island_when_archive_fallback_differs_from_target(
        self,
    ) -> None:
        controller, _ = self._build_controller(
            n_programs=40, num_islands=4, num_top=2, num_diverse=1
        )
        # Parent lives on island 3 (p_0003, p_0007, ..., p_0039), target_island is 1
        snap = controller._create_database_snapshot(
            parent_id="p_0003",
            inspiration_ids=["p_0001"],
            target_island=1,
        )
        self.assertEqual(snap["island_top_island_id"], 3)
        self.assertEqual(snap["island_top_program_ids"][:3], ["p_0039", "p_0035", "p_0031"])

    def test_scoped_snapshot_handles_zero_prompt_limit_and_failed_ranking(self) -> None:
        controller, db = self._build_controller(
            n_programs=12, num_islands=1, num_top=0, num_diverse=0, num_previous=0
        )
        snap_zero = controller._create_database_snapshot(
            parent_id="p_0000", inspiration_ids=[], target_island=0
        )
        self.assertEqual(snap_zero["island_top_program_ids"], [])
        self.assertEqual(set(snap_zero["programs"].keys()), {"p_0000"})

        # Verify valid negative scores rank ahead of failed/NaN evaluations in heapq selection
        controller2, db2 = self._build_controller(
            n_programs=1, num_islands=1, num_top=2, num_diverse=0
        )
        db2.islands[0].clear()
        db2.programs.clear()
        for i, metrics in enumerate(
            [
                {"combined_score": 0.0, "error": 1.0},  # failed -> rank (0, 0.0)
                {"combined_score": float("nan")},  # NaN -> rank (0, -inf)
                {"combined_score": -5.0},  # valid negative -> rank (1, -5.0)
                {"combined_score": -2.0},  # valid negative -> rank (1, -2.0)
                {"combined_score": -10.0},  # valid negative -> rank (1, -10.0)
            ]
        ):
            pid = f"r_{i}"
            db2.programs[pid] = Program(
                id=pid, code=f"x={i}", metrics=metrics, metadata={"island": 0}
            )
            db2.islands[0].add(pid)

        snap = controller2._create_database_snapshot(
            parent_id="r_2", inspiration_ids=[], target_island=0
        )
        self.assertEqual(snap["island_top_program_ids"], ["r_3", "r_2"])

        # Missing parent_id (e.g. mocked sampler) falls back to target_island without KeyError
        snap_missing = controller2._create_database_snapshot(
            parent_id="nonexistent", inspiration_ids=[], target_island=0
        )
        self.assertEqual(snap_missing["island_top_island_id"], 0)
        self.assertEqual(snap_missing["island_top_program_ids"], ["r_3", "r_2"])

    def test_worker_produces_identical_prompt_for_scoped_and_full_snapshot(self) -> None:
        controller, db = self._build_controller(
            n_programs=20,
            num_islands=2,
            num_top=2,
            num_diverse=1,
            num_previous=3,  # previous_count > num_top + num_diverse
        )
        parent = db.get("p_0000")
        insp_ids = ["p_0002", "p_0006"]

        full_snap = controller._create_database_snapshot(parent_id=parent.id)
        full_snap["sampling_island"] = 0
        scoped_snap = controller._create_database_snapshot(
            parent_id=parent.id, inspiration_ids=insp_ids, target_island=0
        )
        scoped_snap["sampling_island"] = 0

        saved = (
            getattr(pp, "_worker_config", None),
            getattr(pp, "_worker_llm_ensemble", None),
            getattr(pp, "_worker_prompt_sampler", None),
            getattr(pp, "_worker_evaluator", None),
            getattr(pp, "_worker_embedding_client", None),
            getattr(pp, "_worker_novelty_llm", None),
        )
        try:
            cfg = controller.config
            cfg.llm.models = [
                LLMModelConfig(
                    name="mock",
                    weight=1.0,
                    init_client=lambda m: MagicMock(
                        generate_with_context=AsyncMock(
                            return_value="<<<<<<< SEARCH\n    return x + 0\n=======\n    return x + 100\n>>>>>>> REPLACE"
                        )
                    ),
                )
            ]
            pp._worker_config = cfg
            pp._worker_llm_ensemble = None
            pp._worker_prompt_sampler = None
            pp._worker_evaluator = MagicMock(
                evaluate_program=AsyncMock(return_value={"combined_score": 0.99}),
                get_pending_artifacts=MagicMock(return_value={}),
                llm_ensemble=None,
            )
            pp._worker_embedding_client = None
            pp._worker_novelty_llm = None

            res_full = _run_iteration(1, full_snap, parent.id, insp_ids, "diff")
            res_scoped = _run_iteration(1, scoped_snap, parent.id, insp_ids, "diff")

            self.assertIsNone(res_full.error)
            self.assertIsNone(res_scoped.error)
            self.assertEqual(res_full.prompt, res_scoped.prompt)
            self.assertEqual(
                res_full.child_program_dict["code"],
                res_scoped.child_program_dict["code"],
            )
        finally:
            (
                pp._worker_config,
                pp._worker_llm_ensemble,
                pp._worker_prompt_sampler,
                pp._worker_evaluator,
                pp._worker_embedding_client,
                pp._worker_novelty_llm,
            ) = saved


if __name__ == "__main__":
    unittest.main()
