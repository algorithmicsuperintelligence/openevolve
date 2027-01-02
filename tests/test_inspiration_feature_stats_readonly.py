"""Regression tests ensuring inspiration sampling stays read-only on feature_stats."""

import copy
import unittest
from unittest.mock import patch

from openevolve.config import DatabaseConfig
from openevolve.database import Program, ProgramDatabase


class TestInspirationSamplingReadOnly(unittest.TestCase):
    """Sampling parents/inspirations must not mutate feature_stats or diversity caches."""

    def test_sample_from_island_does_not_mutate_feature_stats_for_score_dimension(self):
        db = ProgramDatabase(
            DatabaseConfig(
                in_memory=True,
                num_islands=1,
                feature_dimensions=["score"],
                feature_bins=10,
                elite_selection_ratio=0.2,
            )
        )
        for idx, score in enumerate((0.1, 0.3, 0.5, 0.7, 0.9)):
            db.add(
                Program(
                    id=f"p{idx}",
                    code=f"x = {idx}" * (idx + 1),
                    metrics={"combined_score": score},
                ),
                target_island=0,
            )

        stats_before = copy.deepcopy(db.feature_stats)
        self.assertEqual(stats_before["score"]["values"], [0.1, 0.3, 0.5, 0.7, 0.9])

        for _ in range(10):
            db.sample_from_island(island_id=0, num_inspirations=3)

        self.assertEqual(db.feature_stats, stats_before)

    def test_sample_inspirations_does_not_shift_percentile_scaling_or_duplicate_values(self):
        db = ProgramDatabase(
            DatabaseConfig(
                in_memory=True,
                num_islands=1,
                feature_dimensions=["metric_x"],
                feature_bins=10,
                elite_selection_ratio=0.2,
            )
        )
        db.feature_scaling_method = "percentile"
        programs = [
            Program(id="p0", code="a = 0", metrics={"combined_score": 0.2, "metric_x": 10.0}),
            Program(id="p1", code="bb = 1", metrics={"combined_score": 0.4, "metric_x": 20.0}),
            Program(id="p2", code="ccc = 2", metrics={"combined_score": 0.6, "metric_x": 30.0}),
            Program(id="p3", code="dddd = 3", metrics={"combined_score": 0.8, "metric_x": 40.0}),
        ]
        for prog in programs:
            db.add(prog, target_island=0)

        stats_before = copy.deepcopy(db.feature_stats)
        self.assertEqual(stats_before["metric_x"]["values"], [10.0, 20.0, 30.0, 40.0])

        for _ in range(5):
            db.sample_from_island(island_id=0, num_inspirations=2)

        self.assertEqual(db.feature_stats, stats_before)

    def test_sample_inspirations_without_feature_map_stays_readonly(self):
        db = ProgramDatabase(
            DatabaseConfig(
                in_memory=True,
                num_islands=1,
                feature_dimensions=["score", "complexity", "diversity"],
                feature_bins=10,
                elite_selection_ratio=0.2,
            )
        )
        # Populate programs/islands directly without island_feature_maps (fallback path)
        p0 = Program(id="p0", code="x = 1", metrics={"combined_score": 0.2})
        p1 = Program(id="p1", code="y = 22222", metrics={"combined_score": 0.8})
        p2 = Program(id="p2", code="z = 333333333", metrics={"combined_score": 0.5})
        db.programs = {p.id: p for p in (p0, p1, p2)}
        db.islands = [{p0.id, p1.id, p2.id}]
        db.island_best_programs = [p1.id]
        db.feature_stats = {
            "score": {"min": 0.2, "max": 0.8, "values": [0.2, 0.8]},
            "complexity": {"min": 5.0, "max": 14.0, "values": [5.0, 14.0]},
        }
        stats_before = copy.deepcopy(db.feature_stats)
        cache_before = copy.deepcopy(db.diversity_cache)
        ref_before = list(db.diversity_reference_set)

        db.sample_from_island(island_id=0, num_inspirations=2)

        self.assertEqual(db.feature_stats, stats_before)
        self.assertEqual(db.diversity_cache, cache_before)
        self.assertEqual(db.diversity_reference_set, ref_before)

    def test_nearby_cell_lookup_uses_recorded_feature_map_without_mutating_stats(self):
        db = ProgramDatabase(
            DatabaseConfig(
                in_memory=True,
                num_islands=1,
                feature_dimensions=["x", "y"],
                feature_bins={"x": 20, "y": 2},
                elite_selection_ratio=0.2,
            )
        )
        db.feature_stats = {
            dim: {"min": 0.0, "max": 1.0, "values": [0.0, 1.0]} for dim in ("x", "y")
        }
        parent = Program(id="parent", code="parent", metrics={"score": 0.1, "x": 0.9, "y": 0.75})
        neighbor = Program(
            id="neighbor", code="neighbor", metrics={"score": 0.2, "x": 0.99, "y": 0.75}
        )
        best = Program(id="best", code="best", metrics={"score": 1.0, "x": 0.0, "y": 0.0})
        far = Program(id="far", code="far", metrics={"score": 0.3, "x": 0.0, "y": 0.75})
        for prog in (parent, neighbor, best, far):
            db.add(prog, target_island=0)

        stats_before = copy.deepcopy(db.feature_stats)
        with (
            patch("openevolve.database.random.randint", return_value=2),
            patch("openevolve.database.random.sample", return_value=[far.id]) as fallback,
        ):
            inspirations = db._sample_inspirations(parent, n=2, island_id=0)

        self.assertEqual([p.id for p in inspirations], [best.id, neighbor.id])
        fallback.assert_not_called()
        self.assertEqual(db.feature_stats, stats_before)

    def test_orphan_parent_and_unmapped_member_stay_readonly(self):
        db = ProgramDatabase(
            DatabaseConfig(
                in_memory=True,
                num_islands=1,
                feature_dimensions=["score"],
                feature_bins=10,
                elite_selection_ratio=0.2,
            )
        )
        p0 = Program(id="p0", code="x = 1", metrics={"combined_score": 0.1})
        p1 = Program(id="p1", code="x = 22", metrics={"combined_score": 0.5})
        p2 = Program(id="p2", code="x = 333", metrics={"combined_score": 0.9})
        for prog in (p0, p1, p2):
            db.add(prog, target_island=0)

        # Parent not in island_feature_maps (e.g. historical best) and p2 unmapped
        orphan_parent = Program(id="orphan", code="x = 4444", metrics={"combined_score": 0.4})
        db.programs[orphan_parent.id] = orphan_parent
        for key in [k for k, pid in db.island_feature_maps[0].items() if pid == p2.id]:
            del db.island_feature_maps[0][key]
        db.island_best_programs[0] = p2.id

        stats_before = copy.deepcopy(db.feature_stats)
        inspirations = db._sample_inspirations(orphan_parent, n=2, island_id=0)
        self.assertEqual(len(inspirations), 2)
        self.assertEqual(db.feature_stats, stats_before)


if __name__ == "__main__":
    unittest.main()
