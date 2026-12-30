"""
Tests for sample_from_island() exploration/exploitation/random ratio compliance

This ensures that sample_from_island() uses the same sampling strategy as sample()
to maintain consistent behavior between single-process and parallel execution modes.
"""

import random
import unittest
from math import fsum
from unittest.mock import patch

from openevolve.config import Config
from openevolve.database import Program, ProgramDatabase


class TestSampleFromIslandRatios(unittest.TestCase):
    """Tests for sample_from_island() ratio compliance"""

    def setUp(self):
        """Set up test database with programs"""
        config = Config()
        config.database.in_memory = True
        config.database.num_islands = 3
        config.database.archive_size = 10
        config.database.population_size = 100

        # Set specific exploration/exploitation ratios for testing
        config.database.exploration_ratio = 0.3
        config.database.exploitation_ratio = 0.4
        # Remaining 0.3 will be weighted sampling

        self.db = ProgramDatabase(config.database)

        # Add programs to island 0
        for i in range(20):
            program = Program(
                id=f"island0_prog{i}",
                code=f"def test{i}(): pass",
                language="python",
                metrics={"score": 0.5 + i * 0.01},  # Increasing scores
            )
            self.db.add(program, target_island=0)

        # Add some programs to island 1
        for i in range(15):
            program = Program(
                id=f"island1_prog{i}",
                code=f"def test_island1_{i}(): pass",
                language="python",
                metrics={"score": 0.6 + i * 0.01},
            )
            self.db.add(program, target_island=1)

        # Add some programs to island 2
        for i in range(10):
            program = Program(
                id=f"island2_prog{i}",
                code=f"def test_island2_{i}(): pass",
                language="python",
                metrics={"score": 0.7 + i * 0.01},
            )
            self.db.add(program, target_island=2)

    def _count_modes(self, draws):
        """Run sample_from_island once per draw and count which helper it used.

        Only the mode draw calls ``random.random()`` directly; the helpers use
        ``random.choice``/``choices``. Feeding that one call from ``draws`` keeps
        the counts independent of how many values the helpers consume, which
        varies with set ordering (string hashing) between processes.
        """
        counts = {"exploration": 0, "exploitation": 0, "weighted": 0}
        helpers = {
            "exploration": "_sample_from_island_random",
            "exploitation": "_sample_from_archive_for_island",
            "weighted": "_sample_from_island_weighted",
        }
        spies = {
            mode: patch.object(self.db, name, wraps=getattr(self.db, name))
            for mode, name in helpers.items()
        }
        mocks = {mode: spy.start() for mode, spy in spies.items()}
        try:
            with patch("openevolve.database.random.random", side_effect=draws):
                for _ in range(len(draws)):
                    parent, _ = self.db.sample_from_island(island_id=0)
                    self.assertTrue(parent.id.startswith("island0_"))
        finally:
            for spy in spies.values():
                spy.stop()
        for mode, mock in mocks.items():
            counts[mode] = mock.call_count
        return counts

    def test_mode_boundaries_follow_configured_ratios(self):
        """Each draw lands in the mode its ratio band names (0.3 / 0.4 / 0.3)."""
        cases = [
            (0.0, "exploration"),
            (0.2999, "exploration"),
            (0.3, "exploitation"),
            (0.6999, "exploitation"),
            (0.7, "weighted"),
            (0.9999, "weighted"),
        ]
        for draw, mode in cases:
            with self.subTest(draw=draw):
                counts = self._count_modes([draw])
                self.assertEqual(counts[mode], 1, counts)
                self.assertEqual(sum(counts.values()), 1, counts)

    def test_exploration_exploitation_random_ratios(self):
        """Over many seeded draws, modes are used in the configured proportions."""
        num_samples = 1000
        rng = random.Random(42)
        draws = [rng.random() for _ in range(num_samples)]
        counts = self._count_modes(draws)

        # Every sample used exactly one of the three helpers
        self.assertEqual(sum(counts.values()), num_samples)

        # The draws are fixed, so the counts match the bands exactly
        expected = {
            "exploration": sum(d < 0.3 for d in draws),
            "exploitation": sum(0.3 <= d < 0.7 for d in draws),
            "weighted": sum(d >= 0.7 for d in draws),
        }
        self.assertEqual(counts, expected)

        # And those proportions are close to the configured ratios
        tolerance = 0.15
        for mode, ratio in (("exploration", 0.3), ("exploitation", 0.4), ("weighted", 0.3)):
            target = num_samples * ratio
            self.assertGreater(counts[mode], target * (1 - tolerance), mode)
            self.assertLess(counts[mode], target * (1 + tolerance), mode)

    def test_sample_from_island_returns_from_correct_island(self):
        """Test that sampled parent is actually from the requested island"""
        random.seed(42)

        for _ in range(100):
            parent, inspirations = self.db.sample_from_island(island_id=0)

            # Parent should be from island 0
            self.assertEqual(parent.metadata.get("island"), 0)

            # Inspirations should also be from island 0
            for insp in inspirations:
                self.assertEqual(insp.metadata.get("island"), 0)

    def test_sample_from_island_with_different_islands(self):
        """Test that different islands return different programs"""
        random.seed(42)

        island0_programs = set()
        island1_programs = set()

        for _ in range(50):
            parent0, _ = self.db.sample_from_island(island_id=0)
            island0_programs.add(parent0.id)

            parent1, _ = self.db.sample_from_island(island_id=1)
            island1_programs.add(parent1.id)

        # Programs from island 0 should be different from island 1
        # (they should be disjoint sets)
        self.assertEqual(len(island0_programs & island1_programs), 0)

    def test_exploitation_uses_archive(self):
        """Test that exploitation mode samples from archive"""
        # Force exploitation ratio to 1.0 to guarantee archive sampling
        self.db.config.exploration_ratio = 0.0
        self.db.config.exploitation_ratio = 1.0

        random.seed(42)

        # Sample many times and check if we get archive programs
        for _ in range(20):
            parent, _ = self.db.sample_from_island(island_id=0)

            # Parent should either be from archive or from island if archive is empty
            # Since we have programs, archive should be populated
            self.assertIsNotNone(parent)
            self.assertIn(parent.id, self.db.programs)

    def test_exploration_mode_uniform_distribution(self):
        """Test that exploration mode uses uniform random sampling"""
        # Force exploration ratio to 1.0
        self.db.config.exploration_ratio = 1.0
        self.db.config.exploitation_ratio = 0.0

        random.seed(42)

        # Sample many times and track distribution
        sampled_ids = []
        for _ in range(200):
            parent, _ = self.db.sample_from_island(island_id=0)
            sampled_ids.append(parent.id)

        # Count occurrences
        from collections import Counter

        counts = Counter(sampled_ids)

        # In exploration mode (uniform random), all programs should have similar counts
        # Check that no program is sampled way more than others (> 2x average)
        avg_count = len(sampled_ids) / len(counts)
        max_count = max(counts.values())
        min_count = min(counts.values())

        # With uniform distribution, max shouldn't be more than 3x the average
        # (allowing for statistical variance)
        self.assertLess(max_count, avg_count * 3)
        self.assertGreater(min_count, avg_count * 0.3)

    def test_weighted_mode_favors_high_fitness(self):
        """Test that weighted mode favors programs with higher fitness"""
        # Force weighted ratio to 1.0
        self.db.config.exploration_ratio = 0.0
        self.db.config.exploitation_ratio = 0.0

        # Inspect the actual distribution passed to the standard-library sampler.
        # A small Monte Carlo sample can miss this bias, even with a fixed RNG
        # seed, because the population comes from a hash-ordered set.
        with patch("openevolve.database.random.choices", wraps=random.choices) as choose:
            parent, _ = self.db.sample_from_island(island_id=0, num_inspirations=0)

        choose.assert_called_once()
        population = choose.call_args.args[0]
        weights = choose.call_args.kwargs["weights"]
        self.assertEqual(choose.call_args.kwargs["k"], 1)
        self.assertEqual({p.id for p in population}, self.db.islands[0])
        self.assertIn(parent.id, self.db.islands[0])
        self.assertEqual(len(weights), len(population))

        all_scores = [p.metrics["score"] for p in population]
        mean_score = fsum(all_scores) / len(all_scores)
        expected_score = fsum(s * w for s, w in zip(all_scores, weights)) / fsum(weights)

        # Keep the fitness preference assertion, without random false failures.
        # The tolerance also rejects effectively uniform weighting.
        self.assertGreater(expected_score, mean_score + 1e-9)


class TestSampleFromIslandEdgeCases(unittest.TestCase):
    """Tests for edge cases in sample_from_island()"""

    def setUp(self):
        """Set up test database"""
        config = Config()
        config.database.in_memory = True
        config.database.num_islands = 3
        self.db = ProgramDatabase(config.database)

    def test_empty_island_fallback(self):
        """Test that empty island falls back to sample()"""
        # Add programs only to island 0
        for i in range(5):
            program = Program(
                id=f"prog{i}",
                code=f"def test{i}(): pass",
                language="python",
                metrics={"score": 0.5 + i * 0.1},
            )
            self.db.add(program, target_island=0)

        # Try to sample from empty island 1
        parent, inspirations = self.db.sample_from_island(island_id=1)

        # Should still return a parent (from fallback)
        self.assertIsNotNone(parent)

    def test_empty_archive_fallback(self):
        """Test exploitation mode with empty archive"""
        # Force exploitation mode
        self.db.config.exploration_ratio = 0.0
        self.db.config.exploitation_ratio = 1.0

        # Clear archive
        self.db.archive.clear()

        # Add programs to island
        for i in range(5):
            program = Program(
                id=f"prog{i}",
                code=f"def test{i}(): pass",
                language="python",
                metrics={"score": 0.5 + i * 0.1},
            )
            self.db.add(program, target_island=0)

        # Clear archive again (add() populates it)
        self.db.archive.clear()

        # Sample should still work (fall back to weighted sampling)
        parent, inspirations = self.db.sample_from_island(island_id=0)
        self.assertIsNotNone(parent)

    def test_single_program_island(self):
        """Test sampling from island with only one program"""
        program = Program(
            id="solo",
            code="def solo(): pass",
            language="python",
            metrics={"score": 0.8},
        )
        self.db.add(program, target_island=0)

        # Should successfully return the single program
        parent, inspirations = self.db.sample_from_island(island_id=0)
        self.assertEqual(parent.id, "solo")
        # No inspirations available (only one program)
        self.assertEqual(len(inspirations), 0)

    def test_weighted_mode_with_infinite_score(self):
        """An infinite score gets the minimum weight instead of breaking the draw"""
        # Force weighted sampling
        self.db.config.exploration_ratio = 0.0
        self.db.config.exploitation_ratio = 0.0

        for program_id, score in [("low", 0.5), ("high", 0.8), ("infinite", float("inf"))]:
            program = Program(
                id=program_id,
                code=f"def {program_id}(): pass",
                language="python",
                metrics={"combined_score": score},
            )
            self.db.add(program, target_island=0)
        self.assertEqual(self.db.islands[0], {"low", "high", "infinite"})

        random.seed(42)
        sampled_ids = [self.db.sample_from_island(island_id=0)[0].id for _ in range(200)]

        # Its share of the total weight is 0.001 / 1.301, less than 0.1%
        self.assertLess(sampled_ids.count("infinite"), 10)

    def test_island_id_wrapping(self):
        """Test that island_id wraps around correctly"""
        # Add programs to island 0
        for i in range(5):
            program = Program(
                id=f"prog{i}",
                code=f"def test{i}(): pass",
                language="python",
                metrics={"score": 0.5},
            )
            self.db.add(program, target_island=0)

        # Sample from island_id = 3 (should wrap to 0 since we have 3 islands)
        parent1, _ = self.db.sample_from_island(island_id=3)

        # Sample from island_id = 0
        random.seed(42)
        parent2, _ = self.db.sample_from_island(island_id=0)

        # Both should be from the same island (island 0)
        self.assertEqual(parent1.metadata.get("island"), 0)
        self.assertEqual(parent2.metadata.get("island"), 0)


if __name__ == "__main__":
    unittest.main()
