"""Failed evaluations must rank behind valid programs in migration, eviction and
island-best recovery, as they already do in get_best_program (#629).

A timeout that reports {"combined_score": 0.0, "timeout": True} has a higher raw
fitness than a valid program whose score is negative (e.g. a loss of -5.0).
Ranking those decisions by raw fitness sent the failure to the neighbouring
islands, evicted the valid solution first, and made the failure an island's best.
"""

import tempfile
import unittest

from openevolve.config import DatabaseConfig
from openevolve.database import Program, ProgramDatabase

VALID = {"combined_score": -5.0}
TIMEOUT = {"combined_score": 0.0, "timeout": True}


class TestFailedEvaluationRanking(unittest.TestCase):
    def _db(self, **overrides):
        config = DatabaseConfig(
            db_path=tempfile.mkdtemp(),
            in_memory=True,
            num_islands=3,
            migration_rate=0.1,  # one migration slot per island
            feature_dimensions=["complexity"],
            **overrides,
        )
        return ProgramDatabase(config)

    def _add(self, db, pid, metrics, island=0, code=None):
        db.add(
            Program(id=pid, code=code or f"x = '{pid}'", metrics=dict(metrics)),
            target_island=island,
        )

    def test_migration_sends_the_valid_program_not_the_failure(self):
        db = self._db()
        self._add(db, "valid", VALID)
        self._add(db, "timeout", TIMEOUT)
        db.migrate_programs()
        migrated_from = {
            db.programs[pid].parent_id
            for island in (1, 2)
            for pid in db.islands[island]
            if db.programs[pid].metadata.get("migrant")
        }
        self.assertEqual(migrated_from, {"valid"})

    def test_eviction_removes_the_failure_before_the_valid_program(self):
        db = self._db(population_size=3)
        # Same code length puts every program in one complexity cell, so only the
        # cell owner is in the protected tier. "best" is also the global best.
        self._add(db, "best", {"combined_score": 10.0}, code="x = 'aaaa'")
        self._add(db, "valid", VALID, code="x = 'bbbb'")
        self._add(db, "timeout", TIMEOUT, code="x = 'cccc'")
        # The fourth program is excluded from eviction as the newly added one, so
        # exactly one of "valid" and "timeout" must go.
        self._add(db, "new", {"combined_score": 1.0}, code="x = 'dddd'")
        self.assertIn("valid", db.programs)
        self.assertNotIn("timeout", db.programs)

    def test_recovered_island_best_is_the_valid_program(self):
        db = self._db()
        self._add(db, "valid", VALID)
        self._add(db, "timeout", TIMEOUT)
        db.island_best_programs[0] = "gone"  # a stale reference, as after a removal
        db._cleanup_stale_island_bests()
        self.assertEqual(db.island_best_programs[0], "valid")


if __name__ == "__main__":
    unittest.main()
