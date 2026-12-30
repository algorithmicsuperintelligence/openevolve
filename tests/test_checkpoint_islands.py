"""Tests for restoring island membership, progress and best programs from disk."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from openevolve.config import DatabaseConfig
from openevolve.database import Program, ProgramDatabase


class TestCheckpointIslandProgress(unittest.TestCase):
    def setUp(self):
        # Resume a real run with two additional islands, one generation before migration.
        checkpoint = (
            Path(__file__).resolve().parents[1]
            / "examples/arc_benchmark/outputs/evaluation_task_0/checkpoints/checkpoint_100"
        )
        with (checkpoint / "metadata.json").open() as f:
            self.saved = json.load(f)
        self.resumed = ProgramDatabase(
            DatabaseConfig(
                db_path=str(checkpoint),
                num_islands=len(self.saved["islands"]) + 2,
                migration_interval=2,
            )
        )

    def test_expansion_preserves_island_bests(self):
        self.assertEqual(
            self.resumed.island_best_programs, self.saved["island_best_programs"] + [None, None]
        )

    def test_expansion_preserves_migration_schedule(self):
        self.assertEqual(self.resumed.island_generations, self.saved["island_generations"] + [0, 0])
        self.assertFalse(self.resumed.should_migrate())
        self.resumed.increment_island_generation()
        self.assertTrue(self.resumed.should_migrate())


class TestCheckpointIslands(unittest.TestCase):
    def setUp(self):
        checkpoint = tempfile.TemporaryDirectory()
        self.addCleanup(checkpoint.cleanup)
        self.checkpoint_path = checkpoint.name
        self.database = ProgramDatabase(DatabaseConfig(in_memory=True, num_islands=2))
        for island in range(2):
            self.database.add(self.make_program(island), target_island=island)
        self.database.save(self.checkpoint_path)

    @staticmethod
    def make_program(index):
        return Program(
            id=f"program_{index}",
            code=f"def solve(): return {index}",
            metrics={"combined_score": index + 1.0},
        )

    def load_database(self, num_islands):
        return ProgramDatabase(
            DatabaseConfig(
                in_memory=True,
                num_islands=num_islands,
                db_path=self.checkpoint_path,
            )
        )

    def test_resume_with_more_islands(self):
        resumed = self.load_database(num_islands=4)

        # Exercise both new islands; their feature maps must not share cells.
        for island in (2, 3):
            resumed.add(self.make_program(island), target_island=island)
            self.assertEqual(resumed.islands[island], {f"program_{island}"})
            self.assertEqual(
                set(resumed.island_feature_maps[island].values()), {f"program_{island}"}
            )

        self.assertEqual(resumed.island_feature_maps[:2], self.database.island_feature_maps)
        self.assertEqual(len(resumed.island_feature_maps), 4)
        self.assertIsNot(resumed.island_feature_maps[2], resumed.island_feature_maps[3])
        self.assertEqual(set(resumed.island_feature_maps[2].values()), {"program_2"})

        resumed.save(self.checkpoint_path)
        reloaded = ProgramDatabase(DatabaseConfig(in_memory=True, num_islands=4))
        reloaded.load(self.checkpoint_path)
        self.assertEqual(reloaded.island_feature_maps, resumed.island_feature_maps)
        self.assertEqual(reloaded.islands, resumed.islands)

    def test_resume_preserves_saved_islands(self):
        for num_islands in (1, 2):
            with self.subTest(num_islands=num_islands):
                resumed = self.load_database(num_islands)
                self.assertEqual(resumed.islands, self.database.islands)
                self.assertEqual(resumed.island_feature_maps, self.database.island_feature_maps)
                resumed.add(self.make_program(2), target_island=1)
                self.assertIn("program_2", resumed.islands[1])
                self.assertIn("program_2", resumed.island_feature_maps[1].values())

    def test_resume_from_program_files_keeps_best_after_worse_addition(self):
        config = DatabaseConfig(
            db_path=os.path.join(self.checkpoint_path, "incremental"),
            num_islands=1,
            population_size=2,
        )
        # add() writes the program before a full checkpoint has been saved.
        ProgramDatabase(config).add(self.make_program(2))
        resumed = ProgramDatabase(config)

        # Add before calling get_best_program(), which can populate the missing ID.
        resumed.add(self.make_program(1))
        self.assertEqual(resumed.get_best_program().id, "program_2")
        self.assertEqual(resumed.island_best_programs, ["program_2"])

        # The population limit must still protect the original best.
        resumed.add(self.make_program(0))
        self.assertIn("program_2", resumed.programs)

    def test_resume_rebuilds_missing_bests_from_saved_islands(self):
        path = Path(self.checkpoint_path) / "metadata.json"
        metadata = json.loads(path.read_text())
        del metadata["island_best_programs"]
        path.write_text(json.dumps(metadata))

        resumed = self.load_database(num_islands=3)
        self.assertEqual(resumed.best_program_id, "program_1")
        self.assertEqual(resumed.island_best_programs, ["program_0", "program_1", None])

    def test_resume_rebuilds_unknown_global_best(self):
        path = Path(self.checkpoint_path) / "metadata.json"
        metadata = json.loads(path.read_text())
        for best_id in ("missing", "", []):
            with self.subTest(best_id=best_id):
                metadata["best_program_id"] = best_id
                path.write_text(json.dumps(metadata))
                resumed = self.load_database(num_islands=2)
                self.assertEqual(resumed.best_program_id, "program_1")

    def test_resume_without_saved_feature_maps(self):
        metadata_path = os.path.join(self.checkpoint_path, "metadata.json")
        with open(metadata_path) as metadata_file:
            metadata = json.load(metadata_file)
        del metadata["island_feature_maps"]
        with open(metadata_path, "w") as metadata_file:
            json.dump(metadata, metadata_file)

        resumed = self.load_database(num_islands=1)
        resumed.add(self.make_program(2), target_island=1)

        self.assertEqual(len(resumed.island_feature_maps), 2)
        self.assertEqual(resumed.island_feature_maps[0], {})
        self.assertEqual(set(resumed.island_feature_maps[1].values()), {"program_2"})


if __name__ == "__main__":
    unittest.main()
