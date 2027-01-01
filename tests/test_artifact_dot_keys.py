"""Artifact keys that name a directory still round-trip through artifact files"""

import os
import tempfile
import unittest

from openevolve.config import DatabaseConfig
from openevolve.database import Program, ProgramDatabase


class TestArtifactDotKeys(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        config = DatabaseConfig(
            db_path=os.path.join(self.tmp.name, "db"),
            in_memory=True,
            artifact_size_threshold=1,  # every artifact goes to disk
        )
        self.db = ProgramDatabase(config)
        self.db.add(Program(id="p", code="x = 1", metrics={"combined_score": 1.0}))

    def test_dot_keys_are_stored_inside_the_artifact_dir(self):
        artifacts = {".": "one dot", "..": "two dots", "...": "three dots", "a/../b": "path"}
        self.db.store_artifacts("p", artifacts)

        artifact_dir = self.db.programs["p"].artifact_dir
        names = sorted(os.listdir(artifact_dir))
        self.assertEqual(len(names), 4, names)
        for name in names:
            self.assertTrue(os.path.isfile(os.path.join(artifact_dir, name)), name)
            self.assertNotIn(os.sep, name)
        # Nothing was written beside or above the artifact directory
        self.assertEqual(
            os.listdir(os.path.dirname(artifact_dir)), [os.path.basename(artifact_dir)]
        )

        self.assertEqual(self.db.get_artifacts("p"), artifacts)

    def test_keys_that_differ_in_dots_at_the_end_stay_apart(self):
        # Windows drops these dots, so both would be stored in the file "log"
        artifacts = {"log": "no dot", "log.": "a dot", "v1.2": "inner dot"}
        self.db.store_artifacts("p", artifacts)
        self.assertEqual(self.db.get_artifacts("p"), artifacts)


if __name__ == "__main__":
    unittest.main()
