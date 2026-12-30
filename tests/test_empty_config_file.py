"""A config file with no settings (empty or only comments) means all defaults."""

import os
import tempfile
import unittest

from openevolve.config import Config, load_config


class TestEmptyConfigFile(unittest.TestCase):
    def _write(self, text):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = os.path.join(temp.name, "config.yaml")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def test_empty_file_uses_defaults(self):
        config = load_config(self._write(""))
        self.assertEqual(config.max_iterations, Config().max_iterations)

    def test_comment_only_file_uses_defaults(self):
        config = load_config(self._write("# max_iterations: 10\n# checkpoint_interval: 5\n"))
        self.assertEqual(config.max_iterations, Config().max_iterations)
        self.assertEqual(config.checkpoint_interval, Config().checkpoint_interval)


if __name__ == "__main__":
    unittest.main()
