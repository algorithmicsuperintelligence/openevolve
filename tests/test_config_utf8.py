"""Configuration files are read as UTF-8 even when the locale default is not."""

import builtins
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from openevolve.config import Config


class TestConfigUtf8(unittest.TestCase):
    def test_yaml_with_non_ascii_is_read_as_utf8(self):
        template_dir = "模板"
        config_text = "# 配置文件\nprompt:\n" f'  template_dir: "{template_dir}"\n'

        # Simulate a locale whose default text encoding cannot decode the file.
        real_open = builtins.open

        def ascii_default_open(file, mode="r", *args, **kwargs):
            if "b" not in mode and "encoding" not in kwargs and not args:
                kwargs["encoding"] = "ascii"
            return real_open(file, mode, *args, **kwargs)

        with tempfile.TemporaryDirectory() as root:
            config_path = os.path.join(root, "config.yaml")
            with real_open(config_path, "w", encoding="utf-8") as f:
                f.write(config_text)

            with mock.patch("builtins.open", ascii_default_open):
                config = Config.from_yaml(config_path)

        self.assertEqual(config.prompt.template_dir, str((Path(root) / template_dir).resolve()))


if __name__ == "__main__":
    unittest.main()
