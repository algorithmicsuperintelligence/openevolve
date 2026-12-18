"""Exercise configuration groups through the public configuration loader."""

import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from openevolve.cli import parse_args
from openevolve.config import Config, load_config


class TestHydraConfig(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        prompts = self.root / "prompt"
        prompts.mkdir()
        (prompts / "short.yaml").write_text(
            "num_top_programs: 1\ntemplate_dir: templates\n", encoding="utf-8"
        )
        (prompts / "long.yaml").write_text("num_top_programs: 8\n", encoding="utf-8")
        self.config = self.root / "run.yaml"
        self.config.write_text(
            "defaults:\n  - prompt: short\n  - _self_\n"
            "max_iterations: 17\ncheckpoint_interval: ${max_iterations}\n",
            encoding="utf-8",
        )

    def test_group_and_interpolation_reach_public_loader(self):
        config = load_config(self.config)
        self.assertEqual(config.prompt.num_top_programs, 1)
        self.assertEqual(config.prompt.template_dir, str(self.root / "templates"))
        self.assertEqual(config.checkpoint_interval, 17)

    def test_cli_overrides_can_select_groups_and_set_values(self):
        argv = [
            "openevolve-run",
            "program.py",
            "evaluator.py",
            "-c",
            str(self.config),
            "--config-override",
            "prompt=long",
            "--config-override",
            "max_iterations=9",
        ]
        with patch.object(sys, "argv", argv):
            args = parse_args()
        config = load_config(args.config, overrides=args.config_override)
        self.assertEqual(config.prompt.num_top_programs, 8)
        self.assertEqual(config.checkpoint_interval, 9)

    def test_plain_yaml_keeps_its_existing_environment_syntax_without_hydra(self):
        self.config.write_text("llm:\n  api_key: ${TEST_MODEL_KEY}\n", encoding="utf-8")
        with (
            patch.dict(sys.modules, {"hydra": None}),
            patch.dict(os.environ, {"TEST_MODEL_KEY": "test-key"}),
        ):
            self.assertEqual(Config.from_yaml(self.config).llm.api_key, "test-key")

    def test_group_without_extra_explains_how_to_install_it(self):
        with patch.dict(sys.modules, {"hydra": None}):
            with self.assertRaisesRegex(ImportError, r"openevolve\[hydra\]"):
                Config.from_yaml(self.config)

    def test_override_requires_a_file(self):
        with self.assertRaisesRegex(ValueError, "config file"):
            load_config(overrides=["max_iterations=1"])

    def test_selector_with_yml_extension_identifies_the_required_suffix(self):
        renamed = self.config.rename(self.root / "run.yml")
        with self.assertRaisesRegex(ValueError, r"\.yaml extension"):
            load_config(renamed)

    def test_override_enables_composition_for_a_plain_file(self):
        self.config.write_text("max_iterations: 2\n", encoding="utf-8")
        self.assertEqual(load_config(self.config, overrides=["max_iterations=7"]).max_iterations, 7)

    def test_invalid_group_does_not_leave_a_hydra_session(self):
        from hydra.errors import MissingConfigException

        with self.assertRaises(MissingConfigException):
            load_config(self.config, overrides=["prompt=missing"])
        self.assertEqual(load_config(self.config).prompt.num_top_programs, 1)

    def test_existing_hydra_app_retains_its_session(self):
        from hydra import compose, initialize_config_dir

        with initialize_config_dir(config_dir=str(self.root), version_base="1.3"):
            with self.assertRaisesRegex(ValueError, "Hydra.*initialized"):
                load_config(self.config)
            self.assertEqual(compose(config_name="run").prompt.num_top_programs, 1)

    def test_concurrent_loads_use_their_own_overrides(self):
        def read(limit):
            return load_config(
                self.config, overrides=[f"max_iterations={limit}"]
            ).checkpoint_interval

        with ThreadPoolExecutor(max_workers=2) as executor:
            self.assertEqual(list(executor.map(read, [1, 2, 3, 4])), [1, 2, 3, 4])
