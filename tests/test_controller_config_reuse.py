"""A run fills in values such as the detected language and the derived seeds. They must not
end up in the config of the caller, where the next run would take them for settings."""

import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from openevolve import Config, OpenEvolve
from openevolve.config import LLMModelConfig


class TestControllerConfigReuse(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = Config()
        self.config.llm.models = [
            LLMModelConfig(name="offline-model", api_key="test-key", api_base="http://localhost:1")
        ]
        self.config.llm.evaluator_models = list(self.config.llm.models)

    def _controller(self, name, code):
        program = self.root / name
        program.write_text(code, encoding="utf-8")
        evaluator = self.root / "evaluator.py"
        evaluator.write_text(
            "def evaluate(program_path):\n    return {'combined_score': 1.0}\n", encoding="utf-8"
        )
        controller = OpenEvolve(
            str(program), str(evaluator), self.config, output_dir=str(self.root / f"out_{name}")
        )
        self.addCleanup(controller.close)
        return controller

    def test_each_run_detects_its_own_language_and_suffix(self):
        cpp = self._controller("solver.cpp", "#include <vector>\nint main() { return 0; }\n")
        python = self._controller("solver.py", "def solve():\n    return 1\n")

        self.assertEqual((cpp.config.language, cpp.config.file_suffix), ("cpp", ".cpp"))
        self.assertEqual((python.config.language, python.config.file_suffix), ("python", ".py"))

    def test_each_run_derives_its_own_llm_seed(self):
        seeds = []
        for seed in (1, 2):
            self.config.random_seed = seed
            controller = self._controller("solver.py", "def solve():\n    return 1\n")
            llm = controller.config.llm
            seeds.append(llm.models[0].random_seed)
            self.assertEqual(llm.evaluator_models[0].random_seed, llm.models[0].random_seed)

        self.assertNotEqual(seeds[0], seeds[1])

    def test_config_of_the_caller_is_unchanged(self):
        self.config.llm.system_message = "Improve the program."
        self.config.llm.manual_mode = True
        before = asdict(self.config)
        self._controller("solver.py", "def solve():\n    return 1\n")

        self.assertEqual(asdict(self.config), before)


if __name__ == "__main__":
    unittest.main()
