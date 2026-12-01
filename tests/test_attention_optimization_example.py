import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from openevolve.config import Config
from openevolve.utils.metrics_utils import get_fitness_score, is_failed_evaluation

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "attention_optimization"


class TestAttentionOptimizationExample(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            "attention_evaluator", EXAMPLE / "evaluator.py"
        )
        cls.module = importlib.util.module_from_spec(spec)
        with patch("shutil.which", return_value="mlir-opt"):
            spec.loader.exec_module(cls.module)

    def test_candidate_path_and_speedup_ranking(self):
        with tempfile.TemporaryDirectory(dir=".") as directory:
            candidate = (Path(directory) / "candidate.py").resolve().relative_to(Path.cwd())
            candidate.write_text("def optimize_attention():\n    return {}\n", encoding="utf-8")
            compiled = subprocess.CompletedProcess([], 0, stdout="module {}", stderr="")
            with (
                patch("subprocess.run", return_value=compiled),
                patch("random.uniform", return_value=1),
                patch("tempfile.gettempdir", return_value=directory),
            ):
                slower = self.module.evaluate(str(candidate))
                faster = self.module.evaluate({"use_shared_memory": True})
                outside = self.module.evaluate(str(EXAMPLE / "initial_program.py"))

        for metrics in (slower, faster):
            self.assertFalse(is_failed_evaluation(metrics), metrics)
            self.assertEqual(get_fitness_score(metrics), metrics["speedup"])
        self.assertGreater(get_fitness_score(faster), get_fitness_score(slower))
        self.assertTrue(is_failed_evaluation(outside))
        self.assertEqual(get_fitness_score(outside), 0.0)

    def test_failures_score_zero(self):
        failed_compile = subprocess.CompletedProcess([], 1, stdout="", stderr="invalid IR")
        with patch("subprocess.run", return_value=failed_compile):
            for metrics, diagnostic in (
                (self.module.evaluate({}), "invalid IR"),
                (self.module.evaluate("missing_candidate.py"), "missing_candidate.py"),
            ):
                self.assertTrue(is_failed_evaluation(metrics), metrics)
                self.assertEqual(get_fitness_score(metrics), 0.0)
                self.assertIn(diagnostic, metrics["error"])

    def test_example_config(self):
        config = Config.from_yaml(EXAMPLE / "config.yaml")
        self.assertFalse(config.evaluator.cascade_evaluation)
        self.assertTrue(config.diff_based_evolution)
        self.assertEqual(config.full_rewrite_probability, 0.0)
        self.assertEqual(config.max_code_length, 55_000)
