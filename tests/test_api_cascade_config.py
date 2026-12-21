import signal
import tempfile
import unittest
from pathlib import Path

from openevolve import Config, run_evolution
from openevolve.config import LLMModelConfig


class TestCascadeConfigReuse(unittest.TestCase):
    def test_direct_evaluation_does_not_disable_cascade_in_the_next_run(self):
        for signum in (signal.SIGINT, signal.SIGTERM):
            self.addCleanup(signal.signal, signum, signal.getsignal(signum))
        config = Config()
        config.llm.models = [
            LLMModelConfig(name="offline-model", api_key="test-key", api_base="http://localhost:1")
        ]
        config.evaluator.cascade_evaluation = True
        config.evaluator.cascade_thresholds = [0.9]
        config.evaluator.parallel_evaluations = 1

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            direct_evaluator = path / "direct_evaluator.py"
            direct_evaluator.write_text(
                "def evaluate(program_path):\n    return {'combined_score': 0.2}\n",
                encoding="utf-8",
            )
            cascade_evaluator = path / "cascade_evaluator.py"
            cascade_evaluator.write_text(
                "def evaluate(program_path):\n    return {'combined_score': 0.2}\n"
                "def evaluate_stage1(program_path):\n    return {'combined_score': 0.8}\n",
                encoding="utf-8",
            )
            options = {
                "initial_program": "def solve():\n    return 42\n",
                "config": config,
                "iterations": 0,
            }
            direct = run_evolution(
                evaluator=direct_evaluator, output_dir=str(path / "direct"), **options
            )
            cascade = run_evolution(
                evaluator=cascade_evaluator, output_dir=str(path / "cascade"), **options
            )

        self.assertEqual(direct.metrics["combined_score"], 0.2)
        self.assertEqual(cascade.metrics["combined_score"], 0.8)
        self.assertTrue(config.evaluator.cascade_evaluation)
