import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openevolve import Config, run_evolution
from openevolve.config import LLMModelConfig


class OfflineModel:
    async def generate_with_context(self, system_message, messages, **kwargs):
        return "```python\ndef solve():\n    return 84\n```"


class TestThreadedAPI(unittest.TestCase):
    def test_evolution_in_a_worker_thread(self):
        with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(1) as executor:
            path = Path(directory)
            evaluator = path / "evaluator.py"
            evaluator.write_text(
                "from pathlib import Path\n"
                "def evaluate(program_path):\n"
                "    code = Path(program_path).read_text(encoding='utf-8')\n"
                "    return {'combined_score': 0.95 if 'return 84' in code else 0.75}\n",
                encoding="utf-8",
            )
            config = Config()
            config.llm.models = [
                LLMModelConfig(name="offline-model", init_client=lambda _: OfflineModel())
            ]
            config.evaluator.parallel_evaluations = 1
            config.evaluator.cascade_evaluation = False
            config.diff_based_evolution = False

            result = executor.submit(
                run_evolution,
                initial_program="def solve():\n    return 42\n",
                evaluator=evaluator,
                config=config,
                output_dir=directory,
                iterations=1,
            ).result(timeout=10)

        self.assertEqual(result.metrics, {"combined_score": 0.95})
        self.assertIn("return 84", result.best_code)
