"""Coevolution seed programs are read and written as UTF-8 whatever the locale."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from openevolve import Population, run_coevolution
from openevolve.config import Config, LLMModelConfig


def configuration():
    config = Config()
    config.language = "python"
    config.llm.models = [LLMModelConfig(name="local-test", api_key="test")]
    config.llm.evaluator_models = []
    config.database.num_islands = 2
    config.database.population_size = 20
    config.database.archive_size = 10
    config.evaluator.cascade_evaluation = False
    config.evaluator.max_retries = 0
    return config


class TestCoevolutionUtf8Seeds(unittest.TestCase):
    def test_seeds_round_trip_with_non_utf8_default(self):
        text = "中文"
        real_read_text = Path.read_text
        real_write_text = Path.write_text

        # Simulate a locale whose default text encoding cannot decode the seeds.
        def ascii_read_text(self, *args, encoding=None, errors=None):
            return real_read_text(self, *args, encoding=encoding or "ascii", errors=errors)

        def ascii_write_text(self, data, *args, encoding=None, errors=None):
            return real_write_text(self, data, *args, encoding=encoding or "ascii", errors=errors)

        async def evolve(engine, iterations):
            return engine.database.get_best_program()

        with tempfile.TemporaryDirectory() as root:
            specs = {}
            for name in ("blue", "red"):
                source = Path(root) / f"{name}.py"
                source.write_text(f"# {text}\n0\n", encoding="utf-8")
                specs[name] = Population(source, configuration())

            def evaluate(path, name, opponents):
                return {"combined_score": 1.0}

            with (
                patch("openevolve.coevolution.OpenEvolve.run", evolve),
                patch.object(Path, "read_text", ascii_read_text),
                patch.object(Path, "write_text", ascii_write_text),
            ):
                result = run_coevolution(
                    specs,
                    evaluate,
                    output_dir=str(Path(root) / "output"),
                    evaluation_id="utf8-seeds",
                    rounds=1,
                    iterations_per_phase=1,
                    opponent_count=2,
                )

        for name in ("blue", "red"):
            self.assertIn(text, result.champions[name].code)


if __name__ == "__main__":
    unittest.main()
