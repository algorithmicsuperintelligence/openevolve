"""An integer metric can be too large for float(), such as a count from a combinatorial search"""

import asyncio
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from openevolve import OpenEvolve, cli
from openevolve.config import Config, DatabaseConfig, EvaluatorConfig, PromptConfig
from openevolve.database import Program, ProgramDatabase
from openevolve.evaluator import Evaluator
from openevolve.process_parallel import meets_target_score
from openevolve.prompt.sampler import PromptSampler
from openevolve.utils.format_utils import format_improvement_safe, format_metrics_safe
from openevolve.utils.metrics_utils import is_failed_evaluation

HUGE = 10**400


class TestLargeIntegerMetrics(unittest.TestCase):
    def _evaluate(self, source, cascade=False):
        with tempfile.TemporaryDirectory() as directory:
            evaluation_file = Path(directory) / "evaluator.py"
            evaluation_file.write_text(source)
            config = EvaluatorConfig(cascade_evaluation=cascade, max_retries=0)
            evaluator = Evaluator(config, str(evaluation_file))
            return asyncio.run(evaluator.evaluate_program("x = 1", "program"))

    def test_evaluation_keeps_its_score(self):
        metrics = self._evaluate(
            "def evaluate(path):\n    return {'combined_score': 0.5, 'states': 10**400}\n"
        )
        self.assertEqual(metrics, {"combined_score": 0.5, "states": HUGE})

    def test_cascade_reaches_the_last_stage(self):
        metrics = self._evaluate(
            "def evaluate_stage1(path):\n    return {'combined_score': 0.6, 'states': 10**400}\n"
            "def evaluate_stage2(path):\n    return {'combined_score': 0.9}\n"
            "def evaluate_stage3(path):\n    return {'combined_score': 0.95}\n"
            "def evaluate(path):\n    return {}\n",
            cascade=True,
        )
        self.assertEqual(metrics["combined_score"], 0.95)
        self.assertEqual(metrics["states"], HUGE)
        self.assertNotIn("error", metrics)

    def test_formatting(self):
        self.assertEqual(format_metrics_safe({"states": HUGE}), f"states={HUGE}")
        self.assertEqual(
            format_improvement_safe({"states": 1, "s": 1.0}, {"states": HUGE, "s": 2.0}),
            "s=+1.0000",
        )

    def test_failure_and_target_checks(self):
        self.assertFalse(is_failed_evaluation({"states": HUGE, "error": 0.0}))
        self.assertFalse(is_failed_evaluation({"stage1_passed": HUGE}))
        self.assertTrue(meets_target_score({"combined_score": HUGE}, 1.0))
        self.assertFalse(meets_target_score({"combined_score": float("inf")}, 1.0))
        self.assertFalse(meets_target_score({"combined_score": float("nan")}, 1.0))

    def test_prompt_history(self):
        program = {"id": "a", "code": "x = 1", "metrics": {"states": HUGE}, "metadata": {}}
        sampler = PromptSampler(PromptConfig())
        self.assertIn(str(HUGE), sampler._format_metrics(program["metrics"]))
        history = sampler._format_evolution_history([program], [program], [program], "python")
        self.assertIn(str(HUGE), history)
        self.assertTrue(sampler._extract_unique_features(program))

    def test_new_best_program_is_logged(self):
        database = ProgramDatabase(DatabaseConfig(in_memory=True))
        database.add(Program(id="a", code="x = 1", metrics={"combined_score": -1.0}))
        database.add(Program(id="b", code="y = 22", metrics={"combined_score": HUGE, "s": 1.0}))
        self.assertEqual(database.best_program_id, "b")

    def test_run_starts_without_combined_score(self):
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "program.py"
            program.write_text("x = 1\n")
            evaluator = Path(directory) / "evaluator.py"
            evaluator.write_text("def evaluate(path):\n    return {'states': 10**400, 's': 0.5}\n")
            config = Config(evaluator=EvaluatorConfig(cascade_evaluation=False))
            engine = OpenEvolve(str(program), str(evaluator), config, output_dir=directory)
            with patch("openevolve.controller.ProcessParallelController") as controller:
                controller.return_value.run_evolution = AsyncMock()
                controller.return_value.produced_no_candidates = False
                best = asyncio.run(engine.run(iterations=1))
        self.assertEqual(best.metrics, {"states": HUGE, "s": 0.5})

    def test_cli_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "program.py"
            program.write_text("x = 1\n")
            best = MagicMock(metrics={"combined_score": 0.5, "states": HUGE, "valid": True})
            engine = MagicMock(output_dir=directory, run=AsyncMock(return_value=best))
            output = io.StringIO()
            with (
                patch("sys.argv", ["openevolve-run", str(program), str(program)]),
                patch.object(cli, "OpenEvolve", return_value=engine),
                contextlib.redirect_stdout(output),
                contextlib.redirect_stderr(output),
            ):
                exit_code = asyncio.run(cli.main_async())
        self.assertEqual(exit_code, 0, output.getvalue())
        self.assertIn(
            f"  combined_score: 0.5000\n  states: {HUGE}\n  valid: True\n", output.getvalue()
        )


if __name__ == "__main__":
    unittest.main()
