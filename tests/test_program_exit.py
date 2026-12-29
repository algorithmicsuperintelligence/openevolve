"""
Tests that a program that exits the interpreter fails its own evaluation, not the run
"""

import asyncio
import os
import tempfile
import unittest

os.environ.setdefault("OPENAI_API_KEY", "test")

from openevolve.config import Config, EvaluatorConfig, LLMModelConfig
from openevolve.database import Program, ProgramDatabase
from openevolve.evaluator import Evaluator
from openevolve.process_parallel import ProcessParallelController

EVALUATOR = """
import importlib.util


def evaluate(program_path):
    spec = importlib.util.spec_from_file_location("program", program_path)
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    return {"combined_score": program.solve()}
"""

CASCADE = """
from pathlib import Path


def stage(number, program_path):
    if f"exit in stage {number}" in Path(program_path).read_text():
        raise SystemExit(number)
    return {"combined_score": 1.0}


def evaluate(program_path):
    return stage(0, program_path)


def evaluate_stage1(program_path):
    return stage(1, program_path)


def evaluate_stage2(program_path):
    return stage(2, program_path)


def evaluate_stage3(program_path):
    return stage(3, program_path)
"""

GOOD = "def solve():\n    return 1.0\n"
EXITING = {
    "at import, code 0": "import sys\nsys.exit(0)\n",
    "at import, code 1": "import sys\nsys.exit(1)\n",
    "in the call, code 0": "import sys\ndef solve():\n    sys.exit(0)\n",
}


class ProgramExitTestCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name

    def write_evaluator(self, source):
        path = os.path.join(self.directory, "evaluator.py")
        with open(path, "w", encoding="utf-8") as file:
            file.write(source)
        return path


class TestEvaluatorProgramExit(ProgramExitTestCase):
    def evaluator(self, source, **options):
        config = EvaluatorConfig(max_retries=0, timeout=20, **options)
        return Evaluator(config, self.write_evaluator(source))

    def test_exit_fails_the_program_and_the_next_one_is_scored(self):
        evaluator = self.evaluator(EVALUATOR, cascade_evaluation=False)
        for name, code in EXITING.items():
            with self.subTest(name):
                metrics = asyncio.run(evaluator.evaluate_program(code, "exiting"))
                self.assertEqual(metrics, {"error": 0.0})
                artifacts = evaluator.get_pending_artifacts("exiting")
                self.assertIn("SystemExit", artifacts["stderr"])
                self.assertIn(code.splitlines()[-1].strip(), artifacts["traceback"])
        metrics = asyncio.run(evaluator.evaluate_program(GOOD, "good"))
        self.assertEqual(metrics, {"combined_score": 1.0})

    def test_exit_in_a_cascade_stage_fails_that_stage(self):
        evaluator = self.evaluator(CASCADE, cascade_thresholds=[0.5, 0.5])
        for stage in (1, 2, 3):
            with self.subTest(stage=stage):
                code = f"# exit in stage {stage}\n"
                metrics = asyncio.run(evaluator.evaluate_program(code, "exiting"))
                self.assertEqual(metrics[f"stage{stage}_passed"], 0.0)
                self.assertEqual(metrics["error"], 0.0)
                artifacts = evaluator.get_pending_artifacts("exiting")
                self.assertEqual(artifacts["failure_stage"], f"stage{stage}")


class TestRunProgramExit(ProgramExitTestCase):
    def test_run_goes_on_after_a_program_exits(self):
        # A reply that repeats its parent, which can be GOOD, is rejected without an evaluation
        replies = [EXITING["at import, code 0"], EXITING["in the call, code 0"], GOOD + "# 2\n"]

        def init_client(model_config):
            class Model:
                model = "fake"
                last_usage = None

                async def generate_with_context(self, system_message, messages, **kwargs):
                    return f"```python\n{replies.pop(0)}```"

            return Model()

        config = Config()
        config.diff_based_evolution = False
        config.language = "python"
        config.evaluator.parallel_evaluations = 1
        config.evaluator.cascade_evaluation = False
        config.evaluator.max_retries = 0
        config.database.num_islands = 1
        config.llm.models = [LLMModelConfig(name="fake", init_client=init_client)]
        database = ProgramDatabase(config.database)
        database.add(Program(id="first", code=GOOD, metrics={"combined_score": 0.5}))
        scores = {}
        add = database.add

        def record(program, *args, **kwargs):
            scores[program.iteration_found] = program.metrics
            return add(program, *args, **kwargs)

        database.add = record

        controller = ProcessParallelController(config, self.write_evaluator(EVALUATOR), database)
        controller.start()
        self.addCleanup(controller.stop)
        asyncio.run(controller.run_evolution(1, 3, None))

        self.assertEqual(scores, {1: {"error": 0.0}, 2: {"error": 0.0}, 3: {"combined_score": 1.0}})


if __name__ == "__main__":
    unittest.main()
