"""Program.to_dict() and evaluate_program() must stay JSON-serializable with numpy metrics.

Evaluators commonly return numpy scalars (``np.mean``/``np.max``/... results). Those
flow into ``Program.metrics`` and are written to disk by ``ProgramDatabase.save``
(``json.dumps(program.to_dict())``) and by evolution-trace export. A numpy scalar there
raises ``TypeError: Object of type int64 is not JSON serializable``.
"""

import asyncio
import json
import os
import tempfile
import unittest

import numpy as np

from openevolve.config import Config
from openevolve.database import Program, ProgramDatabase
from openevolve.evaluator import Evaluator


class TestProgramToDictJsonSerializable(unittest.TestCase):
    def test_numpy_scalar_and_array_metrics(self):
        program = Program(
            id="p",
            code="x = 1",
            metrics={
                "combined_score": np.float64(0.5),
                "count": np.int64(3),
                "ok": np.bool_(True),
                "values": np.array([1.0, 2.0]),
            },
        )

        data = program.to_dict()
        # Before the fix this raised TypeError on int64.
        json.dumps(data)

        m = data["metrics"]
        self.assertIs(type(m["combined_score"]), float)
        self.assertIs(type(m["count"]), int)
        self.assertIs(type(m["ok"]), bool)
        self.assertEqual(m["values"], [1.0, 2.0])

    def test_native_metrics_unchanged(self):
        program = Program(
            id="p",
            code="x = 1",
            metrics={"combined_score": 0.25, "flag": False, "label": "ok", "n": 2},
        )

        data = program.to_dict()
        json.dumps(data)
        self.assertEqual(
            data["metrics"], {"combined_score": 0.25, "flag": False, "label": "ok", "n": 2}
        )

    def test_roundtrip_after_serialization(self):
        program = Program(id="p", code="x = 1", metrics={"combined_score": np.float32(0.5)})
        data = json.loads(json.dumps(program.to_dict()))
        restored = Program(**data)
        self.assertEqual(restored.metrics["combined_score"], 0.5)


class TestEvaluatorCoercesMetrics(unittest.TestCase):
    def test_evaluate_program_returns_native_types(self):
        workdir = tempfile.mkdtemp()
        eval_file = os.path.join(workdir, "myeval.py")
        with open(eval_file, "w", encoding="utf-8") as f:
            f.write(
                "import numpy as np\n"
                "def evaluate(program_path):\n"
                "    return {'combined_score': np.float64(0.5), 'count': np.int64(2),"
                " 'values': np.array([1.0, 2.0])}\n"
            )
        prog_file = os.path.join(workdir, "prog.py")
        with open(prog_file, "w", encoding="utf-8") as f:
            f.write("def f():\n    return 1\n")

        config = Config()
        config.evaluator.cascade_evaluation = False
        config.evaluator.timeout = 10
        evaluator = Evaluator(config.evaluator, eval_file)
        with open(prog_file, encoding="utf-8") as f:
            metrics = asyncio.run(evaluator.evaluate_program(f.read(), "pid"))

        self.assertIs(type(metrics["combined_score"]), float)
        self.assertIs(type(metrics["count"]), int)
        self.assertEqual(metrics["values"], [1.0, 2.0])
        json.dumps(metrics)

    def test_a_program_with_metrics_that_json_does_not_know_can_be_saved(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as workdir:
            eval_file = os.path.join(workdir, "myeval.py")
            with open(eval_file, "w", encoding="utf-8") as f:
                f.write(
                    "import numpy as np\n"
                    "from fractions import Fraction\n"
                    "class Tensor:\n"
                    "    def tolist(self):\n"
                    "        return 0.25\n"
                    "def evaluate(program_path):\n"
                    "    return {'combined_score': Fraction(1, 2), 'error': ValueError('no solution'),"
                    " 'loss': Tensor(), 'wide': np.longdouble(0.5),"
                    " 'cases': {(3, 4): {np.int64(7)}}, 'type': np.float32}\n"
                )
            config = Config()
            config.evaluator.cascade_evaluation = False
            config.evaluator.max_retries = 0
            config.database.in_memory = True
            evaluator = Evaluator(config.evaluator, eval_file)
            metrics = asyncio.run(evaluator.evaluate_program("x = 1", "p"))

            database = ProgramDatabase(config.database)
            database.add(Program(id="p", code="x = 1", metrics=metrics))
            database.save(workdir)
            loaded = ProgramDatabase(config.database)
            loaded.load(workdir)

        self.assertEqual(
            loaded.get("p").metrics,
            {
                "combined_score": 0.5,
                "error": "no solution",
                "loss": 0.25,
                "wide": 0.5,
                "cases": {"(3, 4)": [7]},
                "type": str(np.float32),
            },
        )


if __name__ == "__main__":
    unittest.main()
