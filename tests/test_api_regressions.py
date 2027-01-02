"""
Regression tests for the library API in openevolve/api.py.

The OpenEvolve controller is swapped for a small stub (the same boundary
tests/test_api_utf8_inputs.py uses), so these tests check how run_evolution and
the evolve_* helpers build configs, prepare files, wrap evaluators, clean up and
shape the result -- without any LLM or evolution run.
"""

import importlib.util
import math
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from openevolve import api
from openevolve.api import (
    EvolutionResult,
    evolve_algorithm,
    evolve_code,
    evolve_function,
    run_evolution,
)
from openevolve.config import Config, LLMModelConfig
from openevolve.database import Program


def module_level_evaluator(program_path):
    """Picklable with plain pickle (needed for the no-cloudpickle fallback)."""
    return {"combined_score": 0.75, "path_seen": os.path.basename(program_path)}


def load_evaluate(path):
    spec = importlib.util.spec_from_file_location(f"eval_{abs(hash(path))}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.evaluate


def offline_config(**evaluator_overrides):
    config = Config()
    config.llm.models = [LLMModelConfig(name="stub", api_key="stub")]
    for key, value in evaluator_overrides.items():
        setattr(config.evaluator, key, value)
    return config


class StubController:
    """Records what run_evolution hands the controller and returns a canned program."""

    instances = []
    best_program = None
    run_error = None

    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.output_dir = kwargs.get("output_dir")
        # Snapshot the prepared files while they still exist
        with open(kwargs["initial_program_path"], encoding="utf-8") as f:
            self.program_text = f.read()
        with open(kwargs["evaluation_file"], encoding="utf-8") as f:
            self.evaluator_text = f.read()
        self.output_dir_existed = os.path.isdir(self.output_dir)
        StubController.instances.append(self)

    async def run(self, **kwargs):
        self.run_kwargs = kwargs
        if StubController.run_error is not None:
            raise StubController.run_error
        return StubController.best_program


class ApiTestCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        StubController.instances = []
        StubController.best_program = None
        StubController.run_error = None
        patcher = mock.patch.object(api, "OpenEvolve", StubController)
        patcher.start()
        self.addCleanup(patcher.stop)

        self.program_file = self.root / "program.py"
        self.program_file.write_text(
            "# EVOLVE-BLOCK-START\ndef solve():\n    return 1\n# EVOLVE-BLOCK-END\n",
            encoding="utf-8",
        )
        self.evaluator_file = self.root / "evaluator.py"
        self.evaluator_file.write_text(
            "def evaluate(program_path):\n    return {'combined_score': 1.0}\n",
            encoding="utf-8",
        )

    @property
    def controller(self):
        self.assertEqual(len(StubController.instances), 1)
        return StubController.instances[0]

    def run_api(self, **kwargs):
        kwargs.setdefault("initial_program", self.program_file)
        kwargs.setdefault("evaluator", self.evaluator_file)
        kwargs.setdefault("config", offline_config())
        return run_evolution(**kwargs)


class TestConfigConstruction(ApiTestCase):
    def test_config_none_without_models_raises(self):
        with self.assertRaisesRegex(ValueError, "No LLM models configured"):
            run_evolution(self.program_file, self.evaluator_file, config=None)
        self.assertEqual(StubController.instances, [])

    def test_config_object_without_models_raises(self):
        with self.assertRaisesRegex(ValueError, "No LLM models configured"):
            run_evolution(self.program_file, self.evaluator_file, config=Config())

    def test_config_object_is_passed_through(self):
        config = offline_config()
        config.max_iterations = 33
        self.run_api(config=config)
        passed = self.controller.init_kwargs["config"]
        self.assertEqual(passed.max_iterations, 33)
        self.assertEqual([m.name for m in passed.llm.models], ["stub"])

    def test_config_from_yaml_path_str_and_path(self):
        yaml_path = self.root / "config.yaml"
        yaml_path.write_text(
            textwrap.dedent("""
                max_iterations: 21
                llm:
                  models:
                    - name: "yaml-model"
                      api_key: "k"
                """),
            encoding="utf-8",
        )
        for value in (str(yaml_path), yaml_path):
            with self.subTest(type=type(value).__name__):
                StubController.instances = []
                self.run_api(config=value)
                config = self.controller.init_kwargs["config"]
                self.assertEqual(config.max_iterations, 21)
                self.assertEqual([m.name for m in config.llm.models], ["yaml-model"])

    def test_missing_config_path_raises(self):
        with self.assertRaises(FileNotFoundError):
            self.run_api(config=str(self.root / "missing.yaml"))

    def test_run_arguments_forwarded(self):
        selector = mock.Mock()
        strategy = mock.Mock()
        self.run_api(
            iterations=4,
            target_score=0.8,
            checkpoint_path="/some/checkpoint",
            island_selector=selector,
            population_strategy=strategy,
        )
        self.assertEqual(
            self.controller.run_kwargs,
            {"iterations": 4, "target_score": 0.8, "checkpoint_path": "/some/checkpoint"},
        )
        self.assertIs(self.controller.init_kwargs["island_selector"], selector)
        self.assertIs(self.controller.init_kwargs["population_strategy"], strategy)

    def test_cascade_disabled_for_plain_evaluator_without_mutating_config(self):
        config = offline_config(cascade_evaluation=True)
        self.run_api(config=config)
        self.assertFalse(self.controller.init_kwargs["config"].evaluator.cascade_evaluation)
        self.assertTrue(config.evaluator.cascade_evaluation)

    def test_cascade_kept_for_staged_evaluator(self):
        self.evaluator_file.write_text(
            "def evaluate(p):\n    return {}\n" "def evaluate_stage1(p):\n    return {}\n",
            encoding="utf-8",
        )
        config = offline_config(cascade_evaluation=True)
        self.run_api(config=config)
        self.assertTrue(self.controller.init_kwargs["config"].evaluator.cascade_evaluation)


class TestOutputDirAndCleanup(ApiTestCase):
    def test_default_uses_temp_dir_and_removes_it(self):
        result = self.run_api(initial_program="def solve():\n    return 2\n")
        out = self.controller.output_dir
        self.assertTrue(self.controller.output_dir_existed)
        self.assertTrue(os.path.basename(out).startswith("openevolve_"))
        self.assertFalse(os.path.exists(out))
        self.assertIsNone(result.output_dir)

    def test_cleanup_false_keeps_output_dir(self):
        out = self.root / "keep" / "here"
        result = self.run_api(output_dir=str(out), cleanup=False)
        self.assertEqual(self.controller.output_dir, str(out))
        self.assertTrue(out.is_dir())
        self.assertEqual(result.output_dir, str(out))

    def test_cleanup_false_without_output_dir_uses_default_folder(self):
        cwd = os.getcwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, cwd)
        result = self.run_api(cleanup=False)
        self.assertEqual(result.output_dir, "openevolve_output")
        self.assertTrue((self.root / "openevolve_output").is_dir())

    def test_explicit_output_dir_survives_cleanup(self):
        out = self.root / "user_out"
        (out).mkdir()
        (out / "keep.txt").write_text("x")
        result = self.run_api(output_dir=str(out), cleanup=True)
        self.assertTrue((out / "keep.txt").exists())
        # The folder is still on disk, so the result must point at it
        self.assertEqual(result.output_dir, str(out))

    def test_user_files_are_never_deleted(self):
        self.run_api(cleanup=True)
        self.assertEqual(
            self.controller.init_kwargs["initial_program_path"], str(self.program_file)
        )
        self.assertEqual(self.controller.init_kwargs["evaluation_file"], str(self.evaluator_file))
        self.assertTrue(self.program_file.exists())
        self.assertTrue(self.evaluator_file.exists())

    def test_evaluator_string_file_removed_with_explicit_output_dir(self):
        self.run_api(
            evaluator="def evaluate(program_path):\n    return {'combined_score': 0.1}\n",
            output_dir=str(self.root / "out"),
            cleanup=True,
        )
        self.assertIn("combined_score", self.controller.evaluator_text)
        self.assertFalse(os.path.exists(self.controller.init_kwargs["evaluation_file"]))

    def test_generated_files_removed_with_explicit_output_dir(self):
        self.run_api(
            initial_program="def solve():\n    return 3\n",
            evaluator=module_level_evaluator,
            output_dir=str(self.root / "out"),
            cleanup=True,
        )
        kwargs = self.controller.init_kwargs
        self.assertFalse(os.path.exists(kwargs["initial_program_path"]))
        self.assertFalse(os.path.exists(kwargs["evaluation_file"]))

    def test_cleanup_happens_when_run_raises(self):
        StubController.run_error = RuntimeError("controller exploded")
        with self.assertRaisesRegex(RuntimeError, "controller exploded"):
            self.run_api(initial_program="def solve():\n    return 4\n")
        out = self.controller.output_dir
        self.assertFalse(os.path.exists(out))

    def test_bad_evaluator_string_raises_and_cleans_up(self):
        before = set(os.listdir(tempfile.gettempdir()))
        with self.assertRaisesRegex(ValueError, "evaluate"):
            self.run_api(
                initial_program="def solve():\n    return 5\n",
                evaluator="def not_the_right_name(p):\n    return {}\n",
            )
        leaked = [
            name
            for name in set(os.listdir(tempfile.gettempdir())) - before
            if name.startswith("openevolve_")
        ]
        self.assertEqual(leaked, [])
        self.assertEqual(StubController.instances, [])

    def test_cleanup_tolerates_already_removed_files(self):
        class DeletingController(StubController):
            async def run(self, **kwargs):
                os.unlink(self.init_kwargs["initial_program_path"])
                return None

        with mock.patch.object(api, "OpenEvolve", DeletingController):
            result = self.run_api(
                initial_program="def solve():\n    return 6\n",
                output_dir=str(self.root / "out"),
            )
        self.assertIsInstance(result, EvolutionResult)


class TestProgramAndEvaluatorPreparation(ApiTestCase):
    def test_code_string_wrapped_in_evolve_block(self):
        self.run_api(initial_program="def solve():\n    return 7\n")
        text = self.controller.program_text
        self.assertTrue(text.startswith("# EVOLVE-BLOCK-START"))
        self.assertTrue(text.rstrip().endswith("# EVOLVE-BLOCK-END"))
        self.assertIn("return 7", text)

    def test_code_with_markers_kept_verbatim(self):
        code = "import math\n# EVOLVE-BLOCK-START\nx = 1\n# EVOLVE-BLOCK-END\n"
        self.run_api(initial_program=code)
        self.assertEqual(self.controller.program_text, code)

    def test_list_of_lines_joined(self):
        self.run_api(initial_program=["def solve():", "    return 8"])
        self.assertIn("def solve():\n    return 8", self.controller.program_text)

    def test_evaluator_code_string(self):
        code = "def evaluate(program_path):\n    return {'combined_score': 0.3}\n"
        self.run_api(evaluator=code)
        self.assertEqual(self.controller.evaluator_text, code)

    def test_callable_evaluator_wrapper_calls_user_function(self):
        captured = {}

        class SpyController(StubController):
            async def run(self, **kwargs):
                evaluate = load_evaluate(self.init_kwargs["evaluation_file"])
                captured["result"] = evaluate("/x/candidate.py")
                captured["again"] = evaluate("/x/other.py")
                return None

        calls = []

        def closure_evaluator(path):
            calls.append(path)
            return {"combined_score": len(calls)}

        with mock.patch.object(api, "OpenEvolve", SpyController):
            self.run_api(evaluator=closure_evaluator)
        self.assertEqual(captured["result"], {"combined_score": 1})
        # The wrapper loads the pickled evaluator once and reuses it
        self.assertEqual(captured["again"], {"combined_score": 2})

    def test_callable_evaluator_without_cloudpickle(self):
        captured = {}

        class SpyController(StubController):
            async def run(self, **kwargs):
                evaluate = load_evaluate(self.init_kwargs["evaluation_file"])
                captured["result"] = evaluate("/x/candidate.py")
                return None

        with (
            mock.patch.dict(sys.modules, {"cloudpickle": None}),
            mock.patch.object(api, "OpenEvolve", SpyController),
        ):
            self.run_api(evaluator=module_level_evaluator)
        self.assertEqual(captured["result"], {"combined_score": 0.75, "path_seen": "candidate.py"})

    def test_callable_evaluator_files_removed_after_run(self):
        self.run_api(evaluator=module_level_evaluator, output_dir=str(self.root / "o"))
        text = self.controller.evaluator_text
        self.assertIn("def evaluate(program_path)", text)
        self.assertFalse(os.path.exists(self.controller.init_kwargs["evaluation_file"]))
        pickles = [
            line.split("open(")[1].split(",")[0].strip("'\"")
            for line in text.splitlines()
            if "open(" in line and ".pkl" in line
        ]
        self.assertEqual(len(pickles), 1)
        self.assertFalse(os.path.exists(pickles[0]))


class TestResultObject(ApiTestCase):
    def test_no_best_program(self):
        result = self.run_api()
        self.assertIsNone(result.best_program)
        self.assertEqual(result.best_score, 0.0)
        self.assertEqual(result.best_code, "")
        self.assertEqual(result.metrics, {})

    def test_best_program_fields(self):
        program = Program(id="p1", code="def solve():\n    return 9\n")
        program.metrics = {"combined_score": 0.7, "speed": 3.0}
        StubController.best_program = program
        result = self.run_api()
        self.assertIs(result.best_program, program)
        self.assertEqual(result.best_code, program.code)
        self.assertEqual(result.metrics, {"combined_score": 0.7, "speed": 3.0})
        self.assertAlmostEqual(result.best_score, 0.7)
        self.assertEqual(repr(result), "EvolutionResult(best_score=0.7000)")

    def test_score_without_combined_score_excludes_feature_dimensions(self):
        config = offline_config()
        config.database.feature_dimensions = ["complexity"]
        program = Program(id="p2", code="x = 1")
        program.metrics = {"accuracy": 0.4, "recall": 0.6, "complexity": 100.0}
        StubController.best_program = program
        result = self.run_api(config=config)
        self.assertAlmostEqual(result.best_score, 0.5)

    def test_program_with_empty_metrics(self):
        program = Program(id="p3", code="x = 2")
        program.metrics = None
        StubController.best_program = program
        result = self.run_api()
        self.assertEqual(result.metrics, {})
        self.assertEqual(result.best_score, 0.0)
        self.assertEqual(result.best_code, "x = 2")


def sample_square(x):
    return x * x


class SampleAlgo:
    def value(self):
        return 3


def sample_benchmark(instance):
    return instance.value() / 4


SAMPLE_SCALE = 4


def evaluate(instance):
    """A benchmark that uses an import and a constant of its module, and has a common name."""
    return {"score": math.sqrt(instance.value()) / SAMPLE_SCALE}


class TestEvolveHelpers(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write(self, name, text):
        path = self.root / name
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        return str(path)

    def evaluator_from(self, run):
        path = self.write(f"gen_eval_{id(run)}.py", run.call_args.kwargs["evaluator"])
        return load_evaluate(path)

    def test_evolve_function_forwards_arguments(self):
        config = offline_config()
        with mock.patch.object(api, "run_evolution") as run:
            evolve_function(sample_square, [(2, 4)], config=config, output_dir="o", cleanup=False)
        kwargs = run.call_args.kwargs
        self.assertEqual(kwargs["iterations"], 100)  # documented default
        self.assertIs(kwargs["config"], config)
        self.assertEqual(kwargs["output_dir"], "o")
        self.assertFalse(kwargs["cleanup"])
        program = kwargs["initial_program"]
        self.assertIn("def sample_square(x):", program)
        # The def line stays outside the editable region
        self.assertLess(program.index("def sample_square"), program.index("EVOLVE-BLOCK-START"))

    def test_evolve_function_evaluator_scores_test_cases(self):
        with mock.patch.object(api, "run_evolution") as run:
            evolve_function(sample_square, [(2, 4), (3, 9)], iterations=1)
        evaluate = self.evaluator_from(run)

        right = self.write("right.py", "def sample_square(x):\n    return x * x\n")
        half = self.write("half.py", "def sample_square(x):\n    return 4\n")
        crash = self.write("crash.py", "def sample_square(x):\n    raise ValueError('no')\n")
        wrong_name = self.write("wrong.py", "def other(x):\n    return x\n")
        broken = self.write("broken.py", "def sample_square(x)\n    return x\n")

        self.assertEqual(evaluate(right)["combined_score"], 1.0)
        res = evaluate(half)
        self.assertEqual(res["combined_score"], 0.5)
        self.assertEqual((res["tests_passed"], res["total_tests"]), (1, 2))
        self.assertEqual(len(res["errors"]), 1)
        self.assertEqual(evaluate(crash)["combined_score"], 0.0)
        for path in (wrong_name, broken):
            res = evaluate(path)
            self.assertEqual(res["combined_score"], 0.0)
            self.assertIn("error", res)

    def test_evolve_function_with_no_test_cases_scores_zero(self):
        with mock.patch.object(api, "run_evolution") as run:
            evolve_function(sample_square, [], iterations=1)
        evaluate = self.evaluator_from(run)
        right = self.write("right.py", "def sample_square(x):\n    return x * x\n")
        self.assertEqual(evaluate(right)["combined_score"], 0.0)

    def test_evolve_function_with_values_whose_repr_is_not_source(self):
        cases = [([], math.inf), ([3, 1], 1), ([Path("a")], Path("a"))]
        with mock.patch.object(api, "run_evolution") as run:
            evolve_function(sample_square, cases, iterations=1)
        evaluate_program = self.evaluator_from(run)
        shortest = self.write(
            "shortest.py",
            "def sample_square(x):\n    return min(x, default=float('inf'))\n",
        )
        self.assertEqual(evaluate_program(shortest)["tests_passed"], 3)

    def test_evolve_function_compares_arrays(self):
        cases = [
            (np.array([3, 1, 2]), np.array([1, 2, 3])),
            (np.array([[2, 1], [0, 5]]), np.array([[1, 2], [0, 5]])),
            ([np.array([2, 1]), 7], [np.array([1, 2]), 7]),
        ]
        with mock.patch.object(api, "run_evolution") as run:
            evolve_function(sample_square, cases, iterations=1)
        evaluate_program = self.evaluator_from(run)
        program = """
            import numpy as np

            def sample_square(x):
                if isinstance(x, list):
                    return [np.sort(x[0]), x[1]]
                return {}
            """
        right = self.write("right.py", program.format("np.sort(x)"))
        unsorted = self.write("unsorted.py", program.format("x"))
        wrong_shape = self.write("wrong_shape.py", program.format("np.sort(x)[:1]"))

        res = evaluate_program(right)
        self.assertEqual((res["combined_score"], res["errors"]), (1.0, []))
        for path in (unsorted, wrong_shape):
            res = evaluate_program(path)
            self.assertEqual(res["tests_passed"], 1)
            self.assertIn("expected", res["errors"][0])

    def test_evolve_function_compares_arrays_in_dicts(self):
        cases = [
            (
                np.array([3, 1, 2]),
                {"sorted": np.array([1, 2, 3]), "ends": [np.array([1, 3])], "size": 3},
            )
        ]
        with mock.patch.object(api, "run_evolution") as run:
            evolve_function(sample_square, cases, iterations=1)
        evaluate_program = self.evaluator_from(run)
        program = """
            import numpy as np

            def sample_square(x):
                s = np.sort(x)
                return {}
            """
        results = {
            "right": ("{'size': 3, 'sorted': s, 'ends': [s[[0, -1]]]}", 1),
            "wrong_array": ("{'size': 3, 'sorted': x, 'ends': [s[[0, -1]]]}", 0),
            "wrong_nested": ("{'size': 3, 'sorted': s, 'ends': [s[[0, 1]]]}", 0),
            "missing_key": ("{'sorted': s, 'ends': [s[[0, -1]]]}", 0),
            "not_a_dict": ("s", 0),
        }
        for name, (value, passed) in results.items():
            with self.subTest(name):
                res = evaluate_program(self.write(f"{name}.py", program.format(value)))
                self.assertEqual(res["tests_passed"], passed)
                self.assertEqual(len(res["errors"]), 1 - passed)

    def test_evolve_function_rejects_lambda(self):
        square = lambda x: x * x  # noqa: E731
        with mock.patch.object(api, "run_evolution") as run:
            with self.assertRaises(ValueError):
                evolve_function(square, [(2, 4)])
        run.assert_not_called()

    def test_evolve_function_keeps_existing_markers(self):
        source = self.write(
            "marked.py",
            """
            def marked(x):
                # EVOLVE-BLOCK-START
                return x
                # EVOLVE-BLOCK-END
            """,
        )
        spec = importlib.util.spec_from_file_location("marked_mod", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with mock.patch.object(api, "run_evolution") as run:
            evolve_function(module.marked, [(1, 1)], iterations=1)
        program = run.call_args.kwargs["initial_program"]
        self.assertEqual(program.count("EVOLVE-BLOCK-START"), 1)
        self.assertEqual(program.count("EVOLVE-BLOCK-END"), 1)

    def test_evolve_algorithm_evaluator(self):
        with mock.patch.object(api, "run_evolution") as run:
            evolve_algorithm(SampleAlgo, sample_benchmark, iterations=2, cleanup=False)
        kwargs = run.call_args.kwargs
        self.assertEqual(kwargs["iterations"], 2)
        self.assertFalse(kwargs["cleanup"])
        self.assertIn("class SampleAlgo", kwargs["initial_program"])
        evaluate = self.evaluator_from(run)

        good = self.write("algo.py", "class SampleAlgo:\n    def value(self):\n        return 2\n")
        # Non-dict benchmark results become {"score": ..., "combined_score": ...}
        self.assertEqual(evaluate(good), {"score": 0.5, "combined_score": 0.5})
        missing = self.write("noalgo.py", "class Other:\n    pass\n")
        self.assertEqual(evaluate(missing)["combined_score"], 0.0)
        failing = self.write(
            "failalgo.py", "class SampleAlgo:\n    def value(self):\n        raise RuntimeError\n"
        )
        self.assertEqual(evaluate(failing)["combined_score"], 0.0)

    def test_evolve_algorithm_benchmark_keeps_its_module_globals(self):
        with mock.patch.object(api, "run_evolution") as run:
            evolve_algorithm(SampleAlgo, evaluate, iterations=1)
        evaluate_program = self.evaluator_from(run)
        good = self.write("algo.py", "class SampleAlgo:\n    def value(self):\n        return 4\n")
        self.assertEqual(evaluate_program(good), {"score": 0.5, "combined_score": 0.5})

    def test_evolve_code_forwards_evaluator_and_iterations(self):
        with mock.patch.object(api, "run_evolution") as run:
            evolve_code("x = 1", module_level_evaluator, iterations=5, target_score=1.0)
        run.assert_called_once_with(
            initial_program="x = 1",
            evaluator=module_level_evaluator,
            iterations=5,
            target_score=1.0,
        )

    def test_public_exports(self):
        import openevolve

        for name in (
            "run_evolution",
            "evolve_function",
            "evolve_algorithm",
            "evolve_code",
            "EvolutionResult",
            "Config",
            "OpenEvolve",
            "EvolutionFailedError",
        ):
            self.assertIn(name, openevolve.__all__)
            self.assertTrue(hasattr(openevolve, name))


if __name__ == "__main__":
    unittest.main()
