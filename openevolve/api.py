"""
High-level API for using OpenEvolve as a library
"""

import ast
import asyncio
import inspect
import os
import pickle
import sys
import tempfile
import textwrap
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import cloudpickle

from openevolve.config import Config, LLMModelConfig, load_config
from openevolve.controller import OpenEvolve
from openevolve.database import Program
from openevolve.population import PopulationStrategy
from openevolve.selection import IslandSelector
from openevolve.utils.metrics_utils import get_fitness_score


@dataclass
class EvolutionResult:
    """Result of an evolution run"""

    best_program: Optional[Program]
    best_score: float
    best_code: str
    metrics: Dict[str, Any]
    output_dir: Optional[str]

    def __repr__(self):
        return f"EvolutionResult(best_score={self.best_score:.4f})"


def run_evolution(
    initial_program: Union[str, Path, List[str]],
    evaluator: Union[str, Path, Callable],
    config: Union[str, Path, Config, None] = None,
    iterations: Optional[int] = None,
    output_dir: Optional[str] = None,
    cleanup: bool = True,
    target_score: Optional[float] = None,
    checkpoint_path: Optional[str] = None,
    island_selector: Optional[IslandSelector] = None,
    population_strategy: Optional[PopulationStrategy] = None,
) -> EvolutionResult:
    """
    Run evolution with flexible inputs - the main library API

    Args:
        initial_program: Can be:
            - Path to a program file (str or Path)
            - Program code as a string
            - List of code lines
        evaluator: Can be:
            - Path to an evaluator file (str or Path)
            - Callable function that takes (program_path) and returns metrics dict
        config: Can be:
            - Path to config YAML file (str or Path)
            - Config object
            - None for defaults
        iterations: Number of iterations (overrides config)
        output_dir: Output directory (None for temp directory)
        cleanup: If True, clean up temp files after evolution
        island_selector: Optional callable that chooses an island ID from an
            IslandSelectionContext. When omitted, the existing balanced scheduling is used.
        population_strategy: Optional PopulationStrategy with decision hooks for
            admission, cell replacement, archive membership, eviction, migration,
            and inspiration selection.

    Returns:
        EvolutionResult with best program and metrics

    Examples:
        # Using file paths (original way)
        result = run_evolution(
            'program.py',
            'evaluator.py'
        )

        # Using code strings
        result = run_evolution(
            initial_program='''
                # EVOLVE-BLOCK-START
                def solve(x):
                    return x * 2
                # EVOLVE-BLOCK-END
            ''',
            evaluator=lambda path: {"score": evaluate_program(path)},
            iterations=100
        )

        # Using a custom evaluator function
        def my_evaluator(program_path):
            # Run tests, benchmarks, etc.
            return {"score": 0.95, "runtime": 1.2}

        result = run_evolution(
            initial_program=generate_initial_code(),
            evaluator=my_evaluator
        )
    """
    return asyncio.run(
        _run_evolution_async(
            initial_program,
            evaluator,
            config,
            iterations,
            output_dir,
            cleanup,
            target_score,
            checkpoint_path,
            island_selector,
            population_strategy=population_strategy,
        )
    )


async def _run_evolution_async(
    initial_program: Union[str, Path, List[str]],
    evaluator: Union[str, Path, Callable],
    config: Union[str, Path, Config, None],
    iterations: Optional[int],
    output_dir: Optional[str],
    cleanup: bool,
    target_score: Optional[float] = None,
    checkpoint_path: Optional[str] = None,
    island_selector: Optional[IslandSelector] = None,
    population_strategy: Optional[PopulationStrategy] = None,
) -> EvolutionResult:
    """Async implementation of run_evolution"""

    temp_dir = None
    temp_files = []

    try:
        # Handle configuration
        if config is None:
            config_obj = Config()
        elif isinstance(config, Config):
            config_obj = config
        else:
            config_obj = load_config(str(config))

        # Validate that LLM models are configured
        if not config_obj.llm.models:
            raise ValueError(
                "No LLM models configured. Please provide a config with LLM models, or set up "
                "your configuration with models. For example:\n\n"
                "from openevolve.config import Config, LLMModelConfig\n"
                "config = Config()\n"
                "config.llm.models = [LLMModelConfig(name='gpt-4', api_key='your-key')]\n"
                "result = run_evolution(program, evaluator, config=config)"
            )

        # Set up output directory
        if output_dir is None and cleanup:
            temp_dir = tempfile.mkdtemp(prefix="openevolve_")
            actual_output_dir = temp_dir
        else:
            actual_output_dir = output_dir or "openevolve_output"
            os.makedirs(actual_output_dir, exist_ok=True)

        # Process initial program
        program_path = _prepare_program(initial_program, temp_dir, temp_files)

        # Process evaluator
        evaluator_path = _prepare_evaluator(evaluator, temp_dir, temp_files)

        # Use direct evaluation for this run if the evaluator has no cascade stages.
        if config_obj.evaluator.cascade_evaluation:
            with open(evaluator_path, "r", encoding="utf-8") as f:
                eval_content = f.read()
            if "evaluate_stage1" not in eval_content:
                config_obj = replace(
                    config_obj, evaluator=replace(config_obj.evaluator, cascade_evaluation=False)
                )

        # Create and run controller
        controller = OpenEvolve(
            initial_program_path=program_path,
            evaluation_file=evaluator_path,
            config=config_obj,
            output_dir=actual_output_dir,
            island_selector=island_selector,
            population_strategy=population_strategy,
        )

        best_program = await controller.run(
            iterations=iterations, target_score=target_score, checkpoint_path=checkpoint_path
        )

        # Prepare result
        best_score = 0.0
        metrics = {}
        best_code = ""

        if best_program:
            best_code = best_program.code
            metrics = best_program.metrics or {}

            if metrics:
                best_score = get_fitness_score(metrics, config_obj.database.feature_dimensions)

        return EvolutionResult(
            best_program=best_program,
            best_score=best_score,
            best_code=best_code,
            metrics=metrics,
            # Only a temp dir is removed on cleanup; any other output dir stays
            output_dir=None if temp_dir else actual_output_dir,
        )

    finally:
        # Cleanup temporary files if requested
        if cleanup:
            for temp_file in temp_files:
                try:
                    os.unlink(temp_file)
                except:
                    pass
            if temp_dir and os.path.exists(temp_dir):
                import shutil

                try:
                    shutil.rmtree(temp_dir)
                except:
                    pass


def _prepare_program(
    initial_program: Union[str, Path, List[str]], temp_dir: Optional[str], temp_files: List[str]
) -> str:
    """Convert program input to a file path"""

    # If already a file path, use it directly
    if isinstance(initial_program, (str, Path)):
        if os.path.exists(str(initial_program)):
            return str(initial_program)

    # Otherwise, treat as code and write to temp file
    if isinstance(initial_program, list):
        code = "\n".join(initial_program)
    else:
        code = str(initial_program)

    # Ensure code has evolution markers if it doesn't already
    if "EVOLVE-BLOCK-START" not in code:
        # Wrap entire code in evolution block
        code = f"""# EVOLVE-BLOCK-START
{code}
# EVOLVE-BLOCK-END"""

    # Write to temp file
    if temp_dir is None:
        temp_dir = tempfile.gettempdir()

    program_file = os.path.join(temp_dir, f"program_{uuid.uuid4().hex[:8]}.py")
    with open(program_file, "w", encoding="utf-8") as f:
        f.write(code)
    temp_files.append(program_file)

    return program_file


def _extract_lambda_source(source: str) -> Optional[str]:
    """Extract a single ``lambda ...`` expression from a source snippet.

    ``inspect.getsource`` on a lambda returns the whole line it appears on, e.g.
    ``evaluator=lambda p: {"score": 0.8},  # comment``. This isolates just the
    ``lambda p: {"score": 0.8}`` expression using a bracket/string-aware scan so a
    trailing comma, comment, or the enclosing call's ``)`` do not leak in.

    Returns the lambda expression string, or None if no lambda is found.
    """
    idx = source.find("lambda")
    if idx == -1:
        return None

    out = []
    depth = 0
    quote = None
    i = idx
    while i < len(source):
        c = source[i]
        if quote is not None:
            out.append(c)
            if c == quote and source[i - 1] != "\\":
                quote = None
        elif c in "\"'":
            quote = c
            out.append(c)
        elif c in "([{":
            depth += 1
            out.append(c)
        elif c in ")]}":
            if depth == 0:
                break  # closing bracket of the enclosing call -> lambda ended
            depth -= 1
            out.append(c)
        elif depth == 0 and (c == "," or c == "#" or c == "\n"):
            break  # top-level comma / comment / newline ends the lambda
        else:
            out.append(c)
        i += 1

    expr = "".join(out).strip()
    return expr or None


def _prepare_evaluator(
    evaluator: Union[str, Path, Callable], temp_dir: Optional[str], temp_files: List[str]
) -> str:
    """Convert evaluator input to a file path"""

    # If already a file path, use it directly
    if isinstance(evaluator, (str, Path)):
        if os.path.exists(str(evaluator)):
            return str(evaluator)

    # If it's a callable, create a wrapper module
    if callable(evaluator):
        try:
            import cloudpickle as _pickle_mod
        except ImportError:
            _pickle_mod = pickle

        # Serialize the callable to a file so subprocess workers can load it
        if temp_dir is None:
            temp_dir = tempfile.gettempdir()

        pickle_path = os.path.join(temp_dir, f"evaluator_{uuid.uuid4().hex[:8]}.pkl")
        with open(pickle_path, "wb") as pf:
            _pickle_mod.dump(evaluator, pf)
        temp_files.append(pickle_path)

        evaluator_code = f"""
# Wrapper for user-provided evaluator function (serialized to disk for cross-process access)
import pickle

_cached_evaluator = None

def evaluate(program_path):
    '''Wrapper that loads the evaluator from a pickle file'''
    global _cached_evaluator
    if _cached_evaluator is None:
        with open({pickle_path!r}, 'rb') as f:
            _cached_evaluator = pickle.load(f)
    return _cached_evaluator(program_path)
"""
    else:
        # Treat as code string
        evaluator_code = str(evaluator)

        # Ensure it has an evaluate function
        if "def evaluate" not in evaluator_code:
            raise ValueError("Evaluator code must contain an 'evaluate(program_path)' function")

    # Write to temp file
    if temp_dir is None:
        temp_dir = tempfile.gettempdir()

    eval_file = os.path.join(temp_dir, f"evaluator_{uuid.uuid4().hex[:8]}.py")
    with open(eval_file, "w", encoding="utf-8") as f:
        f.write(evaluator_code)
    temp_files.append(eval_file)

    return eval_file


# Additional helper functions for common use cases


def _mark_python_body(source: str) -> str:
    """Keep the definition header outside the editable region."""
    if "EVOLVE-BLOCK-START" in source:
        return source

    definition = ast.parse(source).body[0]
    if not isinstance(definition, (ast.FunctionDef, ast.ClassDef)):
        raise ValueError("Expected a Python function or class definition")
    first = definition.body[0]
    decorators = getattr(first, "decorator_list", [])
    start = min([first.lineno, *(decorator.lineno for decorator in decorators)]) - 1
    end = definition.end_lineno
    assert end is not None
    lines = source.split("\n")
    line = lines[start].encode("utf-8")
    prefix = line[: first.col_offset].decode("utf-8")
    if prefix.strip():
        # A same-line suite needs a new line so the markers can enclose it.
        indent = " " * 4
        body = line[first.col_offset :].decode("utf-8")
        lines[start : start + 1] = [prefix.rstrip(), indent + body]
        start += 1
        end += 1
    else:
        indent = prefix

    lines.insert(end, f"{indent}# EVOLVE-BLOCK-END")
    lines.insert(start, f"{indent}# EVOLVE-BLOCK-START")
    return "\n".join(lines)


def evolve_function(
    func: Callable, test_cases: List[Tuple[Any, Any]], iterations: int = 100, **kwargs
) -> EvolutionResult:
    """
    Evolve a Python function based on test cases

    Args:
        func: Initial function to evolve
        test_cases: List of (input, expected_output) tuples
        iterations: Number of evolution iterations
        **kwargs: Additional arguments for run_evolution

    Returns:
        EvolutionResult with optimized function

    Example:
        def initial_sort(arr):
            # Slow bubble sort
            for i in range(len(arr)):
                for j in range(len(arr)-1):
                    if arr[j] > arr[j+1]:
                        arr[j], arr[j+1] = arr[j+1], arr[j]
            return arr

        result = evolve_function(
            initial_sort,
            test_cases=[
                ([3, 1, 2], [1, 2, 3]),
                ([5, 2, 8, 1], [1, 2, 5, 8]),
            ],
            iterations=50
        )
        print(f"Optimized function score: {result.best_score}")
    """

    # Get function source code
    func_source = _mark_python_body(textwrap.dedent(inspect.getsource(func)))
    func_name = func.__name__

    # Create a self-contained evaluator as a code string so it works in subprocesses.
    # Closure-based evaluators fail with process-based parallelism because subprocess
    # workers cannot access the parent process's memory. The test cases are pickled because
    # the repr of many values, such as float("inf"), is not valid source code.
    evaluator_code = f"""
import importlib.util
import copy
import pickle

import numpy as np

FUNC_NAME = {func_name!r}
TEST_CASES = pickle.loads({cloudpickle.dumps(test_cases)!r})

def is_expected(result, expected):
    try:
        return bool(result == expected)
    except ValueError:
        # Arrays compare element by element, also when they are inside a list, tuple or dict
        if isinstance(expected, (list, tuple)) and type(result) is type(expected):
            return len(result) == len(expected) and all(map(is_expected, result, expected))
        if isinstance(expected, dict) and isinstance(result, dict):
            return result.keys() == expected.keys() and all(
                is_expected(result[key], expected[key]) for key in expected
            )
        return np.array_equal(result, expected)

def evaluate(program_path):
    '''Auto-generated evaluator for evolve_function'''
    # Load the evolved program
    spec = importlib.util.spec_from_file_location("evolved", program_path)
    if spec is None or spec.loader is None:
        return {{"combined_score": 0.0, "score": 0.0, "error": "Failed to load program"}}

    module = importlib.util.module_from_spec(spec)

    try:
        spec.loader.exec_module(module)
    except Exception as e:
        return {{"combined_score": 0.0, "score": 0.0, "error": f"Failed to execute program: {{str(e)}}"}}

    if not hasattr(module, FUNC_NAME):
        return {{"combined_score": 0.0, "score": 0.0, "error": f"Function '{{FUNC_NAME}}' not found"}}

    evolved_func = getattr(module, FUNC_NAME)
    correct = 0
    total = len(TEST_CASES)
    errors = []

    for input_val, expected in TEST_CASES:
        try:
            # Workers reuse TEST_CASES, so isolate even nested mutations between candidates.
            result = evolved_func(copy.deepcopy(input_val))
            if is_expected(result, expected):
                correct += 1
            else:
                errors.append(f"Input {{input_val}}: expected {{expected}}, got {{result}}")
        except Exception as e:
            errors.append(f"Input {{input_val}}: {{str(e)}}")

    score = correct / total if total > 0 else 0.0
    return {{
        "combined_score": score,
        "score": score,
        "test_pass_rate": score,
        "tests_passed": correct,
        "total_tests": total,
        "errors": errors[:3],
    }}
"""

    return run_evolution(
        initial_program=func_source, evaluator=evaluator_code, iterations=iterations, **kwargs
    )


def _pickle_benchmark(benchmark: Callable) -> bytes:
    """Pickle a benchmark together with the globals it uses, such as imports and helpers."""
    module = sys.modules.get(getattr(benchmark, "__module__", None) or "")
    if module is None or not inspect.isfunction(benchmark):
        return cloudpickle.dumps(benchmark)
    # cloudpickle stores only the name of a function from an importable module. The
    # evaluator must not depend on that module, so ask for the function itself.
    cloudpickle.register_pickle_by_value(module)
    try:
        return cloudpickle.dumps(benchmark)
    finally:
        cloudpickle.unregister_pickle_by_value(module)


def evolve_algorithm(
    algorithm_class: type, benchmark: Callable, iterations: int = 100, **kwargs
) -> EvolutionResult:
    """
    Evolve an algorithm class based on a benchmark

    Args:
        algorithm_class: Initial algorithm class to evolve
        benchmark: Function that takes an instance and returns metrics
        iterations: Number of evolution iterations
        **kwargs: Additional arguments for run_evolution

    Returns:
        EvolutionResult with optimized algorithm

    Example:
        class SortAlgorithm:
            def sort(self, arr):
                # Simple bubble sort
                return sorted(arr)  # placeholder

        def benchmark_sort(instance):
            import time
            test_data = [list(range(100, 0, -1))]  # Reverse sorted

            start = time.time()
            for data in test_data:
                result = instance.sort(data.copy())
                if result != sorted(data):
                    return {"score": 0.0}

            duration = time.time() - start
            return {
                "score": 1.0,
                "runtime": duration,
                "performance": 1.0 / (duration + 0.001)
            }

        result = evolve_algorithm(SortAlgorithm, benchmark_sort, iterations=50)
    """

    # Get class source code
    class_source = _mark_python_body(textwrap.dedent(inspect.getsource(algorithm_class)))

    # Create a self-contained evaluator as a code string so it works in subprocesses.
    # The benchmark is pickled so that it keeps the imports, helpers and constants it uses.
    class_name = algorithm_class.__name__

    evaluator_code = f"""
import importlib.util
import pickle

CLASS_NAME = {class_name!r}
BENCHMARK = pickle.loads({_pickle_benchmark(benchmark)!r})

def evaluate(program_path):
    '''Auto-generated evaluator for evolve_algorithm'''
    spec = importlib.util.spec_from_file_location("evolved", program_path)
    if spec is None or spec.loader is None:
        return {{"combined_score": 0.0, "score": 0.0, "error": "Failed to load program"}}

    module = importlib.util.module_from_spec(spec)

    try:
        spec.loader.exec_module(module)
    except Exception as e:
        return {{"combined_score": 0.0, "score": 0.0, "error": f"Failed to execute program: {{str(e)}}"}}

    if not hasattr(module, CLASS_NAME):
        return {{"combined_score": 0.0, "score": 0.0, "error": f"Class '{{CLASS_NAME}}' not found"}}

    AlgorithmClass = getattr(module, CLASS_NAME)

    try:
        instance = AlgorithmClass()
        metrics = BENCHMARK(instance)
        if not isinstance(metrics, dict):
            metrics = {{"score": metrics}}
        if "combined_score" not in metrics:
            metrics["combined_score"] = metrics.get("score", 0.0)
        return metrics
    except Exception as e:
        return {{"combined_score": 0.0, "score": 0.0, "error": str(e)}}
"""

    return run_evolution(
        initial_program=class_source, evaluator=evaluator_code, iterations=iterations, **kwargs
    )


def evolve_code(
    initial_code: str, evaluator: Callable[[str], Dict[str, Any]], iterations: int = 100, **kwargs
) -> EvolutionResult:
    """
    Evolve arbitrary code with a custom evaluator

    Args:
        initial_code: Initial code to evolve
        evaluator: Function that takes a program path and returns metrics
        iterations: Number of evolution iterations
        **kwargs: Additional arguments for run_evolution

    Returns:
        EvolutionResult with optimized code

    Example:
        initial_code = '''
        def fibonacci(n):
            if n <= 1:
                return n
            return fibonacci(n-1) + fibonacci(n-2)
        '''

        def eval_fib(program_path):
            # Evaluate fibonacci implementation
            import importlib.util
            import time

            spec = importlib.util.spec_from_file_location("fib", program_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            try:
                start = time.time()
                result = module.fibonacci(20)
                duration = time.time() - start

                correct = result == 6765
                return {
                    "score": 1.0 if correct else 0.0,
                    "runtime": duration,
                    "correctness": correct
                }
            except:
                return {"score": 0.0}

        result = evolve_code(initial_code, eval_fib, iterations=50)
    """
    return run_evolution(
        initial_program=initial_code, evaluator=evaluator, iterations=iterations, **kwargs
    )
