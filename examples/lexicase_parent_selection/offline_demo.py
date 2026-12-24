"""Offline demo: default vs epsilon-lexicase parent selection, no API key needed.

Runs the real OpenEvolve controller loop (island scheduling, parent sampling,
MAP-Elites admission, migration, best tracking). The worker pool is replaced
by a deterministic local stand-in: a seeded mock generator mutates the
parent's W vector, and children are scored by executing their code with this
example's evaluator. No LLM or network calls are made.

Usage:
    python examples/lexicase_parent_selection/offline_demo.py [--seeds 1 2 3] [--iterations 150]
"""

import argparse
import asyncio
import importlib.util
import json
import random
import tempfile
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from openevolve.config import Config, LexicaseCase, LexicaseSelectionConfig
from openevolve.controller import OpenEvolve
from openevolve.database import Program
from openevolve.process_parallel import SerializableResult

HERE = Path(__file__).resolve().parent
DIM = 6
N_TRAIN = 12

_spec = importlib.util.spec_from_file_location("lexicase_example_evaluator", HERE / "evaluator.py")
_evaluator = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_evaluator)


def evaluate_code(code):
    """Search metrics: training cases only. Holdout never enters the database."""
    namespace = {}
    exec(code, namespace)
    w = namespace["W"]
    train_err = _evaluator.np.abs(
        _evaluator.A_TRAIN @ _evaluator.np.asarray(w) - _evaluator.B_TRAIN
    )
    metrics = {f"case_{i:02d}": float(train_err[i]) for i in range(N_TRAIN)}
    metrics["combined_score"] = float(1.0 / (1.0 + train_err.mean()))
    return metrics


def holdout_of_code(code):
    """Post-hoc independent evaluation; called only on the final best program."""
    namespace = {}
    exec(code, namespace)
    w = _evaluator.np.asarray(namespace["W"])
    err = _evaluator.np.abs(_evaluator.A_HOLDOUT @ w - _evaluator.B_HOLDOUT)
    return float(err.mean())


def parse_w(code):
    line = [l for l in code.splitlines() if l.strip().startswith("W =")][0]
    return json.loads(line.split("=", 1)[1].strip())


def render_w(w):
    return (
        "# EVOLVE-BLOCK-START\nW = "
        + json.dumps([round(float(x), 6) for x in w])
        + "\n# EVOLVE-BLOCK-END\n"
    )


INITIAL_CODE = (HERE / "initial_program.py").read_text()


def build_config(arm, seed, iterations):
    config = Config()
    config.max_iterations = iterations
    config.checkpoint_interval = iterations + 1
    # The controller copies the TOP-LEVEL random_seed into database.random_seed,
    # so it must be set explicitly or the default (42) silently wins.
    config.random_seed = seed
    config.database.num_islands = 3
    config.database.population_size = 60
    config.database.archive_size = 15
    config.database.random_seed = seed
    config.evaluator.parallel_evaluations = 1
    config.prompt.num_inspirations = 2
    config.log_level = "WARNING"
    if arm != "default":
        config.database.lexicase_selection = LexicaseSelectionConfig(
            cases=[LexicaseCase(f"case_{i:02d}", "min") for i in range(N_TRAIN)],
            epsilon_mode="fixed" if arm == "fixed" else "mad",
            epsilon=0.5,
            seed=seed + 1000,
        )
    return config


async def run_one(arm, seed, iterations):
    mut_rng = random.Random(seed)
    submissions = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        initial = tmp / "initial.py"
        initial.write_text(INITIAL_CODE)

        def complete_iteration(worker, iteration, snapshot, parent_id, inspiration_ids):
            submissions.append((iteration, snapshot["sampling_island"], parent_id))
            parent_w = parse_w(snapshot["programs"][parent_id]["code"])
            if mut_rng.random() < 0.3:
                delta = [0.0] * DIM
                delta[mut_rng.randrange(DIM)] = mut_rng.gauss(0.0, 1.0)
            else:
                delta = [mut_rng.gauss(0.0, 0.3) for _ in range(DIM)]
            code = render_w([parent_w[j] + delta[j] for j in range(DIM)])
            program = Program(
                id=f"child_{iteration}",
                parent_id=parent_id,
                code=code,
                metrics=evaluate_code(code),
                iteration_found=iteration,
            )
            future = Future()
            future.set_result(
                SerializableResult(
                    child_program_dict=program.to_dict(),
                    parent_id=parent_id,
                    iteration=iteration,
                    target_island=snapshot["sampling_island"],
                )
            )
            return future

        evaluator = Mock()
        evaluator.evaluate_program = AsyncMock(return_value=evaluate_code(INITIAL_CODE))
        evaluator.get_pending_artifacts.return_value = None
        executor = Mock(spec=ProcessPoolExecutor)
        executor.submit.side_effect = complete_iteration
        with ExitStack() as stack:
            stack.enter_context(
                patch("openevolve.process_parallel.ProcessPoolExecutor", return_value=executor)
            )
            stack.enter_context(patch("openevolve.controller.Evaluator", return_value=evaluator))
            stack.enter_context(patch("openevolve.controller.LLMEnsemble"))
            stack.enter_context(patch("openevolve.controller.signal.signal"))
            stack.enter_context(patch.object(OpenEvolve, "_setup_logging"))
            controller = OpenEvolve(
                initial_program_path=str(initial),
                evaluation_file=str(HERE / "evaluator.py"),
                config=build_config(arm, seed, iterations),
                output_dir=str(tmp / "output"),
            )
            await controller.run(iterations=iterations)

        db = controller.database
        # Leak self-check: no holdout-derived value may exist in search metrics.
        for program in db.programs.values():
            assert not any("holdout" in key for key in program.metrics), program.id
        best = db.get_best_program()
        train = sum(best.metrics[f"case_{i:02d}"] for i in range(N_TRAIN)) / N_TRAIN
        hard = sum(best.metrics[f"case_{i:02d}"] for i in range(8, 12)) / 4
        # Holdout is measured only now, after the search, on the winning code.
        holdout = holdout_of_code(best.code)
        return {
            "train": train,
            "hard": hard,
            "holdout": holdout,
            "best_code": best.code,
            "parents": tuple(submissions),
        }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--iterations", type=int, default=150)
    args = ap.parse_args()

    print(f"{'arm':8s} {'seed':>4s} {'train_mean':>10s} {'hard_mean':>10s} {'holdout_mean':>12s}")
    for seed in args.seeds:
        for arm in ("default", "fixed", "mad"):
            result = await run_one(arm, seed, args.iterations)
            print(
                f"{arm:8s} {seed:4d} {result['train']:10.3f} "
                f"{result['hard']:10.3f} {result['holdout']:12.3f}"
            )


if __name__ == "__main__":
    asyncio.run(main())
