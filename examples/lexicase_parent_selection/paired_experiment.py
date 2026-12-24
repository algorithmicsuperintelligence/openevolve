"""Full offline paired-seed comparison: default sampling vs epsilon-lexicase.

This is the complete harness behind the paired-seed tables in the README.
It runs the real OpenEvolve controller loop (island scheduling, parent
sampling, MAP-Elites admission, migration, best tracking) with the real
parent-selection chain. The worker pool is replaced by a deterministic local
stand-in: a seeded mock generator mutates the parent's 6-float W vector
(70% Gaussian sigma=0.3 on all coordinates, 30% single-coordinate sigma=1.0),
with an identical noise sequence per iteration across arms. Children are
scored by executing their code on the training task. No API calls are made.

Leak-free by construction: search metrics are training-only (case_00..11 and
a train-based combined_score). Holdout rows are scored AFTER the run, on the
final best program only, and never enter the database, prompts, selection,
or stopping decisions.

Budget semantics: --iterations is the number of child evaluations per run;
the initial seed evaluation is extra and is NOT counted in evals_to_target.
evals_to_target is the first iteration whose running-best mean training
error is <= --target. hard_cases_covered counts hard cases (08..11) with
best-program error <= 0.5.

Differences from offline_demo.py: this harness starts from a bare W-vector
evolve block (no docstring) and sets diff_based_evolution=False; the demo
uses the example's initial_program.py and default config flags. Both set the
top-level random_seed explicitly (the controller copies it into
database.random_seed; leaving it unset silently forces the default 42).

Usage:
    python examples/lexicase_parent_selection/paired_experiment.py \
        --seeds 1 2 3 --iterations 400 --target 1.5 --out results.json
"""

import argparse
import asyncio
import json
import math
import random
import tempfile
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from openevolve.config import Config, LexicaseCase, LexicaseSelectionConfig
from openevolve.controller import OpenEvolve
from openevolve.database import Program
from openevolve.process_parallel import SerializableResult

DIM = 6
N_TRAIN = 12
N_HOLDOUT = 4
TRUE_W = np.array([1.0, -2.0, 0.5, 3.0, -1.0, 2.0])

_rng = np.random.RandomState(20261224)
A_TRAIN = _rng.randn(N_TRAIN, DIM)
A_TRAIN[8:] *= 6.0  # hard cases: large coefficient norms
B_TRAIN = A_TRAIN @ TRUE_W
A_HOLDOUT = _rng.randn(N_HOLDOUT, DIM) * 2.0
B_HOLDOUT = A_HOLDOUT @ TRUE_W
HARD_CASES = list(range(8, 12))
HARD_COVERAGE_THRESHOLD = 0.5


def train_metrics(w):
    w = np.asarray(w, dtype=float)
    train_err = np.abs(A_TRAIN @ w - B_TRAIN)
    metrics = {f"case_{i:02d}": float(train_err[i]) for i in range(N_TRAIN)}
    metrics["combined_score"] = float(1.0 / (1.0 + train_err.mean()))
    return metrics


def holdout_mean(w):
    """Post-hoc only: never called during the search loop."""
    w = np.asarray(w, dtype=float)
    return float(np.abs(A_HOLDOUT @ w - B_HOLDOUT).mean())


def parse_w(code):
    line = [l for l in code.splitlines() if l.strip().startswith("W =")][0]
    return json.loads(line.split("=", 1)[1].strip())


def render_w(w):
    return (
        "# EVOLVE-BLOCK-START\nW = "
        + json.dumps([round(float(x), 6) for x in w])
        + "\n# EVOLVE-BLOCK-END\n"
    )


INITIAL_CODE = render_w([0.0] * DIM)


def evaluate_code(code):
    ns = {}
    exec(code, ns)
    return train_metrics(ns["W"])


class RunRecorder:
    def __init__(self, seed, arm):
        self.seed = seed
        self.arm = arm
        self.mut_rng = random.Random(seed)
        self.submissions = []
        self.parents_used = set()

    def complete_iteration(self, worker, iteration, snapshot, parent_id, inspiration_ids):
        self.submissions.append((iteration, snapshot["sampling_island"], parent_id))
        self.parents_used.add(parent_id)
        parent_w = parse_w(snapshot["programs"][parent_id]["code"])
        # identical noise sequence per iteration across arms
        if self.mut_rng.random() < 0.3:
            j = self.mut_rng.randrange(DIM)
            delta = [0.0] * DIM
            delta[j] = self.mut_rng.gauss(0.0, 1.0)
        else:
            delta = [self.mut_rng.gauss(0.0, 0.3) for _ in range(DIM)]
        child_w = [parent_w[j] + delta[j] for j in range(DIM)]
        code = render_w(child_w)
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


def build_config(arm, seed, iterations):
    config = Config()
    config.max_iterations = iterations
    config.checkpoint_interval = iterations + 1
    config.diff_based_evolution = False
    # Top-level seed is required: the controller overwrites database.random_seed
    # with it (default 42 otherwise).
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


async def run_one(arm, seed, iterations, target):
    recorder = RunRecorder(seed, arm)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        initial = tmp / "initial.py"
        initial.write_text(INITIAL_CODE)
        config = build_config(arm, seed, iterations)
        evaluator = Mock()
        evaluator.evaluate_program = AsyncMock(return_value=evaluate_code(INITIAL_CODE))
        evaluator.get_pending_artifacts.return_value = None
        executor = Mock(spec=ProcessPoolExecutor)
        executor.submit.side_effect = recorder.complete_iteration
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
                evaluation_file=str(tmp / "evaluator.py"),
                config=config,
                output_dir=str(tmp / "output"),
            )
            await controller.run(iterations=iterations)

        db = controller.database
        # Leak self-check: search metrics must contain no holdout-derived keys.
        for p in db.programs.values():
            assert not any("holdout" in k for k in p.metrics), p.id
        best = db.get_best_program()
        best_metrics = best.metrics
        train_mean = float(np.mean([best_metrics[f"case_{i:02d}"] for i in range(N_TRAIN)]))
        hard_mean = float(np.mean([best_metrics[f"case_{i:02d}"] for i in HARD_CASES]))
        hard_covered = sum(
            best_metrics[f"case_{i:02d}"] <= HARD_COVERAGE_THRESHOLD for i in HARD_CASES
        )
        # Holdout measured post-hoc on the winning vector, outside the search.
        holdout = holdout_mean(parse_w(best.code))
        evals_to_target = None
        by_iter = {}
        for p in db.programs.values():
            if p.iteration_found and p.iteration_found > 0:
                m = float(np.mean([p.metrics[f"case_{i:02d}"] for i in range(N_TRAIN)]))
                by_iter[p.iteration_found] = m
        running_best = math.inf
        for it in sorted(by_iter):
            running_best = min(running_best, by_iter[it])
            if running_best <= target and evals_to_target is None:
                evals_to_target = it
        return {
            "arm": arm,
            "seed": seed,
            "evaluations": len(recorder.submissions),
            "evals_to_target": evals_to_target,
            "hit_target": evals_to_target is not None,
            "best_train_mean": train_mean,
            "best_hard_mean": hard_mean,
            "hard_cases_covered": int(hard_covered),
            "best_holdout_mean": holdout,
            "best_combined_score": float(best_metrics["combined_score"]),
            "distinct_parents": len(recorder.parents_used),
        }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 9)))
    ap.add_argument("--iterations", type=int, default=200)
    ap.add_argument("--target", type=float, default=0.5)
    ap.add_argument("--arms", nargs="+", default=["default", "fixed", "mad"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    results = []
    for seed in args.seeds:
        for arm in args.arms:
            r = await run_one(arm, seed, args.iterations, args.target)
            results.append(r)
            print(
                f"seed={seed} arm={arm:7s} hit={r['hit_target']} "
                f"evals_to_target={r['evals_to_target']} "
                f"train={r['best_train_mean']:.3f} hard={r['best_hard_mean']:.3f} "
                f"holdout={r['best_holdout_mean']:.3f} parents={r['distinct_parents']}",
                flush=True,
            )
    summary = {}
    for arm in args.arms:
        rows = [r for r in results if r["arm"] == arm]
        hits = [r["evals_to_target"] for r in rows if r["hit_target"]]
        summary[arm] = {
            "runs": len(rows),
            "hit_rate": len(hits) / len(rows),
            "mean_evals_to_target": float(np.mean(hits)) if hits else None,
            "median_evals_to_target": float(np.median(hits)) if hits else None,
            "mean_best_train": float(np.mean([r["best_train_mean"] for r in rows])),
            "mean_best_hard": float(np.mean([r["best_hard_mean"] for r in rows])),
            "mean_hard_covered": float(np.mean([r["hard_cases_covered"] for r in rows])),
            "mean_best_holdout": float(np.mean([r["best_holdout_mean"] for r in rows])),
            "mean_distinct_parents": float(np.mean([r["distinct_parents"] for r in rows])),
        }
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps({"results": results, "summary": summary}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
