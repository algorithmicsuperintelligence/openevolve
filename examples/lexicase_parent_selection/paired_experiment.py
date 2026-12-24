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
winning programs only, and never enter the database, prompts, selection,
archive ordering, or stopping decisions.

Statistics semantics (corrected in round 3; the round-2 speed tables are
DEPRECATED because they used the survivor-only definition below):

- Budget: ``--iterations`` child evaluations per run. The initial seed program
  is evaluated once separately (``initial_train_mean``); it is EXTRA and is not
  counted in the budget or in ``evals_to_target``.
- ``evals_to_target``: the 1-based position, in ACTUAL EVALUATION ORDER, of the
  first child whose mean training error is ``<= --target``. It is accumulated
  at generation time from the full per-evaluation history, so a program that
  hit the target early and was later evicted from the population STILL counts.
  ``hit_target`` is true iff such a child exists within the budget.
- ``survivor_first_hit_evals`` / ``survivor_hit_target``: DEPRECATED. The old,
  wrong definition that only looked at programs still present in the final
  database (capacity-limited), thus missing early hits that were later evicted.
  Retained solely to reconcile against the deprecated round-2 tables.
- Failed child evaluations (code that does not execute / produce W) are
  recorded with ``failed=True`` and never count as a hit.
- Final vs whole-run best are distinguished: ``best_*`` keys describe the
  FINAL database best (``db.get_best_program()``, best among survivors);
  ``run_best_*`` keys describe the WHOLE-RUN best over every evaluated child
  (min mean training error, equivalently max combined_score), including
  evicted programs. Both holdout values are computed post-hoc.
- ``hard_cases_covered`` / ``run_best_hard_covered`` count hard cases (08..11)
  with the respective best program's error ``<= 0.5``.

Every run's full per-evaluation history (iteration, island, parent id, child
id, W vector, mean training error, combined_score, failed flag) is written to
``<out>.history.jsonl`` so first-hit steps and best programs can be recomputed
and reconciled independently of the final database.

Differences from offline_demo.py: this harness starts from a bare W-vector
evolve block (no docstring) and sets diff_based_evolution=False; the demo uses
the example's initial_program.py and default config flags. Both set the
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
FAILURE_CASE_ERROR = 1e6


def train_errors(w):
    w = np.asarray(w, dtype=float)
    return np.abs(A_TRAIN @ w - B_TRAIN)


def train_metrics(w):
    err = train_errors(w)
    metrics = {f"case_{i:02d}": float(err[i]) for i in range(N_TRAIN)}
    metrics["combined_score"] = float(1.0 / (1.0 + err.mean()))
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
    """Training-only metrics; a child that fails to execute scores as failure."""
    try:
        ns = {}
        exec(code, ns)
        w = ns["W"]
        if not isinstance(w, (list, tuple)) or len(w) != DIM:
            raise ValueError("W must be a 6-element vector")
        with np.errstate(over="raise", invalid="raise"):
            metrics = train_metrics(w)
        if not all(np.isfinite(value) for value in metrics.values()):
            raise ValueError("Non-finite training metrics")
        return metrics, False
    except Exception:
        metrics = {f"case_{i:02d}": FAILURE_CASE_ERROR for i in range(N_TRAIN)}
        metrics["combined_score"] = 0.0
        return metrics, True


def first_hit_from_history(history, target):
    """First step (1-based, actual evaluation order) whose mean train error <= target.

    Independent of population survival: evicted programs still count. Failed
    evaluations never hit. Returns None when no child reaches the target.
    """
    for step, record in enumerate(history, start=1):
        if not record["failed"] and record["train_mean"] <= target:
            return step
    return None


def whole_run_best(history):
    """Whole-run best child by min mean train error (max combined_score).

    Ties resolve to the earliest evaluation. Returns the record or None when
    every evaluation failed.
    """
    best = None
    for record in history:
        if record["failed"]:
            continue
        if best is None or record["train_mean"] < best["train_mean"]:
            best = record
    return best


class RunRecorder:
    def __init__(self, seed, arm):
        self.seed = seed
        self.arm = arm
        self.mut_rng = random.Random(seed)
        self.submissions = []
        self.parents_used = set()
        self.history = []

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
        metrics, failed = evaluate_code(code)
        train_mean = float(np.mean([metrics[f"case_{i:02d}"] for i in range(N_TRAIN)]))
        program = Program(
            id=f"child_{iteration}",
            parent_id=parent_id,
            code=code,
            metrics=metrics,
            iteration_found=iteration,
        )
        # Record at generation time, in actual evaluation order, so first-hit
        # steps survive later population eviction.
        self.history.append(
            {
                "iteration": iteration,
                "island": snapshot["sampling_island"],
                "parent_id": parent_id,
                "id": program.id,
                "w": [round(float(x), 6) for x in child_w],
                "train_mean": train_mean,
                "combined_score": float(metrics["combined_score"]),
                "failed": failed,
            }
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


def _hard_stats(w):
    err = train_errors(w)
    hard_mean = float(np.mean([err[i] for i in HARD_CASES]))
    covered = int(sum(err[i] <= HARD_COVERAGE_THRESHOLD for i in HARD_CASES))
    return hard_mean, covered


async def run_one(arm, seed, iterations, target):
    recorder = RunRecorder(seed, arm)
    initial_metrics, _ = evaluate_code(INITIAL_CODE)
    initial_train_mean = float(np.mean([initial_metrics[f"case_{i:02d}"] for i in range(N_TRAIN)]))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        initial = tmp / "initial.py"
        initial.write_text(INITIAL_CODE)
        config = build_config(arm, seed, iterations)
        evaluator = Mock()
        evaluator.evaluate_program = AsyncMock(return_value=initial_metrics)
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

        history = recorder.history
        # Corrected first hit: accumulated over ALL evaluations in actual order.
        evals_to_target = first_hit_from_history(history, target)

        # DEPRECATED survivor-only definition (round-2 tables): final db only.
        by_iter = {}
        for p in db.programs.values():
            if p.iteration_found and p.iteration_found > 0:
                m = float(np.mean([p.metrics[f"case_{i:02d}"] for i in range(N_TRAIN)]))
                by_iter[p.iteration_found] = m
        running_best = math.inf
        survivor_first_hit = None
        for it in sorted(by_iter):
            running_best = min(running_best, by_iter[it])
            if running_best <= target and survivor_first_hit is None:
                survivor_first_hit = it

        # Final database best (best among survivors).
        best = db.get_best_program()
        best_metrics = best.metrics
        best_w = parse_w(best.code)
        best_train_mean = float(np.mean([best_metrics[f"case_{i:02d}"] for i in range(N_TRAIN)]))
        best_hard_mean, best_covered = _hard_stats(best_w)
        best_holdout = holdout_mean(best_w)  # post-hoc

        # Whole-run best over every evaluated child (incl. evicted).
        run_best = whole_run_best(history)
        if run_best is not None:
            rb_hard_mean, rb_covered = _hard_stats(run_best["w"])
            run_best_stats = {
                "run_best_train_mean": run_best["train_mean"],
                "run_best_hard_mean": rb_hard_mean,
                "run_best_hard_covered": rb_covered,
                "run_best_holdout_mean": holdout_mean(run_best["w"]),  # post-hoc
                "run_best_combined_score": run_best["combined_score"],
                "run_best_iteration": run_best["iteration"],
                "run_best_id": run_best["id"],
            }
        else:
            run_best_stats = {
                "run_best_train_mean": None,
                "run_best_hard_mean": None,
                "run_best_hard_covered": None,
                "run_best_holdout_mean": None,
                "run_best_combined_score": None,
                "run_best_iteration": None,
                "run_best_id": None,
            }

        return {
            "arm": arm,
            "seed": seed,
            "target": target,
            "evaluations": len(history),
            "initial_train_mean": initial_train_mean,
            "evals_to_target": evals_to_target,
            "hit_target": evals_to_target is not None,
            "survivor_first_hit_evals": survivor_first_hit,
            "survivor_hit_target": survivor_first_hit is not None,
            "best_train_mean": best_train_mean,
            "best_hard_mean": best_hard_mean,
            "hard_cases_covered": best_covered,
            "best_holdout_mean": best_holdout,
            "best_combined_score": float(best_metrics["combined_score"]),
            **run_best_stats,
            "distinct_parents": len(recorder.parents_used),
            "history": history,
        }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 9)))
    ap.add_argument("--iterations", type=int, default=200)
    ap.add_argument("--target", type=float, default=0.5)
    ap.add_argument("--arms", nargs="+", default=["default", "fixed", "mad"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--history-out", default=None)
    args = ap.parse_args()

    results = []
    histories = []
    for seed in args.seeds:
        for arm in args.arms:
            r = await run_one(arm, seed, args.iterations, args.target)
            history = r.pop("history")
            results.append(r)
            histories.append({"arm": arm, "seed": seed, "target": args.target, "records": history})
            rb = r["run_best_train_mean"]
            rb_str = f"{rb:.3f}" if rb is not None else "none"
            print(
                f"seed={seed} arm={arm:7s} hit={r['hit_target']} "
                f"first_hit={r['evals_to_target']} survivor_only={r['survivor_first_hit_evals']} "
                f"train={r['best_train_mean']:.3f} run_best_train={rb_str} "
                f"holdout={r['best_holdout_mean']:.3f} parents={r['distinct_parents']}",
                flush=True,
            )
    summary = {}
    for arm in args.arms:
        rows = [r for r in results if r["arm"] == arm]
        hits = [r["evals_to_target"] for r in rows if r["hit_target"]]
        surv_hits = [r["survivor_first_hit_evals"] for r in rows if r["survivor_hit_target"]]
        rb_trains = [r["run_best_train_mean"] for r in rows if r["run_best_train_mean"] is not None]
        rb_holdouts = [
            r["run_best_holdout_mean"] for r in rows if r["run_best_holdout_mean"] is not None
        ]
        summary[arm] = {
            "runs": len(rows),
            "hit_rate": len(hits) / len(rows),
            "mean_evals_to_target": float(np.mean(hits)) if hits else None,
            "median_evals_to_target": float(np.median(hits)) if hits else None,
            "survivor_hit_rate": len(surv_hits) / len(rows),
            "mean_survivor_first_hit_evals_DEPRECATED": (
                float(np.mean(surv_hits)) if surv_hits else None
            ),
            "mean_best_train": float(np.mean([r["best_train_mean"] for r in rows])),
            "mean_best_hard": float(np.mean([r["best_hard_mean"] for r in rows])),
            "mean_hard_covered": float(np.mean([r["hard_cases_covered"] for r in rows])),
            "mean_best_holdout": float(np.mean([r["best_holdout_mean"] for r in rows])),
            "mean_run_best_train": float(np.mean(rb_trains)) if rb_trains else None,
            "mean_run_best_holdout": float(np.mean(rb_holdouts)) if rb_holdouts else None,
            "mean_distinct_parents": float(np.mean([r["distinct_parents"] for r in rows])),
        }
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps({"results": results, "summary": summary}, indent=2))
        history_path = args.history_out or (str(Path(args.out).with_suffix("")) + ".history.jsonl")
        with open(history_path, "w") as fh:
            for entry in histories:
                fh.write(json.dumps(entry) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
