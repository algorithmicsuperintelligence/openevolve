# Epsilon-Lexicase Parent Selection

This example demonstrates **epsilon-lexicase parent selection** (La Cava et
al., *Epsilon-Lexicase Selection for Regression*,
[arXiv:1905.13266](https://arxiv.org/abs/1905.13266)): an optional,
reproducible replacement for the default exploration/exploitation/random
parent sampler. Instead of ranking parents by an aggregate score, lexicase
selection shuffles the training cases and filters candidates case by case,
keeping programs whose error is within epsilon of the best error on each
case. Specialists on hard cases can survive even when their aggregate score is
mediocre.

The task is a small linear fit: evolve a 6-parameter vector `W` so that
`A @ W` matches a target on 12 training cases of heterogeneous difficulty
(`case_08..case_11` are hard). Four holdout cases exist for **post-hoc
independent evaluation only**: the search evaluator returns training metrics
and a train-based `combined_score`, and holdout values are computed after the
run on the winning program (`evaluate_holdout`). They never enter search
metrics, prompts, parent selection, inspirations, archive ordering, or
stopping conditions.

Candidates contain a single `W` assignment to a list or tuple of six finite
numeric literals. Signs, scientific notation, comments, and an optional
leading docstring are allowed. The example reads at most 4,000 characters
of candidate code and rejects longer inputs, extra statements and computed
expressions. It never executes candidate code.

## Run offline (no API key)

```bash
python examples/lexicase_parent_selection/offline_demo.py --seeds 1 2 3 --iterations 150
```

This runs the real controller loop (island scheduling, parent sampling,
MAP-Elites admission, migration) with a deterministic seeded mock generator
in place of the LLM worker pool, and scores children with training metrics
only. It compares `default`, `fixed` (epsilon = 0.5), and `mad` (automatic
per-case epsilon) under identical initial programs, mutation mechanism, and
evaluation budgets, and measures holdout afterwards on each arm's best
program.

The full harness behind the paired-seed tables below is included as
`paired_experiment.py` (same loop, bare-vector initial code, full-rewrite
mode, per-run JSON output):

```bash
PYTHONHASHSEED=0 python examples/lexicase_parent_selection/paired_experiment.py \
  --seeds 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 --iterations 400 --target 1.5 \
  --out results.json
```

Budget semantics: `--iterations` child evaluations per run. The initial seed
program is evaluated once separately (`initial_train_mean`); it is **extra** and
is not counted in the budget or in `evals_to_target`. `evals_to_target` is the
1-based position, in **actual evaluation order**, of the first child whose mean
training error is `<= --target`. It is accumulated at generation time over the
full per-evaluation history, so a program that hit the target early and was
later **evicted** from the capacity-limited population still counts. Failed
child evaluations (including non-finite training results) are recorded with
`failed=True` and never count as a hit; `hit_target` is true iff some child
reaches the target within the budget. `hard_cases_covered` counts hard cases
with best-program error `<= 0.5`.

Final vs whole-run best are distinguished: `best_*` keys describe the **final
database best** (`db.get_best_program()`, best among survivors); `run_best_*`
keys describe the **whole-run best** over every evaluated child (min mean
training error), including evicted programs. Both holdout values are computed
post-hoc. The deprecated `survivor_first_hit_evals` and `survivor_hit_target`
fields remain for comparison with the survivor-only calculation. The command
above writes each run's history to `results.history.jsonl` so first hits and
whole-run best programs can be recomputed independently of the final
database. Both scripts set the
**top-level** `random_seed` explicitly — the controller copies it into
`database.random_seed`, and leaving it unset silently forces the default 42.

## Run with an LLM

```bash
export OPENAI_API_KEY=...   # or your provider's key
python openevolve-run.py \
  examples/lexicase_parent_selection/initial_program.py \
  examples/lexicase_parent_selection/evaluator.py \
  --config examples/lexicase_parent_selection/config.yaml \
  --iterations 200
```

## Configuration

```yaml
database:
  lexicase_selection:
    cases:                      # explicit list; nothing else is ever read
      - {metric: case_00, direction: min}
      - {metric: case_01, direction: min}
      # ... one entry per training case
    epsilon_mode: mad           # "mad" (automatic) or "fixed"
    epsilon: 0.5                # used only by epsilon_mode: fixed
    seed: 42                    # optional; falls back to database.random_seed
```

- `direction` is required: `min` for error-like metrics, `max` for
  reward-like metrics (converted internally by sign flip).
- `epsilon_mode: mad` recomputes epsilon on every case as the median
  absolute deviation of the surviving candidates' finite errors — the
  paper's dynamic automatic-epsilon variant. `fixed` applies one epsilon in
  raw metric units to every case.
- Omitting `lexicase_selection` (the default) keeps the existing sampler and
  its random sequence unchanged.

## Behavior and limits

- Selection happens in the controller process, only among programs of the
  requested island; stale island references are skipped. An island with no
  usable programs (empty or all-stale) falls back to the default global
  sampling rules **without** custom selection, so no hook or selector ever
  picks a parent from a different island; the `select_parent` hook is never
  invoked with an empty candidate set.
- Missing, boolean, non-numeric, NaN, or infinite case values are treated as
  worst: the candidate is filtered out on any case where at least one
  survivor has a finite value. A case on which no survivor has a finite
  value is skipped. If no case can discriminate, the parent is drawn
  uniformly from the island.
- Integer metric values are compared exactly (a case containing any integer
  uses exact rational arithmetic, so large integers neither overflow nor
  lose precision); float-only cases use an overflow-safe median midpoint. An
  **fixed integer epsilon** is likewise kept exact: when it cannot be represented
  exactly in float64 (e.g. `2**53+3`), the threshold comparison uses rational
  arithmetic instead of a rounded float, so a worse candidate is not wrongly
  kept.
- Ties pass the filter (`error <= best + epsilon`); final ties are broken
  uniformly with the selector's isolated RNG, which never touches global
  `random` state. The RNG state is checkpointed and validated on load: the
  624-word state vector and the trailing cursor are checked **separately** (an
  all-zero vector is rejected even when the cursor is non-zero; the cursor must
  lie in `[0, 624]`), words must be unsigned 32-bit integers, and `gauss_next`
  must be a finite float or null. Invalid state layouts raise `ValueError`, so
  resuming with the same lexicase configuration continues the same selection
  sequence. Old checkpoints without the state still load.
- Fixed epsilon is in raw metric units: with very different metric scales,
  prefer `mad` or normalize your metrics.
- Only the listed metrics are read. `combined_score`, holdout metrics, and
  feature dimensions never enter selection implicitly. In this example the
  evaluator itself returns no holdout metrics during search; holdout is
  measured post-hoc via `evaluate_holdout`.
- A `PopulationStrategy(select_parent=...)` hook overrides the built-in
  selector; see `docs/configuration.md`. The hook receives a full population
  snapshot (deepcopy per call); the built-in path avoids copying the population.
- `lexicase_selection` is the last `DatabaseConfig` field, so legacy
  positional `DatabaseConfig(...)` calls keep working.
- For a given configuration, RNG state, candidate IDs and metrics, the
  selector sorts IDs before sampling and gives the same result. A full run
  can change across processes even with a fixed seed and `PYTHONHASHSEED=0`.
  The controller assigns a fresh UUID to the initial program, which can
  change tie ordering. Other stages also iterate over sets.

## Observed offline results

These three recorded grids use the paired harness above. For B, substitute
seeds 101 through 108. For C, repeat A in a separate process. Use a different
output name each time to keep the histories. There are 24 distinct seeds
across 40 paired comparisons, each with three arms and 400 children per arm.

A hit requires mean training error at most 1.5. Only successful runs enter
the mean first-hit evaluation count (`evals`). All runs enter the other
means. For the final database winner, `train`, `hard` and `holdout` give
mean absolute errors on the 12 training cases, the four hard training cases
and the four post-hoc holdout cases respectively. Lower is better for errors.
Higher is better for `covered`, the number of hard cases with error at most
0.5 (out of four).

Grid A — 16 seeds (1..16), one process:

| arm     | hit rate | evals  | train  | hard   | covered | holdout |
|---------|----------|--------|--------|--------|---------|---------|
| default | 13/16    | 290.08 | 1.1817 | 1.5467 | 1.06    | 1.9066  |
| fixed   | 13/16    | 280.54 | 1.1069 | 1.8340 | 0.69    | 1.4087  |
| mad     | 12/16    | 269.58 | 1.2041 | 1.8275 | 0.63    | 1.6791  |

Grid B — disjoint 8 seeds (101..108), separate process:

| arm     | hit rate | evals  | train  | hard   | covered | holdout |
|---------|----------|--------|--------|--------|---------|---------|
| default | 6/8      | 339.33 | 1.2746 | 1.8072 | 0.88    | 1.9790  |
| fixed   | 6/8      | 283.50 | 1.2345 | 2.2730 | 0.88    | 1.3044  |
| mad     | 8/8      | 282.75 | 1.0655 | 2.0356 | 0.63    | 0.9707  |

Grid C — 16 seeds (1..16) repeated in a separate process (cross-process check):

| arm     | hit rate | evals  | train  | hard   | covered | holdout |
|---------|----------|--------|--------|--------|---------|---------|
| default | 11/16    | 343.64 | 1.3741 | 1.6613 | 0.69    | 2.2057  |
| fixed   | 13/16    | 280.54 | 1.1069 | 1.8340 | 0.69    | 1.4087  |
| mad     | 12/16    | 269.58 | 1.2041 | 1.8275 | 0.63    | 1.6791  |

**No stable advantage.** In A, fixed and default tied on hits. MAD had the
lowest mean evaluation count among successes but missed four targets and
covered the fewest hard cases on average. In B, MAD led on hits and holdout
error but again covered the fewest hard cases (0.625). Fixed tied default
on coverage (0.875) and had the highest mean hard-case error (2.2730).
The default hit count changed from 13 to 11 between A and C. These small
synthetic samples cannot establish a general speedup or an online benefit.

### Checking the measurements

The old survivor-only statistic missed early hits after eviction from the
60-program database. Compared with full histories, it reported later hits
in 23/48 runs in A, 9/24 in B and 20/48 in C. For example, MAD seed 2 hit
at evaluation **170** and that child was evicted. Scanning the final database
gave **271**. The older experiments lack full histories, so these corrections
apply only to the recorded grids above.

Recomputing errors from all 48,000 child vectors confirmed first hits,
whole-run best scores, hard coverage and post-hoc holdout errors. Final
database best scores matched whole-run best scores in all 120 runs.
The histories omit final membership, so equal scores alone cannot establish
which IDs survived. The scripts are included here. Raw run files are
generated locally and are outside the repository.

### Repeating the experiment

After normalizing initial UUIDs, A and C matched on 16/16 trajectories for
each lexicase arm and 0/16 for default. Fixed seed 1 had training error
0.8471 in **both** grids. In a separate control, changing only the initial
UUID's first digit from `1` to `f` changed fixed seed 1 from 0.847131 to
1.459618. For fixed seed 14, the fourth parent changed from `child_1` to
the initial program and training error changed from 0.861836 to 0.637126.
UUID ordering alone can explain this difference. Earlier runs lack the
evidence needed to identify a unique cause or attribute it to seed wiring
or island fallback.

The demo uses `initial_program.py` and default evolution flags. The paired
harness starts with a bare vector block and sets `diff_based_evolution=False`.
Use the paired harness to repeat the protocol. Exact trajectories can vary.
