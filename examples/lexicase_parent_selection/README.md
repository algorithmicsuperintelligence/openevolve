# Epsilon-Lexicase Parent Selection

This example demonstrates **epsilon-lexicase parent selection** (La Cava et
al., *Epsilon-Lexicase Selection for Regression*,
[arXiv:1905.13266](https://arxiv.org/abs/1905.13266)): an optional,
reproducible replacement for the default exploration/exploitation/random
parent sampler. Instead of ranking parents by an aggregate score, lexicase
selection shuffles the training cases and filters candidates case by case,
keeping programs whose error is within epsilon of the best error on each
case. Specialists on hard cases survive even when their aggregate score is
mediocre.

The task is a small linear fit: evolve a 6-parameter vector `W` so that
`A @ W` matches a target on 12 training cases of heterogeneous difficulty
(`case_08..case_11` are hard). Four holdout cases exist for **post-hoc
independent evaluation only**: the search evaluator returns training metrics
and a train-based `combined_score`, and holdout values are computed after the
run on the winning program (`evaluate_holdout`). They never enter search
metrics, prompts, parent selection, inspirations, archive ordering, or
stopping conditions.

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

The full harness behind the paired-seed tables below is committed as
`paired_experiment.py` (same loop, bare-vector initial code, full-rewrite
mode, per-run JSON output):

```bash
PYTHONHASHSEED=0 python examples/lexicase_parent_selection/paired_experiment.py \
  --seeds 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 --iterations 400 --target 1.5 \
  --out results.json
```

Budget semantics: `--iterations` child evaluations per run (the initial seed
evaluation is extra and not counted in `evals_to_target`); `evals_to_target`
is the first iteration whose running-best mean training error is `<=
--target`; `hard_cases_covered` counts hard cases with best-program error
`<= 0.5`. Both scripts set the **top-level** `random_seed` explicitly — the
controller copies it into `database.random_seed`, and leaving it unset
silently forces the default 42.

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
  lose precision); float-only cases use an overflow-safe median midpoint.
- Ties pass the filter (`error <= best + epsilon`); final ties are broken
  uniformly with the selector's isolated RNG, which never touches global
  `random` state. The RNG state is checkpointed and validated on load
  (corrupt state raises `ValueError`), so resuming with the same lexicase
  configuration continues the same selection sequence.
- Fixed epsilon is in raw metric units: with very different metric scales,
  prefer `mad` or normalize your metrics.
- Only the listed metrics are read. `combined_score`, holdout metrics, and
  feature dimensions never enter selection implicitly. In this example the
  evaluator itself returns no holdout metrics during search; holdout is
  measured post-hoc via `evaluate_holdout`.
- A `PopulationStrategy(select_parent=...)` hook overrides the built-in
  selector; see `docs/configuration.md`. The hook receives a full population
  snapshot (deepcopy per call); the built-in path copies nothing.
- `lexicase_selection` is the last `DatabaseConfig` field, so legacy
  positional `DatabaseConfig(...)` calls keep working.
- Reproducibility scope (three distinct levels):
  - *Selector*: deterministic for a fixed candidate ID set and seed — it sorts
    IDs and uses an isolated RNG, so the same inputs always give the same
    parent.
  - *Whole pipeline, lexicase arms*: not guaranteed bit-reproducible across
    processes. The initial program gets a fresh `uuid4` ID
    (`controller.py:_add_initial_program`), and that ID participates in the
    selector's sorted-order tie-breaks; other stages also iterate over sets.
    Observed with `PYTHONHASHSEED=0` on the 16-seed grid and an independent
    8-seed grid: `mad` reproduced bit-identically in every repeat (16/16 and
    8/8 rows, and 16/16 against the pre-fix harness); `fixed` reproduced 15/16
    and 7/8 (seed 1 is uuid-sensitive). So "lexicase is reproducible" holds for
    the selector and was observed for `mad`, but `fixed` can diverge on a
    tie-break seed.
  - *Default arm*: never bit-reproducible across processes in these runs (0/16
    and 0/8 identical rows); its hit rate swung between 0.5625 and 0.75 on
    identical configs in different processes. Single-run default-vs-lexicase
    rankings are therefore not stable evidence.

## Observed results (offline paired-seed harness, leak-free)

All numbers below come from `paired_experiment.py` with the corrected seed
wiring (top-level `random_seed = seed`), training-only search metrics, and
post-hoc holdout. Budget: 400 child evaluations per run, target mean training
error `<= 1.5`. `evals` is the mean `evals_to_target` over hitting runs only;
`covered` is the mean number of hard cases (of 4) with best-program error
`<= 0.5`; `holdout` is measured after the run on each arm's best program.

Grid A — 16 seeds (1..16), one process:

| arm     | hit rate | evals  | train  | hard   | covered | holdout |
|---------|----------|--------|--------|--------|---------|---------|
| default | 9/16     | 298.67 | 1.2947 | 1.7773 | 0.94    | 1.9456  |
| fixed   | 13/16    | 306.69 | 1.1452 | 1.9292 | 0.75    | 1.4373  |
| mad     | 12/16    | 293.25 | 1.2041 | 1.8275 | 0.63    | 1.6791  |

Grid B — independent 8 seeds (1..8), separate process:

| arm     | hit rate | evals  | train  | hard   | covered | holdout |
|---------|----------|--------|--------|--------|---------|---------|
| default | 5/8      | 326.20 | 1.3845 | 1.7256 | 0.50    | 2.4646  |
| fixed   | 6/8      | 324.83 | 1.1316 | 1.9321 | 0.63    | 1.4970  |
| mad     | 7/8      | 288.00 | 1.1034 | 1.7172 | 0.75    | 1.6152  |

Grid C — 16 seeds repeated in a third process (cross-process check):

| arm     | hit rate | evals  | train  | hard   | covered | holdout |
|---------|----------|--------|--------|--------|---------|---------|
| default | 12/16    | 326.33 | 1.2859 | 1.9073 | 1.06    | 1.7389  |
| fixed   | 13/16    | 309.23 | 1.1069 | 1.8340 | 0.69    | 1.4087  |
| mad     | 12/16    | 293.25 | 1.2041 | 1.8275 | 0.63    | 1.6791  |

**Mixed results, no stable superiority.** In grid A, `fixed` had the best hit
rate and best holdout, `mad` was fastest among hits (293.25) but had the
lowest hard-case coverage, and `default` had the best hard-case coverage but
the worst holdout. In grid B, `mad` led on hit rate and speed. Rankings flip
between grids and between processes for the default arm. Lexicase did **not**
improve hard-case coverage in grids A/C (default >= lexicase); it only led in
B. This is a small linear-fit task; the paper's gains are regime-dependent
(many heterogeneous cases, discrete synthesis), and an independent 144-
trajectory simulation found lexicase winning on linear/double-basin tasks but
tying on conflicting-case tasks, with parent diversity never exceeding the
default sampler. Treat these tables as evidence of trade-offs, not a win.

**Old vs new (pre-fix harness comparison).** The pre-fix harness silently
forced `database.random_seed = 42` for every seed (it set only the db seed,
which the controller overwrites with the unset top-level default). Correcting
this changed the default arm substantially: old 16-seed default hit rate
14/16 (0.875) became 9/16 in grid A and 12/16 in grid C. The lexicase arms
were largely unaffected because the selector uses its own isolated RNG
(`seed + 1000`) and the mock mutator never reads prompts: `mad` rows are
bit-identical old vs new (16/16), `fixed` identical except seeds 1 and 14
(seed 1 is uuid-sensitive across processes; seed 14 reflects the corrected
empty-island fallback / seed wiring). The pre-fix harness also stored holdout
values in search metrics — a real leak for LLM-driven runs — but they were
inert here: `combined_score` was train-based and the selector reads only
`case_*`, so removing holdout did not itself change these mock trajectories.

**Corrected "8-seed subset" statement.** The earlier 8-seed table was a
*separate run*, not a row-subset of the 16-seed run. Its default arm shared
0/8 identical rows with the 16-seed run's first 8 (cross-process
nondeterminism), and its default hit rate was 4/8 versus 7/8 for the 16-seed
run's first 8 — the ordering flip came from re-running the nondeterministic
default arm, not from sample size. The lexicase arms matched 8/8 (`fixed`,
`mad`) between the two old runs. In the leak-free reruns the same pattern
holds: grid B `fixed`/`mad` match grid A's first 8 (7/8 and 8/8), default 0/8.

**Demo vs harness.** `offline_demo.py` uses the example's `initial_program.py`
(with docstring) and default config flags; `paired_experiment.py` uses a bare
W-vector block and `diff_based_evolution=False`. With seed 1, `fixed` demo
train error was 0.972 in two repeat processes, while the harness gave 1.4596
(grid A) and 0.8471 (grid C) — seed 1 is uuid-tie-break-sensitive, so demo and
harness need not match. The full harness is committed so these runs are
reproducible end to end.