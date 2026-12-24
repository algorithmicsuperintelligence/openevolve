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
(`case_08..case_11` are hard). The evaluator also reports four holdout cases
that are **never** used for selection.

## Run offline (no API key)

```bash
python examples/lexicase_parent_selection/offline_demo.py --seeds 1 2 3 --iterations 150
```

This runs the real controller loop (island scheduling, parent sampling,
MAP-Elites admission, migration) with a deterministic seeded mock generator
in place of the LLM worker pool, and scores children with the example
evaluator. It compares `default`, `fixed` (epsilon = 0.5), and `mad`
(automatic per-case epsilon) under identical initial programs, mutation
mechanism, and evaluation budgets.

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
  requested island; stale island references are skipped. An empty island
  falls back to the default sampling path.
- Missing, boolean, non-numeric, NaN, or infinite case values are treated as
  worst: the candidate is filtered out on any case where at least one
  survivor has a finite value. A case on which no survivor has a finite
  value is skipped. If no case can discriminate, the parent is drawn
  uniformly from the island.
- Ties pass the filter (`error <= best + epsilon`); final ties are broken
  uniformly with the selector's isolated RNG, which never touches global
  `random` state. The RNG state is checkpointed, so resuming continues the
  same selection sequence (resume with the same lexicase configuration).
- Fixed epsilon is in raw metric units: with very different metric scales,
  prefer `mad` or normalize your metrics.
- Only the listed metrics are read. `combined_score`, holdout metrics, and
  feature dimensions never enter selection implicitly.
- A `PopulationStrategy(select_parent=...)` hook overrides the built-in
  selector; see `docs/configuration.md`.
- Program IDs are UUIDs and parts of the default pipeline iterate over sets,
  so whole-run trajectories are not bit-reproducible across processes unless
  `PYTHONHASHSEED` is fixed; the lexicase selector itself is deterministic
  for a given population and seed (it sorts candidate IDs).

## Observed results (offline demo task)

On this small linear task with 16 paired seeds and 400 evaluations, results
were mixed: automatic-epsilon lexicase reached the target fastest among
successful runs but missed more often than the default sampler; fixed
epsilon gave the best holdout error; the default sampler had the highest
hit rate and hard-case coverage. Lexicase selection is a specialist-friendly
alternative, not a guaranteed improvement — see the paper for the regimes
(many heterogeneous cases, discrete program synthesis) where it shines.