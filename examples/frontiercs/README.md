# Frontier-CS Algorithmic-Track Benchmark

Evolves C++ solutions for problems from
[Frontier-CS](https://github.com/FrontierCS/Frontier-CS), an open benchmark of
unsolved, verifiable computer-science problems. The candidate solution is
compiled with `g++`, run on a deterministic subset of the problem's test
cases under the problem's own time limit, and scored by the problem's
testlib-style checker, which awards **continuous partial credit**
(`points` in `[0, 1]`) per case. Fitness is the mean over the evaluated
cases; `min_points` (worst case) is exposed as a MAP-Elites feature so the
archive tracks robust solutions, not just lucky ones.

Frontier-CS ships reference solutions for only a few problems
(`problems/0/examples/reference.cpp`, a human-best polyomino-packing
submission, is included here as `initial_program.cpp`); every other problem
starts from a seed you provide. `make_initial.py` wraps any C++ seed in
EVOLVE-BLOCK markers.

## Setup

```bash
git clone https://github.com/FrontierCS/Frontier-CS.git   # MIT-licensed
export FCS_ROOT=/path/to/Frontier-CS                      # for testlib.h
export FCS_PROBLEM_DIR=$FCS_ROOT/algorithmic/problems/0   # problem to evolve
```

The evaluator locates `testlib.h` via `$FCS_ROOT/algorithmic/judge/include`
(or auto-detects it next to the problem directory). Instead of the
environment you can select the problem per run:

```bash
python ../../openevolve-run.py initial_program.cpp evaluator.py \
  --config config.yaml \
  --evaluator-args '{"problem_dir": "/path/to/Frontier-CS/algorithmic/problems/0", "num_cases": 12}'
```

`num_cases` (default 12) controls the deterministic evaluation subset;
`FCS_FULL=1` (or `"full": true`) scores every test case - use that to verify
a final result. Only batch-scored problems (`chk.cc`) are supported;
interactive problems (`interactor.cc`) return an explanatory zero score.

## Scoring

| metric | meaning |
|---|---|
| `combined_score` | mean checker points over the selected cases (missing/invalid/timeout cases count 0) |
| `min_points` | worst case among scored cases |
| `valid` | 1.0 iff every case produced a parseable `points` line |
| `num_cases_used` | size of the evaluation subset |

The evaluator parses the checker's `points` line itself; nothing the
candidate prints is trusted. The problem statement is exported as an
evaluator artifact, so every iteration sees the task definition.

## Running

```bash
python ../../openevolve-run.py initial_program.cpp evaluator.py --config config.yaml
```

Verify the winner on the full test set (all 70 cases for problem 0):

```bash
FCS_FULL=1 python -c "
import importlib.util
spec = importlib.util.spec_from_file_location('ev', 'evaluator.py')
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
r = ev.evaluate('best_program.cpp')
print(r.metrics, r.artifacts['points'])
"
```

## Security note

Like every in-process OpenEvolve evaluator (issue #481), candidate binaries
run as children of the controller's user. Per-case timeouts (with
process-group kills, so no orphaned children per issue #610) bound wall time,
but CPU/memory/network isolation should come from outside - a cgroup,
container or batch job - when running this against untrusted code at scale.

## Results

Pilot against `problems/0` (polyomino packing; the seed is the shipped
human-best reference, which scores 0.604 - the checker's anchor - on every
case). One 40-iteration run, GLM-5.3 + DeepSeek-V4.1-Flash behind an
OpenAI-compatible endpoint, 12-case evaluation subset:

| program | 12-case subset | full 70 cases |
|---|---|---|
| seed (human-best reference) | 0.6044 | 0.6040 (all cases valid) |
| evolved best (found at iteration 9) | 0.6045 | 0.5177 (10 of 70 cases over the 2s limit) |

Two honest findings:

1. **The human-best reference was not improved.** The best evolved candidate
   gained +0.0001 on the training subset (scoring noise). Its actual changes
   were real - deterministic golden-ratio seeding plus three alternative
   placement-order heuristics - but on the full test set the extra search
   passes exceed the 2s time limit on mid-size inputs the small-case subset
   never showed it.
2. **Subset selection matters.** The first pilot evaluated the first 12 cases
   by numeric order, which are the smallest inputs; the winner overfit them.
   This is the same lesson as the repo's `background_blur` example. The
   evaluator now spreads its deterministic subset across the sorted case
   list (smallest to largest), and `FCS_FULL=1` verification of any winner
   remains the last step before believing a score.

Iteration errors in the pilot: 13 "LLM returned None response" (the flash
model spent its entire 32k completion budget on reasoning and returned no
content), 7 no-valid-diffs, 2 malformed diff delimiters - all scored zero
and were discarded by the gates, as designed.

The harness - evaluator, sandboxed execution, spread subsets, full-case
verification - is the contribution; the numbers above are the evidence, in
whichever direction they went.
