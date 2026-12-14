# Frontier-CS Algorithmic-Track Benchmark

Evolves C++ solutions for problems from
[Frontier-CS](https://github.com/FrontierCS/Frontier-CS), an open benchmark of
unsolved, verifiable computer-science problems. The candidate solution is
compiled with `g++`, run on a deterministic subset of the problem's test
cases under the problem's official limits, approximated locally (integer
CPU seconds and a per-process address-space cap via `ulimit`, plus a
wall-clock kill switch; on macOS, which cannot cap address space, only the
CPU and wall-clock limits apply), and scored by the problem's testlib-style checker,
which awards **continuous partial credit** (`points` in `[0, 1]`) per case.
Fitness is the mean over the evaluated cases; `min_points` (worst case) is
exposed as a MAP-Elites feature so the archive tracks robust solutions, not
just lucky ones.

Frontier-CS ships reference solutions for only a few problems
(`problems/0/examples/reference.cpp`, a human-best polyomino-packing
submission, is included here as `initial_program.cpp`); every other problem
starts from a seed you provide. `make_initial.py` wraps any C++ seed in
EVOLVE-BLOCK markers, records where the seed came from, and embeds a
license notice passed with `--notice`; the checked-in seed reproduces byte
for byte from:

```bash
python make_initial.py --src <FCS>/algorithmic/problems/0/examples/reference.cpp --notice SEED_NOTICE.txt --out initial_program.cpp
```

(at Frontier-CS revision 61bfa6dd, the revision this example was built from).

## Setup

```bash
git clone https://github.com/FrontierCS/Frontier-CS.git   # MIT-licensed
export FCS_ROOT=/path/to/Frontier-CS                      # for testlib.h
export FCS_PROBLEM_DIR=$FCS_ROOT/algorithmic/problems/0   # problem to evolve
```

Candidates and checkers use `<bits/stdc++.h>`, so `g++` must be GNU g++. On
macOS, where `g++` is Apple clang, install GCC (`brew install gcc`) and put
its `g++-NN` first on `PATH` as `g++`.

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
| `combined_score` | mean checker points over the selected cases (failed cases count 0) |
| `min_points` | worst case among scored cases; 0 when any case failed |
| `valid` | 1.0 iff every case got an accepted checker verdict |
| `num_cases_used` | size of the evaluation subset |

The evaluator parses the checker's verdict itself and only accepts it from
the documented exits: testlib exit 7 with a `points` line (partial credit),
or exit 0 with `_ok` (full score). Anything the candidate prints is ignored,
and a candidate that crashes or is killed after producing output scores zero
on that case. The problem statement is exported as an evaluator artifact, so
every iteration sees the task definition.

## Running

```bash
python ../../openevolve-run.py initial_program.cpp evaluator.py --config config.yaml
```

Verify the winner on the full test set (all 70 cases for problem 0) - the
run above writes the best program to `openevolve_output/best/best_program.cpp`:

```bash
FCS_FULL=1 python -c "
import importlib.util
spec = importlib.util.spec_from_file_location('ev', 'evaluator.py')
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
r = ev.evaluate('openevolve_output/best/best_program.cpp')
print(r.metrics, r.artifacts['points'])
"
```

## Security note

Like every in-process OpenEvolve evaluator (issue #481), candidate binaries
run as children of the controller's user and inherit its environment and
filesystem access - including any configured API keys. Per-case limits
(CPU, memory) and wall timeouts with process-group kills bound resources,
but they do not isolate secrets or the filesystem. When evolving untrusted
code, sandbox the candidates themselves - a scrubbed environment and
filesystem isolation from the controller and the judge files (a dedicated
container or user), not merely a cgroup around the controller, which the
candidates share.

## Results

Two 40-iteration pilots against `problems/0` (polyomino packing; the seed is
the shipped human-best reference, whose measured full-set mean is 0.6040).
GLM-5.3 + DeepSeek-V4.1-Flash behind an OpenAI-compatible endpoint, 12-case
evaluation subsets. The pilots were run under the initial evaluator, which
enforced only a 4-second wall clock per case (no CPU or memory limits); the
evaluator in this example now approximates the official limits (integer CPU
seconds plus a per-process address-space cap via ulimit, wall kill at +2 s),
so scores are not directly comparable across the two harnesses.

| run | subset | full 70 cases (measured mean) | best candidate |
|---|---|---|---|
| seed (human-best reference) | 0.6044 | 0.6040, all valid | - |
| pilot 1 (first-12 subset) | 0.6045 | 0.5177, 10/70 cases timed out in full-set verification | deterministic seeding + extra ordering heuristics |
| pilot 2 (spread subset) | 0.6045 | 0.6040, all valid | deterministic seeding + 4-strategy ordering portfolio |

Findings, in whichever direction the numbers went:

1. **The human-best reference was not improved.** Both pilots' best
   candidates gained +0.0001 on their training subsets (scoring noise); on
   the full test set the second pilot's winner matched the reference's mean
   to four decimal places (0.6040, all 70 cases valid). Forty iterations do
   not beat a tuned human-best submission on an unsolved problem.
2. **Evaluation-subset selection is part of the evaluator.** Pilot 1 scored
   the first 12 cases by numeric order - an arbitrary contiguous slice, not
   a set of small inputs (in problem 0 the first twelve cases have a median
   of ~957 polyomino pieces versus ~152 for the rest) - and its winner
   overfit them: 10 of 70 full-set verification cases timed out. The
   evaluator now spreads its deterministic subset across the sorted case
   list, and pilot 2's winner, selected under that subset, generalizes
   cleanly. Same lesson as this repo's `background_blur` example: the
   evaluator is the product.

Iteration errors across the two pilots: 29 "LLM returned None response"
(the flash model spent its entire 32k completion budget on reasoning and
returned no content), 18 no-valid-diffs, 6 malformed diff delimiters, 1
non-matching SEARCH block. These are generation-time failures: the
iteration is rejected before any evaluation happens, so the candidate
receives no score at all (not zero).
