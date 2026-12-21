# ALE-Bench (AtCoder Heuristic Contest problems)

Evolves C++23 solutions for problems from
[ALE-Bench](https://sakana.ai/ale-bench/) (Sakana AI, Apache-2.0): AtCoder
Heuristic Contest style NP-hard optimization problems where the judge
generates test cases itself, runs the submission inside its own Docker
containers, and reports an absolute score per case.

This example implements the "full harness" asked for in issue #78 (the
ALE-Bench author's comment there shows a deliberately minimal wiring and
asks contributors not to persist it). What this harness adds:

- **Problem selection per run** via `evaluator_args` (or `ALE_PROBLEM` /
  `ALE_WORKERS`), instead of a hardcoded problem.
- **Score-direction-aware fitness**: ALE-Bench problems declare
  `score_type` = `maximize` or `minimize`. The raw judge score is always
  reported as the `absolute_score` metric. Fitness (`combined_score`) is
  the raw score for `maximize` problems. For `minimize` problems the
  judge's overall score *sums* accepted case costs, so a fitness based on
  the sum alone would reward failing cases; public evaluations carry no
  relative scores (`public_eval` does not populate them), so fitness ranks
  accepted-case count first and then lower total accepted cost
  (`k - min(C, BOUND-1)/BOUND` with `BOUND = 1e15`, floored just above
  `k-1` so count priority survives float64 rounding at the clamp: the
  cost term stays below 1, so the count always dominates, and per-case
  cost granularity of 1e6..1e11 stays resolvable at the measured
  AHC019-scale public totals - the pilot's seed summed to 1.6078e13, so
  the earlier 1e13 bound clamped every all-accepted candidate into a
  fitness tie). When relative scores are present (private
  evaluation), the judge's own ranking is used. Overall compile/internal
  errors score 0.
- **A real metrics contract**: `valid` marks fully ACCEPTED submissions;
  execution time / memory ceilings are reported as metrics.
- **Judge feedback as the evolution channel**: the first non-ACCEPTED
  case's verdict, message and stderr are returned as evaluator artifacts
  (when all cases pass, the first case stands in), so the next iteration
  sees *why* its predecessor failed.
- **Problem statement and example I/O as artifacts**, taken from the
  session's own problem object, so every iteration sees the task
  definition.
- EVOLVE-BLOCK markers use `//` comments, so the program text is submitted
  to the judge as-is.

## Setup

```bash
# Python >= 3.11 and Docker running
pip install -r requirements.txt          # pins the tested ale-bench commit

# Build the judge images (the build script resolves ./dockerfiles from its
# own directory, so run it from inside the ALE-Bench checkout - the SAME
# pinned revision requirements.txt installs, so a clean install uses the
# tested pair; it pulls prebuilt base images and tags them
# ale-bench:<language>-<version>)
git clone https://github.com/SakanaAI/ALE-Bench.git
(cd ALE-Bench && git checkout 8ba16e6baf743aa8736516c45d1c52afdbd4de99 && \
 bash scripts/docker_build_all.sh "$(id -u)" "$(id -g)")

# The committed config targets Google AI Studio's OpenAI-compatible
# endpoint; a Google AI Studio key works as the standard OpenAI key:
export OPENAI_API_KEY=...
# (or point llm: at any OpenAI-compatible endpoint in config.yaml)

# Pre-download the problem data once (about 125 KB for ahc046) so
# evaluations never need the network
python -c "import ale_bench; s = ale_bench.start('ahc046', num_workers=4); s.close()"
```

The evaluator pins `HF_HUB_OFFLINE=1` (unless the operator sets it to `0`):
after the one-time pre-download, the problem is served from the local
HuggingFace cache and no evaluation opens a Hub connection. This is
deliberate - `huggingface_hub`'s dataset validation requests have no read
timeout, and a blackholed connection during evaluation hangs forever.

## How an evaluation runs

Each candidate is judged in a **fresh session inside a child interpreter**
(one `ale_bench.start` + `public_eval` + `close` per evaluation):

- No state leaks between candidates or between runs. Each evaluation gets a
  parent-owned scratch directory (passed to the child as `TMPDIR`, where
  ale_bench extracts its tools and dataset scratch); the parent removes it
  on every path, including a hard kill, and `session.close()` runs in a
  `finally` on every path where the child is alive to run it.
- The hard deadline (`ALE_SESSION_TIMEOUT`, default 300 s - >5x the
  measured healthy worst case of 20-60 s for 50 public cases, and below the
  framework's evaluator timeout) terminates the child in two stages:
  SIGTERM first, which lets the child unwind through `session.close()` so
  judge containers and extracted tool directories are removed, then SIGKILL
  after a 10 s grace period if the child ignores it. On the terminated path
  the parent also removes the evaluation's scratch directory and
  force-removes any Docker containers whose mounts live under it (the judge
  bind-mounts its tools from there, so this targets exactly that
  evaluation's containers and leaves unrelated ones alone; best-effort - if
  the Docker daemon is unreachable nothing fails, and manual `docker ps` /
  `docker rm` remains the fallback). A wedged evaluation actually stops
  instead of lingering in an abandoned thread, and the worker stays usable
  for the next one. (The framework timeout cannot stop a running call -
  upstream issue #610.)
- The committed config sets `max_tasks_per_child: 1`, which makes
  OpenEvolve's process pool use spawn workers: forked workers inherit
  already-initialized native thread pools from the controller, and
  ale_bench's polars runtime wedges on first use in such a worker (observed
  as every candidate evaluation timing out at 600 s until this was fixed).

## Running

```bash
python ../../openevolve-run.py initial_program.cpp evaluator.py --config config.yaml
```

The committed config targets `ahc046`. To evolve a different problem:

```bash
python ../../openevolve-run.py initial_program.cpp evaluator.py --config config.yaml \
  --evaluator-args '{"problem_id": "ahc027", "num_workers": 8}'
```

`num_workers` controls how many judge containers evaluate cases in
parallel. Evaluation cost scales with the problem's case count; budget
`evaluator.timeout` accordingly.

## Security

Candidate code never runs bare on the host: ALE-Bench's judge compiles and
executes submissions inside its own Docker containers with per-case time
and memory limits. The evaluator itself only orchestrates the session; all
scores come from the judge, never from the candidate.

## Results

A 40-iteration pilot against `ahc046` (the problem used in the ALE-Bench
author's demo), self-hosted GLM-5.3 + DeepSeek-V4.1-Flash behind an
OpenAI-compatible endpoint, evolved the empty seed to a best absolute score
of **70,893 on the 50 public cases** (the seed scores 50), with all cases
ACCEPTED and zero evaluation failures. The best program is a 309-line
breadth-first search over (position x block-toggle) states with chrono
budgeting. 10 of 40 iterations produced an accepted candidate; the other
iterations failed at generation time (15 null-content LLM responses - see
PR #657 - and 15 no-valid-diff responses), not at evaluation.

That result was measured with the harness's earlier shared-session variant.
The shipped evaluator judges each candidate in a fresh session; the seed's
score of 50 was re-verified under it (33.7 s, all 50 cases ACCEPTED). The
pilot's best score is not automatically reproducible under any harness:
the winning program budgets its search by wall clock, so fixed seeds do not
guarantee identical output or score.

A second pilot against `ahc019` ("toy blocks from silhouettes" - a
minimize-type problem scored as the sum of the judge's absolute scores
over the 50 public cases, lower is better) validated the public-eval
ranking path on a different problem class. The run-covering seed scores
16,078,000,000,000; in the first two runs, all fully accepted candidates
observed hit the 1e13 clamp and tied at 49.0000000000001, a real ranking
bug (issue #667: the bound clamped those totals so evolution could not
see cost improvements at all), fixed by #668. After the fix, a
40-iteration run evolved a best total of **2,335,332,905,330 - 6.9x lower
than the seed** - with all 50 cases ACCEPTED, by iteration 27, with
observed per-case maxima of 4.81 s and 3 MiB. The winning program
greedily partitions each silhouette-consistent volume into boxes and
shares matching box shapes between the two objects.
