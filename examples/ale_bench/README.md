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
- **Session state outside the repo**: sessions are stored under
  `$ALE_SESSION_DIR/<problem_id>/session.json` (default: system temp dir) and
  reused across evaluations, so downloaded problem data and containers are
  shared and the example directory stays clean.
- **A real metrics contract**: fitness is the judge's overall absolute score
  (compilation/internal errors score 0), `valid` marks fully ACCEPTED
  submissions, and execution time / memory ceilings are reported as metrics.
- **Judge feedback as the evolution channel**: the worst case's verdict,
  message and stderr are returned as evaluator artifacts, so the next
  iteration sees *why* its predecessor failed.
- EVOLVE-BLOCK markers use `//` comments, so the program text is submitted
  to the judge as-is.

## Setup

```bash
# Python >= 3.11, Docker running, network access to the HuggingFace Hub
# (problem data downloads on first use of a problem)
pip install -r requirements.txt
export GEMINI_API_KEY=...   # or point llm: at any OpenAI-compatible endpoint
```

Pre-download the problem data once (about 125 KB for `ahc046`) so that
evaluations never need the network:

```bash
python -c "import ale_bench; ale_bench.start('ahc046', num_workers=4)"
```

The evaluator pins `HF_HUB_OFFLINE=1`: the problem is served from the local
HuggingFace cache and no evaluation opens a network connection. This is
deliberate - `huggingface_hub`'s dataset validation requests have no read
timeout, and a blackholed connection during evaluation hangs the worker
indefinitely.

All ALE-Bench session work also runs in a fresh thread with no ambient event
loop and a hard 300 s deadline (`ALE_SESSION_TIMEOUT`). OpenEvolve's
process-pool workers evaluate inside a running event loop, and the libraries
under `ale_bench` can block forever when they detect that loop; isolating the
session in a plain thread matches the environment those libraries are tested
in, and the deadline keeps one wedged evaluation from consuming the
framework's entire evaluator budget (the framework timeout cannot stop a
running evaluation - upstream issue #610).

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

_Pilot against `ahc046` (the problem used in the ALE-Bench author's demo):
to be filled in by the contributor run - the harness is the contribution,
and the numbers will be reported in whichever direction they went._
