# Configuration

Every option, with its default, is in [`configs/default_config.yaml`](../configs/default_config.yaml). This page covers the ones people most often need.

```yaml
# Advanced Configuration Example
max_iterations: 1000
random_seed: 42  # Full reproducibility

# Optional prefix for all logger names, e.g. "run1" logs as "run1.openevolve.*";
# useful to tell apart log output from multiple concurrent runs
logger_prefix: "run1"

llm:
  # Ensemble configuration
  models:
    - name: "gemini-2.5-pro"
      weight: 0.6
    - name: "gemini-2.5-flash"
      weight: 0.4
  temperature: 0.7

database:
  # MAP-Elites quality-diversity
  population_size: 500
  num_islands: 5  # Parallel evolution
  # island_initial_programs: [null, "seeds/alt.py"]  # Optional per-island starting programs
  migration_interval: 20
  feature_dimensions: ["complexity", "diversity", "performance"]

  # Optional novelty filtering with Gemini embeddings
  embedding_model: "gemini-embedding-001"
  similarity_threshold: 0.99
  # Or any OpenAI-compatible embedding endpoint (OpenRouter, local servers):
  # embedding_api_base: "https://openrouter.ai/api/v1"  # or OPENAI_EMBEDDING_BASE_URL

evaluator:
  enable_artifacts: true      # Error feedback to LLM
  cascade_evaluation: true    # Multi-stage testing
  use_llm_feedback: true      # AI code quality assessment
  evaluator_args:             # Keyword arguments forwarded to evaluate()
    weight: 2.0

prompt:
  # Sophisticated inspiration system
  num_top_programs: 3         # Best performers
  num_diverse_programs: 2     # Creative exploration
  num_previous_attempts: 4    # Ranked island programs to summarize under Previous Attempts
  num_inspirations: 1         # Island programs to sample as inspirations
  include_artifacts: true     # Execution feedback
  
  # Custom templates
  template_dir: "custom_prompts/"
  use_template_stochasticity: true  # Randomized prompts
```

The two optional counts accept non-negative integers. A zero omits entries from that
section. When `num_previous_attempts` is unset, the worker passes the top
`num_top_programs` programs and the prompt summarizes the last three of those at most.
When `num_inspirations` is unset, the worker samples up to `num_diverse_programs`
inspirations. Fewer may appear when the island has fewer candidates or when a sampled
program already appears among the top or diverse programs.

For Gemini embeddings, set `GEMINI_API_KEY`. `GOOGLE_API_KEY` is also supported
as a fallback. OpenEvolve uses Google's OpenAI-compatible endpoint automatically.

## Adaptive Bandit LLM Ensemble Scheduling

By default, OpenEvolve samples evolution models from `llm.models` using static
fixed `weight` probabilities. Over long runs, models can differ substantially
in valid-diff rate, fitness improvement yield, and token/latency cost — and the
best model often shifts across evolution phases (broad early exploration versus
late fine-grained refinement).

Enable the opt-in adaptive multi-armed bandit scheduler under
`llm.adaptive_ensemble` to reallocate model traffic dynamically:

```yaml
llm:
  models:
    - name: "gemini-2.5-pro"
      weight: 0.5
    - name: "gemini-2.5-flash"
      weight: 0.5
  adaptive_ensemble:
    strategy: "discounted_ucb1"   # "static" (default), "discounted_ucb1", or "discounted_thompson"
    discount_factor: 0.95         # gamma in (0, 1]; < 1.0 adapts to non-stationary phases
    min_weight: 0.05              # exploration floor per active model (must satisfy min_weight <= 1/k)
    warmup_pulls_per_model: 1     # initial round-robin pulls per active model
    ucb_c: 0.5                    # exploration bonus coefficient (discounted_ucb1)
    prior_alpha: 1.0              # Beta prior alpha (discounted_thompson)
    prior_beta: 1.0               # Beta prior beta (discounted_thompson)
    valid_reward: 0.25            # base reward for valid evaluated candidates
    improvement_weight: 0.75      # weight on bounded positive fitness improvement
    improvement_scale: 0.1        # saturation scale for tanh(relative_improvement / scale)
    cost_penalty_weight: 0.0      # optional token-cost penalty weight (0.0 disables)
    token_cost_scale: 10000.0     # reference token count for cost penalty
    latency_penalty_weight: 0.0   # optional LLM latency penalty weight (0.0 disables)
    latency_cost_scale: 60.0      # reference latency in seconds for penalty
    seed: null                    # optional isolated RNG seed (falls back to llm/top-level seed)
```

- **Zero change when disabled:** omitting `llm.adaptive_ensemble` or setting
  `strategy: "static"` keeps the existing static weighted sampling and its RNG
  sequence unchanged.
- **Non-stationary adaptation:** `discounted_ucb1` (Garivier & Moulines, 2008)
  and `discounted_thompson` (Raj & Kalyani, 2017) exponentially discount past
  observations by `discount_factor` on every update, while `min_weight`
  guarantees every active (`weight > 0`) model retains ongoing exploration so
  recovering models are rediscovered. Models with `weight: 0` remain disabled.
- **Bounded, fault-tolerant reward:** failed diffs, LLM errors, timeouts,
  novelty rejections, and non-finite (`NaN`/`±inf`) fitness scores record
  reward `0.0` without corrupting bandit statistics. Valid candidates receive a
  bounded reward in `[0.0, 1.0]` combining validity, smoothly saturated
  improvement over the parent, and optional token/latency penalties.
- **Multi-process & checkpoint support:** the scheduler lives exclusively in
  the controller process, assigns a `selected_model_index` to each worker task,
  and updates on completion without cross-process races. State (including arm
  statistics and isolated RNG state) is saved to `bandit_state.json` inside
  each checkpoint and validated on resume; older checkpoints without
  `bandit_state.json` load cleanly and start fresh.
- **Observability:** arm allocation summaries are logged at checkpoints and run
  completion, recorded in evolution trace metadata (`bandit_arm_index`,
  `bandit_reward`, `bandit_selection_probabilities`), and exposed via
  `get_bandit_stats()`. Evaluator judge models (`llm.evaluator_models`) and
  novelty-judge checks (`database.novelty_llm`) remain static and do not mutate
  adaptive bandit state.

## Run-level token budget

Set `max_total_tokens` at the top level to a positive integer. Omit it or use
`null` (the default) to run without a token limit.

```yaml
max_iterations: 1000
max_total_tokens: 500000
```

The parallel controller stops submitting iterations when reported usage reaches
the budget. It processes outstanding results under their usual deadlines, then
saves a final checkpoint and logs any overshoot. This is a **soft limit**.
Even a single response can exceed the remaining budget.

The total includes reported generation, evaluator feedback and novelty checks
during evolution, including usage returned with failed or rejected candidates.
It excludes initial seed evaluation and calls for which no usage is returned.
Keep an iteration limit in place if your provider omits usage.

Checkpoints store cumulative usage even when the limit is disabled. For example,
resuming with 480,000 tokens used leaves 20,000 under the limit above. If the
checkpoint has already reached the limit, raise or remove it to continue.
Older checkpoints without usage start at zero and log a warning when a limit is set.

The same checkpoints also split the total by where the call was made: `proposal`
(generation), `evaluator` (LLM feedback) and `novelty` (the novelty judge). The end of
a run logs this split with an `other` share, which is usage no call site tagged. Usage
restored from a checkpoint saved before the split shows up as `other`. The split is for
reporting only. The budget compares the total.

## Command-Line Options

```bash
openevolve-run initial_program.py evaluator.py \
  --config config.yaml \
  --iterations 100 \
  --target-score 0.95 \
  --checkpoint path/to/checkpoint_directory \
  --logger-prefix run1
```

`--target-score` stops the run once `combined_score` reaches the value. `--checkpoint` resumes from a saved run. `--logger-prefix` keeps log output distinguishable across parallel runs (it logs as `run1.openevolve.*`).

## Evolution Modes

```yaml
diff_based_evolution: true      # SEARCH/REPLACE diffs; false asks for a full rewrite every iteration
full_rewrite_probability: 0.2    # With diffs on, chance an iteration asks for a full rewrite instead
enforce_evolve_blocks: true      # Revert edits outside the EVOLVE-BLOCK-START/END markers

evolution_trace:
  enabled: true
  include_failures: true         # Also log failed iterations to <trace name>_failures.jsonl
```

## Feature Engineering

**Control how programs are organized in the quality-diversity grid:**

```yaml
database:
  feature_dimensions: 
    - "complexity"      # Built-in: code length
    - "diversity"       # Built-in: structural diversity
    - "performance"     # Custom: from your evaluator
    - "memory_usage"    # Custom: from your evaluator
    
  feature_bins:
    complexity: 10      # 10 complexity levels
    performance: 20     # 20 performance buckets
    memory_usage: 15    # 15 memory usage categories
```

**Important**: Return raw values from evaluator, OpenEvolve handles binning automatically.

## Passing Arguments to Your Evaluator

If your `evaluate()` function takes extra keyword arguments beyond the program
path, pass them with the `--evaluator-args` CLI flag (a JSON object):

```bash
openevolve-run initial_program.py evaluator.py \
  --evaluator-args '{"weight": 2.0, "label": "experiment-1"}'
```

or configure them in YAML:

```yaml
evaluator:
  evaluator_args:
    weight: 2.0
    label: "experiment-1"
```

OpenEvolve inspects the signature of your `evaluate()` function: arguments are
forwarded only when the function accepts them (named parameters or `**kwargs`),
and a startup error lists the offending keys and the actual signature if it
does not — so typos fail fast instead of silently doing nothing. Evaluators
with a single `program_path` argument are unaffected.

This replaces the earlier workaround of smuggling per-run settings to the
evaluator through environment variables. (Note: custom top-level keys in
`config.yaml` are dropped silently by the config parser — use
`evaluator.evaluator_args` or the CLI flag instead.)

## Stopping Programs That Crash, Hang, or Use Too Much Memory

By default, `evaluate()` runs in a thread of a worker process. Python cannot stop a
thread, so a program that never ends keeps running after `evaluator.timeout`. A program
that crashes the interpreter takes the worker with it. To stop such programs, set:

```yaml
evaluator:
  isolation: process      # default: none
  timeout: 300
  memory_limit_mb: 4096   # optional, works only with isolation: process
```

Each worker then keeps one evaluation process, which loads your evaluator file. A
timeout, a crash, or too much memory ends that process with its children and fails only
that program. The reason is recorded, and the next program gets a fresh process.

- **This is not a sandbox.** Programs still have your files, your network, and your
  environment, including API keys. For code that you do not trust, use a container.
- `memory_limit_mb` counts the resident memory of the evaluation process and all its
  children, measured about 20 times per second while a program is evaluated. A new child
  counts after about a second. A program that allocates fast can pass the limit before it is
  stopped. Memory that forked children share counts once for each child.
- A program that ends a process in which others ran before runs once more in a fresh
  process, because an earlier program can be the cause. Both runs share one `timeout`.
- Processes get SIGTERM, and SIGKILL 5 seconds later. `atexit` functions do not run then. To
  remove containers or files after a timeout, handle SIGTERM in your evaluator or in the
  child process that owns them, and end the handler with `os._exit()`. Windows has no
  SIGTERM, so there the processes end at once.
- A process can survive when the one that started it ended before, for example in a crash.
  On Linux and macOS this happens only to a process in a session of its own.
- Metrics must be numbers, strings, `None`, NumPy values, or lists and dicts of these.
  Artifacts of other types are stored as `str(value)`.
- Module-level state of the evaluator lasts from one program to the next. For a fresh
  process per program, also set the top-level `max_tasks_per_child: 1` (Python 3.11 or later).

## Evaluation and Prompt Feedback

- `evaluator.cascade_evaluation` selects the evaluation path. With a cascade,
  `evaluate_stage1(path)` can screen out candidates before more expensive stages.
  Each threshold gates the next stage; the check uses a numeric
  `combined_score` when available and otherwise averages the numeric metrics,
  excluding the `error` metric and boolean flags. If the cascade is off
  or there is no stage 1, OpenEvolve calls `evaluate(path)` directly.
- `evaluator.use_llm_feedback` adds a separate LLM judging pass after evaluation
  when judge models are configured. Numeric judge results add `llm_*` metrics.
  If there is already a `combined_score` and the judge returns numeric scores,
  the final score is 70% evaluator score and 30% mean judge score.
  `llm_feedback_weight` scales the reported judge metrics, not that blend.
- `evaluator.llm_score_bounds` (`[low, high]`) discards judge scores outside the
  range before they are averaged or blended, the same way non-finite scores are
  discarded. Left at `null`, the built-in evaluation template (which asks for
  0.0–1.0) is bounded to `[0.0, 1.0]`, and a custom `evaluation` template in
  `prompt.template_dir` keeps any finite scale. Set explicit bounds for a custom
  scale, or `[-.inf, .inf]` to turn the check off.
- `evaluator.llm_feedback_strip_comments: true` removes comments and docstrings
  from Python candidates before they are shown to the judge, so text in comments
  cannot steer the judge's scores. Code in other languages is sent unchanged.
- `prompt.use_template_stochasticity` samples wording from
  `prompt.template_variations` for matching placeholders in the user template.
  It changes the prompt text, not how a candidate is scored. Use fixed wording
  in place of those custom placeholders when turning variations off.

For diagnostics from your own evaluator, return an [artifact](#artifacts)
instead of enabling the judge. For example, save the following as `evaluator.py`:

```python
import ast
from pathlib import Path

from openevolve.evaluation_result import EvaluationResult


def evaluate_stage1(program_path):
    try:
        ast.parse(Path(program_path).read_text())
    except SyntaxError:
        return EvaluationResult(
            metrics={"combined_score": 0.0},
            artifacts={"stderr": "Fix the Python syntax before running stage 2."},
        )
    return EvaluationResult(metrics={"combined_score": 1.0})


def evaluate_stage2(program_path):
    # Replace this marker with the expensive evaluation in a real run.
    return {"stage2_reached": 1.0}


def evaluate(program_path):
    result = evaluate_stage1(program_path)
    if result.metrics["combined_score"] >= 0.5:
        result.metrics.update(evaluate_stage2(program_path))
    return result
```

With OpenEvolve installed, run this from the same directory to check the
cascade and render the diagnostic locally. It makes no model calls:

```python
import asyncio

from openevolve.config import EvaluatorConfig, PromptConfig
from openevolve.evaluator import Evaluator
from openevolve.prompt.sampler import PromptSampler

evaluator = Evaluator(
    EvaluatorConfig(
        cascade_evaluation=True,
        cascade_thresholds=[0.5],
        use_llm_feedback=False,
    ),
    "evaluator.py",
)
metrics = asyncio.run(evaluator.evaluate_program("def broken(", program_id="example"))
assert metrics == {"combined_score": 0.0}

sampler = PromptSampler(PromptConfig(include_artifacts=True, use_template_stochasticity=False))
prompt = sampler.build_prompt(
    current_program="def broken(",
    program_metrics=metrics,
    program_artifacts=evaluator.get_pending_artifacts("example"),
)
assert "Fix the Python syntax before running stage 2." in prompt["user"]
assert asyncio.run(evaluator.evaluate_program("pass"))["stage2_reached"] == 1.0
```

## Custom Prompt Templates

**Advanced prompt engineering** with custom templates:

```yaml
prompt:
  template_dir: "custom_templates/"
  use_template_stochasticity: true
  template_variations:
    greeting:
      - "Let's enhance this code:"
      - "Time to optimize:"
      - "Improving the algorithm:"
    improvement_suggestion:
      - "Here's how we could improve this code:"
      - "I suggest the following improvements:"
      - "We can enhance this code by:"
```

**How it works:** Place `{greeting}` or `{improvement_suggestion}` placeholders in your templates, and OpenEvolve will randomly choose from the variations for each generation, adding diversity to prompts.

See [prompt examples](../examples/llm_prompt_optimization/templates/) for complete template customization.

## Island Scheduling

Pass an optional selector to `run_evolution`:

```python
def select_island(context):
    # Schedule the next iteration on the island with the fewest pending tasks.
    return min(range(len(context.islands)), key=lambda i: context.pending_counts[i])


if __name__ == "__main__":  # required: spawned workers import this module
    result = run_evolution(
        initial_program="program.py",
        evaluator="evaluator.py",
        island_selector=select_island,
    )
```

The selector receives a read-only `IslandSelectionContext` with the iteration number,
pending task counts, and each island's population size, best and average score, diversity, and
generation. It must return an island ID from `0` to `num_islands - 1`. It runs in the
main process before each iteration is submitted. Without a selector, OpenEvolve uses
its existing balanced island scheduling.

When you resume with fewer islands, the database keeps the extra islands from the
checkpoint. The selector sees only the islands it can schedule. Both
`context.islands` and `context.pending_counts` have `num_islands` entries.

## Population Strategies

Population management can use decision hooks. For example, this policy lets a
candidate replace an island's MAP-Elites cell occupant when their scores tie:

```python
from openevolve import run_evolution
from openevolve.population import PopulationStrategy

strategy = PopulationStrategy(
    replace_cell=lambda state, candidate, incumbent, island: (
        candidate.metrics["combined_score"] >= incumbent.metrics["combined_score"]
    ),
)

if __name__ == "__main__":  # required: spawned workers import this module
    result = run_evolution("program.py", "evaluator.py", population_strategy=strategy)
```

Other optional hooks are `admit(state, candidate, island) -> bool`,
`archive(state, candidate) -> ArchiveDecision`,
`evict(state, count, protected_ids) -> sequence of program IDs`,
`migration_due(state) -> bool`, `migrate(state) -> sequence of MigrationMove`,
and `select_parent(state, island) -> program ID`.
`state` is a detached `PopulationSnapshot` of programs, island memberships, cell owners,
the archive, population limits, and migration generations. Unspecified hooks retain
the existing rules. `ProgramDatabase` validates decisions and applies all changes;
the strategy never receives the mutable database. The initial seed cannot be rejected.

### Choosing complementary inspirations

Use `select_inspirations(state, parent, island, limit)` to decide which programs
to show alongside a parent. For example, if an evaluator reports accuracy and
throughput for every program, pick specialists that improve on the parent:

```python
from openevolve.population import PopulationStrategy

def specialists(state, parent, island, limit):
    candidates = [state.programs[pid] for pid in sorted(state.islands[island])]
    chosen = []
    if not candidates:
        return []
    for metric in ("accuracy", "throughput"):
        best = max(candidates, key=lambda p: p.metrics[metric])
        if best.metrics[metric] > parent.metrics[metric] and best.id not in chosen:
            chosen.append(best.id)
    return chosen[:limit]

strategy = PopulationStrategy(select_inspirations=specialists)
```

Pass the strategy to `run_evolution` as above. The hook runs in the controller
and returns up to `limit` distinct IDs from the requested island, excluding
the parent. It can return an empty list. The worker still omits programs
already shown in the top or diverse sections. A zero limit skips the hook.

For a quality/cost trade-off, you can sample the Pareto frontier directly:

```python
from openevolve.population import PopulationStrategy, pareto_inspirations

strategy = PopulationStrategy(
    select_inspirations=pareto_inspirations(maximize="accuracy", minimize="latency_ms")
)
```

This leaves fitness and parent selection unchanged. Among successful non-parent
programs with both metrics finite, the hook keeps the lowest latency at each
accuracy only if it beats all higher-accuracy programs. Equal pairs use the
smallest program ID. One slot gets the most accurate program. Two slots keep
both extremes, and larger budgets sample evenly by rank along the frontier.

### Epsilon-lexicase parent selection

Parent selection can use epsilon-lexicase selection (La Cava et al.,
[arXiv:1905.13266](https://arxiv.org/abs/1905.13266)) instead of the default
sampler (uniform-random island exploration, archive-elite exploitation, and
fitness-weighted draws). Cases are shuffled with an isolated
RNG and candidates are filtered case by case: a candidate passes when its
error is within epsilon of the best error among the survivors, so
specialists on hard cases can become parents even with a mediocre aggregate
score. Enable it in YAML by listing the training-case metrics explicitly:

```yaml
database:
  lexicase_selection:
    cases:
      - {metric: case_0_error, direction: min}
      - {metric: case_1_error, direction: min}
      - {metric: throughput, direction: max}
    epsilon_mode: mad   # "mad" (automatic) or "fixed"
    epsilon: 0.05       # used only with epsilon_mode: fixed
    seed: 42            # optional; falls back to database.random_seed
```

`direction` is required (`min` or `max`; max metrics are sign-flipped into
errors). `epsilon_mode: mad` recomputes epsilon per case as the median
absolute deviation of the surviving candidates' finite errors (the paper's
dynamic automatic-epsilon variant); `fixed` applies one epsilon in raw
metric units. Only the listed metrics are ever read — `combined_score`,
holdout metrics, and feature dimensions never enter selection implicitly.
Without the `lexicase_selection` block, the default sampler and its random
sequence are unchanged.

Selection runs in the controller process before each iteration is submitted
(both `sample()` and the parallel `sample_from_island()` path), only among
programs of the requested island. Missing, boolean, non-numeric, NaN, or
infinite values count as worst and are filtered out on informative cases; a
case with no finite values among survivors is skipped; when no case can
discriminate, the parent is drawn uniformly from the island. Ties pass the
filter and are broken uniformly with the isolated RNG.

Fallback convention: an island with no usable programs — empty, or every
reference stale — falls back to the default global sampling rules
(exploration/exploitation/weighted) **without** custom parent selection, so
neither the hook nor the built-in selector ever picks a parent from a
different island. The `select_parent` hook is never invoked with an empty
candidate set. With the feature disabled, the empty-island fallback and its
random sequence are exactly the legacy behavior.

Numeric semantics: integer metric values are kept exact, and a case whose
finite errors include any integer is compared with exact rational arithmetic
(no float64 rounding or overflow, even for values such as `10**400`). In fixed
mode, integer `epsilon` is kept exact: when it cannot be represented
exactly in float64 (e.g. `2**53+3`), the threshold comparison uses rational
arithmetic rather than a rounded float, so a worse candidate is not wrongly
kept. MAD ignores the configured epsilon entirely during selection.
Float-only MAD cases use float arithmetic with an overflow-safe median
midpoint; a threshold that overflows to infinity keeps all finite-error
candidates.
The selector's RNG state is saved in checkpoints and validated on load:
version must be 3, the internal vector must have 625 unsigned 32-bit integer
words, the 624-word state vector and the trailing cursor are checked
**separately** (an all-zero vector is rejected even when the cursor is
non-zero, and the cursor must lie in `[0, 624]`), and `gauss_next` must be a
finite float or null (NaN/inf are rejected). Invalid state layouts raise
`ValueError`; old checkpoints without the state load fine. Resuming with the
same configuration continues the selection sequence.
Fixed epsilon is in raw metric units — prefer `mad` when metric scales differ
widely.

`lexicase_selection` keeps its original position in `DatabaseConfig`.
The optional `pareto_selection` field follows it, preserving existing positional calls.

For custom logic, `PopulationStrategy(select_parent=...)` overrides the
built-in selector. The hook receives the detached `PopulationSnapshot` and
the requested island index and must return one existing program ID from that
island; invalid returns raise `ValueError`. Like `select_inspirations`, it
runs against a full population snapshot (a deepcopy of the population per
call), so prefer the config-driven selector — which reads only the listed
case metrics and copies nothing — for large populations.
See `examples/lexicase_parent_selection/` for a runnable example, including
an offline demo and the full paired-seed experiment harness. The example
keeps holdout metrics out of the search entirely: its evaluator returns
training metrics only, and holdout cases are scored separately after the run
(`evaluate_holdout`), never feeding prompts, selection, or stopping.

### Multi-objective Pareto (NSGA-II) selection

Use Pareto selection when an improvement on one metric can come at a cost
on another. For example, an evaluator might return both accuracy and latency.
The following configuration lets fast programs and accurate programs compete
for parent slots, even when neither is best on both measures.

```yaml
database:
  archive_size: 50
  pareto_selection:
    objectives:
      - {metric: accuracy, direction: max, reference: 0.70}
      - {metric: latency_ms, direction: min, reference: 100}
    selection_mode: nsga2_tournament
    tournament_size: 2
    front_decay: 0.5
    inspiration_strategy: pareto_diverse
    archive_strategy: nsga2_crowding
    seed: 42
```

List at least one objective. Each needs a unique, nonblank evaluator metric
name and a direction of `min` or `max`. Each optional `reference` is a finite
number in the original metric units. References affect hypervolume only.
Unknown keys in this block or its objectives raise an error. Choose either
`pareto_selection` or `lexicase_selection`. Omitting both or setting them to
`null` keeps the default sampler, archive, random sequence, logs and checkpoint layout.

**Ranking and diversity**

A program dominates another when it is at least as good on every objective
and strictly better on at least one. The first front (rank 0) contains all
undominated programs. Removing it reveals rank 1, and so on. Equal vectors
share a rank. NSGA-II sorting takes O(M N²) time for M objectives and N
candidates. Only listed objectives enter the comparison. Scalar fitness
still governs the default MAP-Elites cells, best program, stopping and migration.

For example, programs A (0.90, 60 ms) and B (0.80, 30 ms) both reach rank 0.
C (0.80, 70 ms) falls to rank 1 because both A and B dominate it. Within
each front, crowding distance sums the gaps between adjacent neighbors on
each axis divided by that axis's finite range. Larger distances favor sparse
regions. The two endpoints of a varying axis receive infinite distance, as
does its only finite member if the others are missing. A constant axis shared
by multiple members contributes zero. Sorting uses program IDs to resolve ties.

**Parent draws**

| `selection_mode` | How one parent is chosen |
| --- | --- |
| `nsga2_tournament` (default) | Draw distinct contestants, prefer lower rank, then greater crowding distance. Break exact ties uniformly. |
| `front_weighted` | Give rank r weight `front_decay ** r`, then sample uniformly within the selected front. |
| `crowding_proportional` | Give each candidate its rank weight multiplied by a within-front crowding factor. |

`tournament_size` defaults to 2 and must be an integer of at least 2. It is
capped at the available population. Both weighted modes accept
`0 < front_decay <= 1` (default 0.5). At 0.5, each successive rank gets
half the previous rank's weight. At 1, rank has no effect on the weights.
The crowding factor is one plus the distance divided by the largest finite
distance in that front, with a factor of three for infinite distance. When
there is no positive finite distance, the factors are one and two respectively.

**Islands, inspirations and archive**

Both single and parallel parent draws use live members of the requested
island. Empty islands and islands containing only stale IDs fall back to
the existing global sampler without invoking Pareto parent selection on
another island. Migration continues to copy programs between islands.

- `inspiration_strategy: default` keeps the usual sampler. `pareto_diverse`
  ranks the island again after excluding the parent. It fills whole fronts in
  decreasing crowding order. For a partial front it starts with a high-crowding
  program, preferring one that improves on the parent on any axis. Each next
  pick maximizes its distance to the nearest pick in that front, using
  normalized objective values.
- `archive_strategy: nsga2_crowding` (default when enabled) considers the
  current global archive plus the new program. It fills `archive_size` slots
  by rank, retaining the least crowded members of the last front that fits
  only partially. A displaced MAP-Elites cell owner can remain archived.
  Under population pressure, the default eviction policy prefers to remove
  unarchived programs within each MAP-Elites tier. The population limit still
  applies. Set `archive_size: 0` to disable storage or choose `default` for the
  scalar archive.
- A `PopulationStrategy` hook for `select_parent`, `select_inspirations` or
  `archive` takes precedence for that decision alone.

**Numeric safety and hypervolume**

Missing values, booleans, non-numeric values, NaN and infinities count as
worst on that axis and do not widen crowding ranges. Failed evaluations
count as missing on every axis. Listing `error` explicitly allows numeric
error measurements. An error string, `error: true`, a timeout or a false or
zero cascade stage flag still marks the run as failed. Integer comparisons
remain exact beyond the range of double precision. Mixed integer and float gaps use rational arithmetic,
and overflowing float spans are rescaled before normalization.

Set a reference worse than the results of interest on every axis. Hypervolume
measures the union of the boxes between that reference and complete programs
strictly better than it on every axis. In the example above, A covers
`(0.90 - 0.70) × (100 - 60) = 8`. B adds another
`(0.80 - 0.70) × (60 - 30) = 3`, for a total of 11. C adds nothing.
Keep the reference and units fixed when comparing runs.

The calculation uses an interval in one dimension, an O(N log N) sweep in
two, and exact recursive slicing (HSO) above two. An empty qualifying set
gives zero. Missing references and results too large for a float give
`None` (JSON `null`). In four or more dimensions, more than 64 distinct
qualifying non-dominated points also give `None` to bound the cost of exact
slicing. Python callers can raise `max_exact_high_dim_points` in
`openevolve.pareto.compute_hypervolume` and override `reference_point`
by metric name or in objective order.

**Monitoring and resume**

`ProgramDatabase.get_pareto_front()` returns programs in ID order.
`get_pareto_summary()` on the database or `OpenEvolve` reports
`front_size`, `num_fronts`, `total_candidates`, `frontier_ids`,
`hypervolume` and raw `objective_ranges` on the first front. Pass
`island_idx` to scope either query to one island. Global summaries cover
all stored programs, including archive members. Island status logs include
the global frontier. Evolution traces record the child's island-specific
`pareto_front_size` and, when available, `pareto_hypervolume`.

`seed` is an optional integer and defaults to `database.random_seed`.
Only parent draws advance the isolated RNG. Checkpoints store its validated
state in `metadata.json` under `pareto_rng_state`. Resuming with the same
configuration continues the draw sequence. Older checkpoints without this
key load with the initialized selector, and corrupt states raise `ValueError`.
Each enabled controller checkpoint also writes `pareto_frontier.json` with
the global summary and a `frontier` list containing each program's ID,
generation, discovery iteration, metrics and island. The controller replaces
this file atomically and writes non-finite metric values as JSON `null`.

## Artifacts

**Artifacts side-channel** provides rich feedback to accelerate evolution:

```python
# Evaluator can return execution context
from openevolve.evaluation_result import EvaluationResult

return EvaluationResult(
    metrics={"performance": 0.85, "correctness": 1.0},
    artifacts={
        "stderr": "Warning: suboptimal memory access pattern",
        "profiling_data": {...},
        "llm_feedback": "Code is correct but could use better variable names",
        "build_warnings": ["unused variable x"]
    }
)
```

When this program is used as the parent, the default prompt templates include
its saved artifacts if `prompt.include_artifacts` is enabled:

```markdown
## Previous Execution Feedback
Warning: suboptimal memory access pattern
LLM Feedback: Code is correct but could use better variable names
Build Warnings: unused variable x
```

This creates a **feedback loop** where each generation learns from previous mistakes!

## Visualization

**Real-time evolution tracking** with interactive web interface:

```bash
# Install visualization dependencies
pip install -r scripts/requirements.txt

# Launch interactive visualizer
python scripts/visualizer.py

# Or visualize specific checkpoint
python scripts/visualizer.py --path examples/function_minimization/openevolve_output/checkpoints/checkpoint_100/
```

**Features:**

- **Evolution tree** with parent-child relationships
- **Performance tracking** across generations
- **Code diff viewer** showing mutations
- **MAP-Elites grid** visualization
- **Multi-metric analysis** with custom dimensions

![OpenEvolve Visualizer](../openevolve-visualizer.png)
