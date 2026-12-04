"""Evaluator for ALE-Bench (Sakana AI, https://sakana.ai/ale-bench/) problems.

Evolves C++ solutions for AtCoder Heuristic Contest style problems: the
candidate is submitted to an ALE-Bench session, which compiles and runs it
inside its own judge containers (so LLM-generated code never runs bare on
the host) and returns per-case judge results with absolute scores.

Fitness is the session's overall absolute score (higher is better;
compilation and internal errors score 0). The worst case's judge message and
stderr are returned as artifacts, which is the feedback channel that shows
the next iteration *why* a case failed. Nothing the candidate prints is
trusted; every number comes from the ALE-Bench judge.

Requirements (see README): Python >= 3.11, Docker, and the ale-bench package
(git install); problem data is downloaded from the HuggingFace Hub on first
use of a problem.

Problem selection (first match wins):
  1. ``evaluator_args`` / ``--evaluator-args``:
     ``{"problem_id": "ahc046", "num_workers": 4}``
  2. environment: ``ALE_PROBLEM``, ``ALE_WORKERS``

The session is reused across evaluations (restart) and stored under
``$ALE_SESSION_DIR/<problem_id>/session.json`` (default: system temp dir) so
the example directory stays clean and downloaded data/containers are reused.
EVOLVE-BLOCK markers use ``//`` comments, which the C++ judge ignores, so
the program text is submitted as-is.
"""

import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from pathlib import Path

# The problem data is fully cached after the first use of a problem, and the
# judge runs locally in Docker - evaluation has no legitimate network needs.
# huggingface_hub's per-call HEAD/validation requests have no read timeout on
# every path (in particular the hf_xet download machinery used for Xet-backed
# datasets), so a blackholed connection hangs the evaluation forever; inside
# OpenEvolve's single-worker pool one such hang wedges every later evaluation
# (the framework's timeout does not stop the running call, issue #610).
# Offline mode serves the dataset from the cache and never opens a socket.
# Pre-download a problem once before evolving (see README.md).
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# OpenEvolve's process pool leaves the start method at the platform default
# (fork on Linux; Python >= 3.11 only sets max_tasks_per_child). A forked
# worker inherits the controller's already-initialized native thread pools -
# ale_bench loads its standings tables with polars, whose rust pool survives
# the fork with dead thread handles, so the worker's first polars
# LazyFrame.collect() waits forever (observed: every candidate evaluation in
# a 40-iteration pilot timed out at 600 s while the same evaluation takes
# ~20 s in a fresh process; the discarded best scored 67982 vs the seed's
# 50). Spawned workers start clean. This must run before the pool is
# created, i.e. at evaluator import in the controller process.
import multiprocessing as _mp

try:
    _mp.set_start_method("spawn", force=True)
except RuntimeError:  # already set (e.g. re-import)
    pass

try:
    import ale_bench
except ImportError as e:  # pragma: no cover - DX hint for example users
    raise ImportError(
        "the ale_bench package is required for this example (Python >= 3.11,"
        " git install; see README.md)"
    ) from e

from openevolve.evaluation_result import EvaluationResult

DEFAULT_PROBLEM = "ahc046"
DEFAULT_WORKERS = 4
FEEDBACK_CAP = 3000
STATEMENT_CAP = 8000
_STATEMENT_CACHE: dict = {}


def _problem_context(problem_id):
    """Statement + example I/O from the cached ALE-Bench dataset zip.

    ALE-Bench downloads each problem as ``<problem_id>.zip`` into the local
    HuggingFace cache; the English statement is markdown and flows into the
    evolution prompts as an evaluator artifact. Returns {} when the cache
    has not been populated yet (the first evaluation downloads it).
    """
    if problem_id in _STATEMENT_CACHE:
        return _STATEMENT_CACHE[problem_id]
    import glob
    import zipfile

    cache = os.environ.get("ALE_CACHE_DIR") or os.path.expanduser("~/.cache/ale-bench")
    pattern = os.path.join(
        cache, "datasets--SakanaAI--ALE-Bench", "snapshots", "*", problem_id + ".zip"
    )
    context: dict = {}
    for zip_path in sorted(glob.glob(pattern)):
        try:
            with zipfile.ZipFile(zip_path) as z:
                # the dataset zips store entries with a double slash
                # ("<problem>//<file>"); normalize for lookup, read the
                # original name
                members = {name.replace("//", "/"): name for name in z.namelist()}

                def _text(member, cap):
                    if member not in members:
                        return None
                    return z.read(members[member]).decode("utf-8", errors="replace")[:cap]

                statement = _text(problem_id + "/statement_en.md", STATEMENT_CAP)
                if statement is not None:
                    context["statement"] = statement
                example = []
                for member, label, cap in (
                    ("example_input.txt", "input", 800),
                    ("example_output.txt", "output", 400),
                ):
                    text = _text(problem_id + "/" + member, cap)
                    if text is not None:
                        example.append(label + ":\n" + text)
                if example:
                    context["example_io"] = "\n".join(example)
                break
        except Exception:
            continue
    _STATEMENT_CACHE[problem_id] = context
    return context


def _resolve(evaluator_kwargs):
    problem_id = (
        evaluator_kwargs.get("problem_id") or os.environ.get("ALE_PROBLEM") or DEFAULT_PROBLEM
    )
    num_workers = evaluator_kwargs.get("num_workers") or os.environ.get("ALE_WORKERS")
    num_workers = int(num_workers) if num_workers is not None else DEFAULT_WORKERS
    return problem_id, num_workers


def _session_file(problem_id):
    base = os.environ.get("ALE_SESSION_DIR") or os.path.join(tempfile.gettempdir(), "ale_bench")
    d = Path(base) / problem_id
    d.mkdir(parents=True, exist_ok=True)
    return d / "session.json"


# Hard cap for one session evaluation, in a fresh thread without an event
# loop. Healthy evaluations measure 20-60 s (50 public cases, 4 judge
# containers), so 300 s is >5x the observed worst case and still below the
# framework's evaluator timeout, so a wedged evaluation surfaces here first
# and the worker stays usable for the next one.
SESSION_HARD_TIMEOUT = float(os.environ.get("ALE_SESSION_TIMEOUT", "300"))


def _session_eval(program_path, problem_id, num_workers):
    """Run one ALE-Bench evaluation; call with no running event loop on the
    calling thread.

    OpenEvolve's process-pool workers evaluate inside a running event loop,
    and the libraries under ale_bench (huggingface_hub with hf_xet, the
    docker client) contain loop-aware sync wrappers that block forever when
    they detect a loop that is already busy with the calling code - observed
    as every candidate evaluation hanging until the framework timeout while
    the same call completes in ~20 s from a plain thread. A plain thread has
    no ambient loop, which is exactly the environment those libraries are
    tested in.
    """
    session_path = _session_file(problem_id)
    if session_path.exists():
        session = ale_bench.restart(session_saved_file=str(session_path), num_workers=num_workers)
    else:
        session = ale_bench.start(problem_id=problem_id, num_workers=num_workers)
    if session is None:
        raise RuntimeError("ale_bench returned no session")

    code = Path(program_path).read_text()
    result = session.public_eval(code=code, code_language="cpp23")
    session.save(str(session_path))
    return result


def _feedback(result):
    """Pick the most informative case: the first non-ACCEPTED one, else the first."""
    cases = result.case_results or []
    chosen = next(
        (c for c in cases if str(c.judge_result) != "ACCEPTED"), cases[0] if cases else None
    )
    if chosen is None:
        return "no case results", ""
    verdict = f"{chosen.judge_result}: {chosen.message}"
    stderr = (chosen.error_str or "").strip()
    return verdict[:FEEDBACK_CAP], stderr[-FEEDBACK_CAP:]


def evaluate(program_path, problem_id=None, num_workers=None):
    """Score an evolved C++ solution against an ALE-Bench problem."""
    explicit = {}
    if problem_id is not None:
        explicit["problem_id"] = problem_id
    if num_workers is not None:
        explicit["num_workers"] = num_workers
    problem_id, num_workers = _resolve(explicit)

    metrics = {
        "combined_score": 0.0,
        "valid": 0.0,
        "max_execution_time_s": 0.0,
        "max_memory_mib": 0.0,
    }
    artifacts = {"problem": problem_id}
    artifacts.update(_problem_context(problem_id))

    try:
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            # deliberately not a `with` block: exiting it would join the
            # worker thread, and a wedged evaluation must not block here
            future = pool.submit(_session_eval, program_path, problem_id, num_workers)
            result = future.result(timeout=SESSION_HARD_TIMEOUT)
        finally:
            pool.shutdown(wait=False)
    except FutureTimeoutError:
        # the underlying thread stays wedged (it cannot be killed in Python,
        # mirroring upstream issue #610 for the framework timeout) but each
        # evaluation gets a fresh thread, so the worker keeps evaluating
        artifacts["error"] = f"session evaluation exceeded {SESSION_HARD_TIMEOUT:.0f}s"
        return EvaluationResult(metrics=metrics, artifacts=artifacts)
    except Exception as e:  # docker/HF/session failures must not kill the run
        artifacts["error"] = f"{type(e).__name__}: {e}"[:FEEDBACK_CAP]
        return EvaluationResult(metrics=metrics, artifacts=artifacts)

    cases = result.case_results or []
    metrics["combined_score"] = float(result.overall_absolute_score)
    metrics["valid"] = 1.0 if str(result.overall_judge_result) == "ACCEPTED" else 0.0
    metrics["max_execution_time_s"] = max((c.execution_time for c in cases), default=0.0)
    metrics["max_memory_mib"] = max((c.memory_usage for c in cases), default=0) // (1024 * 1024)
    if result.overall_relative_score is not None:
        metrics["relative_score"] = float(result.overall_relative_score)

    verdict, stderr = _feedback(result)
    artifacts["judge_result"] = str(result.overall_judge_result)
    artifacts["feedback"] = verdict
    if stderr:
        artifacts["stderr"] = stderr
    return EvaluationResult(metrics=metrics, artifacts=artifacts)
