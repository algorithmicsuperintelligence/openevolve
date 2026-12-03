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
from pathlib import Path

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

    try:
        session_path = _session_file(problem_id)
        if session_path.exists():
            session = ale_bench.restart(
                session_saved_file=str(session_path), num_workers=num_workers
            )
        else:
            session = ale_bench.start(problem_id=problem_id, num_workers=num_workers)
        if session is None:
            raise RuntimeError("ale_bench returned no session")

        code = Path(program_path).read_text()
        result = session.public_eval(code=code, code_language="cpp23")
        session.save(str(session_path))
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
