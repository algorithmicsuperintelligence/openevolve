"""Evaluator for ALE-Bench (Sakana AI, https://sakana.ai/ale-bench/) problems.

Evolves C++ solutions for AtCoder Heuristic Contest style problems: the
candidate is submitted to an ALE-Bench session, which compiles and runs it
inside its own judge containers (so LLM-generated code never runs bare on
the host) and reports per-case judge results with absolute scores.

Scoring honors the problem's score direction
(``session.problem.metadata.score_type``): ``maximize`` problems use the
judge's overall absolute score as fitness. ``minimize`` problems rank
accepted-case count first, then lower total accepted cost (the judge sums
only accepted costs, so a fitness based on the sum alone would reward
failing cases); public evaluations carry no relative scores, and when they
are present (private evaluation) the judge's own relative ranking is used
directly. The raw score is always reported as the ``absolute_score``
metric. Compilation and internal errors score 0. The first non-ACCEPTED
case's verdict, message and stderr are
returned as artifacts - the feedback channel that shows the next iteration
*why* a case failed. Nothing the candidate prints is trusted; every number
comes from the ALE-Bench judge.

Each evaluation runs in a fresh session in a child interpreter (one
``ale_bench.start`` + ``public_eval`` + ``close`` per candidate): no state
leaks between candidates or between runs, extracted tool directories are
cleaned up, and the hard deadline (``ALE_SESSION_TIMEOUT``, default 300 s)
kills the child's whole process group - a wedged evaluation actually stops
instead of lingering in an abandoned thread. Healthy evaluations measure
20-60 s (50 public cases, 4 judge containers), so the deadline is >5x the
observed worst case and below the framework's evaluator timeout, keeping
the worker usable for the next evaluation (the framework timeout cannot
stop a running call, upstream issue #610).

The session never touches the Hugging Face Hub after the problem data is
cached: ``HF_HUB_OFFLINE`` is set (unless the operator overrides it) before
``ale_bench`` imports the Hub library, because its dataset validation
requests have no read timeout and a blackholed connection hangs forever.
Pre-download a problem once before evolving (see README.md).

Requirements (see README): Python >= 3.11, Docker with the ALE-Bench judge
images built, and the ale-bench package (git install, pinned in
requirements.txt).

Problem selection (first match wins):
  1. ``evaluator_args`` / ``--evaluator-args``:
     ``{"problem_id": "ahc046", "num_workers": 4}``
  2. environment: ``ALE_PROBLEM``, ``ALE_WORKERS``

EVOLVE-BLOCK markers use ``//`` comments, which the C++ judge ignores, so
the program text is submitted as-is.
"""

import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import cast

# Dataset access only: the judge runs locally in Docker. Must run before
# ale_bench (transitively) imports huggingface_hub. "0" is preserved.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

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
EXAMPLE_IO_CAP = 1600

# Hard deadline for one session evaluation (child process group is killed
# when it expires). >5x the measured healthy worst case, below the
# framework's evaluator timeout.
SESSION_HARD_TIMEOUT = float(os.environ.get("ALE_SESSION_TIMEOUT", "300"))

# Grace period after SIGTERM before SIGKILL: the child's SIGTERM handler
# unwinds through its finally (session.close() removes judge containers and
# the extracted tool directory), which needs a moment.
TERM_GRACE_S = 10.0

# Minimization fallback ranking (public evaluations carry no relative
# scores): accepted-case count first, then lower total accepted cost, as
# k - min(C, BOUND-1)/BOUND. The cost term is strictly below 1, so the
# count bracket always dominates. BOUND must exceed the worst plausible
# total accepted cost: measured ahc019 public-eval totals reach 1.6e13
# (the run-merging seed's 50-case sum is 16078000000000), so a bound of
# 1e13 clamped every all-accepted candidate to the same fitness and hid
# real cost improvements during evolution; 1e15 gives ~60x headroom and
# typical per-case score granularity (1e6..1e11) resolves to 1e-9..1e-4
# of fitness, far above float64 resolution at k=50. Totals above the
# bound still clamp (documented degenerate case).
MINIMIZE_COST_BOUND = 1e15

# Command prefix that runs this file as the child session process; tests
# override it to exercise the boundary without the real package.
_CHILD_COMMAND = None


def _resolve(evaluator_kwargs):
    problem_id = (
        evaluator_kwargs.get("problem_id") or os.environ.get("ALE_PROBLEM") or DEFAULT_PROBLEM
    )
    num_workers = evaluator_kwargs.get("num_workers") or os.environ.get("ALE_WORKERS")
    num_workers = int(num_workers) if num_workers is not None else DEFAULT_WORKERS
    return problem_id, num_workers


def _case_payload(case):
    return {
        "judge_result": str(case.judge_result),
        "absolute_score": getattr(case, "absolute_score", 0),
        "message": str(getattr(case, "message", "") or ""),
        "error_str": str(getattr(case, "error_str", "") or ""),
        "execution_time": float(getattr(case, "execution_time", 0.0) or 0.0),
        "memory_usage": int(getattr(case, "memory_usage", 0) or 0),
    }


def _session_eval(program_path, problem_id, num_workers):
    """One evaluation in a fresh ALE-Bench session; runs in the child.

    Returns a JSON-serializable payload with the judge results, the score
    direction, and the problem statement / example I/O taken from the
    session's own problem object (never guessed from cache paths). The
    session is closed on every path so its extracted tool directory does
    not accumulate in tmp.
    """
    session = ale_bench.start(problem_id=problem_id, num_workers=num_workers)
    if session is None:
        raise RuntimeError("ale_bench returned no session")
    try:
        code = Path(program_path).read_text()
        result = session.public_eval(code=code, code_language="cpp23")

        payload = {
            "overall_judge_result": str(result.overall_judge_result),
            "overall_absolute_score": float(result.overall_absolute_score),
            "overall_relative_score": (
                None
                if result.overall_relative_score is None
                else float(result.overall_relative_score)
            ),
            "cases": [_case_payload(c) for c in (result.case_results or [])],
            "problem": problem_id,
        }
        try:
            metadata = session.problem.metadata
            payload["score_type"] = str(getattr(metadata, "score_type", "maximize"))
        except Exception:  # metadata is informational; never fail on it
            payload["score_type"] = "maximize"
        try:
            problem = session.problem
            payload["statement"] = str(problem.statement or "")[:STATEMENT_CAP]
            example = []
            if problem.example_input:
                example.append("input:\n" + str(problem.example_input)[: EXAMPLE_IO_CAP // 2])
            if problem.example_output:
                example.append("output:\n" + str(problem.example_output)[: EXAMPLE_IO_CAP // 2])
            if example:
                payload["example_io"] = "\n".join(example)
        except Exception:  # statement is a prompt aid, not a score input
            pass
        return payload
    finally:
        try:
            session.close()
        except Exception:
            pass


def _child_main(argv):
    """Entry point when this file is executed as the session child."""
    if len(argv) < 6 or argv[1] != "--child":
        raise SystemExit("usage: evaluator.py --child PROGRAM PROBLEM WORKERS OUT_FILE")
    program_path, problem_id, num_workers, out_file = argv[2:6]

    def _terminate(signum, frame):
        # unwind through _session_eval's finally (session.close() removes
        # the judge containers and the extracted tool directory); not caught
        # by the except-Exception below (SystemExit is a BaseException)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _terminate)
    try:
        payload = _session_eval(program_path, problem_id, int(num_workers))
    except Exception as e:  # the parent reports this to the evolution loop
        payload = {"child_error": f"{type(e).__name__}: {e}"[:FEEDBACK_CAP]}
    with open(out_file, "w") as f:
        json.dump(payload, f)


def _child_cmd():
    """Interpreter command that runs the session child (this file, or the
    test stub)."""
    return list(_CHILD_COMMAND or [sys.executable, os.path.abspath(__file__)])


def _is_under(path, root):
    """True when path is root itself or lies beneath it (component-wise; a
    sibling like /tmp/ale-eval-x-backup must NOT match /tmp/ale-eval-x)."""
    try:
        Path(os.path.normpath(path)).relative_to(Path(os.path.normpath(root)))
        return True
    except ValueError:
        return False


def _remove_eval_containers(eval_tmp, run=subprocess.run):
    """Best-effort: force-remove judge containers of a terminated evaluation.

    The Docker daemon owns the judge containers and they outlive the child
    process. ALE-Bench bind-mounts each evaluation's extracted tools into
    its containers, so containers whose mount sources live under this
    evaluation's scratch directory belong to it; anything else is left
    alone. Never raises - cleanup must not fail the evaluation result.
    """
    try:
        listed = run(["docker", "ps", "-aq"], capture_output=True, text=True, timeout=30)
        if listed.returncode != 0:
            return
        candidates = listed.stdout.split()
        if not candidates:
            return
        mounts = run(
            ["docker", "inspect", "--format", "{{json .Mounts}}", *candidates],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if mounts.returncode != 0:
            return
        doomed = []
        for container_id, line in zip(candidates, mounts.stdout.splitlines()):
            try:
                entries = json.loads(line)
            except ValueError:
                continue
            if not isinstance(entries, list):
                continue
            if any(
                isinstance(e, dict) and _is_under(str(e.get("Source", "")), eval_tmp)
                for e in entries
            ):
                doomed.append(container_id)
        for container_id in doomed:
            run(["docker", "rm", "-f", container_id], capture_output=True, text=True, timeout=30)
    except Exception:
        pass  # best-effort: docker may be absent or slow; never fail on this


def _run_session_child(program_path, problem_id, num_workers, timeout):
    """Run one evaluation in a child interpreter; kill its process group on
    timeout. Returns the payload dict, or {"child_error": ...}."""
    # Parent-owned scratch for this evaluation: the child runs with
    # TMPDIR pointing here (ale_bench extracts tools and dataset scratch
    # into temp dirs), and the parent removes it on every path - including
    # the SIGKILL path, where no child finally runs.
    eval_tmp = tempfile.mkdtemp(prefix="ale-eval-")
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_file = tf.name
    cmd = _child_cmd() + ["--child", program_path, problem_id, str(num_workers), out_file]
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=dict(os.environ, TMPDIR=eval_tmp),
            start_new_session=True,  # pgid == proc.pid: killable as a group
        )
        try:
            _, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            # Two-stage termination: SIGTERM lets the child's SIGTERM
            # handler unwind through session.close() (judge containers and
            # the extracted tool directory are removed); SIGKILL after the
            # grace period only if the child ignores it. Judge containers
            # of a hard-killed evaluation are owned by the Docker daemon
            # and may survive - remove them manually if that happens.
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                proc.communicate(timeout=TERM_GRACE_S)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                proc.communicate()
            # remove this evaluation's judge containers (the daemon owns
            # them; the child's session.close() never ran on this path)
            _remove_eval_containers(eval_tmp)
            return {"child_error": f"session evaluation exceeded {timeout:.0f}s (terminated)"}
        try:
            with open(out_file) as f:
                return json.load(f)
        except (OSError, ValueError):
            detail = (stderr or b"").decode("utf-8", errors="replace").strip()
            return {"child_error": f"child exited {proc.returncode}: {detail[-FEEDBACK_CAP:]}"}
    finally:
        shutil.rmtree(eval_tmp, ignore_errors=True)
        try:
            os.unlink(out_file)
        except OSError:
            pass


def _feedback(cases):
    """Pick the most informative case: the first non-ACCEPTED one, else the
    first case (when all pass, case 0 stands in for "representative")."""
    chosen = next(
        (c for c in cases if c["judge_result"] != "ACCEPTED"), cases[0] if cases else None
    )
    if chosen is None:
        return "no case results", ""
    verdict = "{}: {}".format(chosen["judge_result"], chosen["message"])
    stderr = (chosen["error_str"] or "").strip()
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
        "absolute_score": 0.0,
        "valid": 0.0,
        "max_execution_time_s": 0.0,
        "max_memory_mib": 0.0,
    }
    artifacts = {"problem": problem_id}

    payload = _run_session_child(program_path, problem_id, num_workers, SESSION_HARD_TIMEOUT)
    if "child_error" in payload:
        # infra failures (docker, dataset, timeout) must not kill the run
        artifacts["error"] = payload["child_error"]
        return EvaluationResult(metrics=metrics, artifacts=artifacts)

    cases = cast(list, payload.get("cases") or [])
    raw = float(payload.get("overall_absolute_score", 0.0))
    score_type = payload.get("score_type", "maximize")
    overall = payload.get("overall_judge_result", "")
    metrics["absolute_score"] = raw
    if overall in ("INTERNAL_ERROR", "COMPILATION_ERROR"):
        # the judge reports zero for these regardless of per-case results;
        # do not let a partially accepted case earn fitness
        metrics["combined_score"] = 0.0
    elif score_type == "minimize":
        # Public evaluations (public_eval) carry no relative scores - only
        # private_eval populates them and session.standings is blocked - so
        # fitness comes from the public per-case results: accepted-case
        # count first (the judge's overall score sums only accepted costs,
        # so a sum-based fitness alone would reward failing cases), then
        # lower total accepted cost, encoded as k - min(C, BOUND-1)/BOUND,
        # floored just above k-1 so count priority survives float64
        # rounding at the clamp. Per-case cost granularity of 1e6..1e11
        # moves fitness by 1e-9..1e-4, above float64 spacing at k=50; a
        # unit cost difference (1e-15) does not resolve, which is the
        # documented trade (see MINIMIZE_COST_BOUND). When relative scores
        # ARE present (private
        # evaluation), the judge's own ranking is used directly.
        relative = payload.get("overall_relative_score")
        if relative is not None:
            metrics["combined_score"] = float(relative)
        else:
            accepted = [c for c in cases if c["judge_result"] == "ACCEPTED"]
            cost = sum(max(0.0, float(c["absolute_score"])) for c in accepted)
            combined = len(accepted) - min(cost, MINIMIZE_COST_BOUND - 1.0) / MINIMIZE_COST_BOUND
            if accepted:
                # Count priority must survive float64 rounding at the clamp:
                # 50 accepted at clamped cost and 49 accepted at zero cost
                # both round to exactly 49.0, so pin the fully accepted run
                # strictly above the next-lower count.
                combined = max(combined, math.nextafter(float(len(accepted) - 1), math.inf))
            metrics["combined_score"] = combined
    else:
        metrics["combined_score"] = raw
    metrics["valid"] = 1.0 if overall == "ACCEPTED" else 0.0
    metrics["max_execution_time_s"] = max((float(c["execution_time"]) for c in cases), default=0.0)
    metrics["max_memory_mib"] = max((int(c["memory_usage"]) for c in cases), default=0) // (
        1024 * 1024
    )
    if payload.get("overall_relative_score") is not None:
        metrics["relative_score"] = float(payload["overall_relative_score"])

    artifacts["score_type"] = score_type
    if payload.get("statement"):
        artifacts["statement"] = payload["statement"]
    if payload.get("example_io"):
        artifacts["example_io"] = payload["example_io"]
    verdict, stderr = _feedback(cases)
    artifacts["judge_result"] = str(payload.get("overall_judge_result", ""))
    artifacts["feedback"] = verdict
    if stderr:
        artifacts["stderr"] = stderr
    return EvaluationResult(metrics=metrics, artifacts=artifacts)


if __name__ == "__main__":  # session child: `evaluator.py --child ...`
    _child_main(sys.argv)
