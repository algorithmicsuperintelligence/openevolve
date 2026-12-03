"""Evaluator for Frontier-CS algorithmic-track problems.

Evaluates an evolved C++ solution against a Frontier-CS problem directory
(https://github.com/FrontierCS/Frontier-CS): the candidate is compiled with
g++, run on a deterministic subset of the problem's test cases under the
problem's own time limit, and scored by the problem's checker. Checkers are
testlib-style and print ``points <x>`` (partial credit is continuous in
[0, 1]); the evaluator parses that line itself and never trusts anything the
candidate prints.

Problem selection (first match wins):
  1. ``evaluator_args`` in the config / ``--evaluator-args``:
     ``{"problem_dir": "...", "num_cases": 12, "full": false}``
  2. environment: ``FCS_PROBLEM_DIR``, ``FCS_NUM_CASES``, ``FCS_FULL=1``
  3. ``FCS_ROOT`` (a Frontier-CS checkout) is only used to locate
     ``testlib.h`` for the checkers (``$FCS_ROOT/algorithmic/judge/include``);
     it is also auto-detected as the grandparent of the problem directory.

Only batch-scored problems (``chk.cc``) are supported; interactive problems
(``interactor.cc``) return an explanatory zero score.

Security note: like every in-process OpenEvolve evaluator (issue #481), this
runs candidate binaries as children of the controller user. The per-case
timeouts below bound wall time, but CPU/memory isolation should come from
outside (cgroup, container or batch job) when you run this for real.
"""

import os
import re
import shutil
import signal
import subprocess
import tempfile

try:
    import yaml
except ImportError:  # pragma: no cover - pyyaml ships with openevolve
    yaml = None

from openevolve.evaluation_result import EvaluationResult

DEFAULT_NUM_CASES = 12
COMPILE_TIMEOUT_S = 180
CASE_SLACK_S = 2.0  # wall-clock grace on top of the problem's CPU time limit


def _resolve(evaluator_kwargs):
    """Merge evaluator_args with environment defaults."""
    problem_dir = evaluator_kwargs.get("problem_dir") or os.environ.get("FCS_PROBLEM_DIR")
    if not problem_dir:
        raise RuntimeError(
            "no problem selected: pass evaluator_args {problem_dir: ...} "
            "or set FCS_PROBLEM_DIR to a Frontier-CS problem directory"
        )
    problem_dir = os.path.abspath(problem_dir)
    if not os.path.isdir(problem_dir):
        raise RuntimeError(f"problem_dir does not exist: {problem_dir}")

    num_cases = evaluator_kwargs.get("num_cases") or os.environ.get("FCS_NUM_CASES")
    if num_cases is not None:
        num_cases = int(num_cases)
    full = bool(evaluator_kwargs.get("full")) or os.environ.get("FCS_FULL") == "1"
    return problem_dir, num_cases, full


def _testlib_include_dirs(problem_dir):
    """Directories that may contain testlib.h, most specific first."""
    dirs = []
    root = os.environ.get("FCS_ROOT")
    if root:
        dirs.append(os.path.join(root, "algorithmic", "judge", "include"))
    parent = os.path.dirname(os.path.dirname(problem_dir))  # <track>/problems/<id>
    if os.path.basename(os.path.dirname(problem_dir)) == "problems":
        dirs.append(os.path.join(parent, "judge", "include"))
    dirs.append(problem_dir)
    return [d for d in dirs if os.path.isdir(d)]


def _compile(src, out, include_dirs=()):
    cmd = ["g++", "-O2", "-std=gnu++17"]
    for d in include_dirs:
        cmd += ["-I", d]
    cmd += ["-o", out, src]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=COMPILE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return False, "compilation timed out after %ds" % COMPILE_TIMEOUT_S
    return proc.returncode == 0, proc.stderr[-2000:]


def _sort_key(name):
    return (0, int(name), "") if name.isdigit() else (1, 0, name)


def _parse_limit(value, default_s):
    """Parse a Frontier-CS limit like '2s' / '256m' into seconds (float)."""
    m = re.match(r"^([0-9.]+)\s*([smh]?)$", str(value or "").strip())
    if not m:
        return default_s
    n, unit = float(m.group(1)), m.group(2)
    return n * {"": 1.0, "s": 1.0, "m": 60.0, "h": 3600.0}[unit]


def _run_case(binary, checker, in_path, ans_path, limit_s, workdir):
    """Run the candidate on one case and score it with the checker.

    Returns (points, verdict). points is None when no 'points' line was
    produced (invalid output, crash, timeout).
    """
    out_path = os.path.join(workdir, "out.txt")
    timed_out = False
    with open(in_path, "rb") as fin, open(out_path, "wb") as fout:
        proc = subprocess.Popen(
            [binary],
            stdin=fin,
            stdout=fout,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            proc.wait(timeout=limit_s + CASE_SLACK_S)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)  # issue #610: no orphans
            proc.wait()
    if timed_out:
        return None, "timeout after %.0fs" % (limit_s + CASE_SLACK_S)

    try:
        chk = subprocess.run(
            [checker, in_path, out_path, ans_path],
            capture_output=True,
            text=True,
            timeout=max(60.0, limit_s * 3),
        )
        verdict = (chk.stdout + chk.stderr).strip().splitlines()
    except subprocess.TimeoutExpired:
        return None, "checker timed out"
    m = re.search(r"points\s+([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)", chk.stdout + chk.stderr)
    if not m:
        return None, (verdict[0] if verdict else "checker produced no points line")
    return max(0.0, min(1.0, float(m.group(1)))), (verdict[0] if verdict else "")


def _select_cases(cases, n):
    """Deterministically spread n cases across the sorted list.

    Taking the first n would bias the evaluation subset toward the smallest
    inputs (case numbering correlates with size in Frontier-CS): a pilot run
    evolved heuristics that passed all 12 small training cases and then
    timed out on 10 of the 70 full cases. A spread covers the difficulty
    range.
    """
    if n >= len(cases):
        return list(cases)
    if n == 1:
        return [cases[0]]
    step = (len(cases) - 1) / (n - 1)
    picked, seen = [], set()
    for i in range(n):
        idx = round(i * step)
        if idx not in seen:
            seen.add(idx)
            picked.append(cases[idx])
    return picked


def evaluate(program_path, problem_dir=None, num_cases=None, full=False):
    """Score an evolved C++ solution against a Frontier-CS problem.

    Returns EvaluationResult with metrics: combined_score (mean points over
    the selected cases), min_points (worst case), valid (1.0 iff every case
    produced a parseable points line), num_cases_used.
    """
    explicit = {}
    if problem_dir is not None:
        explicit["problem_dir"] = problem_dir
    if num_cases is not None:
        explicit["num_cases"] = num_cases
    if full:
        explicit["full"] = True
    problem_dir, num_cases, full = _resolve(explicit)

    if yaml is None:
        raise RuntimeError("pyyaml is required to read the problem config")
    with open(os.path.join(problem_dir, "config.yaml")) as f:
        cfg = yaml.safe_load(f) or {}
    limit_s = _parse_limit(cfg.get("time"), 2.0)
    checker_name = cfg.get("checker", "chk.cc")

    cases = sorted(
        (f[:-3] for f in os.listdir(os.path.join(problem_dir, "testdata")) if f.endswith(".in")),
        key=_sort_key,
    )
    if not cases:
        raise RuntimeError(f"no test cases found in {problem_dir}/testdata")
    if not full:
        n = num_cases or DEFAULT_NUM_CASES
        cases = _select_cases(cases, n)

    metrics = {
        "combined_score": 0.0,
        "valid": 0.0,
        "min_points": 0.0,
        "num_cases_used": float(len(cases)),
    }
    artifacts = {"problem": os.path.basename(problem_dir), "cases": str(len(cases))}
    statement_path = os.path.join(problem_dir, "statement.txt")
    if os.path.exists(statement_path):
        # The statement is the main context for evolving from a weak seed;
        # it flows into later prompts as an evaluator artifact.
        with open(statement_path, errors="replace") as f:
            artifacts["statement"] = f.read()[:8000]

    if checker_name == "interactor.cc" or not os.path.exists(
        os.path.join(problem_dir, checker_name)
    ):
        if os.path.exists(os.path.join(problem_dir, "interactor.cc")):
            artifacts["error"] = (
                "interactive problems (interactor.cc) are not supported by this evaluator"
            )
            return EvaluationResult(metrics=metrics, artifacts=artifacts)
        raise RuntimeError(f"checker {checker_name!r} not found in {problem_dir}")

    with tempfile.TemporaryDirectory(prefix="fcs-") as workdir:
        ok, err = _compile(program_path, os.path.join(workdir, "candidate"))
        if not ok:
            artifacts["compile_error"] = err[-1500:]
            return EvaluationResult(metrics=metrics, artifacts=artifacts)
        ok, err = _compile(
            os.path.join(problem_dir, checker_name),
            os.path.join(workdir, "checker"),
            include_dirs=_testlib_include_dirs(problem_dir),
        )
        if not ok:
            artifacts["checker_compile_error"] = err[-1500:]
            return EvaluationResult(metrics=metrics, artifacts=artifacts)

        binary = os.path.join(workdir, "candidate")
        checker = os.path.join(workdir, "checker")
        points, verdicts = [], []
        for case in cases:
            p, verdict = _run_case(
                binary,
                checker,
                os.path.join(problem_dir, "testdata", f"{case}.in"),
                os.path.join(problem_dir, "testdata", f"{case}.ans"),
                limit_s,
                workdir,
            )
            points.append(p)
            verdicts.append(f"{case}: {verdict}")

        scored = [p for p in points if p is not None]
        metrics["combined_score"] = sum(scored) / len(points) if points else 0.0
        metrics["min_points"] = min(scored) if scored else 0.0
        metrics["valid"] = 1.0 if len(scored) == len(points) and points else 0.0
        artifacts["points"] = " ".join("-" if p is None else f"{p:.3f}" for p in points)
        artifacts["verdicts"] = "\n".join(verdicts[:20])[:2000]
    return EvaluationResult(metrics=metrics, artifacts=artifacts)
