"""
Tests for examples/ale_bench (issue #78).

The real ale_bench package needs Python >= 3.11, Docker and the HuggingFace
Hub, none of which exist in this repo's CI (Python 3.10, no docker). These
tests therefore inject a fake ``ale_bench`` module before importing the
evaluator and verify everything the evaluator controls: metrics mapping from
judge results, worst-case feedback selection, session reuse via restart,
argument resolution, marker pass-through, and that judge/session failures
score zero without killing the run.
"""

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXAMPLE_DIR = os.path.join(REPO_ROOT, "examples", "ale_bench")
EVALUATOR_PATH = os.path.join(EXAMPLE_DIR, "evaluator.py")
SEED_PATH = os.path.join(EXAMPLE_DIR, "initial_program.cpp")

AC = "ACCEPTED"
WA = "WRONG_ANSWER"
CE = "COMPILATION_ERROR"


class FakeCase:
    def __init__(
        self,
        judge_result=AC,
        absolute_score=100,
        error_str="",
        message="",
        execution_time=0.5,
        memory_usage=512 * 1024 * 1024,
    ):
        self.judge_result = judge_result
        self.absolute_score = absolute_score
        self.error_str = error_str
        self.message = message
        self.execution_time = execution_time
        self.memory_usage = memory_usage


class FakeResult:
    def __init__(self, cases, overall=AC):
        self.case_results = cases
        self.overall_judge_result = overall
        self.overall_absolute_score = sum(c.absolute_score for c in cases) if cases else 0
        self.overall_relative_score = None


class FakeSession:
    def __init__(self, result):
        self.result = result
        self.saved_to = None
        self.last_code = None

    def public_eval(self, code, code_language):
        self.last_code = code
        return self.result

    def save(self, filepath):
        self.saved_to = filepath


class FakeAleBench:
    """Records start/restart calls and keeps the last session for inspection."""

    def __init__(self):
        self.start_calls = []
        self.restart_calls = []
        self.results = []
        self.last_session = None
        self.fail = False

    def _session(self):
        result = self.results.pop(0) if self.results else FakeResult([])
        session = FakeSession(result)
        self.last_session = session
        return session

    def start(self, problem_id, num_workers):
        if self.fail:
            raise RuntimeError("docker daemon not reachable")
        self.start_calls.append((problem_id, num_workers))
        return self._session()

    def restart(self, session_saved_file, num_workers):
        if self.fail:
            raise RuntimeError("docker daemon not reachable")
        self.restart_calls.append((session_saved_file, num_workers))
        return self._session()


class ALEBenchExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fake = FakeAleBench()
        cls._prev = sys.modules.get("ale_bench")
        sys.modules["ale_bench"] = cls.fake  # type: ignore[assignment]
        # a private session dir so tests never touch a real session
        cls.session_dir = tempfile.mkdtemp(prefix="ale-test-")
        os.environ["ALE_SESSION_DIR"] = cls.session_dir
        spec = importlib.util.spec_from_file_location("ale_evaluator", EVALUATOR_PATH)
        assert spec is not None and spec.loader is not None
        cls.evaluator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.evaluator)

    @classmethod
    def tearDownClass(cls):
        if cls._prev is not None:
            sys.modules["ale_bench"] = cls._prev
        else:
            sys.modules.pop("ale_bench", None)
        os.environ.pop("ALE_SESSION_DIR", None)

    def evaluate(self, result=None, **kwargs):
        """Evaluate with a fresh unique problem id (no cross-test session files)."""
        self.fake.results = [result] if result is not None else []
        kwargs.setdefault("problem_id", f"t{self.id().rsplit('.', 1)[-1]}")
        return self.evaluator.evaluate(SEED_PATH, **kwargs)

    def test_wedged_session_hits_hard_timeout(self):
        # a hung session must surface as error metrics within the evaluator's
        # own deadline (below the framework's timeout) so the worker keeps
        # evaluating; the framework timeout cannot stop the running call
        # (upstream issue #610), but a fresh thread per evaluation bounds it
        import time

        orig_timeout = self.evaluator.SESSION_HARD_TIMEOUT
        orig_eval = FakeSession.public_eval

        def slow_eval(self, code, code_language):
            time.sleep(2)
            return orig_eval(self, code, code_language)

        FakeSession.public_eval = slow_eval
        self.evaluator.SESSION_HARD_TIMEOUT = 0.2
        try:
            r = self.evaluate(FakeResult([FakeCase()]))
        finally:
            self.evaluator.SESSION_HARD_TIMEOUT = orig_timeout
            FakeSession.public_eval = orig_eval
        self.assertEqual(r.metrics["combined_score"], 0.0)
        self.assertEqual(r.metrics["valid"], 0.0)
        self.assertIn("exceeded", r.artifacts["error"])

    def test_accepted_solution_scores_sum(self):
        result = FakeResult([FakeCase(absolute_score=100), FakeCase(absolute_score=150)])
        r = self.evaluate(result)
        self.assertEqual(r.metrics["combined_score"], 250.0)
        self.assertEqual(r.metrics["valid"], 1.0)
        self.assertEqual(r.metrics["max_execution_time_s"], 0.5)
        self.assertEqual(r.metrics["max_memory_mib"], 512)
        self.assertEqual(r.artifacts["judge_result"], AC)

    def test_compilation_error_scores_zero(self):
        result = FakeResult(
            [FakeCase(judge_result=CE, absolute_score=0, message="g++: error")], overall=CE
        )
        r = self.evaluate(result)
        self.assertEqual(r.metrics["combined_score"], 0.0)
        self.assertEqual(r.metrics["valid"], 0.0)
        self.assertIn("g++: error", r.artifacts["feedback"])

    def test_worst_case_feedback_selected(self):
        result = FakeResult(
            [
                FakeCase(absolute_score=100),
                FakeCase(
                    judge_result=WA,
                    absolute_score=0,
                    message="wrong answer on case 2",
                    error_str="Assertion failed at line 10",
                ),
            ]
        )
        r = self.evaluate(result)
        self.assertIn("wrong answer on case 2", r.artifacts["feedback"])
        self.assertIn("Assertion failed", r.artifacts["stderr"])

    def test_session_failure_scores_zero_without_raising(self):
        self.fake.fail = True
        try:
            r = self.evaluate(FakeResult([FakeCase()]))
        finally:
            self.fake.fail = False
        self.assertEqual(r.metrics["combined_score"], 0.0)
        self.assertIn("RuntimeError", r.artifacts["error"])

    def test_session_reused_via_restart(self):
        problem = "reuse-me"
        session_path = Path(self.session_dir) / problem / "session.json"
        session_path.parent.mkdir(parents=True, exist_ok=True)
        session_path.write_text("{}")
        r = self.evaluate(FakeResult([FakeCase(absolute_score=7)]), problem_id=problem)
        self.assertEqual(r.metrics["combined_score"], 7.0)
        self.assertEqual(len(self.fake.restart_calls), 1)
        # no fresh start() for this problem (other tests' calls are fine)
        self.assertFalse(any(p == problem for p, _ in self.fake.start_calls))
        self.assertIn(problem, self.fake.restart_calls[0][0])
        self.assertEqual(self.fake.restart_calls[0][1], 4)  # default workers
        assert self.fake.last_session is not None
        self.assertIsNotNone(self.fake.last_session.saved_to)

    def test_problem_and_workers_forwarded(self):
        r = self.evaluate(FakeResult([FakeCase(absolute_score=3)]), num_workers=9)
        self.assertEqual(r.metrics["combined_score"], 3.0)
        self.assertEqual(self.fake.start_calls[-1][1], 9)

    def test_problem_context_from_cached_zip(self):
        import zipfile as zf

        cache = tempfile.mkdtemp(prefix="ale-cache-")
        snap = os.path.join(cache, "datasets--SakanaAI--ALE-Bench", "snapshots", "abc123")
        os.makedirs(snap)
        # the real dataset zips store entries with a double slash
        with zf.ZipFile(os.path.join(snap, "tprob.zip"), "w") as z:
            z.writestr("tprob//statement_en.md", "# Task\nPlace the pieces.")
            z.writestr("tprob//example_input.txt", "3\n1 2 3\n")
            z.writestr("tprob//example_output.txt", "1 2 3\n")
        os.environ["ALE_CACHE_DIR"] = cache
        self.evaluator._STATEMENT_CACHE.clear()
        try:
            ctx = self.evaluator._problem_context("tprob")
            self.assertIn("# Task", ctx["statement"])
            self.assertIn("input:", ctx["example_io"])
            self.assertIn("1 2 3", ctx["example_io"])
            # unknown problem: empty context, no exception
            self.assertEqual(self.evaluator._problem_context("nope"), {})
        finally:
            os.environ.pop("ALE_CACHE_DIR", None)
            self.evaluator._STATEMENT_CACHE.clear()

    def test_program_text_passed_through_with_markers(self):
        self.evaluate(FakeResult([FakeCase(absolute_score=1)]))
        assert self.fake.last_session is not None
        code = self.fake.last_session.last_code
        assert code is not None
        # // markers are C++ comments; the code is submitted to the judge as-is
        self.assertIn("// EVOLVE-BLOCK-START", code)
        self.assertIn("int main()", code)


if __name__ == "__main__":
    unittest.main()
