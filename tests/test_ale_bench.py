"""
Tests for examples/ale_bench (issue #78).

The real ale_bench package needs Python >= 3.11, Docker and the HuggingFace
Hub, none of which exist in this repo's CI (Python 3.10, no docker). The
in-process session function is tested against a fake ``ale_bench`` module,
and the child-process boundary is tested with stub child commands, so the
tests cover everything the evaluator controls: metrics mapping and score
direction from judge results, worst-case feedback selection, the session
lifecycle (fresh session + close on every path), argument forwarding,
marker pass-through, the timeout that kills the child process group, and
judge/session failures scoring zero without killing the run.
"""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXAMPLE_DIR = os.path.join(REPO_ROOT, "examples", "ale_bench")
EVALUATOR_PATH = os.path.join(EXAMPLE_DIR, "evaluator.py")
SEED_PATH = os.path.join(EXAMPLE_DIR, "initial_program.cpp")

AC = "ACCEPTED"
WA = "WRONG_ANSWER"
CE = "COMPILATION_ERROR"


class FakeMetadata:
    def __init__(self, score_type="maximize"):
        self.score_type = score_type


class FakeProblem:
    def __init__(self, score_type="maximize"):
        self.metadata = FakeMetadata(score_type)
        self.statement = "# Task\nPlace the pieces."
        self.example_input = "3\n1 2 3\n"
        self.example_output = "1 2 3\n"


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
    def __init__(self, result, score_type="maximize"):
        self.result = result
        self.problem = FakeProblem(score_type)
        self.saved_to = None
        self.last_code = None
        self.closed = False
        self.fail_eval = False

    def public_eval(self, code, code_language):
        self.last_code = code
        if self.fail_eval:
            raise RuntimeError("judge exploded")
        return self.result

    def save(self, filepath):
        self.saved_to = filepath

    def close(self):
        self.closed = True


class FakeAleBench:
    """Records start calls and keeps the last session for inspection."""

    def __init__(self):
        self.start_calls = []
        self.results = []
        self.last_session = None
        self.fail = False
        self.fail_eval = False
        self.score_type = "maximize"

    def start(self, problem_id, num_workers):
        if self.fail:
            raise RuntimeError("docker daemon not reachable")
        self.start_calls.append((problem_id, num_workers))
        result = self.results.pop(0) if self.results else FakeResult([])
        session = FakeSession(result, self.score_type)
        session.fail_eval = self.fail_eval
        self.last_session = session
        return session


class ALEBenchExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fake = FakeAleBench()
        cls._prev = sys.modules.get("ale_bench")
        sys.modules["ale_bench"] = cls.fake  # type: ignore[assignment]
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

    def setUp(self):
        # every test gets the default child command unless it overrides it
        self.evaluator._CHILD_COMMAND = None

    def tearDown(self):
        self.evaluator._CHILD_COMMAND = None

    def stub_child(self, payload):
        """Point _CHILD_COMMAND at a script that writes a fixed payload to
        the last argv element (the evaluator's temp json path)."""
        script = "import json,sys\n" "json.dump(%r, open(sys.argv[-1], 'w'))\n" % (payload,)
        self.evaluator._CHILD_COMMAND = [sys.executable, "-c", script]

    def session_eval(self, result=None, score_type="maximize", **kwargs):
        """Call _session_eval in-process (fake ale_bench) with fresh args."""
        self.fake.score_type = score_type
        self.fake.results = [result] if result is not None else []
        return self.evaluator._session_eval(
            SEED_PATH, kwargs.get("problem_id", "t"), kwargs.get("num_workers", 4)
        )

    # ---- in-process session function (fake ale_bench) ----

    def test_session_eval_payload_and_close(self):
        payload = self.session_eval(
            FakeResult([FakeCase(absolute_score=100), FakeCase(absolute_score=150)])
        )
        self.assertEqual(payload["overall_absolute_score"], 250.0)
        self.assertEqual(payload["score_type"], "maximize")
        self.assertIn("# Task", payload["statement"])
        self.assertIn("input:", payload["example_io"])
        self.assertIn("1 2 3", payload["example_io"])
        self.assertTrue(self.fake.last_session.closed)

    def test_session_eval_minimize_score_type(self):
        payload = self.session_eval(FakeResult([FakeCase(absolute_score=7)]), score_type="minimize")
        self.assertEqual(payload["score_type"], "minimize")
        self.assertEqual(payload["overall_absolute_score"], 7.0)

    def test_close_called_when_eval_raises(self):
        self.fake.fail_eval = True
        try:
            with self.assertRaises(RuntimeError):
                self.evaluator._session_eval(SEED_PATH, "t", 4)
        finally:
            self.fake.fail_eval = False
        self.assertTrue(self.fake.last_session.closed)

    def test_problem_and_workers_forwarded(self):
        self.session_eval(FakeResult([FakeCase(absolute_score=3)]), num_workers=9)
        self.assertEqual(self.fake.start_calls[-1][1], 9)

    def test_program_text_passed_through_with_markers(self):
        self.session_eval(FakeResult([FakeCase(absolute_score=1)]))
        code = self.fake.last_session.last_code
        assert code is not None
        # // markers are C++ comments; the code is submitted to the judge as-is
        self.assertIn("// EVOLVE-BLOCK-START", code)
        self.assertIn("int main()", code)

    # ---- child boundary ----

    def test_default_child_command_runs_this_file(self):
        # with no stub, the session child is this interpreter running the
        # evaluator file itself with --child
        self.assertIsNone(self.evaluator._CHILD_COMMAND)
        ev_file = self.evaluator.__file__
        assert ev_file is not None
        self.assertEqual(self.evaluator._child_cmd(), [sys.executable, os.path.abspath(ev_file)])

    def test_child_entrypoint_writes_payload(self):
        # run the REAL child entrypoint (no stub). CI has no ale_bench, so a
        # minimal fake package is put on the child's PYTHONPATH; the fake
        # raises on start(), which the child must report as a JSON payload -
        # this is the argv contract the parent depends on (a mismatch here
        # would leave the payload file empty and surface as "child exited 0").
        import tempfile as _tf

        fake_dir = _tf.mkdtemp(prefix="ale-fake-")
        with open(os.path.join(fake_dir, "ale_bench.py"), "w") as f:
            f.write(
                "def start(problem_id, num_workers):\n"
                "    raise RuntimeError('no such problem: %s' % problem_id)\n"
            )
        with _tf.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            out = tf.name
        try:
            env = dict(os.environ, PYTHONPATH=fake_dir)
            proc = subprocess.run(
                [
                    sys.executable,
                    EVALUATOR_PATH,
                    "--child",
                    SEED_PATH,
                    "zzz-nonexistent-problem",
                    "4",
                    out,
                ],
                capture_output=True,
                timeout=120,
                env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            with open(out) as f:
                payload = json.load(f)
            self.assertIn("child_error", payload)
            self.assertIn("no such problem", payload["child_error"])
        finally:
            os.unlink(out)

    def test_timeout_graceful_cleanup_runs(self):
        # SIGTERM before SIGKILL: a child that handles SIGTERM gets to run
        # its cleanup (here: remove its marker file) before the deadline
        # error surfaces - the real child unwinds through session.close().
        import tempfile as _tf

        marker = os.path.join(_tf.mkdtemp(prefix="ale-term-"), "session.txt")
        open(marker, "w").close()
        script = (
            "import os,signal,time\n"
            "def cleanup(signum, frame):\n"
            "    os.remove(%r)\n"
            "    raise SystemExit(0)\n"
            "signal.signal(signal.SIGTERM, cleanup)\n"
            "time.sleep(30)\n" % (marker,)
        )
        self.evaluator._CHILD_COMMAND = [sys.executable, "-c", script]
        orig_timeout = self.evaluator.SESSION_HARD_TIMEOUT
        orig_grace = self.evaluator.TERM_GRACE_S
        self.evaluator.SESSION_HARD_TIMEOUT = 1.0
        self.evaluator.TERM_GRACE_S = 10.0
        try:
            r = self.evaluator.evaluate(SEED_PATH, problem_id="term")
        finally:
            self.evaluator.SESSION_HARD_TIMEOUT = orig_timeout
            self.evaluator.TERM_GRACE_S = orig_grace
        self.assertIn("exceeded", r.artifacts["error"])
        self.assertFalse(os.path.exists(marker), "child cleanup did not run on SIGTERM")

    def test_timeout_kills_the_child_process(self):
        # a child that IGNORES SIGTERM must still be killed hard, and the
        # parent must remove the evaluation's scratch directory even though
        # no child finally ran: the stub writes its pid, drops a scratch
        # file inside its TMPDIR (the parent-owned eval dir), reports that
        # dir, and sleeps past the grace period; the evaluator SIGKILLs and
        # the scratch dir is gone.
        import tempfile as _tf

        pid_path = os.path.join(_tf.mkdtemp(prefix="ale-pid-"), "pid")
        tmpdir_report = pid_path + ".tmpdir"
        script = (
            "import os,signal,time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "open(%r,'w').write(str(os.getpid()))\n"
            "scratch = os.path.join(os.environ['TMPDIR'], 'tool-dir')\n"
            "os.mkdir(scratch)\n"
            "open(os.path.join(scratch, 'tools'), 'w').close()\n"
            "open(%r,'w').write(os.environ['TMPDIR'])\n"
            "time.sleep(60)\n" % (pid_path, tmpdir_report)
        )
        self.evaluator._CHILD_COMMAND = [sys.executable, "-c", script]
        orig_timeout = self.evaluator.SESSION_HARD_TIMEOUT
        orig_grace = self.evaluator.TERM_GRACE_S
        self.evaluator.SESSION_HARD_TIMEOUT = 1.0
        self.evaluator.TERM_GRACE_S = 1.0
        try:
            r = self.evaluator.evaluate(SEED_PATH, problem_id="wedge")
        finally:
            self.evaluator.SESSION_HARD_TIMEOUT = orig_timeout
            self.evaluator.TERM_GRACE_S = orig_grace
        self.assertEqual(r.metrics["combined_score"], 0.0)
        self.assertIn("exceeded", r.artifacts["error"])
        with open(pid_path) as f:
            pid = int(f.read().strip())
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)  # the child is dead, not lingering
        with open(tmpdir_report) as f:
            scratch_dir = f.read().strip()
        self.assertFalse(
            os.path.exists(scratch_dir), "parent did not clean the evaluation scratch dir"
        )

    def test_child_crash_surfaces_as_error(self):
        script = "import sys\nsys.stderr.write('docker daemon not reachable\\n')\nsys.exit(1)\n"
        self.evaluator._CHILD_COMMAND = [sys.executable, "-c", script]
        r = self.evaluator.evaluate(SEED_PATH, problem_id="crash")
        self.assertEqual(r.metrics["combined_score"], 0.0)
        self.assertEqual(r.metrics["valid"], 0.0)
        self.assertIn("docker daemon not reachable", r.artifacts["error"])

    # ---- metrics mapping (stubbed child payloads) ----

    def test_accepted_maximize_scores_raw_sum(self):
        self.stub_child(
            {
                "overall_judge_result": AC,
                "overall_absolute_score": 250.0,
                "overall_relative_score": None,
                "score_type": "maximize",
                "cases": [
                    {
                        "judge_result": AC,
                        "absolute_score": 100,
                        "message": "",
                        "error_str": "",
                        "execution_time": 0.5,
                        "memory_usage": 512 * 1024 * 1024,
                    },
                    {
                        "judge_result": AC,
                        "absolute_score": 150,
                        "message": "",
                        "error_str": "",
                        "execution_time": 0.2,
                        "memory_usage": 256 * 1024 * 1024,
                    },
                ],
            }
        )
        r = self.evaluator.evaluate(SEED_PATH, problem_id="max1")
        self.assertEqual(r.metrics["combined_score"], 250.0)
        self.assertEqual(r.metrics["absolute_score"], 250.0)
        self.assertEqual(r.metrics["valid"], 1.0)
        self.assertEqual(r.metrics["max_execution_time_s"], 0.5)
        self.assertEqual(r.metrics["max_memory_mib"], 512)
        self.assertEqual(r.artifacts["judge_result"], AC)
        self.assertEqual(r.artifacts["score_type"], "maximize")

    def _minimize_payload(self, overall, raw, relative, cases):
        return {
            "overall_judge_result": overall,
            "overall_absolute_score": raw,
            "overall_relative_score": relative,
            "score_type": "minimize",
            "cases": cases,
        }

    @staticmethod
    def _case(result=AC, score=100.0):
        return {
            "judge_result": result,
            "absolute_score": score,
            "message": "",
            "error_str": "",
            "execution_time": 0.0,
            "memory_usage": 0,
        }

    def test_minimize_fitness_is_the_judge_relative_score(self):
        # minimize fitness is the judge's overall relative score (its own
        # ranking); higher relative ranks higher, and integer relative
        # scores keep exact resolution at any realistic magnitude.
        def fit(relative):
            self.stub_child(self._minimize_payload(AC, 1000.0 - relative, relative, [self._case()]))
            return self.evaluator.evaluate(SEED_PATH, problem_id="min1").metrics["combined_score"]

        self.assertGreater(fit(500), fit(400))
        self.assertEqual(fit(2_000_000_001) - fit(2_000_000_000), 1.0)

        # only accepted cases earn relative points: an all-accepted
        # submission outranks one with a failed case even when the failed
        # submission's raw summed cost is LOWER (the sum would invert this).
        all_accepted = self._minimize_payload(
            AC, 200.0, 480, [self._case(AC, 100), self._case(AC, 100)]
        )
        one_failed = self._minimize_payload(
            WA, 100.0, 250, [self._case(AC, 100), self._case(WA, 0)]
        )
        self.stub_child(all_accepted)
        a = self.evaluator.evaluate(SEED_PATH, problem_id="min2").metrics["combined_score"]
        self.stub_child(one_failed)
        b = self.evaluator.evaluate(SEED_PATH, problem_id="min2").metrics["combined_score"]
        self.assertGreater(a, b)
        self.assertGreater(b, 0.0)

    def test_minimize_fallback_ranks_count_then_public_cost(self):
        # public evaluations carry no relative scores, so fitness ranks
        # accepted-case count first, then lower total accepted cost.
        def fit(cases, overall):
            self.stub_child(self._minimize_payload(overall, 0.0, None, cases))
            return self.evaluator.evaluate(SEED_PATH, problem_id="min3").metrics["combined_score"]

        two_accepted = [self._case(AC, 5), self._case(AC, 7)]
        one_failed = [self._case(AC, 5), self._case(WA, 0)]
        # count first: two accepted at (clamped) max cost still outrank one
        # accepted at zero cost
        self.assertGreater(
            fit([self._case(AC, 9.9e14), self._case(AC, 9.9e14)], AC),
            fit([self._case(AC, 0)], AC),
        )
        self.assertGreater(fit(two_accepted, AC), fit(one_failed, WA))
        # within a count, lower total cost wins
        self.assertGreater(
            fit([self._case(AC, 10), self._case(AC, 10)], AC),
            fit([self._case(AC, 1), self._case(AC, 100)], AC),
        )
        # all failed: zero
        self.assertEqual(fit([self._case(WA, 0)], WA), 0.0)

        # two 50-case fully accepted public payloads at the EXACT totals
        # measured in the pilot run must NOT tie: the seed's
        # 16078000000000 tied with a genuinely better 11512918776929
        # candidate under the 1e13 bound (both clamped to 49.0000000000001).
        seed_total = 16078000000000.0
        better_total = 11512918776929.0
        per = seed_total / 50
        seed_cases = [self._case(AC, per)] * 50
        better_cases = [self._case(AC, better_total / 50)] * 50
        cheaper = fit(better_cases, AC)
        pricier = fit(seed_cases, AC)
        self.assertGreater(cheaper, pricier)
        self.assertAlmostEqual(cheaper - pricier, (seed_total - better_total) / 1e15, delta=1e-14)
        # count priority survives the clamp: 50 accepted at clamped cost
        # still outranks 49 accepted at zero cost (both round to 49.0
        # without the nextafter floor).
        self.assertGreater(
            fit([self._case(AC, 2e15)] * 50, AC),
            fit([self._case(AC, 0)] * 49 + [self._case(WA, 0)], AC),
        )
        # totals above the bound clamp (degenerate, documented)
        self.assertEqual(
            fit([self._case(AC, 2e15)], AC),
            fit([self._case(AC, 5e15)], AC),
        )

    def test_remove_eval_containers_targets_only_this_eval(self):
        # the parent's container cleanup must remove exactly the containers
        # whose mounts live under the evaluation's scratch dir and leave
        # unrelated ones alone; a missing docker binary must not raise.
        import types

        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            if cmd[:3] == ["docker", "ps", "-aq"]:
                return types.SimpleNamespace(returncode=0, stdout="aaa\nbbb\nccc\n", stderr="")
            if cmd[:2] == ["docker", "inspect"]:
                return types.SimpleNamespace(
                    returncode=0,
                    stdout=(
                        # owned: mounted under the eval scratch dir
                        '[{"Source": "/tmp/ale-eval-x/tools", "Destination": "/work"}]\n'
                        # sibling prefix: NOT under the scratch dir
                        '[{"Source": "/tmp/ale-eval-x-backup/tools", '
                        '"Destination": "/work"}]\n'
                        # unrelated
                        '[{"Source": "/srv/unrelated", "Destination": "/data"}]\n'
                    ),
                    stderr="",
                )
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        self.evaluator._remove_eval_containers("/tmp/ale-eval-x", run=fake_run)
        removed = [c for c in calls if c[:3] == ["docker", "rm", "-f"]]
        self.assertEqual(removed, [["docker", "rm", "-f", "aaa"]])
        self.assertNotIn(["docker", "rm", "-f", "bbb"], removed)

        def no_docker(cmd, **kwargs):
            raise FileNotFoundError("docker")

        self.evaluator._remove_eval_containers("/tmp/ale-eval-x", run=no_docker)  # no raise

    def test_internal_error_scores_zero_despite_accepted_case(self):
        # the judge reports zero overall for INTERNAL_ERROR / COMPILE errors
        # even when some cases were accepted; the evaluator must not let a
        # partially accepted case earn fitness.
        self.stub_child(
            {
                "overall_judge_result": "INTERNAL_ERROR",
                "overall_absolute_score": 0.0,
                "overall_relative_score": None,
                "score_type": "minimize",
                "cases": [
                    {
                        "judge_result": AC,
                        "absolute_score": 1,
                        "message": "",
                        "error_str": "",
                        "execution_time": 0.0,
                        "memory_usage": 0,
                    },
                    {
                        "judge_result": "INTERNAL_ERROR",
                        "absolute_score": 0,
                        "message": "judge crashed",
                        "error_str": "",
                        "execution_time": 0.0,
                        "memory_usage": 0,
                    },
                ],
            }
        )
        r = self.evaluator.evaluate(SEED_PATH, problem_id="ie1")
        self.assertEqual(r.metrics["combined_score"], 0.0)
        self.assertEqual(r.metrics["valid"], 0.0)

    def test_compilation_error_scores_zero_with_feedback(self):
        self.stub_child(
            {
                "overall_judge_result": CE,
                "overall_absolute_score": 0.0,
                "overall_relative_score": None,
                "score_type": "maximize",
                "cases": [
                    {
                        "judge_result": CE,
                        "absolute_score": 0,
                        "message": "g++: error",
                        "error_str": "",
                        "execution_time": 0.0,
                        "memory_usage": 0,
                    }
                ],
            }
        )
        r = self.evaluator.evaluate(SEED_PATH, problem_id="ce1")
        self.assertEqual(r.metrics["combined_score"], 0.0)
        self.assertEqual(r.metrics["valid"], 0.0)
        self.assertIn("g++: error", r.artifacts["feedback"])

    def test_first_failed_case_selected_for_feedback(self):
        # feedback picks the first non-ACCEPTED case, else the first case
        self.stub_child(
            {
                "overall_judge_result": WA,
                "overall_absolute_score": 100.0,
                "overall_relative_score": None,
                "score_type": "maximize",
                "cases": [
                    {
                        "judge_result": AC,
                        "absolute_score": 100,
                        "message": "ok",
                        "error_str": "",
                        "execution_time": 0.1,
                        "memory_usage": 0,
                    },
                    {
                        "judge_result": WA,
                        "absolute_score": 0,
                        "message": "wrong answer on case 2",
                        "error_str": "Assertion failed at line 10",
                        "execution_time": 0.1,
                        "memory_usage": 0,
                    },
                ],
            }
        )
        r = self.evaluator.evaluate(SEED_PATH, problem_id="fb1")
        self.assertIn("wrong answer on case 2", r.artifacts["feedback"])
        self.assertIn("Assertion failed", r.artifacts["stderr"])

    def test_statement_flows_into_artifacts(self):
        self.stub_child(
            {
                "overall_judge_result": AC,
                "overall_absolute_score": 10.0,
                "overall_relative_score": None,
                "score_type": "maximize",
                "statement": "# Task\nPlace the pieces.",
                "example_io": "input:\n3\n1 2 3\n",
                "cases": [],
            }
        )
        r = self.evaluator.evaluate(SEED_PATH, problem_id="st1")
        self.assertIn("# Task", r.artifacts["statement"])
        self.assertIn("1 2 3", r.artifacts["example_io"])


if __name__ == "__main__":
    unittest.main()
