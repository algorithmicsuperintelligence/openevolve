"""
Tests for evaluator.isolation: process
"""

import asyncio
import gc
import io
import math
import os
import pickle
import random
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import psutil

os.environ.setdefault("OPENAI_API_KEY", "test")

from openevolve.config import Config, EvaluatorConfig, LLMModelConfig, PromptConfig
from openevolve.controller import OpenEvolve
from openevolve.evaluation_process import _PlainUnpickler, _tree
from openevolve.evaluator import Evaluator
from openevolve.prompt.sampler import PromptSampler

# Runs the program, which may change the result
EVALUATOR = """
import asyncio, os, random, signal, subprocess, sys, threading, time
from pathlib import Path

import numpy as np

from openevolve.evaluation_result import EvaluationResult

KEPT = []


class Unknown:
    def __str__(self):
        return "an unknown object"


def child(pid_file, code="time.sleep(60)", **options):
    code = "import os, signal, sys, time; " + code
    process = subprocess.Popen([sys.executable, "-c", code], **options)
    with open(pid_file, "a") as file:
        file.write(f"{process.pid} ")


def evaluate(program_path):
    names = {**globals(), "result": {"combined_score": 1.0, "pid": os.getpid()}}
    exec(Path(program_path).read_text(), names)
    return names["result"]
"""

STAGES = """
def evaluate_stage1(program_path):
    return evaluate(program_path) if "stage 1" in Path(program_path).read_text() else {"a": 1.0}


def evaluate_stage2(program_path, bonus=0.0):
    return {**evaluate(program_path), "bonus": bonus}
"""

GOOD = "result['combined_score'] = 0.5"
HOLDS_THE_GIL = "sum(range(10**13))"
IGNORES_SIGTERM = "signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
FAILED = {"error": 0.0}
TIMED_OUT = {"error": 0.0, "timeout": True}


WINDOWS = sys.platform == "win32"
ABORTED = "exit code" if WINDOWS else "SIGABRT"
needs_posix = unittest.skipIf(WINDOWS, "Windows has no fork, no process groups and no SIGTERM")


def is_gone(pid, seconds=5.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not psutil.pid_exists(pid):
            return True
        time.sleep(0.02)
    return False


class ProcessTestCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.pids = self.directory / "pids"

    def write_evaluator(self, source=EVALUATOR):
        path = self.directory / "evaluator.py"
        path.write_text(source, encoding="utf-8")
        return str(path)

    def evaluator(self, source=EVALUATOR, **options):
        defaults = dict(isolation="process", timeout=20, max_retries=0, cascade_evaluation=False)
        evaluator = Evaluator(
            EvaluatorConfig(**{**defaults, **options}), self.write_evaluator(source)
        )
        self.addCleanup(evaluator.close)
        return evaluator

    def evaluate(self, evaluator, program):
        metrics = asyncio.run(evaluator.evaluate_program(program, "program"))
        return metrics, evaluator.get_pending_artifacts("program") or {}

    def start_child(self, code="time.sleep(60)", own_session=True):
        """Program text that starts a child process and notes its pid"""
        return f"child({str(self.pids)!r}, {code!r}, start_new_session={own_session})\n"

    def start_tidy_child(self, own_session):
        """The same for a child that removes a file on SIGTERM"""
        scratch = str(self.directory / "scratch")
        code = (
            f"clean = lambda *_: (time.sleep(0.3), os.unlink({scratch!r}), sys.exit()); "
            f"signal.signal(signal.SIGTERM, clean); open({scratch!r}, 'w'); time.sleep(60)"
        )
        return self.start_child(code, own_session)

    def child_pids(self):
        return [int(pid) for pid in self.pids.read_text().split()] if self.pids.exists() else []


class TestResults(ProcessTestCase):
    def test_programs_share_one_process(self):
        evaluator = self.evaluator(isolation=EvaluatorConfig().isolation)
        self.assertEqual(self.evaluate(evaluator, GOOD)[0]["pid"], os.getpid())
        evaluator = self.evaluator()
        first, second = (self.evaluate(evaluator, program)[0] for program in (GOOD, "pass"))
        self.assertEqual((first["combined_score"], second["combined_score"]), (0.5, 1.0))
        self.assertNotEqual(first["pid"], os.getpid())
        self.assertEqual(first["pid"], second["pid"])

    def test_values_arrive_as_without_isolation(self):
        program = """
class Text(str): pass
class Count(int): pass
result = EvaluationResult(
    {"a": np.float32(1.5), "b": np.arange(3), 3: 1, "nan": float("nan"), "none": None,
     "cases": {np.int64(0): (1.0, np.bool_(True))}, "text": np.str_("x"), "count": Count(2),
     "random": [random.random(), np.random.random()]},
    {"raw": b"\\x00\\xff", "text": "\\ud800\\u00e9", 1: {2}, "own": Text("x")})
"""
        results = []
        for isolation in ("none", "process"):
            random.seed(1)  # as the controller does with config.random_seed
            np.random.seed(1)
            metrics, artifacts = self.evaluate(self.evaluator(isolation=isolation), program)
            self.assertTrue(math.isnan(metrics.pop("nan")))
            results.append((metrics, artifacts))
        self.assertEqual(results[0], results[1])
        self.assertIs(metrics["cases"][0][1], True)

    def test_unknown_types(self):
        evaluator = self.evaluator(max_retries=1)
        for value, reason in {
            "Unknown()": "type Unknown",
            "[b'x']": "type bytes",
            "{1}": "type set",
            "{(1, 2): 3}": "not tuple",
        }.items():
            with self.subTest(value):
                metrics, artifacts = self.evaluate(evaluator, f"result['odd'] = {value}")
                self.assertEqual((metrics, artifacts["attempt"]), (FAILED, 1))
                self.assertIn(reason, artifacts["stderr"])
        program = "result = EvaluationResult(result, {'odd': Unknown()})"
        self.assertEqual(self.evaluate(evaluator, program)[1], {"odd": "an unknown object"})
        self.assertEqual(self.evaluate(evaluator, "result = None")[0], FAILED)

    def test_replies_are_read_as_plain_data_only(self):
        with self.assertRaises(pickle.UnpicklingError):
            _PlainUnpickler(io.BytesIO(pickle.dumps(Path))).load()

    def test_output_streams_may_be_replaced(self):
        evaluator = self.evaluator("import io, sys\nsys.stderr = io.StringIO()\n" + EVALUATOR)
        for program in (GOOD, GOOD + "\nsys.stdout = None"):
            self.assertEqual(self.evaluate(evaluator, program)[0]["combined_score"], 0.5)


class TestFailures(ProcessTestCase):
    def test_exceptions_are_retried_and_the_process_stays(self):
        evaluator = self.evaluator(max_retries=1)
        pid = self.evaluate(evaluator, GOOD)[0]["pid"]
        for program, reason in {
            "raise ValueError('bad value')": "bad value",
            "sys.exit(3)": "SystemExit(3)",
            "raise KeyboardInterrupt": "KeyboardInterrupt",
        }.items():
            # Without the pause before a retry
            with self.subTest(program), patch("asyncio.sleep", AsyncMock()):
                metrics, artifacts = self.evaluate(evaluator, program)
                self.assertEqual(metrics, FAILED)
                self.assertIn(reason, artifacts["stderr"])
                self.assertIn("in evaluate\n", artifacts["traceback"])
                self.assertEqual(artifacts["attempt"], 2)
                self.assertNotIn("error_type", artifacts)
        self.assertEqual(self.evaluate(evaluator, GOOD)[0]["pid"], pid)

    def test_a_crash_fails_only_its_program(self):
        evaluator = self.evaluator(max_retries=1)
        programs = {"os.abort()": ABORTED, "os._exit(0)": "exit code 0"}
        if not WINDOWS:
            programs["os.fork() or time.sleep(30)\nos.abort()"] = ABORTED
        for program, reason in programs.items():
            with self.subTest(program):
                metrics, artifacts = self.evaluate(evaluator, program)
                self.assertEqual(metrics, FAILED)
                self.assertIn(reason, artifacts["stderr"])
                self.assertEqual((artifacts["error_type"], artifacts["attempt"]), ("crash", 1))
                self.assertEqual(self.evaluate(evaluator, GOOD)[0]["combined_score"], 0.5)

    def test_timeout_ends_the_process(self):
        evaluator = self.evaluator(timeout=1)
        for program in ("time.sleep(60)", HOLDS_THE_GIL):
            with self.subTest(program):
                pid = self.evaluate(evaluator, GOOD)[0]["pid"]
                start = time.monotonic()
                metrics, artifacts = self.evaluate(evaluator, program)
                self.assertLess(time.monotonic() - start, 5)
                self.assertEqual(metrics, TIMED_OUT)
                self.assertEqual(artifacts["error_type"], "timeout")
                self.assertTrue(is_gone(pid))
        self.assertEqual(self.evaluate(evaluator, "raise asyncio.TimeoutError")[0], TIMED_OUT)

    def test_an_earlier_program_does_not_fail_the_next_one(self):
        evaluator = self.evaluator()
        alarm = "signal.signal(signal.SIGALRM, lambda *_: 1 / 0)\n"
        alarm += "signal.setitimer(signal.ITIMER_REAL, 0.3)"
        programs = [
            ("threading.Timer(0.3, os._exit, (7,)).start()", 0, False),
            ("threading.Timer(0.1, os._exit, (7,)).start()", 0.4, False),
        ]
        if not WINDOWS:
            programs.append((alarm, 0, True))
        for program, pause, same_process in programs:
            with self.subTest(program):
                pid = self.evaluate(evaluator, program)[0]["pid"]
                time.sleep(pause)
                metrics, _ = self.evaluate(evaluator, "time.sleep(0.6)")
                self.assertEqual(metrics.get("combined_score"), 1.0)
                self.assertEqual(metrics["pid"] == pid, same_process)

    def test_both_runs_of_a_program_share_one_timeout(self):
        evaluator = self.evaluator(timeout=3)
        self.evaluate(evaluator, "KEPT.append(1)")
        # Ends only the used process. The second run would succeed with a timeout of its own
        metrics, artifacts = self.evaluate(evaluator, "time.sleep(2)\nKEPT and os.abort()")
        self.assertEqual((metrics, artifacts.get("error_type")), (FAILED, "crash"))

    @needs_posix
    def test_a_forked_child_does_not_answer(self):
        evaluator = self.evaluator()
        self.evaluate(evaluator, "os.fork()")
        for score in (0.1, 0.2, 0.3):
            metrics, _ = self.evaluate(evaluator, f"result['combined_score'] = {score}")
            self.assertEqual(metrics["combined_score"], score)

    def test_parallel_programs_keep_their_own_results(self):
        evaluator = self.evaluator(parallel_evaluations=3)
        programs = [(f"result['combined_score'] = {i}", str(i)) for i in range(8)]
        programs[4] = ("os.abort()", "4")
        results = asyncio.run(evaluator.evaluate_multiple(programs))
        self.assertEqual(results.pop(4), FAILED)
        self.assertEqual([r["combined_score"] for r in results], [0, 1, 2, 3, 5, 6, 7])

    def test_cascade_stages(self):
        evaluator = self.evaluator(
            EVALUATOR + STAGES, cascade_evaluation=True, evaluator_args={"bonus": 2.0}
        )
        first, second = (self.evaluate(evaluator, GOOD)[0] for _ in range(2))
        self.assertEqual((first["bonus"], first["pid"]), (2.0, second["pid"]))
        metrics, artifacts = self.evaluate(evaluator, "os.abort()  # in stage 1")
        self.assertEqual(metrics, {"stage1_passed": 0.0, **FAILED})
        self.assertEqual(artifacts["error_type"], "crash")
        metrics, artifacts = self.evaluate(evaluator, "os.abort()")
        self.assertEqual((metrics["stage2_passed"], metrics["error"]), (0.0, 0.0))
        self.assertIn(ABORTED, artifacts["stage2_stderr"])
        with self.assertLogs("openevolve.evaluator", "WARNING") as logs:
            self.evaluator(cascade_evaluation=True)
        self.assertIn("evaluate_stage1", logs.output[0])

    def test_evaluator_that_does_not_load(self):
        for source, options, reason in (
            ("x = 1", {}, "does not contain an 'evaluate' function"),
            ("import os; os.abort()", {}, ABORTED),
            ("def evaluate(path): return {}", {"evaluator_args": {"z": 1}}, "'z'"),
        ):
            with self.subTest(source), self.assertRaisesRegex(RuntimeError, reason):
                self.evaluator(source, **options)


class TestLifetime(ProcessTestCase):
    def test_children_end_with_a_timeout_or_a_crash(self):
        crash = self.start_child(own_session=False) + "os.abort()"
        stubborn = self.start_child(IGNORES_SIGTERM, False) + self.start_child(IGNORES_SIGTERM)
        for program in (crash, stubborn + HOLDS_THE_GIL):
            with self.subTest(program), patch("openevolve.evaluation_process.TERM_GRACE", 0.5):
                self.evaluate(self.evaluator(timeout=2), program)
        self.assertEqual([is_gone(pid) for pid in self.child_pids()], [True] * 3)

    @needs_posix
    def test_children_may_clean_up(self):
        for own_session, end in ((True, "time.sleep(60)"), (False, "time.sleep(1)\nos.abort()")):
            with self.subTest(end):
                self.evaluate(self.evaluator(timeout=2), self.start_tidy_child(own_session) + end)
                self.assertTrue(is_gone(self.child_pids()[-1]))
                self.assertFalse((self.directory / "scratch").exists())

    def test_the_search_finds_only_own_processes(self):
        # A search that starts in a group leader must not take process 0 for a member of its group
        script = """
import subprocess, sys
import psutil
from openevolve.evaluation_process import _tree

child = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
found = {process.pid for process in _tree([psutil.Process()])}
child.communicate(b"\\n")
print({psutil.Process().pid, child.pid} <= found and len(found) < 5)
"""
        command = [sys.executable, "-c", script]
        run = subprocess.run(command, capture_output=True, text=True, start_new_session=True)
        self.assertEqual(run.stdout.strip(), "True", run.stderr)

    def test_the_search_ignores_numbers_that_were_used_again(self):
        def start():
            child = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
            self.addCleanup(child.communicate, b"\n")
            time.sleep(0.05)  # start times on Linux have steps of 0.01 s
            return psutil.Process(child.pid)

        stranger, root = start(), start()
        ppid = psutil.Process.ppid
        with patch.object(psutil.Process, "ppid", lambda process: root.pid):
            self.assertEqual({stranger, psutil.Process()} & _tree([root]), set())

        # The stranger is younger than this process, but older than its supposed parent
        def reported(process):
            return root.pid if process == stranger else ppid(process)

        no_groups = patch("os.getpgid", return_value=-1, create=True)
        with no_groups, patch.object(psutil.Process, "ppid", reported):
            found = _tree([psutil.Process()])
        self.assertIn(root, found)
        self.assertNotIn(stranger, found)
        with patch.object(psutil.Process, "is_running", return_value=False):
            self.assertEqual(_tree([root]), set())  # an ended root whose number is in use

    def test_edited_evaluator_does_not_stop_a_running_program(self):
        evaluator = self.evaluator(
            EVALUATOR + "\nevaluate_stage1 = evaluate\n",
            cascade_evaluation=True,
            parallel_evaluations=2,
        )

        async def edit_while_running():
            running = asyncio.create_task(evaluator.evaluate_program("time.sleep(2)"))
            await asyncio.sleep(1)
            self.write_evaluator("def evaluate(path): return {'edited': 1.0}")
            return await asyncio.gather(evaluator.evaluate_program(GOOD), running)

        edited, running = asyncio.run(edit_while_running())
        self.assertEqual(edited, {"edited": 1.0})
        self.assertEqual(running["combined_score"], 1.0)
        self.assertTrue(is_gone(running["pid"]))

    def test_close_stops_loading_and_running_processes(self):
        source = f"\nopen({str(self.pids)!r}, 'a').write(f'{{os.getpid()}} ')\ntime.sleep(1)\n"
        evaluator = self.evaluator(EVALUATOR + source, parallel_evaluations=2)

        async def close_early():
            await evaluator.evaluate_program(GOOD)
            programs = [evaluator.evaluate_program("time.sleep(9)", name) for name in "ab"]
            both = asyncio.gather(*programs)
            while len(self.child_pids()) < 2:
                await asyncio.sleep(0.05)
            evaluator.close()
            return await both

        self.assertEqual(asyncio.run(close_early()), [FAILED, FAILED])
        reasons = [evaluator.get_pending_artifacts(name)["error_type"] for name in "ab"]
        self.assertEqual(reasons, ["closed", "closed"])
        self.assertEqual([is_gone(pid) for pid in self.child_pids()], [True, True])
        self.assertEqual(self.evaluate(evaluator, GOOD)[0]["combined_score"], 0.5)

    def test_dropped_evaluator_ends_its_process(self):
        config = EvaluatorConfig(isolation="process", cascade_evaluation=False)
        left = tempfile.mkdtemp(dir=self.directory)
        source = f"\nimport atexit\natexit.register(lambda: time.sleep(0.5) or os.rmdir({left!r}))"
        evaluator = Evaluator(config, self.write_evaluator(EVALUATOR + source))
        metrics, _ = self.evaluate(evaluator, self.start_child(own_session=False))
        del evaluator
        gc.collect()
        self.assertTrue(is_gone(metrics["pid"]) and is_gone(self.child_pids()[0]))
        self.assertFalse(os.path.exists(left), "the atexit functions of the evaluator did not run")

    def test_process_ends_with_its_worker(self):
        worker = self.directory / "worker.py"
        worker.write_text("""
import asyncio, sys
from openevolve.config import EvaluatorConfig
from openevolve.evaluator import Evaluator

if __name__ == "__main__":
    config = EvaluatorConfig(isolation="process", timeout=int(sys.argv[2]), cascade_evaluation=False)
    evaluator = Evaluator(config, sys.argv[1])
    for program in sys.argv[3:]:
        print(asyncio.run(evaluator.evaluate_program(program))["pid"], flush=True)
""")
        evaluation_file = self.write_evaluator(EVALUATOR + "\nprint('loaded')\n")
        family = self.start_child(IGNORES_SIGTERM) + self.start_tidy_child(False) + "time.sleep(60)"
        runs = []
        for timeout, *programs in ((2, GOOD, HOLDS_THE_GIL), (60, GOOD, family), (60, GOOD)):
            command = [sys.executable, str(worker), evaluation_file, str(timeout), *programs]
            process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
            self.addCleanup(process.kill)
            runs.append((programs, process))
        pids = []
        for programs, process in runs:
            self.assertEqual(process.stdout.readline(), "loaded\n")
            pids.append(int(process.stdout.readline()))
            if len(programs) > 1:
                time.sleep(1)
                process.kill()
        for _, process in runs:
            process.communicate(timeout=20)
        self.assertEqual([is_gone(pid, seconds=10) for pid in pids], [True] * 3)
        self.assertEqual([is_gone(pid) for pid in self.child_pids()], [True, True])
        if not WINDOWS:
            self.assertFalse((self.directory / "scratch").exists())


class TestMemoryLimit(ProcessTestCase):
    def test_a_program_over_the_limit_fails(self):
        evaluator = self.evaluator(memory_limit_mb=500, max_retries=1)
        in_child = "kept = bytearray(b'x') * (600 << 20); time.sleep(60)"
        for program in (
            "kept = np.ones(600 << 17)\ntime.sleep(60)",
            "time.sleep(0.5)\n" + self.start_child(in_child) + "time.sleep(60)",
        ):
            with self.subTest(program):
                metrics, artifacts = self.evaluate(evaluator, program)
                outcome = (metrics, artifacts["error_type"], artifacts["attempt"])
                self.assertEqual(outcome, (FAILED, "memory_limit", 1))
                self.assertRegex(artifacts["stderr"], r"used \d+ MB, memory_limit_mb is 500")
        self.assertTrue(is_gone(self.child_pids()[-1]))
        self.assertEqual(self.evaluate(evaluator, GOOD)[0]["combined_score"], 0.5)

    def test_memory_of_earlier_programs_does_not_count(self):
        evaluator = self.evaluator(memory_limit_mb=700)
        program = "KEPT.append(np.ones(250 << 17))\ntime.sleep(0.3)"
        results = [self.evaluate(evaluator, program)[0] for _ in range(3)]
        self.assertEqual([r.get("combined_score") for r in results], [1.0] * 3)
        self.assertEqual(len({r["pid"] for r in results}), 2)

    def test_a_failed_look_does_not_fail_the_program(self):
        evaluator = self.evaluator(memory_limit_mb=500)
        with patch("psutil.Process.memory_info", side_effect=psutil.AccessDenied):
            metrics, _ = self.evaluate(evaluator, "time.sleep(0.5)")
        self.assertEqual(metrics["combined_score"], 1.0)


class TestSettings(unittest.TestCase):
    def test_refused_values(self):
        for value in ("Process", "container", None, True):
            with self.subTest(value), self.assertRaisesRegex(ValueError, "isolation"):
                EvaluatorConfig(isolation=value)
        for value in (0, -1, True, 1.5, "500", math.nan):
            with self.subTest(value):
                EvaluatorConfig(memory_limit_mb=value)
                with self.assertRaisesRegex(ValueError, "memory_limit_mb"):
                    EvaluatorConfig(isolation="process", memory_limit_mb=value)


class TestRun(ProcessTestCase):
    """The whole run, from the initial program to the end of the pool"""

    def engine(self, programs=(), **options):
        programs = list(programs)

        def init_client(model_config):
            class Model:
                model = "fake"
                last_usage = None

                async def generate_with_context(self, system_message, messages, **kwargs):
                    return f"```python\n{programs.pop(0)}\n```"

            return Model()

        config = Config(diff_based_evolution=False, language="python")
        config.database.num_islands = 1
        config.llm.models = [LLMModelConfig(name="fake", init_client=init_client)]
        config.evaluator = EvaluatorConfig(cascade_evaluation=False, max_retries=0, **options)
        initial = self.directory / "initial.py"
        initial.write_text(GOOD)
        output = str(self.directory / "output")
        return OpenEvolve(str(initial), self.write_evaluator(), config, output)

    def run_programs(self, programs, target_score=None, **options):
        engine = self.engine(programs, isolation="process", **options)
        with patch.object(engine.database, "add", wraps=engine.database.add) as add:
            asyncio.run(engine.run(iterations=len(programs), target_score=target_score))
            added = [call.args[0] for call in add.call_args_list]
        return engine, sorted(added, key=lambda program: program.iteration_found)

    def test_run_goes_on_after_every_kind_of_failure(self):
        memory = "kept = np.ones(900 << 17)\ntime.sleep(60)"
        programs = ["os.abort()", HOLDS_THE_GIL, "sys.exit(0)", memory, "pass", GOOD + "  # 2"]
        engine, added = self.run_programs(programs, timeout=2, memory_limit_mb=700)
        self.assertEqual([p.metrics for p in added[1:5]], [FAILED, TIMED_OUT, FAILED, FAILED])
        self.assertEqual([p.metrics["combined_score"] for p in added[5:]], [1.0, 0.5])
        prompt = PromptSampler(PromptConfig()).build_prompt(
            current_program=added[1].code,
            program_metrics=added[1].metrics,
            program_artifacts=engine.database.get_artifacts(added[1].id),
        )
        self.assertIn(ABORTED, prompt["user"])
        pids = {int(p.metrics["pid"]) for p in added if "pid" in p.metrics}
        self.assertEqual([is_gone(pid) for pid in pids], [True, True])

    def test_early_end_leaves_no_process(self):
        engine, added = self.run_programs(["pass"], target_score=0.1)
        self.assertEqual(len(added), 1)
        self.assertTrue(is_gone(int(added[0].metrics["pid"])))

    def test_stop_does_not_wait_for_a_program_that_holds_the_gil(self):
        def interrupt():
            while len(self.child_pids()) < 2:
                time.sleep(0.05)
            signal.raise_signal(signal.SIGINT)

        threading.Thread(target=interrupt, daemon=True).start()
        other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(other.wait)
        self.addCleanup(other.kill)
        start = time.monotonic()
        self.run_programs([self.start_child() * 2 + HOLDS_THE_GIL], timeout=60)
        self.assertLess(time.monotonic() - start, 30)
        self.assertEqual([is_gone(pid) for pid in self.child_pids()], [True, True])
        self.assertIsNone(other.poll(), "a process in the group of the controller was stopped")

    def test_unused_memory_limit_is_named(self):
        with self.assertLogs("openevolve.controller", "WARNING") as logs:
            self.engine(memory_limit_mb=500)
        self.assertIn("memory_limit_mb", "".join(logs.output))
        with self.assertNoLogs("openevolve.controller", "WARNING"):
            for options in ({}, {"memory_limit_mb": 500, "isolation": "process"}):
                self.addCleanup(self.engine(**options).evaluator.close)


if __name__ == "__main__":
    unittest.main()
