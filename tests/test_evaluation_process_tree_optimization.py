"""Tests for Linux /proc process-tree discovery and fallback behavior in evaluation_process.py."""

import asyncio
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import psutil

from openevolve.config import EvaluatorConfig
from openevolve.evaluation_process import _read_proc_starttime, _start_time, _tree, _tree_psutil
from openevolve.evaluator import Evaluator

IS_LINUX = sys.platform == "linux"


class TestEvaluationProcessTreeOptimization(unittest.TestCase):
    """Verify /proc fast-path exactness, edge cases, and automatic fallback."""

    def test_empty_and_recycled_roots_return_empty_without_scanning_proc(self):
        self.assertEqual(_tree([]), set())

        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
        root = psutil.Process(proc.pid)
        root.create_time()
        proc.kill()
        proc.wait()
        # A root whose PID was reused (_lost_its_number is True) returns empty without scanning
        with (
            patch.object(psutil.Process, "is_running", return_value=False),
            patch("psutil.pid_exists", return_value=True),
        ):
            with patch("openevolve.evaluation_process._tree_procfs") as mock_procfs:
                with patch("openevolve.evaluation_process._tree_psutil") as mock_psutil:
                    self.assertEqual(_tree([root]), set())
                    mock_procfs.assert_not_called()
                    mock_psutil.assert_not_called()

    @unittest.skipUnless(IS_LINUX, "Linux /proc fast path")
    def test_exited_group_leader_still_finds_orphaned_group_member(self):
        # Leader forks a child in the same process group, prints child PID, then leader exits.
        script = (
            "import subprocess, sys\n"
            "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
            "print(c.pid, flush=True)\n"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", script],
            stdout=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            child_pid = int(proc.stdout.readline().strip())
            root = psutil.Process(proc.pid)
            root.create_time()
            proc.wait(timeout=5)
            # Leader is dead & reaped, yet child stays in process group proc.pid
            found = {p.pid for p in _tree([root])}
            self.assertIn(child_pid, found)
        finally:
            try:
                os.killpg(proc.pid, 9)
            except OSError:
                pass

    @unittest.skipUnless(IS_LINUX, "Linux /proc fast path")
    def test_procfs_fast_path_matches_psutil_on_nested_and_detached_tree(self):
        # Spawn root -> (same-pgrp child -> grandchild) + new-session child
        script = (
            "import subprocess, sys, time\n"
            "grandchild = subprocess.Popen("
            "[sys.executable, '-c', "
            '"import subprocess, sys, time; '
            "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
            'print(c.pid, flush=True); time.sleep(30)"],\n'
            "    stdout=subprocess.PIPE, text=True)\n"
            "detached = subprocess.Popen("
            "[sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True)\n"
            "print(grandchild.pid, grandchild.stdout.readline().strip(), detached.pid, flush=True)\n"
            "time.sleep(30)\n"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", script],
            stdout=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            line = proc.stdout.readline().strip()
            child_pid, grandchild_pid, detached_pid = (int(x) for x in line.split())
            expected_pids = {proc.pid, child_pid, grandchild_pid, detached_pid}

            root = psutil.Process(proc.pid)
            root.create_time()

            # Verify Linux fast path runs WITHOUT falling back to _tree_psutil
            with patch(
                "openevolve.evaluation_process._tree_psutil",
                side_effect=AssertionError("should use /proc fast path"),
            ):
                fast_members = _tree([root])
            fallback_members = _tree_psutil([root], [root])

            self.assertEqual({p.pid for p in fast_members}, expected_pids)
            self.assertEqual(fast_members, fallback_members)

            # Passing both root and child as roots must still deduplicate cleanly
            child = psutil.Process(child_pid)
            dedup_members = _tree([root, child])
            self.assertEqual(dedup_members, fallback_members)
        finally:
            for p in _tree([psutil.Process(proc.pid)]):
                try:
                    p.kill()
                except psutil.Error:
                    pass
            proc.wait(timeout=5)

    @unittest.skipUnless(IS_LINUX, "Linux /proc fast path")
    def test_procfs_does_not_include_unrelated_older_sibling(self):
        older = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        time.sleep(0.05)
        root_proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
        )
        try:
            found = {p.pid for p in _tree([psutil.Process(root_proc.pid)])}
            self.assertEqual(found, {root_proc.pid})
            self.assertNotIn(older.pid, found)
        finally:
            root_proc.kill()
            root_proc.wait(timeout=5)
            older.kill()
            older.wait(timeout=5)

    @unittest.skipUnless(IS_LINUX, "Linux /proc fast path")
    def test_procfs_falls_back_to_psutil_when_proc_unavailable(self):
        real_open = os.open

        def fail_proc_open(path, flags, *args, **kwargs):
            if path == "/proc":
                raise OSError("procfs unavailable")
            return real_open(path, flags, *args, **kwargs)

        root = psutil.Process()
        root.create_time()
        with patch("openevolve.evaluation_process.os.open", side_effect=fail_proc_open):
            members = _tree([root])
        self.assertIn(root, members)

    @unittest.skipUnless(IS_LINUX, "Linux /proc fast path")
    def test_read_proc_starttime_handles_missing_and_malformed_stat(self):
        dfd = os.open("/proc", os.O_RDONLY)
        try:
            self.assertIsNone(_read_proc_starttime(dfd, "999999999"))
            my_pid = str(os.getpid())
            ticks = _read_proc_starttime(dfd, my_pid)
            self.assertIsNotNone(ticks)
            boot_time = psutil.boot_time()
            clk_tck = float(os.sysconf("SC_CLK_TCK"))
            proc_ct = psutil.Process(os.getpid()).create_time()
            self.assertAlmostEqual(boot_time + ticks / clk_tck, proc_ct, places=4)

            # Malformed stat payload (no closing paren / truncated fields)
            with patch("openevolve.evaluation_process.os.read", return_value=b"123 (broken"):
                self.assertIsNone(_read_proc_starttime(dfd, my_pid))
            with patch("openevolve.evaluation_process.os.read", return_value=b"123 (ok) S 1 1"):
                self.assertIsNone(_read_proc_starttime(dfd, my_pid))
        finally:
            os.close(dfd)

    @unittest.skipUnless(IS_LINUX, "Linux /proc fast path")
    def test_memory_limit_still_enforced_with_procfs_tree(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            eval_file = Path(tmp) / "evaluator.py"
            eval_file.write_text(
                "from pathlib import Path\n"
                "def evaluate(program_path):\n"
                "    exec(Path(program_path).read_text(), {})\n"
                "    return {'combined_score': 1.0}\n",
                encoding="utf-8",
            )
            evaluator = Evaluator(
                EvaluatorConfig(
                    isolation="process",
                    timeout=15,
                    max_retries=0,
                    cascade_evaluation=False,
                    memory_limit_mb=500,
                ),
                str(eval_file),
            )
            self.addCleanup(evaluator.close)
            program = "kept = bytearray(b'x') * (600 << 20)\nimport time\ntime.sleep(30)\n"
            metrics = asyncio.run(evaluator.evaluate_program(program, "oom"))
            self.assertEqual(metrics, {"error": 0.0})
            artifacts = evaluator.get_pending_artifacts("oom") or {}
            self.assertEqual(artifacts.get("error_type"), "memory_limit")
            self.assertEqual(_start_time(psutil.Process()) > 0.0, True)


if __name__ == "__main__":
    unittest.main()
