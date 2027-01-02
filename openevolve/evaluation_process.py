"""
Evaluation in a process that can be stopped from outside (evaluator.isolation: process)

A crash, an endless loop or too much memory then ends one evaluation, not the run. This is no
sandbox: a program still has the files, the network and the environment of the user.
"""

import asyncio
import atexit
import concurrent.futures
import faulthandler
import functools
import io
import json
import logging
import math
import multiprocessing as mp
import os
import pickle
import random
import signal
import sys
import threading
import time
import traceback
from collections import defaultdict
from contextlib import suppress
from dataclasses import replace
from multiprocessing.pool import RemoteTraceback
from multiprocessing.util import Finalize
from typing import Any, Callable, Collection, Dict, List, Optional, Set, Tuple

import cloudpickle
import numpy as np
import psutil

from openevolve.config import EvaluatorConfig
from openevolve.evaluation_result import EvaluationResult
from openevolve.evaluator import EvaluationProcessError, Evaluator

logger = logging.getLogger(__name__)

STAGES = ("evaluate", "evaluate_stage1", "evaluate_stage2", "evaluate_stage3")

# Seconds that ended processes get to clean up after SIGTERM, before SIGKILL
TERM_GRACE = 5.0
# Seconds between two looks at a running evaluation, and between two searches for its children
LOOK_INTERVAL = 0.05
SEARCH_INTERVAL = 1.0

_DEFAULT_PPID = psutil.Process.ppid
_DEFAULT_CREATE_TIME = psutil.Process.create_time
_DEFAULT_PROCESS_ITER = psutil.process_iter
_DEFAULT_GETPGID = getattr(os, "getpgid", None)
_CLK_TCK = os.sysconf("SC_CLK_TCK") if sys.platform == "linux" else 0
_PROC_O_RDONLY = os.O_RDONLY


def _start_time(process: psutil.Process) -> float:
    """When the process started, or 0 if that cannot be found out any more."""
    try:
        return process.create_time()
    except psutil.Error:
        return 0.0


def _read_proc_starttime(proc_dir_fd: int, pid_name: str) -> Optional[int]:
    """Read field 22 (starttime in clock ticks since boot) from /proc/<pid>/stat."""
    try:
        fd = os.open(pid_name + "/stat", _PROC_O_RDONLY, dir_fd=proc_dir_fd)
    except OSError:
        return None
    try:
        data = os.read(fd, 1024)
    except OSError:
        return None
    finally:
        os.close(fd)
    rparen = data.rfind(b")")
    if rparen == -1:
        return None
    parts = data[rparen + 2 :].split()
    if len(parts) <= 19:
        return None
    return int(parts[19])


def _tree_psutil(
    roots: Collection[psutil.Process],
    waiting: List[psutil.Process],
) -> Set[psutil.Process]:
    """Generic psutil process-tree traversal (used on non-Linux or when patched in tests)."""
    followers: Dict[int, List[psutil.Process]] = defaultdict(list)
    for process in psutil.process_iter():
        if process.pid == 0:
            continue  # os.getpgid(0) is the group of the caller, not of process 0
        with suppress(psutil.Error, OSError):
            followers[process.ppid()].append(process)
            if not psutil.WINDOWS:  # which has no groups
                followers[os.getpgid(process.pid)].append(process)

    members: Set[psutil.Process] = set()
    while waiting:
        leader = waiting.pop()
        if leader not in members:
            members.add(leader)
            start = _start_time(leader)
            waiting += [p for p in followers[leader.pid] if _start_time(p) >= start]
    return members


def _tree_procfs(
    waiting: List[psutil.Process],
) -> Optional[Set[psutil.Process]]:
    """Linux fast path: scan /proc/<pid>/stat via dir_fd and build Process only for members."""
    proc_open = os.open
    proc_read = os.read
    proc_close = os.close
    find = bytes.find
    rfind = bytes.rfind
    try:
        dfd = proc_open("/proc", _PROC_O_RDONLY)
    except OSError:
        return None

    followers: Dict[bytes, List[str]] = {}
    get_followers = followers.get
    try:
        for name in os.listdir(dfd):
            c0 = name[0]
            if c0 < "0" or c0 > "9" or name == "0":
                continue
            try:
                fd = proc_open(name + "/stat", _PROC_O_RDONLY, dir_fd=dfd)
            except OSError:
                continue
            try:
                data = proc_read(fd, 1024)
            except OSError:
                continue
            finally:
                proc_close(fd)
            rparen = rfind(data, b")")
            if rparen == -1:
                continue
            s1 = find(data, b" ", rparen + 2)
            if s1 == -1:
                continue
            s2 = find(data, b" ", s1 + 1)
            if s2 == -1:
                continue
            s3 = find(data, b" ", s2 + 1)
            ppid_key = data[s1 + 1 : s2]
            pgrp_key = data[s2 + 1 : s3] if s3 != -1 else data[s2 + 1 :]

            bucket = get_followers(ppid_key)
            if bucket is None:
                followers[ppid_key] = [name]
            else:
                bucket.append(name)
            if pgrp_key != ppid_key:
                grp_bucket = get_followers(pgrp_key)
                if grp_bucket is None:
                    followers[pgrp_key] = [name]
                else:
                    grp_bucket.append(name)

        members: Set[psutil.Process] = set()
        accepted_pids: Set[int] = {root.pid for root in waiting}
        clk_tck = float(_CLK_TCK)
        boot_time = psutil.boot_time()
        while waiting:
            leader = waiting.pop()
            if leader in members:
                continue
            members.add(leader)
            pid_name = str(leader.pid)
            candidates = get_followers(pid_name.encode())
            if not candidates:
                continue
            leader_start = _start_time(leader)
            leader_ticks = _read_proc_starttime(dfd, pid_name)
            if (
                leader_ticks is not None
                and abs((boot_time + leader_ticks / clk_tck) - leader_start) > 2.0
            ):
                leader_ticks = None
            for cand_name in candidates:
                if cand_name == "0" or cand_name == pid_name:
                    continue
                cand_pid = int(cand_name)
                if cand_pid in accepted_pids:
                    continue
                cand_ticks = _read_proc_starttime(dfd, cand_name)
                if cand_ticks is None:
                    continue
                if leader_ticks is not None and cand_ticks < leader_ticks:
                    continue
                try:
                    proc = psutil.Process(cand_pid)
                except psutil.Error:
                    continue
                if _start_time(proc) >= leader_start:
                    accepted_pids.add(cand_pid)
                    waiting.append(proc)
        return members
    finally:
        proc_close(dfd)


def _tree(roots: Collection[psutil.Process]) -> Set[psutil.Process]:
    """The roots, all their descendants, and the process groups that these lead.

    Numbers of ended processes are used again. So a process belongs to its parent or group
    leader only if it is younger. Without this check, a search can reach programs of the user.
    """
    waiting = [root for root in roots if _start_time(root) and not _lost_its_number(root)]
    if not waiting:
        return set()

    if (
        sys.platform == "linux"
        and _CLK_TCK > 0
        and psutil.process_iter is _DEFAULT_PROCESS_ITER
        and psutil.Process.ppid is _DEFAULT_PPID
        and psutil.Process.create_time is _DEFAULT_CREATE_TIME
        and _DEFAULT_GETPGID is not None
        and os.getpgid is _DEFAULT_GETPGID
    ):
        procfs_members = _tree_procfs(waiting)
        if procfs_members is not None:
            return procfs_members

    return _tree_psutil(roots, waiting)


def _lost_its_number(process: psutil.Process) -> bool:
    """Whether the process has ended and another one has its number now."""
    return not process.is_running() and psutil.pid_exists(process.pid)


def _runs(process: psutil.Process) -> bool:
    try:
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def end_processes(*roots: psutil.Process) -> None:
    """End processes with their process groups and all their descendants.

    They get SIGTERM first, so that an evaluator can remove its containers or files. What
    still runs after TERM_GRACE seconds gets SIGKILL. The caller itself is spared. Windows
    has no such signals and ends them at once.
    """

    def send(signum: int, members: Set[psutil.Process]) -> None:
        leaders = {process.pid for process in (*roots, *members)}
        groups = set()
        for process in members - caller:
            with suppress(psutil.Error, OSError):
                group = 0 if psutil.WINDOWS else os.getpgid(process.pid)
                if group in leaders and group != own_group and process.is_running():
                    groups.add(group)  # with what has joined it since the search
                else:
                    process.send_signal(signum)
        for group in groups:
            with suppress(OSError):
                os.killpg(group, signum)

    caller = {psutil.Process()}
    own_group = 0 if psutil.WINDOWS else os.getpgrp()
    members = _tree(roots)
    send(signal.SIGTERM, members)
    deadline = time.monotonic() + TERM_GRACE
    # Not psutil.wait_procs(), which would take the exit code away from multiprocessing
    while any(map(_runs, members - caller)) and time.monotonic() < deadline:
        time.sleep(0.02)
    # What still runs may have lost its parent, and then no root leads to it
    members = _tree({*roots, *filter(_runs, members)})
    send(getattr(signal, "SIGKILL", signal.SIGTERM), members)


def _plain(value: Any, unknown: Callable[[Any], Any]) -> Any:
    """Copy a value as plain Python data. unknown() replaces what has no such form."""
    if isinstance(value, (np.generic, np.ndarray)):
        value = value.tolist()
    if value is None or type(value) in (bool, int, float, str, bytes):
        return value
    if isinstance(value, dict):
        return {_plain(k, unknown): _plain(v, unknown) for k, v in value.items()}
    for kind in (list, tuple, set, frozenset):
        if isinstance(value, kind):
            return kind(_plain(item, unknown) for item in value)
    if isinstance(value, str):
        return str.__str__(value)
    for kind in (int, float, bytes):
        if isinstance(value, kind):
            return kind(value)
    return unknown(value)


def _plain_metrics(metrics: Any) -> Any:
    metrics = _plain(metrics, lambda value: value)
    try:
        json.dumps(metrics)  # as every checkpoint does
    except TypeError as e:
        raise EvaluationProcessError(f"Metrics cannot be saved: {e}", "unsupported_result")
    return metrics


def _run_stage(evaluator: Evaluator, stage: str, program_path: str) -> Tuple:
    if stage == "evaluate":
        function = functools.partial(evaluator.evaluate_function, **evaluator._evaluator_kwargs)
    else:
        function = evaluator._invoke_stage_callable(evaluator.evaluation_module, stage)
    result = function(program_path)
    if isinstance(result, EvaluationResult):
        return "result", _plain_metrics(result.metrics), _plain(result.artifacts, str)
    return "value", _plain_metrics(result)


def _failure(error: BaseException) -> Tuple:
    """The reply for an exception of the evaluator or the program."""
    if isinstance(error, (asyncio.TimeoutError, concurrent.futures.TimeoutError)):
        return ("timeout",)
    error_type, retry = type(error).__name__, True
    if isinstance(error, EvaluationProcessError):
        error_type, retry = error.error_type, error.retry
    # str(SystemExit(1)) is "1" and str(KeyboardInterrupt()) is empty
    message = str(error) if isinstance(error, Exception) else f"Evaluation raised {error!r}"
    return "raised", error_type, message, traceback.format_exc(), retry


def _end_with_worker() -> None:
    mp.parent_process().join()
    end_processes(psutil.Process())
    if not psutil.WINDOWS:
        os.killpg(0, signal.SIGKILL)
    os._exit(1)


def _serve(connection: Any, start: bytes, random_state: Tuple, numpy_state: Tuple) -> None:
    """Load the evaluator, then answer one request after another."""
    if not psutil.WINDOWS:
        os.setsid()
    this_process = os.getpid()
    # Runs after the atexit functions of the evaluator, which are registered later
    atexit.register(end_processes, psutil.Process())
    random.setstate(random_state)
    np.random.set_state(numpy_state)
    threading.Thread(target=_end_with_worker, daemon=True).start()
    # Its warnings would appear twice, because the worker's Evaluator logs them too
    logging.getLogger("openevolve.evaluator").disabled = True

    def answer(function: Callable, *args: Any) -> None:
        try:
            reply = function(*args)
        except BaseException as e:
            reply = _failure(e)
        if os.getpid() != this_process:
            os._exit(0)  # a child that the program forked came back out of evaluate()
        if not psutil.WINDOWS:
            signal.setitimer(signal.ITIMER_REAL, 0)  # an alarm must not hit the next program
        for stream in (sys.stdout, sys.stderr):
            with suppress(Exception):
                stream.flush()
        connection.send_bytes(pickle.dumps(reply, protocol=5))

    evaluator = None

    def load() -> Tuple:
        nonlocal evaluator
        config, evaluation_file = cloudpickle.loads(start)
        evaluator = Evaluator(replace(config, isolation="none"), evaluation_file)
        return "value", [name for name in STAGES if hasattr(evaluator.evaluation_module, name)]

    answer(load)
    while evaluator is not None:
        try:
            stage, program_path, timeout = connection.recv()
        except EOFError:
            return
        # Only this can end a program that holds the GIL after its worker was killed. It writes to
        # file descriptor 2, because the evaluator may have replaced sys.stderr
        faulthandler.dump_traceback_later(timeout + TERM_GRACE, exit=True, file=2)
        answer(_run_stage, evaluator, stage, program_path)
        faulthandler.cancel_dump_traceback_later()


class _PlainUnpickler(pickle.Unpickler):
    """Reads plain data only: a program shares its process with the sender of the reply."""

    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError(f"{module}.{name} is not plain data")


def _result(reply: Tuple) -> Any:
    """What evaluate() returned or raised."""
    kind, *content = reply
    if kind == "timeout":
        raise asyncio.TimeoutError()
    if kind == "raised":
        error_type, message, trace, retry = content
        remote = RemoteTraceback(f'\n"""\n{trace}"""')
        raise EvaluationProcessError(message, error_type, retry) from remote
    return EvaluationResult(*content) if kind == "result" else content[0]


def _wait_for_exit_code(process: Any) -> Optional[int]:
    """Wait up to TERM_GRACE seconds. A forked child of the program can block join() longer."""
    deadline = time.monotonic() + TERM_GRACE
    while process.exitcode is None and time.monotonic() < deadline:
        time.sleep(0.01)
    return process.exitcode


def _stop(process: Any, root: psutil.Process, connection: Any, idle: threading.Event) -> None:
    if idle.is_set():
        connection.close()  # it then ends by itself and runs atexit functions
        _wait_for_exit_code(process)
    if process.exitcode is not None:
        return  # its number may already belong to another process
    end_processes(root)
    if _wait_for_exit_code(process) is None:
        logger.warning(f"Evaluation process {process.pid} did not exit")


class _EvaluationProcess:
    """One process, which evaluates one program after another"""

    def __init__(self, start: bytes, memory_limit_mb: Optional[int], generation: int):
        self.generation = generation
        self.used = False
        self._memory_limit_mb = memory_limit_mb
        self._members: Set[psutil.Process] = set()
        context = mp.get_context("spawn")
        self._connection, theirs = context.Pipe()
        self.handle = context.Process(
            target=_serve,
            args=(theirs, start, random.getstate(), np.random.get_state()),
            name="openevolve-evaluation",
        )
        self.handle.start()
        theirs.close()
        self._root = psutil.Process(self.handle.pid)
        self._root.create_time()  # is kept, so that _tree() works after the process has ended
        self._idle = threading.Event()  # set while the process waits for a request
        # Runs once: when called, when this object is dropped, or when the worker exits
        stop_arguments = (self.handle, self._root, self._connection, self._idle)
        self.stop = Finalize(self, _stop, stop_arguments, exitpriority=100)

    def request(self, stage: str, program_path: str, timeout: float) -> Tuple:
        self.used = True
        self._idle.clear()
        with suppress(OSError):  # receive() finds out how the process ended
            self._connection.send((stage, program_path, timeout))
        return self.receive(timeout)

    def receive(self, timeout: Optional[float] = None) -> Tuple:
        """Wait for a complete reply. Raises if the time, the process or its memory ends first."""
        deadline = math.inf if timeout is None else time.monotonic() + timeout
        next_search = 0.0
        while True:
            wait = min(LOOK_INTERVAL, deadline - time.monotonic())
            if wait <= 0:
                raise asyncio.TimeoutError()
            try:
                if self._connection.poll(wait):
                    reply = io.BytesIO(self._connection.recv_bytes())
                    self._idle.set()
                    return _PlainUnpickler(reply).load()
                ended = self.handle.exitcode is not None and not self._connection.poll(0)
            except (EOFError, OSError):  # OSError: reset, or closed by stop()
                ended = True
            if ended and not self.stop.still_active():
                raise EvaluationProcessError("The evaluator was closed", "closed")
            if ended:
                raise self._crash()
            if self._memory_limit_mb is not None:
                if time.monotonic() >= next_search:
                    self._members = _tree([self._root])
                    next_search = time.monotonic() + SEARCH_INTERVAL
                self._check_memory()

    def _crash(self) -> EvaluationProcessError:
        """End what the ended process has left behind and describe how it ended."""
        code = _wait_for_exit_code(self.handle)
        end_processes(self._root)
        reason = f"exit code {code}"
        if code is not None and code < 0:
            with suppress(ValueError):  # a signal without a name
                reason = signal.Signals(-code).name
        return EvaluationProcessError(f"The evaluation process ended with {reason}", "crash")

    def _check_memory(self) -> None:
        """Compare the resident memory of the process and its descendants with the limit."""
        used = 0.0
        for process in self._members:
            with suppress(psutil.Error):
                used += process.memory_info().rss / 2**20
        if used > self._memory_limit_mb:
            raise EvaluationProcessError(
                f"The evaluation used {used:.0f} MB, memory_limit_mb is {self._memory_limit_mb}",
                "memory_limit",
            )


class EvaluationProcesses:
    """The evaluation processes of one Evaluator

    Every call has a process of its own while it runs. A process is kept for the next call
    only after its complete reply was read. Otherwise it is stopped, because a late reply
    would be taken for the result of the next program.
    """

    def __init__(self, config: EvaluatorConfig, evaluation_file: str):
        self._config = config
        self._start_arguments = cloudpickle.dumps((config, evaluation_file))
        self._lock = threading.Lock()
        self._running: Set[_EvaluationProcess] = set()
        self._idle: List[_EvaluationProcess] = []
        # Goes up when the processes started so far shall take no more programs
        self._generation = 0

    def load(self) -> List[str]:
        """Read the evaluator file (again) and return the names of its functions."""
        for process in self._retire():
            process.stop()
        process, functions = self._start()
        self._keep(process)
        return functions

    def call(self, stage: str, program_path: str) -> Any:
        """Run one function of the evaluator file on a program.

        Raises:
            asyncio.TimeoutError: After config.timeout seconds
            EvaluationProcessError: If the function raised, or if its process ended
        """
        start = time.monotonic()
        process = self._take_idle() or self._start()[0]
        used = process.used
        try:
            return self._run(process, stage, program_path, self._config.timeout)
        except EvaluationProcessError as e:
            # Memory or a thread that earlier programs left behind can end a used process.
            # Only the end of a fresh one counts against the program.
            if not used or e.error_type not in ("crash", "memory_limit"):
                raise
            error = e
        logger.info(f"{error}. Evaluating the program again in a fresh process")
        remaining = self._config.timeout - (time.monotonic() - start)
        try:
            return self._run(self._start()[0], stage, program_path, remaining)
        except asyncio.TimeoutError:
            raise error

    def close(self) -> None:
        """Stop all processes. A later call starts a new one."""
        for process in self._retire() + list(self._running):
            process.stop()

    def _retire(self) -> List[_EvaluationProcess]:
        with self._lock:
            self._generation += 1
            idle, self._idle = self._idle, []
            return idle

    def _take_idle(self) -> Optional[_EvaluationProcess]:
        with self._lock:
            while self._idle:
                process = self._idle.pop()
                if process.handle.exitcode is None:
                    self._running.add(process)
                    return process
        return None

    def _start(self) -> Tuple[_EvaluationProcess, List[str]]:
        with self._lock:
            process = _EvaluationProcess(
                self._start_arguments, self._config.memory_limit_mb, self._generation
            )
            self._running.add(process)
        try:
            return process, _result(process.receive())
        except BaseException:
            self._discard(process)
            raise

    def _run(
        self, process: _EvaluationProcess, stage: str, program_path: str, timeout: float
    ) -> Any:
        try:
            reply = process.request(stage, program_path, timeout)
        except BaseException:
            self._discard(process)
            raise
        self._keep(process)
        return _result(reply)

    def _keep(self, process: _EvaluationProcess) -> None:
        with self._lock:
            if process.generation == self._generation:
                self._running.discard(process)
                self._idle.append(process)
                return
        self._discard(process)

    def _discard(self, process: _EvaluationProcess) -> None:
        process.stop()
        with self._lock:
            self._running.discard(process)
