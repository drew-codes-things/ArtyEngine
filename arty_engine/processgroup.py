import ctypes
import logging
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

log = logging.getLogger("arty-engine.runner")

CLOSE_ENDS_ALL = 0x2000
EXTENDED_LIMITS = 9
GUARD = ("/bin/sh", "-c", 'read -r group && ! read -r ended && kill -KILL "-$group"')
HAS_ENDED = b"ended\n"
GROUP_END_LIMIT_SECONDS = 2
GROUP_END_POLL_SECONDS = 0.01
PROCESSES = Path("/proc")
STATE, GROUP, THREADS = 0, 2, 17
ENDED_STATES = ("Z", "X")


class BasicLimits(ctypes.Structure):
    _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64), ("flags", ctypes.c_uint32),
                ("least_working_set", ctypes.c_size_t), ("most_working_set", ctypes.c_size_t), ("most_processes", ctypes.c_uint32),
                ("affinity", ctypes.c_size_t), ("priority", ctypes.c_uint32), ("scheduling", ctypes.c_uint32)]


class JobLimits(ctypes.Structure):
    _fields_ = [("basic", BasicLimits), ("io_counters", ctypes.c_uint64 * 6), ("process_memory", ctypes.c_size_t),
                ("job_memory", ctypes.c_size_t), ("peak_process_memory", ctypes.c_size_t), ("peak_job_memory", ctypes.c_size_t)]


def windows_kernel():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = ctypes.c_void_p
    return kernel


def new_job(process: subprocess.Popen) -> ctypes.c_void_p:
    kernel = windows_kernel()
    job = ctypes.c_void_p(kernel.CreateJobObjectW(None, None))
    limits = JobLimits(basic=BasicLimits(flags=CLOSE_ENDS_ALL))
    if job and kernel.SetInformationJobObject(job, EXTENDED_LIMITS, ctypes.byref(limits), ctypes.sizeof(limits)) \
            and kernel.AssignProcessToJobObject(job, ctypes.c_void_p(int(process._handle))):
        return job
    problem = ctypes.WinError(ctypes.get_last_error())
    if job:
        kernel.CloseHandle(job)
    raise problem


def start_guard() -> subprocess.Popen:
    return subprocess.Popen(GUARD, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, bufsize=0, env={},
                            cwd="/", start_new_session=True)


def runs_in(group: int, stat: Path) -> bool:
    try:
        fields = stat.read_text(errors="replace").rpartition(")")[2].split()
    except OSError:
        return False
    return int(fields[GROUP]) == group and (fields[STATE] not in ENDED_STATES or int(fields[THREADS]) > 1)


def still_runs(group: int) -> bool:
    try:
        os.killpg(group, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return not PROCESSES.is_dir() or any(runs_in(group, stat) for stat in PROCESSES.glob("[0-9]*/stat"))


class ProcessGroup(subprocess.Popen):
    def __init__(self, arguments, **options):
        self.ending = threading.Lock()
        self.has_ended = False
        self.ended_at = 0.0
        self.waiting = threading.Lock()
        self.has_been_waited_for = False
        self.job = None
        self.guard = None if os.name == "nt" else start_guard()
        try:
            super().__init__(arguments, **options)
        except BaseException:
            self._dismiss_guard()
            raise
        if self.guard:
            self._tell_guard(b"%d\n" % self.pid)
        else:
            try:
                self.job = new_job(self)
            except OSError:
                super().kill()
                raise

    def _tell_guard(self, words: bytes) -> None:
        try:
            self.guard.stdin.write(words)
        except OSError:
            log.warning("the guard of process %d is gone, so it outlives an engine that is killed", self.pid)

    def _dismiss_guard(self) -> None:
        if self.guard:
            self.guard.stdin.close()
            self.guard.wait()

    def _signal(self, number: int) -> None:
        if self.has_ended:
            return
        try:
            os.killpg(self.pid, number)
        except (ProcessLookupError, PermissionError):
            pass

    def _end_the_rest(self) -> None:
        with self.ending:
            if self.has_ended:
                return
            if self.job is None:
                self._signal(signal.SIGKILL)
                self._tell_guard(HAS_ENDED)
                self._dismiss_guard()
            else:
                kernel = windows_kernel()
                kernel.TerminateJobObject(self.job, 1)
                kernel.CloseHandle(self.job)
            self.has_ended = True
            self.ended_at = time.monotonic()

    def _wait_for_the_rest(self) -> None:
        with self.waiting:
            if self.has_been_waited_for or self.job is not None:
                return
            while still_runs(self.pid):
                if time.monotonic() - self.ended_at >= GROUP_END_LIMIT_SECONDS:
                    log.warning("process group %d still runs %g s after it was ended, so its memory may still be in use", self.pid,
                                GROUP_END_LIMIT_SECONDS)
                    break
                time.sleep(GROUP_END_POLL_SECONDS)
            self.has_been_waited_for = True

    def poll(self):
        code = super().poll()
        if code is not None:
            self._end_the_rest()
        return code

    def wait(self, timeout=None):
        code = super().wait(timeout)
        self._end_the_rest()
        self._wait_for_the_rest()
        return code

    def terminate(self) -> None:
        if self.job is None:
            self._signal(signal.SIGTERM)
        else:
            self._end_the_rest()

    def kill(self) -> None:
        if self.job is None:
            self._signal(signal.SIGKILL)
        else:
            self._end_the_rest()
