import ctypes
import os
import signal
import subprocess
import threading


def windows_kernel():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = ctypes.c_void_p
    return kernel


def new_job(process: subprocess.Popen) -> ctypes.c_void_p:
    kernel = windows_kernel()
    job = ctypes.c_void_p(kernel.CreateJobObjectW(None, None))
    if not job or not kernel.AssignProcessToJobObject(job, ctypes.c_void_p(int(process._handle))):
        raise ctypes.WinError(ctypes.get_last_error())
    return job


class ProcessGroup(subprocess.Popen):
    def __init__(self, arguments, **options):
        self.ending = threading.Lock()
        self.has_ended = False
        self.job = None
        super().__init__(arguments, **options)
        if os.name == "nt":
            try:
                self.job = new_job(self)
            except OSError:
                super().kill()
                raise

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
            else:
                kernel = windows_kernel()
                kernel.TerminateJobObject(self.job, 1)
                kernel.CloseHandle(self.job)
            self.has_ended = True

    def poll(self):
        code = super().poll()
        if code is not None:
            self._end_the_rest()
        return code

    def wait(self, timeout=None):
        code = super().wait(timeout)
        self._end_the_rest()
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
