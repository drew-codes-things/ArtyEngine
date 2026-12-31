import ctypes
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import stand_in_runtime
from arty_engine import processgroup
from arty_engine.processgroup import JobLimits, ProcessGroup
from stand_in_runtime import is_gone, is_listening, kills_take_half_a_second


def one_that_leaves_a_child() -> tuple[ProcessGroup, int]:
    leaves_a_child = "import subprocess, sys; print(subprocess.Popen([sys.executable, sys.argv[1], 'child'], text=True, " \
                     "stdout=subprocess.PIPE).stdout.readline())"
    process = ProcessGroup([sys.executable, "-c", leaves_a_child, stand_in_runtime.__file__], stdout=subprocess.PIPE,
                           text=True, start_new_session=True)
    port = int(process.stdout.readline())
    process.stdout.close()
    return process, port


def test_what_a_program_leaves_running_ends_when_it_ends_itself():
    process, port = one_that_leaves_a_child()
    assert process.wait(30) == 0 and is_gone(port)


ON_LINUX = pytest.mark.skipif(os.name == "nt", reason="Windows ends the processes through a job object")


@ON_LINUX
def test_a_wait_ends_only_when_the_last_process_of_the_group_is_gone(monkeypatch):
    process, port = one_that_leaves_a_child()
    kills_take_half_a_second(monkeypatch)
    assert process.wait(30) == 0 and not is_listening(port)


@ON_LINUX
def test_a_group_that_does_not_end_is_waited_for_once_up_to_the_limit_and_named_in_the_log(monkeypatch, caplog):
    monkeypatch.setattr(processgroup, "GROUP_END_LIMIT_SECONDS", 0.5)
    process, port = one_that_leaves_a_child()
    killpg = os.killpg
    monkeypatch.setattr(os, "killpg", lambda group, number: number == signal.SIGKILL or killpg(group, number))
    try:
        began = time.monotonic()
        assert process.wait(30) == 0 and process.wait(30) == 0
        assert 0.5 <= time.monotonic() - began < 10 and is_listening(port)
        assert caplog.text.count(f"process group {process.pid} still runs 0.5 s after it was ended") == 1
    finally:
        killpg(process.pid, signal.SIGKILL)


@ON_LINUX
def test_a_look_at_a_group_never_waits_for_its_end(monkeypatch):
    monkeypatch.setattr(processgroup, "GROUP_END_LIMIT_SECONDS", 60)
    process, port = one_that_leaves_a_child()
    killpg = os.killpg
    monkeypatch.setattr(os, "killpg", lambda group, number: number == signal.SIGKILL or killpg(group, number))
    try:
        ends = time.monotonic() + 30
        while process.poll() is None and time.monotonic() < ends:
            time.sleep(0.01)
        assert process.returncode == 0 and time.monotonic() < ends and is_listening(port)
    finally:
        killpg(process.pid, signal.SIGKILL)


LEAVES_AN_ENDED_CHILD = """
import os, time
group, (told, tells) = os.getpid(), os.pipe()
if os.fork():
    os.read(told, 1)
    os._exit(0)
os.setpgid(0, 0)
child = os.fork()
if not child:
    os.setpgid(0, group)
    os._exit(0)
os.waitid(os.P_PID, child, os.WEXITED | os.WNOWAIT)
print(os.getpid(), flush=True)
os.write(tells, b"1")
time.sleep(60)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_an_ended_process_that_nobody_collected_is_not_waited_for(monkeypatch, caplog):
    monkeypatch.setattr(processgroup, "GROUP_END_LIMIT_SECONDS", 20)
    process = ProcessGroup([sys.executable, "-c", LEAVES_AN_ENDED_CHILD], stdout=subprocess.PIPE, text=True, start_new_session=True)
    does_not_collect = int(process.stdout.readline())
    process.stdout.close()
    try:
        began = time.monotonic()
        assert process.wait(30) == 0 and time.monotonic() - began < 10
        os.killpg(process.pid, 0)
        assert caplog.text == ""
    finally:
        os.kill(does_not_collect, signal.SIGKILL)


ENGINE = """
import subprocess, sys, time
from arty_engine.processgroup import ProcessGroup
process = ProcessGroup([sys.executable, sys.argv[1], "child"], stdout=subprocess.PIPE, start_new_session=True)
print(int(process.stdout.readline()), process.pid, process.guard.pid, flush=True)
time.sleep(60)
"""


@ON_LINUX
@pytest.mark.parametrize("with_its_group", [False, True], ids=["alone", "with its group"])
def test_a_killed_engine_takes_its_runtime_with_it(with_its_group):
    engine = subprocess.Popen([sys.executable, "-c", ENGINE, stand_in_runtime.__file__], stdout=subprocess.PIPE, text=True,
                              cwd=Path(processgroup.__file__).parents[1], start_new_session=True)
    port, group, _ = map(int, engine.stdout.readline().split())
    engine.stdout.close()
    assert is_listening(port)
    os.killpg(engine.pid, signal.SIGKILL) if with_its_group else engine.kill()
    engine.wait(10)
    try:
        assert is_gone(port)
    finally:
        try:
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass


@ON_LINUX
def test_the_guard_ends_with_the_process_and_also_when_nothing_could_start(monkeypatch):
    process = ProcessGroup([sys.executable, "-c", ""], start_new_session=True)
    assert process.guard.poll() is None and process.wait(30) == 0 and process.guard.returncode is not None
    guards, start_guard = [], processgroup.start_guard
    monkeypatch.setattr(processgroup, "start_guard", lambda: guards.append(start_guard()) or guards[-1])
    with pytest.raises(FileNotFoundError):
        ProcessGroup(["/there/is/no/such/program"], start_new_session=True)
    assert guards[0].returncode is not None


@ON_LINUX
def test_the_guard_leaves_a_later_group_with_the_same_number_alone(monkeypatch):
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True) as later:
        tell_guard = ProcessGroup._tell_guard
        monkeypatch.setattr(ProcessGroup, "_tell_guard", lambda process, words: tell_guard(
            process, b"%d\n" % later.pid if words == b"%d\n" % process.pid else words))
        process = ProcessGroup([sys.executable, "-c", ""], start_new_session=True)
        assert process.wait(30) == 0 and process.guard.returncode is not None
        try:
            with pytest.raises(subprocess.TimeoutExpired):
                later.wait(0.5)
        finally:
            later.kill()


@ON_LINUX
def test_a_group_that_has_ended_gets_no_signal(monkeypatch):
    process = ProcessGroup([sys.executable, "-c", ""], start_new_session=True)
    assert process.wait(30) == 0
    signalled = []
    monkeypatch.setattr(os, "killpg", lambda group, number: signalled.append((group, number)))
    process.terminate()
    process.kill()
    assert signalled == []


@pytest.mark.parametrize("state, group, threads, expected", [("S", 7, 1, True), ("Z", 7, 1, False), ("Z", 7, 2, True), ("S", 8, 1, False)])
def test_a_process_runs_until_its_last_thread_has_ended(tmp_path, state, group, threads, expected):
    (tmp_path / "stat").write_text(f"41 (a (name) 1) {state} 1 {group}{' 0' * 14} {threads} 0 0")
    assert processgroup.runs_in(7, tmp_path / "stat") is expected


class StandInKernel:
    def __init__(self, refused: str = ""):
        self.refused, self.calls, self.flags = refused, [], None

    def __getattr__(self, name):
        def call(*arguments):
            self.calls.append(name)
            if name == "SetInformationJobObject":
                assert arguments[1] == 9 and arguments[3] == ctypes.sizeof(JobLimits)
                self.flags = arguments[2]._obj.basic.flags
            return 0 if name == self.refused else 7
        return call


def test_a_windows_job_ends_its_processes_when_its_last_handle_closes(monkeypatch):
    kernel = StandInKernel()
    monkeypatch.setattr(processgroup, "windows_kernel", lambda: kernel)
    assert processgroup.new_job(SimpleNamespace(_handle=5)).value == 7 and kernel.flags == 0x2000
    assert kernel.calls == ["CreateJobObjectW", "SetInformationJobObject", "AssignProcessToJobObject"]


@pytest.mark.parametrize("refused", ["SetInformationJobObject", "AssignProcessToJobObject"])
def test_a_windows_job_that_cannot_be_set_up_is_closed_and_reported(monkeypatch, refused):
    kernel = StandInKernel(refused)
    monkeypatch.setattr(processgroup, "windows_kernel", lambda: kernel)
    monkeypatch.setattr(ctypes, "WinError", OSError, raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5, raising=False)
    with pytest.raises(OSError):
        processgroup.new_job(SimpleNamespace(_handle=5))
    assert kernel.calls[-1] == "CloseHandle"


@pytest.mark.skipif(ctypes.sizeof(ctypes.c_void_p) != 8, reason="the sizes of 64-bit Windows")
def test_the_job_limits_have_the_layout_windows_expects():
    assert ctypes.sizeof(JobLimits) == 144 and JobLimits.basic.offset + processgroup.BasicLimits.flags.offset == 16
