import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from arty_engine import runner
from arty_engine.config import Config
from arty_engine.runner import LoadAborted, RunnerPool
from arty_engine.store import ModelStore
from fake_store import build_store
from standalone_engine import STAND_IN, StandaloneEngine

REPO = Path(__file__).resolve().parents[1]
START_TIMEOUT_SECONDS = 20


@pytest.mark.parametrize("stopping_signal", [signal.SIGTERM, signal.SIGINT])
def test_a_stopping_signal_stops_the_engine_through_its_cleanup(tmp_path, stopping_signal):
    config = tmp_path / "engine.json"
    config.write_text(json.dumps({"listen": "127.0.0.1:0", "store": str(tmp_path / "own"),
                                  "model_roots": [str(build_store(tmp_path / "other"))],
                                  "runner_binary": "/nonexistent/server", "state_dir": str(tmp_path / "state")}))
    engine = subprocess.Popen([sys.executable, "-m", "arty_engine", "--config", str(config)], cwd=REPO,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.monotonic() + START_TIMEOUT_SECONDS
        while "VRAM budget" not in engine.stdout.readline():
            assert time.monotonic() < deadline and engine.poll() is None, "engine did not start"
        engine.send_signal(stopping_signal)
        output, _ = engine.communicate(timeout=START_TIMEOUT_SECONDS)
    finally:
        if engine.poll() is None:
            engine.kill()
    assert engine.returncode == 0
    assert "stopping" in output and "Traceback" not in output


def test_an_engine_with_no_models_says_so_and_points_at_the_migration_tool(tmp_path):
    config = tmp_path / "engine.json"
    config.write_text(json.dumps({"listen": "127.0.0.1:0", "store": str(tmp_path / "own"), "model_roots": [str(tmp_path / "old")],
                                  "runner_binary": "/nonexistent/server", "state_dir": str(tmp_path / "state")}))
    engine = subprocess.Popen([sys.executable, "-m", "arty_engine", "--config", str(config)], cwd=REPO,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.monotonic() + START_TIMEOUT_SECONDS
        startup = [engine.stdout.readline()]
        while "VRAM budget" not in startup[-1]:
            assert time.monotonic() < deadline and engine.poll() is None, "engine did not start"
            startup.append(engine.stdout.readline())
        engine.send_signal(signal.SIGTERM)
        engine.communicate(timeout=START_TIMEOUT_SECONDS)
    finally:
        if engine.poll() is None:
            engine.kill()
    warning = "".join(line for line in startup if "no models" in line)
    assert "tools/migrate_store.py" in warning and str(tmp_path / "old") in warning


def test_an_old_layout_root_beside_a_store_with_models_is_named_at_startup(tmp_path):
    old = tmp_path / "old"
    (old / "manifests-v2" / "host" / "library" / "m").mkdir(parents=True)
    (old / "blobs").mkdir()
    config = tmp_path / "engine.json"
    config.write_text(json.dumps({"listen": "127.0.0.1:0", "store": str(build_store(tmp_path / "own")), "model_roots": [str(old)],
                                  "runner_binary": "/nonexistent/server", "state_dir": str(tmp_path / "state")}))
    engine = subprocess.Popen([sys.executable, "-m", "arty_engine", "--config", str(config)], cwd=REPO,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.monotonic() + START_TIMEOUT_SECONDS
        startup = [engine.stdout.readline()]
        while "VRAM budget" not in startup[-1]:
            assert time.monotonic() < deadline and engine.poll() is None, "engine did not start"
            startup.append(engine.stdout.readline())
        engine.send_signal(signal.SIGTERM)
        engine.communicate(timeout=START_TIMEOUT_SECONDS)
    finally:
        if engine.poll() is None:
            engine.kill()
    warning = "".join(line for line in startup if "older layout" in line)
    assert str(old) in warning and "tools/migrate_store.py" in warning


def startup_lines(tmp_path, **settings) -> list[str]:
    config = tmp_path / "engine.json"
    config.write_text(json.dumps({"listen": "127.0.0.1:0", "store": str(build_store(tmp_path / "own")),
                                  "runner_binary": "/nonexistent/server", "state_dir": str(tmp_path / "state"), **settings}))
    engine = subprocess.Popen([sys.executable, "-m", "arty_engine", "--config", str(config)], cwd=REPO,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.monotonic() + START_TIMEOUT_SECONDS
        startup = [engine.stdout.readline()]
        while "VRAM budget" not in startup[-1]:
            assert time.monotonic() < deadline and engine.poll() is None, "engine did not start"
            startup.append(engine.stdout.readline())
        engine.send_signal(signal.SIGTERM)
        engine.communicate(timeout=START_TIMEOUT_SECONDS)
    finally:
        if engine.poll() is None:
            engine.kill()
    return startup


def test_the_chosen_backend_is_logged_once_at_start(tmp_path):
    runtimes = {"vulkan": {"runner_binary": "/nonexistent/vulkan/server"}}
    startup = startup_lines(tmp_path, gpu_backend="vulkan", runtimes=runtimes)
    chosen = [line for line in startup if "GPU backend" in line]
    assert len(chosen) == 1
    assert "GPU backend vulkan (set in the config), model runner /nonexistent/vulkan/server" in chosen[0]
    assert "model runner /nonexistent/vulkan/server, VRAM budget" in startup[-1]


def test_the_cpu_backend_logs_that_card_memory_is_not_read(tmp_path):
    chosen = [line for line in startup_lines(tmp_path, gpu_backend="cpu") if "GPU backend" in line]
    assert len(chosen) == 1 and "GPU backend cpu (set in the config)" in chosen[0] and "card memory not readable" in chosen[0]


def test_a_sigterm_during_the_start_lines_still_runs_the_cleanup(tmp_path):
    tools = tmp_path / "bin"
    tools.mkdir()
    slow_tool = tools / "amd-smi"
    slow_tool.write_text("#!/bin/sh\nsleep 5\n")
    slow_tool.chmod(0o755)
    config = tmp_path / "engine.json"
    config.write_text(json.dumps({"listen": "127.0.0.1:0", "store": str(tmp_path / "empty"), "gpu_backend": "rocm",
                                  "runner_binary": "/nonexistent/server", "state_dir": str(tmp_path / "state")}))
    environment = {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}"}
    engine = subprocess.Popen([sys.executable, "-m", "arty_engine", "--config", str(config)], cwd=REPO, env=environment,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        first = engine.stdout.readline()
        assert "no models found" in first, first
        engine.send_signal(signal.SIGTERM)
        output, _ = engine.communicate(timeout=START_TIMEOUT_SECONDS)
    finally:
        if engine.poll() is None:
            engine.kill()
    assert engine.returncode == 0
    assert "stopping" in output


SLOW_TO_STOP = STAND_IN.replace("import sys\n", """import os
import signal
import sys
asked = os.path.join(os.path.dirname(os.path.abspath(__file__)), "asked-to-stop")
signal.signal(signal.SIGTERM, lambda *_: open(asked, "w").write(str(os.getpid())))
""", 1).replace("time.sleep(120)", "ends = time.monotonic() + 120\nwhile time.monotonic() < ends:\n    time.sleep(1)")


def is_running(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return False


def wait_until(is_true) -> None:
    ends = time.monotonic() + START_TIMEOUT_SECONDS
    while not is_true():
        assert time.monotonic() < ends
        time.sleep(0.02)


@pytest.mark.parametrize("later_signals", [1, 2])
@pytest.mark.parametrize("stopping_signal", [signal.SIGTERM, signal.SIGINT])
def test_a_second_signal_ends_a_runtime_that_is_slow_to_stop(tmp_path, stopping_signal, later_signals):
    engine = StandaloneEngine(tmp_path)
    engine.runtime_folder.mkdir()
    server, asked = engine.runtime_folder / "server", engine.runtime_folder / "asked-to-stop"
    server.write_text(SLOW_TO_STOP)
    server.chmod(0o755)
    try:
        engine.start()
        engine.add_models()
        engine.ask("/api/generate", {"model": "chatty", "keep_alive": -1})
        engine.process.send_signal(stopping_signal)
        wait_until(lambda: asked.exists() and asked.read_text())
        began = time.monotonic()
        for _ in range(later_signals):
            engine.process.send_signal(stopping_signal)
            time.sleep(0.02)
        engine.process.wait(START_TIMEOUT_SECONDS)
        took = time.monotonic() - began
        left = is_running(int(asked.read_text()))
    finally:
        engine.process.kill()
        engine.process.wait()
        if asked.exists() and is_running(int(asked.read_text())):
            os.kill(int(asked.read_text()), signal.SIGKILL)
    assert not left and engine.process.returncode == 0 and took < runner.STOP_GRACE_SECONDS / 2, engine.log.read_text()


STARTS_LISTENING_LATE = """import sys, time
from arty_engine import cli, server
server.EngineServer.__init__ = lambda *_: [time.sleep(0.05) for _ in range(2400)]
sys.argv[0] = "arty-engine"
cli.entry()
"""
WRITES_ITS_NUMBER = STAND_IN.replace("import sys\n", """import os
import sys
if sys.argv[1:] != ["--version"]:
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "started"), "w") as started:
        started.write(str(os.getpid()))
""", 1)


@pytest.mark.parametrize("stopping_signal, drain_seconds", [(signal.SIGTERM, 0), (signal.SIGINT, 0), (signal.SIGTERM, 5)])
def test_a_signal_before_the_engine_listens_ends_the_runtime_of_the_main_model(tmp_path, stopping_signal, drain_seconds):
    engine = StandaloneEngine(tmp_path)
    engine.runtime_folder.mkdir()
    server, started = engine.runtime_folder / "server", engine.runtime_folder / "started"
    server.write_text(WRITES_ITS_NUMBER)
    server.chmod(0o755)
    engine.start()
    try:
        engine.add_models()
    finally:
        engine.stop()
    engine.write_settings(main_model="chatty", drain_seconds=drain_seconds)
    with open(engine.log, "w") as log:
        late = subprocess.Popen([sys.executable, "-c", STARTS_LISTENING_LATE, "--config", str(engine.settings_file)], cwd=REPO,
                                env=engine.environment, stdout=log, stderr=subprocess.STDOUT)
    try:
        wait_until(lambda: started.exists() and started.read_text())
        late.send_signal(stopping_signal)
        late.wait(START_TIMEOUT_SECONDS)
        left = is_running(int(started.read_text()))
    finally:
        late.kill()
        late.wait()
        if started.exists() and is_running(int(started.read_text())):
            os.kill(int(started.read_text()), signal.SIGKILL)
    assert not left and late.returncode == 0, engine.log.read_text()


STOPPED_AS_THE_MAIN_MODEL_STARTS = """import os, signal, sys
from arty_engine import cli, warm
warm.WarmKeeper.start = lambda _: os.kill(os.getpid(), signal.SIGTERM)
sys.argv[0] = "arty-engine"
cli.entry()
"""


def test_the_engine_takes_signals_before_the_main_model_starts_to_load(tmp_path):
    engine = StandaloneEngine(tmp_path)
    engine.write_settings()
    stopped = subprocess.run([sys.executable, "-c", STOPPED_AS_THE_MAIN_MODEL_STARTS, "--config", str(engine.settings_file)], cwd=REPO,
                             env=engine.environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=START_TIMEOUT_SECONDS)
    assert stopped.returncode == 0 and "arty-engine stopping" in stopped.stdout, stopped.stdout


class SlowToStop:
    def __init__(self, arguments, **_):
        self.pid, self.returncode, self.asked, self.times_asked = 1, None, threading.Event(), 0

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is None:
            time.sleep(timeout)
            raise subprocess.TimeoutExpired("server", timeout)
        return self.returncode

    def terminate(self):
        self.times_asked += 1
        self.asked.set()

    def kill(self):
        self.returncode = -signal.SIGKILL


def pool_starting(tmp_path, launcher):
    config = Config(store=str(build_store(tmp_path / "own")), state_dir=str(tmp_path / "state"), runner_binary="/nonexistent/server")
    pool = RunnerPool(config, ModelStore(config.roots), launcher=launcher, memory=lambda: None)
    return pool, pool.plan(pool.store.get("qwen3:14b"), 1024)


def in_a_thread(work, *arguments) -> threading.Thread:
    thread = threading.Thread(target=work, args=arguments, daemon=True)
    thread.start()
    return thread


def launch_until_aborted(pool, plan) -> None:
    with pytest.raises(LoadAborted):
        pool._launch(plan, 0)


def test_a_stop_also_ends_a_runtime_that_another_thread_is_ending(tmp_path, monkeypatch):
    launched = []
    pool, plan = pool_starting(tmp_path, lambda *arguments, **options: launched.append(SlowToStop(*arguments)) or launched[-1])
    monkeypatch.setattr(runner, "start_scrubbed_log", lambda *_: None)
    monkeypatch.setattr(pool, "_wait_until_ready", lambda *_: None)
    ending = in_a_thread(pool._stop, pool._launch(plan, 0))
    assert launched[0].asked.wait(START_TIMEOUT_SECONDS)
    pool.stop_signals.is_urgent = True
    pool.shutdown()
    assert launched[0].returncode == -signal.SIGKILL
    ending.join(START_TIMEOUT_SECONDS)


def test_a_runtime_that_its_loader_and_the_stop_both_end_is_asked_once(tmp_path, monkeypatch):
    launched = []
    pool, plan = pool_starting(tmp_path, lambda *arguments, **options: launched.append(SlowToStop(*arguments)) or launched[-1])
    monkeypatch.setattr(runner, "start_scrubbed_log", lambda *_: None)
    loading = in_a_thread(launch_until_aborted, pool, plan)
    wait_until(lambda: launched and pool.loading)
    stopping = in_a_thread(pool.shutdown)
    assert launched[0].asked.wait(START_TIMEOUT_SECONDS)
    time.sleep(1)
    assert loading.is_alive() and stopping.is_alive() and launched[0].times_asked == 1
    pool.stop_signals.is_urgent = True
    for ending in (loading, stopping):
        ending.join(START_TIMEOUT_SECONDS)
        assert not ending.is_alive()
    assert launched[0].times_asked == 1 and launched[0].returncode == -signal.SIGKILL


def test_a_stop_waits_for_a_runtime_that_is_just_being_started(tmp_path, monkeypatch):
    starts, may_start, launched = threading.Event(), threading.Event(), []

    def launcher(*arguments, **options):
        starts.set()
        may_start.wait(START_TIMEOUT_SECONDS)
        launched.append(SlowToStop(*arguments))
        return launched[-1]
    pool, plan = pool_starting(tmp_path, launcher)
    monkeypatch.setattr(runner, "start_scrubbed_log", lambda *_: time.sleep(1))
    loading = in_a_thread(launch_until_aborted, pool, plan)
    assert starts.wait(START_TIMEOUT_SECONDS)
    pool.stop_signals.is_urgent = True
    stopping = in_a_thread(pool.shutdown)
    wait_until(lambda: pool.closing)
    may_start.set()
    stopping.join(START_TIMEOUT_SECONDS)
    assert launched and launched[0].returncode == -signal.SIGKILL
    loading.join(START_TIMEOUT_SECONDS)


def test_a_second_signal_ends_the_wait_for_answers(tmp_path):
    pool, plan = pool_starting(tmp_path, SlowToStop)
    answering = runner.Runner(plan=plan, port=0, process=SlowToStop([]), estimate_mb=0, in_flight=1)
    pool.runners[answering.name] = answering
    waiting = in_a_thread(pool.drain, 600)
    wait_until(lambda: pool.closing)
    pool.stop_signals.is_urgent = True
    waiting.join(START_TIMEOUT_SECONDS)
    assert not waiting.is_alive() and answering.cancelled
