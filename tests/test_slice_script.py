import json
import os
import pty
import signal
import subprocess
import sys
import termios
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SLICE_SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "container" / "slice.sh"
SCRIPT_TIMEOUT_SECONDS = 60
NOT_CONFIGURED = 5


class Recorder:
    def __init__(self):
        self.events = []
        self.lock = threading.Lock()
        self.controller_status = 200
        self.busy_waits = 0

    def add(self, role, method, path, body):
        with self.lock:
            self.events.append((role, method, path, body))

    def calls(self, role=None):
        return [(method, path, body) for event_role, method, path, body in self.events if role in (None, event_role)]


def serve(recorder, role):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _answer(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            recorder.add(role, "GET", self.path, None)
            self._answer(200, {"models": [{"name": "qwen3:14b"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            recorder.add(role, "POST", self.path, body)
            time.sleep(recorder.busy_waits if self.path == "/busy" else 0)
            status = recorder.controller_status if role == "controller" else 200
            self._answer(status, {"ok": status == 200})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def slice_world(tmp_path):
    recorder = Recorder()
    servers = {role: serve(recorder, role) for role in ("engine", "controller")}
    environment = {**os.environ,
                   "SLICE_LOCK": str(tmp_path / "gpu-lock"),
                   "SLICE_ENGINE_PORT": str(servers["engine"].server_port),
                   "SLICE_CONTROLLER": f"http://127.0.0.1:{servers['controller'].server_port}",
                   "SLICE_WORK_DIR": str(tmp_path),
                   "ARTY_ENGINE_SITE": str(tmp_path / "site.env")}
    yield recorder, environment, tmp_path
    for server in servers.values():
        server.shutdown()


def run_slice(environment, *command):
    return subprocess.run(["bash", str(SLICE_SCRIPT), *command], env=environment, capture_output=True, text=True,
                          timeout=SCRIPT_TIMEOUT_SECONDS)


def marker_command(environment):
    controller = environment["SLICE_CONTROLLER"]
    return ["curl", "-s", "-o", "/dev/null", "-d", "{}", f"{controller}/bench-ran"]


def test_a_slice_holds_training_off_from_before_the_unload_until_after_the_reload(slice_world):
    recorder, environment, folder = slice_world
    (folder / "site.env").write_text("ARTY_MAIN_MODEL=big-main:35b\n")
    finished = run_slice(environment, *marker_command(environment))
    assert finished.returncode == 0, finished.stdout + finished.stderr
    controller_paths = [path for _, path, _ in recorder.calls("controller")]
    assert controller_paths == ["/busy", "/bench-ran", "/done"]
    busy, _, done = recorder.calls("controller")
    assert busy[2]["id"] == done[2]["id"] and busy[2]["id"].startswith("slice-")
    events = recorder.events
    first_unload = next(index for index, event in enumerate(events) if event[3] and event[3].get("keep_alive") == 0)
    reload = next(index for index, event in enumerate(events)
                  if event[0] == "engine" and event[3] and "keep_alive" not in event[3])
    assert events.index(("controller", "POST", "/busy", busy[2])) < first_unload
    assert reload < events.index(("controller", "POST", "/done", done[2]))
    assert not (folder / "gpu-lock").exists()


def test_a_slice_does_not_run_when_the_controller_does_not_hand_over_the_gpu(slice_world):
    recorder, environment, folder = slice_world
    recorder.controller_status = 503
    finished = run_slice(environment, *marker_command(environment))
    assert finished.returncode == 4
    assert recorder.calls("engine") == []
    assert [path for _, path, _ in recorder.calls("controller")] == ["/busy"]
    assert not (folder / "gpu-lock").exists()


def test_a_slice_can_skip_the_controller_on_purpose(slice_world):
    recorder, environment, folder = slice_world
    environment["SLICE_CONTROLLER"] = "none"
    finished = run_slice(environment, "true")
    assert finished.returncode == 0, finished.stdout + finished.stderr
    assert recorder.calls("controller") == []
    assert not (folder / "gpu-lock").exists()


def fake_systemctl(folder):
    bin_dir = folder / "bin"
    bin_dir.mkdir()
    script = bin_dir / "systemctl"
    script.write_text(f'#!/bin/sh\necho "$@" >> {folder / "systemctl.log"}\nexit 0\n')
    script.chmod(0o755)
    return bin_dir


def test_a_slice_stops_the_bench_engine_it_leaves_behind(slice_world):
    recorder, environment, folder = slice_world
    environment["PATH"] = f"{fake_systemctl(folder)}:{environment['PATH']}"
    finished = run_slice(environment, "true")
    assert finished.returncode == 0, finished.stdout + finished.stderr
    assert "stop arty-engine-test" in (folder / "systemctl.log").read_text().splitlines()


def test_a_slice_says_nothing_about_a_port_nobody_listens_on(slice_world):
    recorder, environment, folder = slice_world
    environment["SLICE_ENGINE_PORT"] = "9"
    finished = run_slice(environment, "true")
    assert finished.returncode == 0, finished.stdout + finished.stderr
    assert "Traceback" not in finished.stdout + finished.stderr


def test_a_slice_reads_the_controller_from_the_site_file(slice_world):
    recorder, environment, folder = slice_world
    (folder / "site.env").write_text(f"ARTY_CONTROLLER_URL={environment.pop('SLICE_CONTROLLER')}\n")
    finished = run_slice(environment, "true")
    assert finished.returncode == 0, finished.stdout + finished.stderr
    assert [path for _, path, _ in recorder.calls("controller")] == ["/busy", "/done"]


def test_a_slice_with_no_controller_setting_runs_nothing(slice_world):
    recorder, environment, folder = slice_world
    del environment["SLICE_CONTROLLER"]
    finished = run_slice(environment, "true")
    assert finished.returncode == NOT_CONFIGURED
    assert "ARTY_CONTROLLER_URL" in finished.stderr
    assert recorder.events == []
    assert not (folder / "gpu-lock").exists()


def test_the_settings_are_shown_without_taking_the_gpu(slice_world):
    recorder, environment, folder = slice_world
    finished = run_slice(environment, "--show-settings")
    assert finished.returncode == 0, finished.stdout + finished.stderr
    assert f"controller: {environment['SLICE_CONTROLLER']}" in finished.stdout.splitlines()
    assert f"lock: {folder / 'gpu-lock'}" in finished.stdout.splitlines()
    assert recorder.events == []
    assert not (folder / "gpu-lock").exists()


def test_a_slice_puts_back_the_main_model_the_site_names(slice_world):
    recorder, environment, folder = slice_world
    (folder / "site.env").write_text("ARTY_MAIN_MODEL=looker-v2:9b\n")
    finished = run_slice(environment, "true")
    assert finished.returncode == 0, finished.stdout + finished.stderr
    reloads = [body for method, path, body in recorder.calls("engine") if body and "keep_alive" not in body]
    assert reloads == [{"model": "looker-v2:9b"}]


def test_a_slice_without_a_main_model_setting_reloads_no_model_at_all(slice_world):
    recorder, environment, folder = slice_world
    finished = run_slice(environment, "true")
    assert finished.returncode == 0, finished.stdout + finished.stderr
    reloads = [body for method, path, body in recorder.calls("engine") if body and "keep_alive" not in body]
    assert reloads == [] and "qwen3:14b" not in finished.stdout
    assert "no ARTY_MAIN_MODEL" in finished.stdout


def test_show_settings_names_the_engine_and_reload_ports(slice_world):
    recorder, environment, folder = slice_world
    shown = run_slice(environment, "--show-settings")
    assert f"engine port: {environment['SLICE_ENGINE_PORT']}" in shown.stdout.splitlines()
    assert f"reload port: {environment['SLICE_ENGINE_PORT']}" in shown.stdout.splitlines()


STEP = """import os, signal, subprocess, sys, time, urllib.request
def tell(what):
    urllib.request.urlopen(urllib.request.Request(os.environ["SLICE_CONTROLLER"] + what, data=b"{}"), timeout=10).close()
def end(number, frame):
    tell("/asked-to-stop")
    time.sleep(2)
    tell("/step-ended")
    sys.exit(3)
for number in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
    signal.signal(number, end)
tell("/step-started")
time.sleep(60)
"""
LEFT_BEHIND = """import os, subprocess, sys
child = "import os, time, urllib.request; time.sleep(3); urllib.request.urlopen(os.environ['SLICE_CONTROLLER'] + '/child-ended').close()"
subprocess.Popen([sys.executable, "-c", child], pass_fds=[int(os.environ["SLICE_COMMAND_FD"])], start_new_session=True)
"""


def happened(recorder):
    names = []
    for role, method, path, body in list(recorder.events):
        if role == "controller":
            names.append(path)
        elif body and "keep_alive" not in body:
            names.append("live model loaded")
    return names


def wait_until_happened(recorder, name, seconds=30):
    ends = time.monotonic() + seconds
    while name not in happened(recorder):
        assert time.monotonic() < ends, happened(recorder)
        time.sleep(0.05)


def wait_until_unlocked(folder, seconds=30):
    ends = time.monotonic() + seconds
    while (folder / "gpu-lock").exists():
        assert time.monotonic() < ends, (folder / "gpu-lock").read_text()
        time.sleep(0.05)


@pytest.fixture
def started_slice(slice_world):
    recorder, environment, folder = slice_world
    (folder / "site.env").write_text("ARTY_MAIN_MODEL=big-main:35b\n")
    started = []

    def start(code, output=subprocess.DEVNULL, errors=subprocess.DEVNULL):
        process = subprocess.Popen(["bash", str(SLICE_SCRIPT), sys.executable, "-c", code], env=environment, stdout=output,
                                   stderr=errors, start_new_session=True)
        started.append(process)
        return process
    yield recorder, folder, start
    for process in started:
        if process.poll() is None:
            process.kill()
            process.wait()


@pytest.mark.parametrize("sent", [signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGKILL])
def test_a_signal_to_the_slice_alone_loads_the_live_model_once_and_after_the_step(started_slice, sent):
    recorder, folder, start = started_slice
    process = start(STEP)
    wait_until_happened(recorder, "/step-started")
    process.send_signal(sent)
    code = process.wait(SCRIPT_TIMEOUT_SECONDS)
    wait_until_happened(recorder, "/done")
    time.sleep(1)
    if sent == signal.SIGKILL:
        wait_until_unlocked(folder)
    assert happened(recorder) == ["/busy", "/step-started", "/asked-to-stop", "/step-ended", "live model loaded", "/done"]
    assert code == (-signal.SIGKILL if sent == signal.SIGKILL else 3)
    assert not (folder / "gpu-lock").exists()


def test_the_live_model_waits_for_what_the_command_left_running(started_slice):
    recorder, folder, start = started_slice
    assert start(LEFT_BEHIND).wait(SCRIPT_TIMEOUT_SECONDS) == 0
    assert happened(recorder) == ["/busy", "/child-ended", "live model loaded", "/done"]


def test_a_second_stop_while_the_step_ends_changes_nothing(started_slice):
    recorder, folder, start = started_slice
    process = start(STEP)
    wait_until_happened(recorder, "/step-started")
    process.send_signal(signal.SIGTERM)
    wait_until_happened(recorder, "/asked-to-stop")
    process.kill()
    wait_until_happened(recorder, "/done")
    names = happened(recorder)
    assert names.count("live model loaded") == names.count("/done") == 1 and names.index("live model loaded") > names.index("/busy")
    wait_until_unlocked(folder)


def children_of(pid):
    return [int(child) for child in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()]


def guard_of(process):
    return next(child for child in children_of(process.pid) if "slice.sh" in Path(f"/proc/{child}/cmdline").read_text())


def test_a_killed_guard_leaves_the_loading_to_the_slice(started_slice):
    recorder, folder, start = started_slice
    process = start(STEP)
    wait_until_happened(recorder, "/step-started")
    os.kill(guard_of(process), signal.SIGKILL)
    process.send_signal(signal.SIGTERM)
    assert process.wait(SCRIPT_TIMEOUT_SECONDS) == 3
    assert happened(recorder) == ["/busy", "/step-started", "/asked-to-stop", "/step-ended", "live model loaded", "/done"]
    assert not (folder / "gpu-lock").exists()


def test_a_stop_before_the_step_started_loads_the_live_model_and_never_starts_it(started_slice):
    recorder, folder, start = started_slice
    process = start(STEP)
    wait_until_happened(recorder, "/busy")
    time.sleep(1)
    process.send_signal(signal.SIGTERM)
    assert process.wait(SCRIPT_TIMEOUT_SECONDS) == 143
    assert happened(recorder) == ["/busy", "live model loaded", "/done"] and not (folder / "gpu-lock").exists()


def test_an_output_that_cannot_be_written_does_not_load_the_live_model_twice(started_slice):
    recorder, folder, start = started_slice
    with open("/dev/full", "w") as full:
        assert start("pass", full).wait(SCRIPT_TIMEOUT_SECONDS) == 0
    assert happened(recorder) == ["/busy", "live model loaded", "/done"]


def test_the_exit_code_and_the_input_of_the_command_are_passed_on(slice_world):
    recorder, environment, folder = slice_world
    finished = subprocess.run(["bash", str(SLICE_SCRIPT), "sh", "-c", "read word; echo got $word; exit 7"], env=environment, input="this\n",
                              capture_output=True, text=True, timeout=SCRIPT_TIMEOUT_SECONDS)
    assert finished.returncode == 7 and "got this" in finished.stdout and "released at" in finished.stdout


ASKS_ITS_INPUT = "import sys; print('read', repr(sys.stdin.readline()))"
ASKS_THE_TERMINAL = """import os
try:
    os.read(os.open("/dev/tty", os.O_RDWR), 10)
except OSError:
    print("no terminal")
"""
SLEEPS = """import os, time, urllib.request
urllib.request.urlopen(os.environ["SLICE_CONTROLLER"] + "/step-started", data=b"{}").close()
time.sleep(60)
"""


@pytest.fixture
def slice_on_a_terminal(slice_world):
    recorder, environment, folder = slice_world
    (folder / "site.env").write_text("ARTY_MAIN_MODEL=big-main:35b\n")
    started = []

    def start(code):
        terminal, inside = pty.openpty()
        started.append((subprocess.Popen(["setsid", "-c", "bash", "-c", 'stty tostop; exec bash "$@"', "slice", str(SLICE_SCRIPT), sys.executable,
                                          "-c", code], env=environment, stdin=inside, stdout=inside, stderr=inside), terminal))
        os.close(inside)
        said = []

        def listen():
            try:
                while piece := os.read(terminal, 1000):
                    said.append(piece.decode(errors="replace"))
            except OSError:
                return
        threading.Thread(target=listen, daemon=True).start()
        return terminal, said
    yield recorder, folder, start
    for process, terminal in started:
        process.kill()
        process.wait()
        os.close(terminal)


@pytest.mark.parametrize("code, answer", [(ASKS_ITS_INPUT, "read ''"), (ASKS_THE_TERMINAL, "no terminal")])
def test_a_command_that_reads_the_terminal_does_not_keep_the_live_model_away(slice_on_a_terminal, code, answer):
    recorder, folder, start = slice_on_a_terminal
    said = start(code)[1]
    wait_until_happened(recorder, "/done")
    wait_until_unlocked(folder)
    assert happened(recorder) == ["/busy", "live model loaded", "/done"] and answer in "".join(said)


@pytest.mark.parametrize("code, told", [(STEP, ["/asked-to-stop", "/step-ended"]), (SLEEPS, [])])
def test_ctrl_c_on_a_terminal_ends_the_command_and_loads_the_live_model(slice_on_a_terminal, code, told):
    recorder, folder, start = slice_on_a_terminal
    terminal, _ = start(code)
    wait_until_happened(recorder, "/step-started")
    os.write(terminal, termios.tcgetattr(terminal)[6][termios.VINTR])
    wait_until_happened(recorder, "/done")
    wait_until_unlocked(folder)
    assert happened(recorder) == ["/busy", "/step-started", *told, "live model loaded", "/done"]


def test_a_killed_slice_whose_output_nobody_reads_still_loads_the_live_model(started_slice):
    recorder, folder, start = started_slice
    reading, writing = os.pipe()
    process = start(STEP, writing)
    os.close(writing)
    wait_until_happened(recorder, "/step-started")
    os.close(reading)
    process.kill()
    wait_until_happened(recorder, "/done")
    wait_until_unlocked(folder)
    assert happened(recorder) == ["/busy", "/step-started", "/asked-to-stop", "/step-ended", "live model loaded", "/done"]


def start_time_of(pid):
    return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[19]


def test_a_lock_whose_slice_was_killed_before_the_guard_started_is_taken_over(started_slice):
    recorder, folder, start = started_slice
    recorder.busy_waits = 3
    first = start("pass")
    wait_until_happened(recorder, "/busy")
    first.kill()
    recorder.busy_waits = 0
    assert (folder / "gpu-lock").exists()
    second = start("pass", errors=subprocess.PIPE)
    said = second.communicate(timeout=SCRIPT_TIMEOUT_SECONDS)[1].decode()
    assert second.returncode == 0 and "left by a slice that is gone" in said, said
    assert happened(recorder) == ["/busy", "/busy", "live model loaded", "/done"] and not (folder / "gpu-lock").exists()


def test_a_process_with_the_number_of_the_owner_and_another_start_is_not_the_owner(slice_world):
    recorder, environment, folder = slice_world
    (folder / "gpu-lock").write_text(f"arty-engine 1 slice-1-1 {os.getpid()}:{int(start_time_of(os.getpid())) + 1}")
    finished = run_slice(environment, "true")
    assert finished.returncode == 0 and not (folder / "gpu-lock").exists(), finished.stderr


@pytest.mark.parametrize("held, said", [("arty-engine 1 slice-1-1 {own}", "is held by process {pid}"), ("arty-engine 1 slice-1-1 1:1 {own}", "by process {pid}"),
                                        ("arty-engine 1", 'held by "arty-engine 1", which names no process'), ("another program", '"another program"')])
def test_a_slice_that_does_not_get_the_lock_says_why_and_leaves_it(slice_world, held, said):
    recorder, environment, folder = slice_world
    held = held.format(own=f"{os.getpid()}:{start_time_of(os.getpid())}")
    (folder / "gpu-lock").write_text(held)
    finished = run_slice(environment, "true")
    assert finished.returncode == 3 and said.format(pid=os.getpid()) in finished.stderr
    assert (folder / "gpu-lock").read_text() == held and recorder.events == []


def test_a_lock_that_cannot_be_made_says_so(slice_world):
    recorder, environment, folder = slice_world
    (folder / "gpu-lock").mkdir()
    finished = run_slice(environment, "true")
    assert finished.returncode == 3 and "cannot be made" in finished.stderr and recorder.events == []


@pytest.mark.parametrize("guard_too", [False, True])
def test_the_lock_is_not_taken_over_while_the_guard_or_the_command_works(started_slice, guard_too):
    recorder, folder, start = started_slice
    process = start(STEP)
    wait_until_happened(recorder, "/step-started")
    if guard_too:
        os.kill(guard_of(process), signal.SIGKILL)
    process.kill()
    if not guard_too:
        wait_until_happened(recorder, "/asked-to-stop")
    second = start("pass", errors=subprocess.PIPE)
    said = second.communicate(timeout=SCRIPT_TIMEOUT_SECONDS)[1].decode()
    if guard_too:
        os.killpg(int(said.partition("held by process ")[2].split()[0]), signal.SIGKILL)
    else:
        wait_until_happened(recorder, "/done")
    assert second.returncode == 3 and "is held by process" in said


def test_only_one_of_many_slices_takes_over_a_lock_that_was_left(started_slice):
    recorder, folder, start = started_slice
    (folder / "gpu-lock").write_text("arty-engine 1 slice-1-1 1:1")
    codes = [process.wait(SCRIPT_TIMEOUT_SECONDS) for process in [start("import time; time.sleep(5)") for _ in range(5)]]
    assert sorted(codes) == [0, 3, 3, 3, 3] and happened(recorder) == ["/busy", "live model loaded", "/done"]
