import importlib.util
import json
import logging
import os
import py_compile
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
from contextlib import nullcontext
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import stand_in_runtime
from arty_engine import extrapath, extrascommand, extrastamp, runner, runtimetest, store
from arty_engine.config import Config
from arty_engine.extracatalogue import GGUF, NEEDS_PINNING, read_catalogue
from arty_engine.extracheck import check
from arty_engine.extrafacts import CardFacts
from arty_engine.extrainstall import folder_of
from arty_engine.extras import CHOICES_FILE, ExtraError, ExtraRuntimes
from arty_engine.gpu import GpuMemory
from arty_engine.processgroup import ProcessGroup
from arty_engine.runner import FOREVER, RunnerPool
from arty_engine.scrub import HIDDEN, LIBRARY_WORD
from arty_engine.store import ModelStore
from engine_harness import RunningEngine, error_of, http_json
from extra_helpers import (LAUNCH, SERVER, Served, entry_of, every_pick_counts_as_measured, list_accounts, machine, needs, package_of,
                           tarred)
from fake_mac import apple_silicon, run_on
from fake_runner import FakeLauncher
from fake_store import build_store
from stand_in_runtime import is_gone, is_listening, kills_take_half_a_second

MODEL, CONTEXT = "qwen3:14b", 5000
STARTABLE = ["extra-1", "extra-2", "extra-3"]
BY_HAND = "extra-4"

__all__ = ["every_pick_counts_as_measured"]


@pytest.fixture(autouse=True)
def new_files_are_closed_to_others():
    before = os.umask(0o022)
    yield
    os.umask(before)


@pytest.fixture(autouse=True)
def folders_need_no_sync(monkeypatch):
    monkeypatch.setattr(store, "sync_folder", lambda folder: None)


def place_program(folder: Path, runtime_id: str) -> Path:
    launch = read_catalogue()[runtime_id].launch
    for name in filter(None, (launch.binary, launch.script)):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text("#!/bin/sh\n")
        (folder / name).chmod(0o755)
    return folder / (launch.script or launch.binary)


def send_once(listening, status_line: str) -> None:
    client, _ = listening.accept()
    with client:
        client.recv(65536)
        client.sendall(f"{status_line}\r\nContent-Length: 0\r\n\r\n".encode())
        client.shutdown(socket.SHUT_WR)
        while client.recv(65536):
            pass


def extras_with(tmp_path, runtime_id: str, **changes) -> ExtraRuntimes:
    config = Config(runner_binary=str(tmp_path / "runtime" / "server"), state_dir=str(tmp_path / "state"), extra_runtimes=True,
                    **{"extra_runtime_paths": {runtime_id: str(place_program(tmp_path / "own", runtime_id))}, **changes})
    return ExtraRuntimes(config, reader=lambda folder: machine(), marks=tuple, opener=Served(b""))


class StandIn:
    def __init__(self, tmp_path, monkeypatch, runtime_id: str, fault: str = "", **changes):
        self.record, self.tmp_path = tmp_path / "record.json", tmp_path
        build_store(tmp_path / "other")
        config = Config(store=str(tmp_path / "own-store"), model_roots=[str(tmp_path / "other")], load_overhead_mb=100,
                        state_dir=str(tmp_path / "state"), **changes)
        models = ModelStore(config.roots)
        self.normal = FakeLauncher()
        self.pool = RunnerPool(config, models, launcher=self.normal, memory=lambda: GpuMemory(total_mb=12288, used_mb=0))
        self.pool.extras = extras_with(tmp_path, runtime_id)

        def launch(arguments, env, **options):
            settings = {stand_in_runtime.RECORD: str(self.record), stand_in_runtime.FAULT: fault}
            return ProcessGroup([sys.executable, stand_in_runtime.__file__, *arguments], env={**env, **settings}, **options)
        self.pool.extra_launcher = launch
        found = models.get(MODEL)
        path = tmp_path / f"model.{self.pool.extras.catalogue[runtime_id].reads[0]}"
        path.write_bytes(found.model_path.read_bytes())
        self.model = replace(found, model_path=path)
        self.pool.extras.use(runtime_id, self.model)

    def load(self):
        loaded, _ = self.pool.acquire(self.model, CONTEXT)
        self.pool.release(loaded, FOREVER)
        return loaded

    @property
    def start(self) -> dict:
        return json.loads(self.record.read_text())

    @property
    def why_it_went_back(self) -> str:
        return self.pool.extras.choices[MODEL]["went_back"]


@pytest.mark.parametrize("runtime_id", STARTABLE)
def test_each_recipe_starts_its_program_here_only_with_a_fresh_key_and_ends_all_of_it(tmp_path, monkeypatch, caplog, runtime_id):
    stand_in = StandIn(tmp_path, monkeypatch, runtime_id)
    with caplog.at_level(logging.INFO):
        loaded = stand_in.load()
    start, keys = stand_in.start, tmp_path / "state" / "keys"
    assert loaded.plan.runtime_name == runtime_id and stand_in.normal.launched == [] and stand_in.why_it_went_back == ""
    assert start["model"] == str(stand_in.model.model_path) and start["context"] in (CONTEXT, "5k")
    assert (start["host"], start["port"], start["key"]) == ("127.0.0.1", loaded.port, loaded.api_key)
    assert list(keys.iterdir()) == [] and is_listening(start["port"]) and is_listening(start["child_port"])
    stand_in.pool.unload(MODEL)
    assert is_gone(start["port"]) and is_gone(start["child_port"])
    loaded.log_thread.join(10)
    written = next((tmp_path / "state" / "logs").iterdir()).read_text()
    assert HIDDEN in written and start["key"] not in written + caplog.text
    stand_in.load()
    assert stand_in.start["key"] != start["key"]
    stand_in.pool.shutdown()
    assert is_gone(stand_in.start["child_port"])


@pytest.mark.parametrize("fault, changes, message", [
    (stand_in_runtime.NO_KEY, {}, "answers without its key"),
    (stand_in_runtime.NO_CHAT, {}, "404"),
    (stand_in_runtime.NESTED, {}, "did not answer"),
    (stand_in_runtime.NEVER_READY, {"load_timeout_seconds": 4}, "did not finish loading within 4s"),
])
def test_a_program_that_breaks_a_rule_is_ended_and_the_normal_runtime_takes_over(tmp_path, monkeypatch, caplog, fault, changes, message):
    stand_in = StandIn(tmp_path, monkeypatch, "extra-2", fault, **changes)
    assert stand_in.load().plan.runtime_name == "default" and message in stand_in.why_it_went_back
    assert is_gone(stand_in.start["port"]) and is_gone(stand_in.start["child_port"])
    assert caplog.text.count("went back to the normal runtime") == 1
    stand_in.pool.shutdown()


@pytest.mark.parametrize("fault", [stand_in_runtime.DRIPS, stand_in_runtime.DRIPS_WHEN_ASKED_IF_READY])
def test_an_answer_that_never_ends_does_not_keep_the_other_loads_waiting(tmp_path, monkeypatch, fault):
    monkeypatch.setattr(runner, "FIRST_ANSWER_TIMEOUT_SECONDS", 1)
    monkeypatch.setattr(runner, "HEALTH_TIMEOUT_SECONDS", 1)
    stand_in = StandIn(tmp_path, monkeypatch, "extra-2", fault, load_timeout_seconds=4)
    loading = threading.Thread(target=stand_in.load, daemon=True)
    loading.start()
    loading.join(12)
    is_free = stand_in.pool.load_lock.acquire(timeout=0)
    if not is_free:
        os.kill(stand_in.start["pid"], signal.SIGKILL)
        loading.join(12)
    assert is_free and [loaded.plan.runtime_name for loaded in stand_in.pool.loaded()] == ["default"]
    assert is_gone(stand_in.start["port"]) and is_gone(stand_in.start["child_port"])
    stand_in.pool.load_lock.release()
    stand_in.pool.shutdown()


@pytest.mark.time_limit(60)
@pytest.mark.parametrize("fault", [stand_in_runtime.DRIPS, stand_in_runtime.HANGS_AND_IGNORES_THE_END])
def test_a_request_does_not_wait_for_a_measured_runtime_that_hangs(tmp_path, monkeypatch, fault):
    stand_in = StandIn(tmp_path, monkeypatch, "extra-2", fault)
    pool, results, asked = stand_in.pool, [], threading.Event()
    pool.extras.use_normal(stand_in.model, pool.resolve_name)
    monkeypatch.setattr(pool, "measured_place", lambda plan: {"place": "known"})
    answers = {"/v1/chat/completions": {"json": {"choices": [{"message": {"content": "same answer"}}],
                                                 "usage": {"completion_tokens": 9}}}}
    stand_in.normal.replies = answers
    ask_runner = runner.ask_runner

    def note_the_first_chat(asked_runner, path, body, timeout):
        if asked_runner.is_extra and body.get("max_tokens") == 1 and timeout > runner.HEALTH_TIMEOUT_SECONDS and asked_runner.api_key:
            asked.set()
        return ask_runner(asked_runner, path, body, timeout)
    monkeypatch.setattr(runner, "ask_runner", note_the_first_chat)
    measuring = threading.Thread(target=lambda: results.append(runtimetest.measure(pool, stand_in.model, "extra-2")), daemon=True)
    measuring.start()
    assert asked.wait(30)
    launch, gone = pool.launcher, []

    def launch_and_look(arguments, **options):
        gone.append(not is_listening(stand_in.start["port"]) and not is_listening(stand_in.start["child_port"]))
        return launch(arguments, **options)
    pool.launcher = launch_and_look
    began = time.monotonic()
    loaded = stand_in.load()
    waited = time.monotonic() - began
    measuring.join(20)
    assert loaded.plan.runtime_name == "default" and gone == [True] and waited < 5
    assert "a request needed the engine" in results[0]["interrupted"] and pool.extras.choices == {}
    pool.shutdown()


def load_one_that_dies(stand_in: StandIn, monkeypatch) -> int:
    died, start = stand_in.load(), stand_in.start
    kills_take_half_a_second(monkeypatch)
    os.kill(start["pid"], signal.SIGKILL)
    ends = time.monotonic() + 10
    while died.alive and time.monotonic() < ends:
        time.sleep(0.01)
    return start["child_port"]


@pytest.mark.skipif(os.name == "nt", reason="Windows ends the processes through a job object")
@pytest.mark.parametrize("step", ["_evict_until_it_fits", "_starting"], ids=["room is measured", "the next one starts"])
def test_what_a_runtime_that_died_left_running_is_gone_before(tmp_path, monkeypatch, step):
    stand_in, gone = StandIn(tmp_path, monkeypatch, "extra-2"), []
    pool, child_port = stand_in.pool, load_one_that_dies(stand_in, monkeypatch)
    pool.reap_once()
    take_the_step = getattr(pool, step)

    def look_first(*arguments):
        gone.append(not is_listening(child_port))
        return take_the_step(*arguments)
    monkeypatch.setattr(pool, step, look_first)
    if step == "_starting":
        monkeypatch.setattr(pool, "_make_room", lambda *_: None)
    stand_in.load()
    assert gone == [True]
    pool.shutdown()


@pytest.mark.skipif(os.name == "nt", reason="Windows ends the processes through a job object")
def test_a_stop_waits_for_what_a_runtime_that_died_left_running(tmp_path, monkeypatch):
    stand_in = StandIn(tmp_path, monkeypatch, "extra-2")
    child_port = load_one_that_dies(stand_in, monkeypatch)
    stand_in.pool.unload(MODEL)
    assert not is_listening(child_port)
    stand_in.pool.shutdown()


@pytest.mark.time_limit(60)
def test_a_request_does_not_wait_for_the_check_of_the_key_of_a_measured_runtime(tmp_path, monkeypatch):
    stand_in = StandIn(tmp_path, monkeypatch, "extra-2")
    pool, results, asked, may_answer = stand_in.pool, [], threading.Event(), threading.Event()
    pool.extras.use_normal(stand_in.model, pool.resolve_name)
    monkeypatch.setattr(pool, "measured_place", lambda plan: {"place": "known"})
    stand_in.normal.replies = {"/v1/chat/completions": {"json": {"choices": [{"message": {"content": "same answer"}}],
                                                                 "usage": {"completion_tokens": 9}}}}

    def answer_late(asked_runner):
        asked.set()
        return may_answer.wait(30)
    monkeypatch.setattr(runner, "refuses_a_made_up_key", answer_late)
    measuring = threading.Thread(target=lambda: results.append(runtimetest.measure(pool, stand_in.model, "extra-2")), daemon=True)
    measuring.start()
    assert asked.wait(30)
    loading = threading.Thread(target=stand_in.load, daemon=True)
    loading.start()
    loading.join(10)
    is_loaded = pool.holds(MODEL)
    may_answer.set()
    measuring.join(20)
    assert is_loaded and "a request needed the engine" in results[0]["interrupted"] and pool.extras.choices == {}
    pool.shutdown()


def test_a_model_that_goes_back_names_the_real_folder(tmp_path, monkeypatch):
    stand_in = StandIn(tmp_path, monkeypatch, "extra-2")
    program = place_program(tmp_path / f"my {LIBRARY_WORD}.c{'p'}p", "extra-2")
    stand_in.pool.extras.own_paths["extra-2"] = program
    program.parent.chmod(0o777)
    assert stand_in.load().plan.runtime_name == "default"
    assert stand_in.why_it_went_back.endswith(f"to put it right: chmod go-w '{program.parent}'")
    stand_in.pool.shutdown()


def test_a_runtime_on_a_card_reached_through_wsl_keeps_its_libraries_and_nothing_private(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.wsl, "reaches_the_card", lambda _backend: True)
    monkeypatch.setattr(runner.wsl, "card_choice", dict)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib/wsl/lib")
    monkeypatch.setenv("HF_TOKEN", "made-up")
    stand_in = StandIn(tmp_path, monkeypatch, "extra-2")
    stand_in.load()
    given = stand_in.start["environment"]
    assert given["LD_LIBRARY_PATH"].split(":")[0] == "/usr/lib/wsl/lib" and "made-up" not in given.values()
    stand_in.pool.shutdown()


def test_a_runtime_on_a_mac_finds_its_libraries_by_the_variable_of_the_system(tmp_path, monkeypatch):
    for name in ("DYLD_LIBRARY_PATH", "LD_LIBRARY_PATH"):
        monkeypatch.delenv(name, raising=False)
    stand_in = StandIn(tmp_path, monkeypatch, "extra-2")
    run_on(monkeypatch, apple_silicon())
    stand_in.load()
    given = stand_in.start["environment"]
    assert given["DYLD_LIBRARY_PATH"] and "LD_LIBRARY_PATH" not in given
    stand_in.pool.shutdown()


def test_the_words_of_a_runtime_that_does_not_answer_are_made_neutral(tmp_path, monkeypatch):
    stand_in = StandIn(tmp_path, monkeypatch, "extra-2")

    def refuse(*_):
        raise OSError(f"{LIBRARY_WORD}_decode failed")
    monkeypatch.setattr(runner, "check_it_is_closed_to_others", refuse)
    assert stand_in.load().plan.runtime_name == "default"
    assert stand_in.why_it_went_back == "it started but did not answer: runtime_decode failed"
    stand_in.pool.shutdown()


def test_a_runtime_gets_only_the_variables_it_needs(tmp_path, monkeypatch):
    kept = {"HOME": str(tmp_path), "CUDA_VISIBLE_DEVICES": "0", "LC_ALL": "C.UTF-8"}
    for name, value in {**kept, "HF_TOKEN": "made-up", "SOME_PROVIDER_API_KEY": "made-up", "PYTHONPATH": "made-up"}.items():
        monkeypatch.setenv(name, value)
    stand_in = StandIn(tmp_path, monkeypatch, "extra-2")
    stand_in.load()
    given = stand_in.start["environment"]
    assert kept.items() <= given.items() and given["PATH"] == os.environ["PATH"] and "LD_LIBRARY_PATH" in given
    assert "made-up" not in given.values()
    stand_in.pool.shutdown()


@pytest.mark.parametrize("answer, message", [
    ("HTTP/1.1 500 {key}", "HTTP Error 500"), ("nonsense {key}", "nonsense"),
])
def test_a_key_repeated_in_the_status_line_is_hidden(tmp_path, monkeypatch, caplog, answer, message):
    stand_in = StandIn(tmp_path, monkeypatch, "extra-2")
    keys, ask_runner = [], runner.ask_runner

    def repeat_the_key(asked, path, body, timeout):
        if timeout == runner.HEALTH_TIMEOUT_SECONDS or not asked.api_key:
            return ask_runner(asked, path, body, timeout)
        keys.append(asked.api_key)
        with socket.create_server(("127.0.0.1", 0)) as listening:
            threading.Thread(target=send_once, args=(listening, answer.format(key=asked.api_key)), daemon=True).start()
            return ask_runner(replace(asked, port=listening.getsockname()[1]), path, body, timeout)
    monkeypatch.setattr(runner, "ask_runner", repeat_the_key)
    with caplog.at_level(logging.DEBUG):
        assert stand_in.load().plan.runtime_name == "default"
    assert message in stand_in.why_it_went_back and HIDDEN in stand_in.why_it_went_back
    assert keys[0] not in caplog.text + (tmp_path / "state" / CHOICES_FILE).read_text()
    stand_in.pool.shutdown()


@pytest.mark.skipif(os.name == "nt", reason="uses the permission bits of Linux and macOS")
@pytest.mark.parametrize("runtime_id", ["extra-1", "extra-3"])
def test_the_settings_file_with_the_key_is_only_for_the_user(tmp_path, monkeypatch, runtime_id):
    stand_in = StandIn(tmp_path, monkeypatch, runtime_id)
    stand_in.load()
    assert stand_in.start["settings_mode"] == 0o600
    stand_in.pool.shutdown()


def test_a_program_that_took_the_port_never_gets_the_key(tmp_path, monkeypatch):
    stand_in = StandIn(tmp_path, monkeypatch, "extra-2")
    seen = []

    class TakesAnyKey(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            seen.append(self.headers["Authorization"])
            self.rfile.read(int(self.headers["Content-Length"] or 0))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"choices": [1]}')
        do_POST = do_GET
    keys = []

    def launch(arguments, **options):
        keys.append(arguments[arguments.index("--api-key") + 1])
        server = ThreadingHTTPServer(("127.0.0.1", int(arguments[arguments.index("--port") + 1])), TakesAnyKey)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return ProcessGroup([sys.executable, "-c", "import time; time.sleep(60)"], **options)
    servers = []
    stand_in.pool.extra_launcher = launch
    assert stand_in.load().plan.runtime_name == "default" and "answers without its key" in stand_in.why_it_went_back
    assert seen and keys and f"Bearer {keys[0]}" not in seen
    servers[0].shutdown()
    servers[0].server_close()
    stand_in.pool.shutdown()


def test_a_program_that_other_machines_can_reach_is_ended(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ANOTHER_OWN_ADDRESS", "127.0.0.1")
    stand_in = StandIn(tmp_path, monkeypatch, "extra-3")
    assert stand_in.load().plan.runtime_name == "default" and "reached from outside" in stand_in.why_it_went_back
    assert is_gone(stand_in.start["child_port"])
    stand_in.pool.shutdown()


PYTHON = "terminal/.venv/bin/python"


@pytest.mark.parametrize("opened", [PYTHON, "terminal/.venv/bin", "terminal/.venv", "terminal/serve", "terminal/serve/server.py", "."])
def test_the_python_of_a_script_and_its_folders_must_be_closed_to_others(tmp_path, opened):
    extras = extras_with(tmp_path, "extra-3")
    entry = extras.catalogue["extra-3"]
    assert extras.problem_with(entry) == ""
    (tmp_path / "own" / opened).chmod(0o777)
    assert "others can" in extras.problem_with(entry)


def unpacked_in_a_new_folder(tmp_path) -> tuple[str, Path]:
    program, archive = read_catalogue()["extra-2"].launch.binary, tmp_path / "extra.tar.gz"
    archive.write_bytes(tarred({f"release/bin/{program}": b"#!/bin/sh\n"}, 0o755))
    (tmp_path / "extra").mkdir()
    with tarfile.open(archive) as bundle:
        bundle.extractall(tmp_path / "extra", filter="data")
    return "extra-2", tmp_path / "extra" / "release" / "bin" / program


def cloned_with_an_environment(tmp_path) -> tuple[str, Path]:
    origin, clone = tmp_path / "origin", tmp_path / "extra" / "clone"
    script = Path(read_catalogue()["extra-3"].launch.script)
    (origin / script).parent.mkdir(parents=True)
    (origin / script).write_text("")
    for command in (["init", "-q"], ["add", "."],
                    ["-c", "user.name=me", "-c", "user.email=me@example.org", "-c", "commit.gpgsign=false", "commit", "-qm", "one"]):
        subprocess.run(["git", "-C", str(origin), *command], check=True)
    clone.parent.mkdir()
    subprocess.run(["git", "clone", "-q", str(origin), str(clone)], check=True)
    environment = (clone / PYTHON).parent.parent
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(environment)], check=True)
    return "extra-3", clone / script


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux gives a user a private group")
@pytest.mark.parametrize("umask", [0o002, 0o022, 0o077])
@pytest.mark.parametrize("set_up", [unpacked_in_a_new_folder, cloned_with_an_environment])
def test_an_own_install_is_taken_whatever_the_umask_of_the_login_is(tmp_path, monkeypatch, umask, set_up):
    os.umask(umask)
    list_accounts(monkeypatch, tmp_path)
    runtime_id, path = set_up(tmp_path)
    extras = extras_with(tmp_path, runtime_id, extra_runtime_paths={runtime_id: str(path)})
    assert extras.problem_with(extras.catalogue[runtime_id]) == ""


@pytest.mark.parametrize("opened", ["base/python", "base"])
def test_the_python_of_a_script_is_checked_behind_its_link(tmp_path, opened):
    extras = extras_with(tmp_path, "extra-3")
    entry, python, real = extras.catalogue["extra-3"], tmp_path / "own" / PYTHON, tmp_path / "base" / "python"
    real.parent.mkdir()
    python.rename(real)
    python.symlink_to(real)
    assert extras.problem_with(entry) == ""
    (tmp_path / opened).chmod(0o777)
    assert "others can write to" in extras.problem_with(entry)


def test_the_script_of_an_installed_runtime_is_checked(tmp_path):
    extras = extras_with(tmp_path, "extra-1", extra_runtime_paths={})
    entry = extras.catalogue["extra-3"]
    script = place_program(folder_of(entry, extras.folder), "extra-3")
    assert extras.problem_with(entry) == ""
    script.chmod(0o777)
    assert f"others can write to {script}" in extras.problem_with(entry)


@pytest.mark.parametrize("code, is_refusal", [(401, True), (403, True), (404, False), (500, False), (503, False)])
def test_only_a_refused_key_counts_as_a_refusal(tmp_path, monkeypatch, code, is_refusal):
    stand_in = StandIn(tmp_path, monkeypatch, "extra-2")
    loaded = stand_in.load()

    def answer_with_the_code(*_):
        raise urllib.error.HTTPError("", code, "", None, None)
    monkeypatch.setattr(runner, "ask_runner", answer_with_the_code)
    assert runner.refuses_a_made_up_key(loaded) is is_refusal
    with nullcontext() if is_refusal else pytest.raises(urllib.error.HTTPError):
        runner.check_it_is_closed_to_others(loaded, {}, time.monotonic() + 10)
    stand_in.pool.shutdown()


def test_the_checks_after_a_start_share_one_deadline(tmp_path, monkeypatch):
    stand_in = StandIn(tmp_path, monkeypatch, "extra-2")
    given, ask_runner = [], runner.ask_runner

    def ask_slowly(asked, path, body, timeout):
        if timeout != runner.HEALTH_TIMEOUT_SECONDS:
            given.append(timeout)
            time.sleep(0.5)
        return ask_runner(asked, path, body, timeout)
    monkeypatch.setattr(runner, "ask_runner", ask_slowly)
    assert stand_in.load().plan.runtime_name == "extra-2"
    without_key, with_key = given
    assert with_key <= without_key - 0.5 and without_key < runner.FIRST_ANSWER_TIMEOUT_SECONDS
    stand_in.pool.shutdown()


def test_the_path_is_checked_again_right_before_the_start(tmp_path, monkeypatch):
    stand_in = StandIn(tmp_path, monkeypatch, "extra-2")
    make_room, held = stand_in.pool._make_room, []

    def open_the_folder(*arguments):
        (tmp_path / "own").chmod(0o777)
        make_room(*arguments)
    monkeypatch.setattr(stand_in.pool, "_make_room", open_the_folder)
    problem_with = stand_in.pool.extras.problem_with
    monkeypatch.setattr(stand_in.pool.extras, "problem_with",
                        lambda entry: held.append(stand_in.pool.load_lock._is_owned()) or problem_with(entry))
    assert stand_in.load().plan.runtime_name == "default" and not stand_in.record.exists()
    assert "extra-2 cannot be started" in stand_in.why_it_went_back and str(tmp_path / "own") in stand_in.why_it_went_back
    assert held[-1] is True
    stand_in.pool.shutdown()


def test_the_engine_starts_extra_runtimes_as_a_group_and_the_normal_one_as_before(tmp_path):
    pool = RunnerPool(Config(state_dir=str(tmp_path)), ModelStore([]))
    assert pool.launcher is subprocess.Popen and pool.extra_launcher is ProcessGroup


def test_the_command_says_once_that_a_runtime_is_set_up_by_hand_and_claims_no_file_it_reads(tmp_path, capsys):
    listing = extras_with(tmp_path, "extra-1", extra_runtime_paths={}).listing()
    extrascommand.report({**listing, "runtimes": [entry for entry in listing["runtimes"] if entry["id"] == BY_HAND]})
    shown = capsys.readouterr().out
    assert shown.count("set up by hand") == 1 and "reads:" not in shown


def test_the_model_s_file_decides_which_runtimes_are_grey(tmp_path):
    build_store(tmp_path / "other")
    model = ModelStore([tmp_path / "other"]).get(MODEL)
    extras = extras_with(tmp_path, "extra-1", extra_runtime_paths={})
    entries = {entry["id"]: entry for entry in extras.listing(model=model)["runtimes"]}
    own = extras.catalogue["extra-1"].reads[0]
    assert entries["extra-1"]["can_run"] and entries["extra-1"]["greyed_out"] and own != GGUF
    assert entries["extra-1"]["why_not"] == f"it reads .{own} files, and {MODEL} is a .gguf file"
    assert not entries["extra-2"]["greyed_out"] and not entries["extra-3"]["greyed_out"]
    assert entries[BY_HAND]["greyed_out"] and "converted weights" in entries[BY_HAND]["why_not"]
    assert not extras.listing()["runtimes"][0]["greyed_out"]


def test_a_model_is_not_given_to_a_runtime_that_cannot_read_it(tmp_path, monkeypatch):
    stand_in = StandIn(tmp_path, monkeypatch, "extra-1")
    normal_file = stand_in.pool.store.get(MODEL)
    with pytest.raises(ExtraError, match="cannot run qwen3:14b: it reads"):
        stand_in.pool.extras.use("extra-1", normal_file)
    stand_in.model = normal_file
    assert stand_in.load().plan.runtime_name == "default" and "is a .gguf file" in stand_in.why_it_went_back
    stand_in.pool.shutdown()


def test_the_list_for_one_model_goes_through_the_api(tmp_path):
    running = RunningEngine(tmp_path, {})
    running.engine.pool.extras = extras_with(tmp_path, "extra-1", extra_runtime_paths={})
    address = f"{running.url}/api/extra-runtimes"
    assert not http_json(address)["runtimes"][0]["greyed_out"]
    listing = http_json(f"{address}?model={MODEL}")
    assert listing["runtimes"][0]["greyed_out"] and http_json(address, {"action": "check", "model": MODEL}) == listing
    assert error_of(lambda: http_json(f"{address}?model=missing"))[0] == 404
    running.close()


@pytest.mark.parametrize("runtime_id, message, download_mb", [
    ("extra-2", "only the part that computes", 599), ("extra-3", "only the part that computes", 118), (BY_HAND, "set up by hand", None),
])
def test_a_shipped_runtime_whose_download_is_not_the_whole_program_is_not_installed(tmp_path, runtime_id, message, download_mb):
    extras = extras_with(tmp_path, "extra-1", extra_runtime_paths={})
    entry = next(entry for entry in extras.listing()["runtimes"] if entry["id"] == runtime_id)
    assert not entry["can_be_installed"] and message in entry["install_note"] and entry["download_mb"] == download_mb
    assert ("give its path under extra_runtime_paths" in entry["install_note"]) == (runtime_id != BY_HAND)
    with pytest.raises(ExtraError, match=message):
        extras.install(runtime_id, True)
    assert extras.opener.asked == []


@pytest.mark.parametrize("change", ["size_bytes", "sha256", "url"])
def test_one_field_that_needs_pinning_is_enough_to_refuse(change):
    entry = entry_of(packages=[package_of(b"x", **{change: NEEDS_PINNING})])
    assert not entry.is_pinned(entry.packages[0]) and entry_of(packages=[package_of(b"x")]).packages[0].is_pinned


def test_an_own_path_that_does_not_hold_the_program_is_named(tmp_path):
    build_store(tmp_path / "other")
    extras = extras_with(tmp_path, "extra-3")
    extras.own_paths["extra-3"].unlink()
    entry = extras.listing()["runtimes"][2]
    assert not entry["installed"] and "is not a file" in entry["install_note"]
    with pytest.raises(ExtraError, match="is not a file"):
        extras.use("extra-3", ModelStore([tmp_path / "other"]).get(MODEL))


def test_the_own_path_of_a_program_with_a_script_names_the_script(tmp_path):
    extras = extras_with(tmp_path, "extra-3", extra_runtime_paths={"extra-3": str(tmp_path / "server.py")})
    assert "must end in terminal/serve/server.py" in extras.listing()["runtimes"][2]["install_note"]


@pytest.mark.parametrize("paths", [[], {"other": "/x"}, {"extra-1": 1}, {"extra-1": "relative/program"}])
def test_the_own_paths_must_be_absolute_and_belong_to_an_extra_runtime(paths):
    with pytest.raises(ValueError, match="extra_runtime_paths"):
        Config(extra_runtime_paths=paths)


def with_an_own_python(folder: Path) -> None:
    script = next(folder.rglob("server.py"))
    environment = script.parents[2] / "terminal" / ".venv"
    (folder / "base").mkdir()
    (folder / "base" / "python").write_text("a program")
    (environment / "pyvenv.cfg").write_text(f"home = {folder / 'base'}\n")


@pytest.mark.parametrize("runtime_id, changed", [
    ("extra-2", "program"), ("extra-2", "libpart.so"), ("extra-3", "terminal/serve/server.py"), ("extra-3", "terminal/serve/part.py"),
    ("extra-3", "terminal/.venv/lib/part.so.3"), ("extra-3", "base/python")])
def test_every_file_an_own_install_runs_or_loads_is_stamped(tmp_path, runtime_id, changed):
    extras = extras_with(tmp_path, runtime_id)
    if runtime_id == "extra-3":
        with_an_own_python(tmp_path / "own")
    program = extras.own_paths[runtime_id]
    before = extras.stamp_of(runtime_id)
    assert extras.stamp_of(runtime_id) == before
    path = program if changed == "program" else program.parent / changed if runtime_id == "extra-2" else tmp_path / "own" / changed
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nanother\n")
    assert extras.stamp_of(runtime_id) != before


def test_the_libraries_beside_the_target_of_a_link_are_stamped(tmp_path):
    extras = extras_with(tmp_path, "extra-2")
    program = tmp_path / "app" / "bin" / "program"
    library = tmp_path / "app" / "lib" / "libpart.so"
    for path in (program, library):
        path.parent.mkdir(parents=True)
        path.write_text("#!/bin/sh\n")
    program.chmod(0o755)
    link = tmp_path / "links" / "program"
    link.parent.mkdir()
    link.symlink_to(program)
    extras.own_paths["extra-2"] = link
    before = extras.stamp_of("extra-2")
    library.write_text("another")
    assert extras.stamp_of("extra-2") != before


@pytest.mark.parametrize("is_shared", [True, False])
def test_what_lies_beside_a_program_in_a_folder_the_system_shares_is_not_stamped(tmp_path, monkeypatch, is_shared):
    extras = extras_with(tmp_path, "extra-2")
    program, neighbour, library = (tmp_path / "app" / name for name in ("bin/program", "bin/other", "lib/libpart.so"))
    for path in (program, neighbour, library):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\n")
        path.chmod(0o755)
    extras.own_paths["extra-2"] = program
    if is_shared:
        monkeypatch.setattr(extrastamp, "SYSTEM_FOLDERS", {tmp_path / "app"})
    stamps = [extras.stamp_of("extra-2")]
    for path in (neighbour, library, program):
        path.write_text("#!/bin/sh\nanother\n")
        stamps.append(extras.stamp_of("extra-2"))
    assert [before != after for before, after in zip(stamps, stamps[1:])] == [not is_shared, not is_shared, True]


def linked_library(tmp_path) -> tuple[ExtraRuntimes, Path, Path]:
    extras = extras_with(tmp_path, "extra-3")
    real, link = tmp_path / "elsewhere" / "parts", tmp_path / "own" / "terminal" / "parts"
    real.mkdir(parents=True)
    (real / "part.py").write_text("first")
    link.symlink_to(real)
    return extras, real, link


def test_a_linked_folder_is_stamped_and_so_is_where_it_leads(tmp_path):
    extras, real, link = linked_library(tmp_path)
    before = extras.stamp_of("extra-3")
    (real / "part.py").write_text("another")
    changed = extras.stamp_of("extra-3")
    real.rename(tmp_path / "elsewhere" / "moved")
    link.unlink()
    link.symlink_to(tmp_path / "elsewhere" / "moved")
    moved = extras.stamp_of("extra-3")
    assert before != changed != moved != before


def test_a_link_to_a_folder_that_was_seen_already_counts_when_it_leads_elsewhere(tmp_path):
    extras = extras_with(tmp_path, "extra-3")
    folder = tmp_path / "own" / "terminal"
    for name in ("first", "second"):
        (folder / name).mkdir()
        (folder / name / "part.py").write_text(name)
    link = folder / "used"
    link.symlink_to(folder / "first")
    before = extras.stamp_of("extra-3")
    link.unlink()
    link.symlink_to(folder / "second")
    assert extras.stamp_of("extra-3") != before


@pytest.mark.time_limit(20)
def test_links_in_a_circle_end_and_every_folder_is_read_once(tmp_path, monkeypatch):
    extras, real, link = linked_library(tmp_path)
    (real / "back").symlink_to(tmp_path / "own")
    (real / "itself").symlink_to(real)
    (link.parent / "again").symlink_to(real)
    (link.parent / "everything").symlink_to("/")
    seen, code_in = [], extrastamp.code_in
    monkeypatch.setattr(extrastamp, "code_in", lambda files: code_in(seen.append(path) or path for path in files))
    assert extras.stamp_of("extra-3")
    assert [path.name for path in seen].count("part.py") == [path.name for path in seen].count("server.py") == 1


@pytest.mark.skipif(os.name == "nt", reason="uses the permission bits of Linux and macOS")
@pytest.mark.parametrize("opened", ["elsewhere/parts", "elsewhere"])
def test_a_linked_folder_others_can_write_to_gives_no_stamp(tmp_path, opened):
    extras, _, _ = linked_library(tmp_path)
    assert extras.stamp_of("extra-3")
    (tmp_path / opened).chmod(0o777)
    with pytest.raises(OSError, match="others can"):
        extras.stamp_of("extra-3")


@pytest.mark.skipif(os.name == "nt", reason="uses the owner of files on Linux and macOS")
def test_a_linked_folder_of_someone_else_gives_no_stamp(tmp_path, monkeypatch):
    extras, real, _ = linked_library(tmp_path)
    ownership = extrapath.ownership
    monkeypatch.setattr(extrapath, "ownership", lambda path: (False, True) if path.resolve() == real else ownership(path))
    with pytest.raises(OSError, match="others can"):
        extras.stamp_of("extra-3")


def test_the_library_folder_beside_a_program_is_checked_when_it_is_a_link(tmp_path):
    extras = extras_with(tmp_path, "extra-2")
    real = tmp_path / "elsewhere"
    real.mkdir()
    (extras.own_paths["extra-2"].parent / "lib").symlink_to(real)
    assert extras.stamp_of("extra-2")
    real.chmod(0o777)
    with pytest.raises(OSError, match="others can"):
        extras.stamp_of("extra-2")


def test_an_edit_that_keeps_the_size_and_the_time_changes_the_stamp(tmp_path):
    extras = extras_with(tmp_path, "extra-3")
    script = extras.own_paths["extra-3"]
    script.write_text("one")
    before, found = extras.stamp_of("extra-3"), script.stat()
    script.write_text("two")
    os.utime(script, ns=(found.st_atime_ns, found.st_mtime_ns))
    assert (script.stat().st_size, script.stat().st_mtime_ns) == (found.st_size, found.st_mtime_ns)
    assert extras.stamp_of("extra-3") != before


def test_a_runtime_in_python_neither_reads_nor_writes_kept_bytecode(tmp_path, monkeypatch):
    stand_in, places = StandIn(tmp_path, monkeypatch, "extra-3"), []
    module = tmp_path / "part.py"
    module.write_text("print('planted')")
    planted = importlib.util.cache_from_source(str(module))
    py_compile.compile(str(module), planted, invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
    module.write_text("print('its own words')")
    for _ in range(2):
        stand_in.load()
        given = stand_in.start["environment"]
        said = subprocess.run([sys.executable, "-c", "import part"], cwd=tmp_path, env=given, capture_output=True, text=True, check=True)
        assert said.stdout == "its own words\n" and given["PYTHONDONTWRITEBYTECODE"] == "1"
        places.append(Path(given["PYTHONPYCACHEPREFIX"]))
        stand_in.pool.unload(MODEL)
    assert places[0] != places[1] and not any(place.exists() for place in places) and tmp_path / "state" in places[0].parents
    stand_in.pool.shutdown()


def test_a_folder_that_cannot_be_read_gives_no_stamp(tmp_path, monkeypatch):
    extras = extras_with(tmp_path, "extra-3")

    def refuse(folder, *_):
        raise PermissionError(f"no access to {folder}")
    monkeypatch.setattr("arty_engine.extrastamp.os.scandir", refuse)
    with pytest.raises(PermissionError):
        extras.stamp_of("extra-3")


def test_windows_must_be_new_enough():
    entry = entry_of(requirements=[needs("windows_version", minimum="10.0.18362", words="Windows 10 version 1903")])
    found = [check(entry, machine(**facts))[0].status for facts in (
        {"system": "windows", "windows_version": "10.0.18362"}, {"system": "windows", "windows_version": "10.0.17763"},
        {"system": "windows"}, {"system": "linux"})]
    assert found == ["met", "not met", "not sure", "met"]


def test_an_intel_card_is_never_taken_for_a_suitable_one_and_a_note_is_shown():
    card = needs("card", words="an Intel Arc", note="pages disagree", any_of=[{"vendor": "Intel"}])
    line = check(entry_of(requirements=[card]), machine(cards=(CardFacts("Intel graphics", "Intel"),)))[0]
    assert line.status == "not sure" and line.needs == "an Intel Arc (pages disagree)"


def test_an_installed_program_is_found_in_its_own_folder(tmp_path):
    entry = entry_of(packages=[package_of(b"x")], launch=LAUNCH)
    extras = extras_with(tmp_path, "extra-1", extra_runtime_paths={})
    extras.catalogue = {entry.id: entry}
    assert extras.server_of(entry) == extras.folder / "extra-1-1.0" / SERVER
