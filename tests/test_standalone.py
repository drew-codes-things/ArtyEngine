import json
import re
import socket
from pathlib import Path

import pytest

from arty_engine.config import load_config
from engine_harness import error_of, http_json
from standalone_engine import StandaloneEngine

REPO = Path(__file__).resolve().parents[1]
PAGE = REPO / "docs" / "any-program.md"
SISTER_PROJECTS = re.compile(r"\bArty\b|\b[Bb]rain\b|[Tt]ool hub|ArtyBox|ArtyCode|site\.env|ARTY_ENGINE_URL|[Tt]rainer")
HELLO = [{"role": "user", "content": "hi"}]


@pytest.fixture
def engine(tmp_path):
    standalone = StandaloneEngine(tmp_path)
    yield standalone
    standalone.stop()


@pytest.fixture
def ready(engine):
    assert engine.install_stand_in().returncode == 0
    engine.start()
    engine.add_models()
    return engine


def test_every_usual_client_call_is_answered_with_no_assistant_settings(ready):
    listed = http_json(f"{ready.url}/v1/models")
    assert {model["id"] for model in listed["data"]} == {"chatty:latest", "finder:latest"}
    answer = json.loads(ready.ask("/v1/chat/completions", {"model": "chatty", "messages": HELLO}))
    assert answer["choices"][0]["message"]["content"] == "hi"
    streamed = ready.ask("/v1/chat/completions", {"model": "chatty", "messages": HELLO, "stream": True})
    pieces = [json.loads(line[len("data: "):]) for line in streamed.splitlines() if line.startswith("data: {")]
    assert "".join(piece["choices"][0]["delta"].get("content", "") for piece in pieces) == "hi"
    assert streamed.rstrip().endswith("data: [DONE]")
    vectors = json.loads(ready.ask("/v1/embeddings", {"model": "finder", "input": "hi"}))
    assert vectors["data"][0]["embedding"] == [0.1, 0.2]


def test_a_key_is_neither_needed_nor_checked(ready):
    body = {"model": "chatty", "messages": HELLO}
    assert ready.ask("/v1/chat/completions", body) == ready.ask("/v1/chat/completions", body, key="made-up")


def test_nothing_said_from_install_to_answer_names_a_sister_project(engine):
    said = [engine.run("--help"), engine.check(), engine.install_stand_in()]
    engine.start()
    said.append(engine.check())
    engine.add_models()
    engine.ask("/v1/chat/completions", {"model": "chatty", "messages": HELLO})
    said.append(engine.check())
    engine.stop()
    everything = "\n".join([*(finished.stdout + finished.stderr for finished in said), engine.log.read_text()])
    assert "loading chatty:latest" in everything
    assert SISTER_PROJECTS.findall(everything.replace(str(engine.folder), "").replace(str(REPO), "")) == []


def test_the_page_for_any_program_says_what_an_amd_card_needs():
    page = (REPO / "docs" / "any-program.md").read_text()
    first_step = page[page.index("**Step 1.**"):page.index("**Step 2.**")]
    assert "AMD" in first_step and "`runtimes.vulkan`" in first_step and "(amd.md)" in first_step


def test_a_missing_runtime_is_said_plainly_and_without_its_path(engine):
    engine.start()
    engine.add_models()
    status, body = error_of(lambda: engine.ask("/v1/chat/completions", {"model": "chatty", "messages": HELLO}))
    message = body["error"]["message"]
    assert status == 500 and "the model runtime could not be started" in message and "arty_engine check" in message
    assert str(engine.folder) not in message and "Errno" not in message
    log = engine.log.read_text()
    assert f"the model runtime {engine.runtime_folder / 'server'} could not be started: No such file or directory" in log
    assert str(engine.runtime_folder / "server") in log and "Traceback" not in log


def test_an_empty_store_says_how_to_get_a_model(engine):
    engine.start()
    engine.stop()
    warning = next(line for line in engine.log.read_text().splitlines() if "no models found" in line)
    assert "/api/pull" in warning and "docs/any-program.md" in warning


@pytest.mark.parametrize(("text", "expected"), [(None, "No such file or directory"), ("{", "Expecting"),
                                                ('{"stroe": 1}', "unknown settings stroe"), ("[1]", "a JSON object")])
def test_a_bad_settings_file_stops_the_start_in_one_line(engine, text, expected):
    engine.settings_file.unlink() if text is None else engine.settings_file.write_text(text)
    finished = engine.run("--config", str(engine.settings_file))
    assert finished.returncode == 1 and len(finished.stderr.splitlines()) == 1
    assert finished.stderr.startswith("config is not good: ") and expected in finished.stderr
    assert str(engine.settings_file) in finished.stderr


def test_a_taken_address_stops_the_start_in_one_line(engine):
    with socket.create_server(("127.0.0.1", int(engine.address.rsplit(":", 1)[1]))):
        finished = engine.run("--config", str(engine.settings_file))
    assert finished.returncode == 1 and "Traceback" not in finished.stdout + finished.stderr
    assert finished.stderr.splitlines() == [f"cannot listen on {engine.address}: Address already in use"]


def test_the_page_s_settings_are_ones_the_engine_reads(tmp_path):
    written = re.search(r"engine\.json <<EOF\n(.*?)\nEOF", PAGE.read_text(), re.DOTALL).group(1)
    settings = tmp_path / "engine.json"
    settings.write_text(written.replace("$HOME", str(tmp_path)))
    config = load_config(str(settings))
    assert all(place.startswith(str(tmp_path)) for place in (config.store, config.state_dir, config.runner_binary))


@pytest.mark.parametrize(("changed", "expected"), [
    ({"listen": "11438"}, "listen is '11438', but it must be an address and a port"),
    ({"listen": "127.0.0.1:99999"}, "an address and a port from 0 to 65535"),
    ({"listen": 11438}, "listen must be text"), ({"listen": None}, "listen must be text"),
    ({"store": 5}, "store must be text"), ({"store": None}, "store must be text"),
    ({"state_dir": None}, "state_dir must be text"), ({"runner_binary": 5}, "runner_binary must be text"),
    ({"model_roots": [5]}, "model_roots must be a list of folders"), ({"library_path": None}, "library_path must be a list of folders")])
def test_a_setting_that_cannot_work_stops_every_way_in_with_one_line(engine, changed, expected):
    engine.write_settings(**changed)
    for arguments in ((), ("--check-config",)):
        finished = engine.run(*arguments, "--config", str(engine.settings_file))
        assert finished.returncode == 1 and len(finished.stderr.splitlines()) == 1, finished.stderr
        assert finished.stderr.startswith("config is not good: ") and expected in finished.stderr
    checked = engine.check()
    assert checked.returncode == 1 and expected in checked.stdout and "Traceback" not in checked.stderr


def test_a_bad_address_on_the_command_line_stops_the_start_in_one_line(engine):
    finished = engine.run("--config", str(engine.settings_file), "--listen", "11438")
    assert finished.returncode == 1 and len(finished.stderr.splitlines()) == 1 and "listen is '11438'" in finished.stderr


def test_a_host_that_is_no_name_stops_the_start_in_one_line(engine):
    host = "é" * 70
    engine.write_settings(listen=f"{host}:11438")
    finished = engine.run("--config", str(engine.settings_file))
    assert finished.returncode == 1 and len(finished.stderr.splitlines()) == 1
    assert finished.stderr.startswith(f"cannot listen on {host}:11438: ")


@pytest.mark.parametrize(("text", "expected"), [("{", "Expecting"), ("[1]", "a JSON object"), ('{"short": 1}', "invalid model name")])
def test_broken_short_names_stop_the_start_in_one_line(engine, text, expected):
    short_names = engine.folder / "short.json"
    short_names.write_text(text)
    engine.write_settings(short_names_file=str(short_names))
    finished = engine.run("--config", str(engine.settings_file))
    assert finished.returncode == 1 and len(finished.stderr.splitlines()) == 1
    assert finished.stderr.startswith(f"config is not good: {short_names}: ") and expected in finished.stderr


@pytest.mark.parametrize("setting", ["state_dir", "store"])
def test_a_folder_that_cannot_be_read_stops_the_start_in_one_line(engine, closed, setting):
    engine.write_settings(**{setting: str(closed)})
    finished = engine.run("--config", str(engine.settings_file))
    assert finished.returncode == 1 and len(finished.stderr.splitlines()) == 1
    assert finished.stderr.startswith(f"config is not good: {closed}/") and "Permission denied" in finished.stderr


def test_a_state_dir_that_is_a_file_stops_the_start_in_one_line(engine):
    engine.write_settings(state_dir=str(engine.settings_file))
    finished = engine.run("--config", str(engine.settings_file))
    assert finished.returncode == 1 and len(finished.stderr.splitlines()) == 1 and "Not a directory" in finished.stderr
