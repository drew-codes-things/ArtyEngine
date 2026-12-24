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


def test_a_missing_runtime_is_said_plainly_and_without_its_path(engine):
    engine.start()
    engine.add_models()
    status, body = error_of(lambda: engine.ask("/v1/chat/completions", {"model": "chatty", "messages": HELLO}))
    message = body["error"]["message"]
    assert status == 500 and "the model runtime could not be started" in message and "arty_engine check" in message
    assert str(engine.folder) not in message and "Errno" not in message
    log = engine.log.read_text()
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
