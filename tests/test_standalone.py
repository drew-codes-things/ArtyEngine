import json

import pytest

from engine_harness import error_of, http_json
from standalone_engine import StandaloneEngine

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


def test_a_missing_runtime_is_said_plainly_and_without_its_path(engine):
    engine.start()
    engine.add_models()
    status, body = error_of(lambda: engine.ask("/v1/chat/completions", {"model": "chatty", "messages": HELLO}))
    message = body["error"]["message"]
    assert status == 500 and "the model runtime could not be started" in message and "arty_engine check" in message
    assert str(engine.folder) not in message and "Errno" not in message
    log = engine.log.read_text()
    assert str(engine.runtime_folder / "server") in log and "Traceback" not in log
