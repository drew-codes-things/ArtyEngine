import json
import time
import urllib.request

import pytest

from arty_engine.promptdisk import FILE_PREFIX
from engine_harness import RunningEngine, error_of, http_json
from fake_slots import SlotRuntime
from test_promptdisk import MODEL, QUESTIONS, RELEASE, SETUP, chat_body, no_quiet_time

__all__ = ["no_quiet_time"]

pytestmark = pytest.mark.time_limit(60)


@pytest.fixture
def served(tmp_path):
    runtime = SlotRuntime(tmp_path)
    engine = RunningEngine(tmp_path, runtime.launcher.replies, vram_budget_mb=100000, pull_keep_free_mb=0, main_model=MODEL,
                           runner_binary=str(tmp_path / RELEASE / "arty-runtime-server"))
    yield engine, runtime
    engine.close()


@pytest.mark.parametrize("path", ["/api/chat", "/v1/chat/completions"])
@pytest.mark.parametrize("stream", [False, True])
def test_chats_of_both_protocols_are_compared_and_the_status_shows_the_result(served, path, stream):
    engine, runtime = served
    for question in QUESTIONS:
        if stream:
            read_stream(f"{engine.url}{path}", {"model": MODEL, "stream": True, **chat_body(question)})
        else:
            http_json(f"{engine.url}{path}", {"model": MODEL, "stream": False, **chat_body(question)})
    wait_until_idle(engine)
    engine.engine.pool.prompts.tick()
    status = http_json(f"{engine.url}/api/status")["saved_prompts"]
    assert status["on_for"] == [MODEL] and status["problems"] == {} and status["limit_mb"] == 2048
    entry = status["saved"][0]
    assert entry["model"] == MODEL and entry["tokens"] >= len(SETUP) and entry["size_bytes"] == status["size_bytes"] > 0
    assert entry["read_seconds"] >= 0.05 and entry["gained_seconds"] is None


def read_stream(url: str, body: dict) -> None:
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        assert response.read()


def wait_until_idle(engine: RunningEngine) -> None:
    while any(runner.in_flight for runner in engine.engine.pool.loaded()):
        time.sleep(0.01)


def test_the_slot_route_cannot_name_the_files_and_does_not_count_them(served, monkeypatch):
    engine, runtime = served
    monkeypatch.setattr("arty_engine.compat.MOST_SLOT_FILES", 1)
    http_json(f"{engine.url}/api/chat", {"model": MODEL, "stream": False, **chat_body(QUESTIONS[0])})
    name = f"{FILE_PREFIX}abc.state"
    (runtime.folder / name).write_bytes(b"x")
    status, _ = error_of(lambda: http_json(f"{engine.url}/slots/0?action=restore", {"model": MODEL, "filename": name}))
    assert status == 400
    assert http_json(f"{engine.url}/slots/0?action=save", {"model": MODEL, "filename": "mine.bin"})["filename"] == "mine.bin"


def test_changed_adapters_turn_it_off_for_that_runner(served):
    engine, runtime = served
    runtime.launcher.replies["/lora-adapters"] = {"json": []}
    http_json(f"{engine.url}/lora-adapters", {"model": MODEL, "adapters": [{"id": 0, "scale": 0.5}]})
    assert engine.engine.pool.loaded()[0].prompt_launch == ""


def test_deleting_and_renaming_a_model_remove_its_files(served):
    engine, runtime = served
    http_json(f"{engine.url}/api/copy", {"source": MODEL, "destination": "mine:1b"})
    folder = runtime.folder.parent / "mine_1b"
    folder.mkdir(parents=True)
    left = folder / f"{FILE_PREFIX}abc.state"
    left.write_bytes(b"x")
    http_json(f"{engine.url}/api/rename", {"model": "mine:1b", "new_name": "ours:1b"})
    assert not left.exists()
    folder = runtime.folder.parent / "ours_1b"
    folder.mkdir()
    left = folder / f"{FILE_PREFIX}abc.state"
    left.write_bytes(b"x")
    delete(f"{engine.url}/api/delete", {"model": "ours:1b"})
    assert not left.exists()


def delete(url: str, body: dict) -> None:
    request = urllib.request.Request(url, data=json.dumps(body).encode(), method="DELETE", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        assert response.status == 200
