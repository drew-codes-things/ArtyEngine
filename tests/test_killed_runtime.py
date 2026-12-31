import json
import logging
import signal
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

import stand_in_killed
from engine_harness import RunningEngine

MODEL = "qwen3:14b"
WAYS = ("/api/chat", "/v1/chat/completions", "/completion")
ONCE, ALWAYS = 1, 99
REPO = Path(__file__).resolve().parents[1]
STARTS_OF_A_RUNTIME = ("deploy/arty-engine.service", "deploy/arty-engine-worker.service", "tools/container/engine-restart.sh")


@pytest.fixture
def engine(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    running = RunningEngine(tmp_path, {}, vram_budget_mb=100000, auto_ctx=False)
    launched = []

    def launch(arguments, env=None, **options):
        launched.append(subprocess.Popen([sys.executable, stand_in_killed.__file__, *arguments[1:]], env=env, **options))
        return launched[-1]

    running.launched = launched
    running.engine.pool.launcher = launch
    monkeypatch.setenv(stand_in_killed.DEATHS_LEFT, str(tmp_path / "deaths"))
    yield running
    running.close()


def deaths_to_come(tmp_path: Path, count: int) -> None:
    (tmp_path / "deaths").write_text(str(count))


def ask(engine, way: str, stream: bool) -> tuple[int, str]:
    asked = {"prompt": "hi"} if way == "/completion" else {"messages": [{"role": "user", "content": "hi"}]}
    body = {"model": MODEL, "stream": stream, **asked}
    request = urllib.request.Request(f"{engine.url}{way}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


def ended_with(engine) -> list[int | None]:
    return [process.poll() for process in engine.launched]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("way", WAYS)
def test_a_runtime_killed_before_its_answer_is_loaded_again_and_asked_again(engine, tmp_path, way, stream):
    deaths_to_come(tmp_path, ONCE)
    status, said = ask(engine, way, stream)
    assert status == 200 and "error" not in said and '"content": "h"' in said
    assert ended_with(engine) == [-signal.SIGKILL, None]


@pytest.mark.parametrize("way", WAYS)
def test_a_whole_answer_cut_by_a_kill_is_asked_again(engine, tmp_path, monkeypatch, way):
    monkeypatch.setenv(stand_in_killed.PART_SENT, "1")
    deaths_to_come(tmp_path, ONCE)
    status, said = ask(engine, way, False)
    assert status == 200 and '"content": "h"' in said
    assert ended_with(engine) == [-signal.SIGKILL, None]


@pytest.mark.parametrize("part_sent", ["1", stand_in_killed.INSIDE_A_CHUNK])
@pytest.mark.parametrize("way", WAYS)
def test_a_stream_cut_by_a_kill_ends_with_an_error_and_the_next_request_loads_the_model(engine, tmp_path, monkeypatch, way, part_sent):
    monkeypatch.setenv(stand_in_killed.PART_SENT, part_sent)
    deaths_to_come(tmp_path, ONCE)
    _, said = ask(engine, way, True)
    assert "stopped before its end" in said and "IncompleteRead" not in said and '"done": true' not in said and "[DONE]" not in said
    status, said = ask(engine, way, True)
    assert status == 200 and "error" not in said
    assert ended_with(engine) == [-signal.SIGKILL, None]


@pytest.mark.parametrize("part_sent", ["", "1"])
@pytest.mark.parametrize("way", WAYS)
def test_a_runtime_killed_every_time_is_tried_twice_and_then_the_error_is_told(engine, tmp_path, monkeypatch, caplog, way, part_sent):
    monkeypatch.setenv(stand_in_killed.PART_SENT, part_sent)
    deaths_to_come(tmp_path, ALWAYS)
    status, said = ask(engine, way, False)
    assert status == 500 and "the model runner stopped answering" in said and "IncompleteRead" not in said
    assert ended_with(engine) == [-signal.SIGKILL, -signal.SIGKILL]
    assert "died too" in caplog.text


@pytest.mark.parametrize("start", STARTS_OF_A_RUNTIME)
def test_a_service_with_a_runtime_goes_on_when_the_kernel_kills_one_process(start):
    assert "OOMPolicy=continue" in (REPO / start).read_text()
