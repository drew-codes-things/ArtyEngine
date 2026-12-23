import http.client
import json
import logging
import threading
import time
import urllib.request

import pytest

from arty_engine import logs, server
from arty_engine.logs import LogFileReader, RecentLog, RecentLogReader
from arty_engine.scrub import CUT, MOST_LINE_CHARS, capped, hide_secrets, scrub
from engine_harness import RunningEngine, error_of, http_json

MODEL = "qwen3:14b"
WAIT_SECONDS = 20
MEGABYTE = 1024 * 1024
MOST_SCRUB_SECONDS = 10
RUNTIME_WORD = "ll" + "ama"


@pytest.fixture
def running(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "LOG_POLL_SECONDS", 0.02)
    engine = RunningEngine(tmp_path, {}, default_keep_alive="-1")
    server.log.addHandler(engine.engine.recent_log)
    yield engine
    server.log.removeHandler(engine.engine.recent_log)
    engine.engine.pool.closing = True
    engine.close()


def model_log(running, text: str):
    path = running.engine.pool._log_path(MODEL)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "ab") as handle:
        handle.write(text.encode())


def asked(running, headers: dict, path="/api/logs") -> tuple[int, dict]:
    connection = http.client.HTTPConnection("127.0.0.1", running.http.server_address[1], timeout=WAIT_SECONDS)
    connection.putrequest("GET", path, skip_host=True)
    for name, value in headers.items():
        connection.putheader(name, value)
    connection.endheaders()
    response = connection.getresponse()
    return response.status, json.loads(response.read())


def test_the_engine_s_own_log_is_shown(running):
    logging.getLogger("arty-engine.runner").warning("a line of the pool")
    answer = http_json(f"{running.url}/api/logs")
    assert answer["model"] is None and answer["lines"][-1].endswith("WARNING arty-engine.runner a line of the pool")


def test_a_traceback_is_several_lines(running):
    try:
        raise ValueError("broken on purpose")
    except ValueError:
        server.log.exception("it failed")
    lines = http_json(f"{running.url}/api/logs?lines=5")["lines"]
    assert len(lines) == 5 and lines[-1] == "ValueError: broken on purpose"


def test_a_model_s_log_is_shown_by_any_name_with_its_unfinished_last_line(running):
    model_log(running, "one\r\ntwo\nthree\nlast words")
    assert http_json(f"{running.url}/api/logs?model=library/qwen3:14b&lines=2") == {"model": MODEL, "lines": ["three", "last words"]}
    assert http_json(f"{running.url}/api/logs?model={MODEL}&lines=0")["lines"] == []


def test_a_model_never_loaded_has_an_empty_log_and_an_unknown_one_is_not_found(running):
    assert http_json(f"{running.url}/api/logs?model={MODEL}")["lines"] == []
    assert error_of(lambda: http_json(f"{running.url}/api/logs?model=nobody"))[0] == 404


@pytest.mark.parametrize("query", ["lines=-1", "lines=5001", "lines=many", "follow=perhaps"])
def test_an_odd_question_is_refused(running, query):
    assert error_of(lambda: http_json(f"{running.url}/api/logs?{query}"))[0] == 400


def test_following_sends_the_newest_lines_then_each_new_one(running):
    model_log(running, "one\ntwo\n")
    with urllib.request.urlopen(f"{running.url}/api/logs?model={MODEL}&follow=true&lines=1", timeout=WAIT_SECONDS) as response:
        assert json.loads(response.readline()) == {"line": "two"}
        model_log(running, "three api_key=made-up")
        time.sleep(0.2)
        model_log(running, "-secret end\nfour\n")
        assert json.loads(response.readline()) == {"line": "three api_key=(hidden) end"}
        assert json.loads(response.readline()) == {"line": "four"}


def test_a_quiet_log_sends_an_empty_line_and_the_stream_ends_with_the_engine(running, monkeypatch):
    monkeypatch.setattr(server, "QUIET_LOG_SECONDS", 0.05)
    with urllib.request.urlopen(f"{running.url}/api/logs?model={MODEL}&follow=true", timeout=WAIT_SECONDS) as response:
        assert response.readline() == b"\n"
        running.engine.pool.closing = True
        assert response.read().strip() == b""


def test_only_so_many_follow_at_once(running, monkeypatch):
    monkeypatch.setattr(running.engine, "log_followers", threading.BoundedSemaphore(1))
    url = f"{running.url}/api/logs?follow=true"
    model_log(running, "one\n")
    with urllib.request.urlopen(f"{url}&model={MODEL}", timeout=WAIT_SECONDS) as response:
        response.readline()
        assert error_of(lambda: http_json(url))[0] == 429


def test_the_key_of_a_running_runtime_is_hidden_wherever_it_shows(running):
    engine = running.engine
    runner, _ = engine.pool.acquire(engine.store.get(MODEL), None)
    engine.pool.release(runner, None)
    server.log.warning("the runtime said %s", runner.api_key)
    text = json.dumps(http_json(f"{running.url}/api/logs"))
    assert runner.api_key not in text and "the runtime said (hidden)" in text


@pytest.mark.parametrize("headers", [{"Host": "localhost", "X-Forwarded-For": "192.0.2.7"}, {"Host": "engine.example"}, {}])
def test_logs_are_kept_from_a_proxy_and_from_another_host_name(tmp_path, headers):
    engine = RunningEngine(tmp_path, {}, listen="0.0.0.0:11438")
    try:
        assert asked(engine, {"Host": "localhost:11438"})[0] == 200
        assert asked(engine, headers)[0] == 403
    finally:
        engine.close()


def test_logs_are_kept_from_another_machine(running, monkeypatch):
    monkeypatch.setattr(server, "is_this_machine", lambda address: False)
    assert asked(running, {"Host": "localhost"})[0] == 403


@pytest.mark.parametrize("line,shown", [
    ("Authorization: Bearer abc.def-123", "Authorization: Bearer (hidden)"),
    ('{"authorization": "Basic dXNlcjpwYXNz"}', '{"authorization": "Basic (hidden)"}'),
    ("sent bearer abcdefgh12345", "sent bearer (hidden)"),
    ("MADE_UP_API_KEY=abc123 next", "MADE_UP_API_KEY=(hidden) next"),
    ('"client_secret": "abc123", "a": 1', '"client_secret": "(hidden)", "a": 1'),
    ("HF_TOKEN=abc123", "HF_TOKEN=(hidden)"),
    ("run --api-key abc123 --port 5", "run --api-key (hidden) --port 5"),
    ("using hf_madeupmadeup1 now", "using (hidden) now"),
    ("https://user:pass@files.example/a", "https://(hidden)@files.example/a"),
    ("https://files.example/a?x=1&X-Amz-Signature=abc&y=2", "https://files.example/a?x=1&X-Amz-Signature=(hidden)&y=2"),
])
def test_a_secret_is_hidden(line, shown):
    assert hide_secrets(line) == shown


@pytest.mark.parametrize("line", ["eos_token = 151645", "print_info: EOS token = 151645", "--api-key-file /state/keys/a.key --port 5",
                                  "basic information about the model", "prompt tokens: 12, 35.2 tokens per second"])
def test_an_ordinary_line_is_left_alone(line):
    assert hide_secrets(line) == line


def test_a_log_longer_than_one_read_starts_at_a_whole_line(tmp_path, monkeypatch):
    monkeypatch.setattr(logs, "READ_BYTES", 10)
    path = tmp_path / "a.log"
    path.write_bytes(b"first line\nabc\ndef\n")
    reader = LogFileReader(path)
    assert reader.last(9, with_unfinished=False) == ["abc", "def"]
    with open(path, "ab") as handle:
        handle.write(b"a line longer than ten\nx\n")
    seen = [reader.fresh() for _ in range(4)]
    assert "".join(line for lines in seen for line in lines) == "a line longer than tenx"


def test_a_log_that_was_emptied_is_read_from_its_start(tmp_path):
    path = tmp_path / "a.log"
    path.write_bytes(b"an old line\n")
    reader = LogFileReader(path)
    reader.last(5, with_unfinished=False)
    path.write_bytes(b"new\n")
    assert reader.fresh() == ["new"] and reader.fresh() == []


def test_a_slow_reader_of_the_engine_log_gets_what_is_still_kept(monkeypatch):
    monkeypatch.setattr(logs, "MOST_LINES", 3)
    recent = RecentLog()
    reader = RecentLogReader(recent)
    for number in range(5):
        recent.handle(logging.makeLogRecord({"msg": f"line {number}", "levelname": "INFO", "name": "x"}))
    assert [line[-1] for line in reader.fresh()] == ["2", "3", "4"] and reader.fresh() == []


@pytest.mark.parametrize("piece", ["-", "--", "--a", "--token", "--token ", "-token", " --", "a-", "x-", "_", " ", "\t", "=", ":", "?", "&", "#", "/", "://",
                                   "https://", "://a:", "://a@", "&x-amz-", "?token=", "token", "token ", "token:", "token\"", "\"", "'", "\\",
                                   "authorization", "authorization:", "authorization: bearer ", "bearer ", "cookie", "x-a", "key ", "key=",
                                   "secret", "password", "prompt", "a", "A1", "a.", "eyJ", "sk-", "ghp_", "-----BEGIN ", "PRIVATE KEY",
                                   f"{RUNTIME_WORD}-", f"{RUNTIME_WORD} ", f"{RUNTIME_WORD}:", RUNTIME_WORD, f"lib{RUNTIME_WORD}"])
def test_a_hostile_line_of_a_megabyte_is_scrubbed_in_linear_time(piece):
    line = "/" + piece * (MEGABYTE // len(piece)) + "\n"
    started = time.perf_counter()
    hide_secrets(scrub(line))
    assert time.perf_counter() - started < MOST_SCRUB_SECONDS


def test_logs_with_hostile_paths_are_shown_quickly(tmp_path):
    engine = RunningEngine(tmp_path, {})
    server.log.addHandler(engine.engine.recent_log)
    try:
        for _ in range(3):
            server.log.warning("refused GET /%s from 192.0.2.7: no valid API key", "-" * 30000)
        started = time.perf_counter()
        lines = http_json(f"{engine.url}/api/logs")["lines"]
        assert time.perf_counter() - started < MOST_SCRUB_SECONDS
        assert len(lines) == 3 and all(line.endswith("refused GET" + CUT) for line in lines)
    finally:
        server.log.removeHandler(engine.engine.recent_log)
        engine.close()


def test_a_long_line_is_cut_before_the_word_that_does_not_fit():
    fits = "a" * MOST_LINE_CHARS
    assert capped(fits) == fits and capped("b " + fits) == "b" + CUT
    cut = capped("some words " * MOST_LINE_CHARS)
    assert len(cut) <= MOST_LINE_CHARS and cut.endswith("words" + CUT) and capped(cut) == cut
