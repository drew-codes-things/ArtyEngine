import json
import socketserver
import urllib.request

import pytest

from arty_engine.pull import PullError
from engine_harness import RunningEngine, error_of, http_json

SOURCE = "qwen3:14b"
SUCCESS = b'"status": "success"'
LAST_CHUNK = b"0\r\n\r\n"
TIMEOUT_SECONDS = 10


def pull_that_succeeds(name, progress, source=None):
    progress({"status": "pulling manifest"})
    progress({"status": "success"})
    return False


@pytest.fixture
def engine(tmp_path, monkeypatch):
    running = RunningEngine(tmp_path, {})
    monkeypatch.setattr(running.engine.puller, "check", lambda name, source=None: None)
    monkeypatch.setattr(running.engine.puller, "pull", pull_that_succeeds)
    yield running
    running.close()


@pytest.fixture
def answer_writes(engine, monkeypatch):
    writes = []
    write = socketserver._SocketWriter.write

    def held(writer, data):
        writes.append((bytes(data), engine.engine.pull_lock.locked()))
        return write(writer, data)

    monkeypatch.setattr(socketserver._SocketWriter, "write", held)
    return writes


def posted(engine, path: str, body: dict, method: str = "POST") -> bytes:
    request = urllib.request.Request(f"{engine.url}{path}", data=json.dumps(body).encode(), method=method)
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as answer:
        return answer.read()


def locked_at(writes: list, wanted) -> list[bool]:
    found = [locked for data, locked in writes if wanted(data)]
    assert found, writes
    return found


def locked_for_the_end(writes: list) -> list[bool]:
    return locked_at(writes, lambda data: SUCCESS in data or data == LAST_CHUNK)


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("path, body", [
    ("/api/pull", {"model": SOURCE}),
    ("/api/create", {"model": "made", "from": SOURCE}),
])
def test_the_lock_is_free_before_the_answer_ends(engine, answer_writes, path, body, stream):
    posted(engine, path, {**body, "stream": stream})
    assert not any(locked_for_the_end(answer_writes))


@pytest.mark.parametrize("path, body, method", [
    ("/api/copy", {"source": SOURCE, "destination": "copied"}, "POST"),
    ("/api/rename", {"model": "copied", "new_name": "renamed"}, "POST"),
    ("/api/delete", {"model": "copied"}, "DELETE"),
])
def test_the_lock_is_free_when_a_short_answer_goes_out(engine, answer_writes, path, body, method):
    posted(engine, "/api/copy", {"source": SOURCE, "destination": "copied"})
    answer_writes.clear()
    posted(engine, path, body, method)
    assert not any(locked_at(answer_writes, lambda data: True))


def test_progress_is_streamed_while_the_pull_still_holds_the_lock(engine, answer_writes):
    answer = posted(engine, "/api/pull", {"model": SOURCE})
    assert locked_at(answer_writes, lambda data: b"pulling manifest" in data) == [True]
    assert not any(locked_for_the_end(answer_writes))
    assert answer.count(SUCCESS) == 1


@pytest.mark.parametrize("stream", [True, False])
def test_a_pull_that_fails_releases_the_lock_before_the_error(engine, answer_writes, monkeypatch, stream):
    def pull(name, progress, source=None):
        progress({"status": "pulling manifest"})
        raise PullError("the hub is gone")

    monkeypatch.setattr(engine.engine.puller, "pull", pull)
    body = {"model": SOURCE, "stream": stream}
    if stream:
        posted(engine, "/api/pull", body)
    else:
        error_of(lambda: posted(engine, "/api/pull", body))
    assert not any(locked_at(answer_writes, lambda data: b"the hub is gone" in data or data == LAST_CHUNK))
    assert not engine.engine.pull_lock.locked()


@pytest.mark.parametrize("path, body", [
    ("/api/create", {"model": "made", "from": "nope"}),
    ("/api/copy", {"source": "nope", "destination": "copied"}),
])
def test_a_write_that_fails_releases_the_lock_before_the_error(engine, answer_writes, path, body):
    status, _ = error_of(lambda: posted(engine, path, body))
    assert status == 404
    assert not any(locked_at(answer_writes, lambda data: b"nope" in data))
    assert not engine.engine.pull_lock.locked()
