import json
import threading
import urllib.request

import pytest

from arty_engine import recipes, store
from arty_engine.store import MANIFEST_SUFFIX, engine_manifest, parse_name, write_manifest
from engine_harness import RunningEngine, error_of, http_json

SOURCE = "qwen3:14b"
TIMEOUT_SECONDS = 10


@pytest.fixture
def engine(tmp_path):
    running = RunningEngine(tmp_path, {})
    yield running
    running.close()


def posted(engine, path: str, body: dict) -> bytes:
    request = urllib.request.Request(f"{engine.url}{path}", data=json.dumps(body).encode(), method="POST")
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as answer:
        return answer.read()


def test_a_second_copy_is_refused_while_the_first_one_writes(engine, monkeypatch):
    started, finish = threading.Event(), threading.Event()
    copy = recipes.copy

    def slow_copy(*arguments):
        started.set()
        finish.wait(TIMEOUT_SECONDS)
        return copy(*arguments)

    monkeypatch.setattr(recipes, "copy", slow_copy)
    body = {"source": SOURCE, "destination": "copied"}
    first = threading.Thread(target=posted, args=(engine, "/api/copy", body), daemon=True)
    first.start()
    assert started.wait(TIMEOUT_SECONDS)
    monkeypatch.setattr(recipes, "copy", copy)
    try:
        status, answer = error_of(lambda: http_json(f"{engine.url}/api/copy", body))
    finally:
        finish.set()
        first.join(TIMEOUT_SECONDS)
    assert status == 409 and "copy when it is done" in answer["error"]
    assert "copied:latest" in [model["name"] for model in http_json(f"{engine.url}/api/tags")["models"]]


def test_the_longest_tag_a_folder_can_hold_is_written(tmp_path):
    name = parse_name("copied:" + "t" * (255 - len(MANIFEST_SUFFIX)))
    assert write_manifest(tmp_path, name, engine_manifest([])).is_file()


def test_two_writers_of_one_manifest_never_share_a_partial_file(tmp_path, monkeypatch):
    name = parse_name("copied")
    sync = store.os.fsync

    def another_writer_in_the_middle(descriptor):
        monkeypatch.setattr(store.os, "fsync", sync)
        write_manifest(tmp_path, name, engine_manifest([]))
        sync(descriptor)

    monkeypatch.setattr(store.os, "fsync", another_writer_in_the_middle)
    written = write_manifest(tmp_path, name, {**engine_manifest([]), "created_from": "the first writer"})
    assert json.loads(written.read_text())["created_from"] == "the first writer"
    assert [path.name for path in written.parent.iterdir()] == [written.name]


def test_an_old_leftover_is_never_written_into(tmp_path):
    path = parse_name("copied").manifest_path(tmp_path)
    path.parent.mkdir(parents=True)
    leftover = path.with_name(path.name + ".partial")
    leftover.write_text("half")
    write_manifest(tmp_path, parse_name("copied"), engine_manifest([]))
    assert leftover.read_text() == "half"


def test_a_write_that_fails_leaves_no_partial_file(tmp_path, monkeypatch):
    def full_disk(descriptor):
        raise OSError("no room")

    monkeypatch.setattr(store.os, "fsync", full_disk)
    with pytest.raises(OSError, match="no room"):
        write_manifest(tmp_path, parse_name("copied"), engine_manifest([]))
    assert not list(tmp_path.rglob("*.partial"))


def test_the_partial_file_keeps_the_ending_the_cleanup_tool_looks_for(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(store.os, "fsync", lambda descriptor: seen.extend(tmp_path.rglob("*.partial")))
    write_manifest(tmp_path, parse_name("copied"), engine_manifest([]))
    assert len(seen) == 1
