import json
import urllib.request

import pytest

from arty_engine.config import Config, load_config
from engine_harness import RunningEngine, error_of, http_json
from fake_store import QWEN3, add_model

OLD_NAME = "hf.co/Someone/Big-GGUF:Q2_K"
NEW_NAME = "big-27b-q2:latest"
REPLIES = {"/v1/chat/completions": lambda body: {"json": {"choices": [{"finish_reason": "stop", "message": {"content": "hi"}}]}}}
CHAT = {"stream": False, "messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture
def engine(tmp_path):
    add_model(tmp_path / "own", "big-27b-q2", "latest", QWEN3, {"blk.0.w": (10, 10)})
    running = RunningEngine(tmp_path, REPLIES, model_aliases={OLD_NAME: "big-27b-q2"},
                            extra_args={NEW_NAME: ["--marker-for-big"]})
    yield running
    running.close()


def listed(engine) -> list[str]:
    return [model["name"] for model in http_json(f"{engine.url}/api/tags")["models"]]


def test_an_old_name_answers_as_the_model_it_now_names(engine):
    reply = http_json(f"{engine.url}/api/chat", {"model": OLD_NAME, **CHAT})
    assert reply["done"] is True and reply["model"] == NEW_NAME
    assert http_json(f"{engine.url}/api/show", {"model": OLD_NAME})["details"]["family"] == "qwen3"
    assert http_json(f"{engine.url}/v1/models/{OLD_NAME}")["id"] == NEW_NAME


def test_old_names_stay_out_of_every_model_list(engine):
    assert NEW_NAME in listed(engine) and OLD_NAME not in listed(engine)
    ids = [entry["id"] for entry in http_json(f"{engine.url}/v1/models")["data"]]
    assert NEW_NAME in ids and OLD_NAME not in ids


def test_the_old_and_new_name_share_one_runner_and_its_settings(engine):
    http_json(f"{engine.url}/api/chat", {"model": NEW_NAME, **CHAT})
    http_json(f"{engine.url}/api/chat", {"model": OLD_NAME, **CHAT})
    assert len(engine.launcher.launched) == 1
    assert "--marker-for-big" in engine.launcher.launched[0].arguments
    assert [model["name"] for model in http_json(f"{engine.url}/api/ps")["models"]] == [NEW_NAME]


def test_an_old_name_unloads_the_model_it_names(engine):
    http_json(f"{engine.url}/api/generate", {"model": NEW_NAME})
    http_json(f"{engine.url}/api/generate", {"model": OLD_NAME, "keep_alive": 0})
    assert http_json(f"{engine.url}/api/ps")["models"] == []


def test_a_manifest_still_installed_under_the_old_name_is_hidden_and_the_alias_wins(tmp_path):
    add_model(tmp_path / "own", "big-27b-q2", "latest", QWEN3, {"blk.0.w": (10, 10)})
    add_model(tmp_path / "own", "old-big", "q2", QWEN3, {"blk.0.w": (12, 12)})
    running = RunningEngine(tmp_path, REPLIES, model_aliases={"old-big:q2": NEW_NAME})
    try:
        assert "old-big:q2" not in listed(running)
        assert http_json(f"{running.url}/api/chat", {"model": "old-big:q2", **CHAT})["model"] == NEW_NAME
    finally:
        running.close()


def test_an_old_name_is_never_deleted_or_written(engine):
    request = urllib.request.Request(f"{engine.url}/api/delete", data=json.dumps({"model": OLD_NAME}).encode(), method="DELETE")
    status, body = error_of(lambda: urllib.request.urlopen(request, timeout=30))
    assert status == 409 and "model_aliases" in body["error"] and NEW_NAME in body["error"]
    assert NEW_NAME in listed(engine)
    status, body = error_of(lambda: http_json(f"{engine.url}/api/copy", {"source": NEW_NAME, "destination": OLD_NAME}))
    assert status == 409 and "model_aliases" in body["error"]
    status, body = error_of(lambda: http_json(f"{engine.url}/api/create", {"model": OLD_NAME, "from": NEW_NAME, "stream": False}))
    assert status == 409 and "model_aliases" in body["error"]


def test_pulling_an_old_name_finds_the_model_it_names_installed(engine):
    assert http_json(f"{engine.url}/api/pull", {"model": OLD_NAME, "stream": False}) == {"status": "success"}
    assert listed(engine).count(NEW_NAME) == 1 and OLD_NAME not in listed(engine)


def test_a_copy_from_an_old_name_copies_the_model_it_names(engine):
    http_json(f"{engine.url}/api/copy", {"source": OLD_NAME, "destination": "big-copy"})
    assert "big-copy:latest" in listed(engine)


@pytest.mark.parametrize("aliases, problem", [
    (["old"], "object"),
    ({"old:1": 5}, "name"),
    ({"old:1": ""}, "name"),
    ({"old:1": "old:1"}, "itself"),
    ({"old": "old:latest"}, "itself"),
    ({"old:1": "new:1", "new:1": "newer:1"}, "chain"),
    ({"remote/peer/x": "new:1"}, "remote"),
    ({"old:1": "remote/peer/x"}, "remote"),
    ({"../old": "new:1"}, "name"),
])
def test_bad_model_aliases_are_refused(aliases, problem):
    with pytest.raises(ValueError, match=problem):
        Config(model_aliases=aliases)


def test_model_aliases_load_from_the_config_file(tmp_path):
    path = tmp_path / "engine.json"
    path.write_text(json.dumps({"model_aliases": {"Old-Big:Q2": "big-27b-q2"}}))
    assert load_config(str(path)).alias_targets() == {"old-big:Q2": "big-27b-q2:latest"}
