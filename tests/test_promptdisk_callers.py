import pytest

import engine_harness
from arty_engine.keys import OWNER, caller_of, hash_of
from test_api_keys import ask
from test_promptdisk import FIRST_MESSAGE, HOUSE_TOOLS, MODEL, ON, QUESTIONS, TOOLS_TOO, chat_body, no_quiet_time
from test_promptdisk_api import running, wait_until_idle

__all__ = ["no_quiet_time"]

FIRST, SECOND, MANAGER = "arty-key-first", "arty-key-second", "arty-key-manager"
KEYS = {"first": {"hash": hash_of(FIRST)}, "second": {"hash": hash_of(SECOND)}, "manager": {"hash": hash_of(MANAGER), "manage": True}}

pytestmark = pytest.mark.time_limit(60)


@pytest.fixture
def start(tmp_path, monkeypatch):
    started = []

    def started_with(**settings):
        for engine in started:
            engine.close()
        started.clear()
        engine, runtime = running(tmp_path, model_settings={MODEL: ON}, **{"default_keep_alive": "-1", **settings})
        started.append(engine)
        monkeypatch.setattr(engine_harness, "build_store", lambda root: root)
        return engine, runtime
    yield started_with
    for engine in started:
        engine.close()


def chat(engine, key: str, mark=TOOLS_TOO, tools=HOUSE_TOOLS, path="/v1/chat/completions"):
    status, _ = ask(engine, path, key, {"model": MODEL, "stream": False, **chat_body(QUESTIONS[0]), "tools": tools, "fixed_prompt": mark})
    assert status == 200


def chat_and_keep(engine, *arguments, **more) -> int:
    chat(engine, *arguments, **more)
    wait_until_idle(engine)
    engine.engine.pool.prompts.tick()
    return len(engine.engine.pool.prompts.files.records())


@pytest.mark.parametrize("path", ["/api/chat", "/v1/chat/completions"])
def test_tools_come_back_only_for_the_key_that_marked_them(start, path):
    engine, _ = start(api_keys=KEYS)
    assert chat_and_keep(engine, FIRST, path=path) == 1
    for other in (SECOND, MANAGER):
        engine, runtime = start(api_keys=KEYS)
        chat(engine, other, path=path)
        assert "restore" not in runtime.calls
    engine, runtime = start(api_keys=KEYS)
    chat(engine, FIRST, path=path)
    assert runtime.calls.count("restore") == 1


def test_a_load_nobody_asked_for_restores_no_tools_of_a_key(start):
    engine, _ = start(api_keys=KEYS)
    chat_and_keep(engine, FIRST)
    engine, runtime = start(api_keys=KEYS)
    engine.engine.warm.tick()
    assert len(engine.launcher.launched) == 1 and runtime.calls == []


def test_a_held_model_that_is_loaded_again_for_another_key_restores_no_tools(start):
    engine, _ = start(api_keys=KEYS)
    chat_and_keep(engine, FIRST)
    engine, runtime = start(api_keys=KEYS)
    chat(engine, FIRST)
    pool = engine.engine.pool
    retired = pool.runners[MODEL]
    pool.unload(MODEL)
    retired.held_until = {"": float("inf")}
    retired.unload_requested = False
    runtime.calls.clear()
    pool._bring_back(retired)
    assert len(engine.launcher.launched) == 2 and runtime.calls == []


def test_two_keys_with_the_same_tools_have_a_state_each(start):
    engine, runtime = start(api_keys=KEYS)
    assert chat_and_keep(engine, FIRST) == 1
    assert chat_and_keep(engine, SECOND) == 2
    assert chat_and_keep(engine, FIRST) == 2


def test_a_setup_marked_without_its_tools_stays_common_to_all_keys(start):
    engine, _ = start(api_keys=KEYS)
    assert chat_and_keep(engine, FIRST, mark=FIRST_MESSAGE, tools=None) == 1
    engine, runtime = start(api_keys=KEYS)
    chat(engine, SECOND, mark=FIRST_MESSAGE, tools=None)
    assert "restore" in runtime.calls


def test_without_keys_the_warm_load_restores_the_tools(start):
    engine, _ = start()
    assert chat_and_keep(engine, "") == 1
    engine, runtime = start()
    engine.engine.warm.tick()
    assert runtime.calls == ["restore"]


NEW_HASH = {"first": {"hash": hash_of("arty-key-made-anew")}}
OTHER_MODELS = {"first": {**KEYS["first"], "models": ["nomic-embed-text"]}}


@pytest.mark.parametrize("before, after", [
    ({}, KEYS), (KEYS, {}), (KEYS, {"second": KEYS["second"]}), (KEYS, NEW_HASH), (KEYS, OTHER_MODELS)])
def test_tools_whose_caller_is_gone_or_shut_out_are_removed_at_the_start(start, before, after):
    engine, _ = start(api_keys=before)
    assert chat_and_keep(engine, FIRST) == 1
    engine, runtime = start(api_keys=after)
    assert not list(runtime.folder.glob("_fixed-*"))


def test_a_key_that_may_still_use_the_model_keeps_its_tools(start):
    engine, _ = start(api_keys=KEYS)
    assert chat_and_keep(engine, FIRST) == 1
    engine, runtime = start(api_keys={"first": {**KEYS["first"], "models": ["qwen3:14b"]}})
    assert len(list(runtime.folder.glob("_fixed-*"))) == 2


def test_the_owner_is_a_caller_of_its_own(tmp_path):
    engine, _ = running(tmp_path, api_keys=KEYS)
    try:
        assert engine.engine.pool.serves_caller(caller_of(OWNER), MODEL)
        assert len({caller_of(OWNER), caller_of(None), *map(caller_of, engine.config.keys)}) == 5
    finally:
        engine.close()
