import json

import pytest

from bench import bench
from test_promptdisk import MODEL, ON, SETUP, no_quiet_time
from test_promptdisk_api import running

__all__ = ["no_quiet_time"]

ROOM_FOR_A_TOKEN_PER_LETTER_MB = 100_000

pytestmark = pytest.mark.time_limit(60)


@pytest.fixture
def served(tmp_path, monkeypatch):
    monkeypatch.setattr("arty_engine.promptdisk.TICK_SECONDS", 0.2)
    monkeypatch.setattr(bench, "VRAM_SETTLE_SECONDS", 1)
    engine, runtime = running(tmp_path, model_settings={MODEL: ON}, prompt_disk_mb=ROOM_FOR_A_TOKEN_PER_LETTER_MB)
    engine.engine.pool.launcher = runtime.launch
    engine.engine.pool.start_reaper()
    yield engine, runtime
    engine.close()


def measured(engine, setup=SETUP, tools=()):
    return bench.prompt_eval(engine.url, MODEL, setup, 8192, save_wait=10, tools=list(tools))


def chats(runtime):
    return [request["body"] for process in runtime.launcher.launched for request in process.server.requests
            if request["path"] == "/v1/chat/completions"]


def test_the_setup_is_timed_when_read_from_memory_and_from_disk(served):
    engine, runtime = served
    found = measured(engine)
    assert found["problem"] == "" and found["tokens"] > 1024 and found["size_bytes"] > 0
    assert found["read_seconds"] >= 0.05 and found["restore_seconds"] < found["read_seconds"]
    assert all(seconds >= 0 for seconds in found["first_word_seconds"].values())
    assert runtime.calls.count("restore") == 2 * bench.SPEED_REPEATS


def test_reading_and_restoring_take_turns_and_every_reading_is_fresh(served):
    engine, runtime = served
    found = measured(engine)
    assert found["order"] == ["read", "disk", "disk", "read"]
    said = [body["messages"][-1]["content"] for body in chats(runtime)]
    assert said == ["say hello", "say hi (0)", "say bye (0)", "say thanks (0)", "say thanks (1)", "say hi (1)", "say bye (1)"]


@pytest.mark.parametrize("count", [40, 3])
def test_made_up_tools_have_the_usual_shape_and_size(count):
    tools = bench.made_up_tools(count)
    names = [tool["function"]["name"] for tool in tools]
    assert len(set(names)) == count and tools == bench.made_up_tools(count)
    assert all(set(tool["function"]) == {"name", "description", "parameters"} and tool["function"]["parameters"]["required"] for tool in tools)
    assert 75 * count < len(json.dumps(tools)) / 4 < 250 * count


def test_a_setup_with_tools_is_marked_as_fixed_and_timed_all_three_ways(served):
    engine, runtime = served
    tools = bench.made_up_tools(40)
    found = measured(engine, tools=tools)
    assert found["problem"] == "" and found["tool_count"] == 40
    assert found["tokens"] > len(json.dumps(tools)) and all(seconds >= 0 for seconds in found["first_word_seconds"].values())
    assert len(chats(runtime)) == 7 and all(len(body["tools"]) == 40 for body in chats(runtime))


def test_the_tools_are_marked_in_the_request(served, monkeypatch):
    engine, runtime = served
    sent, stream = [], bench.stream
    monkeypatch.setattr(bench, "stream", lambda base, body: sent.append(body) or stream(base, body))
    measured(engine, tools=bench.made_up_tools(40))
    assert {json.dumps(body.get("fixed_prompt")) for body in sent} == {json.dumps({"messages": 1, "tools": True}), "null"}
    assert [body["messages"][-1]["content"] for body in sent if "fixed_prompt" in body] == ["say hello", "say thanks (0)", "say thanks (1)"]


def test_the_tokens_behind_every_first_word_are_counted(served):
    found = measured(served[0])
    assert set(found["prompt_tokens"]) == {"read", "memory", "disk"} and min(found["prompt_tokens"].values()) >= found["tokens"]


def test_one_answer_without_a_first_word_leaves_nothing_timed(served, monkeypatch):
    stream = bench.stream
    monkeypatch.setattr(bench, "stream", lambda base, body: {
        **stream(base, body), **({"first_token_seconds": None} if body["messages"][-1]["content"] == "say thanks (1)" else {})})
    found = measured(served[0])["first_word_seconds"]
    assert found["disk"] == "unavailable" and found["read"] != "unavailable"


def test_a_setup_that_was_not_read_afresh_is_no_measurement(served, monkeypatch):
    stream = bench.stream
    monkeypatch.setattr(bench, "stream", lambda base, body: {**stream(base, body), "prompt_eval_cached_count": 1000})
    found = measured(served[0])
    assert found["problem"] == "the setup was not read afresh" and found["order"] == ["read"]


def test_a_setup_that_is_too_short_to_save_says_so(served):
    found = measured(served[0], "Be brief.")
    assert "fewer than 1024" in found["problem"] and found["first_word_seconds"]["disk"] == "unavailable"


def test_a_state_that_is_not_taken_back_is_no_measurement(served):
    engine, runtime = served
    runtime.overrides["restore"] = lambda body: {"json": {"n_restored": 1}}
    found = measured(engine)
    assert "restoring failed" in found["problem"] and found["restore_seconds"] == "unavailable"
