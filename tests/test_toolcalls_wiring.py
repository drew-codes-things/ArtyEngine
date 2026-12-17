import json
import urllib.request
from pathlib import Path

import pytest

from engine_harness import RunningEngine, http_json

TOOLS = json.loads((Path(__file__).parent / "fixtures" / "brain_tools.json").read_text())
ODD_TOOL = {"type": "function", "function": {"name": "odd", "parameters": {}}}
TEXT_REPLY = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "plain words"}}]}
CALL_REPLY = {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": "", "tool_calls": [
    {"id": "c1", "type": "function", "function": {"name": "calculate", "arguments": "{\"expression\":\"2+2\"}"}}]}}]}


def chat_reply(body):
    if body.get("stream"):
        events = [{"choices": [{"delta": {"content": "plain "}}]}, {"choices": [{"delta": {"content": "words"}, "finish_reason": "stop"}]}]
        return {"sse": [f"data: {json.dumps(event)}" for event in events] + ["data: [DONE]"]}
    return {"json": CALL_REPLY if body.get("tool_choice") == "required" else TEXT_REPLY}


@pytest.fixture
def engine(tmp_path):
    running = RunningEngine(tmp_path, {"/v1/chat/completions": chat_reply}, default_keep_alive="-1")
    yield running
    running.close()


def declares_properties(schema) -> bool:
    return bool(schema.get("properties"))


def closed_tools_only(sent: dict) -> bool:
    return all((schema.get("additionalProperties") is False) == declares_properties(schema) for schema in sent.values())


def sent_tools(engine) -> dict:
    return {tool["function"]["name"]: tool["function"]["parameters"] for tool in engine.upstream_requests()[-1]["body"]["tools"]}


def v1_chat(engine, **fields):
    return http_json(f"{engine.url}/v1/chat/completions", {"model": "qwen3:14b", "messages": [{"role": "user", "content": "hi"}], **fields})


def test_a_v1_chat_with_tools_sends_closed_schemas_to_the_runtime(engine):
    v1_chat(engine, tools=TOOLS)
    sent = sent_tools(engine)
    assert set(sent) == {tool["function"]["name"] for tool in TOOLS}
    assert closed_tools_only(sent)


def test_a_v1_chat_keeps_tool_choice_and_gets_the_call_back(engine):
    reply = v1_chat(engine, tools=TOOLS, tool_choice="required")
    assert engine.upstream_requests()[-1]["body"]["tool_choice"] == "required"
    assert reply["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "calculate"


def test_a_plain_answer_is_still_allowed_with_tools(engine):
    reply = v1_chat(engine, tools=TOOLS)
    assert reply["choices"][0]["message"]["content"] == "plain words"
    assert "tool_choice" not in engine.upstream_requests()[-1]["body"]


def test_a_streamed_v1_chat_with_tools_still_streams(engine):
    request = json.dumps({"model": "qwen3:14b", "stream": True, "tools": TOOLS, "messages": [{"role": "user", "content": "hi"}]}).encode()
    with urllib.request.urlopen(urllib.request.Request(f"{engine.url}/v1/chat/completions", request, {"Content-Type": "application/json"})) as response:
        text = response.read().decode()
    assert "plain " in text and "words" in text and text.rstrip().endswith("[DONE]")
    assert closed_tools_only(sent_tools(engine))


def test_an_inexpressible_tool_goes_through_as_it_was(engine):
    v1_chat(engine, tools=[ODD_TOOL])
    assert sent_tools(engine)["odd"] == {}


def test_an_api_chat_with_tools_sends_closed_schemas_too(engine):
    http_json(f"{engine.url}/api/chat", {"model": "qwen3:14b", "stream": False, "tools": TOOLS, "messages": [{"role": "user", "content": "hi"}]})
    assert closed_tools_only(sent_tools(engine))


def test_a_v1_chat_without_tools_sends_none(engine):
    v1_chat(engine)
    assert "tools" not in engine.upstream_requests()[-1]["body"]
