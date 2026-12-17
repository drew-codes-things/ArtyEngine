import json
import urllib.request
from pathlib import Path

import pytest

from engine_harness import RunningEngine, error_of, http_json

TOOLS = json.loads((Path(__file__).parent / "fixtures" / "brain_tools.json").read_text())
SPOKEN = '{"name": "calculate", "arguments": {"expression": "2+2"}}'
CUT = '{"name": "calculate", "arguments": {"expression": "2+'
MADE = {"id": "c1", "type": "function", "function": {"name": "calculate", "arguments": "{\"expression\":\"2+2\"}"}}
SCRIPT = {"replies": []}


def answer(content="", calls=None, finish="stop"):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return {"choices": [{"finish_reason": finish, "message": message}]}


def scripted_reply(body):
    if body.get("stream"):
        events = [{"choices": [{"delta": {"content": "plain "}}]}, {"choices": [{"delta": {"content": "words"}, "finish_reason": "stop"}]}]
        return {"sse": [f"data: {json.dumps(event)}" for event in events] + ["data: [DONE]"]}
    return {"json": SCRIPT["replies"].pop(0)}


@pytest.fixture
def engine(tmp_path):
    running = RunningEngine(tmp_path, {"/v1/chat/completions": scripted_reply}, default_keep_alive="-1")
    yield running
    running.close()


def v1_chat(engine, replies, **fields):
    SCRIPT["replies"] = list(replies)
    return http_json(f"{engine.url}/v1/chat/completions", {"model": "qwen3:14b", "messages": [{"role": "user", "content": "hi"}], **fields})


def api_chat(engine, replies, **fields):
    SCRIPT["replies"] = list(replies)
    return http_json(f"{engine.url}/api/chat", {"model": "qwen3:14b", "stream": False, "messages": [{"role": "user", "content": "hi"}], **fields})


def test_the_tools_reach_the_runtime_exactly_as_sent(engine):
    v1_chat(engine, [answer("hello")], tools=TOOLS)
    assert engine.upstream_requests()[-1]["body"]["tools"] == TOOLS


def test_a_v1_spoken_call_comes_back_as_a_tool_call(engine):
    message = v1_chat(engine, [answer(SPOKEN)], tools=TOOLS)["choices"][0]["message"]
    assert message["tool_calls"][0]["function"]["name"] == "calculate" and message["content"] == ""


def test_an_api_spoken_call_comes_back_as_a_tool_call(engine):
    message = api_chat(engine, [answer(f"Sure. {SPOKEN}")], tools=TOOLS)["message"]
    assert message["tool_calls"][0]["function"]["name"] == "calculate" and message["content"] == "Sure."


def test_a_v1_required_chat_asks_again_and_gets_the_call(engine):
    reply = v1_chat(engine, [answer("chatty"), answer("", [MADE], "tool_calls")], tools=TOOLS, tool_choice="required")
    sent = [request["body"] for request in engine.upstream_requests()[-2:]]
    assert reply["choices"][0]["message"]["tool_calls"] and sent[1]["messages"][-1]["role"] == "user"
    assert len(sent[1]["messages"]) == len(sent[0]["messages"]) + 1


def test_a_v1_required_chat_that_never_calls_answers_502(engine):
    status, body = error_of(lambda: v1_chat(engine, [answer("a"), answer("b")], tools=TOOLS, tool_choice="required"))
    assert status == 502 and "valid tool call" in json.dumps(body)


def test_a_v1_truncated_call_answers_an_error(engine):
    status, body = error_of(lambda: v1_chat(engine, [answer(CUT, None, "length")], tools=TOOLS))
    assert status == 502 and "cut off" in json.dumps(body)


def test_an_api_truncated_call_answers_an_error(engine):
    status, body = error_of(lambda: api_chat(engine, [answer(CUT, None, "length")], tools=TOOLS))
    assert status == 502 and "cut off" in json.dumps(body)


def test_a_plain_answer_is_untouched_with_tools(engine):
    assert v1_chat(engine, [answer("plain words")], tools=TOOLS)["choices"][0]["message"]["content"] == "plain words"


def test_a_streamed_chat_with_tools_still_streams(engine):
    request = json.dumps({"model": "qwen3:14b", "stream": True, "tools": TOOLS, "messages": [{"role": "user", "content": "hi"}]}).encode()
    with urllib.request.urlopen(urllib.request.Request(f"{engine.url}/v1/chat/completions", request, {"Content-Type": "application/json"})) as response:
        text = response.read().decode()
    assert "plain " in text and text.rstrip().endswith("[DONE]")


def test_a_chat_without_tools_is_untouched(engine):
    reply = v1_chat(engine, [answer(SPOKEN)])
    assert reply["choices"][0]["message"]["content"] == SPOKEN
