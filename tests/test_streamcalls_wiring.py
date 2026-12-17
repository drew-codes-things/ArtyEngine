import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from engine_harness import RunningEngine

TOOLS = json.loads((Path(__file__).parent / "fixtures" / "brain_tools.json").read_text())
SPOKEN = '{"name": "calculate", "arguments": {"expression": "2+2"}}'
CUT = '{"name": "calculate", "arguments": {"expression": "2+'
MADE = {"index": 0, "id": "c1", "type": "function", "function": {"name": "calculate", "arguments": "{\"expression\":\"2+2\"}"}}
SCRIPT = {"streams": []}


def chunk(delta, finish=None):
    return {"id": "x", "object": "chat.completion.chunk", "model": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def sse_of(text, finish="stop", size=4):
    events = [chunk({"role": "assistant"})]
    events += [chunk({"content": text[start:start + size]}) for start in range(0, len(text), size)]
    events.append(chunk({}, finish))
    return {"sse": [f"data: {json.dumps(event)}" for event in events] + ["data: [DONE]"]}


def sse_call():
    events = [chunk({"role": "assistant"}), chunk({"tool_calls": [MADE]}), chunk({}, "tool_calls")]
    return {"sse": [f"data: {json.dumps(event)}" for event in events] + ["data: [DONE]"]}


def scripted_reply(body):
    return SCRIPT["streams"].pop(0)


@pytest.fixture
def engine(tmp_path):
    running = RunningEngine(tmp_path, {"/v1/chat/completions": scripted_reply}, default_keep_alive="-1")
    yield running
    running.close()


def post(engine, path, streams, **fields):
    SCRIPT["streams"] = list(streams)
    request = json.dumps({"model": "qwen3:14b", "stream": True, "messages": [{"role": "user", "content": "hi"}], **fields}).encode()
    return urllib.request.urlopen(urllib.request.Request(f"{engine.url}{path}", request, {"Content-Type": "application/json"}), timeout=30)


def v1_events(engine, streams, **fields):
    with post(engine, "/v1/chat/completions", streams, **fields) as response:
        lines = [line.decode().strip() for line in response if line.strip()]
    return [json.loads(line[len("data:"):]) for line in lines if line.startswith("data:") and "[DONE]" not in line], lines


def api_lines(engine, streams, **fields):
    with post(engine, "/api/chat", streams, **fields) as response:
        return [json.loads(line) for line in response if line.strip()]


def v1_text(events):
    return "".join((event["choices"][0]["delta"].get("content") or "") for event in events if event.get("choices"))


def v1_calls(events):
    return [call for event in events if event.get("choices") for call in event["choices"][0]["delta"].get("tool_calls") or []]


def test_streamed_plain_text_arrives_unchanged_in_several_events(engine):
    events, lines = v1_events(engine, [sse_of("plain words for the client")], tools=TOOLS)
    assert v1_text(events) == "plain words for the client" and not v1_calls(events)
    assert sum(1 for event in events if event["choices"] and event["choices"][0]["delta"].get("content")) > 3
    assert lines[-1] == "data: [DONE]"


def test_a_streamed_spoken_call_arrives_as_tool_call_deltas(engine):
    events, _ = v1_events(engine, [sse_of(f"Sure. {SPOKEN}")], tools=TOOLS)
    assert v1_calls(events)[0]["function"]["name"] == "calculate"
    assert "calculate" not in v1_text(events)
    assert [event["choices"][0]["finish_reason"] for event in events if event["choices"] and event["choices"][0]["finish_reason"]] == ["tool_calls"]


def test_a_streamed_required_chat_with_free_text_is_retried(engine):
    events, _ = v1_events(engine, [sse_of("chatty"), sse_call()], tools=TOOLS, tool_choice="required")
    sent = [request["body"] for request in engine.upstream_requests()[-2:]]
    assert v1_calls(events) and v1_text(events) == ""
    assert sent[1]["messages"][-1]["role"] == "user" and len(sent[1]["messages"]) == len(sent[0]["messages"]) + 1


def test_a_streamed_required_chat_that_never_calls_answers_502(engine):
    with pytest.raises(urllib.error.HTTPError) as caught:
        post(engine, "/v1/chat/completions", [sse_of("a"), sse_of("b")], tools=TOOLS, tool_choice="required")
    assert caught.value.code == 502 and "valid tool call" in caught.value.read().decode()


def test_a_streamed_cut_off_call_with_nothing_sent_answers_502(engine):
    with pytest.raises(urllib.error.HTTPError) as caught:
        post(engine, "/v1/chat/completions", [sse_of(CUT, "length")], tools=TOOLS)
    assert caught.value.code == 502 and "cut off" in caught.value.read().decode()


def test_a_streamed_cut_off_call_after_text_ends_the_stream_with_an_error_event(engine):
    events, lines = v1_events(engine, [sse_of(f"Working on it. {CUT}", "length")], tools=TOOLS)
    assert "Working on it." in v1_text(events) and "calculate" not in v1_text(events)
    assert "cut off" in events[-1]["error"]["message"] and lines[-1] != "data: [DONE]"


def test_an_api_chat_stream_turns_a_spoken_call_into_a_tool_call(engine):
    lines = api_lines(engine, [sse_of(f"Sure. {SPOKEN}")], tools=TOOLS)
    calls = [call for line in lines for call in line.get("message", {}).get("tool_calls") or []]
    assert calls[0]["function"]["name"] == "calculate"
    assert "calculate" not in "".join(line.get("message", {}).get("content", "") for line in lines)
    assert lines[-1]["done"] is True


def test_an_api_chat_stream_with_a_cut_off_call_ends_with_an_error(engine):
    lines = api_lines(engine, [sse_of(f"Working on it. {CUT}", "length")], tools=TOOLS)
    assert "cut off" in lines[-1]["error"]


def test_a_streamed_chat_without_tools_is_untouched(engine):
    events, _ = v1_events(engine, [sse_of(SPOKEN)])
    assert v1_text(events) == SPOKEN and not v1_calls(events)
