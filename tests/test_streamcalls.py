import json

import pytest

from arty_engine import streamcalls, toolcalls

CALCULATE = {"type": "function", "function": {"name": "calculate", "parameters": {
    "type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}}
TOOLS = [CALCULATE]
LONGEST_HOLD_CHARS = 48
SPOKEN = '{"name": "calculate", "arguments": {"expression": "2+2"}}'
CUT = '{"name": "calculate", "arguments": {"expression": "2+'
MADE = {"index": 0, "id": "c1", "type": "function", "function": {"name": "calculate", "arguments": '{"expression": "2+2"}'}}


def chunk(delta, finish=None, **extra):
    return {"id": "x", "object": "chat.completion.chunk", "model": "m",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}


def pieces(text, size=3):
    return [chunk({"content": text[start:start + size]}) for start in range(0, len(text), size)]


def stream_of(text, finish="stop", size=3):
    return [chunk({"role": "assistant"}), *pieces(text, size), chunk({}, finish, timings={"predicted_n": 5}),
            {"id": "x", "choices": [], "usage": {"completion_tokens": 5}}]


class Source:
    def __init__(self, *streams):
        self.streams = list(streams)
        self.bodies = []
        self.closed = 0

    def open(self, body):
        self.bodies.append(body)
        events = self.streams.pop(0)

        def run():
            try:
                yield from events
            finally:
                self.closed += 1
        return run()


def failure(message):
    return RuntimeError(message)


def guarded(source, tool_choice=None, tools=None):
    body = {"messages": [{"role": "user", "content": "go"}], "tools": TOOLS if tools is None else tools}
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    return streamcalls.guarded_stream(source.open, body, failure)


def text_of(events):
    return "".join((event["choices"][0]["delta"].get("content") or "") for event in events if event["choices"])


def calls_of(events):
    found = []
    for event in events:
        if event["choices"]:
            found += event["choices"][0]["delta"].get("tool_calls") or []
    return found


def finish_of(events):
    return [event["choices"][0]["finish_reason"] for event in events if event["choices"] and event["choices"][0]["finish_reason"]]


def test_plain_text_passes_through_unchanged():
    source = Source(stream_of("Hello there, how are you today?"))
    events = list(guarded(source))
    assert text_of(events) == "Hello there, how are you today?" and not calls_of(events)
    assert finish_of(events) == ["stop"] and events[-1]["usage"] == {"completion_tokens": 5}


@pytest.mark.parametrize("text", [
    "Hello there, how are you today?",
    "Use a set like {1, 2, 3} or x < y in code.",
    "```python\nprint(1)\n```\nthat is all",
    'Here {"a": 1} is data and {"name": "x"} is not a call',
    "<b>bold</b> and a < b",
    'payload = {"name": name, "arguments": args}\n' + "then plain words follow here, a long tail of text. " * 6,
    '{"name": "calculate", // pick one\n "arguments": {"expression": "1"}}' + " and a long tail of plain words after it. " * 6,
    '{"name": "my-package", "version": "1.0.0", "scripts": {"test": "pytest"}, "description": "' + "word " * 30 + '"}',
])
def test_plain_text_is_never_held_beyond_the_bound(text):
    guard = streamcalls.PromptCalls(toolcalls.declared_tools(TOOLS), None)
    released = ""
    for index, event in enumerate(pieces(text, 1), start=1):
        released += text_of(guard.feed(event))
        assert text[:index].startswith(released)
        assert index - len(released) <= LONGEST_HOLD_CHARS
    released += text_of(guard.feed(chunk({}, "stop")))
    assert released == text


def test_a_spoken_call_becomes_tool_call_deltas_and_no_text():
    source = Source(stream_of(f"Sure. {SPOKEN}"))
    events = list(guarded(source))
    assert text_of(events).strip() == "Sure."
    call = calls_of(events)[0]
    assert call["function"]["name"] == "calculate" and json.loads(call["function"]["arguments"]) == {"expression": "2+2"}
    assert call["index"] == 0 and call["id"] and call["type"] == "function"
    assert finish_of(events) == ["tool_calls"]


def test_text_before_a_spoken_call_is_streamed_before_the_call_is_decided():
    source = Source(stream_of(f"Let me work that out for you.\n{SPOKEN}"))
    events = iter(guarded(source))
    seen = ""
    for event in events:
        seen += text_of([event]) if event["choices"] else ""
        if "work that out" in seen:
            break
    assert "work that out" in seen


def test_a_fenced_spoken_call_leaves_no_call_text_behind():
    events = list(guarded(Source(stream_of(f"```json\n{SPOKEN}\n```"))))
    assert text_of(events).strip() == "" and calls_of(events)
    assert "name" not in text_of(events) and "```" not in text_of(events)


def test_auto_mode_leaves_no_call_text_behind_whatever_the_chunking():
    for size in (1, 2, 5, 40):
        events = list(guarded(Source(stream_of(f"Done. {SPOKEN} Bye.", size=size))))
        assert "calculate" not in text_of(events) and len(calls_of(events)) == 1


def test_a_json_object_that_is_not_a_call_comes_out_as_text():
    text = 'Here: {"name": "calculate", "arguments": {"expression": 5}} ok'
    events = list(guarded(Source(stream_of(text))))
    assert text_of(events) == text and not calls_of(events)


def test_two_call_like_objects_stay_text():
    text = f"{SPOKEN} and {SPOKEN}"
    events = list(guarded(Source(stream_of(text))))
    assert text_of(events) == text and not calls_of(events)


def test_a_call_the_runtime_made_is_passed_through_promptly():
    stream = [chunk({"role": "assistant"}), chunk({"tool_calls": [MADE]}), chunk({}, "tool_calls")]
    events = list(guarded(Source(stream)))
    assert calls_of(events) == [MADE] and finish_of(events) == ["tool_calls"]


def test_a_cut_off_call_is_reported_not_passed_on():
    source = Source(stream_of(CUT, "length"))
    with pytest.raises(RuntimeError, match="cut off"):
        list(guarded(source))


def test_a_cut_off_call_after_text_went_out_ends_with_the_error_after_that_text():
    source = Source(stream_of(f"Working on it. {CUT}", "length"))
    seen = []
    with pytest.raises(RuntimeError, match="cut off"):
        for event in guarded(source):
            seen.append(event)
    assert "Working on it." in text_of(seen) and "calculate" not in text_of(seen)


def test_nothing_is_sent_before_a_cut_off_call_is_found():
    source = Source(stream_of(CUT, "length"))
    iterator = guarded(source)
    with pytest.raises(RuntimeError):
        next(iterator)


def test_required_with_free_text_asks_once_more_and_sends_only_the_retry():
    source = Source(stream_of("I will think about it"), stream_of("", "tool_calls")[:1] + [chunk({"tool_calls": [MADE]}), chunk({}, "tool_calls", timings={"predicted_n": 3}),
                                                                                         {"id": "x", "choices": [], "usage": {"completion_tokens": 3}}])
    events = list(guarded(source, "required"))
    assert len(source.bodies) == 2 and source.bodies[1]["messages"][-1] == toolcalls.CORRECTION
    assert text_of(events) == "" and calls_of(events)[0]["function"]["name"] == "calculate"
    assert finish_of(events) == ["tool_calls"]
    assert events[-1]["usage"] == {"completion_tokens": 8}


def test_required_with_a_spoken_call_needs_no_retry_and_drops_the_text():
    source = Source(stream_of(f"Sure {SPOKEN}"))
    events = list(guarded(source, "required"))
    assert len(source.bodies) == 1 and text_of(events) == "" and calls_of(events)


def test_required_that_never_calls_raises_before_anything_is_sent():
    source = Source(stream_of("a"), stream_of("b"))
    iterator = guarded(source, "required")
    with pytest.raises(RuntimeError, match="valid tool call"):
        next(iterator)
    assert len(source.bodies) == 2


def test_required_with_a_cut_off_call_is_reported():
    with pytest.raises(RuntimeError, match="cut off"):
        list(guarded(Source(stream_of(CUT, "length")), "required"))


def test_a_named_function_that_is_not_the_one_asked_for_is_retried():
    other = {"type": "function", "function": {"name": "other", "parameters": {"type": "object"}}}
    source = Source(stream_of(SPOKEN), stream_of('{"name": "other", "arguments": {}}'))
    events = list(guarded(source, {"type": "function", "function": {"name": "other"}}, [CALCULATE, other]))
    assert len(source.bodies) == 2 and calls_of(events)[0]["function"]["name"] == "other"


@pytest.mark.parametrize("tools,choice", [([], None), (TOOLS, "none")])
def test_without_tools_or_with_none_the_stream_is_untouched(tools, choice):
    stream = stream_of(f"say {SPOKEN}")
    events = list(guarded(Source(stream), choice, tools))
    assert events == stream


def test_a_client_that_leaves_while_text_is_held_closes_the_runtime_stream():
    source = Source(stream_of(f"Hi. {SPOKEN}", size=1))
    iterator = guarded(source)
    for _ in range(4):
        next(iterator)
    iterator.close()
    assert source.closed == 1


def test_a_runtime_stream_that_breaks_during_a_required_collect_is_closed_and_the_error_passes_on():
    def breaking():
        yield chunk({"role": "assistant"})
        raise OSError("link lost")

    source = Source(breaking())
    with pytest.raises(OSError, match="link lost"):
        list(guarded(source, "required"))
    assert source.closed == 1


def test_the_body_is_sent_as_given():
    source = Source(stream_of("hi"))
    list(guarded(source))
    assert source.bodies[0]["tools"] == TOOLS


def test_a_native_call_does_not_jump_ahead_of_held_text():
    guard = streamcalls.PromptCalls(toolcalls.declared_tools(TOOLS), None)
    sent = []
    sent += guard.feed(chunk({"content": "Let me see. {"}))
    sent += guard.feed(chunk({"content": "stuff", "tool_calls": [MADE]}))
    sent += guard.feed(chunk({}, "tool_calls"))
    order = [("text" if event["choices"][0]["delta"].get("content") else "call") for event in sent
             if event["choices"] and (event["choices"][0]["delta"].get("content") or event["choices"][0]["delta"].get("tool_calls"))]
    assert order == ["text", "text", "call"] or order == ["text", "call"]
    assert text_of(sent) == "Let me see. {stuff"


def test_summed_usage_and_timings_cover_both_attempts_wherever_they_come():
    first = stream_of("chatty")
    first[-2] = chunk({}, "stop", timings={"predicted_n": 4})
    first[-1] = {"id": "x", "choices": [], "usage": {"completion_tokens": 4}}
    second = [chunk({"role": "assistant"}), chunk({"tool_calls": [MADE]}), chunk({}, "tool_calls", timings={"predicted_n": 6}),
              {"id": "x", "choices": [], "usage": {"completion_tokens": 6}}]
    events = list(guarded(Source(first, second), "required"))
    assert events[-1]["usage"] == {"completion_tokens": 10}
    assert [event["timings"] for event in events if event.get("timings")] == [{"predicted_n": 10}]


def test_a_call_like_object_with_a_trailing_comma_is_released_as_soon_as_it_breaks():
    broken = '{"name": "calculate", "arguments": {"expression": "1"},}'
    text = broken + " then a long tail of plain words. " * 4
    guard = streamcalls.PromptCalls(toolcalls.declared_tools(TOOLS), None)
    released = ""
    for index, event in enumerate(pieces(text, 1), start=1):
        released += text_of(guard.feed(event))
        if index > len(broken):
            assert index - len(released) <= 1
    released += text_of(guard.feed(chunk({}, "stop")))
    assert released == text
