import json

import pytest

from arty_engine import toolcalls

CALCULATE = {"type": "function", "function": {"name": "calculate", "parameters": {
    "type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}}
WEATHER = {"type": "function", "function": {"name": "weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
ODD = {"type": "function", "function": {"name": "odd", "parameters": {"$ref": "#/nowhere"}}}
TOOLS = [CALCULATE, WEATHER]
SPOKEN = '{"name": "calculate", "arguments": {"expression": "2+2"}}'


def reply(content="", calls=None, finish="stop"):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return {"id": "r", "choices": [{"index": 0, "finish_reason": finish, "message": message}]}


def made(name="calculate", arguments='{"expression": "2+2"}'):
    return {"id": "c1", "type": "function", "function": {"name": name, "arguments": arguments}}


class Upstream:
    def __init__(self, *replies):
        self.replies, self.bodies = list(replies), []

    def post(self, body):
        self.bodies.append(body)
        return self.replies.pop(0)


def ask(upstream, tool_choice=None, tools=None):
    body = {"messages": [{"role": "user", "content": "go"}], "tools": tools or TOOLS}
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    return toolcalls.answer_with_calls(upstream.post, body)


def message_of(answer):
    return answer["choices"][0]["message"]


def test_a_spoken_call_in_auto_becomes_a_tool_call_and_leaves_the_text():
    answer = ask(Upstream(reply(f"Sure.\n{SPOKEN}")))
    call = message_of(answer)["tool_calls"][0]
    assert call["function"] == {"name": "calculate", "arguments": '{"expression": "2+2"}'}
    assert call["type"] == "function" and call["id"]
    assert message_of(answer)["content"] == "Sure." and answer["choices"][0]["finish_reason"] == "tool_calls"


def test_a_spoken_call_in_a_code_fence_leaves_no_fence_behind():
    answer = ask(Upstream(reply(f"```json\n{SPOKEN}\n```")))
    assert message_of(answer)["content"] == "" and message_of(answer)["tool_calls"]


@pytest.mark.parametrize("text", [
    '{"name": "calculate", "arguments": {"expression": 4}}',
    '{"name": "calculate", "arguments": {}}',
    '{"name": "launch", "arguments": {"expression": "1"}}',
    '{"name": "calculate", "arguments": {"expression": "1"}, "extra": 1}',
    f"{SPOKEN} and then {SPOKEN}",
    "no call here",
    '{"name": "calculate", "arguments": "2+2"}',
])
def test_text_that_is_not_one_valid_call_stays_text(text):
    answer = ask(Upstream(reply(text)))
    assert message_of(answer)["content"] == text and "tool_calls" not in message_of(answer)


def test_a_call_to_an_undeclared_tool_is_never_invented():
    answer = ask(Upstream(reply('{"name": "weather", "arguments": {"city": "Leeds"}}')), tools=[CALCULATE])
    assert "tool_calls" not in message_of(answer)


def test_a_runtime_made_call_in_auto_is_left_alone():
    original = reply("hello", [made()], "tool_calls")
    assert ask(Upstream(original)) == original


def test_a_reply_without_tools_is_passed_on_untouched():
    upstream = Upstream(reply(SPOKEN))
    body = {"messages": [], "tools": []}
    assert toolcalls.answer_with_calls(upstream.post, body) == reply(SPOKEN)


def test_choice_none_is_never_turned_into_a_call():
    assert "tool_calls" not in message_of(ask(Upstream(reply(SPOKEN)), "none"))


def test_required_drops_the_free_text_before_a_call():
    answer = ask(Upstream(reply("Let me think about it.", [made()], "tool_calls")), "required")
    assert message_of(answer)["content"] == "" and len(message_of(answer)["tool_calls"]) == 1


def test_required_recovers_a_spoken_call_without_asking_again():
    upstream = Upstream(reply(f"Okay {SPOKEN}"))
    answer = ask(upstream, "required")
    assert len(upstream.bodies) == 1 and message_of(answer)["tool_calls"] and message_of(answer)["content"] == ""


def test_required_asks_once_more_with_a_correction_when_no_call_came_back():
    upstream = Upstream(reply("I would rather chat."), reply("", [made()], "tool_calls"))
    answer = ask(upstream, "required")
    assert len(upstream.bodies) == 2 and upstream.bodies[1]["messages"][-1] == toolcalls.CORRECTION
    assert upstream.bodies[1]["messages"][:-1] == upstream.bodies[0]["messages"]
    assert message_of(answer)["tool_calls"]


def test_required_fails_clearly_when_the_retry_has_no_call_either():
    upstream = Upstream(reply("no"), reply("still no"))
    with pytest.raises(toolcalls.NoValidCall, match="valid tool call"):
        ask(upstream, "required")
    assert len(upstream.bodies) == 2


def test_required_treats_a_call_that_breaks_its_schema_as_no_call():
    upstream = Upstream(reply("", [made(arguments='{"expression": 4}')], "tool_calls"), reply("", [made()], "tool_calls"))
    assert message_of(ask(upstream, "required"))["tool_calls"][0]["function"]["arguments"] == '{"expression": "2+2"}'
    assert len(upstream.bodies) == 2


def test_required_treats_unparsable_arguments_as_no_call():
    upstream = Upstream(reply("", [made(arguments="{broken")], "tool_calls"), reply("", [made()], "tool_calls"))
    ask(upstream, "required")
    assert len(upstream.bodies) == 2


def test_a_named_tool_choice_only_accepts_that_tool():
    choice = {"type": "function", "function": {"name": "weather"}}
    upstream = Upstream(reply("", [made()], "tool_calls"), reply("", [made("weather", '{"city": "Leeds"}')], "tool_calls"))
    answer = ask(upstream, choice)
    assert message_of(answer)["tool_calls"][0]["function"]["name"] == "weather" and len(upstream.bodies) == 2


def test_a_schema_it_cannot_check_lets_the_call_through():
    upstream = Upstream(reply("", [made("odd", "{}")], "tool_calls"))
    assert message_of(ask(upstream, "required", tools=[ODD]))["tool_calls"]
    assert len(upstream.bodies) == 1


@pytest.mark.parametrize("choice", [None, "required"])
def test_a_call_cut_off_by_the_length_limit_is_an_error(choice):
    upstream = Upstream(reply('{"name": "calculate", "arguments": {"expression": "2+', None, "length"))
    with pytest.raises(toolcalls.TruncatedCall, match="cut off"):
        ask(upstream, choice)
    assert len(upstream.bodies) == 1


def test_a_made_call_cut_off_by_the_length_limit_is_an_error():
    with pytest.raises(toolcalls.TruncatedCall):
        ask(Upstream(reply("", [made(arguments='{"expression": "2+')], "length")))


def test_a_long_plain_answer_cut_by_the_length_limit_is_not_an_error():
    answer = ask(Upstream(reply("A very long story", None, "length")))
    assert message_of(answer)["content"] == "A very long story"


def test_a_complete_call_inside_a_cut_reply_is_not_called_truncated():
    answer = ask(Upstream(reply(f"{SPOKEN} and more words", None, "length")))
    assert message_of(answer)["tool_calls"]


def test_the_original_request_is_not_changed_by_the_retry():
    body = {"messages": [{"role": "user", "content": "go"}], "tools": TOOLS, "tool_choice": "required"}
    before = json.dumps(body)
    upstream = Upstream(reply("no"), reply("", [made()], "tool_calls"))
    toolcalls.answer_with_calls(upstream.post, body)
    assert json.dumps(body) == before


def test_required_drops_the_text_around_a_call_recovered_from_text():
    answer = ask(Upstream(reply(f"Sure thing! {SPOKEN} done")), "required")
    assert message_of(answer)["content"] == "" and message_of(answer)["tool_calls"]


def test_complete_valid_calls_in_a_cut_reply_pass_with_the_cut_noted():
    answer = ask(Upstream(reply("", [made()], "length")))
    assert message_of(answer)["tool_calls"] and answer["choices"][0]["finish_reason"] == "length"


def test_a_call_recovered_from_a_cut_reply_keeps_the_cut_noted():
    answer = ask(Upstream(reply(f"{SPOKEN} and more", None, "length")))
    assert message_of(answer)["tool_calls"] and answer["choices"][0]["finish_reason"] == "length"


def test_an_invalid_made_call_in_a_cut_reply_is_an_error():
    with pytest.raises(toolcalls.TruncatedCall):
        ask(Upstream(reply("", [made(), made(arguments='{"expression": 4}')], "length")))


def test_the_retry_adds_the_first_attempts_usage():
    first = {**reply("no"), "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
             "timings": {"prompt_n": 10, "predicted_n": 3, "prompt_ms": 5.0, "predicted_ms": 7.0, "predicted_per_second": 9.0}}
    second = {**reply("", [made()], "tool_calls"), "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
              "timings": {"prompt_n": 12, "predicted_n": 4, "prompt_ms": 6.0, "predicted_ms": 8.0, "predicted_per_second": 20.0}}
    answer = ask(Upstream(first, second), "required")
    assert answer["usage"] == {"prompt_tokens": 22, "completion_tokens": 7, "total_tokens": 29}
    assert answer["timings"] == {"prompt_n": 22, "predicted_n": 7, "prompt_ms": 11.0, "predicted_ms": 15.0, "predicted_per_second": 20.0}


def test_a_retry_without_usage_on_either_side_adds_none():
    answer = ask(Upstream(reply("no"), reply("", [made()], "tool_calls")), "required")
    assert "usage" not in answer and "timings" not in answer


@pytest.mark.parametrize("content,rest", [
    (f"<tool_call>{SPOKEN}</tool_call>", ""),
    (f"Here: <tool_call>\n{SPOKEN}\n</tool_call> bye", "Here: bye"),
    (f"[{SPOKEN}, ]", ""),
    (f"Okay, {SPOKEN},", "Okay"),
])
def test_leftover_markup_goes_with_a_recovered_call(content, rest):
    assert message_of(ask(Upstream(reply(content))))["content"] == rest


def test_markup_is_kept_when_no_call_was_recovered():
    text = "<tool_call> nothing valid here, [1, 2] </tool_call>,"
    assert message_of(ask(Upstream(reply(text))))["content"] == text
