import contextlib
import json
import socket
import threading
import time
from urllib.parse import urlsplit

import pytest

from arty_engine import turns
from arty_engine.carryon import NOTE_SECONDS, Form, PlainText, Route, WaitNotes, Written, carried_turn
from arty_engine.config import Config
from arty_engine.translate import CONTEXT_OVERFLOW
from arty_engine.turns import Preempted, Turn, TurnQueue, TurnRefused, too_late
from engine_harness import RunningEngine, error_of, http_json
from stand_in_model import LOST, StandInModel
from test_turns import MAIN, OTHER, WAIT_SECONDS, Call, OneModelAtATime, OneSlotPool, assert_nothing_is_left, until

STORY = " ".join(f"word{number}" for number in range(40))
THOUGHT = "<think>\nFirst I count. Then I check it twice.\n</think>\n\nThe answer is fifteen."
CALLING = ('<think>\nTwo cities.\n</think>\n\nI look both up.\n<tool_call>\n{"name": "weather", "arguments": {"city": "Leeds"}}\n</tool_call>\n'
           '<tool_call>\n{"name": "weather", "arguments": {"city": "York is it"}}\n</tool_call>')
SCRIPTS = {"story": STORY, "thought": THOUGHT, "calling": CALLING, "second story": STORY.replace("word", "term")}
WEATHER = {"type": "function", "function": {"name": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}
NATIVE, COMPATIBLE = "/api/chat", "/v1/chat/completions"
SOON_SECONDS = 5
WAYS = [(path, stream) for path in (NATIVE, COMPATIBLE) for stream in (True, False)]


@pytest.fixture
def start(tmp_path, monkeypatch):
    monkeypatch.setattr(turns, "RESUME_QUIET_SECONDS", 0.05)
    running = []

    def make(model=None, **settings):
        model = model or StandInModel(dict(SCRIPTS))
        settings = {"default_keep_alive": "-1", "vram_budget_mb": 100000, **settings}
        engine = RunningEngine(tmp_path / f"engine{len(running)}", model.replies, **settings)
        running.append((engine, model))
        return engine, model
    yield make
    for engine, model in running:
        model.release_all()
        engine.close()


def guest(engine, text: str, path: str = COMPATIBLE, stream: bool = False, **body) -> Call:
    if path == COMPATIBLE and stream:
        body = {"stream_options": {"include_usage": True}, **body}
    return Call(engine, text, "background", path=path, stream=stream, carry_on=True, **body)


def owner(engine, text: str = "owner", **body) -> Call:
    return Call(engine, text, **body)


def gathered(call: Call, path: str, stream: bool) -> dict:
    pieces = call.lines if stream else [call.answer]
    text, thinking, calls, last = "", "", [], pieces[-1]
    assert not any("error" in piece for piece in pieces), pieces[-1]
    for piece in pieces:
        if path == NATIVE:
            message = piece["message"]
        else:
            message = {**piece["choices"][0].get("delta", {}), **piece["choices"][0].get("message", {})} if piece["choices"] else {}
        text += message.get("content") or ""
        thinking += message.get("thinking") or message.get("reasoning_content") or ""
        calls += [(made["function"]["name"], made["function"]["arguments"]) for made in message.get("tool_calls") or []]
    if path == NATIVE:
        ending = last["done_reason"], last["prompt_eval_count"], last["eval_count"]
    else:
        finish = next(piece["choices"][0]["finish_reason"] for piece in reversed(pieces) if piece["choices"])
        ending = finish, last["usage"]["prompt_tokens"], last["usage"]["completion_tokens"]
        assert last["usage"]["total_tokens"] == sum(ending[1:])
    return {"text": text, "thinking": thinking, "calls": [(name, parsed(arguments)) for name, arguments in calls], "ending": ending}


def parsed(arguments):
    return json.loads(arguments) if isinstance(arguments, str) else arguments


def answers(engine) -> list[dict]:
    return http_json(f"{engine.url}/api/status")["guests"]["answers"]


def stopped_at(start, text: str, tokens: tuple, path: str, stream: bool, **body) -> tuple[dict, dict, StandInModel]:
    plain_engine, _ = start()
    expected = gathered(guest(plain_engine, text, path, stream, **body), path, stream)
    engine, model = start()
    model.hold(text, *tokens)
    call = guest(engine, text, path, stream, **body)
    for number in range(len(tokens)):
        model.written_at(text)
        assert owner(engine, f"owner {number}").answer["message"]["content"] == f"echo owner {number}"
        assert not call.result
    found = gathered(call, path, stream)
    assert_nothing_is_left(engine)
    return found, expected, model


@pytest.mark.parametrize("path, stream", WAYS)
def test_a_stopped_answer_goes_on_where_it_was(start, path, stream):
    found, expected, model = stopped_at(start, "story", (12,), path, stream)
    assert found == expected and found["text"] == STORY
    assert [text for text, _ in model.starts] == ["story", "owner 0", "story"]
    assert model.starts[-1][1] == " ".join(STORY.split()[:12])


@pytest.mark.parametrize("path, stream", WAYS)
def test_three_owner_requests_in_a_row_leave_one_whole_answer(start, path, stream):
    found, expected, model = stopped_at(start, "story", (3, 17, 39), path, stream)
    assert found == expected and found["text"] == STORY
    assert len(model.starts) == 7


@pytest.mark.parametrize("path, stream", WAYS)
@pytest.mark.parametrize("token", [1, 5, 9, 10, 11])
def test_an_answer_stopped_around_its_thinking_keeps_the_thinking(start, path, stream, token):
    found, expected, model = stopped_at(start, "thought", (token,), path, stream)
    assert found == expected and LOST not in found["text"]
    assert found["thinking"].strip() == "First I count. Then I check it twice." and found["text"] == "The answer is fifteen."


@pytest.mark.parametrize("path, stream", WAYS)
@pytest.mark.parametrize("token", [6, 10, 12, 14, 16, 18, 21, 23])
def test_an_answer_stopped_during_a_tool_call_makes_each_call_once(start, path, stream, token):
    found, expected, _ = stopped_at(start, "calling", (token,), path, stream, tools=[WEATHER])
    assert found == expected and LOST not in found["text"]
    assert found["calls"] == [("weather", {"city": "Leeds"}), ("weather", {"city": "York is it"})]
    assert found["text"].strip() == "I look both up."


@pytest.mark.parametrize("path, stream", WAYS)
@pytest.mark.parametrize("limit", [12, 13, 20])
def test_the_limit_on_length_counts_the_whole_answer(start, path, stream, limit):
    asked = {"options": {"num_predict": limit}} if path == NATIVE else {"max_tokens": limit}
    found, expected, _ = stopped_at(start, "story", (5, 11), path, stream, **asked)
    assert found == expected and found["text"] == " ".join(STORY.split()[:limit])
    assert found["ending"][0] == "length" and found["ending"][2] == limit


@pytest.mark.parametrize("path", [NATIVE, COMPATIBLE])
def test_an_answer_of_a_form_the_engine_does_not_know_begins_again_and_says_so(start, path):
    for stream in (True, False):
        engine, model = start(StandInModel(dict(SCRIPTS), template="<|channel|>"))
        model.hold("thought", 11)
        call = guest(engine, "thought", path, stream)
        model.written_at("thought")
        with_owner = owner(engine)
        until(lambda: answers(engine) and answers(engine)[0]["state"] == "stopped", "the guest was never stopped")
        with_owner.done()
        found = gathered(call, path, stream)
        assert found["text"] == "The answer is fifteen." and found["thinking"].strip() == "First I count. Then I check it twice."
        assert [written for text, written in model.starts if text == "thought"] == ["", ""]


@pytest.mark.parametrize("body", [{"response_format": {"type": "json_object"}}, {"tools": [WEATHER], "tool_choice": "required"},
                                  {"logit_bias": {"1": 2}}, {"tools": [WEATHER]}])
@pytest.mark.parametrize("stream", [True, False])
def test_an_answer_that_cannot_be_taken_up_midway_is_not_given_twice(start, body, stream):
    engine, model = start(StandInModel(dict(SCRIPTS), token_seconds=0.003))
    model.call_rule = "calls are written in some other way" if body == {"tools": [WEATHER]} else model.call_rule
    text = "calling" if "tools" in body else "story"
    model.hold(text, 16)
    call = guest(engine, text, COMPATIBLE, stream, **body)
    model.written_at(text)
    seen = watch_states(engine)
    owner(engine).done()
    found = gathered(call, COMPATIBLE, stream)
    assert (len(found["calls"]) == 2) if "tools" in body else found["text"] == STORY
    assert [written for asked, written in model.starts if asked == text] == ["", ""]
    assert max(state["begun_again"] for state in seen()) == 1


@pytest.mark.parametrize("path, stream", WAYS)
@pytest.mark.parametrize("limit", [11, 12, 14, 18])
def test_an_answer_cut_by_its_length_after_going_on_shows_no_piece_of_a_call(start, path, stream, limit):
    engine, model = start()
    model.hold("calling", 9)
    asked = {"options": {"num_predict": limit}} if path == NATIVE else {"max_tokens": limit}
    call = guest(engine, "calling", path, stream, tools=[WEATHER], **asked)
    model.written_at("calling")
    owner(engine).done()
    found = gathered(call, path, stream)
    assert found["text"].strip() == "I look both up."[:len(found["text"].strip())] and found["ending"][0] == "length"


def watch_states(engine):
    found, ending = [], threading.Event()

    def look():
        while not ending.is_set():
            found.extend(engine.engine.turns.carried_answers())
            time.sleep(0.002)
    thread = threading.Thread(target=look, daemon=True)
    thread.start()

    def seen() -> list[dict]:
        ending.set()
        thread.join(WAIT_SECONDS)
        return found
    return seen


def test_the_status_says_how_a_guest_fares_without_its_text(start):
    engine, model = start()
    model.hold("story", 5)
    model.hold("owner", 0)
    call = guest(engine, "story")
    model.written_at("story")
    assert answers(engine)[0]["state"] == "running" and answers(engine)[0]["stops"] == 0
    with_owner = owner(engine)
    model.written_at("owner")
    late = guest(engine, "second story")
    until(lambda: len(answers(engine)) == 2, "the second guest never queued")
    shown = answers(engine)
    assert [(answer["state"], answer["stops"], answer["model"]) for answer in shown] == [("stopped", 1, MAIN), ("waiting", 0, MAIN)]
    assert "story" not in json.dumps(http_json(f"{engine.url}/api/status")) and "word" not in json.dumps(shown)
    model.released["owner"].set()
    with_owner.done(), call.done(), late.done()
    assert answers(engine) == []


def test_two_guests_finish_one_after_the_other_and_the_stopped_one_first(start):
    engine, model = start()
    model.hold("story", 5)
    first = guest(engine, "story")
    model.written_at("story")
    second = guest(engine, "second story", stream=True)
    until(lambda: len(answers(engine)) == 2, "the second guest never queued")
    owner(engine).done()
    assert gathered(first, COMPATIBLE, False)["text"] == STORY
    assert gathered(second, COMPATIBLE, True)["text"] == SCRIPTS["second story"]
    assert [text for text, _ in model.starts] == ["story", "owner", "story", "second story"]


def test_a_guest_that_is_still_having_its_prompt_read_gives_way_at_once(start):
    engine, model = start()
    model.hold("story", 0)
    call = guest(engine, "story")
    model.written_at("story")
    asked = time.monotonic()
    owner(engine).done()
    assert time.monotonic() - asked < 1
    assert gathered(call, COMPATIBLE, False)["text"] == STORY


def test_the_answer_goes_on_after_a_swap_to_another_model(start):
    engine, model = start(vram_budget_mb=1600)
    OneModelAtATime(engine)
    model.hold("story", 7)
    call = guest(engine, "story", stream=True)
    model.written_at("story")
    assert owner(engine, model=OTHER).answer["message"]["content"] == "echo owner"
    assert gathered(call, COMPATIBLE, True)["text"] == STORY
    assert_nothing_is_left(engine)


def test_an_unload_does_not_wait_for_a_guest(start):
    engine, model = start()
    model.hold("story", 7)
    call = guest(engine, "story", stream=True)
    model.written_at("story")
    http_json(f"{engine.url}/api/generate", {"model": MAIN, "keep_alive": 0})
    until(lambda: not engine.engine.pool.loaded(), "the model stayed for the guest")
    until(lambda: [answer["state"] for answer in answers(engine)] == ["stopped"], "the guest did not line up again")
    time.sleep(0.3)
    assert engine.engine.pool.loaded() == [] and len(answers(engine)) == 1
    engine.engine.turns.guests_start_at = 0
    assert gathered(call, COMPATIBLE, True)["text"] == STORY


def test_background_work_of_the_owner_goes_before_a_guest(start):
    engine, model = start()
    model.hold("story", 7)
    call = guest(engine, "story")
    model.written_at("story")
    Call(engine, "own work", "background").done()
    assert gathered(call, COMPATIBLE, False)["text"] == STORY
    assert [text for text, _ in model.starts] == ["story", "own work", "story"]


def raw_guest(engine, stream: bool) -> socket.socket:
    address = urlsplit(engine.url)
    body = json.dumps({"model": MAIN, "messages": [{"role": "user", "content": "story"}], "priority": "background", "carry_on": True,
                       "stream": stream}).encode()
    connection = socket.create_connection((address.hostname, address.port), timeout=WAIT_SECONDS)
    connection.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
    return connection


@pytest.mark.parametrize("stream", [True, False])
def test_a_guest_that_hangs_up_while_stopped_is_dropped(start, stream):
    engine, model = start()
    model.hold("story", 5)
    model.hold("owner", 0)
    connection = raw_guest(engine, stream)
    model.written_at("story")
    with_owner = owner(engine)
    model.written_at("owner")
    until(lambda: answers(engine)[0]["state"] == "stopped", "the guest was never stopped")
    connection.close()
    until(lambda: answers(engine) == [], "the guest that left was kept")
    model.released["owner"].set()
    with_owner.done()
    assert_nothing_is_left(engine)
    assert [text for text, _ in model.starts] == ["story", "owner"]


def test_a_guest_that_hangs_up_during_its_answer_frees_the_model(start):
    model = StandInModel({"story": " ".join(["word"] * 3000)}, token_seconds=0.01)
    engine, _ = start(model)
    connection = raw_guest(engine, stream=False)
    until(lambda: model.starts, "the answer never began")
    connection.close()
    left = time.monotonic()
    until(lambda: answers(engine) == [], "the model still wrote for nobody")
    assert time.monotonic() - left < 5


@pytest.mark.parametrize("path, stream", WAYS)
def test_a_guest_is_told_when_the_engine_stops_meanwhile(start, path, stream):
    engine, model = start()
    model.hold("story", 5)
    model.hold("owner", 0)
    call = guest(engine, "story", path, stream)
    model.written_at("story")
    with_owner = owner(engine)
    model.written_at("owner")
    engine.engine.pool.shutdown()
    if stream:
        assert "the engine is stopping" in json.dumps(call.lines[-1]["error"])
    else:
        assert call.done().error[0] == 503 and "the engine is stopping" in json.dumps(call.error[1])
    model.release_all()
    with_owner.done()


@pytest.mark.parametrize("stream", [True, False])
def test_an_answer_is_not_stopped_for_ever(start, stream):
    engine, model = start(carry_on_wait_seconds=1)
    model.hold("story", 5)
    model.hold("owner", 0)
    call = guest(engine, "story", stream=stream)
    model.written_at("story")
    with_owner = owner(engine)
    model.written_at("owner")
    said = json.dumps(call.lines[-1]["error"]) if stream else json.dumps(call.done().error)
    assert "carry_on_wait_seconds" in said and "503" in said
    model.released["owner"].set()
    assert with_owner.answer["message"]["content"] == "echo owner"


def test_a_streamed_guest_hears_that_it_waits(start):
    engine, model = start()
    for path in (NATIVE, COMPATIBLE):
        model.hold("story", 5)
        model.hold("owner", 0)
        call = guest(engine, "story", path, stream=True)
        model.written_at("story")
        with_owner = owner(engine)
        model.written_at("owner")
        time.sleep(0.5)
        model.released["owner"].set()
        with_owner.done(), call.done()
        if path == NATIVE:
            assert [line["paused"] for line in call.lines if "paused" in line] == [True, False]
        else:
            assert call.result.count(": waiting\n") == call.result.count(": going on\n") == 1


def test_the_note_of_a_wait_is_repeated_but_not_all_the_time():
    now, notes = [0.0], []
    note = WaitNotes(notes.append, clock=lambda: now[0])
    for now[0] in (0.0, 0.1, NOTE_SECONDS - 0.1, NOTE_SECONDS, NOTE_SECONDS + 0.1):
        note.waiting()
    note.over(), note.over()
    assert notes == [True, True, False]


def test_a_guest_never_moves_up_however_long_it_waits():
    now = [0.0]
    queue = TurnQueue(OneSlotPool(), limit=10, promote_after=600, stop_background=False, clock=lambda: now[0])
    queue._wait = lambda turn: None
    queue.enter(Turn(), MAIN)
    waiting = Turn("background", may_stop=True, carried=NoCarrying())
    queue.enter(waiting, MAIN)
    now[0] = 3500
    late = Turn()
    queue.enter(late, MAIN)
    queue.leave(queue.running[0])
    assert queue.running == [late] and list(queue.waiting) == [waiting]


class NoCarrying:
    waited = 0.0
    stops = 0


def test_a_guest_waits_a_moment_after_the_owner_is_answered():
    now = [0.0]
    queue = TurnQueue(OneSlotPool(), limit=10, promote_after=600, stop_background=False, clock=lambda: now[0])
    queue._wait = lambda turn: None
    asked = Turn()
    queue.enter(asked, MAIN)
    waiting = Turn("background", may_stop=True, carried=NoCarrying())
    queue.enter(waiting, MAIN)
    queue.leave(asked)
    assert not queue.running
    now[0] = turns.RESUME_QUIET_SECONDS
    queue.review()
    assert queue.running == [waiting]


@pytest.mark.parametrize("path, body", [("/completion", {"prompt": "x"}), ("/v1/completions", {"prompt": "x"}),
                                        ("/api/generate", {"prompt": "x", "raw": True}), ("/v1/messages", {}),
                                        ("/api/chat", {"carry_on": "yes"}), (COMPATIBLE, {"n": 2}), (COMPATIBLE, {"logprobs": True})])
def test_carrying_on_is_refused_where_it_cannot_be_kept(start, path, body):
    engine, model = start()
    asked = {"model": MAIN, "priority": "background", "carry_on": True, "messages": [{"role": "user", "content": "hi"}], **body}
    status, answer = error_of(lambda: http_json(f"{engine.url}{path}", asked))
    assert status == 400 and "carry_on" in json.dumps(answer) and model.starts == []


def test_the_runtime_never_sees_the_field_and_a_caller_that_is_not_background_is_never_stopped(start):
    engine, model = start()
    model.hold("story", 5)
    chat = Call(engine, "story", path=COMPATIBLE, carry_on=True)
    model.written_at("story")
    late = owner(engine)
    until(lambda: engine.engine.turns.waiting, "the second request never queued")
    assert answers(engine) == []
    model.released["story"].set()
    assert gathered(chat, COMPATIBLE, False)["text"] == STORY and late.done().error is None
    assert all("carry_on" not in request["body"] for request in engine.upstream_requests())


def test_the_version_says_that_answers_are_carried_on(start):
    engine, _ = start()
    assert http_json(f"{engine.url}/api/version")["carries_on"] is True


@pytest.mark.parametrize("value", [0, -1, True, "60"])
def test_a_wrong_longest_wait_is_refused(value):
    with pytest.raises(ValueError, match="carry_on_wait_seconds"):
        Config(carry_on_wait_seconds=value)


def test_plain_text_is_read_the_same_however_it_is_cut():
    form = Form("<|assistant|>\n", has_calls=True, tags_its_thinking=True, is_known=True)
    rest = CALLING.partition("<think>\nTwo")[2]
    for size in (1, 2, 3, 7, len(rest)):
        text, written = PlainText(form, Written(thinking="Two")), Written(thinking="Two")
        for at in range(0, len(rest), size):
            for delta in text.feed(rest[at:at + size]):
                written.add(delta, 0)
        assert text.finish() == [] and written.thinking == "Two cities." and written.content.strip() == "I look both up."
        assert [json.loads(call["function"]["arguments"]) for call in written.calls] == [{"city": "Leeds"}, {"city": "York is it"}]


@pytest.mark.parametrize("prompt, start", [("a<|assistant|>\n", "<think>\n"), ("a<|assistant|>\n<think>\n", ""), ("a<|assistant|>\n<think>", "\n")])
def test_the_text_so_far_is_written_the_way_the_model_did(prompt, start):
    form = Form(prompt, tags_its_thinking=True, is_known=True)
    assert Written(thinking="Hm").as_text(form) == f"{start}Hm"
    assert Written(thinking="Hm", content="Yes").as_text(form) == f"{start}Hm\n</think>\n\nYes"


def test_blanks_are_kept_unless_a_call_follows():
    text = PlainText(Form(has_calls=True), Written(content="so"))
    assert text.feed(" far\n") == [{"content": " far"}] and text.feed("\nand") == [{"content": "\n\nand"}]
    assert text.feed(" \n") == [] and text.finish() == [{"content": " \n"}]


def test_a_broken_call_is_handed_on_as_text():
    text = PlainText(Form(has_calls=True), Written(content="so"))
    assert text.feed(' <tool_call>{"name": </tool_call>') == [{"content": '<tool_call>{"name": </tool_call>'}]
    assert text.feed("<tool_call>{") == [] and text.finish() == [{"content": "<tool_call>{"}]


@pytest.mark.parametrize("piece, kept", [("<tool_call>{", []), ("<tool_", []), (" far <tool_", [{"content": " "}]), (" far", [])])
def test_a_call_cut_by_the_length_of_the_answer_is_left_out(piece, kept):
    text = PlainText(Form(has_calls=True), Written(content="so"))
    text.feed(piece)
    assert text.finish(is_cut=True) == kept


def test_a_waiting_guest_does_not_hold_up_background_work_for_another_model(start):
    engine, model = start(vram_budget_mb=1600)
    OneModelAtATime(engine)
    model.hold("story", 7)
    call = guest(engine, "story", stream=True)
    model.written_at("story")
    asked = time.monotonic()
    assert Call(engine, "own work", "background", model=OTHER).answer["message"]["content"] == "echo own work"
    assert time.monotonic() - asked < SOON_SECONDS
    assert gathered(call, COMPATIBLE, True)["text"] == STORY
    assert_nothing_is_left(engine)


@pytest.mark.parametrize("asked", [{"model": OTHER}, {"model": MAIN, "options": {"num_ctx": 1024}}])
def test_a_preload_stops_a_guest_that_goes_on_afterwards(start, asked):
    engine, model = start(vram_budget_mb=1600)
    OneModelAtATime(engine)
    model.hold("story", 7)
    call = guest(engine, "story", stream=True)
    model.written_at("story")
    began = time.monotonic()
    assert http_json(f"{engine.url}/api/generate", asked)["done_reason"] == "load"
    assert time.monotonic() - began < SOON_SECONDS
    time.sleep(0.3)
    assert [runner.name for runner in engine.engine.pool.loaded()] == [asked["model"]] and len(answers(engine)) == 1
    engine.engine.turns.guests_start_at = 0
    assert gathered(call, COMPATIBLE, True)["text"] == STORY
    assert_nothing_is_left(engine)


def test_a_preload_of_the_loaded_model_leaves_a_guest_alone(start):
    engine, model = start()
    model.hold("story", 7)
    call = guest(engine, "story")
    model.written_at("story")
    http_json(f"{engine.url}/api/generate", {"model": MAIN})
    assert answers(engine)[0]["state"] == "running" and answers(engine)[0]["stops"] == 0
    model.released["story"].set()
    assert gathered(call, COMPATIBLE, False)["text"] == STORY


def test_a_guest_loads_no_model_while_the_owner_is_being_answered(start):
    engine, model = start(vram_budget_mb=1600)
    OneModelAtATime(engine)
    model.hold("owner", 0)
    with_owner = owner(engine)
    model.written_at("owner")
    call = guest(engine, "story", model=OTHER)
    until(lambda: answers(engine), "the guest never came")
    time.sleep(0.3)
    assert not engine.engine.pool.is_awaited(MAIN)
    model.released["owner"].set()
    with_owner.done()
    assert gathered(call, COMPATIBLE, False)["text"] == STORY
    assert_nothing_is_left(engine)


SAID_ONCE = {"choices": [{"index": 0, "delta": {"content": "one"}}]}
ENDED = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
MORE, NO_MORE = {"content": " two", "tokens_predicted": 1}, {"content": "", "stop": True, "stop_type": "eos"}


def told(route_events: list, limit: int, goes: int) -> Turn:
    turn = carried_turn("background", lambda: False)
    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": limit}
    answers_left = iter(route_events)

    def events(path, asked):
        for event in next(answers_left):
            if isinstance(event, Exception):
                raise event
            yield event
    route = Route(events, lambda path, asked=None: {"prompt": "hi", "chat_template": ""})
    for go in range(goes):
        if go:
            turn.line_up_again()
        turn.carried.begin_attempt()
        with contextlib.suppress(Preempted, TurnRefused):
            list(turn.carried.stream(route, body))
    return turn


@pytest.mark.parametrize("route_events, limit, goes, was_cut", [
    ([[SAID_ONCE, ENDED]], 9, 1, False), ([[SAID_ONCE, too_late("it is late")]], 9, 1, True),
    ([[SAID_ONCE, Preempted()], [MORE, NO_MORE]], 9, 2, False), ([[SAID_ONCE, Preempted()], [MORE]], 2, 2, True),
    ([[SAID_ONCE, Preempted()], [ValueError(CONTEXT_OVERFLOW)]], 9, 2, True), ([[SAID_ONCE, Preempted()]], 1, 2, True),
    ([[SAID_ONCE, ENDED]], 9, 2, True)],
    ids=["whole", "cut by time", "went on to its end", "cut by its limit", "no room to go on", "nothing left to ask", "told again"])
def test_an_answer_only_counts_as_whole_when_the_runtime_said_its_last_event(route_events, limit, goes, was_cut):
    assert told(route_events, limit, goes).ended_early() is was_cut
