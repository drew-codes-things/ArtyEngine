import errno
import itertools
import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from arty_engine.config import Config
from arty_engine.runner import RunnerGone
from arty_engine.store import parse_name
from arty_engine.translate import StreamTranslator
from arty_engine.turns import (RESET_POLL_SECONDS, RETRY_AFTER_SECONDS, STARTS_AHEAD_OF_A_SWAP, ClientWatch, Turn, TurnQueue,
                               TurnRefused)
from engine_harness import RunningEngine, error_of, http_json
from fake_store import EMBED, add_model

MAIN = "qwen3:14b"
OTHER = "untemplated:latest"
WAIT_SECONDS = 20
MIB = 1024 * 1024
HELD = "held"


class Runtime:
    def __init__(self):
        self.order = []
        self.gates = {}
        self.scripts = {}
        self.ending = threading.Event()

    def gate(self, text: str) -> threading.Event:
        return self.gates.setdefault(text, threading.Event())

    def chat(self, body: dict) -> dict:
        text = body["messages"][-1]["content"]
        self.order.append(text)
        if text in self.scripts:
            return {"live_sse": self.scripted(text)}
        if body.get("stream"):
            return {"live_sse": self.events(text)}
        if text.startswith(HELD):
            self.gate(text).wait(WAIT_SECONDS)
        return {"json": {"choices": [{"message": {"role": "assistant", "content": f"echo {text}"}, "finish_reason": "stop"}]}}

    def events(self, text: str):
        yield data_line({"choices": [{"delta": {"content": f"echo {text}"}}]})
        if text.startswith(HELD):
            for _ in range(WAIT_SECONDS * 100):
                if self.gate(text).wait(0.01) or self.ending.is_set():
                    break
                yield data_line({"choices": [{"delta": {"content": "."}}]})
        yield data_line({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        yield "data: [DONE]"

    def scripted(self, text: str):
        before, after = self.scripts[text]
        yield from before
        self.gate(text).wait(WAIT_SECONDS)
        yield from after

    def lines_as_written(self, body: dict) -> dict:
        self.order.append(body["input"])
        return {"live_sse": self.scripted(body["input"]), "ending": "\n"}

    def embedding(self, body: dict) -> dict:
        text = body.get("query") or "".join(body["input"])
        self.order.append(text)
        self.gate(text).wait(WAIT_SECONDS)
        return {"json": {"data": [{"index": 0, "embedding": [0.5]}]}}

    def completion(self, body: dict) -> dict:
        self.order.append(body["prompt"])
        if body["prompt"] in self.scripts:
            return {"live_sse": self.scripted(body["prompt"])}
        if body.get("stream"):
            return {"live_sse": self.completion_events(body["prompt"])}
        self.gate(body["prompt"]).wait(WAIT_SECONDS)
        return {"json": {"content": "done", "stop": True}}

    def completion_events(self, text: str):
        for _ in range(WAIT_SECONDS * 100):
            if self.gate(text).wait(0.01) or self.ending.is_set():
                break
            yield data_line({"content": "."})
        yield data_line({"content": "", "stop": True})

    def release_all(self) -> None:
        self.ending.set()
        for gate in list(self.gates.values()):
            gate.set()

    @property
    def replies(self) -> dict:
        return {"/v1/chat/completions": self.chat, "/completion": self.completion, "/infill": self.completion,
                "/v1/responses": self.lines_as_written, "/v1/embeddings": self.embedding, "/v1/rerank": self.embedding}


def data_line(event: dict) -> str:
    return f"data: {json.dumps(event)}"


@pytest.fixture
def start(tmp_path):
    running = []

    def make(**settings):
        runtime = Runtime()
        settings = {"default_keep_alive": "-1", "vram_budget_mb": 100000, "voice_callers": ["127.0.0.1"], **settings}
        engine = RunningEngine(tmp_path / f"engine{len(running)}", runtime.replies, **settings)
        running.append((engine, runtime))
        return engine, runtime
    yield make
    for engine, runtime in running:
        runtime.release_all()
        engine.close()


class Call:
    def __init__(self, engine, text: str, priority=None, model: str = MAIN, path: str = "/api/chat", **body):
        self.text = text
        self.result = None
        self.error = None
        self.begun = threading.Event()
        body = {"model": model, "stream": False, "messages": [{"role": "user", "content": text}], **body}
        if priority:
            body["priority"] = priority
        self.thread = threading.Thread(target=self._run, args=(f"{engine.url}{path}", body), daemon=True)
        self.thread.start()

    def _run(self, url: str, body: dict) -> None:
        request = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST")
        try:
            with urllib.request.urlopen(request, timeout=WAIT_SECONDS * 2) as response:
                first_line = response.readline()
                self.begun.set()
                self.result = (first_line + response.read()).decode()
        except urllib.error.HTTPError as error:
            self.error = (error.code, json.loads(error.read()))
        except OSError as error:
            self.error = (0, str(error))

    def done(self) -> "Call":
        self.thread.join(WAIT_SECONDS * 2)
        assert not self.thread.is_alive(), f"{self.text} never got an answer"
        return self

    @property
    def answer(self) -> dict:
        assert self.done().error is None, self.error
        return json.loads(self.result)

    @property
    def lines(self) -> list[dict]:
        assert self.done().error is None, self.error
        return [json.loads(line.removeprefix("data: ")) for line in self.result.splitlines()
                if line.startswith(("{", "data: {"))]


def until(condition, what: str) -> None:
    deadline = time.monotonic() + WAIT_SECONDS
    while not condition():
        assert time.monotonic() < deadline, what
        time.sleep(0.005)


def waiting(engine) -> int:
    return sum(engine.engine.turns.status()["waiting"].values())


def queue_up(engine, text: str, priority=None, **body) -> Call:
    before = waiting(engine)
    call = Call(engine, text, priority, **body)
    until(lambda: waiting(engine) > before, f"{text} never queued")
    return call


def hold(engine, runtime, text: str = "held first", priority=None, **body) -> Call:
    call = Call(engine, text, priority, **body)
    until(lambda: text in runtime.order, f"{text} never reached the runtime")
    return call


def assert_nothing_is_left(engine) -> None:
    turns, pool = engine.engine.turns, engine.engine.pool
    until(lambda: not turns.running and not turns.waiting, "a turn was left behind")
    until(lambda: all(runner.in_flight == 0 for runner in pool.loaded()), "a runner was never released")
    assert not any(pool.awaited.values())
    for lock in (turns.lock, pool.load_lock, pool.state):
        taken = []
        checker = threading.Thread(target=lambda: taken.append(lock.acquire(timeout=5)) or lock.release())
        checker.start()
        checker.join(WAIT_SECONDS)
        assert taken == [True]


def test_waiting_requests_start_voice_then_chat_then_background_and_by_arrival(start):
    engine, runtime = start()
    calls = [hold(engine, runtime)]
    for text, priority in [("background 1", "background"), ("chat 1", None), ("voice 1", "voice"), ("background 2", "background"),
                           ("chat 2", "chat"), ("voice 2", "voice")]:
        calls.append(queue_up(engine, text, priority))
    runtime.gate("held first").set()
    for call in calls:
        assert call.answer["message"]["content"] == f"echo {call.text}"
    assert runtime.order == ["held first", "voice 1", "voice 2", "chat 1", "chat 2", "background 1", "background 2"]
    assert_nothing_is_left(engine)


def test_the_compatible_api_takes_the_priority_and_the_runtime_never_sees_it(start):
    engine, runtime = start()
    first = hold(engine, runtime)
    later = queue_up(engine, "chat", path="/v1/chat/completions")
    urgent = queue_up(engine, "voice", "voice", path="/v1/chat/completions")
    runtime.gate("held first").set()
    assert urgent.answer["choices"][0]["message"]["content"] == "echo voice"
    first.done(), later.done()
    assert runtime.order == ["held first", "voice", "chat"]
    assert all("priority" not in request["body"] for request in engine.upstream_requests())


@pytest.mark.parametrize("path", ["/api/chat", "/api/generate", "/v1/chat/completions", "/completion"])
def test_an_unknown_priority_is_refused(start, path):
    engine, _ = start()
    body = {"model": MAIN, "priority": "urgent", "prompt": "hi", "messages": [{"role": "user", "content": "hi"}]}
    status, answer = error_of(lambda: http_json(f"{engine.url}{path}", body))
    assert status == 400 and "voice, chat, background" in json.dumps(answer)
    assert engine.upstream_requests() == []


def test_beyond_the_limit_a_request_is_told_at_once(start):
    engine, runtime = start(queue_limit=2)
    calls = [hold(engine, runtime), queue_up(engine, "one"), queue_up(engine, "two")]
    status, body = Call(engine, "three").done().error
    assert status == 429 and "2 requests are already waiting" in body["error"]
    status, body = Call(engine, "four", "voice", path="/v1/chat/completions").done().error
    assert status == 429 and body["error"]["type"] == "rate_limit_error"
    runtime.gate("held first").set()
    assert [call.done().error for call in calls] == [None] * 3
    assert_nothing_is_left(engine)


def reply_headers(url: str, body: dict) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(body).encode()), timeout=WAIT_SECONDS) as response:
            return response.status, response.headers
    except urllib.error.HTTPError as error:
        with error:
            return error.code, error.headers


@pytest.mark.parametrize("path", ["/api/chat", "/v1/chat/completions"])
def test_a_request_beyond_the_limit_is_told_when_to_ask_again(start, path):
    engine, runtime = start(queue_limit=0)
    first = hold(engine, runtime)
    status, headers = reply_headers(f"{engine.url}{path}", {"model": MAIN, "messages": [{"role": "user", "content": "late"}]})
    assert status == 429 and int(headers["Retry-After"]) == RETRY_AFTER_SECONDS
    runtime.gate("held first").set()
    first.done()


def test_only_a_full_queue_says_when_to_ask_again(start):
    engine, _ = start()
    asked = {"model": MAIN, "stream": False, "messages": [{"role": "user", "content": "hi"}]}
    for body, expected in [(asked, 200), ({**asked, "model": "missing"}, 404), ({**asked, "priority": "urgent"}, 400)]:
        status, headers = reply_headers(f"{engine.url}/api/chat", body)
        assert status == expected and "Retry-After" not in headers


@pytest.mark.parametrize("version", [b"1.1", b"1.0"])
def test_a_client_that_goes_away_leaves_the_queue_at_once(start, version):
    engine, runtime = start()
    first = hold(engine, runtime)
    address = urlsplit(engine.url)
    body = json.dumps({"model": MAIN, "messages": [{"role": "user", "content": "leaver"}]}).encode()
    connection = socket.create_connection((address.hostname, address.port))
    connection.sendall(b"POST /api/chat HTTP/%s\r\nHost: 127.0.0.1\r\nContent-Length: %d\r\n\r\n%s"
                       % (version, len(body), body))
    until(lambda: waiting(engine) == 1, "the request never queued")
    closed = time.monotonic()
    connection.close()
    until(lambda: waiting(engine) == 0, "the request stayed in the queue")
    assert time.monotonic() - closed < 2
    runtime.gate("held first").set()
    first.done()
    assert_nothing_is_left(engine)
    assert runtime.order == ["held first"]


def half_closed(engine, text: str, version: str = "1.1") -> socket.socket:
    address = urlsplit(engine.url)
    body = json.dumps({"model": MAIN, "stream": False, "messages": [{"role": "user", "content": text}]}).encode()
    connection = socket.create_connection((address.hostname, address.port), timeout=WAIT_SECONDS)
    connection.sendall(b"POST /api/chat HTTP/%s\r\nHost: 127.0.0.1\r\nContent-Length: %d\r\n\r\n%s"
                       % (version.encode(), len(body), body))
    connection.shutdown(socket.SHUT_WR)
    return connection


def everything_from(connection: socket.socket) -> bytes:
    with connection, connection.makefile("rb") as answer:
        return answer.read()


def test_a_client_that_only_closed_its_sending_side_is_answered_when_a_slot_is_free(start):
    engine, _ = start()
    answer = everything_from(half_closed(engine, "one way"))
    assert answer.startswith(b"HTTP/1.1 200 ") and b"echo one way" in answer
    assert_nothing_is_left(engine)


@pytest.mark.parametrize("version, interim", [("1.1", b"HTTP/1.1 100 Continue\r\n\r\n"), ("1.0", b"")])
def test_a_client_that_only_closed_its_sending_side_keeps_its_place_in_the_queue(start, version, interim):
    engine, runtime = start()
    first = hold(engine, runtime)
    connection = half_closed(engine, "one way", version)
    until(lambda: waiting(engine) == 1, "the request never queued")
    time.sleep(0.5)
    assert waiting(engine) == 1
    runtime.gate("held first").set()
    first.done()
    answer = everything_from(connection)
    assert answer.startswith(interim + b"HTTP/1.1 200 ") and b"echo one way" in answer
    assert_nothing_is_left(engine)


class ResetAfter:
    def __init__(self, looks: int):
        self.near, self.far = socket.socketpair()
        self.far.close()
        self.looks = looks
        self.now = 0.0

    def fileno(self) -> int:
        return self.near.fileno()

    def recv(self, *asked) -> bytes:
        return self.near.recv(*asked)

    def getsockopt(self, *asked) -> int:
        self.looks -= 1
        return errno.ECONNRESET if self.looks == 0 else 0

    def monotonic(self) -> float:
        self.now += RESET_POLL_SECONDS / 10
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def watched(monkeypatch, looks: int) -> tuple[ClientWatch, ResetAfter]:
    connection = ResetAfter(looks)
    monkeypatch.setattr("arty_engine.turns.time", connection)
    return ClientWatch(connection, lambda: None), connection


def test_a_reset_that_takes_a_moment_is_waited_for_and_remembered(monkeypatch):
    client, connection = watched(monkeypatch, looks=3)
    with connection.near:
        assert client.gone() and client.gone()


def test_a_reset_that_comes_after_the_wait_still_counts(monkeypatch):
    client, connection = watched(monkeypatch, looks=1000)
    with connection.near:
        assert not client.gone()
        connection.looks = 1
        assert client.gone()


def test_a_client_that_left_just_before_its_turn_is_not_answered():
    queue = full_queue(Turn(), 10, [])
    del queue._wait
    leaver = Turn(gone=lambda: leaver.granted.is_set())
    refused = []

    def enter():
        try:
            queue.enter(leaver, MAIN)
        except ConnectionResetError as error:
            refused.append(error)
    thread = threading.Thread(target=enter, daemon=True)
    thread.start()
    until(lambda: leaver in queue.waiting, "the turn never queued")
    queue.leave(queue.running[0])
    thread.join(WAIT_SECONDS)
    assert len(refused) == 1 and not queue.running and not queue.waiting


def test_the_status_counts_each_kind_and_the_longest_wait_without_request_text(start):
    engine, runtime = start()
    calls = [hold(engine, runtime, "held secret words", "background"), queue_up(engine, "more secret words", "voice"),
             queue_up(engine, "other secret words")]
    time.sleep(0.2)
    queue = http_json(f"{engine.url}/api/status")["queue"]
    assert queue["running"] == {"voice": 0, "chat": 0, "background": 1}
    assert queue["waiting"] == {"voice": 1, "chat": 1, "background": 0}
    assert queue["longest_wait_seconds"] >= 0.2 and queue["queue_limit"] == 256
    assert "secret" not in json.dumps(http_json(f"{engine.url}/api/status"))
    runtime.gate("held secret words").set()
    for call in calls:
        call.done()


def test_a_keep_alive_of_zero_does_not_unload_between_queued_requests(start):
    engine, runtime = start()
    first = hold(engine, runtime, keep_alive=0)
    second = queue_up(engine, "second", keep_alive=0)
    runtime.gate("held first").set()
    first.done(), second.done()
    assert len(engine.launcher.launched) == 1
    until(lambda: not engine.engine.pool.loaded(), "the model stayed loaded")


class OneModelAtATime:
    def __init__(self, engine):
        weights = engine.engine.store.get(MAIN).model_path
        os.truncate(weights, 1000 * MIB)
        other = engine.engine.store.get(OTHER).model_path
        os.truncate(other, 1000 * MIB)


def test_waiting_requests_go_before_a_swap_only_up_to_the_limit(start):
    engine, runtime = start(vram_budget_mb=1600)
    OneModelAtATime(engine)
    calls = [hold(engine, runtime)]
    calls += [queue_up(engine, f"same {number}") for number in range(10)]
    swap = Call(engine, "other model", model=OTHER)
    until(lambda: engine.engine.pool.is_awaited(MAIN), "the swap never waited")
    runtime.gate("held first").set()
    for call in [*calls, swap]:
        assert call.answer["message"]["content"] == f"echo {call.text}"
    assert runtime.order.index("other model") == 1 + STARTS_AHEAD_OF_A_SWAP
    assert len(runtime.order) == 12
    assert_nothing_is_left(engine)


def test_background_does_not_start_while_a_chat_waits_for_a_swap(start):
    engine, runtime = start(vram_budget_mb=1600, parallel=2)
    OneModelAtATime(engine)
    first = hold(engine, runtime)
    swap = Call(engine, "other model", model=OTHER)
    until(lambda: engine.engine.pool.is_awaited(MAIN), "the swap never waited")
    background = queue_up(engine, "background", "background")
    time.sleep(0.3)
    assert runtime.order == ["held first"]
    runtime.gate("held first").set()
    first.done(), swap.done(), background.done()
    assert runtime.order == ["held first", "other model", "background"]
    assert_nothing_is_left(engine)


def test_a_stop_during_a_swap_answers_everyone_and_leaves_no_lock(start):
    engine, runtime = start(vram_budget_mb=1600)
    OneModelAtATime(engine)
    first = hold(engine, runtime)
    swap = Call(engine, "other model", model=OTHER)
    until(lambda: engine.engine.pool.is_awaited(MAIN), "the swap never waited")
    queued = [queue_up(engine, f"same {number}") for number in range(3)]
    engine.engine.pool.shutdown()
    runtime.release_all()
    for call in [first, swap, *queued]:
        call.done()
    assert [call.error[0] for call in queued] == [503] * 3
    assert swap.error[0] == 500 and "stopping" in swap.error[1]["error"]
    assert_nothing_is_left(engine)


@pytest.mark.time_limit(120)
def test_two_hundred_requests_at_once_get_one_answer_each(tmp_path):
    runtime = Runtime()
    engine = RunningEngine(tmp_path, runtime.replies, default_keep_alive="-1", vram_budget_mb=100000, parallel=4,
                           voice_callers=["127.0.0.1"])
    kinds = itertools.cycle(["voice", "chat", "background", None])
    try:
        calls = [Call(engine, f"request {number}", next(kinds)) for number in range(200)]
        for call in calls:
            assert call.answer["message"]["content"] == f"echo {call.text}"
        assert sorted(runtime.order) == sorted(call.text for call in calls)
        assert_nothing_is_left(engine)
    finally:
        engine.close()


def test_background_answers_are_left_alone_unless_the_setting_is_on(start):
    engine, runtime = start()
    background = hold(engine, runtime, priority="background", stream=True)
    voice = queue_up(engine, "voice", "voice")
    time.sleep(0.3)
    assert waiting(engine) == 1
    runtime.gate("held first").set()
    assert background.lines[-1]["done_reason"] == "stop"
    voice.done()


@pytest.mark.parametrize("path", ["/api/chat", "/api/generate"])
def test_a_streamed_background_answer_is_stopped_with_a_reason(start, path):
    engine, runtime = start(stop_background_for_urgent=True)
    body = {"prompt": "held first"} if path == "/api/generate" else {}
    background = hold(engine, runtime, priority="background", path=path, stream=True, **body)
    voice = Call(engine, "voice", "voice")
    assert background.lines[-1]["done_reason"] == "preempted" and background.lines[-1]["done"] is True
    assert voice.answer["message"]["content"] == "echo voice"
    assert_nothing_is_left(engine)


def test_a_streamed_compatible_background_answer_is_stopped_with_a_reason(start):
    engine, runtime = start(stop_background_for_urgent=True)
    background = hold(engine, runtime, priority="background", path="/v1/chat/completions", stream=True)
    Call(engine, "voice", "voice").done()
    assert background.lines[-1]["choices"][0]["finish_reason"] == "preempted"
    assert background.result.rstrip().endswith("data: [DONE]")


@pytest.mark.parametrize("stream", [True, False])
def test_a_passed_through_background_answer_is_stopped_with_a_reason(start, stream):
    engine, runtime = start(stop_background_for_urgent=True)
    background = hold(engine, runtime, "held prompt", "background", path="/completion", prompt="held prompt", stream=stream)
    voice = Call(engine, "voice", "voice")
    assert voice.answer["message"]["content"] == "echo voice"
    background.done()
    if stream:
        assert "preempted" in background.lines[-1]["error"]["message"]
    else:
        assert background.error[0] == 503 and "ask again" in background.error[1]["error"]


@pytest.mark.parametrize("path", ["/api/chat", "/v1/chat/completions"])
def test_a_background_answer_that_is_not_streamed_is_stopped_with_a_503(start, path):
    engine, runtime = start(stop_background_for_urgent=True)
    background = hold(engine, runtime, priority="background", path=path)
    voice = Call(engine, "voice", "voice")
    assert voice.done().error is None
    status, body = background.done().error
    assert status == 503 and "ask again" in json.dumps(body)
    assert_nothing_is_left(engine)


@pytest.mark.parametrize("slots", [1, 2])
def test_a_voice_request_for_another_model_stops_every_background_answer_in_its_way(start, slots):
    engine, runtime = start(stop_background_for_urgent=True, vram_budget_mb=1600, parallel=slots)
    OneModelAtATime(engine)
    background = [hold(engine, runtime, f"held {number}", "background", stream=True) for number in range(slots)]
    voice = Call(engine, "voice", "voice", model=OTHER)
    until(lambda: voice.result, "the voice request waited for the background answers")
    assert [call.lines[-1]["done_reason"] for call in background] == ["preempted"] * slots
    assert voice.answer["message"]["content"] == "echo voice"
    assert_nothing_is_left(engine)


def test_a_voice_request_stops_the_background_answer_of_a_model_it_may_not_share_with(start):
    engine, runtime = start(stop_background_for_urgent=True, model_settings={OTHER: {"loads_with": []}})
    background = hold(engine, runtime, priority="background", stream=True)
    voice = Call(engine, "voice", "voice", model=OTHER)
    until(lambda: voice.result, "the voice request waited for the background answer")
    assert background.lines[-1]["done_reason"] == "preempted"
    assert voice.answer["message"]["content"] == "echo voice"
    assert_nothing_is_left(engine)


def test_only_an_urgent_request_that_waits_for_the_swap_stops_a_background_answer(start):
    engine, runtime = start(stop_background_for_urgent=True, vram_budget_mb=1600, parallel=2)
    OneModelAtATime(engine)
    background = hold(engine, runtime, priority="background", stream=True)
    swap = Call(engine, "other model", "background", model=OTHER)
    until(lambda: engine.engine.pool.is_awaited(MAIN), "the swap never waited")
    assert Call(engine, "chat").answer["message"]["content"] == "echo chat"
    assert [turn.stopped for turn in engine.engine.turns.running] == [False, False]
    voice = Call(engine, "voice", "voice", model=OTHER)
    until(lambda: voice.result, "the voice request waited for the background answer")
    assert background.lines[-1]["done_reason"] == "preempted"
    assert swap.done().error is None
    assert_nothing_is_left(engine)


def test_a_voice_request_with_another_context_stops_the_background_answer_in_its_way(start):
    engine, runtime = start(stop_background_for_urgent=True, parallel=2)
    background = hold(engine, runtime, priority="background", stream=True)
    voice = Call(engine, "voice", "voice", options={"num_ctx": 2048})
    until(lambda: voice.result, "the voice request waited for the background answer")
    assert background.lines[-1]["done_reason"] == "preempted"
    assert_nothing_is_left(engine)


def test_a_chat_is_never_stopped_for_a_voice_request(start):
    engine, runtime = start(stop_background_for_urgent=True)
    chat = hold(engine, runtime, stream=True)
    voice = queue_up(engine, "voice", "voice")
    time.sleep(0.3)
    assert waiting(engine) == 1
    runtime.gate("held first").set()
    assert chat.lines[-1]["done_reason"] == "stop"
    voice.done()


class OneSlotPool:
    closing = False
    slots = 1
    awaited = ()

    def slots_for(self, name):
        return self.slots

    def is_awaited(self, name):
        return name in self.awaited


def entering(queue: TurnQueue, turn: Turn, order: list) -> threading.Thread:
    def run():
        queue.enter(turn, MAIN)
        order.append(turn)
        queue.leave(turn)
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    until(lambda: turn in queue.waiting, "the turn never queued")
    return thread


@pytest.mark.parametrize("waited, first", [(599, "chat"), (600, "background")])
def test_a_background_request_that_waited_long_enough_moves_up_one_step(waited, first):
    now = [0.0]
    queue = TurnQueue(OneSlotPool(), limit=10, promote_after=600, stop_background=False, clock=lambda: now[0])
    holder = Turn()
    queue.enter(holder, MAIN)
    order = []
    threads = [entering(queue, Turn("background"), order)]
    now[0] = waited
    threads.append(entering(queue, Turn("chat"), order))
    queue.leave(holder)
    for thread in threads:
        thread.join(WAIT_SECONDS)
    assert order[0].kind == first and len(order) == 2


def test_a_chat_that_waited_long_enough_goes_before_newer_voice_requests():
    now = [0.0]
    queue = TurnQueue(OneSlotPool(), limit=10, promote_after=600, stop_background=False, clock=lambda: now[0])
    holder = Turn()
    queue.enter(holder, MAIN)
    order = []
    threads = [entering(queue, Turn("chat"), order)]
    now[0] = 600
    threads.append(entering(queue, Turn("voice"), order))
    queue.leave(holder)
    for thread in threads:
        thread.join(WAIT_SECONDS)
    assert [turn.kind for turn in order] == ["chat", "voice"]


@pytest.mark.parametrize("settings", [{"queue_limit": -1}, {"background_wait_seconds": 0}, {"stop_background_for_urgent": "yes"}])
def test_wrong_queue_settings_are_refused(settings):
    with pytest.raises(ValueError):
        Config(**settings)


def full_queue(holder: Turn, limit: int, waiting_kinds: list, stop_background: bool = False, promote_after: float = 600) -> TurnQueue:
    queue = TurnQueue(OneSlotPool(), limit=limit, promote_after=promote_after, stop_background=stop_background)
    queue._wait = lambda turn: None
    queue.enter(holder, MAIN)
    for kind in waiting_kinds:
        queue.enter(Turn(kind), MAIN)
    return queue


def background_turn() -> Turn:
    return Turn("background", may_stop=True)


def test_a_refused_voice_request_stops_no_background_answer_without_a_queue():
    background = background_turn()
    queue = full_queue(background, 0, [], stop_background=True)
    with pytest.raises(TurnRefused):
        queue.enter(Turn("voice"), MAIN)
    assert background.stoppable and not background.stopped
    assert not queue.waiting and queue.running == [background]


def test_a_refused_voice_request_stops_no_background_answer_beside_a_full_queue():
    older, newer = background_turn(), background_turn()
    queue = full_queue(older, 1, [], stop_background=True)
    queue.pool.slots = 2
    queue.enter(newer, MAIN)
    queue.enter(Turn("voice"), MAIN)
    before = list(queue.waiting)
    assert (older.stopped, newer.stopped) == (False, True)
    with pytest.raises(TurnRefused):
        queue.enter(Turn("voice"), MAIN)
    assert not older.stopped and list(queue.waiting) == before


def test_a_voice_request_the_full_server_refuses_leaves_the_background_answer_running(start):
    engine, runtime = start(stop_background_for_urgent=True, queue_limit=0)
    background = hold(engine, runtime, priority="background", stream=True)
    assert Call(engine, "voice", "voice").done().error[0] == 429
    time.sleep(0.3)
    runtime.gate("held first").set()
    assert background.lines[-1]["done_reason"] == "stop"
    assert_nothing_is_left(engine)


@pytest.mark.parametrize("kind", ["voice", "chat"])
def test_waiting_background_requests_never_get_a_more_urgent_one_refused(kind):
    queue = full_queue(Turn(), 3, ["background"] * 3)
    urgent = Turn(kind)
    queue.enter(urgent, MAIN)
    assert urgent in queue.waiting
    with pytest.raises(TurnRefused):
        queue.enter(Turn("background"), MAIN)


def test_waiting_urgent_requests_count_against_a_background_one():
    queue = full_queue(Turn(), 2, ["voice", "chat"])
    with pytest.raises(TurnRefused):
        queue.enter(Turn("background"), MAIN)


class CountedKind(str):
    reads = 0

    def __eq__(self, other):
        CountedKind.reads += 1
        return str.__eq__(self, other)

    __hash__ = str.__hash__


def kind_reads_of_one_pass(count: int) -> int:
    queue = full_queue(Turn(), count, [CountedKind("background")] * count, stop_background=True)
    CountedKind.reads = 0
    queue._pump()
    return CountedKind.reads


def test_the_work_of_one_pass_grows_in_step_with_the_requests_waiting():
    assert kind_reads_of_one_pass(160) <= 5 * kind_reads_of_one_pass(40)


def test_a_waiting_request_starts_when_a_slot_appears_though_no_request_comes_or_goes():
    pool = OneSlotPool()
    queue = TurnQueue(pool, limit=10, promote_after=600, stop_background=False)
    queue.enter(Turn(), MAIN)
    order = []
    thread = entering(queue, Turn(), order)
    pool.slots = 2
    thread.join(WAIT_SECONDS)
    assert len(order) == 1


def test_a_model_that_is_gone_when_the_turn_comes_is_not_answered(start):
    engine, runtime = start()
    first = hold(engine, runtime)
    second = queue_up(engine, "second")
    parse_name(MAIN).manifest_path(Path(engine.config.model_roots[0])).unlink()
    runtime.gate("held first").set()
    assert first.done().error is None
    assert second.done().error[0] == 404
    assert runtime.order == ["held first"]
    assert_nothing_is_left(engine)


def test_a_request_asked_again_on_a_fresh_runner_keeps_its_slot(start):
    engine, _ = start()
    turn, others, kept = Turn(), [], []

    def work(runner, load_seconds):
        kept.append(turn in engine.engine.turns.running)
        if len(kept) == 1:
            others.append(queue_up(engine, "other"))
            runner.process.returncode = -6
            raise RunnerGone("the runner died")
        assert waiting(engine) == 1

    engine.engine.with_runner(engine.engine.model(MAIN), {}, None, work, turn=turn)
    assert kept == [True, True]
    assert others[0].answer["message"]["content"] == "echo other"
    assert_nothing_is_left(engine)


def test_filling_in_the_middle_waits_for_a_slot(start):
    engine, runtime = start()
    first = hold(engine, runtime)
    fill_in = queue_up(engine, "fill", path="/infill", prompt="fill")
    runtime.gate("fill").set()
    time.sleep(0.3)
    assert runtime.order == ["held first"]
    runtime.gate("held first").set()
    first.done()
    assert fill_in.answer["content"] == "done"


def test_a_background_request_that_moved_up_is_not_stopped():
    now = [0.0]
    queue = full_queue(Turn(), 10, [], stop_background=True)
    queue.clock = lambda: now[0]
    promoted = background_turn()
    queue.enter(promoted, MAIN)
    now[0] = 600
    queue.leave(queue.running[0])
    assert queue.running == [promoted]
    queue.enter(Turn("voice"), MAIN)
    assert not promoted.stoppable and not promoted.stopped


def test_each_urgent_request_stops_one_background_answer_the_newest_first():
    background = [background_turn() for _ in range(3)]
    queue = full_queue(background[0], 10, [], stop_background=True)
    queue.pool.slots = 3
    for turn in background[1:]:
        queue.enter(turn, MAIN)
    for stopped in ([False, False, True], [False, True, True]):
        queue.enter(Turn("voice"), MAIN)
        queue.review()
        assert [turn.stopped for turn in background] == stopped


def test_an_urgent_request_that_finds_a_slot_stops_nothing():
    background = background_turn()
    queue = full_queue(background, 10, [], stop_background=True)
    queue.pool.slots = 2
    queue.enter(Turn("voice"), MAIN)
    assert not background.stopped


def test_only_the_model_that_must_make_way_loses_its_background_answers():
    here, elsewhere = background_turn(), background_turn()
    queue = full_queue(here, 10, [], stop_background=True)
    queue.enter(elsewhere, "a third model")
    queue.enter(Turn("voice"), OTHER)
    queue.load_needed()
    assert not here.stopped and not elsewhere.stopped
    queue.pool.awaited = (MAIN,)
    queue.review()
    assert here.stopped and not elsewhere.stopped


def test_a_swap_that_no_urgent_request_waits_for_stops_nothing():
    background = background_turn()
    queue = full_queue(background, 10, [], stop_background=True)
    queue.enter(background_turn(), OTHER)
    queue.load_needed()
    queue.pool.awaited = (MAIN,)
    queue.review()
    assert not background.stopped


@pytest.mark.parametrize("path, fields", [("/api/embed", {"input": "held text"}), ("/api/embeddings", {"prompt": "held text"}),
                                          ("/v1/embeddings", {"input": "held text"}),
                                          ("/v1/rerank", {"query": "held text", "documents": ["a"]})])
def test_embeddings_and_reranking_are_never_stopped(start, path, fields):
    engine, runtime = start(stop_background_for_urgent=True)
    add_model(Path(engine.config.model_roots[0]), "ranker", "latest", {**EMBED, "nomic-bert.pooling_type": 4}, {"blk.0.w": (10, 10)})
    model = "ranker" if "rerank" in path else "nomic-embed-text"
    background = hold(engine, runtime, "held text", "background", model=model, path=path, **fields)
    voice = queue_up(engine, "voice", "voice", model=model, path=path, **{**fields, next(iter(fields)): "voice"})
    time.sleep(0.3)
    assert [turn.stopped for turn in engine.engine.turns.running] == [False]
    runtime.release_all()
    runtime.gate("voice").set()
    assert background.done().error is None and voice.done().error is None


CHAT_END = [data_line({"choices": [{"delta": {}, "finish_reason": "stop"}]}), data_line({"choices": [], "usage": {"completion_tokens": 1}}),
            "data: [DONE]"]


def stopped_after_its_last_piece(start, script: tuple, **asked) -> Call:
    engine, runtime = start(stop_background_for_urgent=True)
    runtime.scripts["scripted"] = script
    background = hold(engine, runtime, "scripted", "background", stream=True, **asked)
    assert background.begun.wait(WAIT_SECONDS), "the first piece never arrived"
    voice = Call(engine, "voice", "voice")
    until(lambda: any(turn.stopped for turn in engine.engine.turns.running), "the background answer was not stopped")
    runtime.gate("scripted").set()
    assert voice.done().error is None
    assert_nothing_is_left(engine)
    return background.done()


@pytest.mark.parametrize("path", ["/api/chat", "/v1/chat/completions"])
def test_an_answer_that_ends_as_it_is_stopped_keeps_its_own_ending(start, path):
    background = stopped_after_its_last_piece(start, ([data_line({"choices": [{"delta": {"content": "all"}}]})], CHAT_END), path=path)
    assert "preempted" not in background.result
    if path == "/api/chat":
        assert background.lines[-1]["done_reason"] == "stop"
    else:
        assert '"finish_reason": "stop"' in background.result and background.result.rstrip().endswith("data: [DONE]")


def test_a_passed_through_answer_that_ends_as_it_is_stopped_keeps_its_own_ending(start):
    script = ([data_line({"content": "all"})], [data_line({"content": "", "stop": True})])
    background = stopped_after_its_last_piece(start, script, path="/completion", prompt="scripted")
    assert "preempted" not in background.result and '"stop": true' in background.result


def test_a_passed_through_answer_is_stopped_between_two_events_not_inside_one(start):
    event = ["event: delta", data_line({"type": "delta", "text": "a"}), ""]
    script = (event[:1], event[1:] + event * 3)
    background = stopped_after_its_last_piece(start, script, path="/v1/responses", input="scripted")
    delivered, _, rest = background.result.partition("event: error\n")
    assert delivered == "\n".join(event) + "\n" and "preempted" in rest


def test_a_tool_call_cut_short_by_a_stop_is_not_delivered():
    translator = StreamTranslator(MAIN, 0.0, time.monotonic())
    begun = {"index": 0, "id": "call_1", "function": {"name": "delete_file", "arguments": '{"path": "/a'}}
    assert not [chunk for chunk in translator.feed({"choices": [{"delta": {"tool_calls": [begun]}}]}) if chunk["message"].get("tool_calls")]
    translator.stop_early()
    chunks = translator.finish_chunks()
    assert "delete_file" not in json.dumps(chunks) and chunks[-1]["done_reason"] == "preempted"
