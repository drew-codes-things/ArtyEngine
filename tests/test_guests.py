import json
import logging
import os
import socket
import threading
import time
import urllib.error
import urllib.request

import pytest

from arty_engine import guests, server, turns
from arty_engine.config import Config
from arty_engine.guestdoor import GuestDoor
from arty_engine.guestrequest import MOST_REPEATS, MOST_REPEATS_IN_ALL, MOST_SCHEMA_PARTS, Unwelcome, clean_request
from arty_engine.guests import MOST_CONNECTIONS, OTHER_WORDS, PLAIN_WORDS, SPARE_CONNECTIONS, GuestServer, GuestWriter
from engine_harness import RunningEngine, http_json
from stand_in_model import StandInModel
from test_carryon import SCRIPTS, STORY, WEATHER, owner
from test_turns import MAIN, OTHER, WAIT_SECONDS, assert_nothing_is_left, until

KEY = "a-key-only-for-these-tests"
CHAT, MODELS = "/v1/chat/completions", "/v1/models"
HELLO = [{"role": "user", "content": "story"}]


class Door:
    def __init__(self, tmp_path, scripts: dict, limits: dict, settings: dict):
        self.key_file = tmp_path / "guests.key"
        self.key_file.write_text(f"{KEY}\n")
        self.key_file.chmod(0o600)
        self.model = StandInModel(scripts)
        guests_settings = {"listen": "127.0.0.1:0", "models": [MAIN], "key_file": str(self.key_file), **limits}
        self.engine = RunningEngine(tmp_path / "engine", self.model.replies, default_keep_alive="-1", vram_budget_mb=100000,
                                    guests=guests_settings, **settings)
        self.server = guests.open_door(self.engine.engine, ("127.0.0.1", 0), server.make_handler(self.engine.engine))
        self.address = self.server.server_address

    def ask(self, path: str = CHAT, body: dict | None = None, key: str | None = KEY, headers: dict | None = None, method: str | None = None):
        given = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {}), **(headers or {})}
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(f"http://127.0.0.1:{self.address[1]}{path}", data=data, headers=given, method=method)
        try:
            with urllib.request.urlopen(request, timeout=WAIT_SECONDS) as response:
                return response.status, response.read().decode(), dict(response.headers)
        except urllib.error.HTTPError as error:
            return error.code, error.read().decode(), dict(error.headers)

    def chat(self, **body):
        return self.ask(body={"model": MAIN, "messages": HELLO, **body})

    def later(self, **body) -> "Later":
        return Later(lambda: self.chat(**body))

    def status(self) -> dict:
        return http_json(f"{self.engine.url}/api/status")["guests"]

    def close(self):
        self.model.release_all()
        guests.close_door(self.engine.engine, self.server)
        self.engine.close()


class Later:
    def __init__(self, work):
        self.thread = threading.Thread(target=lambda: setattr(self, "found", work()), daemon=True)
        self.thread.start()

    @property
    def answer(self):
        self.thread.join(WAIT_SECONDS)
        assert not self.thread.is_alive(), "no answer came"
        return self.found


@pytest.fixture
def opened(tmp_path, monkeypatch):
    monkeypatch.setattr(turns, "RESUME_QUIET_SECONDS", 0.05)
    doors = []

    def make(scripts=None, limits=None, **settings):
        doors.append(Door(tmp_path / str(len(doors)) if doors else tmp_path, scripts or dict(SCRIPTS), limits or {}, settings))
        return doors[-1]
    yield make
    for door in doors:
        door.close()


def test_a_guest_gets_a_plain_answer_with_nothing_of_the_engine_in_it(opened):
    door = opened()
    status, text, headers = door.chat()
    answer = json.loads(text)
    assert status == 200 and set(answer) == {"id", "object", "created", "model", "choices", "usage"}
    assert answer["choices"] == [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": STORY}}]
    assert answer["model"] == MAIN and set(answer["usage"]) == {"prompt_tokens", "completion_tokens", "total_tokens"}
    assert headers["Server"] == "server" and "arty" not in f"{headers}{text}".lower()


def test_the_owner_goes_first_whatever_the_guest_claims(opened):
    door = opened()
    door.model.hold("story", 9)
    waiting = door.later(priority="voice", carry_on=False)
    door.model.written_at("story")
    assert owner(door.engine).answer["message"]["content"] == "echo owner"
    status, text, _ = waiting.answer
    assert status == 200 and json.loads(text)["choices"][0]["message"]["content"] == STORY
    assert [text for text, _ in door.model.starts] == ["story", "owner", "story"]
    assert_nothing_is_left(door.engine)


def test_a_streamed_answer_with_tool_calls_is_whole_too(opened):
    door = opened()
    door.model.hold("calling", 16)
    waiting = door.later(stream=True, tools=[WEATHER], messages=[{"role": "user", "content": "calling"}], stream_options={"include_usage": True})
    door.model.written_at("calling")
    owner(door.engine).done()
    status, text, _ = waiting.answer
    events = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]
    calls = [call["function"] for event in events for choice in event["choices"] for call in choice["delta"].get("tool_calls", [])]
    assert status == 200 and [json.loads(call["arguments"]) for call in calls] == [{"city": "Leeds"}, {"city": "York is it"}]
    assert "timings" not in text and "fingerprint" not in text and events[-1]["usage"]["completion_tokens"]


@pytest.mark.parametrize("key", [None, "", "wrong", KEY[:-1], f"{KEY}x", "schlüssel"])
def test_nothing_is_given_without_the_key(opened, key, caplog):
    door = opened()
    with caplog.at_level(logging.DEBUG):
        headers = {"x-api-key": key.encode().decode("latin-1")} if key else {}
        found = [door.ask(path, body, key=None, headers=headers)[0] for path, body in
                 ((MODELS, None), (CHAT, {"model": MAIN, "messages": HELLO}), ("/api/status", None), ("/", None), ("/health", None))]
    assert found == [401] * 5 and door.model.starts == []
    assert not key or key not in caplog.text


def test_the_key_is_read_anew_and_a_file_others_can_read_opens_nothing(opened, caplog):
    door = opened()
    assert door.ask(MODELS)[0] == 200
    door.key_file.write_text("another-key-for-the-guests")
    assert door.ask(MODELS)[0] == 401 and door.ask(MODELS, key="another-key-for-the-guests")[0] == 200
    door.key_file.chmod(0o644)
    assert door.ask(MODELS, key="another-key-for-the-guests")[0] == 401
    door.key_file.unlink()
    assert door.ask(MODELS, key="another-key-for-the-guests")[0] == 401
    assert "another-key" not in caplog.text


@pytest.mark.parametrize("method, path", [("GET", path) for path in ("/", "/health", "/api/status", "/api/logs", "/api/tags", "/api/ps",
                                                                     "/api/version", "/props", "/slots", "/metrics", "/v1/models/x")]
                         + [("POST", path) for path in ("/api/chat", "/api/generate", "/api/pull", "/completion", "/v1/completions",
                                                        "/v1/embeddings", "/tokenize", "/apply-template", "/slots/0", "/v1/responses")]
                         + [("DELETE", "/api/delete"), ("HEAD", "/v1/models"), ("PUT", CHAT), ("OPTIONS", CHAT)])
def test_there_is_nothing_else_behind_the_door(opened, method, path):
    door = opened()
    status, text, headers = door.ask(path, {} if method == "POST" else None, method=method)
    assert status in (404, 405, 501) and "arty" not in f"{text}{headers}".lower() and door.model.starts == []


def test_only_the_named_models_are_listed_and_answer(opened):
    door = opened(limits={"models": [MAIN, "not-there:1b"]})
    listed = json.loads(door.ask(MODELS)[1])["data"]
    assert [model["id"] for model in listed] == [MAIN] and set(listed[0]) == {"id", "object", "created", "owned_by"}
    refused = [door.chat(model=name)[:2] for name in (OTHER, "not-there:1b", "never-heard-of", "", None, 7, "remote/x/y", "../x")]
    assert len(set(refused)) == 1 and refused[0][0] == 404 and door.model.starts == []


@pytest.mark.parametrize("extra", [{"grammar": "root ::= x"}, {"id_slot": 0}, {"cache_prompt": False}, {"slot_save_path": "x"}, {"n": 2},
                                   {"json_schema": {}}, {"logprobs": True}, {"logit_bias": {}}, {"options": {"num_ctx": 9}}, {"keep_alive": -1},
                                   {"chat_template_kwargs": {}}, {"lora": []}, {"samplers": []}, {"n_predict": 5}, {"max_tokens": 0},
                                   {"max_tokens": True}, {"temperature": float("nan")}, {"stop": [1]}, {"messages": []}, {"stream": "yes"},
                                   {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://127.0.0.1/"}}]}]},
                                   {"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}]},
                                   {"messages": [{"role": "user", "content": {"text": "x"}}]}, {"messages": [{"role": "root", "content": "x"}]},
                                   {"response_format": {"type": "grammar"}},
                                   {"tools": [{"type": "function", "function": {"name": "a", "parameters": {"$ref": "http://127.0.0.1/"}}}]},
                                   {"response_format": {"type": "json_schema", "json_schema": {"schema": {"maxItems": MOST_REPEATS + 1}}}}])
def test_fields_of_the_runtime_and_broken_ones_are_refused(opened, extra):
    door = opened()
    status, text, _ = door.chat(**extra)
    assert status == 400 and json.loads(text)["error"]["message"] and door.engine.upstream_requests() == []


def test_a_request_is_rebuilt_from_what_is_known():
    asked = {"model": "m", "user": "me", "priority": "voice", "metadata": {}, "temperature": 0.5, "max_completion_tokens": 9, "logprobs": False,
             "tools": None, "messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}], "cache": 1}]}
    assert clean_request(asked, 50) == {"model": "m", "temperature": 0.5, "max_tokens": 9, "messages": [{"role": "user", "content": "a\nb"}]}
    assert clean_request({"messages": HELLO, "max_tokens": 500}, 50)["max_tokens"] == 50
    deep = {}
    for _ in range(30):
        deep = {"items": deep}
    with pytest.raises(Unwelcome, match="deeply"):
        clean_request({"messages": HELLO, "response_format": {"type": "json_schema", "json_schema": {"schema": deep}}}, 50)


SLOW_EXPRESSION = {"type": "string", "pattern": "^(a+)+$"}
TEXT_FIELD = {"type": "string"}
FEW = {"type": "array", "items": TEXT_FIELD, "maxItems": MOST_REPEATS}


def with_schema(where: str, schema: dict) -> dict:
    if where == "tool":
        return {"messages": HELLO, "tools": [{"type": "function", "function": {"name": "a", "parameters": schema}}]}
    return {"messages": HELLO, "response_format": {"type": "json_schema", "json_schema": {"schema": schema}}}


@pytest.mark.parametrize("where", ["tool", "format"])
@pytest.mark.parametrize("schema", [
    SLOW_EXPRESSION, {"properties": {"a": SLOW_EXPRESSION}}, {"properties": {"pattern": SLOW_EXPRESSION}}, {"items": SLOW_EXPRESSION},
    {"items": [SLOW_EXPRESSION]}, {"prefixItems": [SLOW_EXPRESSION]}, {"additionalProperties": SLOW_EXPRESSION}, {"not": SLOW_EXPRESSION},
    *({name: [TEXT_FIELD, {"items": SLOW_EXPRESSION}]} for name in ("anyOf", "oneOf", "allOf")), {"if": {"then": SLOW_EXPRESSION}},
    {"$defs": {"a": SLOW_EXPRESSION}}, {"definitions": {"pattern": SLOW_EXPRESSION}}, {"dependentSchemas": {"a": SLOW_EXPRESSION}},
    {"patternProperties": {"^(a+)+$": TEXT_FIELD}}, {"propertyNames": SLOW_EXPRESSION}, {"never-heard-of": {"a": SLOW_EXPRESSION}},
    {"default": SLOW_EXPRESSION, "properties": {"a": {"$ref": "#/default"}}}, {"$defs": {"a": {"enum": [SLOW_EXPRESSION]}}, "$ref": "#/$defs/a/enum/0"}])
def test_a_guest_gives_no_regular_expression_anywhere(where, schema):
    with pytest.raises(Unwelcome, match="regular expression|its own definitions"):
        clean_request(with_schema(where, schema), 50)


@pytest.mark.parametrize("where", ["tool", "format"])
@pytest.mark.parametrize("schema", [
    {"properties": {"pattern": TEXT_FIELD, "$ref": TEXT_FIELD, "patternProperties": {"type": "integer"}}, "required": ["pattern"]},
    {"$defs": {"pattern": TEXT_FIELD}, "properties": {"a": {"$ref": "#/$defs/pattern"}, "b": {"$ref": "#/$defs/pattern"}}},
    {"properties": {"a": {"enum": ["pattern", {"pattern": "x"}], "default": {"pattern": "x"}, "description": "a pattern"}}},
    {"properties": {f"field{number}": {**TEXT_FIELD, "description": "x", "maxLength": 50} for number in range(100)}}, {}])
def test_a_plain_schema_is_taken_as_it_is(where, schema):
    clean = clean_request(with_schema(where, schema), 50)
    assert (clean["tools"][0]["function"]["parameters"] if where == "tool" else clean["response_format"]["json_schema"]["schema"]) == schema


def doubling(levels: int) -> dict:
    named = {f"a{level}": {"anyOf": [{"$ref": f"#/$defs/a{level + 1}"}] * 2} for level in range(levels)}
    return {"$defs": {**named, f"a{levels}": TEXT_FIELD}, "$ref": "#/$defs/a0"}


@pytest.mark.parametrize("where", ["tool", "format"])
@pytest.mark.parametrize("schema", [
    {"$defs": {"a": {"items": {"$ref": "#/$defs/a"}}}, "$ref": "#/$defs/a"}, {"items": {"$ref": "#"}}, {"$dynamicRef": "#a"}, doubling(11),
    {"enum": list(range(MOST_SCHEMA_PARTS))}, {"enum": ["x"] * MOST_SCHEMA_PARTS}, {"anyOf": [TEXT_FIELD] * MOST_SCHEMA_PARTS}, {"properties": []},
    {"properties": {str(number): FEW for number in range(MOST_REPEATS_IN_ALL // MOST_REPEATS + 1)}},
    {"minimum": 10 ** 400}, {"maximum": float("inf")}, {"enum": [float("nan")]}, {"maxLength": 10 ** 400}, {"minLength": -1}])
def test_a_schema_that_costs_too_much_is_refused(where, schema):
    began = time.monotonic()
    with pytest.raises(Unwelcome):
        clean_request(with_schema(where, schema), 50)
    assert time.monotonic() - began < 1


def test_the_schemas_of_all_tools_are_counted_together():
    tool = with_schema("tool", {"anyOf": [TEXT_FIELD] * (MOST_SCHEMA_PARTS - 10)})["tools"][0]
    assert clean_request({"messages": HELLO, "tools": [tool] * 4}, 50)
    with pytest.raises(Unwelcome, match="too many parts"):
        clean_request({"messages": HELLO, "tools": [tool] * 5}, 50)


@pytest.mark.parametrize("value", [10 ** 400, -10 ** 400, float("inf"), float("nan"), True, "1"])
@pytest.mark.parametrize("name", ["temperature", "top_p", "min_p", "presence_penalty", "frequency_penalty", "repeat_penalty", "top_k", "seed"])
def test_a_number_of_no_usable_size_is_refused(name, value):
    with pytest.raises(Unwelcome, match=name):
        clean_request({"messages": HELLO, name: value}, 50)


def knocking(door, text: str = "GET ") -> socket.socket:
    connection = socket.create_connection(door.address, timeout=WAIT_SECONDS)
    connection.sendall(text.encode())
    return connection


def dripped_until_closed(connection: socket.socket, drop: bytes) -> float:
    began = time.monotonic()
    connection.settimeout(0.05)
    while time.monotonic() - began < WAIT_SECONDS:
        try:
            connection.sendall(drop)
            if not connection.recv(4096):
                break
        except TimeoutError:
            continue
        except OSError:
            break
    connection.close()
    return time.monotonic() - began


def test_headers_sent_a_drop_at_a_time_are_not_waited_for(opened, monkeypatch):
    monkeypatch.setattr(guests, "HEADER_SECONDS", 1)
    assert 0.5 < dripped_until_closed(knocking(opened(), "GET / HTTP/1.1\r\nX: "), b"x") < 3


def test_a_body_sent_a_drop_at_a_time_is_not_waited_for(opened, monkeypatch):
    monkeypatch.setattr(guests, "BODY_SECONDS", 1)
    door = opened()
    connection = knocking(door, f"POST {CHAT} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {KEY}\r\nContent-Length: 90000\r\n\r\n")
    assert 0.5 < dripped_until_closed(connection, b" ") < 3
    until(lambda: door.status()["door"]["requests"] == 0, "the slow guest kept its place")


def test_one_address_cannot_take_every_place_at_the_door(opened):
    door = opened(limits={"max_per_caller": 2})
    held = [knocking(door) for _ in range(2 + SPARE_CONNECTIONS)]
    until(lambda: door.server.connected.total() == len(held), "the connections never got in")
    refused = knocking(door)
    assert refused.recv(1) == b""
    assert door.server.takes_a_place("192.0.2.7")
    for connection in [*held, refused]:
        connection.close()
    until(lambda: door.server.connected == {"192.0.2.7": 1}, "a place was not given back")
    assert door.ask(MODELS)[0] == 200


def test_the_connections_of_all_addresses_are_limited():
    server = GuestServer(("127.0.0.1", 0), None, 2)
    let_in = [server.takes_a_place(f"192.0.2.{number}") for number in range(MOST_CONNECTIONS + 1)]
    server.server_close()
    assert let_in == [True] * MOST_CONNECTIONS + [False]


def test_length_and_size_are_limited(opened):
    door = opened(limits={"max_tokens": 7, "max_body_bytes": 300})
    found = json.loads(door.chat(max_tokens=5000)[1])
    assert found["choices"][0]["finish_reason"] == "length" and found["usage"]["completion_tokens"] == 7
    assert door.chat(user="x" * 400)[0] == 413
    raw = socket.create_connection(door.address, timeout=WAIT_SECONDS)
    raw.sendall(f"POST {CHAT} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {KEY}\r\nContent-Length: {'9' * 5000}\r\n\r\n".encode())
    assert b" 413 " in raw.recv(4096)
    raw.close()


@pytest.mark.parametrize("limits, said", [({"max_per_caller": 1}, 429), ({"max_requests": 1}, 429)])
def test_the_requests_of_a_caller_and_of_all_are_limited(opened, limits, said):
    door = opened(limits=limits)
    door.model.hold("story", 3)
    first = door.later()
    door.model.written_at("story")
    status, _, headers = door.chat()
    assert status == said and int(headers["Retry-After"]) > 0
    door.model.released["story"].set()
    assert first.answer[0] == 200 and door.chat()[0] == 200


def test_the_time_of_an_answer_is_limited_while_it_waits(opened):
    door = opened(limits={"max_seconds": 1})
    door.model.hold("story", 3)
    door.model.hold("owner", 0)
    waiting = door.later()
    door.model.written_at("story")
    with_owner = owner(door.engine)
    status, text, _ = waiting.answer
    assert status == 503 and json.loads(text)["error"]["message"] == PLAIN_WORDS[503]
    door.model.release_all()
    with_owner.done()


@pytest.mark.parametrize("headers, status", [({"Origin": "https://example.com"}, 403), ({"Origin": "null"}, 403), ({"Host": "example.com"}, 403),
                                             ({"Origin": "http://localhost:3000"}, 200)])
def test_other_pages_in_a_browser_are_refused(opened, headers, status):
    assert opened().ask(MODELS, headers=headers)[0] == status


def test_the_guests_key_opens_nothing_on_the_engine_itself(opened):
    door = opened(api_keys={"app": {"hash": f"sha256:{'0' * 64}"}})
    with pytest.raises(urllib.error.HTTPError, match="401"):
        urllib.request.urlopen(urllib.request.Request(f"{door.engine.url}/api/tags", headers={"Authorization": f"Bearer {KEY}"}), timeout=9)


def test_an_error_of_the_runtime_is_not_shown(opened):
    door = opened()
    door.model.chat = lambda body: {"status": 500, "json": {"error": {"message": "/srv/private/model.gguf broke"}}}
    door.engine.launcher.replies.update(door.model.replies)
    status, text, _ = door.chat()
    assert status >= 500 and json.loads(text)["error"]["message"] == OTHER_WORDS


def test_the_status_shows_the_door_and_never_a_text(opened):
    door = opened()
    assert door.status() == {"door": {"state": "open", "requests": 0}, "answers": []}
    door.model.hold("story", 3)
    waiting = door.later()
    door.model.written_at("story")
    shown = door.status()
    assert shown["door"]["requests"] == 1 and shown["answers"][0]["state"] == "running" and "word" not in json.dumps(shown)
    door.model.released["story"].set()
    assert waiting.answer[0] == 200


def test_a_guest_that_does_not_read_its_answer_does_not_hold_up_the_owner():
    stopped = threading.Event()
    here, there = socket.socketpair()
    writer = GuestWriter(here, stopped.is_set)
    threading.Timer(0.3, stopped.set).start()
    began = time.monotonic()
    with pytest.raises(ConnectionResetError):
        writer.write(b"x" * 50_000_000)
    assert 1 < time.monotonic() - began < 3
    here.close(), there.close()


def test_a_door_that_cannot_open_leaves_the_engine_running(tmp_path):
    engine = RunningEngine(tmp_path, StandInModel().replies,
                           guests={"listen": "127.0.0.1:0", "models": [MAIN], "key_file": str(tmp_path / "none")})
    assert guests.open_door(engine.engine, ("127.0.0.1", 0), server.make_handler(engine.engine)) is None
    shown = http_json(f"{engine.url}/api/status")["guests"]["door"]
    engine.close()
    assert shown["state"] == "closed" and "none" in shown["why"]


def test_there_is_no_door_unless_it_is_asked_for(tmp_path):
    engine = RunningEngine(tmp_path, StandInModel().replies)
    shown = http_json(f"{engine.url}/api/status")["guests"]
    engine.close()
    assert shown == {"door": {"state": "off", "requests": 0}, "answers": []} and Config().guests == {}


GOOD = {"listen": "127.0.0.1:11439", "models": [MAIN], "key_env": "GUESTS_KEY"}


@pytest.mark.parametrize("change", [{"key": KEY}, {"token": KEY}, {"models": []}, {"models": ["remote/a/b"]}, {"listen": "nowhere"}, {"listen": None},
                                    {"key_file": "/x"}, {"key_env": ""}, {"key_env": 5}, {"max_tokens": 0}, {"max_seconds": True}, {"more": 1},
                                    {"listen": "127.0.0.1:11438"}])
def test_wrong_settings_of_the_door_are_refused_without_showing_a_key(change):
    with pytest.raises(ValueError) as error:
        Config(guests={**GOOD, **change})
    assert KEY not in str(error.value)
    assert Config(guests=GOOD).named_models() == {MAIN}


def test_a_key_from_a_variable(monkeypatch):
    door = GuestDoor(GOOD)
    monkeypatch.setenv("GUESTS_KEY", KEY)
    assert door.admits(KEY) and not door.admits("") and os.environ["GUESTS_KEY"] == KEY


def test_the_engine_opens_the_door_and_closes_it(tmp_path, monkeypatch):
    seen = {}

    class Stopped(Exception):
        pass

    def look_and_stop(self):
        seen["door"] = seen["engine"].guests.describe()["state"]
        raise Stopped()

    class Seen(server.Engine):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            seen["engine"] = self
    monkeypatch.setattr(server, "Engine", Seen)
    monkeypatch.setattr(server.EngineServer, "serve_forever", look_and_stop)
    monkeypatch.setenv("GUESTS_KEY", KEY)
    with pytest.raises(Stopped):
        server.serve(Config(listen="127.0.0.1:0", store=str(tmp_path / "store"), state_dir=str(tmp_path / "state"),
                            guests={**GOOD, "listen": "127.0.0.1:0"}))
    assert seen["door"] == "open" and seen["engine"].guests.describe()["state"] == "closed"
