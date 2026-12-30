import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from arty_engine import callers, cli, compat, keys, server
from arty_engine import runner as runner_module
from arty_engine.config import Config
from arty_engine.keys import KeyLimitReached, KeyRing, hash_of, parse_api_keys
from arty_engine.scrub import hide_secrets
from engine_harness import RunningEngine

CHAT, EMBEDDER = "qwen3:14b", "nomic-embed-text:latest"
PLAIN, LIMITED, MANAGER = "made-up-plain-key", "made-up-limited-key", "made-up-manager-key"
OWNER_KEY, WRONG = "made-up-owner-key", "made-up-wrong-key"
KEYS = {"plain": {"hash": hash_of(PLAIN)}, "limited": {"hash": hash_of(LIMITED), "models": ["nomic-embed-text"]},
        "manager": {"hash": hash_of(MANAGER), "manage": True}}
REPLIES = {"/v1/chat/completions": {"json": {"choices": [{"finish_reason": "stop", "message": {"content": "hi"}}]}},
           "/v1/embeddings": {"json": {"data": [{"index": 0, "embedding": [0.5]}], "usage": {}}}, "/props": {"json": {"a": 1}}}
MESSAGES = [{"role": "user", "content": "hi"}]
CHAT_ROUTES = [("/api/chat", {"messages": MESSAGES, "stream": False}), ("/api/generate", {"prompt": "hi", "stream": False}),
               ("/api/generate", {}), ("/api/show", {}), ("/api/embed", {"input": "hi"}), ("/api/embeddings", {"prompt": "hi"}),
               ("/v1/chat/completions", {"messages": MESSAGES}), ("/v1/completions", {"prompt": "hi"}),
               ("/v1/embeddings", {"input": "hi"}), ("/v1/rerank", {}), ("/v1/messages", {}), ("/v1/responses", {}),
               ("/v1/messages/count_tokens", {}), ("/completion", {"prompt": "hi"}), ("/tokenize", {}), ("/detokenize", {}),
               ("/apply-template", {}), ("/infill", {}), ("/slots/0?action=erase", {}), ("/lora-adapters", {"adapters": []})]


@pytest.fixture
def running(tmp_path):
    engine = RunningEngine(tmp_path, REPLIES, api_keys=KEYS, default_keep_alive="-1")
    yield engine
    engine.close()


def ask(running, path, key="", body=None, method=None, headers=None) -> tuple[int, dict]:
    sent = headers if headers is not None else ({"Authorization": f"Bearer {key}"} if key else {})
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(f"{running.url}{path}", data=data, method=method, headers=sent)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, parsed(response.read())
    except urllib.error.HTTPError as error:
        return error.code, parsed(error.read())


def parsed(raw: bytes):
    try:
        return json.loads(raw) if raw else {}
    except ValueError:
        return raw.decode()


def test_without_keys_in_the_config_nothing_asks_for_one(tmp_path):
    engine = RunningEngine(tmp_path, REPLIES)
    try:
        assert ask(engine, "/api/tags")[0] == 200
        assert ask(engine, "/api/tags", "any-key-at-all")[0] == 200
    finally:
        engine.close()


@pytest.mark.parametrize("path,method,body", [("/api/tags", "GET", None), ("/v1/models", "GET", None), ("/api/status", "GET", None),
                                              ("/api/chat", "POST", {"model": CHAT}), ("/api/delete", "DELETE", {"model": CHAT}),
                                              ("/no/such/route", "GET", None), ("/api/blobs/sha256:00", "HEAD", None)])
def test_a_request_without_a_valid_key_is_refused(running, path, method, body):
    assert ask(running, path, "", body, method)[0] == 401
    assert ask(running, path, "made-up-wrong-key", body, method)[0] == 401
    assert running.launcher.launched == []


def test_only_the_liveness_routes_stay_open(running):
    assert ask(running, "/")[0] == 200 and ask(running, "/", method="HEAD")[0] == 200
    assert ask(running, "/health") == (200, {"status": "ok"})


@pytest.mark.parametrize("headers", [{"Authorization": f"Bearer {PLAIN}"}, {"authorization": f"bearer  {PLAIN}"}, {"X-Api-Key": PLAIN},
                                     {"Authorization": "Basic bWFkZTp1cA==", "x-api-key": PLAIN}])
def test_a_key_is_taken_from_either_header(running, headers):
    assert ask(running, "/api/tags", headers=headers)[0] == 200


@pytest.mark.parametrize("headers", [{"Authorization": PLAIN}, {"Authorization": f"Basic {PLAIN}"}, {"Authorization": "Bearer "},
                                     {"Authorization": f"Bearer {hash_of(PLAIN)}"}, {"x-api-key": "\u00e9"}])
def test_anything_else_is_not_a_key(running, headers):
    assert ask(running, "/api/tags", headers=headers)[0] == 401


def test_a_v1_refusal_has_the_openai_shape_and_never_repeats_the_key(running, caplog):
    status, body = ask(running, "/v1/models", "made-up-wrong-key")
    assert status == 401 and body["error"]["type"] == "authentication_error"
    assert "made-up-wrong-key" not in json.dumps(body) + caplog.text


def test_a_chat_with_a_key_reaches_the_runtime_with_the_runtime_s_own_key(running):
    status, body = ask(running, "/api/chat", PLAIN, {"model": CHAT, "messages": MESSAGES, "stream": False})
    assert status == 200 and body["message"]["content"] == "hi"
    process = running.launcher.launched[0]
    assert process.api_key and process.api_key != PLAIN and process.server.refused == []


@pytest.mark.parametrize("path,body", CHAT_ROUTES)
def test_a_key_with_a_model_list_gets_no_other_model_on_any_route(running, path, body):
    status, answer = ask(running, path, LIMITED, {"model": CHAT, **body})
    assert status == 403 and "the key limited may not use qwen3:14b" in json.dumps(answer)
    assert running.launcher.launched == []


def test_a_key_with_a_model_list_gets_its_model_and_no_unnamed_other_one(running):
    assert ask(running, "/api/embed", LIMITED, {"model": EMBEDDER, "input": "hi"})[0] == 200
    assert ask(running, f"/v1/models/{CHAT}", LIMITED)[0] == 403
    assert ask(running, "/props", LIMITED)[0] == 200
    running.engine.pool.unload(EMBEDDER)
    ask(running, "/api/generate", PLAIN, {"model": CHAT})
    assert ask(running, "/props", LIMITED)[0] == 403


def test_a_model_list_follows_an_old_name(tmp_path):
    allowed = {"limited": {"hash": hash_of(LIMITED), "models": ["old-embedder"]}}
    engine = RunningEngine(tmp_path, REPLIES, api_keys=allowed, model_aliases={"old-embedder": EMBEDDER})
    try:
        assert ask(engine, "/api/show", LIMITED, {"model": EMBEDDER})[0] == 200
        assert ask(engine, "/api/show", LIMITED, {"model": CHAT})[0] == 403
        assert engine.engine.settings_naming("old-embedder:latest") == ["api_keys.limited.models: old-embedder"]
        assert "old-embedder:latest" in engine.config.named_models()
    finally:
        engine.close()


@pytest.mark.parametrize("path,method", [("/api/delete", "DELETE"), ("/api/delete/", "DELETE"), ("/api/pull", "POST"), ("/api/create", "POST"),
                                         ("/api/copy", "POST"), ("/api/rename", "POST"), ("/api/load-test", "POST"),
                                         ("/api/guess-test", "POST"), ("/api/tune", "POST"), ("/api/blobs/sha256:00", "POST"), ("/api/logs", "GET"),
                                         ("/api/extra-runtimes", "GET"), ("/api/extra-runtimes", "POST"),
                                         ("/api/model-cards", "GET"), ("/api/model-cards", "POST")])
def test_only_a_managing_key_changes_the_store_or_reads_logs(running, path, method):
    body = {} if method != "GET" else None
    status, answer = ask(running, path, PLAIN, body, method)
    assert status == 403 and "needs a key with manage" in answer["error"]
    assert "needs a key with manage" not in json.dumps(ask(running, path, MANAGER, body, method)[1])


def test_a_managing_key_reads_the_logs_from_another_machine(running, monkeypatch):
    monkeypatch.setattr(server, "is_this_machine", lambda address: False)
    assert ask(running, "/api/logs", MANAGER)[0] == 200


def test_a_web_page_is_still_refused_with_a_key(running):
    headers = {"Authorization": f"Bearer {PLAIN}", "Origin": "http://attacker.example"}
    assert ask(running, "/api/tags", headers=headers)[0] == 403


def test_the_limits_of_one_key_do_not_touch_another(tmp_path):
    limited = {"limited": {"hash": hash_of(LIMITED), "requests_per_minute": 2}, "plain": {"hash": hash_of(PLAIN)}}
    engine = RunningEngine(tmp_path, REPLIES, api_keys=limited)
    try:
        assert [ask(engine, "/api/version", LIMITED)[0] for _ in range(3)] == [200, 200, 429]
        assert [ask(engine, "/api/version", PLAIN)[0] for _ in range(3)] == [200, 200, 200]
    finally:
        engine.close()


def test_a_key_at_its_running_limit_waits_for_its_own_request(tmp_path):
    started, may_finish = threading.Event(), threading.Event()

    def slow(body):
        started.set()
        may_finish.wait(20)
        return REPLIES["/v1/chat/completions"]
    engine = RunningEngine(tmp_path, {"/v1/chat/completions": slow},
                           api_keys={"limited": {"hash": hash_of(LIMITED), "max_concurrent": 1}})
    chat = {"model": CHAT, "messages": MESSAGES, "stream": False}
    try:
        asking = threading.Thread(target=ask, args=(engine, "/api/chat", LIMITED, chat))
        asking.start()
        assert started.wait(20)
        assert ask(engine, "/api/version", LIMITED)[0] == 429
        may_finish.set()
        asking.join(20)
        engine.engine.open_answers.wait_until_sent(20)
        assert ask(engine, "/api/chat", LIMITED, chat)[0] == 200
    finally:
        may_finish.set()
        engine.close()


def test_the_minute_moves_along_and_a_failed_request_gives_its_place_back():
    clock = [0.0]
    ring = KeyRing(parse_api_keys({"a": {"hash": hash_of("x"), "requests_per_minute": 1, "max_concurrent": 1}}), lambda: clock[0])
    key = ring.find("x")
    with pytest.raises(RuntimeError):
        with ring.in_use(key):
            raise RuntimeError("broken on purpose")
    clock[0] = 59.0
    with pytest.raises(KeyLimitReached, match="try again in 2 s"):
        with ring.in_use(key):
            pass
    clock[0] = 60.0
    with ring.in_use(key):
        with pytest.raises(KeyLimitReached, match="1 request.s. running"):
            with ring.in_use(key):
                pass


def test_every_hash_is_compared_the_constant_time_way(monkeypatch):
    compared = []
    monkeypatch.setattr(keys.hmac, "compare_digest", lambda left, right: compared.append(left) or left == right)
    ring = KeyRing(parse_api_keys(KEYS))
    assert ring.find(PLAIN).name == "plain" and len(compared) == len(KEYS)


@pytest.mark.parametrize("entry,problem", [
    ({"a": "text"}, "must be an object"), ({"": {"hash": hash_of("x")}}, "needs a name"), ({"a": {}}, "hash"),
    ({"a": {"hash": "abc"}}, "hash"), ({"a": {"hash": hash_of("x"), "key": "made-up-secret"}}, "only takes its hash"),
    ({"a": {"hash": hash_of("x"), "rate": 5}}, "unknown settings rate"),
    ({"a": {"hash": hash_of("x"), "max_concurrent": 0}}, "max_concurrent"),
    ({"a": {"hash": hash_of("x"), "requests_per_minute": True}}, "requests_per_minute"),
    ({"a": {"hash": hash_of("x"), "models": []}}, "would allow no model"),
    ({"a": {"hash": hash_of("x"), "models": "qwen3"}}, "models"),
    ({"a": {"hash": hash_of("x"), "manage": "yes"}}, "manage"),
    ({"a": {"hash": hash_of("x"), "manage": True, "models": ["qwen3"]}}, "can't have models"),
    ({"a": {"hash": hash_of("x")}, "b": {"hash": hash_of("x")}}, "same hash"), (["a"], "must be an object"),
])
def test_a_broken_entry_stops_the_engine_without_showing_a_key(entry, problem):
    with pytest.raises(ValueError, match=problem) as raised:
        Config(api_keys=entry)
    assert "made-up-secret" not in str(raised.value)


def test_the_key_command_makes_a_key_whose_entry_lets_it_in(capsys):
    assert cli.run(["key", "laptop"]) == 0
    shown, entry = capsys.readouterr().out.splitlines()
    key = shown.rsplit(" ", 1)[1]
    ring = KeyRing(Config(api_keys=json.loads(entry[entry.index("{"):])).keys)
    assert ring.find(key).name == "laptop" and key not in entry
    assert hide_secrets(f"started with {key}") == "started with (hidden)"


def test_the_commands_that_ask_the_engine_send_the_key_of_the_environment(running, monkeypatch, capsys):
    monkeypatch.delenv(keys.KEY_VARIABLE, raising=False)
    rename = ["rename", EMBEDDER, "--label", "Embedder", "--engine", running.url]
    assert cli.run(rename) == 1 and "API key is needed" in capsys.readouterr().err
    monkeypatch.setenv(keys.KEY_VARIABLE, MANAGER)
    assert cli.run(rename) == 1 and "API key is needed" not in capsys.readouterr().err


def test_the_formats_command_sends_the_key_too(running, monkeypatch, capsys):
    monkeypatch.setattr(server.advisor, "advise", lambda engine, request: {"asked": request["model"]})
    monkeypatch.setenv(keys.KEY_VARIABLE, PLAIN)
    assert cli.run(["formats", CHAT, "--json", "--engine", running.url]) == 0
    assert json.loads(capsys.readouterr().out) == {"asked": CHAT}


@pytest.mark.parametrize("command", [["tune", CHAT], ["guess-test", CHAT], ["gpu-layout"], ["model-cards"],
                                     ["model-cards", "set", CHAT, "auto"], ["extras", "normal", CHAT]])
def test_the_commands_that_measure_or_place_a_model_send_the_key_too(running, monkeypatch, capsys, command):
    monkeypatch.setenv(keys.KEY_VARIABLE, "made-up-wrong-key")
    command = [command[0], "--engine", running.url, *command[1:]]
    assert cli.run(command) == 1 and "API key is needed" in capsys.readouterr().err
    monkeypatch.setenv(keys.KEY_VARIABLE, MANAGER)
    cli.run(command)
    assert "API key is needed" not in capsys.readouterr().err


def test_every_method_counts_towards_the_requests_a_minute(tmp_path):
    counted = {name: {"hash": hash_of(name), "requests_per_minute": 1} for name in ("GET", "HEAD", "POST", "DELETE")}
    engine = RunningEngine(tmp_path, REPLIES, api_keys=counted)
    try:
        for method in counted:
            assert ask(engine, "/no/such/route", method, method=method)[0] != 429
            assert [ask(engine, "/api/version", method, method=again)[0] for again in counted] == [429] * len(counted)
    finally:
        engine.close()


def test_asking_whether_a_blob_is_there_needs_a_managing_key(running):
    path = f"/api/blobs/sha256:{'0' * 64}"
    assert ask(running, path, PLAIN, method="HEAD")[0] == 403 and ask(running, path, MANAGER, method="HEAD")[0] == 404


@pytest.mark.parametrize("path,body", [("/api/generate", {}), ("/api/generate", {"prompt": ""}), ("/api/chat", {}), ("/api/chat", {"messages": []})])
@pytest.mark.parametrize("keep_alive", [0, "0s"])
def test_only_a_managing_key_cuts_the_answer_of_another_key_short(tmp_path, path, body, keep_alive):
    started, may_finish, answers = threading.Event(), threading.Event(), []

    def slow(body):
        started.set()
        may_finish.wait(20)
        return REPLIES["/v1/chat/completions"]
    engine = RunningEngine(tmp_path, {"/v1/chat/completions": slow}, api_keys=KEYS, default_keep_alive="-1", drain_seconds=600)
    chat = {"model": CHAT, "messages": MESSAGES, "stream": False}
    unload = {"model": CHAT, "keep_alive": keep_alive, **body}
    asking = threading.Thread(target=lambda: answers.append(ask(engine, "/api/chat", MANAGER, chat)))
    try:
        asking.start()
        assert started.wait(20)
        runner = engine.engine.pool.loaded()[0]
        status, answer = ask(engine, path, PLAIN, unload)
        assert status == 403 and "may not unload qwen3:14b; that needs a key with manage" in answer["error"]
        assert not runner.unload_requested and runner.cancel_at is None
        assert ask(engine, path, MANAGER, unload)[0] == 200 and runner.cancel_at is not None
        may_finish.set()
        asking.join(20)
        assert answers[0][0] == 200
    finally:
        may_finish.set()
        engine.close()


def test_a_key_without_manage_still_says_how_long_its_own_answer_keeps_the_model(running):
    chat = {"model": CHAT, "messages": MESSAGES, "stream": False, "keep_alive": 0}
    assert ask(running, "/api/chat", PLAIN, chat)[0] == 200 and ask(running, "/api/generate", PLAIN, {"model": CHAT})[0] == 200


def test_only_a_managing_key_writes_slot_files_or_changes_a_slot(tmp_path):
    actions = {f"/slots/0?action={action}": {"json": {"id_slot": 0}} for action in ("save", "restore", "erase")}
    engine = RunningEngine(tmp_path, actions, api_keys=KEYS, default_keep_alive="-1")
    wanted = {"model": CHAT, "filename": "mine.bin"}
    try:
        for path in actions:
            status, answer = ask(engine, path, PLAIN, wanted)
            assert status == 403 and "may not change the slots of qwen3:14b; that needs a key with manage" in json.dumps(answer)
        assert engine.launcher.launched == []
        for path in actions:
            assert ask(engine, path, MANAGER, wanted) == (200, {"id_slot": 0})
    finally:
        engine.close()


def test_only_a_managing_key_changes_the_adapters_everybody_shares(tmp_path):
    scales = {"json": [{"id": 0, "scale": 0.5}]}
    engine = RunningEngine(tmp_path, {"/lora-adapters": scales}, api_keys=KEYS, default_keep_alive="-1")
    wanted = {"model": CHAT, "adapters": scales["json"]}
    try:
        status, answer = ask(engine, "/lora-adapters", PLAIN, wanted)
        assert status == 403 and "may not change the adapters of qwen3:14b; that needs a key with manage" in json.dumps(answer)
        assert engine.launcher.launched == []
        assert ask(engine, "/lora-adapters", MANAGER, wanted) == (200, scales["json"])
        assert ask(engine, f"/lora-adapters?model={CHAT}", PLAIN) == (200, scales["json"])
    finally:
        engine.close()


@pytest.fixture
def owned(tmp_path, monkeypatch):
    monkeypatch.setattr(callers, "OTHERS_CAN_READ", 0)
    (tmp_path / "owner.key").write_text(f"{OWNER_KEY}\n")
    engine = RunningEngine(tmp_path, REPLIES, api_keys=KEYS, default_keep_alive="-1", owner_key_file=str(tmp_path / "owner.key"))
    engine.kinds = []
    enter = engine.engine.turns.enter
    engine.engine.turns.enter = lambda turn, lane: (engine.kinds.append(turn.kind), enter(turn, lane))
    yield engine
    engine.close()


def bearer(key: str) -> dict:
    return {"Authorization": f"Bearer {key}"}


@pytest.mark.parametrize("headers", [bearer(OWNER_KEY), {"x-api-key": OWNER_KEY}, {**bearer(OWNER_KEY), "x-api-key": PLAIN},
                                     {"Authorization": "Basic bWFkZTp1cA==", "x-api-key": OWNER_KEY}])
def test_the_owner_s_key_opens_every_route_and_claims_voice_in_either_header(owned, headers):
    assert ask(owned, "/api/tags", headers=headers)[0] == 200 and ask(owned, "/api/logs", headers=headers)[0] == 200
    assert ask(owned, f"/api/blobs/sha256:{'0' * 64}", method="HEAD", headers=headers)[0] == 404
    assert ask(owned, "/api/delete", body={}, method="DELETE", headers=headers)[0] == 400
    chat = {"model": CHAT, "messages": MESSAGES, "stream": False, "priority": "voice"}
    assert ask(owned, "/api/chat", body=chat, headers=headers)[0] == 200
    assert ask(owned, "/v1/chat/completions", body=chat, headers=headers)[0] == 200 and owned.kinds == ["voice", "voice"]


def test_of_two_keys_the_one_in_authorization_decides(owned):
    chat = {"model": CHAT, "messages": MESSAGES, "stream": False, "priority": "voice"}
    both = {**bearer(PLAIN), "x-api-key": OWNER_KEY}
    assert ask(owned, "/api/chat", body=chat, headers=both)[0] == 200 and owned.kinds == ["background"]
    assert ask(owned, "/api/logs", headers=both)[0] == 403
    assert ask(owned, "/api/tags", headers={**bearer(PLAIN), "x-api-key": WRONG})[0] == 200


@pytest.mark.parametrize("right", [OWNER_KEY, PLAIN])
def test_a_wrong_key_in_authorization_is_not_made_good_by_a_right_one_beside_it(owned, right):
    assert ask(owned, "/api/tags", headers={**bearer(WRONG), "x-api-key": right})[0] == 401


@pytest.mark.parametrize("text", ["", "\n", None])
def test_an_owner_key_file_without_a_key_lets_nobody_in(owned, tmp_path, text):
    (tmp_path / "owner.key").unlink() if text is None else (tmp_path / "owner.key").write_text(text)
    for headers in (bearer(OWNER_KEY), bearer(""), {"x-api-key": ""}, {}):
        assert ask(owned, "/api/tags", headers=headers)[0] == 401
    assert ask(owned, "/api/tags", PLAIN)[0] == 200


def test_a_key_named_like_the_owner_keeps_its_own_limits(tmp_path, monkeypatch):
    monkeypatch.setattr(callers, "OTHERS_CAN_READ", 0)
    (tmp_path / "owner.key").write_text(OWNER_KEY)
    limited = {keys.OWNER.name: {"hash": hash_of(LIMITED), "requests_per_minute": 1}}
    engine = RunningEngine(tmp_path, REPLIES, api_keys=limited, owner_key_file=str(tmp_path / "owner.key"))
    try:
        assert [ask(engine, "/api/version", OWNER_KEY)[0] for _ in range(3)] == [200, 200, 200]
        assert [ask(engine, "/api/version", LIMITED)[0] for _ in range(2)] == [200, 429]
        assert ask(engine, "/api/logs", LIMITED)[0] == 403
    finally:
        engine.close()


OTHER = "made-up-other-key"
SHORT_HOLDS = [("/tokenize", {"content": "hi", "keep_alive": 0}), ("/apply-template", {"messages": MESSAGES, "keep_alive": 0}),
               ("/api/chat", {"messages": MESSAGES, "_debug_render_only": True, "keep_alive": 0}),
               ("/api/chat", {"messages": MESSAGES, "stream": False, "keep_alive": 0}), ("/api/generate", {"keep_alive": "1ms"}),
               ("/api/generate", {"prompt": "hi", "raw": True, "stream": False, "keep_alive": 0}),
               ("/tokenize", {"content": "hi", "keep_alive": 0, "options": {"num_ctx": 2048}})]


@pytest.fixture
def shared(tmp_path):
    replies = {**REPLIES, "/tokenize": {"json": {"tokens": [1]}}, "/apply-template": {"json": {"prompt": "hi"}},
               "/completion": {"json": {"content": "hi", "stop": True}}}
    engine = RunningEngine(tmp_path, replies, api_keys={**KEYS, "other": {"hash": hash_of(OTHER)}})
    yield engine
    engine.close()


def seconds_held(engine) -> list[float]:
    engine.engine.open_answers.wait_until_sent(20)
    return [round(runner.expires_at - time.monotonic(), -2) for runner in engine.engine.pool.loaded()]


@pytest.mark.parametrize("holder", [MANAGER, OTHER])
@pytest.mark.parametrize("path,body", SHORT_HOLDS)
def test_a_key_without_manage_never_shortens_the_hold_of_another(shared, path, body, holder):
    ask(shared, "/api/generate", holder, {"model": CHAT, "keep_alive": "1h"})
    assert ask(shared, path, PLAIN, {"model": CHAT, **body})[0] == 200
    assert seconds_held(shared) == [3600]


@pytest.mark.parametrize("path,body", [("/api/embed", {"input": "hi"}), ("/api/embeddings", {"prompt": "hi"})])
def test_an_embedding_of_a_key_without_manage_never_shortens_the_hold_of_another(shared, path, body):
    ask(shared, "/api/embed", OTHER, {"model": EMBEDDER, "input": "hi", "keep_alive": "1h"})
    assert ask(shared, path, PLAIN, {"model": EMBEDDER, **body, "keep_alive": 0})[0] == 200
    assert seconds_held(shared) == [3600]


def test_a_key_shortens_its_own_hold_and_a_managing_key_every_one(shared):
    for held_by, shortened_by in ((PLAIN, PLAIN), (OTHER, MANAGER)):
        ask(shared, "/api/generate", held_by, {"model": CHAT, "keep_alive": "1h"})
        assert seconds_held(shared) == [3600]
        ask(shared, "/tokenize", shortened_by, {"model": CHAT, "content": "hi", "keep_alive": 0})
        assert seconds_held(shared) == []


def test_a_key_without_manage_may_hold_a_model_longer_than_another(shared):
    ask(shared, "/api/generate", MANAGER, {"model": CHAT, "keep_alive": "1h"})
    ask(shared, "/tokenize", PLAIN, {"model": CHAT, "content": "hi", "keep_alive": "2h"})
    assert seconds_held(shared) == [7200]


@pytest.mark.parametrize("done_first", ["other", "plain"])
def test_the_longest_hold_counts_when_two_keys_use_a_model_at_once(shared, done_first):
    pool, model = shared.engine.pool, shared.engine.store.get(CHAT)
    asked = {"other": 3600, "plain": 0}
    for name, keep_alive in asked.items():
        runner, _ = pool.acquire(model, None)
        pool.note_keep_alive(runner, keep_alive, name)
    for name in sorted(asked, key=lambda name: name != done_first):
        pool.release(runner, asked[name])
    assert seconds_held(shared) == [3600]


@pytest.mark.parametrize("later,held", [(0, 300), (3600, 3600)])
def test_a_managing_key_ends_an_earlier_hold_also_when_another_request_starts_after_it(shared, later, held):
    pool, model = shared.engine.pool, shared.engine.store.get(CHAT)
    ask(shared, "/api/generate", OTHER, {"model": CHAT, "keep_alive": -1})
    shared.engine.open_answers.wait_until_sent(20)
    asked = {runner_module.UNRESTRICTED: 300, "plain": later}
    for name, keep_alive in asked.items():
        runner, _ = pool.acquire(model, None)
        pool.note_keep_alive(runner, keep_alive, name)
    for keep_alive in asked.values():
        pool.release(runner, keep_alive)
    assert runner.expires_at is not None and seconds_held(shared) == [held]


def test_an_earlier_hold_is_not_counted_again_from_a_later_request(shared):
    pool, model = shared.engine.pool, shared.engine.store.get(CHAT)
    ends = []
    for name, keep_alive in (("other", 3600), ("plain", 0), ("plain", 0)):
        runner, _ = pool.acquire(model, None)
        pool.note_keep_alive(runner, keep_alive, name)
        time.sleep(0.2)
        pool.release(runner, keep_alive)
        ends.append(runner.expires_at)
    assert ends == [pytest.approx(ends[0], abs=0.01, rel=1e-12)] * 3


def test_a_hold_without_an_end_stays_without_one(shared):
    ask(shared, "/api/generate", OTHER, {"model": CHAT, "keep_alive": -1})
    ask(shared, "/tokenize", PLAIN, {"model": CHAT, "content": "hi", "keep_alive": 0})
    shared.engine.open_answers.wait_until_sent(20)
    assert [runner.expires_at for runner in shared.engine.pool.loaded()] == [None]


def loads_with(context: int):
    return lambda arguments: arguments[arguments.index("-c") + 1] == str(context)


def ask_for_context(engine, key: str, context: int, **settings) -> tuple[int, dict]:
    return ask(engine, "/api/generate", key, {"model": CHAT, "options": {"num_ctx": context}, **settings})


@pytest.mark.parametrize("keep_alive,held", [("1h", [3600]), (-1, None)])
def test_a_held_model_comes_back_when_loading_it_with_another_context_fails(shared, keep_alive, held):
    ask_for_context(shared, OTHER, 4096, keep_alive=keep_alive)
    shared.launcher.fail_when = loads_with(2048)
    status, answer = ask_for_context(shared, PLAIN, 2048, keep_alive="1ms")
    assert status == 500 and "exited with 1 while loading" in answer["error"]
    runners = shared.engine.pool.loaded()
    assert [runner.plan.ctx for runner in runners] == [4096] and runners[0].in_flight == 0
    assert ask(shared, "/tokenize", PLAIN, {"model": CHAT, "content": "hi", "keep_alive": 0})[0] == 200
    shared.engine.open_answers.wait_until_sent(20)
    assert shared.engine.pool.loaded() == runners
    assert seconds_held(shared) == held if held else (runners[0].expires_at, runners[0].expires_wall) == (None, None)


@pytest.mark.parametrize("budget_mb", [1, 100_000])
def test_a_held_model_comes_back_beside_the_others_and_before_waiting_requests(shared, budget_mb):
    ask(shared, "/api/embed", OTHER, {"model": EMBEDDER, "input": "hi", "keep_alive": "1h"})
    ask_for_context(shared, OTHER, 4096, keep_alive="1h")
    pool = shared.engine.pool

    def fail_when(arguments):
        if loads_with(2048)(arguments):
            pool.config.vram_budget_mb = budget_mb
            pool.waiting["another:latest"] = 1
        return loads_with(2048)(arguments)
    shared.launcher.fail_when = fail_when
    assert ask_for_context(shared, PLAIN, 2048)[0] == 500
    assert sorted(runner.name for runner in pool.loaded()) == [EMBEDDER, CHAT] and seconds_held(shared) == [3600, 3600]


def test_a_model_that_does_not_load_again_either_leaves_the_first_error(shared):
    ask_for_context(shared, OTHER, 4096, keep_alive="1h")
    shared.launcher.fail_when = lambda arguments: True
    status, answer = ask_for_context(shared, PLAIN, 2048)
    assert status == 500 and "exited with 1 while loading" in answer["error"] and shared.engine.pool.loaded() == []


def test_a_model_nobody_holds_any_more_does_not_come_back(shared):
    ask_for_context(shared, OTHER, 4096, keep_alive="1h")
    shared.engine.pool.loaded()[0].held_until["other"] = time.monotonic()
    shared.launcher.fail_when = loads_with(2048)
    assert ask_for_context(shared, PLAIN, 2048)[0] == 500 and shared.engine.pool.loaded() == []


@pytest.mark.parametrize("unloaded_at", [2048, 4096])
def test_a_held_model_that_is_unloaded_during_the_failed_load_stays_away(shared, unloaded_at):
    ask_for_context(shared, OTHER, 4096, keep_alive="1h")
    answers = []

    def fail_when(arguments):
        if loads_with(unloaded_at)(arguments):
            answers.append(ask(shared, "/api/generate", MANAGER, {"model": CHAT, "keep_alive": 0})[0])
        return loads_with(2048)(arguments)
    shared.launcher.fail_when = fail_when
    assert ask_for_context(shared, PLAIN, 2048)[0] == 500 and set(answers) == {200}
    assert shared.engine.pool.loaded() == [] and shared.launcher.launched[-1].returncode is not None


def test_a_held_model_comes_back_when_another_one_is_unloaded_during_the_failed_load(shared):
    ask_for_context(shared, OTHER, 4096, keep_alive="1h")

    def fail_when(arguments):
        if loads_with(2048)(arguments):
            shared.engine.pool.unload(EMBEDDER)
        return loads_with(2048)(arguments)
    shared.launcher.fail_when = fail_when
    assert ask_for_context(shared, PLAIN, 2048)[0] == 500
    assert [runner.name for runner in shared.engine.pool.loaded()] == [CHAT] and seconds_held(shared) == [3600]


def test_a_held_model_that_makes_way_for_its_new_files_during_the_failed_load_stays_away(shared):
    ask_for_context(shared, OTHER, 4096, keep_alive="1h")

    def fail_when(arguments):
        shared.engine.pool.unload(CHAT, rest=False)
        return True
    shared.launcher.fail_when = fail_when
    assert ask_for_context(shared, PLAIN, 2048)[0] == 500
    assert shared.engine.pool.loaded() == [] and len(shared.launcher.launched) == 2


def test_a_held_model_unloaded_while_it_still_answers_does_not_come_back(shared):
    ask_for_context(shared, OTHER, 4096, keep_alive="1h")
    pool, shared.launcher.fail_when = shared.engine.pool, loads_with(2048)
    answering = pool.borrow(CHAT)
    asking = threading.Thread(target=ask_for_context, args=(shared, PLAIN, 2048))
    asking.start()
    deadline = time.monotonic() + 20
    while not pool.is_awaited(CHAT) and time.monotonic() < deadline:
        time.sleep(0.01)
    pool.unload(CHAT, rest=False)
    pool.give_back(answering)
    asking.join(20)
    assert pool.loaded() == [] and len(shared.launcher.launched) == 2


def fails_unexpectedly(*contexts: int):
    def fail_when(arguments):
        for context in contexts:
            if loads_with(context)(arguments):
                raise RuntimeError(f"no memory for {context}")
        return False
    return fail_when


def test_a_held_model_comes_back_after_a_failure_nobody_expected(shared):
    ask_for_context(shared, OTHER, 4096, keep_alive="1h")
    shared.launcher.fail_when = fails_unexpectedly(2048)
    status, answer = ask_for_context(shared, PLAIN, 2048)
    assert status == 500 and "no memory for 2048" in answer["error"]
    assert [runner.plan.ctx for runner in shared.engine.pool.loaded()] == [4096] and seconds_held(shared) == [3600]


def test_a_failure_nobody_expected_on_the_way_back_leaves_the_first_error(shared):
    ask_for_context(shared, OTHER, 4096, keep_alive="1h")
    shared.launcher.fail_when = fails_unexpectedly(2048, 4096)
    status, answer = ask_for_context(shared, PLAIN, 2048)
    assert status == 500 and "no memory for 2048" in answer["error"] and shared.engine.pool.loaded() == []


def test_a_held_model_is_not_loaded_again_while_the_engine_stops(shared, caplog):
    ask_for_context(shared, OTHER, 4096, keep_alive="1h")

    def fail_when(arguments):
        shared.engine.pool.closing = True
        return True
    shared.launcher.fail_when = fail_when
    assert ask_for_context(shared, PLAIN, 2048)[0] == 500
    assert "loaded again as it was" not in caplog.text and shared.engine.pool.loaded() == []


@pytest.mark.parametrize("change", [
    lambda pool, runner, old: setattr(pool, "closing", True),
    lambda pool, runner, old: setattr(runner, "abandoned", True),
    lambda pool, runner, old: setattr(old, "unload_requested", True),
    lambda pool, runner, old: old.held_until.update(other=time.monotonic()),
], ids=["the engine stops", "it is called off", "it is unloaded", "the hold ends"])
def test_a_held_model_nobody_wants_once_it_is_back_is_stopped(shared, monkeypatch, change):
    ask_for_context(shared, OTHER, 4096, keep_alive="1h")
    pool, shared.launcher.fail_when = shared.engine.pool, loads_with(2048)
    old = pool.loaded()[0]
    monkeypatch.setattr(pool, "_record_load", lambda runner, swap_seconds: change(pool, runner, old))
    assert ask_for_context(shared, PLAIN, 2048)[0] == 500
    assert pool.runners == {} and len(shared.launcher.launched) == 3
    assert shared.launcher.launched[-1].returncode is not None


def test_a_held_model_that_came_back_is_unloaded_at_the_end_of_its_hold(shared):
    ask_for_context(shared, OTHER, 4096, keep_alive="1h")
    pool, shared.launcher.fail_when = shared.engine.pool, loads_with(2048)
    end = time.monotonic() + 600
    pool.loaded()[0].held_until["other"] = end
    ask_for_context(shared, PLAIN, 2048)
    back = pool.loaded()[0]
    assert back.expires_at == pytest.approx(end, abs=1, rel=1e-12) and back.expires_wall == pytest.approx(time.time() + 600, abs=60, rel=1e-12)
    back.expires_at = time.monotonic()
    pool.reap_once()
    assert pool.loaded() == []


@pytest.mark.parametrize("path,body", [("/completion", {"prompt": "hi"}), ("/infill", {}), ("/v1/completions", {"prompt": "hi"}),
                                       ("/v1/chat/completions", {"messages": MESSAGES}), ("/v1/messages", {}), ("/v1/responses", {})])
def test_only_a_managing_key_chooses_the_slot_that_answers(tmp_path, path, body):
    engine = RunningEngine(tmp_path, {path: REPLIES["/v1/chat/completions"]}, api_keys=KEYS, default_keep_alive="-1")
    wanted = {"model": CHAT, **body}
    try:
        for slot in (0, 1, "0"):
            status, answer = ask(engine, path, PLAIN, {**wanted, "id_slot": slot})
            assert status == 403 and "may not choose a slot of qwen3:14b; that needs a key with manage" in json.dumps(answer)
        assert engine.launcher.launched == []
        for any_slot in (wanted, {**wanted, "id_slot": -1}, {**wanted, "id_slot": None}):
            assert ask(engine, path, PLAIN, any_slot)[0] == 200
        assert ask(engine, path, MANAGER, {**wanted, "id_slot": 0})[0] == 200
        assert engine.upstream_requests()[-1]["body"]["id_slot"] == 0
    finally:
        engine.close()


def test_a_key_without_manage_reads_the_state_of_the_whole_engine(tmp_path):
    slots = {"json": [{"id": 0, "is_processing": False}]}
    engine = RunningEngine(tmp_path, {"/slots": slots}, api_keys=KEYS, default_keep_alive="-1")
    try:
        ask(engine, "/api/generate", MANAGER, {"model": CHAT})
        for path in ("/api/ps", "/api/status", "/metrics"):
            status, answer = ask(engine, path, LIMITED)
            assert status == 200 and (path == "/metrics" or CHAT in json.dumps(answer))
        assert ask(engine, f"/slots?model={CHAT}", PLAIN) == (200, slots["json"])
        assert ask(engine, f"/slots?model={CHAT}", LIMITED)[0] == 403
    finally:
        engine.close()


OTHERS_TEXT = "dear diary"
WHOLE_SLOTS = [{"id": 0, "n_ctx": 4096, "is_processing": True, "prompt": OTHERS_TEXT, "generated": OTHERS_TEXT, "params": {"stop": [OTHERS_TEXT]}},
               {"id": 1, "n_ctx": OTHERS_TEXT, "is_processing": False, "next_token": [{"text": OTHERS_TEXT}]}, OTHERS_TEXT]
WHOLE_PROPS = {"total_slots": 2, "chat_template": "{{ messages }}", "modalities": {"vision": False, "note": OTHERS_TEXT}, "prompt": OTHERS_TEXT,
               "default_generation_settings": {"n_ctx": 4096, "prompt": OTHERS_TEXT}, "bos_token": {"text": OTHERS_TEXT}}
WHOLE_ADAPTERS = [{"id": 0, "scale": 0.5, "path": "/srv/adapters/diary.gguf", "prompt_prefix": OTHERS_TEXT}]


@pytest.mark.parametrize("path,whole,listed", [
    ("/slots", WHOLE_SLOTS, [{"id": 0, "n_ctx": 4096, "is_processing": True}, {"id": 1, "is_processing": False}, {}]),
    ("/slots", {"prompt": OTHERS_TEXT}, []),
    ("/props", WHOLE_PROPS, {"total_slots": 2, "chat_template": "{{ messages }}", "modalities": {"vision": False},
                             "default_generation_settings": {"n_ctx": 4096}}),
    ("/props", [OTHERS_TEXT], {}),
    ("/lora-adapters", WHOLE_ADAPTERS, [{"id": 0, "scale": 0.5}]),
    ("/lora-adapters", {"prompt": OTHERS_TEXT}, []),
])
def test_a_key_without_manage_reads_only_listed_fields_of_the_runtime(tmp_path, path, whole, listed):
    engine = RunningEngine(tmp_path, {path: {"json": whole}}, api_keys=KEYS, default_keep_alive="-1")
    try:
        assert ask(engine, f"{path}?model={CHAT}", PLAIN) == (200, listed)
        assert ask(engine, f"{path}?model={CHAT}", MANAGER) == (200, whole)
    finally:
        engine.close()


def test_a_key_without_manage_reads_only_listed_measurements(tmp_path):
    listed = ["# HELP up:n_decode_total Calls", "# TYPE up:n_decode_total counter", "up:n_decode_total 7", "up:prompt_tokens_seconds 1.5e+03",
              'up:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 3']
    others = ['up:n_tokens_max{prompt="dear diary"} 1', "up:n_busy_slots_per_decode dear diary", "up:dear_diary 1", "# TYPE up:dear_diary gauge",
              "# TYPE up:n_tokens_max dear diary"]
    engine = RunningEngine(tmp_path, {"/metrics": {"text": "\n".join(listed + others) + "\n"}}, api_keys=KEYS, default_keep_alive="-1")
    try:
        ask(engine, "/api/generate", MANAGER, {"model": CHAT})
        whole, shown = ask(engine, "/metrics", MANAGER)[1], ask(engine, "/metrics", PLAIN)[1]
        assert whole.count("diary") == len(others)
        assert "diary" not in shown and shown.splitlines() == [line for line in whole.splitlines() if "diary" not in line]
        assert 'arty_runtime_n_decode_total{model="qwen3:14b"} 7' in shown and 'model="qwen3:14b",position="0"} 3' in shown
        assert ask(engine, "/health", PLAIN) == (200, {"status": "ok"})
    finally:
        engine.close()


@pytest.mark.parametrize("line", ["up:n_decode_total 7 dear diary", "# TYPE up:n_decode_total counter dear diary"])
def test_a_measurement_with_more_behind_it_is_not_listed(line):
    listed = line.removesuffix(" dear diary")
    assert compat.public_metrics(f"{line}\n{listed}") == listed


def test_a_key_without_manage_may_have_a_model_loaded_with_another_context(running):
    for context in (4096, 2048):
        assert ask(running, "/api/generate", PLAIN, {"model": CHAT, "options": {"num_ctx": context}})[0] == 200
    assert [runner.plan.ctx for runner in running.engine.pool.loaded()] == [2048] and len(running.launcher.launched) == 2
