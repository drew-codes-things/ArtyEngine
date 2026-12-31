import json
import re
import urllib.error
import urllib.request

import pytest

from arty_engine.compat import errors_scrubbed, event_line_scrubbed
from arty_engine.failures import MODEL_FAILED, NOT_READABLE, tells_too_long
from arty_engine.scrub import CUT, HIDDEN, LONGEST_LINE_BYTES, failure_to_log, json_text_without_chat, without_quotes
from arty_engine.translate import CONTEXT_OVERFLOW, is_context_overflow
from engine_harness import RunningEngine
from fake_openai_server import FAILED_IN_THE_ANSWER, FAILURE, GOOD_KEY, FakeOpenAiServer

MODEL = "qwen3:14b"
REMOTE_MODEL = f"remote/far/{FAILED_IN_THE_ANSWER}"
KEY = "sk-abcdefgh12345678"
PRIVATE = ("/srv/x", "192.0.2.7", KEY)
KIND = "exceed_context_size_error"
WHOLE = f"open {PRIVATE[0]} at http://{PRIVATE[1]}:8080, key {KEY}"
HI = [{"role": "user", "content": "hi"}]
CHAT, TEXT = "/v1/chat/completions", "/completion"
WAYS = {
    "/api/chat": ({"messages": HI}, CHAT),
    "/api/generate": ({"prompt": "hi"}, CHAT),
    "/api/generate of a raw text": ({"prompt": "hi", "raw": True}, TEXT),
    "/v1/chat/completions": ({"messages": HI}, CHAT),
    "/v1/completions": ({"prompt": "hi"}, "/v1/completions"),
    "/completion": ({"prompt": "hi"}, TEXT),
    "/v1/responses": ({"input": "hi"}, "/v1/responses"),
    "/v1/messages": ({"messages": HI}, "/v1/messages"),
}
WITHOUT_A_MESSAGE = [{"code": 5}, {"message": None}, {"message": ""}, [5]]


@pytest.fixture(scope="module")
def running(tmp_path_factory):
    upstream = FakeOpenAiServer()
    folder = tmp_path_factory.mktemp("failing")
    key_file = folder / "far.key"
    key_file.write_text(GOOD_KEY)
    key_file.chmod(0o600)
    engine = RunningEngine(folder, {}, vram_budget_mb=100000, remote_models={
        "far": {"url": upstream.url, "key_file": str(key_file), "models": [FAILED_IN_THE_ANSWER]}})
    engine.upstream = upstream
    yield engine
    engine.close()
    upstream.close()


def answer_to(running, way: str, stream: bool, model: str = MODEL) -> tuple[int, str]:
    return posted(f"{running.url}{way.split(' ')[0]}", {"model": model, "stream": stream, **WAYS[way][0]})


def posted(url: str, body: dict) -> tuple[int, str]:
    request = urllib.request.Request(url, headers={"Content-Type": "application/json"}, data=json.dumps(body).encode())
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


def fails_with(running, way: str, stream: bool, payload: dict) -> tuple[int, str]:
    running.launcher.replies[WAYS[way][1]] = {"sse": [f"data: {json.dumps(payload)}"]} if stream else {"json": payload}
    return answer_to(running, way, stream)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("way", WAYS)
def test_a_client_gets_plain_words_and_the_log_the_whole_error(running, caplog, way, stream):
    detail = {"message": WHOLE, "type": "server_error", "code": 507, "file": "/srv/x"}
    status, said = fails_with(running, way, stream, {"error": detail})
    assert not any(private in said for private in PRIVATE)
    assert f"{MODEL_FAILED} (server_error, code 507)" in said
    assert "/srv/x at http://192.0.2.7:8080" in caplog.text and HIDDEN in caplog.text and KEY not in caplog.text


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("detail", WITHOUT_A_MESSAGE)
def test_an_error_without_a_message_says_something_plain(running, way, stream, detail):
    status, said = fails_with(running, way, stream, {"error": detail})
    assert MODEL_FAILED in said and "None" not in said and "null" not in said


@pytest.mark.parametrize("way", ["/api/chat", "/v1/chat/completions"])
def test_a_chat_that_is_too_long_is_still_told_so_with_its_code(running, way):
    detail = {"message": f"9 tokens {CONTEXT_OVERFLOW} (/srv/x)", "type": KIND, "code": 400}
    status, said = fails_with(running, way, False, {"error": detail})
    assert status == 400 and is_context_overflow(said) and KIND in said and "/srv/x" not in said


@pytest.mark.parametrize("payload", [{"error": None}, {"error": {}}, {}])
@pytest.mark.parametrize("status", [400, 500])
@pytest.mark.parametrize("way", ["/api/chat", "/v1/chat/completions"])
def test_an_error_status_without_a_message_says_its_number(running, way, status, payload):
    running.launcher.replies[CHAT] = {"status": status, "json": payload}
    code, said = answer_to(running, way, False)
    assert code == status and f"model runner error {status}" in said and "None" not in said


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("way", ["/api/chat", "/api/generate", "/v1/chat/completions"])
def test_an_error_in_the_answer_of_a_remote_server_is_told_plainly_too(running, caplog, way, stream):
    status, said = answer_to(running, way, stream, REMOTE_MODEL)
    assert status == 502 and MODEL_FAILED in said and "remote server 'far'" in said
    assert "/srv/far" not in said and FAILURE.split()[0] in caplog.text and "/srv/far" in caplog.text
    assert GOOD_KEY not in said + caplog.text


FAILED_EVENTS = {
    "inside a response": {"type": "response.failed", "response": {"id": "r1", "error": {"message": WHOLE, "code": "server_error"}}},
    "as the event itself": {"type": "error", "sequence_number": 3, "message": WHOLE, "param": "/srv/x", "code": "server_error"},
}


@pytest.mark.parametrize("where", FAILED_EVENTS)
def test_a_failed_event_keeps_its_shape_and_code_but_not_its_words(where):
    told = json.loads(event_line_scrubbed(f"data: {json.dumps(FAILED_EVENTS[where])}\n".encode())[len("data: "):])
    plain = {"message": f"{MODEL_FAILED} (code server_error)", "code": "server_error"}
    assert told == {"inside a response": {"type": "response.failed", "response": {"id": "r1", "error": plain}},
                    "as the event itself": {"type": "error", "sequence_number": 3, **plain}}[where]


@pytest.mark.parametrize("kind, code", [("/srv/x", KEY), ([1], True), (500, "x"), ("x" * 90 + "_y", 7)])
def test_a_kind_or_code_that_is_no_plain_word_or_number_is_left_out(kind, code):
    told = errors_scrubbed(json.dumps({"error": {"message": "m", "type": kind, "code": code}}))
    assert json.loads(told) == {"error": {"message": MODEL_FAILED}}


def test_an_error_line_that_can_not_be_read_is_replaced_and_its_answer_text_is_not_logged(caplog):
    broken = b'data: {"error": {"message": "open /srv/x\n'
    assert json.loads(event_line_scrubbed(broken)[len("data: "):]) == {"error": {"message": MODEL_FAILED}}
    assert "open /srv/x" in caplog.text
    event_line_scrubbed(b'data: {"error": null, "delta": "a private answer\n')
    assert "a private answer" not in caplog.text


@pytest.mark.parametrize("text, shown", [
    ("open /srv/ai/models/some-long-folder/model.gguf", "open /srv/ai/models/some-long-folder/model.gguf"),
    ("asked with made-up", f"asked with {HIDDEN}"),
    ("bearer 0123456789abcdef", f"bearer {HIDDEN}"),
    ("sent AbCdEf0123456789AbCdEf0123", f"sent {HIDDEN}"),
    ("GET /keys/AbCdEf0123456789AbCdEf0123/x", f"GET /keys/{HIDDEN}/x"),
    ("one\ntwo", "one\\ntwo"),
])
def test_the_log_keeps_paths_and_hides_keys(text, shown):
    assert failure_to_log(text, {"made-up"}) == shown


def test_a_very_long_error_is_cut_in_the_log():
    logged = failure_to_log("word " * LONGEST_LINE_BYTES, frozenset())
    assert logged.endswith(CUT) and len(logged) <= LONGEST_LINE_BYTES


SAYS_TOO_LONG = re.compile(r"context (size|length|window)|exceeds the available context|longer than the context|exceed_context_size",
                           re.IGNORECASE)
READS_THE_COUNTS = re.compile(r"request \((\d+) tokens\) exceeds the available context size \((\d+) tokens\)")
TOO_LONG_WORDINGS = [
    {"message": "Context size has been exceeded."},
    {"message": "This model's maximum context length is 8192 tokens /srv/x"},
    {"message": "the prompt does not fit the CONTEXT WINDOW"},
    {"message": "the request exceeds the available context"},
    {"message": "the prompt is longer than the context"},
    {"message": "too much text", "type": "exceed_context_size_error", "code": 500},
    {"message": "too much text", "code": "context_length_exceeded"},
    "Context size has been exceeded.",
]


def is_the_steady_answer(status: int, said: str) -> bool:
    return SAYS_TOO_LONG.search(said) is not None and CONTEXT_OVERFLOW in said and "/srv/x" not in said and status in (200, 400)


NOT_ABOUT_THE_LENGTH = [
    "failed to load model: context size 8192 exceeds the free memory",
    "failed to create the context: context size too large",
    "failed to load model with context size 8192",
    "context window set to 8192",
]


@pytest.mark.parametrize("words, is_too_long", [
    ("Requested 9000 tokens but context length is 8192", True),
    ("Requested 9,000 tokens, but the context window is 8192", True),
    ("You requested 9000 tokens, the context window is only 8192", True),
    ("Reached context length of 4096 tokens", True),
    ("reached the maximum context size", True),
    ("Requested tokens (9000) exceed context window of 8192", True),
    ("maximum context length is 8192 tokens, however you requested 9000 tokens", True),
    ("requested model has a context length of 8192", False),
    ("Requested 9000 tokens. The context length is 8192", False),
    ("reached the server; its context length is 4096", False),
    ("Requested 9000 tokens per minute", False),
    ("Requested 9000 tokens. The context length is only 8192", False),
    ("failed to load model: requested 9000 tokens but context length is 8192", False),
    ("cannot allocate: reached context size of 4096", False),
])
def test_the_wordings_of_other_servers_and_their_near_misses_are_told_apart(words, is_too_long):
    assert tells_too_long(words) is is_too_long


@pytest.mark.parametrize("status", [200, 400, 500])
@pytest.mark.parametrize("words", NOT_ABOUT_THE_LENGTH)
@pytest.mark.parametrize("way", ["/api/chat", "/completion"])
def test_an_error_that_only_names_the_context_is_not_a_prompt_that_is_too_long(running, way, words, status):
    running.launcher.replies[WAYS[way][1]] = {"status": status, "json": {"error": {"message": words}}}
    told, said = answer_to(running, way, False)
    assert told == (500 if status == 200 and way == "/api/chat" else status)
    assert MODEL_FAILED in said and not SAYS_TOO_LONG.search(said)


@pytest.mark.parametrize("detail", TOO_LONG_WORDINGS)
@pytest.mark.parametrize("status, told", [(401, 401), (429, 429), (503, 500)])
@pytest.mark.parametrize("has_a_status", [False, True])
def test_a_refusal_for_another_reason_never_says_the_prompt_is_too_long(running, status, told, detail, has_a_status):
    named = {**(detail if isinstance(detail, dict) else {"message": detail}), **({} if has_a_status else {"code": status})}
    running.launcher.replies[CHAT] = {"status": status if has_a_status else 200, "json": {"error": named}}
    code, said = answer_to(running, "/api/chat", False)
    assert code == told and not SAYS_TOO_LONG.search(said)


@pytest.mark.parametrize("status, told", [(401, 502), (429, 429), (503, 502)])
def test_a_refusal_of_a_remote_server_never_says_the_prompt_is_too_long(running, monkeypatch, status, told):
    monkeypatch.setitem(running.upstream.failing, FAILED_IN_THE_ANSWER, (status, {"error": TOO_LONG_WORDINGS[1]}))
    code, said = answer_to(running, "/api/chat", False, REMOTE_MODEL)
    assert code == told and not SAYS_TOO_LONG.search(said)


@pytest.mark.parametrize("path", ["/srv/x/model.gguf", "C:\\models\\x", "C:/models/x", "file:/srv/x", "~/x", "../x", "srv/x/model.gguf",
                                  "home/drew/m.bin", "home/drew/model", "models/m.safetensors", "10.0.0.5:8000/x", "10.0.0.5",
                                  "drew@10.0.0.5/x", "far.example:8000/x", "home/drew", "home/model", "users/drew", "data/models/drew/m",
                                  "x/far.example:8000/y"])
@pytest.mark.parametrize("name", ["id", "model"])
def test_a_path_in_a_name_beside_an_error_reaches_no_client(name, path):
    beside = {name: path, "response": {name: path, "status": "failed"}, "message": {name: path, "role": "assistant"}}
    told = json.loads(errors_scrubbed(json.dumps({**beside, "error": "broke"})))
    assert told == {"response": {"status": "failed"}, "message": {"role": "assistant"}, "error": MODEL_FAILED}


@pytest.mark.parametrize("name", [MODEL, "remote/far/x-1.5", "example.com/org/Model-GGUF:Q4_K_M", "chatcmpl-1", "msg_01",
                                  "@cf/meta/llama", "owner/model:tag", "remote/home/model", "data/model", "m-1.2.3.4", "owner/model:7"])
def test_a_plain_name_beside_an_error_is_kept(name):
    told = json.loads(errors_scrubbed(json.dumps({"id": name, "model": name, "error": "broke"})))
    assert told == {"id": name, "model": name, "error": MODEL_FAILED}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("detail", TOO_LONG_WORDINGS)
def test_every_wording_of_a_prompt_that_is_too_long_gets_the_same_answer(running, way, stream, detail):
    assert is_the_steady_answer(*fails_with(running, way, stream, {"error": detail}))


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("detail", TOO_LONG_WORDINGS)
def test_an_error_status_with_any_of_those_wordings_gets_that_answer_too(running, way, detail):
    running.launcher.replies[WAYS[way][1]] = {"status": 500, "json": {"error": detail}}
    status, said = answer_to(running, way, False)
    assert status == 400 and is_the_steady_answer(status, said)


@pytest.mark.parametrize("status", [200, 400, 413, 500])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("way", ["/api/chat", "/api/generate", "/v1/chat/completions"])
def test_a_remote_server_that_finds_the_prompt_too_long_gets_that_answer_too(running, monkeypatch, way, stream, status):
    monkeypatch.setitem(running.upstream.failing, FAILED_IN_THE_ANSWER, (status, {"error": TOO_LONG_WORDINGS[1]}))
    told, said = answer_to(running, way, stream, REMOTE_MODEL)
    assert told == 400 and is_the_steady_answer(told, said)


def test_the_openai_type_of_a_prompt_that_is_too_long_is_steady(running):
    status, said = fails_with(running, "/v1/chat/completions", False, {"error": TOO_LONG_WORDINGS[0]})
    assert json.loads(said)["error"]["type"] == KIND and json.loads(said)["error"]["code"] == status == 400


@pytest.mark.parametrize("way", WAYS)
def test_the_token_counts_a_client_reads_are_kept(running, way):
    detail = {"message": "request (30120 tokens) exceeds the available context size (24576 tokens), try increasing it", "code": 400}
    running.launcher.replies[WAYS[way][1]] = {"status": 400, "json": {"error": detail}}
    assert READS_THE_COUNTS.search(answer_to(running, way, False)[1]).groups() == ("30120", "24576")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("status", [400, 500])
def test_an_error_status_is_told_in_plain_words_and_logged_whole(running, caplog, way, stream, status):
    running.launcher.replies[WAYS[way][1]] = {"status": status, "json": {"error": {"message": WHOLE, "type": "server_error"}}}
    code, said = answer_to(running, way, stream)
    assert code == status and f"{MODEL_FAILED} (server_error)" in said and not any(private in said for private in PRIVATE)
    assert "open /srv/x at http://192.0.2.7:8080" in caplog.text and KEY not in caplog.text


@pytest.mark.parametrize("path", ["/v1/embeddings", "/tokenize", "/infill", "/v1/messages/count_tokens", "/apply-template"])
def test_the_other_routes_tell_an_error_status_in_plain_words_too(running, caplog, path):
    model = "nomic-embed-text" if path == "/v1/embeddings" else MODEL
    running.launcher.replies[path] = {"status": 500, "json": {"error": {"message": WHOLE}}}
    status, said = posted(f"{running.url}{path}", {"model": model, "messages": HI, "input": "hi", "content": "hi"})
    assert status == 500 and MODEL_FAILED in said and not any(private in said for private in PRIVATE)
    assert "open /srv/x" in caplog.text and KEY not in caplog.text


@pytest.mark.parametrize("payload, cause", [
    ({"detail": WHOLE}, "open /srv/x"), ({"message": WHOLE}, "open /srv/x"), ([WHOLE], "open /srv/x"),
    (f"<p>{WHOLE}</p>".encode(), "open /srv/x"), (b'{"error": {"message": "open /srv/x', "open /srv/x"),
])
def test_an_error_status_in_another_shape_leaks_nothing_and_is_logged(running, caplog, payload, cause):
    running.launcher.replies[CHAT] = {"status": 500, "json": payload}
    status, said = answer_to(running, "/api/chat", False)
    assert status == 500 and not any(private in said for private in PRIVATE)
    assert cause in caplog.text and KEY not in caplog.text


@pytest.mark.parametrize("words, kept", [
    ("Failed to initialize samplers: failed to parse grammar", "failed to parse grammar"),
    ("error parsing tool call: /srv/x", "error parsing tool call"),
    ("model '/srv/x' not found", "not found"),
    ("/srv/x does not support tools", "does not support tools"),
    ("/srv/x does not support images", "does not support images"),
    ("image input is not supported - hint: /srv/x", "image input is not supported"),
    ("every loaded model is busy at /srv/x", "every loaded model is busy"),
    ("/srv/x is still answering another request", "is still answering another request"),
])
@pytest.mark.parametrize("status", [200, 400])
@pytest.mark.parametrize("way", ["/api/chat", "/v1/chat/completions", "/v1/responses"])
def test_the_wordings_a_client_goes_by_are_kept_without_what_stands_around_them(running, way, status, words, kept):
    running.launcher.replies[WAYS[way][1]] = {"status": status, "json": {"error": {"message": words}}}
    said = answer_to(running, way, False)[1]
    assert kept in said and "/srv/x" not in said


@pytest.mark.parametrize("status", [401, 403, 404, 429, 500, 503])
def test_an_error_status_of_a_remote_server_is_told_plainly_and_logged(running, caplog, monkeypatch, status):
    monkeypatch.setitem(running.upstream.failing, FAILED_IN_THE_ANSWER, (status, {"error": {"message": f"{WHOLE} {GOOD_KEY}"}}))
    said = answer_to(running, "/api/chat", False, REMOTE_MODEL)[1]
    assert f"HTTP {status}" in said and not any(private in said for private in PRIVATE)
    assert "open /srv/x" in caplog.text and GOOD_KEY not in said + caplog.text


BESIDE = {"content": "a poem", "index": 2, "path": "/srv/x", "message": WHOLE, "debug": {"host": "192.0.2.7"}, "status": "/srv/x"}


@pytest.mark.parametrize("way", ["/completion", "/v1/responses", "/v1/messages"])
@pytest.mark.parametrize("stream", [False, True])
def test_the_fields_beside_an_error_leak_nothing_and_the_answer_text_stays(running, caplog, way, stream):
    said = fails_with(running, way, stream, {**BESIDE, "error": {"message": "broke"}})[1]
    assert '"content": "a poem"' in said and '"index": 2' in said and not any(private in said for private in PRIVATE)
    assert "open /srv/x" in caplog.text and "a poem" not in caplog.text and KEY not in caplog.text


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("way", WAYS)
def test_an_error_that_is_only_a_yes_keeps_its_cause_in_the_log(running, caplog, way, stream):
    said = fails_with(running, way, stream, {"error": True, "message": WHOLE})[1]
    assert MODEL_FAILED in said and not any(private in said for private in PRIVATE)
    assert "open /srv/x" in caplog.text and KEY not in caplog.text


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("way", WAYS)
def test_an_error_inside_a_choice_is_told_plainly_and_logged(running, caplog, way, stream):
    choice = {"index": 0, "finish_reason": "error", "error": {"message": WHOLE, "code": 502}, "path": "/srv/x"}
    said = fails_with(running, way, stream, {"choices": [choice]})[1]
    assert f"{MODEL_FAILED} (code 502)" in said and not any(private in said for private in PRIVATE)
    assert "open /srv/x" in caplog.text and KEY not in caplog.text


SECRET_CHAT = "my diary"


@pytest.mark.parametrize("words, logged", [
    (f'failed to parse "{SECRET_CHAT}" at line 3', "failed to parse (hidden) at line 3"),
    (f"failed to parse '{SECRET_CHAT}' at line 3", "failed to parse (hidden) at line 3"),
    (f"failed to parse `{SECRET_CHAT}` at line 3", "failed to parse (hidden) at line 3"),
    (f"failed to parse \u201c{SECRET_CHAT}\u201d at line 3", "failed to parse (hidden) at line 3"),
    (f"couldn't parse 'I don't share {SECRET_CHAT}' at line 3", "couldn't parse (hidden) at line 3"),
    (f'failed to parse "he said "hi" about {SECRET_CHAT}" at line 3', "failed to parse (hidden) at line 3"),
    (f"failed to parse 'the dogs' bone, {SECRET_CHAT}' at line 3", "failed to parse (hidden) at line 3"),
    (f'unexpected end; last read: "{SECRET_CHAT}', "unexpected end; last read: (hidden)"),
    (f'unexpected end; last read: "one\ntwo {SECRET_CHAT}" here', "unexpected end; last read: (hidden) here"),
    (f"Failed to parse input at pos 12: {SECRET_CHAT}", "Failed to parse input at pos 12: (hidden)"),
    (f"template failed for <|im_start|>user {SECRET_CHAT}", "template failed for <|im_start|>(hidden)"),
    (f"open '/srv/x/model.gguf' failed after \"{SECRET_CHAT}\"", "open /srv/x/model.gguf failed after (hidden)"),
])
@pytest.mark.parametrize("status", [200, 500])
def test_chat_text_quoted_in_an_error_is_cut_and_the_cause_is_logged(running, caplog, status, words, logged):
    running.launcher.replies[CHAT] = {"status": status, "json": {"error": {"message": words, "input": SECRET_CHAT}}}
    said = answer_to(running, "/api/chat", False)[1]
    assert SECRET_CHAT not in said + caplog.text and logged in caplog.text


@pytest.mark.parametrize("line", [
    b'data: {"error": {"message": "open /srv/x failed on \\"my diary\\"", "code": 5\n',
    b'data: {"error": {"message": "open /srv/x"}, "content": "my diary\n',
    b'data: {"error": {"message": "open /srv/x at \\"my diary\n',
])
def test_chat_text_in_an_error_line_that_can_not_be_read_is_cut_too(caplog, line):
    event_line_scrubbed(line)
    assert "open /srv/x" in caplog.text and SECRET_CHAT not in caplog.text


@pytest.mark.parametrize("code, status", [(399, 500), (400, 400), (404, 404), (499, 499), (500, 500), (501, 501), (502, 500), ("400", 500)])
@pytest.mark.parametrize("way", ["/api/chat", "/v1/chat/completions"])
def test_only_a_code_of_the_client_or_a_501_becomes_the_status(running, way, code, status):
    assert fails_with(running, way, False, {"error": {"message": "broke", "code": code}})[0] == status


def test_an_error_line_that_can_not_be_read_is_always_logged(caplog):
    event_line_scrubbed(b'data: {"error": null, "delta": "a private answer\n')
    assert NOT_READABLE in caplog.text


@pytest.mark.parametrize("line_break", ["\n", "\\n"])
def test_a_private_key_never_reaches_the_log(running, caplog, line_break):
    pem = line_break.join(["-----BEGIN PRIVATE KEY-----", "c2hvcnQ", "bGluZXM", "-----END PRIVATE KEY-----"])
    for payload in ({"error": {"message": f"bad file {pem}"}}, f"bad file {pem}".encode()):
        running.launcher.replies[CHAT] = {"status": 500, "json": payload}
        answer_to(running, "/api/chat", False)
    assert caplog.text.count("bad file") == 2 and "c2hvcnQ" not in caplog.text and "bGluZXM" not in caplog.text


PLAIN_LOOKING_KEY = "made-up"


@pytest.fixture
def with_a_plain_looking_key(running, monkeypatch):
    running.launcher.replies[CHAT] = {"json": {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}}
    answer_to(running, "/api/chat", False)
    for process in running.launcher.launched:
        monkeypatch.setattr(process.server, "api_key", "")
    for loaded in running.engine.pool.loaded():
        monkeypatch.setattr(loaded, "api_key", PLAIN_LOOKING_KEY)
    return running


@pytest.mark.parametrize("status", [200, 500])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("way", WAYS)
def test_the_key_of_the_runner_never_reaches_a_client_or_the_log(with_a_plain_looking_key, caplog, way, stream, status):
    def echo(handler):
        given = handler.headers.get("Authorization").removeprefix("Bearer ")
        payload = {"error": {"message": f"asked with {given}"}}
        if stream and status == 200:
            handler._send(200, f"data: {json.dumps(payload)}\n\n".encode(), "text/event-stream")
        else:
            handler._send(status, payload)
    with_a_plain_looking_key.launcher.replies[WAYS[way][1]] = {"by_hand": echo}
    said = answer_to(with_a_plain_looking_key, way, stream)[1]
    assert f"asked with {HIDDEN}" in caplog.text and PLAIN_LOOKING_KEY not in said + caplog.text


def test_the_engine_shortens_a_chat_on_any_wording_even_in_a_whole_answer(running):
    fits = {"json": {"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}}
    running.launcher.replies[CHAT] = lambda body: {"json": {"error": TOO_LONG_WORDINGS[0]}} if len(body["messages"]) > 1 else fits
    chat = [*HI, {"role": "assistant", "content": "hello"}, *HI]
    status, said = posted(f"{running.url}/api/chat", {"model": MODEL, "messages": chat, "stream": False})
    assert status == 200 and json.loads(said)["message"]["content"] == "ok"


@pytest.mark.parametrize("status", [200, 500])
def test_an_error_nested_very_deeply_is_still_told_plainly(running, caplog, status):
    nested = b'{"error": {"message": ' + b"[" * 900 + b"1" + b"]" * 900 + b"}}"
    running.launcher.replies[CHAT] = {"status": status, "json": nested}
    code, said = answer_to(running, "/api/chat", False)
    assert code == 500 and MODEL_FAILED in said and "the model answered with an error" in caplog.text


def test_a_number_beside_an_error_is_kept():
    told = json.loads(errors_scrubbed(json.dumps({"error": "broke", "status": 500, "done": True})))
    assert told == {"error": MODEL_FAILED, "status": 500, "done": True}


@pytest.mark.time_limit(10)
@pytest.mark.parametrize("piece", ['"', "'", ' "a', '" ', "\\", '\\"', " '\"", '"/a/', "content:"])
def test_an_error_full_of_quotes_is_cut_fast(piece):
    without_quotes(piece * LONGEST_LINE_BYTES)
    json_text_without_chat(piece * LONGEST_LINE_BYTES)
