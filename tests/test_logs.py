import http.client
import json
import logging
import socket
import subprocess
import sys
import threading
import time
import urllib.request

import pytest

from arty_engine import logs, server
from arty_engine.logs import LogFileReader, RecentLog, RecentLogReader
from arty_engine.remote import RemoteError
from arty_engine.runner import last_lines
from arty_engine.scrub import CUT, MOST_LINE_CHARS, LaterPromptLines, capped, hide_secrets, line_to_show, scrub
from engine_harness import RunningEngine, error_of, http_json

MODEL = "qwen3:14b"
WAIT_SECONDS = 20
MEGABYTE = 1024 * 1024
SHORT, LONG = "m4deUpX", "m4deUp" * 7
MOST_SCRUB_SECONDS = 10
RUNTIME_WORD, CORE_WORD = "ll" + "ama", "gg" + "ml"


@pytest.fixture
def running(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "LOG_POLL_SECONDS", 0.02)
    engine = RunningEngine(tmp_path, {}, default_keep_alive="-1")
    server.log.addHandler(engine.engine.recent_log)
    yield engine
    server.log.removeHandler(engine.engine.recent_log)
    engine.engine.pool.closing = True
    engine.close()


def model_log(running, text: str):
    path = running.engine.pool._log_path(MODEL)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "ab") as handle:
        handle.write(text.encode())


def asked(running, headers: dict, path="/api/logs") -> tuple[int, dict]:
    connection = http.client.HTTPConnection("127.0.0.1", running.http.server_address[1], timeout=WAIT_SECONDS)
    connection.putrequest("GET", path, skip_host=True)
    for name, value in headers.items():
        connection.putheader(name, value)
    connection.endheaders()
    response = connection.getresponse()
    return response.status, json.loads(response.read())


def test_the_engine_s_own_log_is_shown(running):
    logging.getLogger("arty-engine.runner").warning("a line of the pool")
    answer = http_json(f"{running.url}/api/logs")
    assert answer["model"] is None and answer["lines"][-1].endswith("WARNING arty-engine.runner a line of the pool")


def test_a_traceback_is_several_lines(running):
    try:
        raise ValueError("broken on purpose")
    except ValueError:
        server.log.exception("it failed")
    lines = http_json(f"{running.url}/api/logs?lines=5")["lines"]
    assert len(lines) == 5 and lines[-1] == "ValueError: broken on purpose"


def test_a_model_s_log_is_shown_by_any_name_with_its_unfinished_last_line(running):
    model_log(running, "one\r\ntwo\nthree\nlast words")
    assert http_json(f"{running.url}/api/logs?model=library/qwen3:14b&lines=2") == {"model": MODEL, "lines": ["three", "last words"]}
    assert http_json(f"{running.url}/api/logs?model={MODEL}&lines=0")["lines"] == []


TAGGED = "I srv  update_slots: all slots are idle"
DIARY = ["dear diary", "", "I was happy: very", "slot machine: no luck"]
PROMPT_LINES = ["before", "prompt: '<|im_start|>user", *DIARY, TAGGED, "after"]
SHOWN_LINES = ["before", "prompt: (hidden)", *["(hidden)"] * len(DIARY), TAGGED, "after"]


@pytest.mark.parametrize("asked_for", range(1, len(PROMPT_LINES) + 1))
def test_the_later_lines_of_a_prompt_are_hidden_however_many_lines_are_asked_for(running, asked_for):
    model_log(running, "\n".join(PROMPT_LINES) + "\n")
    lines = http_json(f"{running.url}/api/logs?model={MODEL}&lines={asked_for}")["lines"]
    assert lines == SHOWN_LINES[-asked_for:]


def test_following_hides_the_later_lines_of_a_prompt_that_come_one_by_one(running):
    with urllib.request.urlopen(f"{running.url}/api/logs?model={MODEL}&follow=true&lines=0", timeout=WAIT_SECONDS) as response:
        for line, shown in zip(PROMPT_LINES, SHOWN_LINES):
            model_log(running, line + "\n")
            assert json.loads(response.readline()) == {"line": shown}


def test_the_later_lines_of_a_prompt_in_the_engine_log_are_hidden_until_the_next_entry(running):
    server.log.warning("the request was {'prompt': 'dear\ndiary'}")
    server.log.warning("the next entry")
    lines = http_json(f"{running.url}/api/logs")["lines"]
    assert lines[-2] == "(hidden)" and lines[-1].endswith("the next entry") and "diary" not in json.dumps(lines)


@pytest.mark.parametrize("line", ["I cmn          init: threads = 2", "0.00.123.456 W srv  server_setup: no key", "slot print_timing: id 0",
                                  "srv    operator(): done", TAGGED])
def test_a_line_of_the_runtime_ends_a_prompt(line):
    assert LaterPromptLines().hide(["prompt: dear", "diary", line, "more"]) == ["prompt: dear", "(hidden)", line, "more"]


LOADER = f"{RUNTIME_WORD}_model_loader"
TEMPLATE_LINE = LOADER + ": - kv  22: tokenizer.chat_template str = {%- if tools %}\\n {{- '<|im_start|>..."
LOAD_LINES = [f"{LOADER}: - type  f32:  113 tensors", "print_info: file format = GGUF V3 (latest)",
              "load: control token: 151644 '<|im_start|>' is not marked as EOG", "load_tensors: offloading 28 layers to GPU"]
FAILURE_TEXTS = [": failed to allocate a buffer of size 9", ": error loading model: unable to allocate the buffer"]
FAILURE_LINES = [f"{CORE_WORD}_backend_buffer_type_alloc_buffer{FAILURE_TEXTS[0]}", f"{RUNTIME_WORD}_model_load{FAILURE_TEXTS[1]}"]
FAILED_LOAD = ["srv    load_model: loading model", TEMPLATE_LINE, *LOAD_LINES, *FAILURE_LINES]


@pytest.mark.parametrize("before", ["", "0.00.123.456 I "])
def test_the_loader_s_lines_after_a_template_are_shown_down_to_the_failure(running, before):
    model_log(running, "".join(scrub(f"{before}{line}\n") for line in FAILED_LOAD))
    lines = http_json(f"{running.url}/api/logs?model={MODEL}")["lines"]
    assert lines[1].endswith("str = {%- if tools %}\\n {{- '<|im_start|>(hidden)")
    assert lines == [line_to_show(scrub(before + line)) for line in FAILED_LOAD]
    assert lines[3] == before + LOAD_LINES[1] and lines[5] == before + LOAD_LINES[3]
    assert lines[-2].endswith(FAILURE_TEXTS[0]) and lines[-1].endswith(FAILURE_TEXTS[1])


def test_the_engine_log_says_why_a_model_with_a_template_did_not_load(running):
    script = f"import sys\nfor line in {FAILED_LOAD!r}:\n    print(line)\nsys.exit(1)"
    running.engine.pool.launcher = lambda arguments, **settings: subprocess.Popen([sys.executable, "-c", script], **settings)
    assert error_of(lambda: http_json(f"{running.url}/api/generate", {"model": MODEL}))[0] == 500
    shown = next(line for line in http_json(f"{running.url}/api/logs")["lines"] if "its last lines" in line)
    assert "<|im_start|>" not in shown and FAILURE_TEXTS[0] in shown and shown.endswith(FAILURE_TEXTS[1])


def test_a_prompt_stays_hidden_after_a_load_and_when_it_quotes_the_loader(running):
    prompt = ["prompt: '<|im_start|>user", "dear diary", scrub(TEMPLATE_LINE), "print_info: my name", "load: more diary"]
    model_log(running, "".join(f"{line}\n" for line in [*map(scrub, FAILED_LOAD), *prompt, TAGGED]))
    lines = http_json(f"{running.url}/api/logs?model={MODEL}")["lines"]
    assert lines[-len(prompt) - 1:] == ["prompt: (hidden)", *["(hidden)"] * (len(prompt) - 1), TAGGED]


def test_the_later_lines_of_a_private_key_are_hidden(running):
    model_log(running, f"-----BEGIN PRIVATE KEY-----\n{SHORT}\n-----END PRIVATE KEY-----\n{TAGGED}\n")
    lines = http_json(f"{running.url}/api/logs?model={MODEL}")["lines"]
    assert lines == ["-----BEGIN (hidden)", "(hidden)", "(hidden)", TAGGED]


def test_a_prompt_that_began_before_the_part_that_is_read_stays_hidden(tmp_path, monkeypatch):
    monkeypatch.setattr(logs, "READ_BYTES", 40)
    path = tmp_path / "a.log"
    path.write_bytes(b"x\n" * 40 + b"prompt: dear\n" + b"diary\n" * 9)
    assert set(LogFileReader(path).last(99, with_unfinished=True)) == {"(hidden)"}
    path.write_bytes(b"prompt: dear\n" + b"diary\n" * 90)
    assert set(LogFileReader(path).last(99, with_unfinished=True)) == {"(hidden)"}


def test_the_tail_of_an_unfinished_line_longer_than_one_read_is_not_followed(tmp_path, monkeypatch):
    monkeypatch.setattr(logs, "READ_BYTES", 40)
    path = tmp_path / "a.log"
    path.write_bytes(b"first\nprompt: " + b"dear " * 20)
    reader = LogFileReader(path)
    assert reader.last(9, with_unfinished=False) == []
    with open(path, "ab") as handle:
        handle.write(b"diary\nsecret page\n" + TAGGED.encode() + b"\nnext\n")
    seen = [line for _ in range(4) for line in reader.fresh()]
    assert seen == ["(hidden)", TAGGED, "next"]


def test_the_last_lines_of_a_runtime_that_stopped_hold_no_later_line_of_a_prompt(tmp_path):
    path = tmp_path / "a.log"
    path.write_text("\n".join(["prompt: dear", *["diary"] * 9, TAGGED, "gone"]))
    assert last_lines(path, 4) == f"(hidden) | (hidden) | {TAGGED} | gone"


@pytest.mark.parametrize("private,shown", [(f"x-api-key: {SHORT}", "(hidden)"), (f"sent Cookie: a={SHORT}", "sent (hidden)"),
                                           (f"-----BEGIN PRIVATE KEY----- {SHORT}", "(hidden)")])
def test_the_last_lines_of_a_runtime_that_stopped_hold_no_header_or_private_key(tmp_path, private, shown):
    path = tmp_path / "a.log"
    path.write_text(f"{private}\n{TAGGED}\ngone")
    assert last_lines(path) == f"{shown} | {TAGGED} | gone"


@pytest.mark.parametrize("quoted", ["print_info: ", "load: ", "runtime_model_loader: "])
def test_a_prompt_that_quotes_the_loader_in_its_first_line_hides_its_later_lines(quoted):
    first = f"prompt: dear {quoted}diary"
    assert LaterPromptLines().hide([first, "more diary", TAGGED]) == [first, "(hidden)", TAGGED]


LINE_BREAKERS = ["\r", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"]
OTHER_CONTROLS = ["\x00", "\x08", "\t", "\x1b", "\x1f", "\x7f", "\x9b"]
FORGED = "2026-12-23 06:55:23,123 WARNING arty-engine.runner a forged line"


def escaped(character: str) -> str:
    return character.encode("unicode_escape").decode()


@pytest.mark.parametrize("character", LINE_BREAKERS + OTHER_CONTROLS)
def test_a_control_character_of_the_runtime_forges_no_line(running, character):
    line = f"gone{character}{FORGED}"
    script = f"import sys\nsys.stdout.buffer.write({line.encode()!r})\nsys.exit(1)"
    running.engine.pool.launcher = lambda arguments, **settings: subprocess.Popen([sys.executable, "-c", script], **settings)
    assert error_of(lambda: http_json(f"{running.url}/api/generate", {"model": MODEL}))[0] == 500
    lines = http_json(f"{running.url}/api/logs")["lines"]
    assert [shown for shown in lines if "a forged line" in shown and shown.startswith("2026-12-23 06:55:23,123")] == []
    assert next(shown for shown in lines if "its last lines" in shown).endswith(f"gone{escaped(character)}{FORGED}")
    assert http_json(f"{running.url}/api/logs?model={MODEL}")["lines"] == [f"gone{escaped(character)}{FORGED}"]
    assert last_lines(running.engine.pool._log_path(MODEL)) == f"gone{escaped(character)}{FORGED}"


@pytest.mark.parametrize("character", LINE_BREAKERS)
def test_a_control_character_in_an_entry_of_the_engine_log_starts_no_line(running, character):
    server.log.warning("could not read %s", f"a{character}{FORGED}")
    lines = http_json(f"{running.url}/api/logs")["lines"]
    assert lines[-1].endswith(f"could not read a{escaped(character)}{FORGED}")


@pytest.mark.parametrize("said,shown", [
    (f"no\n{FORGED}", f"no\\n{FORGED}"),
    (f"no\nbearer {SHORT}{SHORT}\nend", "no\\nbearer (hidden)\\nend"),
    ("no\nprompt: dear diary\nmore diary", "no\\n(hidden)\\n(hidden)"),
])
def test_a_line_break_in_the_error_of_a_remote_server_forges_no_line(running, monkeypatch, caplog, said, shown):
    def refuse(name):
        raise RemoteError(502, said)
    monkeypatch.setattr(running.engine, "model", refuse)
    assert error_of(lambda: http_json(f"{running.url}/api/show", {"model": "remote/other"})) == (502, {"error": said})
    lines = http_json(f"{running.url}/api/logs")["lines"]
    assert lines[-1].endswith(f"WARNING arty-engine POST /api/show: {shown}")
    assert caplog.records[-1].getMessage() == f"POST /api/show: {shown}"


@pytest.mark.parametrize("text", [f"{{}}bearer {SHORT}{SHORT}", f"bearer{{}}{SHORT}{SHORT}", f"{{}}--api-key {SHORT}", f"--api-key{{}}{SHORT}"])
@pytest.mark.parametrize("character", ["\r", "\x0b", "\x1b", "\t"])
def test_escaping_a_character_beside_a_secret_does_not_show_the_secret(tmp_path, text, character):
    path = tmp_path / "a.log"
    path.write_bytes(text.format(character).encode())
    plain = hide_secrets(text.format(character))
    for shown in (last_lines(path), line_to_show(last_lines(path)), line_to_show(text.format(character))):
        assert character not in shown and (SHORT not in shown or SHORT in plain)


def test_a_model_never_loaded_has_an_empty_log_and_an_unknown_one_is_not_found(running):
    assert http_json(f"{running.url}/api/logs?model={MODEL}")["lines"] == []
    assert error_of(lambda: http_json(f"{running.url}/api/logs?model=nobody"))[0] == 404


@pytest.mark.parametrize("query", ["lines=-1", "lines=5001", "lines=many", "follow=perhaps"])
def test_an_odd_question_is_refused(running, query):
    assert error_of(lambda: http_json(f"{running.url}/api/logs?{query}"))[0] == 400


def test_following_sends_the_newest_lines_then_each_new_one(running):
    model_log(running, "one\ntwo\n")
    with urllib.request.urlopen(f"{running.url}/api/logs?model={MODEL}&follow=true&lines=1", timeout=WAIT_SECONDS) as response:
        assert json.loads(response.readline()) == {"line": "two"}
        model_log(running, "three api_key=made-up")
        time.sleep(0.2)
        model_log(running, "-secret end\nfour\n")
        assert json.loads(response.readline()) == {"line": "three api_key=(hidden) end"}
        assert json.loads(response.readline()) == {"line": "four"}


def test_a_line_written_once_the_answer_began_is_followed(running, monkeypatch):
    has_written = threading.Event()
    last = LogFileReader.last

    def slow_last(reader, count, with_unfinished):
        has_written.wait(0.5)
        return last(reader, count, with_unfinished)
    monkeypatch.setattr(LogFileReader, "last", slow_last)
    monkeypatch.setattr(server, "QUIET_LOG_SECONDS", 3)
    model_log(running, "old\n")
    with urllib.request.urlopen(f"{running.url}/api/logs?model={MODEL}&follow=true&lines=0", timeout=WAIT_SECONDS) as response:
        model_log(running, "new\n")
        has_written.set()
        assert response.readline() == b'{"line": "new"}\n'


def test_a_quiet_log_sends_an_empty_line_and_the_stream_ends_with_the_engine(running, monkeypatch):
    monkeypatch.setattr(server, "QUIET_LOG_SECONDS", 0.05)
    with urllib.request.urlopen(f"{running.url}/api/logs?model={MODEL}&follow=true", timeout=WAIT_SECONDS) as response:
        assert response.readline() == b"\n"
        running.engine.pool.closing = True
        assert response.read().strip() == b""


def test_only_so_many_follow_at_once(running, monkeypatch):
    monkeypatch.setattr(running.engine, "log_followers", threading.BoundedSemaphore(1))
    url = f"{running.url}/api/logs?follow=true"
    model_log(running, "one\n")
    with urllib.request.urlopen(f"{url}&model={MODEL}", timeout=WAIT_SECONDS) as response:
        response.readline()
        assert error_of(lambda: http_json(url))[0] == 429


def test_the_key_of_a_running_runtime_is_hidden_wherever_it_shows(running):
    engine = running.engine
    runner, _ = engine.pool.acquire(engine.store.get(MODEL), None)
    engine.pool.release(runner, None)
    server.log.warning("the runtime said %s", runner.api_key)
    text = json.dumps(http_json(f"{running.url}/api/logs"))
    assert runner.api_key not in text and "the runtime said (hidden)" in text


def test_the_key_of_a_running_runtime_is_hidden_when_nothing_else_tells_it_is_one(running):
    engine = running.engine
    runner, _ = engine.pool.acquire(engine.store.get(MODEL), None)
    runner.api_key = SHORT
    engine.pool.release(runner, None)
    server.log.warning("the runtime said %s", SHORT)
    assert http_json(f"{running.url}/api/logs")["lines"][-1].endswith("the runtime said (hidden)")


@pytest.mark.parametrize("headers", [{"Host": "localhost", "X-Forwarded-For": "192.0.2.7"}, {"Host": "engine.example"}, {}])
def test_logs_are_kept_from_a_proxy_and_from_another_host_name(tmp_path, headers):
    engine = RunningEngine(tmp_path, {}, listen="0.0.0.0:11438")
    try:
        assert asked(engine, {"Host": "localhost:11438"})[0] == 200
        assert asked(engine, headers)[0] == 403
    finally:
        engine.close()


def test_logs_are_kept_from_another_machine(running, monkeypatch):
    monkeypatch.setattr(server, "is_this_machine", lambda address: False)
    assert asked(running, {"Host": "localhost"})[0] == 403


@pytest.mark.parametrize("line,shown", [
    ("Authorization: Bearer abc.def-123", "Authorization: Bearer (hidden)"),
    ('{"authorization": "Basic dXNlcjpwYXNz"}', '{"authorization": "Basic (hidden)"}'),
    ("sent bearer abcdefgh12345", "sent bearer (hidden)"),
    ("MADE_UP_API_KEY=abc123 next", "MADE_UP_API_KEY=(hidden) next"),
    ('"client_secret": "abc123", "a": 1', '"client_secret": "(hidden)", "a": 1'),
    ("HF_TOKEN=abc123", "HF_TOKEN=(hidden)"),
    ("run --api-key abc123 --port 5", "run --api-key (hidden) --port 5"),
    ("using hf_madeupmadeup1 now", "using (hidden) now"),
    ("https://user:pass@files.example/a", "https://(hidden)@files.example/a"),
    ("https://files.example/a?x=1&X-Amz-Signature=abc&y=2", "https://files.example/a?x=1&X-Amz-Signature=(hidden)&y=2"),
])
def test_a_secret_is_hidden(line, shown):
    assert hide_secrets(line) == shown


@pytest.mark.parametrize("line", ["eos_token = 151645", "print_info: EOS token = 151645", "--api-key-file /state/keys/a.key --port 5",
                                  "basic information about the model", "prompt tokens: 12, 35.2 tokens per second"])
def test_an_ordinary_line_is_left_alone(line):
    assert hide_secrets(line) == line


def test_a_log_longer_than_one_read_starts_at_a_whole_line(tmp_path, monkeypatch):
    monkeypatch.setattr(logs, "READ_BYTES", 10)
    path = tmp_path / "a.log"
    path.write_bytes(b"first line\nabc\ndef\n")
    reader = LogFileReader(path)
    assert reader.last(9, with_unfinished=False) == ["abc", "def"]
    with open(path, "ab") as handle:
        handle.write(b"a line longer than ten\nx\n")
    seen = [reader.fresh() for _ in range(4)]
    assert "".join(line for lines in seen for line in lines) == "a line longer than tenx"


def test_a_log_that_was_emptied_is_read_from_its_start(tmp_path):
    path = tmp_path / "a.log"
    path.write_bytes(b"an old line\n")
    reader = LogFileReader(path)
    reader.last(5, with_unfinished=False)
    path.write_bytes(b"new\n")
    assert reader.fresh() == ["new"] and reader.fresh() == []


def test_a_log_that_was_emptied_inside_a_prompt_shows_its_new_lines(tmp_path):
    path = tmp_path / "a.log"
    path.write_bytes(b"prompt: dear\ndiary\n")
    reader = LogFileReader(path)
    assert reader.last(5, with_unfinished=False)[-1] == "(hidden)"
    path.write_bytes(b"new\n")
    assert reader.fresh() == ["new"]


def test_a_slow_reader_of_the_engine_log_gets_what_is_still_kept(monkeypatch):
    monkeypatch.setattr(logs, "MOST_LINES", 3)
    recent = RecentLog()
    reader = RecentLogReader(recent)
    for number in range(5):
        recent.handle(logging.makeLogRecord({"msg": f"line {number}", "levelname": "INFO", "name": "x"}))
    assert [line[-1] for line in reader.fresh()] == ["2", "3", "4"] and reader.fresh() == []


@pytest.mark.parametrize("piece", ["-", "--", "--a", "--token", "--token ", "--token\",", "\",\"", "auth", "auth=", "sid=", "-token", " --", "a-", "x-", "_", " ", "\t", "=", ":", "?", "&", "#", "/", "://",
                                   "https://", "://a:", "://a@", "&x-amz-", "?token=", "token", "token ", "token:", "token\"", "\"", "'", "\\",
                                   "authorization", "authorization:", "authorization: bearer ", "bearer ", "cookie", "x-a", "key ", "key=",
                                   "secret", "password", "prompt", "a", "A1", "a.", "eyJ", "sk-", "ghp_", "-----BEGIN ", "PRIVATE KEY",
                                   f"{RUNTIME_WORD}-", f"{RUNTIME_WORD} ", f"{RUNTIME_WORD}:", RUNTIME_WORD, f"lib{RUNTIME_WORD}"])
def test_a_hostile_line_of_a_megabyte_is_scrubbed_in_linear_time(piece, monkeypatch):
    line = "/" + piece * (MEGABYTE // len(piece)) + "\n"
    started = time.perf_counter()
    hide_secrets(scrub(line))
    monkeypatch.setattr("arty_engine.scrub.MOST_LINE_CHARS", 2 * MEGABYTE)
    line_to_show(line)
    assert time.perf_counter() - started < MOST_SCRUB_SECONDS


def test_logs_with_hostile_paths_are_shown_quickly(tmp_path):
    engine = RunningEngine(tmp_path, {})
    server.log.addHandler(engine.engine.recent_log)
    try:
        for _ in range(3):
            server.log.warning("refused GET /%s from 192.0.2.7: no valid API key", "-" * 30000)
        started = time.perf_counter()
        lines = http_json(f"{engine.url}/api/logs")["lines"]
        assert time.perf_counter() - started < MOST_SCRUB_SECONDS
        assert len(lines) == 3 and all(line.endswith("refused GET" + CUT) for line in lines)
    finally:
        server.log.removeHandler(engine.engine.recent_log)
        engine.close()


def test_a_long_line_is_cut_before_the_word_that_does_not_fit():
    fits = "a" * MOST_LINE_CHARS
    assert capped(fits) == fits and capped("b " + fits) == "b" + CUT
    cut = capped("some words " * MOST_LINE_CHARS)
    assert len(cut) <= MOST_LINE_CHARS and cut.endswith("words" + CUT) and capped(cut) == cut


@pytest.mark.parametrize("line", [
    f"Authorization: Token {SHORT}", f"Authorization: Bearer {SHORT}", f"Authorization: Basic {SHORT}", f"Authorization: {SHORT}",
    f'Authorization: Digest username="bob", response="{SHORT}"', f"Proxy-Authorization: Basic {SHORT}", f'{{"authorization": "Token {SHORT}"}}',
    f"('Authorization', 'Token {SHORT}')", f"authorization=ApiKey {SHORT}", f"bearer {SHORT}{SHORT}", f"X-Api-Key: {SHORT}",
    f"x-auth-token: {SHORT}", f"Cookie: a=1; session={SHORT}", f"Set-Cookie: sid={SHORT}; Path=/", f"{{'cookie': 'a={SHORT}'}}",
    f'{{"token":"{SHORT}"}}', f'{{\\"token\\": \\"{SHORT}\\"}}', f"token={SHORT}", f"token: {SHORT}", f"auth={SHORT}", f"x_auth: {SHORT}", f"OAuth={SHORT}", f"auth: Bearer {SHORT}",
    f'"auth": "{SHORT}"', f"sid={SHORT}", f"connect.sid: {SHORT}", f"PHPSESSID={SHORT}", f'["--api-key", "{SHORT}"]',
    f"['--hf-token','{SHORT}']", f'[\\"--password\\", \\"{SHORT}\\"]', f"id_token={SHORT}",
    f"access_token={SHORT}", f"refresh_token: {SHORT}", f"HF_TOKEN={SHORT}", f"api_key={SHORT}", f"apiKey: {SHORT}", f'"api-key": "{SHORT}"',
    f"aws_secret_access_key={SHORT}", f"aws_access_key_id={SHORT}", f"AKIA{SHORT}{SHORT}", f"client_secret={SHORT}", f"private_key: {SHORT}",
    f"password={SHORT}", f'password = "two words {SHORT}"', f"PGPASSWORD={SHORT}", f"passphrase: {SHORT}", f"--api-key {SHORT}",
    f"--hf-token {SHORT}", f"--password '{SHORT}'", f"gho_{SHORT}{SHORT}", f"ghp_{SHORT}{SHORT}", f"github_pat_{SHORT}{SHORT}",
    f"glpat-{SHORT}{SHORT}", f"xoxb-{SHORT}{SHORT}", f"sk-{SHORT}{SHORT}", f"hf_{SHORT}{SHORT}", f"eyJ{SHORT}.eyJ{SHORT}.{SHORT}",
    f"-----BEGIN PRIVATE KEY-----\\n{SHORT}\\n-----END PRIVATE KEY-----", f"https://bob:{SHORT}@files.example/a", f"sent {LONG} on",
])
def test_no_part_of_a_secret_is_shown(line):
    shown = line_to_show(f"the runtime said {line}")
    assert SHORT not in shown and shown.startswith("the runtime said ") and "(hidden)" in shown


@pytest.mark.parametrize("line,shown", [
    ("GET /api/tags?name=bob&x=%20y HTTP/1.1", "GET /api/tags?(hidden) HTTP/1.1"),
    ("Cookie: theme=dark; user=bob", "Cookie: (hidden)"), ("User-Agent: a browser of bob", "User-Agent: (hidden)"),
    ("Invalid header value b'two words'", "Invalid header value (hidden)"),
    ('request: {"model": "a", "messages": [{"content": "dear diary"}]}', "request: (hidden)"),
    ('{"model": "a", "prompt": "dear diary"}', '{"model": "a", "prompt": (hidden)'),
    ("formatted_prompt: dear diary", "formatted_prompt: (hidden)"), ("prompt 'dear diary'", "prompt '(hidden)"),
    ("a <|im_start|>user dear diary", "a <|im_start|>(hidden)"),
])
def test_queries_headers_and_prompts_are_dropped_whole(line, shown):
    assert line_to_show(line) == shown


@pytest.mark.parametrize("line", [
    "2026-12-23 06:55:23,123 WARNING arty-engine.promptdisk the fixed prompt of a:1 is kept", "eos_token = 151645", "tokens: 12",
    "slot print_timing: prompt eval time = 32.5 ms / 12 tokens", "new prompt, n_ctx_slot = 4096", "print_info: EOS token = 151645",
    "llm_load: n_ctx_context: 4096", "the author: bob", "inside: 5", "['--api-key-file', '/state/a.key']", "system_info: n_threads = 8", "loaded a:1 in 3.2s on port 4000", "is it there? yes",
])
def test_lines_that_say_how_the_engine_does_are_shown_whole(line):
    assert line_to_show(line) == line


def test_the_engine_log_never_takes_in_a_query_or_a_header(running, caplog):
    caplog.set_level(logging.DEBUG, logger="arty-engine")
    asked_for, header = "made-up-query", "made-up-header"
    assert asked(running, {"Host": f"{header}.example"}, f"/api/tags?a={asked_for}")[0] == 403
    assert asked(running, {"Host": "localhost", "Origin": f"http://{header}.example"}, f"/api/tags?a={asked_for}")[0] == 403
    assert asked(running, {"Host": "localhost", "Cookie": header}, f"/no/such/route?a={asked_for}")[0] == 404
    with socket.create_connection(running.http.server_address, timeout=WAIT_SECONDS) as connection:
        connection.sendall(f"GET /a?b=c {asked_for} HTTP/1.1\r\n\r\n".encode())
        assert b"400" in connection.recv(MEGABYTE)
    shown = json.dumps(http_json(f"{running.url}/api/logs"))
    assert asked_for not in shown + caplog.text and header not in shown
    assert shown.count("refused GET /api/tags (allowed_hosts, allowed_origins): (hidden)") == 2 and "GET /no/such/route: 404" in shown


def logged(recent: RecentLog, text: str) -> None:
    recent.handle(logging.makeLogRecord({"msg": text, "levelname": "INFO", "name": "x"}))


def test_the_engine_log_keeps_few_bytes_of_many_long_lines(monkeypatch):
    recent = RecentLog()
    for _ in range(500):
        logged(recent, "refused GET /" + "a" * 60000)
    assert len(recent.lines) == 500 and max(map(len, recent.lines)) <= MOST_LINE_CHARS
    monkeypatch.setattr(logs, "MOST_KEPT_BYTES", 10000)
    reader = RecentLogReader(recent)
    for number in range(100):
        logged(recent, "\u00e9 " * 500 + str(number))
    kept = reader.fresh()
    assert 9000 < sum(len(line.encode()) for line in kept) == recent.kept_bytes <= 10000
    assert [line.rsplit(" ", 1)[1] for line in kept] == [str(number) for number in range(100 - len(kept), 100)]


def test_the_rest_of_a_line_that_was_cut_is_not_shown_as_a_line_of_its_own(tmp_path, monkeypatch):
    monkeypatch.setattr(logs, "READ_BYTES", MOST_LINE_CHARS + 100)
    path = tmp_path / "a.log"
    path.write_bytes(b"first " + b"word " * 2000 + b"\nsecond\n")
    reader = LogFileReader(path)
    seen = [line for _ in range(8) for line in reader.fresh()]
    assert len(seen) == 2 and seen[0].startswith("first word") and seen[0].endswith(CUT) and seen[1] == "second"
