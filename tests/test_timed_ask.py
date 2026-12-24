import json
import socket
import threading
import time

import pytest

from arty_engine.timedask import TimedSocket, ask_within

LIMIT_SECONDS, ENOUGH_SECONDS = 0.5, 3
HEAD = b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n"


def whole_question(client) -> bytes:
    with client.makefile("rb") as source:
        lines = list(iter(source.readline, b"\r\n"))
        length = next((int(line.split(b":")[1]) for line in lines if line.lower().startswith(b"content-length:")), 0)
        return b"".join(lines) + b"\r\n" + source.read(length)


@pytest.fixture
def answering():
    listening = socket.create_server(("127.0.0.1", 0))
    is_over = threading.Event()
    asked = []

    def start(at_once: bytes, drop_by_drop: bytes = b"") -> int:
        def answer():
            client, _ = listening.accept()
            with client:
                asked.append(whole_question(client))
                try:
                    client.sendall(at_once)
                    for number in range(len(drop_by_drop)):
                        if is_over.wait(0.05):
                            return
                        client.sendall(drop_by_drop[number:number + 1])
                except OSError:
                    return
        threading.Thread(target=answer, daemon=True).start()
        return listening.getsockname()[1]
    start.asked = asked
    yield start
    is_over.set()
    listening.close()


@pytest.mark.parametrize("at_once, drop_by_drop", [(HEAD, b"x" * 1000), (b"", HEAD + b"x" * 1000), (b"HTTP/1.1 200 OK\r\nX: ", b"x" * 1000)],
                         ids=["body", "status line", "header"])
def test_an_answer_sent_byte_by_byte_ends_at_the_one_deadline(answering, at_once, drop_by_drop):
    port, started = answering(at_once, drop_by_drop), time.monotonic()
    with pytest.raises(TimeoutError):
        ask_within(LIMIT_SECONDS, port, "/", {})
    assert LIMIT_SECONDS <= time.monotonic() - started < ENOUGH_SECONDS


def test_an_answer_over_the_limit_is_refused_and_one_at_the_limit_is_read(answering):
    endless = b"HTTP/1.1 200 OK\r\n\r\n" + b"x" * 5000
    with pytest.raises(ValueError, match="longer than 1000 bytes"):
        ask_within(ENOUGH_SECONDS, answering(endless), "/", {}, most_bytes=1000)
    assert ask_within(ENOUGH_SECONDS, answering(HEAD + b"x" * 1000), "/", {}, most_bytes=1000) == b"x" * 1000


def test_a_question_with_a_body_is_posted_with_its_headers(answering):
    port = answering(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
    assert ask_within(ENOUGH_SECONDS, port, "/v1/some", {"Authorization": "Bearer made-up"}, json.dumps({"a": 1}).encode()) == b"ok"
    sent = answering.asked[0]
    assert sent.startswith(b"POST /v1/some HTTP/1.1\r\n") and b"Authorization: Bearer made-up\r\n" in sent and sent.endswith(b'{"a": 1}')


def test_a_refusal_keeps_its_status(answering):
    with pytest.raises(OSError, match="404") as refusal:
        ask_within(ENOUGH_SECONDS, answering(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n"), "/", {})
    assert refusal.value.code == 404


def test_an_endless_answer_is_only_read_up_to_the_limit(answering):
    port = answering(b"HTTP/1.1 200 OK\r\n\r\n" + b"x" * 5000, b"x" * 1000)
    with pytest.raises(ValueError, match="longer than 1000 bytes"):
        ask_within(ENOUGH_SECONDS, port, "/", {}, most_bytes=1000)


def test_a_question_nobody_reads_ends_at_the_deadline():
    asking, silent = socket.socketpair()
    with asking, silent:
        asking.settimeout(ENOUGH_SECONDS)
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            TimedSocket(asking, started + LIMIT_SECONDS).sendall(b"x" * 50_000_000)
        assert LIMIT_SECONDS <= time.monotonic() - started < ENOUGH_SECONDS
