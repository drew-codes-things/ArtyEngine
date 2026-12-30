import json
import urllib.error
import urllib.request

import pytest

from arty_engine import guessahead
from arty_engine.extras import CHOICES_FILE
from arty_engine.keys import hash_of
from arty_engine.runner import EXCUSED_DEATHS_SECONDS, FOREVER, MOST_EXCUSED_DEATHS, UNRESTRICTED
from arty_engine.turns import BACKGROUND, Turn
from engine_harness import RunningEngine
from test_draft_pair import DRAFT, WINS, timings, with_a_driver
from test_extras import MODEL, extras_on, folders_need_no_sync, new_files_are_closed_to_others
from test_guess_types import TypedLauncher
from test_guessahead import fake_runtimes_that_stop_at_once, fake_the_machine, runtime_binary, wait_until
from test_runtime_test import EXTRA, NORMAL, RUNTIME, TwoRuntimes, clock

__all__ = ["clock", "fake_runtimes_that_stop_at_once", "folders_need_no_sync", "new_files_are_closed_to_others"]

pytestmark = [pytest.mark.usefixtures("fake_runtimes_that_stop_at_once"), pytest.mark.time_limit(90)]

PLAIN, MANAGER = "made-up-plain-key", "made-up-manager-key"
KEYS = {"plain": {"hash": hash_of(PLAIN)}, "manager": {"hash": hash_of(MANAGER), "manage": True}}
DEADLY = "a request that ends the runtime"
HELLO = [{"role": "user", "content": "hi"}]
BROKEN_PICTURE = [{"role": "user", "content": "hi", "images": ["bm90IGEgcGljdHVyZQ=="]}]
LOAD_OPTIONS = [{"num_batch": 256}, {"num_ctx": 2048}, {"num_gpu": 5}, {"num_gpu": 0}, {"num_thread": 1}, {"main_gpu": 0},
                {"use_mmap": False}, {"use_mlock": True}, {"numa": True}, {"low_vram": True}, {"num_batch": 256, "num_ctx": 2048}]
REQUESTS = [*({"options": options} for options in LOAD_OPTIONS), {"keep_alive": 0}, {"keep_alive": "1h"}, {"model": "missing:1b"},
            {"model": MODEL.upper()}, {"messages": BROKEN_PICTURE}, {"messages": []}, {"messages": [], "keep_alive": 0}]
ROUTES = ["/api/chat", "/v1/chat/completions"]


def ask(running, body: dict, key: str = PLAIN, path: str = "/api/chat") -> int:
    request = urllib.request.Request(f"{running.url}{path}", data=json.dumps({"model": MODEL, "messages": HELLO, "stream": False, **body}).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            response.read()
            return response.status
    except urllib.error.HTTPError as error:
        return error.code


def dies_when_told_to(launcher):
    answer = launcher.answer

    def answer_or_die(kind, body):
        if DEADLY in json.dumps(body) and kind not in (NORMAL, ""):
            launcher.launched[-1].returncode = 139
            raise ConnectionAbortedError("the runtime died")
        return answer(kind, body)
    launcher.answer = answer_or_die


@pytest.fixture
def engine(tmp_path):
    running = RunningEngine(tmp_path, {}, auto_ctx=False, extra_runtimes=True, api_keys=KEYS, default_keep_alive="-1",
                            runner_binary=str(runtime_binary(tmp_path)))
    fake_the_machine(running.engine.pool)
    with_a_driver(running.engine.pool)
    yield running
    running.close()


@pytest.fixture
def with_a_runtime(engine, tmp_path, clock):
    pool = engine.engine.pool
    pool.launcher = pool.extra_launcher = TwoRuntimes(clock)
    pool.extras = extras_on(tmp_path)
    pool.extras.install(RUNTIME, True)
    assert ask(engine, {"action": "measure", "id": RUNTIME}, MANAGER, "/api/extra-runtimes") == 200
    assert ask(engine, {}) == 200 and runs_on(pool) == RUNTIME
    wait_until(lambda: not pool.runners[MODEL].in_flight)
    return engine


@pytest.fixture
def with_a_pair(engine):
    engine.engine.pool.launcher = TypedLauncher(WINS)
    assert ask(engine, {"draft": DRAFT}, MANAGER, "/api/guess-test") == 200
    assert ask(engine, {}) == 200 and uses_the_pair(engine.engine.pool)
    wait_until(lambda: not engine.engine.pool.runners[MODEL].in_flight)
    return engine


def runs_on(pool) -> str:
    return pool.runners[MODEL].plan.runtime_name


def uses_the_pair(pool) -> bool:
    return pool.runners[MODEL].plan.guess.draft == DRAFT


def kept(tmp_path) -> dict:
    files = [tmp_path / "state" / name for name in (CHOICES_FILE, "guess_ahead.json", "tuning.json")]
    return {file.name: file.read_bytes() for file in files if file.exists()}


@pytest.mark.parametrize("path", ROUTES)
@pytest.mark.parametrize("body", REQUESTS, ids=json.dumps)
def test_a_request_never_changes_which_runtime_was_measured_faster(with_a_runtime, tmp_path, body, path):
    before = kept(tmp_path)
    ask(with_a_runtime, body, path=path)
    assert kept(tmp_path) == before and ask(with_a_runtime, {}) == 200 and runs_on(with_a_runtime.engine.pool) == RUNTIME


@pytest.mark.parametrize("path", ROUTES)
@pytest.mark.parametrize("body", REQUESTS, ids=json.dumps)
def test_a_request_never_changes_which_pair_was_measured_faster(with_a_pair, tmp_path, body, path):
    before = kept(tmp_path)
    ask(with_a_pair, body, path=path)
    assert kept(tmp_path) == before and ask(with_a_pair, {}) == 200 and uses_the_pair(with_a_pair.engine.pool)


@pytest.mark.parametrize("key, stays", [(PLAIN, True), (MANAGER, False)])
def test_a_request_that_ends_the_extra_runtime_is_answered_and_only_a_managing_key_sends_the_model_back(with_a_runtime, tmp_path, key, stays):
    pool, before = with_a_runtime.engine.pool, kept(tmp_path)
    dies_when_told_to(pool.launcher)
    assert ask(with_a_runtime, {"messages": [{"role": "user", "content": DEADLY}]}, key) == 200
    assert pool.launcher.kinds[-2:] == [EXTRA, NORMAL] and (kept(tmp_path) == before) is stays
    assert ask(with_a_runtime, {}) == 200 and (runs_on(pool) == RUNTIME) is stays


@pytest.mark.parametrize("key, stays", [(PLAIN, True), (MANAGER, False)])
def test_a_request_that_ends_the_pair_is_answered_and_only_a_managing_key_puts_the_pair_off(with_a_pair, tmp_path, key, stays):
    pool, before = with_a_pair.engine.pool, kept(tmp_path)
    dies_when_told_to(pool.launcher)
    assert ask(with_a_pair, {"messages": [{"role": "user", "content": DEADLY}]}, key) == 200
    assert not uses_the_pair(pool) and (kept(tmp_path) == before) is stays
    assert ask(with_a_pair, {}) == 200 and uses_the_pair(pool) is stays


def test_the_watch_does_not_blame_a_pair_that_died_during_a_restricted_request(with_a_pair, tmp_path):
    pool, before = with_a_pair.engine.pool, kept(tmp_path)
    runner = pool.runners[MODEL]
    with pool.asked_by(runner, "plain"):
        runner.process.returncode = 139
        pool.reap_once()
    assert MODEL not in pool.runners and kept(tmp_path) == before


def dies(pool, runner) -> None:
    runner.process.returncode = 139
    pool.reap_once()


@pytest.mark.parametrize("hang_up", [ConnectionResetError, BrokenPipeError, TimeoutError])
@pytest.mark.parametrize("holder, stays", [("plain", True), (UNRESTRICTED, False)])
def test_a_pair_that_dies_just_after_a_client_hung_up_is_only_blamed_when_nothing_restricted_asked(with_a_pair, tmp_path, hang_up, holder, stays):
    pool, before = with_a_pair.engine.pool, kept(tmp_path)
    runner = pool.runners[MODEL]
    with pytest.raises(hang_up), pool.asked_by(runner, holder):
        raise hang_up("the client went away")
    dies(pool, runner)
    assert MODEL not in pool.runners and (kept(tmp_path) == before) is stays


def test_an_extra_runtime_that_dies_just_after_a_restricted_client_hung_up_stays_chosen(with_a_runtime, tmp_path):
    pool, before = with_a_runtime.engine.pool, kept(tmp_path)
    runner = pool.runners[MODEL]
    with pytest.raises(ConnectionResetError), pool.asked_by(runner, "plain"):
        raise ConnectionResetError("the client went away")
    runner.process.returncode = 139
    assert pool.drop_if_dead(runner) and kept(tmp_path) == before


@pytest.mark.parametrize("holder, stays", [("plain", True), (UNRESTRICTED, False)])
def test_a_pair_that_dies_just_after_an_answer_was_stopped_for_another_request(with_a_pair, tmp_path, holder, stays):
    engine, before = with_a_pair.engine, kept(tmp_path)
    runner, turn = engine.pool.runners[MODEL], Turn(BACKGROUND)
    engine.with_runner(runner.plan.model, {}, FOREVER, lambda *_: turn.stop(), prefer_loaded=True, turn=turn, holder=holder)
    dies(engine.pool, runner)
    assert (kept(tmp_path) == before) is stays


@pytest.mark.parametrize("key, stays", [(PLAIN, True), (MANAGER, False)])
def test_a_pair_that_dies_in_the_middle_of_a_text_that_is_passed_on(with_a_pair, tmp_path, key, stays):
    pool, before = with_a_pair.engine.pool, kept(tmp_path)
    runner = pool.runners[MODEL]
    runner.process.server.replies["/completion"] = {"cut_sse": ['data: {"content": "fi"}']}
    assert ask(with_a_pair, {"prompt": "hi", "stream": True}, key, "/completion") == 200
    wait_until(lambda: not runner.in_flight)
    dies(pool, runner)
    assert (kept(tmp_path) == before) is stays


@pytest.mark.parametrize("path", ["/props", "/slots", "/lora-adapters", "/metrics"])
@pytest.mark.parametrize("key, stays", [(PLAIN, True), (MANAGER, False)])
def test_a_pair_that_dies_while_it_is_asked_how_it_is(with_a_pair, tmp_path, path, key, stays):
    pool, before = with_a_pair.engine.pool, kept(tmp_path)
    runner = pool.runners[MODEL]

    def answer_and_die(body):
        dies(pool, runner)
        return {"json": {}}
    runner.process.server.replies[path] = answer_and_die
    request = urllib.request.Request(f"{with_a_pair.url}{path}?model={MODEL}", headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        response.read()
    assert MODEL not in pool.runners and (kept(tmp_path) == before) is stays


@pytest.mark.parametrize("key, stays", [(PLAIN, True), (MANAGER, False)])
def test_only_answers_to_a_managing_key_count_when_a_pair_is_judged_by_its_speed(with_a_pair, tmp_path, key, stays):
    pool, before = with_a_pair.engine.pool, kept(tmp_path)
    pool.launcher.answer = lambda kind, body: {"json": {"choices": [{"finish_reason": "stop", "message": {"content": "fine"}}],
                                                        "timings": timings()}}
    for _ in range(guessahead.JUDGED_REPLIES):
        assert ask(with_a_pair, {}, key) == 200
    if not stays:
        wait_until(lambda: not pool.holds(MODEL))
    assert (kept(tmp_path) == before) is stays


def leaves_early(pool, holder="plain") -> None:
    with pytest.raises(ConnectionResetError), pool.asked_by(pool.runners[MODEL], holder):
        raise ConnectionResetError("the client went away")


def test_a_pair_that_got_slow_is_put_off_though_a_restricted_client_left_early(with_a_pair, tmp_path):
    pool, before = with_a_pair.engine.pool, kept(tmp_path)
    pool.launcher.answer = lambda kind, body: {"json": {"choices": [{"finish_reason": "stop", "message": {"content": "fine"}}],
                                                        "timings": timings()}}
    leaves_early(pool)
    for _ in range(guessahead.JUDGED_REPLIES):
        assert ask(with_a_pair, {}, MANAGER) == 200
    wait_until(lambda: not pool.holds(MODEL))
    assert kept(tmp_path) != before


@pytest.mark.parametrize("is_whole_answer", [True, False])
def test_a_whole_answer_after_a_restricted_client_left_makes_the_next_death_count(with_a_pair, tmp_path, is_whole_answer):
    pool, before = with_a_pair.engine.pool, kept(tmp_path)
    runner = pool.runners[MODEL]
    leaves_early(pool)
    if is_whole_answer:
        assert ask(with_a_pair, {}, MANAGER) == 200
        wait_until(lambda: not runner.in_flight)
    else:
        with pool.asked_by(runner, UNRESTRICTED):
            pass
    dies(pool, runner)
    assert (kept(tmp_path) != before) is is_whole_answer


def test_an_answer_of_the_owner_that_was_stopped_proves_nothing(with_a_pair, tmp_path):
    pool, before = with_a_pair.engine.pool, kept(tmp_path)
    leaves_early(pool)
    with pool.asked_by(pool.runners[MODEL], UNRESTRICTED, lambda: True):
        pass
    dies(pool, pool.runners[MODEL])
    assert kept(tmp_path) == before


def sends(content_type: str, *headers, body: bytes) -> dict:
    def answer(handler):
        handler.send_response(200)
        for name, value in (("Content-Type", content_type), *headers):
            handler.send_header(name, value)
        handler.end_headers()
        handler.wfile.write(body)
    return {"by_hand": answer}


def chunk(text: str) -> bytes:
    return f"{len(text):x}\r\n{text}\r\n".encode()


CHAT, OPENAI_CHAT, OPENAI_TEXT = "/api/chat", "/v1/chat/completions", "/v1/completions"
MESSAGES, RESPONSES, TEXT, INFILL, GENERATE = "/v1/messages", "/v1/responses", "/completion", "/infill", "/api/generate"
PIECE, LAST_PIECE = 'data: {"content": "fi"}', 'data: {"content": "", "stop": true}'
CHAT_PIECE = 'data: {"choices": [{"index": 0, "delta": {"content": "fi"}}]}'
FAILED = 'data: {"error": {"message": "it broke"}}'
JSON, EVENTS, CHUNKED = "application/json", "text/event-stream", ("Transfer-Encoding", "chunked")
STREAMED = {"stream": True, "prompt": "hi"}
RAW = {"prompt": "hi", "raw": True}
CUT_ANSWERS = {
    "text cut": (TEXT, STREAMED, TEXT, {"cut_sse": [PIECE]}),
    "messages cut": (MESSAGES, STREAMED, MESSAGES, {"cut_sse": ['data: {"type": "message_start"}']}),
    "responses cut": (RESPONSES, STREAMED, RESPONSES, {"cut_sse": ['data: {"type": "response.created"}']}),
    "text cut between chunks": (TEXT, STREAMED, TEXT, sends(EVENTS, CHUNKED, body=chunk(f"{PIECE}\n\n"))),
    "text cut inside a chunk": (TEXT, STREAMED, TEXT, sends(EVENTS, CHUNKED, body=b"99\r\n" + PIECE.encode())),
    "text cut with empty errors": (TEXT, STREAMED, TEXT, {"cut_sse": ['data: {"content": "fi", "error": null}']}),
    "text failed": (TEXT, STREAMED, TEXT, {"cut_sse": [PIECE, FAILED]}),
    "text failed after its last event": (TEXT, STREAMED, TEXT, {"cut_sse": [LAST_PIECE, FAILED]}),
    "messages failed": (MESSAGES, STREAMED, MESSAGES, {"cut_sse": ['data: {"type": "message_start"}', 'data: {"type": "error"}']}),
    "responses failed": (RESPONSES, STREAMED, RESPONSES, {"cut_sse": ['data: {"type": "response.failed", "response": {}}']}),
    "plain text cut": (TEXT, {"prompt": "hi"}, TEXT, sends(JSON, body=b'{"content": "fi')),
    "plain text shorter than said": (TEXT, {"prompt": "hi"}, TEXT, sends(JSON, ("Content-Length", "99"), body=b'{"content": "fi"}')),
    "plain responses failed": (RESPONSES, {"input": "hi"}, RESPONSES, {"json": {"status": "failed", "error": {"message": "it broke"}}}),
    "chat cut": (CHAT, {"stream": True}, OPENAI_CHAT, {"cut_sse": [CHAT_PIECE]}),
    "chat failed": (CHAT, {"stream": True}, OPENAI_CHAT, {"cut_sse": [CHAT_PIECE, FAILED]}),
    "chat cut between chunks": (CHAT, {"stream": True}, OPENAI_CHAT, sends(EVENTS, CHUNKED, body=chunk(f"{CHAT_PIECE}\n\n"))),
    "plain chat cut": (CHAT, {}, OPENAI_CHAT, sends(JSON, body=b'{"choices": [')),
    "plain chat cut inside a letter": (CHAT, {}, OPENAI_CHAT, sends(JSON, body='{"choices": "\u00fc'.encode()[:-1])),
    "raw text cut": (GENERATE, {**RAW, "stream": True}, TEXT, {"cut_sse": [PIECE]}),
    "relayed chat cut": (OPENAI_CHAT, {"stream": True}, OPENAI_CHAT, {"cut_sse": [CHAT_PIECE]}),
    "relayed chat failed": (OPENAI_CHAT, {"stream": True}, OPENAI_CHAT, {"cut_sse": [CHAT_PIECE, FAILED]}),
    "relayed plain chat cut": (OPENAI_CHAT, {}, OPENAI_CHAT, sends(JSON, body=b'{"choices": [')),
    "relayed text cut": (OPENAI_TEXT, STREAMED, OPENAI_TEXT, {"cut_sse": [PIECE]}),
    "relayed text empty": (OPENAI_TEXT, {"prompt": "hi"}, OPENAI_TEXT, sends(JSON, body=b"")),
    "infill cut": (INFILL, {**STREAMED, "input_prefix": "a", "input_suffix": "b"}, INFILL, {"cut_sse": [PIECE]}),
}
WHOLE_ANSWERS = {
    "text": (TEXT, STREAMED, TEXT, {"cut_sse": [PIECE, LAST_PIECE]}),
    "text in chunks": (TEXT, STREAMED, TEXT, sends(EVENTS, CHUNKED, body=chunk(f"{PIECE}\n\n{LAST_PIECE}\n\n") + b"0\r\n\r\n")),
    "messages": (MESSAGES, STREAMED, MESSAGES, {"cut_sse": ['data: {"type": "message_stop"}']}),
    "responses at the limit": (RESPONSES, STREAMED, RESPONSES, {"cut_sse": ['data: {"type": "response.incomplete"}']}),
    "plain responses": (RESPONSES, {"input": "hi"}, RESPONSES, {"json": {"status": "completed", "error": None}}),
    "raw text": (GENERATE, {**RAW, "stream": True}, TEXT, {"cut_sse": [PIECE, LAST_PIECE]}),
}


def ends_as(running, way: tuple, key: str) -> None:
    path, body, asked_path, reply = way
    runner = running.engine.pool.runners[MODEL]
    runner.process.server.replies[asked_path] = reply
    ask(running, body, key, path)
    wait_until(lambda: not runner.in_flight)


@pytest.mark.parametrize("way", CUT_ANSWERS)
def test_an_answer_of_the_owner_without_its_end_proves_nothing(with_a_pair, tmp_path, way):
    pool, before = with_a_pair.engine.pool, kept(tmp_path)
    runner = pool.runners[MODEL]
    leaves_early(pool)
    ends_as(with_a_pair, CUT_ANSWERS[way], MANAGER)
    dies(pool, runner)
    assert kept(tmp_path) == before


@pytest.mark.parametrize("way", CUT_ANSWERS)
def test_a_restricted_answer_without_its_end_may_have_broken_the_pair_though_it_is_healthy(with_a_pair, way):
    pool = with_a_pair.engine.pool
    runner = pool.runners[MODEL]
    ends_as(with_a_pair, CUT_ANSWERS[way], PLAIN)
    assert pool.answers(runner) and runner.was_left_by_a_restricted_key


@pytest.mark.parametrize("way", WHOLE_ANSWERS)
def test_every_whole_answer_of_the_owner_makes_the_next_death_count(with_a_pair, tmp_path, way):
    pool, before = with_a_pair.engine.pool, kept(tmp_path)
    runner = pool.runners[MODEL]
    ends_as(with_a_pair, WHOLE_ANSWERS[way], PLAIN)
    assert not runner.may_be_broken_by_a_restricted_key
    leaves_early(pool)
    ends_as(with_a_pair, WHOLE_ANSWERS[way], MANAGER)
    dies(pool, runner)
    assert kept(tmp_path) != before


@pytest.mark.parametrize("path, body", [(CHAT, {"messages": []}), ("/tokenize", {"content": "hi"})])
def test_a_request_of_the_owner_that_the_model_did_not_answer_proves_nothing(with_a_pair, tmp_path, path, body):
    pool, before = with_a_pair.engine.pool, kept(tmp_path)
    runner = pool.runners[MODEL]
    runner.process.server.replies["/tokenize"] = {"json": {"tokens": [1]}}
    leaves_early(pool)
    assert ask(with_a_pair, body, MANAGER, path) == 200
    wait_until(lambda: not runner.in_flight)
    dies(pool, runner)
    assert kept(tmp_path) == before


@pytest.mark.parametrize("is_beside_a_restricted_request", [True, False])
def test_a_cut_answer_of_the_owner_only_excuses_the_pair_beside_a_restricted_request(with_a_pair, is_beside_a_restricted_request):
    pool = with_a_pair.engine.pool
    runner = pool.runners[MODEL]
    with pool.asked_by(runner, "plain" if is_beside_a_restricted_request else UNRESTRICTED):
        ends_as(with_a_pair, CUT_ANSWERS["text cut"], MANAGER)
    assert runner.was_left_by_a_restricted_key is is_beside_a_restricted_request


@pytest.mark.parametrize("still_answers", [True, False])
def test_a_failed_restricted_request_counts_as_harmless_only_while_the_runtime_answers(with_a_pair, tmp_path, still_answers):
    pool, before = with_a_pair.engine.pool, kept(tmp_path)
    runner = pool.runners[MODEL]
    runner.process.server.loading = not still_answers
    with pytest.raises(ValueError), pool.asked_by(runner, "plain"):
        raise ValueError("the request was refused")
    dies(pool, runner)
    assert (kept(tmp_path) != before) is still_answers


def dies_for_the_owner_after_a_restricted_client_left(running) -> None:
    pool = running.engine.pool
    assert ask(running, {}, MANAGER) == 200
    wait_until(lambda: not pool.runners[MODEL].in_flight)
    leaves_early(pool)
    assert ask(running, {"messages": [{"role": "user", "content": DEADLY}]}, MANAGER) == 200
    wait_until(lambda: not pool.runners[MODEL].in_flight)
    pool.unload(MODEL)


@pytest.mark.parametrize("measured", ["with_a_pair", "with_a_runtime"])
def test_the_third_death_within_an_hour_counts_though_a_restricted_client_always_left_first(request, tmp_path, measured):
    running = request.getfixturevalue(measured)
    pool, before = running.engine.pool, kept(tmp_path)
    dies_when_told_to(pool.launcher)
    for _ in range(MOST_EXCUSED_DEATHS):
        dies_for_the_owner_after_a_restricted_client_left(running)
        assert kept(tmp_path) == before
    dies_for_the_owner_after_a_restricted_client_left(running)
    assert kept(tmp_path) != before


def test_deaths_more_than_an_hour_apart_are_all_excused(with_a_pair, tmp_path):
    pool, before = with_a_pair.engine.pool, kept(tmp_path)
    dies_when_told_to(pool.launcher)
    for _ in range(MOST_EXCUSED_DEATHS + 1):
        dies_for_the_owner_after_a_restricted_client_left(with_a_pair)
        pool.excused_deaths[MODEL] = {pid: died_at - EXCUSED_DEATHS_SECONDS for pid, died_at in pool.excused_deaths[MODEL].items()}
    assert kept(tmp_path) == before


def test_no_number_of_deaths_counts_while_a_restricted_request_is_answered(with_a_pair, tmp_path):
    pool, before = with_a_pair.engine.pool, kept(tmp_path)
    dies_when_told_to(pool.launcher)
    for _ in range(MOST_EXCUSED_DEATHS + 1):
        assert ask(with_a_pair, {}) == 200 and uses_the_pair(pool)
        assert ask(with_a_pair, {"messages": [{"role": "user", "content": DEADLY}]}) == 200
        wait_until(lambda: not pool.runners[MODEL].in_flight)
        pool.unload(MODEL)
    assert kept(tmp_path) == before and not pool.excused_deaths


def test_one_death_that_ends_two_requests_of_the_owner_is_one_death(with_a_pair, tmp_path):
    pool, before = with_a_pair.engine.pool, kept(tmp_path)
    runner = pool.runners[MODEL]
    leaves_early(pool)
    runner.process.returncode = 139
    for _ in range(MOST_EXCUSED_DEATHS + 1):
        assert pool.drop_if_dead(runner, UNRESTRICTED)
    assert kept(tmp_path) == before


def test_a_death_for_the_owner_beside_a_restricted_request_is_always_excused(with_a_pair, tmp_path):
    pool, before = with_a_pair.engine.pool, kept(tmp_path)
    runner = pool.runners[MODEL]
    with pool.asked_by(runner, "plain"):
        for pid in range(MOST_EXCUSED_DEATHS):
            runner.process.pid, runner.process.returncode = pid, 139
            assert pool.drop_if_dead(runner, UNRESTRICTED)
    assert kept(tmp_path) == before and not pool.excused_deaths


def test_a_stopped_request_that_also_failed_may_have_broken_the_pair(with_a_pair, tmp_path):
    pool, before = with_a_pair.engine.pool, kept(tmp_path)
    with pytest.raises(ValueError), pool.asked_by(pool.runners[MODEL], "plain", lambda: True):
        raise ValueError("the answer made no sense")
    dies(pool, pool.runners[MODEL])
    assert kept(tmp_path) == before


def test_a_refused_request_does_not_keep_later_failures_from_counting(with_a_pair):
    pool = with_a_pair.engine.pool
    answer = pool.launcher.answer
    pool.launcher.answer = lambda kind, body: {"error": "bad request"} if DEADLY in json.dumps(body) else answer(kind, body)
    assert ask(with_a_pair, {"messages": [{"role": "user", "content": DEADLY}]}) >= 400
    assert not pool.runners[MODEL].may_be_broken_by_a_restricted_key
