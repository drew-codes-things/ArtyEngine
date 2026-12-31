import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from arty_engine.config import Config
from arty_engine.server import stop
from engine_harness import RunningEngine
from test_guessahead import wait_until

MODEL = "qwen3:14b"
WAIT_SECONDS = 20
DONE = {"json": {"choices": [{"finish_reason": "stop", "message": {"content": "the whole answer"}}]}}
FIRST_WORD = "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": "half"}, "finish_reason": None}]})
CUT_AT_ONCE, CUT_AFTER_A_WORD = {"cut_sse": []}, {"cut_sse": [FIRST_WORD]}


class SlowRuntime:
    def __init__(self, tmp_path, when_stopped=CUT_AT_ONCE, **settings):
        self.started, self.may_finish = threading.Event(), threading.Event()
        self.when_stopped = when_stopped
        self.running = RunningEngine(tmp_path, {"/v1/chat/completions": self.answer}, default_keep_alive="-1", **settings)
        self.pool = self.running.engine.pool
        self.outcome: dict = {}

    def answer(self, body):
        self.started.set()
        deadline = time.monotonic() + WAIT_SECONDS
        while time.monotonic() < deadline and self.process.returncode is None:
            if self.may_finish.wait(0.02):
                return DONE
        return self.when_stopped

    @property
    def process(self):
        return self.running.launcher.launched[0]

    def ask(self, stream=False) -> threading.Thread:
        body = json.dumps({"model": MODEL, "stream": stream, "messages": [{"role": "user", "content": "hi"}]}).encode()

        def send():
            try:
                with urllib.request.urlopen(urllib.request.Request(f"{self.running.url}/api/chat", body), timeout=WAIT_SECONDS) as response:
                    self.outcome.update(status=response.status, lines=[json.loads(line) for line in response if line.strip()])
            except urllib.error.HTTPError as error:
                self.outcome.update(status=error.code, lines=[json.loads(error.read())])

        asking = threading.Thread(target=send, daemon=True)
        asking.start()
        assert self.started.wait(WAIT_SECONDS)
        return asking

    def runner(self):
        return self.pool.runners[MODEL]

    def has_ended(self) -> bool:
        return self.process.returncode is not None

    def close(self):
        self.may_finish.set()
        self.running.close()


@pytest.fixture
def slow(tmp_path):
    opened = []

    def build(**settings):
        opened.append(SlowRuntime(tmp_path, **settings))
        return opened[-1]
    yield build
    for runtime in opened:
        runtime.close()


def test_by_default_an_unload_waits_for_the_answer_without_a_limit(slow):
    runtime = slow()
    asking = runtime.ask()
    runtime.pool.unload(MODEL)
    assert runtime.runner().unload_requested and runtime.runner().cancel_at is None
    runtime.may_finish.set()
    asking.join(WAIT_SECONDS)
    assert runtime.outcome["lines"][0]["message"]["content"] == "the whole answer"
    wait_until(runtime.has_ended, WAIT_SECONDS)
    assert runtime.pool.loaded() == []


def test_an_answer_done_within_the_limit_is_whole_and_the_model_goes_after_it(slow):
    runtime = slow(drain_seconds=600)
    asking = runtime.ask()
    runtime.pool.unload(MODEL)
    runtime.pool.reap_once()
    assert runtime.process.returncode is None
    runtime.may_finish.set()
    asking.join(WAIT_SECONDS)
    assert runtime.outcome["status"] == 200 and runtime.outcome["lines"][0]["message"]["content"] == "the whole answer"
    wait_until(runtime.has_ended, WAIT_SECONDS)
    assert runtime.pool.loaded() == [] and runtime.process.returncode is not None


def test_an_answer_over_the_limit_is_cancelled_and_not_asked_again(slow):
    runtime = slow(drain_seconds=600)
    asking = runtime.ask()
    runtime.pool.unload(MODEL)
    runtime.runner().cancel_at = time.monotonic()
    runtime.pool.reap_once()
    asking.join(WAIT_SECONDS)
    assert runtime.outcome["status"] == 503 and "was unloaded before this answer was done" in runtime.outcome["lines"][0]["error"]
    assert runtime.pool.loaded() == [] and len(runtime.running.launcher.launched) == 1
    assert runtime.pool.crashes[MODEL] == 0 and runtime.pool.is_rested(MODEL)


def test_a_cancelled_stream_ends_with_an_error_line(slow):
    runtime = slow(drain_seconds=600, when_stopped=CUT_AFTER_A_WORD)
    asking = runtime.ask(stream=True)
    runtime.pool.unload(MODEL)
    runtime.runner().cancel_at = time.monotonic()
    runtime.pool.reap_once()
    asking.join(WAIT_SECONDS)
    lines = runtime.outcome["lines"]
    assert lines[0]["message"]["content"] == "half"
    assert "was unloaded before this answer was done" in lines[-1]["error"]


def test_a_new_request_after_the_unload_takes_the_limit_away(slow):
    runtime = slow(drain_seconds=600)
    runtime.ask()
    runtime.pool.unload(MODEL)
    assert runtime.runner().cancel_at is not None
    model = runtime.running.engine.store.get(MODEL)
    runner, _ = runtime.pool.acquire(model, None)
    assert runner is runtime.runner() and runner.cancel_at is None
    runtime.pool.release(runner, None)


def test_a_cancelled_model_does_not_count_as_a_crash_for_the_load_that_waited_for_it(slow):
    runtime = slow(drain_seconds=600)
    runtime.ask()
    runtime.runner().cancelled = True
    runtime.process.terminate()
    runtime.pool._retire(MODEL)
    assert runtime.pool.crashes[MODEL] == 0 and runtime.pool.loaded() == []


def test_a_model_going_to_sleep_never_gets_a_limit(slow):
    runtime = slow(drain_seconds=600)
    runtime.ask()
    runtime.pool.unload_runner(runtime.runner())
    assert runtime.runner().unload_requested and runtime.runner().cancel_at is None


def stop_in_background(runtime) -> threading.Thread:
    runtime.running.http.shutdown()
    stopping = threading.Thread(target=stop, args=(runtime.running.engine, runtime.running.http), daemon=True)
    stopping.start()
    return stopping


def test_stopping_the_engine_lets_the_answer_finish(slow):
    runtime = slow(drain_seconds=WAIT_SECONDS)
    asking = runtime.ask()
    stopping = stop_in_background(runtime)
    time.sleep(0.3)
    assert runtime.process.returncode is None and stopping.is_alive()
    runtime.may_finish.set()
    stopping.join(WAIT_SECONDS)
    asking.join(WAIT_SECONDS)
    assert runtime.outcome["lines"][0]["message"]["content"] == "the whole answer"
    assert runtime.process.returncode is not None and not stopping.is_alive()


def test_stopping_the_engine_cancels_what_is_left_after_the_limit(slow):
    runtime = slow(drain_seconds=1)
    asking = runtime.ask()
    stop_in_background(runtime).join(WAIT_SECONDS)
    asking.join(WAIT_SECONDS)
    assert runtime.outcome["status"] == 503 and runtime.process.returncode is not None


def test_by_default_stopping_the_engine_does_not_wait(slow, monkeypatch):
    runtime = slow()
    monkeypatch.setattr(runtime.pool, "drain", lambda seconds: pytest.fail("drained without drain_seconds"))
    runtime.ask()
    stop(runtime.running.engine, runtime.running.http)
    assert runtime.process.returncode is not None


def test_a_second_stop_signal_while_waiting_still_stops_the_runtimes(slow, monkeypatch):
    runtime = slow(drain_seconds=WAIT_SECONDS)

    def interrupted(seconds):
        raise SystemExit(0)

    runtime.ask()
    monkeypatch.setattr(runtime.pool, "drain", interrupted)
    runtime.running.http.shutdown()
    with pytest.raises(SystemExit):
        stop(runtime.running.engine, runtime.running.http)
    assert runtime.process.returncode is not None


@pytest.mark.parametrize("value", [-1, 1.5, "10", True])
def test_the_limit_must_be_a_whole_number(value):
    with pytest.raises(ValueError, match="drain_seconds"):
        Config(drain_seconds=value)
