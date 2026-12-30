import json
import logging
import os
import threading
import urllib.request

import pytest

from arty_engine import cli, guessahead, guesstest
from arty_engine.backend import Backend
from arty_engine.gpu import GpuMemory
from arty_engine.remote import RemoteModel
from arty_engine.runner import FOREVER, LoadTestRefused, RunnerPool
from engine_harness import RunningEngine, error_of, http_json
from fake_runner import FakeProcess
from fake_store import QWEN3, add_model
from test_extras import extras_on, folders_need_no_sync, new_files_are_closed_to_others
from test_guess_types import EQUAL, TypedLauncher, launched_types, type_of
from test_guessahead import (HELP, MODEL, fake_runtimes_that_stop_at_once, fake_the_machine, make_pool, runtime_binary,
                             wait_until)
from test_rpc import Listener

__all__ = ["fake_runtimes_that_stop_at_once", "folders_need_no_sync", "new_files_are_closed_to_others"]

pytestmark = pytest.mark.usefixtures("fake_runtimes_that_stop_at_once")

DRAFT = "untemplated:latest"
RUNTIME = "extra-1"
PAIR = "draft-simple"
WINS = {PAIR: 14.0, "ngram-mod": EQUAL}
SHORT_CHAT = [{"role": "user", "content": "hi"}]


def with_a_driver(pool, driver="590.10"):
    pool.guesses.read_driver = lambda backend: driver
    return pool


def pair_pool(tmp_path, launcher=None, **settings):
    pool, _ = make_pool(tmp_path, **settings)
    pool.launcher = launcher or TypedLauncher(WINS)
    return with_a_driver(pool), pool.launcher


def compare(pool, draft=DRAFT, types=None):
    return guesstest.measure(pool, pool.store.get(MODEL), types, draft=pool.store.get(draft))


def start(pool, ctx=None):
    runner, _ = pool.acquire(pool.store.get(MODEL), ctx)
    pool.release(runner, FOREVER)
    return runner


def load(pool, ctx=None):
    runner = start(pool, ctx)
    pool.unload(MODEL)
    return runner


def uses_the_pair(runner) -> bool:
    arguments = runner.process.arguments
    return "--model-draft" in arguments and type_of(arguments) == PAIR


def test_a_pair_that_wins_is_used_from_then_on(tmp_path):
    pool, launcher = pair_pool(tmp_path)
    assert not uses_the_pair(load(pool))
    result = compare(pool)
    assert result["recorded"] and result["helps"] and result["draft"] == DRAFT and launched_types(launcher)[1:] == ["", "ngram-mod", PAIR] * 6
    runner = load(pool)
    arguments = runner.process.arguments
    assert uses_the_pair(runner) and arguments[arguments.index("--model-draft") + 1] == str(pool.store.get(DRAFT).model_path)
    assert runner.plan.guess.describe() == {"setting": "auto", "on": True, "why": result["why"], "draft": DRAFT}
    assert pool.guesses.describe()[MODEL]["measurement"]["draft"] == DRAFT
    assert uses_the_pair(load(pair_pool(tmp_path)[0]))


def test_the_second_request_uses_the_running_pair_and_its_memory_is_counted(tmp_path):
    pool, _ = pair_pool(tmp_path)
    alone_mb = load(pool).estimate_mb
    compare(pool)
    runner = start(pool)
    assert runner.estimate_mb > alone_mb and start(pool) is runner and runner.slots == 1


@pytest.mark.parametrize("launcher, why", [
    (TypedLauncher({PAIR: EQUAL, "ngram-mod": EQUAL}, thinking=EQUAL), "it needs +10%"),
    (TypedLauncher(WINS, changed_text={PAIR: "Rewrite"}), "not the same or failed for text rewrite"),
    (TypedLauncher(WINS, failing=(PAIR,)), "the runtime failed with it"),
], ids=["a tie", "another answer", "does not start"])
def test_a_pair_that_does_not_win_stays_off(tmp_path, launcher, why):
    launcher.launched.clear()
    pool, _ = pair_pool(tmp_path, launcher)
    result = compare(pool, types=[PAIR])
    assert not result["helps"] and why in result["why"]
    runner = load(pool)
    assert not uses_the_pair(runner) and why in runner.plan.guess.why


class NoisyLauncher(TypedLauncher):
    def answer(self, kind, body):
        reply = super().answer(kind, body)
        if kind:
            runs = [process for process in self.launched if type_of(process.arguments)]
            reply["json"]["timings"]["predicted_per_second"] = (11.5, 11.5, 14.0)[len(runs) % 3]
        return reply


def test_a_gain_smaller_than_the_spread_of_the_runs_does_not_count(tmp_path):
    pool, _ = pair_pool(tmp_path, NoisyLauncher())
    result = compare(pool, types=[PAIR])
    assert result["kinds"]["code edit"]["gain"] == 0.15 and result["kinds"]["code edit"]["spread"] > 0.2
    assert not result["helps"] and "above the spread" in result["why"] and not uses_the_pair(load(pool))


def replace_the_draft(pool, monkeypatch):
    add_model(pool.store.roots[-1], "untemplated", "latest", {**QWEN3, "general.file_type": 7}, {"blk.0.w": (12, 12)})


def touch_the_draft(pool, monkeypatch):
    os.utime(pool.store.get(DRAFT).model_path, ns=(1, 1))


def remove_the_draft(pool, monkeypatch):
    pool.guesses.find_model = lambda name: None


def touch_the_model(pool, monkeypatch):
    os.utime(pool.store.get(MODEL).model_path, ns=(1, 1))


def change_the_card(pool, monkeypatch):
    pool.guesses.cards = ["another card"]


@pytest.mark.parametrize("change, named", [
    (replace_the_draft, "the draft model and the "), (touch_the_draft, "the draft model file changed"), (remove_the_draft, "no longer installed"),
    (touch_the_model, "model file"), (change_the_card, "card"),
    (lambda pool, monkeypatch: with_a_driver(pool, "600.1"), "driver"),
    (lambda pool, monkeypatch: monkeypatch.setattr(guessahead, "VERSION", "99"), "engine version"),
])
def test_a_change_of_what_it_was_measured_for_switches_it_off(tmp_path, monkeypatch, change, named):
    pool, _ = pair_pool(tmp_path)
    compare(pool)
    change(pool, monkeypatch)
    runner = load(pool)
    assert not uses_the_pair(runner) and named in runner.plan.guess.why


def test_another_context_runs_without_the_pair(tmp_path):
    pool, _ = pair_pool(tmp_path)
    compare(pool)
    runner = load(pool, 2048)
    assert not uses_the_pair(runner) and "void because the context changed" in runner.plan.guess.why
    assert uses_the_pair(load(pool))


def test_a_pair_is_not_measured_on_the_processor(tmp_path):
    pool, launcher = pair_pool(tmp_path)
    pool.backend = pool.guesses.backend = Backend("cpu", "an example", pool.backend.runner_binary, ())
    with pytest.raises(LoadTestRefused, match="not used for a load on the processor"):
        compare(pool)
    assert not launcher.launched and pool.guesses.records.all() == {}


def test_a_load_on_the_processor_runs_without_the_pair(tmp_path):
    pool, _ = pair_pool(tmp_path)
    compare(pool)
    runner, _ = pool.acquire(pool.store.get(MODEL), None, cpu_only=True)
    assert not uses_the_pair(runner) and runner.plan.guess.why == guessahead.NOT_FOR_THE_PROCESSOR
    pool.release(runner, FOREVER)
    pool.unload(MODEL)
    assert uses_the_pair(load(pool))


def on_an_extra_runtime(pool, tmp_path, monkeypatch):
    monkeypatch.setattr(RunnerPool, "_is_measured_for", lambda pool, plan: True)
    pool.extras = extras_on(tmp_path)
    pool.extras.install(RUNTIME, True)
    pool.extras.use(RUNTIME, pool.store.get(MODEL))


def test_a_pair_is_not_measured_for_a_model_on_an_extra_runtime(tmp_path, monkeypatch):
    pool, launcher = pair_pool(tmp_path)
    on_an_extra_runtime(pool, tmp_path, monkeypatch)
    with pytest.raises(LoadTestRefused, match=f"it runs on {RUNTIME}, and only the normal runtime takes a draft model"):
        compare(pool)
    assert not launcher.launched and pool.guesses.records.all() == {}


def test_a_measured_pair_is_not_given_to_an_extra_runtime(tmp_path, monkeypatch):
    pool, _ = pair_pool(tmp_path)
    compare(pool)
    measured = pool.guesses.choose(pool.plan(pool.store.get(MODEL), None))
    assert measured.draft == DRAFT
    on_an_extra_runtime(pool, tmp_path, monkeypatch)
    monkeypatch.setattr(pool.guesses, "choose", lambda plan, resolve=None: measured)
    plan = pool.as_it_would_load(pool.plan(pool.store.get(MODEL), None))
    assert plan.runtime_name == RUNTIME and plan.draft_path is None and not plan.guess.draft


def test_a_pair_is_not_measured_for_a_model_spread_over_workers(tmp_path):
    pool, launcher = pair_pool(tmp_path, rpc_workers=["127.0.0.1:9"], model_settings={MODEL: {"rpc": "always"}})
    with pytest.raises(LoadTestRefused, match="rpc workers"):
        compare(pool)
    assert not launcher.launched and pool.guesses.records.all() == {}


def test_a_measured_pair_is_left_out_on_workers(tmp_path, monkeypatch):
    compared, _ = pair_pool(tmp_path)
    compare(compared)
    measured = compared.guesses.choose(compared.plan(compared.store.get(MODEL), None))
    listener = Listener()
    try:
        pool, _ = pair_pool(tmp_path, rpc_workers=[listener.address], model_settings={MODEL: {"rpc": "always"}})
        monkeypatch.setattr(pool, "has_room_for_both", lambda plan, read=None: True)
        monkeypatch.setattr(pool.guesses, "choose", lambda plan, resolve=None: measured)
        runner = load(pool)
        assert runner.plan.workers and "--rpc" in runner.process.arguments and not uses_the_pair(runner)
        assert pool.guesses.records.get(MODEL)["helps"]
    finally:
        listener.close()


def test_a_pair_is_neither_measured_nor_used_while_the_card_cannot_be_read(tmp_path):
    pool, _ = pair_pool(tmp_path)
    compare(pool)
    unread, launcher = pair_pool(tmp_path)
    unread.guesses.read_cards = lambda backend: []
    assert not uses_the_pair(load(unread))
    launcher.launched.clear()
    with pytest.raises(LoadTestRefused, match="the card, its driver or a file"):
        compare(unread)
    assert not launcher.launched and uses_the_pair(load(pool))


def test_nothing_is_measured_when_the_driver_cannot_be_told(tmp_path, monkeypatch):
    pool, launcher = pair_pool(tmp_path)
    monkeypatch.setattr(guessahead.gpu, "nvidia_driver", lambda: "")
    with_a_driver(pool, "")
    with pytest.raises(LoadTestRefused, match="driver"):
        compare(pool)
    assert not launcher.launched


@pytest.mark.parametrize("later, is_used", [("590.10", True), ("600.1", False), ("", False)])
def test_a_driver_only_its_tool_can_tell_is_read_again_at_every_start(tmp_path, monkeypatch, later, is_used):
    found = ["590.10"]
    monkeypatch.setattr(guessahead.gpu, "nvidia_driver", lambda: found[-1])
    pool, _ = pair_pool(tmp_path)
    with_a_driver(pool, "")
    compare(pool)
    assert uses_the_pair(load(pool))
    found.append(later)
    assert uses_the_pair(load(pool)) is is_used


def test_the_owner_switches_it_off_for_good(tmp_path):
    compare(pair_pool(tmp_path)[0])
    runner = load(pair_pool(tmp_path, setting="off")[0])
    assert not uses_the_pair(runner) and runner.plan.guess.why == "guess_ahead is off for this model"


def test_the_owner_switches_it_on_by_hand_whatever_was_measured(tmp_path):
    compare(pair_pool(tmp_path, TypedLauncher({PAIR: 5.0}))[0], types=[PAIR])
    pool, _ = pair_pool(tmp_path, speculative={MODEL: {"draft": DRAFT}})
    assert "--model-draft" in load(pool).process.arguments
    with pytest.raises(LoadTestRefused, match="set by hand wins"):
        compare(pool)


def free_card(pool, free_mb: int) -> None:
    pool.memories = lambda: [GpuMemory(12288, 12288 - free_mb)]


def test_a_pair_that_does_not_fit_is_not_measured(tmp_path):
    pool, launcher = pair_pool(tmp_path)
    free_card(pool, 1500)
    with pytest.raises(LoadTestRefused, match="do not fit on the card"):
        compare(pool)
    assert not launcher.launched


def test_a_measured_pair_without_room_now_is_left_out_for_that_load(tmp_path):
    pool, _ = pair_pool(tmp_path)
    compare(pool)
    free_card(pool, 1500)
    runner = load(pool)
    assert not uses_the_pair(runner) and "do not fit on the card" in runner.plan.guess.why
    free_card(pool, 12288)
    assert uses_the_pair(load(pool))


@pytest.mark.parametrize("draft, why", [(MODEL, "cannot guess for it"), ("nomic-embed-text:latest", "cannot guess for it")])
def test_a_model_that_cannot_draft_is_refused(tmp_path, draft, why):
    pool, launcher = pair_pool(tmp_path)
    with pytest.raises(LoadTestRefused, match=why):
        compare(pool, draft)
    assert not launcher.launched


def test_types_without_a_draft_model_are_no_test_of_a_pair(tmp_path):
    pool, launcher = pair_pool(tmp_path)
    with pytest.raises(LoadTestRefused, match="none of the types compared"):
        compare(pool, types=["ngram-mod"])
    assert not launcher.launched


def test_a_pair_that_does_not_load_is_put_off_once_and_the_model_runs_without(tmp_path, caplog):
    pool, launcher = pair_pool(tmp_path)
    compare(pool)
    launcher.failing = (PAIR,)
    with caplog.at_level(logging.WARNING):
        runner = load(pool)
        launcher.failing = ()
        again = load(pool)
    assert not uses_the_pair(runner) and not uses_the_pair(again) and "is put off: the model did not load with it" in again.plan.guess.why
    assert caplog.text.count("no longer uses the draft model") == 1
    assert not uses_the_pair(load(pair_pool(tmp_path)[0]))
    assert compare(pool)["helps"] and uses_the_pair(load(pool))


def test_a_model_that_does_not_load_at_all_does_not_blame_the_pair(tmp_path):
    pool, launcher = pair_pool(tmp_path)
    compare(pool)
    pool.launcher = lambda arguments, **kwargs: FakeProcess(arguments, {}, fail=True)
    with pytest.raises(guesstest.LoadError):
        load(pool)
    pool.launcher = launcher
    assert uses_the_pair(load(pool))


@pytest.mark.parametrize("found_by", ["a request", "the watch"])
def test_a_pair_that_dies_in_use_is_put_off(tmp_path, found_by):
    pool, _ = pair_pool(tmp_path)
    compare(pool)
    runner = start(pool)
    runner.process.returncode = 139
    pool.drop_if_dead(runner) if found_by == "a request" else pool.reap_once()
    assert "died with 139" in pool.guesses.records.get(MODEL)["put_off"] and not uses_the_pair(load(pool))


def test_a_pair_stopped_on_purpose_is_not_blamed(tmp_path):
    pool, _ = pair_pool(tmp_path)
    compare(pool)
    runner = load(pool)
    assert pool.drop_if_dead(runner) and "put_off" not in pool.guesses.records.get(MODEL)


def timings(speed=5.0, written=100, prompt=50, cached=0) -> dict:
    return {"predicted_n": written, "predicted_ms": written * 1000 / speed, "prompt_n": prompt, "cache_n": cached}


@pytest.mark.parametrize("count, answered, is_put_off", [
    (8, timings(), True), (7, timings(), False), (20, timings(speed=10.5), False), (20, timings(written=10), False),
    (20, timings(prompt=1000, cached=2000), False), (20, None, False), (20, {"predicted_n": "many"}, False),
])
def test_only_enough_comparable_answers_that_are_slower_put_a_pair_off(tmp_path, caplog, count, answered, is_put_off):
    pool, _ = pair_pool(tmp_path)
    compare(pool)
    runner = start(pool)
    for _ in range(count):
        pool.note_reply(runner, answered)
    assert ("put_off" in pool.guesses.records.get(MODEL)) is is_put_off is runner.unload_requested
    assert caplog.text.count("no longer uses the draft model") == is_put_off


@pytest.fixture
def running(tmp_path):
    engine = RunningEngine(tmp_path, {}, runner_binary=str(runtime_binary(tmp_path)), auto_ctx=False)
    engine.engine.remotes.model = lambda name: RemoteModel(name=name, remote="far", upstream="small", capabilities=[])
    fake_the_machine(engine.engine.pool, HELP)
    with_a_driver(engine.engine.pool).launcher = TypedLauncher(WINS)
    yield engine
    engine.close()


def ask(running, path: str, stream: bool) -> None:
    body = {"model": MODEL, "stream": stream, "messages": SHORT_CHAT}
    urllib.request.urlopen(urllib.request.Request(f"{running.url}{path}", data=json.dumps(body).encode(),
                                                  headers={"Content-Type": "application/json"}), timeout=30).read()


@pytest.mark.parametrize("path", ["/api/chat", "/v1/chat/completions"])
@pytest.mark.parametrize("stream", [False, True])
def test_a_pair_that_is_slower_in_real_chats_is_unloaded_and_put_off(running, path, stream):
    pool = running.engine.pool
    assert http_json(f"{running.url}/api/guess-test", {"model": MODEL, "draft": DRAFT})["helps"]
    ending = {"choices": [{"delta": {"content": "fine"}, "finish_reason": "stop"}], "timings": timings()}
    pool.launcher.answer = lambda kind, body: (
        {"sse": [f"data: {json.dumps(ending)}", "data: [DONE]"]} if body.get("stream") else
        {"json": {"choices": [{"finish_reason": "stop", "message": {"content": "fine"}}], "timings": timings()}})
    for _ in range(guessahead.JUDGED_REPLIES):
        ask(running, path, stream)
    wait_until(lambda: not pool.holds(MODEL))
    assert uses_the_pair_in(pool) == [True]
    ask(running, path, stream)
    assert uses_the_pair_in(pool) == [True, False]
    shown = http_json(f"{running.url}/api/status")["guess_ahead"][MODEL]
    assert not shown["on"] and "is put off" in shown["why"] and shown["measurement"]["draft"] == DRAFT


def uses_the_pair_in(pool) -> list[bool]:
    after_the_test = pool.launcher.launched[3 * guesstest.ALL_RUNS:]
    return ["--model-draft" in process.arguments for process in after_the_test]


@pytest.mark.parametrize("asked, status", [
    ({"model": MODEL, "draft": "remote/far/small"}, 400), ({"model": "remote/far/small", "draft": DRAFT}, 400),
    ({"model": MODEL, "draft": "not-there:1b"}, 404), ({"model": MODEL, "draft": 5}, 400), ({"model": MODEL, "draft": ""}, 400)])
def test_a_remote_or_missing_model_is_never_measured_or_fetched(running, asked, status):
    assert error_of(lambda: http_json(f"{running.url}/api/guess-test", asked))[0] == status
    assert running.engine.pool.launcher.launched == [] and running.engine.pool.guesses.records.all() == {}


@pytest.mark.time_limit(60)
def test_a_request_stops_the_measurement_of_a_pair_and_nothing_is_kept(tmp_path):
    pool, launcher = pair_pool(tmp_path)
    answer, asking = launcher.answer, []

    def answer_while_someone_asks(kind, body):
        if kind == PAIR and not asking:
            asking.append(threading.Thread(target=start, args=(pool,), daemon=True))
            asking[0].start()
            threading.Event().wait(0.3)
        return answer(kind, body)
    launcher.answer = answer_while_someone_asks
    result = compare(pool)
    asking[0].join(20)
    assert "a request needed the engine" in result["interrupted"] and pool.guesses.records.all() == {} and pool.holds(MODEL)


def test_a_pair_is_not_measured_while_a_model_answers(tmp_path):
    pool, launcher = pair_pool(tmp_path)
    pool.acquire(pool.store.get(MODEL), None)
    with pytest.raises(LoadTestRefused, match="answering a request"):
        compare(pool)
    assert len(launcher.launched) == 1


def test_the_command_names_the_draft_model(running, capsys):
    assert cli.run(["guess-test", MODEL, "--draft", DRAFT, "--engine", running.url]) == 0
    assert f"{PAIR}: used: measured" in capsys.readouterr().out
    assert running.engine.pool.guesses.records.get(MODEL)["draft"] == DRAFT
