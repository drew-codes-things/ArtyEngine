import json
import os
import socket
import threading
from contextlib import suppress
from http.client import HTTPResponse

import pytest

from arty_engine import gpu, guesstest, tuning
from arty_engine.backend import Backend
from arty_engine.gpu import MIB, Card, GpuMemory
from arty_engine.loadmode import SSD, Disk
from arty_engine.runner import LoadError, LoadTestRefused, RunnerPool
from arty_engine.tuning import Limits
from engine_harness import RunningEngine, http_json
from fake_runner import FakeLauncher
from test_card_choice import BIG, SMALL
from test_card_choice import load as load_on_card
from test_card_choice import make_pool as make_card_pool
from test_guessahead import HELP
from test_tuning import (CONTEXT, MODEL, OTHER, PINNED, WAIT_SECONDS, TimedRuntime, load_once, make_pool, reads_fast_with_big_batches,
                         tried_values, tuned, value_of, wait_until, why_skipped)

SPEC_TYPE = "--spec-type"
BIG_BATCH = {"batch": 2048, "ubatch": 2048}
MARGIN_MB = 512
HEAVY_MB = 2000
LOCAL_SSD = Disk(SSD, "ext4", "/dev/made-up")
ONLY_GUESSING_LEFT = {"batch": 1024, "threads": 4, "kv_cache_type": "q8_0"}

pytestmark = pytest.mark.time_limit(120)


def slots_in(command):
    return int(value_of(command, "-np"))


def slots_and_batch(launcher):
    return [(slots_in(command), int(value_of(command, "-ub"))) for command in launcher.commands]


def pool_with_runtime(tmp_path, launcher=None, settings=None, **config):
    binary = tmp_path / PINNED / "arty-runtime-server"
    binary.parent.mkdir(exist_ok=True)
    if not binary.exists():
        binary.write_text("runtime")
    pool, launcher = make_pool(tmp_path, launcher, model_settings={MODEL: settings} if settings else {}, **config)
    pool.guesses.read_help = lambda binary, folders: HELP
    pool.guesses.read_cards = lambda backend: ["Made Up 12G"]
    pool.process_memory_by_card = dict
    return pool, launcher


def planned(pool):
    return pool._with_guess_and_slots(pool.plan(pool.store.get(MODEL), None))


def save_winner(pool, settings, plan=None):
    pool.tuning.note_winner(pool._tuning_key(plan or planned(pool)), {"model": MODEL, "settings": settings, "why": "made up"})


def note_guess_test(pool, helps):
    pool.guesses.note_measurement(MODEL, {"identity": pool.guesses.identity(planned(pool)), "arguments": [SPEC_TYPE, "ngram-mod"],
                                          "helps": helps, "why": "made up"})


def test_a_model_with_automatic_slots_is_tuned_with_them_and_the_next_load_uses_the_winner(tmp_path):
    pool, launcher = make_pool(tmp_path, TimedRuntime(reads_fast_with_big_batches), parallel="auto")
    result = tuned(pool)
    assert result["winner"] == BIG_BATCH and result["slots"] == 4
    assert {slots_in(command) for command in launcher.commands} == {4}
    runner = load_once(pool)
    assert slots_and_batch(launcher)[-1] == (4, 2048) and runner.plan.tuned.why == tuning.WINNER_USED
    assert value_of(launcher.commands[-1], "-c") == str(4 * CONTEXT)
    pool.shutdown()


def guesses_now(tmp_path):
    pool, launcher = pool_with_runtime(tmp_path, settings={"guess_ahead": "on"})
    pool.guesses.learn_lookup(pool._configured_runtime("default"))
    return pool, launcher


def on_a_chosen_card(tmp_path):
    pool, launcher = pool_with_runtime(tmp_path, settings={"gpu": SMALL})
    pool.cards = lambda: [Card(SMALL, "Small Card", GpuMemory(12288, 0))]
    return pool, launcher


@pytest.mark.parametrize("tuned_with, loaded_with", [
    ({"parallel": "auto"}, lambda path: pool_with_runtime(path, parallel="auto", free_mb=MARGIN_MB + 119)),
    ({"parallel": "auto"}, lambda path: pool_with_runtime(path, parallel=4)),
    ({}, guesses_now),
    ({}, on_a_chosen_card),
], ids=["slots", "slot_setting", "guess", "card"])
def test_a_tuning_is_not_used_when_what_it_was_measured_with_differs(tmp_path, tuned_with, loaded_with):
    before, _ = pool_with_runtime(tmp_path, **tuned_with)
    save_winner(before, BIG_BATCH)
    assert load_once(before).plan.tuned.why == tuning.WINNER_USED
    before.shutdown()
    pool, launcher = loaded_with(tmp_path)
    assert load_once(pool).plan.tuned.why == tuning.NOT_TUNED and slots_and_batch(launcher)[0][1] == 512
    pool.shutdown()


@pytest.mark.parametrize("larger, room_mb", [({"kv_cache_type": "f16"}, 210), (BIG_BATCH, 129)])
def test_a_winner_that_leaves_no_room_for_every_slot_is_left_out(tmp_path, larger, room_mb):
    pool, launcher = make_pool(tmp_path, parallel="auto", free_mb=MARGIN_MB + room_mb)
    save_winner(pool, larger)
    runner = load_once(pool)
    command = launcher.commands[0]
    assert (slots_in(command), value_of(command, "-ctk"), value_of(command, "-ub")) == (4, "q8_0", "512")
    assert runner.plan.tuned.why == tuning.WINNER_LEFT_OUT
    pool.shutdown()


@pytest.mark.parametrize("spare_mb, why", [(0, tuning.WINNER_LEFT_OUT), (2000, tuning.WINNER_USED)])
def test_on_the_processor_a_winner_leaves_free_the_memory_the_slots_leave_free(tmp_path, spare_mb, why):
    ram_mb = [64000]
    pool, launcher = make_pool(tmp_path, parallel="auto")
    os.truncate(pool.store.get(MODEL).model_path, HEAVY_MB * MIB)
    pool.ram = lambda: ram_mb[0]
    plan = pool._with_guess_and_slots(pool.plan(pool.store.get(MODEL), None, True))
    ram_mb[0] = 2 * pool.full_estimate_mb(plan) + 2 + spare_mb
    save_winner(pool, {"kv_cache_type": "f16"}, plan)
    assert load_once(pool, cpu_only=True).plan.tuned.why == why and slots_in(launcher.commands[0]) == 4
    pool.shutdown()


def test_the_estimate_of_a_load_counts_the_tuned_cache_of_every_slot(tmp_path):
    pool, _ = make_pool(tmp_path, parallel="auto", free_mb=8000)
    plain = pool.estimate_mb(planned(pool))
    save_winner(pool, {"kv_cache_type": "f16"})
    runner = load_once(pool)
    assert runner.slots == 4 and runner.plan.tuned.settings and runner.estimate_mb == plain - 17 + 32
    pool.shutdown()


@pytest.mark.parametrize("loads, tried", [
    (lambda slots, batch: batch == 512, [(4, 2048), (4, 512)]),
    (lambda slots, batch: slots <= 2 and batch == 512, [(4, 2048), (4, 512), (2, 512)]),
    (lambda slots, batch: slots <= 1, [(4, 2048), (4, 512), (2, 512), (1, 512)]),
])
def test_the_winner_is_dropped_before_the_slots_are_lowered(tmp_path, loads, tried):
    runtime = TimedRuntime(fails=lambda command: not loads(slots_in(command), int(value_of(command, "-ub"))))
    pool, launcher = make_pool(tmp_path, runtime, parallel="auto")
    save_winner(pool, BIG_BATCH)
    runner = load_once(pool)
    assert slots_and_batch(launcher) == tried and runner.slots == tried[-1][0]
    assert ("failed" in pool.tuning.describe()[0]) == (tried[-1][0] == 4)
    pool.shutdown()


def test_the_winner_for_fewer_slots_is_used_when_more_do_not_load(tmp_path):
    pool, launcher = make_pool(tmp_path, TimedRuntime(fails=lambda command: slots_in(command) == 4), parallel="auto")
    plan = planned(pool)
    plan.fitted_slots = 2
    save_winner(pool, BIG_BATCH, plan)
    assert load_once(pool).plan.tuned.why == tuning.WINNER_USED and slots_and_batch(launcher) == [(4, 512), (2, 2048)]
    pool.shutdown()


def test_a_tuning_goes_on_with_fewer_slots_when_the_fitted_ones_do_not_load(tmp_path):
    runtime = TimedRuntime(reads_fast_with_big_batches, fails=lambda command: slots_in(command) == 4)
    pool, launcher = make_pool(tmp_path, runtime, parallel="auto")
    result = tuned(pool)
    assert result["slots"] == 2 and result["winner"] == BIG_BATCH and "failed" in result["tries"][0]
    assert [slots_in(command) for command in launcher.commands[:2]] == [4, 2]
    launcher.launched.clear()
    load_once(pool)
    assert slots_and_batch(launcher) == [(4, 512), (2, 2048)]
    pool.shutdown()


@pytest.mark.parametrize("setting, parallel, options", [("on", 1, 1), ("off", 1, 0), (None, "auto", 0)])
def test_guessing_ahead_is_not_tuned_where_it_is_decided_already(tmp_path, setting, parallel, options):
    settings = {**ONLY_GUESSING_LEFT, **({"guess_ahead": setting} if setting else {})}
    pool, launcher = pool_with_runtime(tmp_path, settings=settings, parallel=parallel)
    result = tuned(pool)
    assert tried_values(result, "guessing_ahead") == [] and len(why_skipped(result, "guessing_ahead")) == 1
    assert {command.count(SPEC_TYPE) for command in launcher.commands} == {options}


@pytest.mark.parametrize("helps", [True, False])
def test_what_the_guess_test_found_wins_over_the_tuning(tmp_path, helps):
    pool, launcher = pool_with_runtime(tmp_path)
    save_winner(pool, {**BIG_BATCH, "spec_type": "ngram-mod"})
    note_guess_test(pool, helps)
    load_once(pool)
    assert launcher.commands[0].count(SPEC_TYPE) == int(helps)
    assert value_of(launcher.commands[0], "-ub") == ("512" if helps else "2048")
    pool.shutdown()


THE_TESTS = [lambda pool, model: pool.time_load_modes(model), guesstest.measure, lambda pool, model: pool.tune(model, Limits())]


@pytest.mark.parametrize("test", THE_TESTS)
def test_each_test_is_refused_while_another_runs_or_a_request_waits_for_a_loaded_model(tmp_path, test):
    pool, launcher = pool_with_runtime(tmp_path)
    pool.disks = lambda path: LOCAL_SSD
    idle = load_once(pool, OTHER)
    model = pool.store.get(MODEL)
    with pool.test_lock, pytest.raises(LoadTestRefused, match="already running"):
        test(pool, model)
    pool.queued = lambda name: name == OTHER
    with pytest.raises(LoadTestRefused, match="answering a request"):
        test(pool, model)
    assert idle.alive and len(launcher.launched) == 1
    pool.shutdown()


@pytest.mark.parametrize("test", THE_TESTS)
@pytest.mark.parametrize("cards, why", [([], "finds no card"), ([Card(SMALL, "Small Card", GpuMemory(600, 599))], "no room")])
def test_no_test_unloads_a_model_when_its_own_can_not_run_on_the_chosen_card(tmp_path, test, cards, why):
    pool, launcher = pool_with_runtime(tmp_path, settings={"gpu": SMALL})
    pool.disks = lambda path: LOCAL_SSD
    idle = load_once(pool, OTHER)
    pool.cards = lambda: cards
    pool._fractions_on_cards = lambda runner: {}
    with pytest.raises(LoadError, match=why):
        test(pool, pool.store.get(MODEL))
    assert idle.alive and len(launcher.launched) == 1
    pool.shutdown()


def test_a_split_has_only_the_slots_its_fullest_card_can_hold(tmp_path):
    choice = [{"id": BIG, "weight": 1}, {"id": SMALL, "weight": 1}]
    pool, _ = pool_with_runtime(tmp_path, settings={"gpu": choice}, parallel="auto")
    small_free = [12000]
    pool.cards = lambda: [Card(BIG, "Big Card", GpuMemory(24576, 0)), Card(SMALL, "Small Card", GpuMemory(12288, 12288 - small_free[0]))]
    assert planned(pool).fitted_slots == 4
    small_free[0] = MARGIN_MB + 20
    assert planned(pool).fitted_slots == 1


def test_a_measurement_of_guessing_is_void_on_another_chosen_card(tmp_path):
    before, _ = pool_with_runtime(tmp_path)
    note_guess_test(before, True)
    assert planned(before).guess.arguments
    pool, _ = on_a_chosen_card(tmp_path)
    assert "void because the card changed" in planned(pool).guess.why


@pytest.mark.parametrize("queued", [False, True])
def test_waiting_for_a_chosen_card_is_a_swap_the_queue_knows_of(tmp_path, queued):
    pool, _ = make_card_pool(tmp_path, {"first": {"gpu": SMALL}, "second": {"gpu": SMALL}})
    each = pool.estimate_mb(pool.plan(pool.store.get("first"), 4096))
    pool.cards = lambda: [Card(SMALL, "Small Card", GpuMemory(int(each * 1.5), each if pool.holds("first:latest") else 0))]
    first, _ = pool.acquire(pool.store.get("first"), 4096)
    if queued:
        pool.release(first, None)
        pool.queued = lambda name: name == "first:latest" and not pool.is_awaited(name)
    swaps = []
    pool.swap_began = lambda: swaps.append(pool.is_awaited("first:latest"))
    loading = threading.Thread(target=load_on_card, args=(pool, "second"), daemon=True)
    loading.start()
    wait_until(lambda: swaps)
    if not queued:
        pool.release(first, None)
    loading.join(WAIT_SECONDS)
    assert swaps[0] and not pool.is_awaited("first:latest")
    assert [runner.name for runner in pool.loaded()] == ["second:latest"]
    pool.shutdown()


def test_an_old_nvidia_card_on_another_backend_is_still_named_and_listed(tmp_path, monkeypatch):
    listed = [Card(BIG, "Old Card", GpuMemory(4096, 0))]
    monkeypatch.setattr(gpu, "nvidia_listed_cards", lambda: listed)
    monkeypatch.setattr(gpu, "nvidia_names", lambda: ["Old Card"])
    monkeypatch.setattr(gpu, "amd_cards", lambda drm=None: [])
    made, _ = make_pool(tmp_path)
    pool = RunnerPool(made.config, made.store, launcher=FakeLauncher(), memory=lambda: GpuMemory(4096, 0),
                      backend=Backend("vulkan", "test", made.config.runner_binary, (), memory_source="cuda"))
    assert pool.cards() == listed and list(pool.card_names()) == ["Old Card"] and pool.guesses._card_names() == ["Old Card"]


@pytest.fixture
def running(tmp_path):
    engine = RunningEngine(tmp_path, {}, runner_binary=str(tmp_path / PINNED / "arty-runtime-server"), auto_ctx=False,
                           default_keep_alive="-1", default_ctx=CONTEXT, vram_budget_mb=100000, parallel="auto",
                           model_settings={OTHER: ONLY_GUESSING_LEFT})
    engine.engine.pool.card_names = lambda: ["Made Up 12G"]
    engine.launcher = engine.engine.pool.launcher = TimedRuntime()
    yield engine
    engine.close()


def ask_for_a_tuning(client, model=OTHER):
    body = json.dumps({"model": model}).encode()
    client.sendall(b"POST /api/tune HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                   + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)


def whole_answer(client) -> bytes:
    answer = HTTPResponse(client)
    answer.begin()
    return answer.read()


def test_an_answer_whose_body_comes_after_its_headers_is_read_to_the_end():
    ours, theirs = socket.socketpair()
    with ours, theirs:
        theirs.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\n")
        later = threading.Timer(0.2, theirs.sendall, (b"body",))
        later.start()
        assert whole_answer(ours) == b"body"
        later.join()


def test_a_client_that_only_stopped_sending_still_gets_its_tuning(running):
    with socket.create_connection(running.http.server_address, timeout=60) as client:
        ask_for_a_tuning(client)
        client.shutdown(socket.SHUT_WR)
        answer = b""
        while piece := client.recv(65536):
            answer += piece
    assert b"200 OK" in answer and b'"recorded": true' in answer


@pytest.mark.parametrize("priority", ["chat", "background"])
def test_a_request_of_any_priority_stops_a_tuning_and_is_answered(running, priority):
    running.launcher.loading_when = lambda command: value_of(command, "-a") == OTHER
    answers = []
    with socket.create_connection(running.http.server_address, timeout=60) as client:
        ask_for_a_tuning(client)
        wait_until(lambda: running.launcher.launched)
        with suppress(Exception):
            answers.append(http_json(f"{running.url}/api/embed", {"model": "nomic-embed-text", "input": "hi", "priority": priority}))
        tuning_answer = whole_answer(client)
    assert b"a request needed the engine" in tuning_answer
    assert [value_of(command, "-a") for command in running.launcher.commands] == [OTHER, "nomic-embed-text:latest"]
    assert http_json(f"{running.url}/api/status")["queue"]["waiting"] == {"voice": 0, "chat": 0, "background": 0}
