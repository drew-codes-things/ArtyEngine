import threading
import time

import pytest

from arty_engine.config import Config
from arty_engine.runner import BUSY, FOREVER, LOADED, NO_ROOM, LoadError
from arty_engine.warm import FIRST_WAIT_SECONDS, LONGEST_WAIT_SECONDS, STABLE_SECONDS, WarmKeeper, wait_after
from engine_harness import RunningEngine, http_json
from fake_runner import FakeLauncher
from test_load_modes import MODEL, OTHER, TEST_LIMIT_SECONDS, Clock, load_once, make_pool, wait_until

ROOM_FOR_ONE_MB = 1150

pytestmark = pytest.mark.time_limit(TEST_LIMIT_SECONDS)


def make_keeper(tmp_path, **settings):
    settings.setdefault("main_model", MODEL)
    pool, store, launcher = make_pool(tmp_path, **settings)
    clock = Clock()
    return WarmKeeper(pool, store, clock=clock), pool, store, launcher, clock


def names(pool):
    return sorted(runner.name for runner in pool.loaded())


def crash(pool, launcher):
    launcher.launched[-1].returncode = 1
    pool.reap_once()


def test_no_main_model_means_nothing_is_loaded(tmp_path):
    keeper, pool, _, launcher, _ = make_keeper(tmp_path, main_model="")
    keeper.tick()
    assert launcher.launched == [] and keeper.status() is None


def test_the_main_model_is_loaded_at_start_and_stays(tmp_path):
    keeper, pool, _, launcher, clock = make_keeper(tmp_path)
    keeper.tick()
    clock.now += 10_000
    pool.reap_once()
    keeper.tick()
    assert names(pool) == [MODEL] and len(launcher.launched) == 1
    assert pool.loaded()[0].expires_at is None and keeper.status()["state"] == "loaded"
    pool.shutdown()


def test_the_wait_grows_and_stops_growing():
    assert [wait_after(count) for count in (1, 2, 3)] == [FIRST_WAIT_SECONDS, 2 * FIRST_WAIT_SECONDS, 4 * FIRST_WAIT_SECONDS]
    assert wait_after(10_000) == LONGEST_WAIT_SECONDS


def test_a_crash_is_reloaded_after_a_growing_wait(tmp_path):
    keeper, pool, _, launcher, clock = make_keeper(tmp_path)
    keeper.tick()
    for wait in (FIRST_WAIT_SECONDS, 2 * FIRST_WAIT_SECONDS):
        crash(pool, launcher)
        keeper.tick()
        clock.now += wait - 1
        before = len(launcher.launched)
        keeper.tick()
        assert len(launcher.launched) == before and keeper.status()["state"] == "waiting"
        clock.now += 1
        keeper.tick()
        assert len(launcher.launched) == before + 1 and names(pool) == [MODEL]
    pool.shutdown()


def test_a_model_that_stayed_up_starts_again_from_the_short_wait(tmp_path):
    keeper, pool, _, launcher, clock = make_keeper(tmp_path)
    keeper.tick()
    crash(pool, launcher)
    keeper.tick()
    clock.now += FIRST_WAIT_SECONDS
    keeper.tick()
    clock.now += STABLE_SECONDS
    keeper.tick()
    crash(pool, launcher)
    keeper.tick()
    assert keeper.status()["retry_in_seconds"] == FIRST_WAIT_SECONDS
    pool.shutdown()


def test_a_load_that_hangs_is_stopped_and_tried_later(tmp_path):
    hangs = FakeLauncher(loading_when=lambda arguments: True)
    keeper, pool, _, launcher, _ = make_keeper(tmp_path, launcher=hangs, load_timeout_seconds=1)
    keeper.tick()
    assert launcher.launched[0].returncode == -15 and pool.loaded() == []
    assert "did not finish loading" in keeper.status()["why"] and keeper.status()["retry_in_seconds"] > 0
    pool.shutdown()


def test_a_main_model_that_is_not_installed_is_tried_later(tmp_path):
    keeper, pool, _, launcher, _ = make_keeper(tmp_path, main_model="nothing:1b")
    keeper.tick()
    assert launcher.launched == [] and keeper.status()["state"] == "waiting"


def unload_by_name(pool, store):
    pool.unload(MODEL)


def release_with_a_keep_alive_of_zero(pool, store):
    runner, _ = pool.acquire(store.get(MODEL), None)
    pool.release(runner, 0)


@pytest.mark.parametrize("unload", [unload_by_name, release_with_a_keep_alive_of_zero])
def test_a_model_the_owner_unloaded_stays_unloaded_until_asked_for(tmp_path, unload):
    keeper, pool, store, launcher, clock = make_keeper(tmp_path)
    keeper.tick()
    unload(pool, store)
    clock.now += 1000
    keeper.tick()
    assert pool.loaded() == [] and keeper.status()["state"] == "asleep"
    load_once(pool, store)
    keeper.tick()
    assert keeper.status()["state"] == "loaded"
    pool.shutdown()


def test_a_replaced_model_is_warmed_again(tmp_path):
    keeper, pool, _, launcher, clock = make_keeper(tmp_path)
    keeper.tick()
    pool.unload(MODEL, rest=False)
    keeper.tick()
    clock.now += FIRST_WAIT_SECONDS
    keeper.tick()
    assert names(pool) == [MODEL] and len(launcher.launched) == 2
    pool.shutdown()


def test_an_idle_time_set_for_a_model_puts_it_to_sleep_and_a_request_wakes_it(tmp_path):
    keeper, pool, store, launcher, clock = make_keeper(tmp_path, model_settings={MODEL: {"keep_alive": "50ms"}})
    keeper.tick()
    time.sleep(0.1)
    pool.reap_once()
    clock.now += 1000
    keeper.tick()
    assert pool.loaded() == [] and len(launcher.launched) == 1
    load_once(pool, store)
    assert names(pool) == [MODEL] and len(launcher.launched) == 2
    pool.shutdown()


def test_the_idle_time_counts_from_the_end_of_the_load_and_then_from_the_last_answer(tmp_path):
    keeper, pool, store, launcher, _ = make_keeper(tmp_path, model_settings={MODEL: {"keep_alive": "1s"}})
    launcher.loading_when = lambda arguments: True
    warming = warm_in_the_background(keeper, launcher)
    time.sleep(0.3)
    still_loading = time.monotonic()
    launcher.launched[0].server.loading = False
    warming.join(20)
    assert pool.loaded()[0].expires_at >= still_loading + 1
    runner, _ = pool.acquire(store.get(MODEL), None)
    time.sleep(0.1)
    still_answering = time.monotonic()
    pool.release(runner, 1.0)
    assert runner.expires_at >= still_answering + 1
    pool.shutdown()


@pytest.mark.parametrize("value", ["soon", "", True, []])
def test_a_bad_idle_time_is_refused_at_start(value):
    with pytest.raises(ValueError, match="keep_alive"):
        Config(model_settings={MODEL: {"keep_alive": value}})


@pytest.mark.parametrize("value", [1, "remote/a/b", "bad name!"])
def test_a_main_model_that_is_no_model_name_is_refused(value):
    with pytest.raises(ValueError, match="main_model"):
        Config(main_model=value)


def test_warming_never_unloads_another_model(tmp_path):
    keeper, pool, store, launcher, clock = make_keeper(tmp_path, vram_budget_mb=ROOM_FOR_ONE_MB, gpu_backend="cuda")
    other = load_once(pool, store, OTHER)
    keeper.tick()
    assert keeper.status()["why"] == "it does not fit beside what is loaded now"
    assert names(pool) == [OTHER] and other.alive and len(launcher.launched) == 1
    pool.unload(OTHER)
    clock.now += 60
    keeper.tick()
    assert names(pool) == [MODEL]
    pool.shutdown()


def test_a_model_evicted_for_another_comes_back_when_there_is_room(tmp_path):
    keeper, pool, store, launcher, clock = make_keeper(tmp_path, vram_budget_mb=ROOM_FOR_ONE_MB, gpu_backend="cuda")
    keeper.tick()
    load_once(pool, store, OTHER)
    keeper.tick()
    clock.now += 60
    keeper.tick()
    assert names(pool) == [OTHER]
    pool.unload(OTHER)
    clock.now += 60
    keeper.tick()
    assert names(pool) == [MODEL]
    pool.shutdown()


def test_warming_waits_while_a_model_is_answering(tmp_path):
    keeper, pool, store, launcher, _ = make_keeper(tmp_path)
    pool.acquire(store.get(OTHER), None)
    assert pool.warm_load(store.get(MODEL)) == BUSY and len(launcher.launched) == 1
    pool.shutdown()


@pytest.mark.parametrize("settings", [{"free_mb": 10}, {"ram_mb": 10, "gpu_backend": "cpu"}])
def test_warming_needs_the_memory_to_be_free(tmp_path, settings):
    keeper, pool, store, launcher, _ = make_keeper(tmp_path, **settings)
    assert pool.warm_load(store.get(MODEL)) == NO_ROOM and launcher.launched == []
    pool.shutdown()


def slow_main_model():
    return FakeLauncher(loading_when=lambda arguments: arguments[arguments.index("-a") + 1] == MODEL)


def warm_in_the_background(keeper, launcher):
    warming = threading.Thread(target=keeper.tick, daemon=True)
    warming.start()
    wait_until(lambda: launcher.launched)
    return warming


def test_a_request_for_another_model_stops_a_warm_load(tmp_path):
    keeper, pool, store, launcher, _ = make_keeper(tmp_path, launcher=slow_main_model(), load_timeout_seconds=30)
    warming = warm_in_the_background(keeper, launcher)
    started = time.monotonic()
    other = load_once(pool, store, OTHER)
    warming.join(20)
    assert other.alive and names(pool) == [OTHER] and launcher.launched[0].returncode == -15
    assert time.monotonic() - started < 10 and "a request needed the engine" in keeper.status()["why"]
    pool.shutdown()


def test_a_request_for_the_model_being_warmed_waits_for_it(tmp_path):
    keeper, pool, store, launcher, _ = make_keeper(tmp_path)
    launcher.loading_when = lambda arguments: True
    warming = warm_in_the_background(keeper, launcher)
    answers = []
    asking = threading.Thread(target=lambda: answers.append(load_once(pool, store)), daemon=True)
    asking.start()
    wait_until(lambda: pool.waiting[MODEL])
    launcher.launched[0].server.loading = False
    warming.join(20)
    asking.join(20)
    assert len(launcher.launched) == 1 and answers[0].name == MODEL
    pool.shutdown()


@pytest.mark.parametrize("stop", [lambda pool: pool.unload(MODEL), lambda pool: pool.shutdown()])
def test_a_stop_in_the_middle_of_a_warm_load_leaves_no_runner(tmp_path, stop):
    keeper, pool, _, launcher, _ = make_keeper(tmp_path, launcher=slow_main_model(), load_timeout_seconds=30)
    warming = warm_in_the_background(keeper, launcher)
    stop(pool)
    warming.join(20)
    assert not warming.is_alive() and pool.loaded() == [] and pool.loading == {}
    assert launcher.launched[0].returncode == -15
    pool.shutdown()


@pytest.mark.parametrize("stop", [lambda pool: pool.unload(MODEL), lambda pool: pool.shutdown()])
def test_a_warm_load_that_ends_after_a_stop_leaves_no_runner(tmp_path, stop):
    _, pool, store, launcher, _ = make_keeper(tmp_path)
    pool.records.note_load = lambda *noted: stop(pool)
    pool.warm_load(store.get(MODEL))
    assert pool.runners == {} and pool.loading == {} and [process.returncode for process in launcher.launched] == [-15]
    pool.shutdown()


def test_a_model_does_not_go_to_sleep_while_another_one_loads(tmp_path):
    _, pool, store, launcher, _ = make_keeper(tmp_path, main_model="", launcher=slow_main_model())
    idle, _ = pool.acquire(store.get(OTHER), None)
    pool.release(idle, 0.01)
    loading = threading.Thread(target=lambda: load_once(pool, store), daemon=True)
    loading.start()
    wait_until(lambda: len(launcher.launched) == 2)
    assert idle.expires_at < time.monotonic()
    pool.reap_once()
    assert idle.alive and OTHER in names(pool)
    launcher.launched[1].server.loading = False
    loading.join(20)
    pool.reap_once()
    assert not idle.alive and names(pool) == [MODEL]
    pool.shutdown()


def test_a_main_model_that_went_to_sleep_is_not_warmed_again(tmp_path):
    keeper, pool, _, launcher, clock = make_keeper(tmp_path, model_settings={MODEL: {"keep_alive": "10ms"}})
    keeper.tick()
    wait_until(lambda: pool.loaded()[0].expires_at < time.monotonic())
    pool.reap_once()
    for _ in range(3):
        clock.now += 1000
        keeper.tick()
    assert pool.is_rested(MODEL) and keeper.status()["state"] == "asleep" and len(launcher.launched) == 1
    pool.shutdown()


def test_a_main_model_set_to_always_use_workers_is_not_warmed(tmp_path):
    keeper, pool, _, launcher, _ = make_keeper(tmp_path, rpc_workers=["127.0.0.1:1"], model_settings={MODEL: {"rpc": "always"}})
    keeper.tick()
    assert launcher.launched == [] and keeper.status()["state"] == "waiting"
    pool.shutdown()


def test_an_unload_in_the_middle_of_a_request_s_load_takes_effect_after_the_request(tmp_path):
    keeper, pool, store, launcher, _ = make_keeper(tmp_path, launcher=slow_main_model(), load_timeout_seconds=30)
    answers = []
    asking = threading.Thread(target=lambda: answers.append(pool.acquire(store.get(MODEL), None)[0]), daemon=True)
    asking.start()
    wait_until(lambda: pool.loading)
    pool.unload(MODEL)
    launcher.launched[0].server.loading = False
    asking.join(20)
    assert answers[0].alive
    pool.release(answers[0], FOREVER)
    assert pool.loaded() == [] and pool.is_rested(MODEL)
    pool.shutdown()


@pytest.mark.parametrize("main_model", ["", OTHER])
def test_an_unload_in_the_middle_of_a_request_s_load_leaves_a_model_that_is_not_the_main_one(tmp_path, main_model):
    _, pool, store, launcher, _ = make_keeper(tmp_path, main_model=main_model, launcher=slow_main_model(), load_timeout_seconds=30)
    answers = []
    asking = threading.Thread(target=lambda: answers.append(load_once(pool, store)), daemon=True)
    asking.start()
    wait_until(lambda: pool.loading)
    assert not pool.unload(MODEL)
    launcher.launched[0].server.loading = False
    asking.join(20)
    assert answers[0].alive and names(pool) == [MODEL]
    pool.shutdown()


def test_nothing_loads_after_the_engine_began_to_stop(tmp_path):
    keeper, pool, store, launcher, _ = make_keeper(tmp_path)
    pool.shutdown()
    keeper.tick()
    with pytest.raises(LoadError, match="stopping"):
        pool.acquire(store.get(OTHER), None)
    assert launcher.launched == []


def test_two_requests_for_two_models_at_once_load_one_after_the_other(tmp_path):
    pool, store, launcher = make_pool(tmp_path)
    runners = []
    threads = [threading.Thread(target=lambda name=name: runners.append(load_once(pool, store, name)), daemon=True) for name in (MODEL, OTHER)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)
    assert sorted(runner.name for runner in runners) == sorted([MODEL, OTHER]) and len(launcher.launched) == 2
    pool.shutdown()


def test_an_outcome_of_loaded_is_reported(tmp_path):
    _, pool, store, _, _ = make_keeper(tmp_path)
    assert pool.warm_load(store.get(MODEL)) == LOADED
    pool.shutdown()


def test_the_main_model_ignores_the_default_keep_alive_but_not_a_request_s(tmp_path):
    running = RunningEngine(tmp_path, {}, main_model=MODEL, default_keep_alive="5m", auto_ctx=False)
    try:
        http_json(f"{running.url}/api/generate", {"model": MODEL})
        assert running.engine.pool.loaded()[0].expires_at is None
        assert http_json(f"{running.url}/api/status")["main_model"]["model"] == MODEL
        http_json(f"{running.url}/api/generate", {"model": MODEL, "keep_alive": "10m"})
        assert running.engine.pool.loaded()[0].expires_at is not None
    finally:
        running.close()


def test_warming_never_restarts_a_model_that_is_already_running(tmp_path):
    keeper, pool, store, launcher, _ = make_keeper(tmp_path)
    runner = load_once(pool, store)
    assert pool.warm_load(store.get(MODEL)) == LOADED
    assert pool.loaded() == [runner] and len(launcher.launched) == 1
    pool.shutdown()


def test_an_unload_while_the_main_model_is_down_after_a_crash_keeps_it_down(tmp_path):
    keeper, pool, _, launcher, clock = make_keeper(tmp_path)
    keeper.tick()
    crash(pool, launcher)
    pool.unload(MODEL)
    clock.now += 1000
    keeper.tick()
    assert pool.loaded() == [] and len(launcher.launched) == 1 and keeper.status()["state"] == "asleep"


def test_an_unload_in_the_middle_of_a_warm_load_is_not_followed_by_another(tmp_path):
    keeper, pool, _, launcher, clock = make_keeper(tmp_path, launcher=slow_main_model(), load_timeout_seconds=5)
    warming = warm_in_the_background(keeper, launcher)
    pool.unload(MODEL)
    warming.join(20)
    clock.now += 1000
    keeper.tick()
    assert len(launcher.launched) == 1 and keeper.status()["state"] == "asleep"
    pool.shutdown()
