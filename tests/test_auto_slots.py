import socket
import threading
import time

import pytest

from arty_engine.config import Config
from arty_engine.gpu import GpuMemory
from arty_engine.runner import LoadError, RunnerPool
from arty_engine.store import ModelStore
from engine_harness import RunningEngine, http_json
from fake_runner import FakeLauncher
from fake_store import QWEN3, add_model, build_store


def auto_engine(tmp_path, free_mb, **settings):
    build_store(tmp_path / "other")
    add_model(tmp_path / "other", "auto", "latest", QWEN3, {"blk.0.w": (10, 10)})
    config = Config(store=str(tmp_path / "own"), model_roots=[str(tmp_path / "other")], state_dir=str(tmp_path / "state"),
                    runner_binary="/opt/runtime/server", load_overhead_mb=100, vram_budget_mb=100000, parallel="auto",
                    auto_ctx=False, default_ctx=8192, **settings)
    launcher = FakeLauncher()
    cards = [] if free_mb is None else [GpuMemory(total_mb=free_mb, used_mb=0)]
    pool = RunnerPool(config, ModelStore(config.roots), launcher=launcher, memories=lambda: list(cards), ram=lambda: 64000)
    return pool, launcher


def loaded_with(pool, launcher, name="auto:latest", ctx=None):
    runner, _ = pool.acquire(pool.store.get(name), ctx)
    arguments = launcher.launched[-1].arguments
    found = (runner.slots, int(arguments[arguments.index("-np") + 1]), int(arguments[arguments.index("-c") + 1]), runner.plan.ctx,
             runner.plan.slots_note)
    pool.shutdown()
    return found


@pytest.mark.parametrize("free_mb, slots", [(24000, 4), (2400, 2), (1500, 1)])
def test_auto_takes_as_many_slots_as_fit_and_keeps_the_context_of_each(tmp_path, free_mb, slots):
    pool, launcher = auto_engine(tmp_path, free_mb)
    runner_slots, argument_slots, total_ctx, ctx, note = loaded_with(pool, launcher)
    assert (runner_slots, argument_slots, total_ctx, ctx) == (slots, slots, 8192 * slots, 8192)
    assert f"{slots} slots of 8192 tokens fit" in note


@pytest.mark.parametrize("free_mb, settings, why", [
    (None, {}, "could not be read"),
    (24000, {"speculative": {"auto:latest": {"spec_type": "ngram-mod"}}}, "guesses ahead"),
    (24000, {"extra_args": {"auto:latest": ["--ctx-size", "4096"]}}, "by hand"),
], ids=["unreadable", "guessing", "by_hand"])
def test_auto_takes_one_slot_and_says_why(tmp_path, free_mb, settings, why):
    pool, launcher = auto_engine(tmp_path, free_mb, **settings)
    runner_slots, argument_slots, total_ctx, ctx, note = loaded_with(pool, launcher)
    assert (runner_slots, argument_slots, total_ctx, ctx) == (1, 1, 8192, 8192)
    assert why in note


def test_auto_takes_one_slot_on_workers_of_other_machines(tmp_path):
    listener = socket.create_server(("127.0.0.1", 0))
    pool, launcher = auto_engine(tmp_path, 24000, rpc_workers=[f"127.0.0.1:{listener.getsockname()[1]}"],
                                 model_settings={"auto:latest": {"rpc": "always"}})
    pool.health.check = lambda workers, **kwargs: list(workers)
    runner_slots, _, total_ctx, _, note = loaded_with(pool, launcher)
    listener.close()
    assert (runner_slots, total_ctx) == (1, 8192) and "other machines" in note


def test_the_status_says_how_many_slots_and_why(tmp_path):
    engine = RunningEngine(tmp_path, {"/v1/chat/completions": {"json": {"choices": [{"message": {"content": "hi"}}]}}},
                           parallel="auto", vram_budget_mb=100000)
    try:
        http_json(f"{engine.url}/api/chat", {"model": "qwen3:14b", "stream": False, "messages": [{"role": "user", "content": "hi"}]})
        entry = http_json(f"{engine.url}/api/ps")["models"][0]
    finally:
        engine.close()
    assert entry["slots"] >= 1 and entry["slots_note"]


@pytest.mark.parametrize("settings", [{"parallel": "many"}, {"model_settings": {"m": {"parallel": 0}}}])
def test_a_wrong_slot_count_is_refused(settings):
    with pytest.raises(ValueError):
        Config(**settings)


def test_slots_set_by_hand_in_extra_args_are_the_slots_the_engine_hands_out(tmp_path):
    pool, launcher = auto_engine(tmp_path, 24000, extra_args={"auto:latest": ["--parallel", "3"]})
    runner, _ = pool.acquire(pool.store.get("auto:latest"), None)
    arguments = launcher.launched[0].arguments
    assert runner.slots == 3 and arguments[arguments.index("-np") + 1] == "1"
    assert arguments[-2:] == ["--parallel", "3"] and "by hand" in runner.plan.slots_note
    pool.shutdown()


def slots_asked(process) -> int:
    return int(process.arguments[process.arguments.index("-np") + 1])


@pytest.mark.parametrize("free_mb, most_that_load, tried", [(24000, 2, [4, 2]), (24000, 1, [4, 2, 1]), (2400, 1, [2, 1]),
                                                            (24000, 4, [4])])
def test_fewer_slots_are_tried_when_the_fitted_ones_do_not_load(tmp_path, free_mb, most_that_load, tried):
    pool, launcher = auto_engine(tmp_path, free_mb)
    launcher.fail_when = lambda arguments: int(arguments[arguments.index("-np") + 1]) > most_that_load
    runner_slots, argument_slots, total_ctx, ctx, note = loaded_with(pool, launcher)
    assert [slots_asked(process) for process in launcher.launched] == tried
    assert (runner_slots, argument_slots, total_ctx, ctx) == (tried[-1], tried[-1], 8192 * tried[-1], 8192)
    assert ("did not load" in note) == (len(tried) > 1)
    if len(tried) > 1:
        assert note == f"{tried[-1]} slots of 8192 tokens loaded; {' and '.join(map(str, tried[:-1]))} did not load"


@pytest.mark.parametrize("loads", [2, 1])
def test_the_estimate_follows_the_slots_that_loaded(tmp_path, loads):
    pool, launcher = auto_engine(tmp_path, 24000)
    launcher.fail_when = lambda arguments: int(arguments[arguments.index("-np") + 1]) > loads
    runner, _ = pool.acquire(pool.store.get("auto:latest"), None)
    fixed, _ = auto_engine(tmp_path / "fixed", 24000)
    fixed.config.parallel, fixed.config.default_ctx = loads, loads * 8192
    assert runner.estimate_mb == fixed.estimate_mb(fixed.plan(fixed.store.get("auto:latest"), None))
    pool.shutdown()


def test_a_model_that_never_loads_gives_the_error_of_its_last_try(tmp_path):
    pool, launcher = auto_engine(tmp_path, 24000)
    launcher.fail_when = lambda arguments: True
    with pytest.raises(LoadError, match="exited with 1 while loading"):
        pool.acquire(pool.store.get("auto:latest"), None)
    assert [slots_asked(process) for process in launcher.launched] == [4, 2, 1]


def test_a_load_that_only_takes_too_long_is_not_tried_again_with_fewer_slots(tmp_path):
    pool, launcher = auto_engine(tmp_path, 24000, load_timeout_seconds=1)
    launcher.loading_when = lambda arguments: True
    with pytest.raises(LoadError, match="did not finish loading"):
        pool.acquire(pool.store.get("auto:latest"), None)
    assert [slots_asked(process) for process in launcher.launched] == [4]


@pytest.mark.parametrize("most_that_load, tried", [(4, [4]), (1, [4, 2, 1])])
def test_a_request_stops_a_warm_load_whatever_slots_it_tries(tmp_path, most_that_load, tried):
    pool, launcher = auto_engine(tmp_path, 24000, load_timeout_seconds=10)
    launcher.fail_when = lambda arguments: int(arguments[arguments.index("-np") + 1]) > most_that_load
    launcher.loading_when = lambda arguments: arguments[arguments.index("-a") + 1] == "auto:latest"
    stopped = []

    def warm():
        with pytest.raises(LoadError) as error:
            pool.warm_load(pool.store.get("auto:latest"))
        stopped.append(str(error.value))
    warming = threading.Thread(target=warm, daemon=True)
    warming.start()
    while warming.is_alive() and [slots_asked(process) for process in launcher.launched] != tried:
        time.sleep(0.005)
    pool.acquire(pool.store.get("untemplated:latest"), None)
    warming.join(20)
    assert len(stopped) == 1 and "a request needed the engine" in stopped[0]
    pool.shutdown()


def test_a_fixed_slot_count_is_never_lowered(tmp_path):
    pool, launcher = auto_engine(tmp_path, 24000)
    pool.config.parallel = 4
    launcher.fail_when = lambda arguments: True
    with pytest.raises(LoadError):
        pool.acquire(pool.store.get("auto:latest"), None)
    assert [slots_asked(process) for process in launcher.launched] == [4]


def test_auto_takes_one_slot_for_an_embedding_model(tmp_path):
    pool, launcher = auto_engine(tmp_path, 24000)
    runner_slots, argument_slots, _, _, note = loaded_with(pool, launcher, "nomic-embed-text:latest")
    assert (runner_slots, argument_slots) == (1, 1) and "embedding model" in note


def test_the_estimate_counts_the_context_of_every_slot(tmp_path):
    pool, _ = auto_engine(tmp_path, 24000)
    plan = pool.plan(pool.store.get("auto:latest"), None)
    runner, _ = pool.acquire(plan.model, None)
    cache_of_one_mb = pool.estimate_mb(plan) - pool.config.load_overhead_mb
    cache_of_four_mb = runner.estimate_mb - pool.config.load_overhead_mb
    pool.shutdown()
    assert runner.slots == 4 and cache_of_four_mb >= 3.5 * cache_of_one_mb


def expired_runner(pool):
    runner, _ = pool.acquire(pool.store.get("auto:latest"), None)
    pool.release(runner, 3600)
    runner.expires_at = time.monotonic() - 1
    return runner


def test_a_model_requests_wait_for_does_not_expire(tmp_path):
    pool, _ = auto_engine(tmp_path, 24000)
    runner = expired_runner(pool)
    pool.queued = lambda name: name == "auto:latest"
    pool.reap_once()
    assert pool.loaded() == [runner]
    pool.queued = lambda name: False
    pool.reap_once()
    assert pool.loaded() == []


def test_a_model_asked_to_unload_goes_though_requests_wait_for_it(tmp_path):
    pool, _ = auto_engine(tmp_path, 24000)
    runner = expired_runner(pool)
    pool.queued = lambda name: True
    runner.unload_requested = True
    pool.reap_once()
    assert pool.loaded() == []
