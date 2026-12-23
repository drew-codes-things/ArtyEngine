import threading

import pytest

from arty_engine import runner as runner_module
from arty_engine.config import Config
from arty_engine.gpu import GpuMemory
from arty_engine.runner import FOREVER, LOADED, NO_ROOM, LoadError, RunnerPool
from arty_engine.store import ModelStore
from engine_harness import RunningEngine
from fake_runner import FakeLauncher
from fake_store import build_store

CHAT, LOOKER, EMBEDDER = "qwen3:14b", "looker:9b", "nomic-embed-text:latest"
RELEASE_AFTER_SECONDS = 0.3


def make_pool(tmp_path, rules: dict, **settings):
    config = Config(store=str(tmp_path / "own"), model_roots=[str(build_store(tmp_path / "other"))],
                    state_dir=str(tmp_path / "state"), runner_binary="/opt/runtime/server", vram_budget_mb=100_000,
                    load_overhead_mb=100, auto_ctx=False,
                    model_settings={name: {"loads_with": listed} for name, listed in rules.items()}, **settings)
    store = ModelStore(config.roots)
    return RunnerPool(config, store, launcher=FakeLauncher(), memory=lambda: GpuMemory(total_mb=100_000, used_mb=0)), store


def load(pool, store, name):
    runner, _ = pool.acquire(store.get(name), None)
    pool.release(runner, FOREVER)
    return runner


def names(pool) -> set[str]:
    return {runner.name for runner in pool.loaded()}


@pytest.mark.parametrize("rules,stay_together", [
    ({}, True),
    ({CHAT: []}, False),
    ({LOOKER: []}, False),
    ({CHAT: ["looker:9b"]}, True),
    ({CHAT: [EMBEDDER]}, False),
    ({CHAT: [LOOKER], LOOKER: [EMBEDDER]}, False),
])
def test_two_models_stay_loaded_together_only_when_both_allow_it(tmp_path, rules, stay_together):
    pool, store = make_pool(tmp_path, rules)
    try:
        load(pool, store, CHAT)
        load(pool, store, LOOKER)
        assert names(pool) == ({CHAT, LOOKER} if stay_together else {LOOKER})
    finally:
        pool.shutdown()


def test_only_the_models_that_may_not_share_are_unloaded(tmp_path):
    pool, store = make_pool(tmp_path, {CHAT: ["nomic-embed-text"]})
    try:
        load(pool, store, EMBEDDER)
        load(pool, store, LOOKER)
        load(pool, store, CHAT)
        assert names(pool) == {EMBEDDER, CHAT}
    finally:
        pool.shutdown()


def test_a_rule_names_a_model_by_an_old_name_too(tmp_path):
    pool, store = make_pool(tmp_path, {CHAT: ["old-looker"]})
    pool.resolve_name = lambda name: LOOKER if name == "old-looker:latest" else name
    try:
        assert pool.may_share(CHAT, LOOKER) and pool.may_share(LOOKER, CHAT)
        assert not pool.may_share(CHAT, EMBEDDER)
    finally:
        pool.shutdown()


def test_a_busy_model_is_waited_for_and_never_cut(tmp_path):
    pool, store = make_pool(tmp_path, {CHAT: []})
    try:
        busy, _ = pool.acquire(store.get(LOOKER), None)
        still_running = []

        def finish():
            still_running.append(busy.process.poll() is None)
            pool.release(busy, FOREVER)

        threading.Timer(RELEASE_AFTER_SECONDS, finish).start()
        load(pool, store, CHAT)
        assert still_running == [True] and names(pool) == {CHAT}
    finally:
        pool.shutdown()


def test_an_idle_model_with_requests_queued_for_it_is_waited_for(tmp_path):
    pool, store = make_pool(tmp_path, {CHAT: []})
    try:
        looker = load(pool, store, LOOKER)
        still_running, answers = [], iter([True, True])

        def queued(name):
            if name != LOOKER or not next(answers, False):
                return False
            still_running.append(looker.process.poll() is None)
            return True
        pool.queued = queued
        load(pool, store, CHAT)
        assert still_running == [True, True] and names(pool) == {CHAT}
    finally:
        pool.shutdown()


def test_a_model_that_may_stay_is_not_unloaded_for_room_the_other_one_leaves(tmp_path):
    pool, store = make_pool(tmp_path, {CHAT: [EMBEDDER]})
    try:
        pool.estimate_mb = lambda plan: 40_000
        for name in (EMBEDDER, LOOKER, CHAT):
            load(pool, store, name)
        assert names(pool) == {EMBEDDER, CHAT}
    finally:
        pool.shutdown()


def test_a_model_that_stays_busy_makes_the_load_fail_with_the_reason(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_module, "WAIT_FOR_IDLE_SECONDS", 0)
    pool, store = make_pool(tmp_path, {CHAT: []})
    try:
        pool.acquire(store.get(LOOKER), None)
        with pytest.raises(LoadError, match="may not be loaded beside looker:9b"):
            pool.acquire(store.get(CHAT), None)
        assert names(pool) == {LOOKER}
    finally:
        pool.shutdown()


def test_the_main_model_is_not_warmed_beside_a_model_it_may_not_share_with(tmp_path):
    pool, store = make_pool(tmp_path, {CHAT: []}, main_model=CHAT)
    try:
        load(pool, store, LOOKER)
        assert pool.warm_load(store.get(CHAT)) == NO_ROOM
        assert names(pool) == {LOOKER}
        pool.unload(LOOKER)
        assert pool.warm_load(store.get(CHAT)) == LOADED
    finally:
        pool.shutdown()


def test_the_memory_of_a_model_that_has_to_go_counts_as_free(tmp_path):
    pool, store = make_pool(tmp_path, {CHAT: [EMBEDDER]})
    try:
        for name in (LOOKER, EMBEDDER):
            load(pool, store, name).estimate_mb = 1000
        assert pool._memory_reading(CHAT, {}, cpu_only=False).gpu_free_mb == (101_000,)
    finally:
        pool.shutdown()


@pytest.mark.parametrize("value", ["looker:9b", [""], [5], None, ["a/b/c/d/e"]])
def test_a_rule_must_be_a_list_of_model_names(value):
    with pytest.raises(ValueError, match="loads_with"):
        Config(model_settings={CHAT: {"loads_with": value}})


def test_a_rename_points_at_the_rules_that_still_use_the_old_name(tmp_path):
    running = RunningEngine(tmp_path, {}, model_settings={CHAT: {"loads_with": [LOOKER]}})
    try:
        assert running.engine.settings_naming(LOOKER) == [f"model_settings.{CHAT}.loads_with: {LOOKER}"]
        assert LOOKER in running.config.named_models()
    finally:
        running.close()
