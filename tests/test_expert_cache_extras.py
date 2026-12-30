import logging

import pytest

from arty_engine import expertcache, tuning
from extra_helpers import every_pick_counts_as_measured
from fake_runner import FakeLauncher
from test_expert_cache import CACHE, pool_with, times_asked
from test_expert_cache_options import HELP, HELP_WITHOUT, OPTION, known
from test_extras import (CHAT, extras_on, folders_need_no_sync, is_extra_launch, new_files_are_closed_to_others,
                         went_back)
from test_tuning import MIX, MODEL, OTHER, load_once, value_of

__all__ = ["every_pick_counts_as_measured", "folders_need_no_sync", "known", "new_files_are_closed_to_others"]

pytestmark = pytest.mark.time_limit(120)

BIG_CACHE_MB = 4000


def extra_pool(tmp_path, help_text=HELP, fail_when=lambda arguments: False, **settings):
    pool, launcher = pool_with(tmp_path, help_text, FakeLauncher(CHAT, fail_when=fail_when), extra_runtimes=True, **settings)
    pool.extras = extras_on(tmp_path)
    pool.extras.install("extra-1", True)
    pool.extras.use("extra-1", pool.store.get(MODEL))
    return pool, launcher


def commands(launcher) -> list[list[str]]:
    return [process.arguments for process in launcher.launched]


def test_an_extra_runtime_runs_a_model_whose_cache_the_normal_one_would_refuse(tmp_path, known):
    pool, launcher = extra_pool(tmp_path, HELP_WITHOUT, by_hand={CACHE: 64})
    assert load_once(pool).plan.runtime_name == "extra-1" and went_back(pool) == {}
    assert [is_extra_launch(command) and OPTION not in command for command in commands(launcher)] == [True]
    pool.shutdown()


def test_an_extra_runtime_counts_no_memory_for_the_cache_and_unloads_no_neighbour(tmp_path, known):
    plain, _ = extra_pool(tmp_path / "plain")
    needed_mb = load_once(plain).estimate_mb
    plain.shutdown()
    pool, _ = extra_pool(tmp_path / "set", by_hand={CACHE: BIG_CACHE_MB}, vram_budget_mb=BIG_CACHE_MB)
    neighbour = load_once(pool, OTHER)
    runner = load_once(pool)
    assert runner.estimate_mb == needed_mb and pool.loaded() == [neighbour, runner]
    pool.shutdown()


def test_an_extra_runtime_gets_the_automatic_context_it_would_get_without_the_cache(tmp_path, known):
    sizes = []
    for number, by_hand in enumerate((None, {CACHE: 200})):
        pool, _ = extra_pool(tmp_path / str(number), by_hand=by_hand, metadata={**MIX, "mix.context_length": 1_000_000},
                             auto_ctx=True, default_ctx=1024)
        sizes.append(pool.plan(pool.store.get(MODEL), None).ctx)
        pool.shutdown()
    assert sizes[0] == sizes[1]


@pytest.mark.parametrize("help_text, by_hand, why", [
    (HELP_WITHOUT, {CACHE: 64, "cpu_moe": True}, expertcache.CANNOT), (HELP, {CACHE: 5000}, tuning.NO_ROOM_FOR_EXPERTS)])
def test_a_model_that_goes_back_loads_without_a_cache_that_cannot_work_and_says_so(tmp_path, known, caplog, help_text, by_hand, why):
    pool, launcher = extra_pool(tmp_path, help_text, is_extra_launch, by_hand=by_hand)
    for _ in range(2):
        with caplog.at_level(logging.WARNING):
            runner = load_once(pool)
        assert runner.plan.runtime_name == "default" and runner.plan.expert_cache_mb == 0
        assert [CACHE in message and why in message for message in caplog.messages if "without" in message] == [True]
        caplog.clear()
        pool.unload(MODEL)
    assert [is_extra_launch(command) for command in commands(launcher)] == [True, False, False]
    assert not any(OPTION in command for command in commands(launcher)) and MODEL in went_back(pool)
    pool.shutdown()


def test_a_model_that_goes_back_keeps_a_cache_the_normal_runtime_has(tmp_path, known, monkeypatch):
    pool, launcher = extra_pool(tmp_path, HELP, is_extra_launch, by_hand={CACHE: 64, "cpu_moe": True})
    ask, held = expertcache.ask_runtime, []
    monkeypatch.setattr(expertcache, "ask_runtime",
                        lambda *arguments: held.append(pool.load_lock._is_owned()) or ask(*arguments))
    load_once(pool)
    assert value_of(commands(launcher)[-1], OPTION) == "64" and held == [False] and len(times_asked(tmp_path)) == 1
    pool.shutdown()
