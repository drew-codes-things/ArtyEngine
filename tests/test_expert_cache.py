from contextlib import suppress

import pytest

import test_guessahead
import test_tuning
from arty_engine import expertcache, tuning
from arty_engine.config import Config
from arty_engine.guesstest import measure
from arty_engine.runner import LoadError, LoadTestRefused
from test_expert_cache_options import HELP, HELP_WITHOUT, OPTION, install, known, says
from test_rpc import worker
from test_tuning import (CARD_THAT_HOLDS_HALF, LAYERS, MIX, MODEL, ONLY_DENSE, OTHER, PINNED, TimedRuntime, load_once,
                         make_pool, tried_values, tuned, value_of, why_skipped)

__all__ = ["known", "worker"]

CACHE = "expert_cache_mb"
BIG_WEIGHTS_MB = 1000
CARD_THAT_HOLDS_SOME = 1112
CARD_THAT_HOLDS_ONLY_THE_REST = 560

pytestmark = pytest.mark.time_limit(120)


@pytest.fixture
def big_model(monkeypatch):
    monkeypatch.setattr(test_tuning, "WEIGHTS_MB", BIG_WEIGHTS_MB)


def pool_with(tmp_path, help_text=HELP, launcher=None, by_hand=None, **settings):
    install(tmp_path / PINNED, says(help_text, tmp_path / "asked"))
    if by_hand:
        settings["model_settings"] = {MODEL: by_hand}
    return make_pool(tmp_path, launcher, **settings)


def times_asked(tmp_path) -> list[str]:
    path = tmp_path / "asked"
    return path.read_text().splitlines() if path.exists() else []


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "64", None])
def test_the_size_is_a_whole_number_of_mib(value):
    with pytest.raises(ValueError, match=CACHE):
        Config(model_settings={MODEL: {CACHE: value}})


def test_the_setting_reaches_the_runtime_and_counts_as_card_memory(tmp_path, known):
    without, _ = pool_with(tmp_path)
    plain = load_once(without).estimate_mb
    without.shutdown()
    pool, launcher = pool_with(tmp_path, by_hand={CACHE: 64, "cpu_moe": True})
    runner = load_once(pool)
    assert value_of(launcher.commands[0], OPTION) == "64" and runner.estimate_mb == plain + 64
    pool.shutdown()


def test_a_model_without_the_setting_asks_nothing_and_passes_nothing(tmp_path, known):
    pool, launcher = pool_with(tmp_path)
    load_once(pool)
    assert OPTION not in launcher.commands[0] and times_asked(tmp_path) == []
    pool.shutdown()


@pytest.mark.parametrize("help_text, by_hand, options, why", [
    (HELP_WITHOUT, {CACHE: 64}, {}, expertcache.CANNOT), (HELP, {CACHE: 64}, {"tensors": ONLY_DENSE}, tuning.NO_EXPERTS),
    (HELP, {CACHE: 5000}, {}, tuning.NO_ROOM_FOR_EXPERTS)])
def test_a_setting_that_cannot_work_is_refused_before_anything_is_unloaded(tmp_path, known, help_text, by_hand, options, why):
    pool, launcher = pool_with(tmp_path, help_text, by_hand=by_hand, **options)
    other = load_once(pool, OTHER)
    with pytest.raises(LoadError) as refused:
        load_once(pool)
    assert why in str(refused.value) and CACHE in str(refused.value)
    assert len(launcher.launched) == 1 and pool.loaded() == [other]
    pool.shutdown()


def test_a_size_that_fits_only_with_the_experts_in_ram_is_refused_when_they_are_all_on_the_card(tmp_path, known):
    pool, launcher = pool_with(tmp_path, by_hand={CACHE: 350, "gpu_layers": "all"})
    with pytest.raises(LoadError, match=tuning.NO_ROOM_FOR_EXPERTS):
        load_once(pool)
    assert launcher.launched == []


def test_the_same_size_fits_when_the_experts_stay_in_ram(tmp_path, known):
    pool, launcher = pool_with(tmp_path, by_hand={CACHE: 350, "cpu_moe": True})
    load_once(pool)
    assert value_of(launcher.commands[0], OPTION) == "350"
    pool.shutdown()


def test_the_shipped_table_refuses_the_setting_whatever_the_help_says(tmp_path):
    pool, launcher = pool_with(tmp_path, by_hand={CACHE: 64})
    with pytest.raises(LoadError, match="no option"):
        load_once(pool)
    assert launcher.launched == []


def test_a_load_on_the_processor_leaves_the_setting_out(tmp_path, known):
    pool, launcher = pool_with(tmp_path, HELP_WITHOUT, by_hand={CACHE: 64})
    load_once(pool, cpu_only=True)
    assert OPTION not in launcher.commands[0]
    pool.shutdown()


def test_memory_held_by_a_model_that_is_answering_is_no_reason_to_refuse(tmp_path, known):
    pool, _ = pool_with(tmp_path, by_hand={CACHE: 64, "cpu_moe": True}, free_mb=520)
    busy, _ = pool.acquire(pool.store.get(OTHER), None)
    busy.estimate_mb = 700
    plan = pool.plan(pool.store.get(MODEL), None)
    pool.expert_cache.option_of(plan.runtime, [])
    assert pool._on_installed_runtime(plan).expert_cache_flag == OPTION
    pool.shutdown()


def test_a_size_that_does_not_fit_here_is_not_refused_when_workers_would_help(tmp_path, known, worker):
    pool, launcher = pool_with(tmp_path, by_hand={CACHE: 5000, "rpc": "always"}, rpc_workers=[worker.address])
    runner = load_once(pool)
    assert value_of(launcher.commands[0], OPTION) == "5000" and runner.plan.workers
    pool.shutdown()


def test_a_size_is_not_refused_when_the_free_memory_cannot_be_read(tmp_path, known):
    pool, launcher = pool_with(tmp_path, by_hand={CACHE: 5000})
    pool.memories, pool.memory = list, lambda: None
    load_once(pool)
    assert value_of(launcher.commands[0], OPTION) == "5000"
    pool.shutdown()


def test_the_automatic_context_leaves_room_for_the_cache(tmp_path, known):
    metadata = {**MIX, "mix.context_length": 1_000_000}
    sizes = []
    for by_hand in (None, {CACHE: 200}):
        pool, _ = pool_with(tmp_path, by_hand=by_hand, metadata=metadata, auto_ctx=True, default_ctx=1024)
        sizes.append(pool.plan(pool.store.get(MODEL), None).ctx)
        pool.shutdown()
    assert sizes[1] < sizes[0]


def faster_with_the_cache(gain):
    return lambda arguments: (100.0, 10.0 * (gain if OPTION in arguments else 1.0))


def test_tuning_says_when_the_runtime_cannot(tmp_path, known):
    pool, launcher = pool_with(tmp_path, HELP_WITHOUT, free_mb=CARD_THAT_HOLDS_HALF)
    result = tuned(pool)
    assert why_skipped(result, "expert_cache") == [tuning.NO_EXPERT_CACHE] and tried_values(result, "expert_cache") == []
    assert not any(OPTION in command for command in launcher.commands)


def test_tuning_keeps_the_cache_when_it_is_clearly_faster_and_the_next_launch_uses_it(tmp_path, known, big_model):
    pool, launcher = pool_with(tmp_path, launcher=TimedRuntime(faster_with_the_cache(2)), free_mb=CARD_THAT_HOLDS_SOME)
    result = tuned(pool)
    winner = result["winner"]
    assert winner[CACHE] >= tuning.EXPERT_CACHE_STEP_MB and winner["cpu_moe_layers"] == LAYERS
    assert not any(OPTION in command for command in launcher.commands[:1])
    runner = load_once(pool)
    assert value_of(launcher.commands[-1], OPTION) == str(winner[CACHE])
    assert runner.plan.tuned.why == tuning.WINNER_USED
    pool.shutdown()


def test_tuning_drops_a_cache_that_is_not_clearly_faster(tmp_path, known, big_model):
    pool, launcher = pool_with(tmp_path, launcher=TimedRuntime(faster_with_the_cache(1.02)), free_mb=CARD_THAT_HOLDS_SOME)
    result = tuned(pool)
    assert tried_values(result, "expert_cache") and CACHE not in result["winner"]
    load_once(pool)
    assert OPTION not in launcher.commands[-1]
    pool.shutdown()


def test_tuning_keeps_the_layout_set_by_hand_and_only_adds_the_cache(tmp_path, known, big_model):
    pool, _ = pool_with(tmp_path, launcher=TimedRuntime(faster_with_the_cache(2)), free_mb=CARD_THAT_HOLDS_SOME,
                        by_hand={"cpu_moe": True})
    result = tuned(pool)
    assert [set(value) for value in tried_values(result, "expert_cache")] == [{CACHE}] and CACHE in result["winner"]


@pytest.mark.parametrize("options, why", [
    ({}, tuning.WHOLE_MODEL_FITS), ({"tensors": ONLY_DENSE}, tuning.NO_EXPERTS),
    ({"free_mb": CARD_THAT_HOLDS_ONLY_THE_REST}, tuning.NO_ROOM_FOR_EXPERTS), ({"by_hand": {CACHE: 64, "cpu_moe": True}}, tuning.BY_HAND)])
def test_tuning_does_not_try_a_cache_that_has_no_use_or_no_room(tmp_path, known, options, why):
    pool, _ = pool_with(tmp_path, **options)
    assert why_skipped(tuned(pool), "expert_cache") == [why]


def save(pool, settings):
    pool.tuning.note_winner(pool._tuning_key(pool.plan(pool.store.get(MODEL), None)), {"model": MODEL, "settings": settings, "why": "made up"})


@pytest.mark.parametrize("help_text, free_mb", [(HELP, CARD_THAT_HOLDS_SOME - 400), (HELP_WITHOUT, CARD_THAT_HOLDS_SOME)])
def test_a_saved_cache_that_no_longer_works_is_left_out_and_the_split_stays(tmp_path, known, big_model, help_text, free_mb):
    pool, launcher = pool_with(tmp_path, help_text, free_mb=free_mb)
    save(pool, {**tuning.split_settings(LAYERS), CACHE: 400})
    runner = load_once(pool)
    assert OPTION not in launcher.commands[0] and value_of(launcher.commands[0], "-ncmoe") == str(LAYERS)
    assert runner.plan.tuned.settings == tuning.split_settings(LAYERS)
    pool.shutdown()


@pytest.mark.parametrize("winner, begins", [({CACHE: 64}, tuning.WINNER_ONLY_A_CACHE),
                                            ({CACHE: 64, "batch": 1024, "ubatch": 256}, tuning.WINNER_WITHOUT_ITS_CACHE)])
@pytest.mark.parametrize("script, reason", [(says(HELP_WITHOUT), expertcache.CANNOT), ("echo broken; exit 3", "it ended with code 3")])
def test_a_saved_cache_the_runtime_has_no_option_for_says_so(tmp_path, known, script, reason, winner, begins):
    pool, _ = pool_with(tmp_path)
    install(tmp_path / PINNED, script)
    save(pool, winner)
    choice = load_once(pool).plan.tuned
    assert choice.why.startswith(begins) and reason in choice.why and CACHE not in choice.settings
    pool.shutdown()


def test_a_size_set_by_hand_wins_over_the_saved_one(tmp_path, known):
    pool, launcher = pool_with(tmp_path, by_hand={CACHE: 64, "cpu_moe": True})
    save(pool, {CACHE: 128})
    load_once(pool)
    assert value_of(launcher.commands[0], OPTION) == "64"
    pool.shutdown()


@pytest.mark.parametrize("start", [
    load_once, lambda pool: pool.warm_load(pool.store.get(MODEL)), tuned, lambda pool: pool.time_load_modes(pool.store.get(MODEL)),
    lambda pool: measure(pool, pool.store.get(MODEL))], ids=["load", "warm load", "tuning", "load test", "guess test"])
def test_no_load_waits_while_a_runtime_is_asked(tmp_path, known, monkeypatch, start):
    pool, _ = pool_with(tmp_path, by_hand={CACHE: 64, "cpu_moe": True})
    pool.guesses.read_help = lambda binary, folders: ""
    ask, held = expertcache.ask_runtime, []
    monkeypatch.setattr(expertcache, "ask_runtime",
                        lambda *arguments: held.append(pool.load_lock._is_owned()) or ask(*arguments))
    with suppress(LoadTestRefused):
        start(pool)
    assert held == [False]
    pool.shutdown()


def test_the_guess_test_measures_with_the_expert_cache(tmp_path, known):
    pool, launcher = pool_with(tmp_path, launcher=test_guessahead.GuessingLauncher(test_guessahead.Answers()),
                               by_hand={CACHE: 64, "cpu_moe": True})
    test_guessahead.fake_the_machine(pool)
    measure(pool, pool.store.get(MODEL))
    commands = [process.arguments for process in launcher.launched]
    assert {value_of(command, OPTION) for command in commands} == {"64"}
    assert {test_guessahead.GUESSING in command for command in commands} == {True, False}
    pool.shutdown()


def test_a_saved_cache_is_used_after_a_restart_and_read_before_the_load(tmp_path, known, big_model, monkeypatch):
    pool, _ = pool_with(tmp_path, free_mb=CARD_THAT_HOLDS_SOME)
    save(pool, {**tuning.split_settings(LAYERS), CACHE: 64})
    again, launcher = pool_with(tmp_path, free_mb=CARD_THAT_HOLDS_SOME)
    ask, held = expertcache.ask_runtime, []
    monkeypatch.setattr(expertcache, "ask_runtime",
                        lambda *arguments: held.append(again.load_lock._is_owned()) or ask(*arguments))
    load_once(again, OTHER)
    assert held == []
    load_once(again)
    assert held == [False] and value_of(launcher.commands[-1], OPTION) == "64"
    again.shutdown()


def test_a_runtime_that_hangs_is_asked_once_for_many_loads(tmp_path, known, monkeypatch):
    monkeypatch.setattr(expertcache, "HELP_TIMEOUT_SECONDS", 1)
    pool, launcher = pool_with(tmp_path, by_hand={CACHE: 64})
    install(tmp_path / PINNED, f"echo asked >> {tmp_path / 'asked'}\nexec sleep 60")
    for _ in range(3):
        with pytest.raises(LoadError, match="no answer within 1 seconds"):
            load_once(pool)
    assert len(times_asked(tmp_path)) == 1 and launcher.launched == []
