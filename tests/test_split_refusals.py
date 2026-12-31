import json
from dataclasses import replace

import pytest

from arty_engine import tuning
from arty_engine.gpu import GpuMemory
from arty_engine.model_settings import EXPERT_CACHE_MB, SPLIT_MODE
from arty_engine.runner import LoadError, prompt_cache_mb
from arty_engine.server import ps_entry
from arty_engine.splits import SplitRefusals
from arty_engine.tuning import EXPERT_CACHE
from test_expert_cache import big_model
from test_expert_cache_options import HELP, OPTION, install, known, says
from test_splits import BY_TENSOR, REFUSED_FILE, SplitRuntime, last_split, split_pool
from test_tuning import (LAYERS, MODEL, OTHER, PINNED, TimedRuntime, load_once, save_winner, tried_values, tuned,
                         value_of, why_skipped)

__all__ = ["big_model", "known"]

NO_CACHE_WITH_IT = b"error: moe cache is not supported with split mode tensor\n"
NOT_FOR_THIS_KIND = b"error loading model: SPLIT_MODE_TENSOR not implemented for architecture 'mix'\n"
BY_HAND = {"cpu_moe": True, EXPERT_CACHE_MB: 64, "split_mode": "tensor"}
ONE_OF_TWO_CARDS_THAT_HOLD_A_CACHE = 800
LAYOUT = tuning.split_settings(LAYERS)

pytestmark = pytest.mark.time_limit(120)


class NoCacheWithASplit(SplitRuntime):
    def __init__(self, **options):
        super().__init__(says=NO_CACHE_WITH_IT, **options)
        self.fails = lambda arguments: last_split(arguments) == "tensor" and OPTION in arguments

    @property
    def tried(self):
        return [(last_split(command), value_of(command, OPTION)) for command in self.commands]


def pool_with_cache(tmp_path, launcher, **settings):
    if not (tmp_path / PINNED).exists():
        install(tmp_path / PINNED, says(HELP))
    return split_pool(tmp_path, launcher, **settings)


def test_a_refused_expert_cache_set_by_hand_is_dropped_and_the_split_stays(tmp_path, known):
    by_hand = {"model_settings": {"mix": BY_HAND}}
    pool, launcher = pool_with_cache(tmp_path, NoCacheWithASplit(), **by_hand)
    entry = ps_entry(load_once(pool))
    assert launcher.tried == [("tensor", "64"), ("tensor", None)] and entry["split_note"] == ""
    assert "split_mode tensor and an expert cache" in entry["expert_cache_note"]
    pool.shutdown()
    pool, launcher = pool_with_cache(tmp_path, NoCacheWithASplit(), **by_hand)
    assert "split_mode tensor and an expert cache" in ps_entry(load_once(pool))["expert_cache_note"]
    assert launcher.tried == [("tensor", None)]
    pool.shutdown()


def test_a_refused_expert_cache_says_nothing_about_models_without_one(tmp_path, known):
    settings = {"model_settings": {"mix": BY_HAND, OTHER: {"split_mode": "tensor"}}}
    pool, launcher = pool_with_cache(tmp_path, NoCacheWithASplit(), **settings)
    load_once(pool)
    entry = ps_entry(load_once(pool, OTHER))
    assert launcher.tried[-1] == ("tensor", None) and (entry["split_note"], entry["expert_cache_note"]) == ("", "")
    pool.shutdown()


def test_a_refused_expert_cache_is_still_used_by_layers(tmp_path, known):
    pool, _ = pool_with_cache(tmp_path, NoCacheWithASplit(), model_settings={"mix": BY_HAND})
    load_once(pool)
    pool.shutdown()
    pool, launcher = pool_with_cache(tmp_path, NoCacheWithASplit(), model_settings={"mix": {**BY_HAND, "split_mode": "layer"}})
    assert ps_entry(load_once(pool))["expert_cache_note"] == "" and launcher.tried == [("layer", "64")]
    pool.shutdown()


def test_a_split_that_does_not_start_without_the_cache_either_goes_by_layers_with_it(tmp_path, known):
    launcher = NoCacheWithASplit()
    launcher.fails = lambda arguments: last_split(arguments) == "tensor"
    pool, launcher = pool_with_cache(tmp_path, launcher, model_settings={"mix": BY_HAND})
    entry = ps_entry(load_once(pool))
    assert launcher.tried == [("tensor", "64"), ("tensor", None), ("layer", "64")]
    assert "did not start with split_mode tensor" in entry["split_note"] and entry["expert_cache_note"] == ""
    pool.shutdown()


@pytest.mark.parametrize("winner, kept", [({**LAYOUT, EXPERT_CACHE_MB: 64}, LAYOUT), ({EXPERT_CACHE_MB: 64}, {})])
def test_a_refused_expert_cache_of_a_saved_tuning_leaves_the_rest_of_it_in_use(tmp_path, known, big_model, winner, kept):
    pool, launcher = pool_with_cache(tmp_path, NoCacheWithASplit(), **BY_TENSOR)
    pool.memories = lambda: [GpuMemory(total_mb=12288, used_mb=12288 - ONE_OF_TWO_CARDS_THAT_HOLD_A_CACHE)] * 2
    save_winner(pool, winner)
    runner = load_once(pool)
    assert launcher.tried == [("tensor", "64"), ("tensor", None)] and runner.plan.tuned.settings == kept
    assert "split_mode tensor and an expert cache" in runner.plan.tuned.why and "failed" not in pool.tuning.describe()[0]
    pool.shutdown()


def test_the_tuning_measures_the_split_without_a_cache_it_refuses(tmp_path, known):
    pool, launcher = pool_with_cache(tmp_path, NoCacheWithASplit(), model_settings={"mix": BY_HAND})
    result = tuned(pool)
    assert result["recorded"] and result["tries"][0].get("failed") is None
    assert launcher.tried[0] == ("tensor", "64") and set(launcher.tried[1:]) == {("tensor", None)}
    pool.shutdown()


def test_the_tuning_skips_an_expert_cache_the_split_is_known_to_refuse(tmp_path, known, monkeypatch):
    monkeypatch.setattr(tuning, "expert_cache_choices", lambda *_: ([{EXPERT_CACHE_MB: 64}], ""))
    pool, launcher = pool_with_cache(tmp_path, NoCacheWithASplit(), **BY_TENSOR)
    assert tried_values(tuned(pool), EXPERT_CACHE) == [{EXPERT_CACHE_MB: 64}]
    second = tuned(pool)
    assert tried_values(second, EXPERT_CACHE) == [] and launcher.tried.count(("tensor", "64")) == 1
    assert "split_mode tensor and an expert cache" in why_skipped(second, EXPERT_CACHE)[0]
    pool.shutdown()


def test_a_split_refused_for_one_kind_of_model_is_still_tried_for_another(tmp_path):
    settings = {"model_settings": {"mix": {"split_mode": "tensor"}, OTHER: {"split_mode": "tensor"}}}
    pool, launcher = split_pool(tmp_path, SplitRuntime(says=NOT_FOR_THIS_KIND), **settings)
    assert "split_mode tensor for mix models" in load_once(pool).plan.split_note
    pool.unload(MODEL)
    launcher.fails = lambda arguments: False
    assert "split_mode tensor for mix models" in load_once(pool).plan.split_note
    assert load_once(pool, OTHER).plan.split_note == ""
    assert [last_split(command) for command in launcher.commands] == ["tensor", "layer", "layer", "tensor"]
    pool.shutdown()


CACHE_TYPE_NOT_FOR_THIS_KIND = b"error: SPLIT_MODE_TENSOR and KV cache quantization not implemented for architecture 'mix'\n"
EXPERT_CACHE_NOT_FOR_THIS_KIND = b"error: moe cache is not supported with split mode tensor for architecture 'mix'\n"


def test_a_cache_type_refused_for_one_kind_of_model_is_still_tried_for_another(tmp_path):
    settings = {"model_settings": {"mix": {"split_mode": "tensor"}, OTHER: {"split_mode": "tensor"}}}
    pool, launcher = split_pool(tmp_path, SplitRuntime(says=CACHE_TYPE_NOT_FOR_THIS_KIND), **settings)
    load_once(pool)
    pool.shutdown()
    pool, launcher = split_pool(tmp_path, SplitRuntime(refused=()), **settings)
    assert "cache type q8_0" in load_once(pool).plan.split_note
    assert load_once(pool, OTHER).plan.split_note == ""
    assert [last_split(command) for command in launcher.commands] == ["layer", "tensor"]
    pool.shutdown()


def test_an_expert_cache_refused_for_one_kind_of_model_is_still_tried_for_another(tmp_path, known):
    launcher = NoCacheWithASplit()
    launcher.says = EXPERT_CACHE_NOT_FOR_THIS_KIND
    pool, launcher = pool_with_cache(tmp_path, launcher, model_settings={"mix": BY_HAND})
    assert "split_mode tensor and an expert cache" in ps_entry(load_once(pool))["expert_cache_note"]
    assert launcher.tried == [("tensor", "64"), ("tensor", None)]
    plan = pool.plan(pool.store.get(MODEL), None)
    another = replace(plan, model=pool.store.get(OTHER))
    assert pool._expert_cache_refusal(plan) != "" and pool._expert_cache_refusal(another) == ""
    pool.shutdown()


def test_what_an_earlier_version_saved_is_not_trusted_and_the_split_is_asked_again(tmp_path):
    pool, launcher = split_pool(tmp_path, TimedRuntime(), **BY_TENSOR)
    runtime, mode, cache_types = pool._split_pair(pool.plan(pool.store.get(MODEL), None), "tensor")
    path = tmp_path / REFUSED_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"refused": [[runtime, mode, *cache_types]]}))
    pool.shutdown()
    pool, launcher = split_pool(tmp_path, TimedRuntime(), **BY_TENSOR)
    assert load_once(pool).plan.split_note == "" and [last_split(command) for command in launcher.commands] == ["tensor"]
    pool.shutdown()


def test_each_part_is_remembered_by_itself(tmp_path):
    path = tmp_path / "refused.json"
    SplitRefusals(path).note("release", "tensor", [], EXPERT_CACHE)
    again = SplitRefusals(path)
    assert again.holds("release", "tensor", [], EXPERT_CACHE)
    assert not again.holds("release", "tensor", ["q8_0", "q8_0"]) and not again.holds("release", "tensor", ["mix"], SPLIT_MODE)


def test_a_cache_named_in_extra_args_is_not_taken_out(tmp_path, known):
    pool, launcher = pool_with_cache(tmp_path, NoCacheWithASplit(), extra_args={"mix": [OPTION, "64"]}, **BY_TENSOR)
    assert "did not start with split_mode tensor" in load_once(pool).plan.split_note
    assert launcher.tried == [("tensor", "64"), ("layer", "64")]
    launcher.fails = lambda arguments: True
    pool.unload(MODEL)
    with pytest.raises(LoadError, match="exited with 1"):
        load_once(pool)
    pool.shutdown()


def test_a_split_that_refuses_extra_args_costs_one_start_in_a_run(tmp_path, known):
    settings = {"extra_args": {"mix": [OPTION, "64"]}, "model_settings": {"mix": {"split_mode": "tensor"}, OTHER: {"split_mode": "tensor"}}}
    pool, launcher = pool_with_cache(tmp_path, NoCacheWithASplit(), **settings)
    for _ in range(2):
        assert "did not start with split_mode tensor and the extra_args" in load_once(pool).plan.split_note
        pool.unload(MODEL)
    assert launcher.tried == [("tensor", "64"), ("layer", "64"), ("layer", "64")]
    assert load_once(pool, OTHER).plan.split_note == "" and launcher.tried[-1] == ("tensor", None)
    pool.config.extra_args = {"mix": ["--made-up-flag"]}
    assert load_once(pool).plan.split_note == "" and launcher.tried[-1] == ("tensor", None)
    pool.shutdown()
    pool, launcher = pool_with_cache(tmp_path, NoCacheWithASplit(), **settings)
    load_once(pool)
    assert launcher.tried == [("tensor", "64"), ("layer", "64")]
    pool.shutdown()


@pytest.mark.parametrize("says", [b"stopped\n", b"split mode tensor: moe cache is not supported, out of device mem\n"])
def test_extra_args_that_failed_without_a_clear_refusal_are_tried_again(tmp_path, known, says):
    launcher = NoCacheWithASplit()
    launcher.says = says
    pool, launcher = pool_with_cache(tmp_path, launcher, extra_args={"mix": [OPTION, "64"]}, **BY_TENSOR)
    for _ in range(2):
        load_once(pool)
        pool.unload(MODEL)
    assert launcher.tried == [("tensor", "64"), ("layer", "64")] * 2
    pool.shutdown()


class RefusesTheCacheOnlyWithoutTheTuning(NoCacheWithASplit):
    def __call__(self, arguments, **kwargs):
        self.says = b"stopped\n" if value_of(arguments, "-ub") == "256" else NO_CACHE_WITH_IT
        return super().__call__(arguments, **kwargs)


def test_a_split_that_never_starts_costs_up_to_four_starts_more(tmp_path, known):
    launcher = RefusesTheCacheOnlyWithoutTheTuning()
    launcher.fails = lambda arguments: last_split(arguments) == "tensor"
    pool, launcher = pool_with_cache(tmp_path, launcher, model_settings={"mix": BY_HAND})
    save_winner(pool, {"batch": 1024, "ubatch": 256})
    load_once(pool)
    assert [(*tried, value_of(command, "-ub")) for tried, command in zip(launcher.tried, launcher.commands)] == [
        ("tensor", "64", "256"), ("tensor", "64", "512"), ("tensor", None, "256"), ("tensor", None, "512"), ("layer", "64", "256")]
    pool.shutdown()


@pytest.mark.parametrize("winner, kept, why", [
    ({**LAYOUT, EXPERT_CACHE_MB: 64}, {}, tuning.WINNER_FOR_ANOTHER_SPLIT), ({EXPERT_CACHE_MB: 64}, {}, tuning.WINNER_FOR_ANOTHER_SPLIT),
    ({**LAYOUT, EXPERT_CACHE_MB: 64, "batch": 1024, "ubatch": 256}, {"batch": 1024, "ubatch": 256}, tuning.WINNER_USED)])
def test_a_cache_tuned_for_a_split_that_failed_is_not_used_by_layers(tmp_path, known, big_model, winner, kept, why):
    pool, launcher = pool_with_cache(tmp_path, TimedRuntime(fails=lambda arguments: last_split(arguments) == "tensor"), **BY_TENSOR)
    pool.memories = lambda: [GpuMemory(total_mb=12288, used_mb=12288 - ONE_OF_TWO_CARDS_THAT_HOLD_A_CACHE)] * 2
    save_winner(pool, winner)
    runner = load_once(pool)
    assert [(last_split(command), value_of(command, OPTION)) for command in launcher.commands] == [
        ("tensor", "64"), ("tensor", None), ("layer", None)]
    assert runner.plan.tuned.describe() == {"settings": kept, "why": why}
    pool.shutdown()


TAKEN_MB, ROOM_MB = 1300, 20000


def is_measured_for_the_next_load(pool) -> bool:
    pool.ram_under_limit = lambda: ROOM_MB - TAKEN_MB * sum(runner.process.poll() is None for runner in pool.started)
    plan = load_once(pool).plan
    pool.unload(MODEL)
    return pool.ram_needed_mb(pool.plan(pool.store.get(MODEL), None)) == TAKEN_MB + prompt_cache_mb(pool.config, plan)


def test_a_load_without_its_refused_expert_cache_is_measured_for_the_next_one(tmp_path, known, caplog):
    pool, launcher = pool_with_cache(tmp_path, NoCacheWithASplit(), model_settings={"mix": BY_HAND})
    assert is_measured_for_the_next_load(pool) and launcher.tried == [("tensor", "64"), ("tensor", None)]
    assert caplog.text.count(f"{MODEL} loads without {EXPERT_CACHE_MB} 64") == 1
    pool.shutdown()


def test_a_load_by_layers_after_a_refused_split_is_measured_for_the_next_one(tmp_path):
    pool, launcher = split_pool(tmp_path, SplitRuntime(), **BY_TENSOR)
    assert is_measured_for_the_next_load(pool) and [split for split, _ in launcher.tried] == ["tensor", "layer"]
    pool.shutdown()
