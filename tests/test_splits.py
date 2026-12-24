import io
import os
from dataclasses import replace

import pytest

from arty_engine import store, tuning
from arty_engine.config import Config
from arty_engine.gpu import Card, GpuMemory
from arty_engine.runner import SPLIT_MODE_VARIABLE, LoadError
from arty_engine.server import ps_entry
from arty_engine.splits import SplitRefusals, says_it_refuses
from test_tuning import (CARD_THAT_HOLDS_IT, PINNED, TimedRuntime, load_once, make_pool, save_winner, tried_values, tuned, value_of,
                         why_skipped)

MADE_UP_REFUSAL = b"error: this split mode is not available with a cache of this type\n"
BY_TENSOR = {"model_settings": {"mix": {"split_mode": "tensor"}}}
OUT_OF_MEMORY = b"error: cannot allocate the kv cache for split 1: out of memory\n"
REFUSED_FILE = "state/refused_splits.json"
CARDS = [{"id": "GPU-aa", "weight": 1}, {"id": "GPU-bb", "weight": 1}]


@pytest.fixture(autouse=True)
def folders_that_need_no_sync(monkeypatch):
    monkeypatch.setattr(store, "sync_folder", lambda folder: None)


def split_pool(tmp_path, launcher=None, folder=PINNED, cards=2, **settings):
    server = tmp_path / folder / "arty-runtime-server"
    if not server.exists():
        server.parent.mkdir(parents=True)
        server.write_text("runtime")
    pool, launcher = make_pool(tmp_path, launcher, folder=folder, **settings)
    pool.memories = lambda: [GpuMemory(total_mb=12288, used_mb=12288 - CARD_THAT_HOLDS_IT)] * cards
    return pool, launcher


def last_split(arguments):
    modes = [following for flag, following in zip(arguments, arguments[1:]) if flag == "-sm"]
    return modes[-1] if modes else None


class SplitRuntime(TimedRuntime):
    def __init__(self, refused=("q8_0",), says=MADE_UP_REFUSAL, **options):
        super().__init__(fails=lambda arguments: last_split(arguments) in ("row", "tensor")
                         and value_of(arguments, "-ctk") in refused, **options)
        self.says = says

    def __call__(self, arguments, **kwargs):
        process = super().__call__(arguments, **kwargs)
        if process.returncode is not None:
            process.stdout = io.BytesIO(self.says)
        return process

    @property
    def tried(self):
        return [(last_split(command), value_of(command, "-ctk")) for command in self.commands]


def test_a_refused_split_falls_back_to_layers_and_is_remembered(tmp_path):
    pool, launcher = split_pool(tmp_path, SplitRuntime(), **BY_TENSOR)
    runner = load_once(pool)
    assert launcher.tried == [("tensor", "q8_0"), ("layer", "q8_0")] and runner.alive
    assert "split_mode tensor and cache type q8_0" in ps_entry(runner)["split_note"]
    pool.shutdown()
    pool, launcher = split_pool(tmp_path, SplitRuntime(), **BY_TENSOR)
    assert "split_mode tensor and cache type q8_0" in load_once(pool).plan.split_note
    assert launcher.tried == [("layer", "q8_0")]
    pool.shutdown()


def test_another_cache_type_or_another_runtime_release_is_still_tried(tmp_path):
    pool, _ = split_pool(tmp_path, SplitRuntime(), **BY_TENSOR)
    load_once(pool)
    pool.shutdown()
    pool, launcher = split_pool(tmp_path, SplitRuntime(), kv_cache_type="f16", **BY_TENSOR)
    assert load_once(pool).plan.split_note == "" and launcher.tried == [("tensor", "f16")]
    pool.shutdown()
    pool, launcher = split_pool(tmp_path, SplitRuntime(refused=()), folder=f"{PINNED}-next", **BY_TENSOR)
    assert load_once(pool).plan.split_note == "" and launcher.tried == [("tensor", "q8_0")]
    pool.shutdown()


@pytest.mark.parametrize("content, modified_ns", [("a newer runtime", 1), ("runtime", 2)])
def test_a_runtime_updated_in_place_is_asked_again(tmp_path, content, modified_ns):
    pool, _ = split_pool(tmp_path, SplitRuntime(), **BY_TENSOR)
    server = tmp_path / PINNED / "arty-runtime-server"
    os.utime(server, ns=(1, 1))
    load_once(pool)
    pool.shutdown()
    server.write_text(content)
    os.utime(server, ns=(modified_ns, modified_ns))
    pool, launcher = split_pool(tmp_path, SplitRuntime(refused=()), **BY_TENSOR)
    assert load_once(pool).plan.split_note == "" and launcher.tried == [("tensor", "q8_0")]
    pool.shutdown()


def test_a_runtime_updated_while_it_refuses_is_asked_again(tmp_path):
    server = tmp_path / PINNED / "arty-runtime-server"

    class UpdatedRuntime(SplitRuntime):
        def __call__(self, arguments, **kwargs):
            if not self.launched:
                server.write_text("a newer runtime")
            return super().__call__(arguments, **kwargs)
    pool, _ = split_pool(tmp_path, UpdatedRuntime(), **BY_TENSOR)
    load_once(pool)
    pool.shutdown()
    pool, launcher = split_pool(tmp_path, SplitRuntime(refused=()), **BY_TENSOR)
    assert load_once(pool).plan.split_note == "" and launcher.tried == [("tensor", "q8_0")]
    pool.shutdown()


def test_a_failed_start_without_a_clear_refusal_falls_back_but_is_not_remembered(tmp_path):
    pool, launcher = split_pool(tmp_path, SplitRuntime(says=b"out of memory\n"), **BY_TENSOR)
    assert "did not start with split_mode tensor" in load_once(pool).plan.split_note
    assert launcher.tried == [("tensor", "q8_0"), ("layer", "q8_0")]
    assert not (tmp_path / "state" / "refused_splits.json").exists()
    pool.shutdown()


def test_a_refusal_in_the_log_of_an_earlier_start_is_not_read_again(tmp_path):
    pool, _ = split_pool(tmp_path, SplitRuntime(says=b"stopped\n"), **BY_TENSOR)
    earlier = pool._log_path("mix:latest")
    earlier.parent.mkdir(parents=True)
    earlier.write_bytes(MADE_UP_REFUSAL)
    assert "did not start with split_mode tensor" in load_once(pool).plan.split_note
    assert earlier.read_bytes().startswith(MADE_UP_REFUSAL) and not (tmp_path / REFUSED_FILE).exists()
    pool.shutdown()


def test_a_refusal_is_not_remembered_for_an_embedding_model(tmp_path):
    pool, launcher = split_pool(tmp_path, SplitRuntime(refused=(None, "q8_0")),
                                model_settings={"nomic-embed-text": {"split_mode": "tensor"}})
    assert "did not start with split_mode tensor" in load_once(pool, "nomic-embed-text").plan.split_note
    assert [last_split(command) for command in launcher.commands] == ["tensor", "layer"]
    assert not (tmp_path / REFUSED_FILE).exists()
    pool.shutdown()


def test_a_load_on_the_processor_has_no_split_to_fall_back_from(tmp_path):
    pool, launcher = split_pool(tmp_path, TimedRuntime(fails=lambda arguments: True), extra_args={"mix": ["-sm", "tensor"]})
    with pytest.raises(LoadError, match="exited with 1"):
        load_once(pool, cpu_only=True)
    assert len(launcher.launched) == 1 and not (tmp_path / REFUSED_FILE).exists()
    pool.shutdown()


@pytest.mark.parametrize("mode, cards, starts", [("tensor", 2, ["tensor", "layer", "layer", "layer"]),
                                                 ("row", 2, ["row", "layer", "layer", "layer"]),
                                                 ("tensor", 1, ["tensor", "tensor", "tensor"]), ("layer", 2, ["layer", "layer", "layer"])])
def test_a_split_that_never_starts_costs_one_start_more_and_none_on_one_card(tmp_path, mode, cards, starts):
    pool, launcher = split_pool(tmp_path, TimedRuntime(fails=lambda arguments: True), cards=cards, parallel="auto",
                                model_settings={"mix": {"split_mode": mode}})
    pool._with_fitted_slots = lambda plan: replace(plan, fitted_slots=4)
    with pytest.raises(LoadError, match="exited with 1"):
        load_once(pool)
    assert [last_split(command) for command in launcher.commands] == starts
    pool.shutdown()


TUNED, UNTUNED = "2048", "512"
BOTH = (TUNED, UNTUNED)


@pytest.mark.parametrize("mode, cards, is_tuned, parallel, starts", [
    ("tensor", 2, False, 1, [("tensor", UNTUNED, 1), ("layer", UNTUNED, 1)]),
    ("tensor", 2, True, 1, [(split, size, 1) for split in ("tensor", "layer") for size in BOTH]),
    ("tensor", 2, False, "auto", [("tensor", UNTUNED, 4), *[("layer", UNTUNED, slots) for slots in (4, 2, 1)]]),
    ("tensor", 2, True, "auto", [*[("tensor", size, 4) for size in BOTH],
                                 *[("layer", size, slots) for slots in (4, 2, 1) for size in BOTH]]),
    ("tensor", 1, False, 1, [("tensor", UNTUNED, 1)]),
    ("tensor", 1, True, 1, [("tensor", size, 1) for size in BOTH]),
    ("tensor", 1, False, "auto", [("tensor", UNTUNED, slots) for slots in (4, 2, 1)]),
    ("tensor", 1, True, "auto", [("tensor", size, slots) for slots in (4, 2, 1) for size in BOTH]),
    ("layer", 2, True, 1, [("layer", size, 1) for size in BOTH]),
    ("layer", 2, True, "auto", [("layer", size, slots) for slots in (4, 2, 1) for size in BOTH]),
])
def test_how_many_starts_a_model_that_never_starts_costs(tmp_path, mode, cards, is_tuned, parallel, starts):
    pool, launcher = split_pool(tmp_path, TimedRuntime(fails=lambda arguments: True), cards=cards, parallel=parallel,
                                model_settings={"mix": {"split_mode": mode}})
    pool._with_fitted_slots = lambda plan: replace(plan, fitted_slots=4)
    if is_tuned:
        save_winner_for_slots(pool, {"batch": 2048, "ubatch": 2048}, (4, 2, 1))
    with pytest.raises(LoadError, match="exited with 1"):
        load_once(pool)
    assert [(last_split(command), value_of(command, "-ub"), int(value_of(command, "-np"))) for command in launcher.commands] == starts
    pool.shutdown()


def save_winner_for_slots(pool, settings, counts):
    plan = pool.plan(pool.store.get("mix:latest"), None)
    for count in counts:
        pool.tuning.note_winner(pool._tuning_key(replace(plan, fitted_slots=count)),
                                {"model": "mix:latest", "settings": settings, "why": "made up"})


def fails_unless(split, ubatch):
    return lambda arguments: (last_split(arguments), value_of(arguments, "-ub")) != (split, ubatch)


SMALL_BATCH = {"batch": 1024, "ubatch": 256}
ONE_OF_TWO_CARDS_TOO_SMALL_FOR_IT = 550
EXPERTS_IN_RAM = {"gpu_layers": "all", "cpu_moe_layers": 8, "fit": False}


def test_a_model_that_only_fits_when_tuned_loads_by_layers_with_its_tuning(tmp_path):
    pool, launcher = split_pool(tmp_path, TimedRuntime(fails=fails_unless("layer", "256")), **BY_TENSOR)
    save_winner(pool, SMALL_BATCH)
    runner = load_once(pool)
    assert [(last_split(command), value_of(command, "-ub")) for command in launcher.commands] == [
        ("tensor", "256"), ("tensor", "512"), ("layer", "256")]
    assert runner.plan.tuned.describe() == {"settings": SMALL_BATCH, "why": tuning.WINNER_USED}
    assert "did not start with split_mode tensor" in runner.plan.split_note and "failed" not in pool.tuning.describe()[0]
    pool.shutdown()


def test_a_tuning_that_does_not_load_by_layers_either_is_left_out_and_said_so(tmp_path):
    pool, launcher = split_pool(tmp_path, TimedRuntime(fails=fails_unless("layer", "512")), **BY_TENSOR)
    save_winner(pool, SMALL_BATCH)
    runner = load_once(pool)
    assert [(last_split(command), value_of(command, "-ub")) for command in launcher.commands] == [
        ("tensor", "256"), ("tensor", "512"), ("layer", "256"), ("layer", "512")]
    assert runner.plan.tuned.describe() == {"settings": {}, "why": tuning.WINNER_DID_NOT_LOAD}
    assert "exited" in pool.tuning.describe()[0]["failed"]
    pool.shutdown()


def crowded_split_pool(tmp_path, launcher):
    pool, launcher = split_pool(tmp_path, launcher, **BY_TENSOR)
    pool.memories = lambda: [GpuMemory(total_mb=12288, used_mb=12288 - ONE_OF_TWO_CARDS_TOO_SMALL_FOR_IT)] * 2
    return pool, launcher


@pytest.mark.parametrize("winner, kept, why", [({**EXPERTS_IN_RAM, **SMALL_BATCH}, SMALL_BATCH, tuning.WINNER_USED),
                                               (EXPERTS_IN_RAM, {}, tuning.WINNER_FOR_ANOTHER_SPLIT)])
def test_the_layout_tuned_for_a_split_that_failed_is_not_used_by_layers(tmp_path, winner, kept, why):
    pool, launcher = crowded_split_pool(tmp_path, SplitRuntime(says=b"stopped\n"))
    save_winner(pool, winner)
    runner = load_once(pool)
    assert [(last_split(command), value_of(command, "-ncmoe")) for command in launcher.commands] == [
        ("tensor", "8"), ("tensor", None), ("layer", None)]
    assert runner.plan.tuned.describe() == {"settings": kept, "why": why}
    pool.shutdown()


def test_the_layout_tuned_by_layers_after_a_named_refusal_is_kept(tmp_path):
    pool, _ = split_pool(tmp_path, SplitRuntime(), **BY_TENSOR)
    load_once(pool)
    pool.shutdown()
    pool, launcher = crowded_split_pool(tmp_path, SplitRuntime())
    save_winner(pool, EXPERTS_IN_RAM)
    assert load_once(pool).plan.tuned.settings == EXPERTS_IN_RAM
    assert launcher.tried == [("layer", "q8_0")]
    pool.shutdown()


def test_fewer_slots_stay_on_layers_and_say_why(tmp_path):
    pool, launcher = split_pool(tmp_path, TimedRuntime(fails=lambda arguments: value_of(arguments, "-np") == "4"), parallel="auto",
                                **BY_TENSOR)
    pool._with_fitted_slots = lambda plan: replace(plan, fitted_slots=4)
    runner = load_once(pool)
    assert [(last_split(command), value_of(command, "-np")) for command in launcher.commands] == [
        ("tensor", "4"), ("layer", "4"), ("layer", "2")]
    assert "did not start with split_mode tensor" in ps_entry(runner)["split_note"] and runner.slots == 2
    pool.shutdown()


@pytest.mark.parametrize("winner, starts", [({}, [("tensor", UNTUNED)]), (SMALL_BATCH, [("tensor", "256"), ("tensor", UNTUNED)])])
def test_a_load_that_takes_too_long_never_falls_back_to_layers(tmp_path, winner, starts):
    pool, launcher = split_pool(tmp_path, TimedRuntime(loading_when=lambda arguments: last_split(arguments) == "tensor"),
                                load_timeout_seconds=1, **BY_TENSOR)
    if winner:
        save_winner(pool, winner)
    with pytest.raises(LoadError, match="did not finish loading within 1s"):
        load_once(pool)
    assert [(last_split(command), value_of(command, "-ub")) for command in launcher.commands] == starts
    assert not (tmp_path / REFUSED_FILE).exists()
    pool.shutdown()


def test_one_chosen_card_of_two_is_the_only_one(tmp_path):
    pool, launcher = split_pool(tmp_path, TimedRuntime(fails=lambda arguments: True), extra_args={"mix": ["-sm", "tensor"]},
                                model_settings={"mix": {"gpu": "GPU-aa"}})
    free = GpuMemory(total_mb=12288, used_mb=12288 - CARD_THAT_HOLDS_IT)
    pool.cards = lambda: [Card("GPU-aa", "Made Up 12G", free), Card("GPU-bb", "Made Up 12G", free)]
    with pytest.raises(LoadError, match="exited with 1"):
        load_once(pool)
    assert [last_split(command) for command in launcher.commands] == ["tensor"]
    pool.shutdown()


def test_one_card_beside_workers_of_other_machines_is_not_the_only_one(tmp_path):
    pool, _ = split_pool(tmp_path, cards=1, **BY_TENSOR)
    plan = pool.plan(pool.store.get("mix:latest"), None)
    assert pool._runs_on_one_card(plan) and not pool._runs_on_one_card(replace(plan, workers=("a worker",)))
    pool.shutdown()


def test_a_split_refused_on_one_card_still_loads_by_layers(tmp_path):
    pool, launcher = split_pool(tmp_path, SplitRuntime(), cards=1, **BY_TENSOR)
    assert load_once(pool).alive and launcher.tried == [("tensor", "q8_0"), ("layer", "q8_0")]
    pool.shutdown()


@pytest.mark.parametrize("settings, starts", [(BY_TENSOR, ["tensor", "layer"]), ({}, [None]),
                                              ({"model_settings": {"mix": {"split_mode": "layer"}}}, ["layer"])])
def test_a_model_that_never_starts_still_fails(tmp_path, settings, starts):
    pool, launcher = split_pool(tmp_path, TimedRuntime(fails=lambda arguments: True), **settings)
    with pytest.raises(LoadError, match="exited with 1"):
        load_once(pool)
    assert [last_split(command) for command in launcher.commands] == starts
    pool.shutdown()


def test_a_split_named_in_extra_args_or_the_environment_falls_back_too(tmp_path, monkeypatch):
    pool, launcher = split_pool(tmp_path, SplitRuntime(), extra_args={"mix": ["--split-mode", "tensor", "-sm", "row"]})
    assert "split_mode row" in load_once(pool).plan.split_note
    assert launcher.tried == [("row", "q8_0"), ("layer", "q8_0")]
    pool.shutdown()
    monkeypatch.setenv(SPLIT_MODE_VARIABLE, "tensor")
    pool, launcher = split_pool(tmp_path, TimedRuntime(fails=lambda arguments: last_split(arguments) is None))
    assert load_once(pool).alive and [last_split(command) for command in launcher.commands] == [None, "layer"]
    pool.shutdown()


def test_the_tuning_measures_by_layers_once_the_split_is_refused(tmp_path):
    pool, launcher = split_pool(tmp_path, SplitRuntime(), **BY_TENSOR)
    result = tuned(pool)
    assert result["recorded"] and result["tries"][0].get("failed") is None
    assert launcher.tried[0] == ("tensor", "q8_0") and {split for split, _ in launcher.tried[1:]} == {"layer"}
    pool.shutdown()


def test_the_tuning_skips_a_cache_type_the_split_is_known_to_refuse(tmp_path):
    pool, launcher = split_pool(tmp_path, SplitRuntime(refused=("f16",)), **BY_TENSOR)
    first = tuned(pool)
    assert "f16" in str(tried_values(first, "cache_type")) and launcher.tried.count(("tensor", "f16")) == 1
    second = tuned(pool)
    assert tried_values(second, "cache_type") == [] and launcher.tried.count(("tensor", "f16")) == 1
    assert "split_mode tensor and cache type f16" in why_skipped(second, "cache_type")[0]
    pool.shutdown()


def test_a_saved_tuning_with_a_refused_cache_type_is_used_without_it(tmp_path):
    pool, launcher = split_pool(tmp_path, SplitRuntime(refused=("f16",)), **BY_TENSOR)
    tuned(pool)
    save_winner(pool, {"kv_cache_type": "f16", "batch": 2048, "ubatch": 2048})
    runner = load_once(pool)
    assert runner.plan.tuned.settings == {"batch": 2048, "ubatch": 2048} and runner.plan.split_note == ""
    save_winner(pool, {"kv_cache_type": "f16"})
    pool.unload("mix:latest")
    assert "cache type f16" in load_once(pool).plan.tuned.why
    assert launcher.tried[-1] == ("tensor", "q8_0")
    pool.shutdown()


@pytest.mark.parametrize("settings, words", [
    ({"gpu": "GPU-aa", "split_mode": "tensor"}, "split_mode cannot be set beside it"),
    ({"gpu": CARDS, "split_mode": "none"}, "split_mode cannot be set beside it"),
    ({"gpu": CARDS, "split_mode": "tensor", "main_gpu": 0}, "so main_gpu cannot be set beside it"),
])
def test_only_a_kind_of_split_may_stand_beside_several_chosen_cards(settings, words):
    Config(model_settings={"mix": {"gpu": CARDS, "split_mode": "tensor"}})
    with pytest.raises(ValueError, match=words):
        Config(model_settings={"mix": settings})


@pytest.mark.parametrize("content", ["", "[]", "{}", '{"refused": 3}', '{"refused": [["a", 1]]}', '{"refused": [[["a"]]]}'])
def test_a_broken_file_of_refused_splits_starts_over(tmp_path, content):
    path = tmp_path / "refused.json"
    path.write_text(content)
    refusals = SplitRefusals(path)
    assert refusals.refused == set()
    refusals.note("release", "tensor", ["q8_0", "q8_0"])
    assert SplitRefusals(path).holds("release", "tensor", ["q8_0", "q8_0"])


def test_only_a_line_that_names_the_split_the_cache_and_a_refusal_counts():
    assert says_it_refuses(f"loading\n{MADE_UP_REFUSAL.decode()}")
    assert not says_it_refuses("split mode tensor\nkv cache of 40 MiB\nnot enough memory\n")


@pytest.mark.parametrize("line", [OUT_OF_MEMORY.decode(), "split 1: could not allocate the kv cache", "kv cache of split 1 cannot get VRAM",
                                  "split 1: kv cache not created: ErrorOutOfDeviceMemory"])
def test_a_lack_of_memory_is_never_a_refusal(line):
    assert not says_it_refuses(line)


@pytest.mark.parametrize("line", ["split 1: not enough room for the kv cache", "the kv cache does not fit on the card of split 1",
                                  "OOM: kv cache of split 1 not created", "split 1: alloc_oom, kv cache not created",
                                  "split 1: the kv cache doesn't fit, so it is not created", "split 1: kv cache not created, too large",
                                  "split 1: insufficient space, kv cache not created",
                                  "kv cache is not supported on split 1: out of device memory"])
def test_a_lack_of_room_in_other_words_is_no_refusal_either(line):
    assert not says_it_refuses(line)


@pytest.mark.parametrize("line", ["split mode tensor is not supported when the runtime has to allocate a quantized kv cache",
                                  "the allocator does not support a quantized kv cache with split mode tensor",
                                  "split mode tensor: reallocation of a quantized kv cache is not implemented",
                                  "split mode tensor cannot hold a kv cache of this memory type"])
def test_a_refusal_that_mentions_allocating_or_a_memory_type_counts(line):
    assert says_it_refuses(line)


def test_a_function_name_with_memory_in_it_does_not_hide_a_refusal():
    assert says_it_refuses("init_memory: split mode tensor and a quantized kv cache are not implemented together")
