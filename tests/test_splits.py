import io
import os
import re
import time
from dataclasses import replace

import pytest

from arty_engine import splits, store, tuning
from arty_engine.config import Config
from arty_engine.gpu import Card, GpuMemory
from arty_engine.model_settings import SPLIT_MODE
from arty_engine.runner import SPLIT_MODE_VARIABLE, LoadError
from arty_engine.server import ps_entry
from arty_engine.splits import SplitRefusals, refusal_in
from arty_engine.tuning import CACHE_TYPE, EXPERT_CACHE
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


def refused_part(runtime_log, architecture=""):
    refusal = refusal_in(runtime_log, architecture)
    return refusal.part if refusal else ""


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


@pytest.mark.parametrize("content", ["", "[]", "{}", '{"refused": 3}', '{"refused": [["a", 1]]}', '{"refused": [[["a"]]]}',
                                     '{"refused_parts": 3}', '{"refused_parts": [["a", 1]]}', '{"refused_parts": ["ab"]}', '{"refused_parts": [[["a"]]]}'])
def test_a_broken_file_of_refused_splits_starts_over(tmp_path, content):
    path = tmp_path / "refused.json"
    path.write_text(content)
    refusals = SplitRefusals(path)
    assert refusals.refused == set()
    refusals.note("release", "tensor", ["q8_0", "q8_0"])
    assert SplitRefusals(path).holds("release", "tensor", ["q8_0", "q8_0"])


def test_a_file_with_the_parts_and_an_earlier_list_is_read(tmp_path):
    path = tmp_path / "refused.json"
    path.write_text('{"refused": [], "refused_parts": [["release", "tensor", "cache_type", "q8_0", "q8_0"]]}')
    assert SplitRefusals(path).holds("release", "tensor", ["q8_0", "q8_0"])


@pytest.mark.parametrize("content", ["{}", '{"refused_parts": ' + "[" * 100_000], ids=["no parts", "too deep"])
def test_a_file_that_is_no_list_of_parts_is_said_to_be_unreadable(tmp_path, caplog, content):
    path = tmp_path / "refused.json"
    path.write_text(content)
    assert SplitRefusals(path).refused == set()
    assert [record.getMessage().split(" (")[0] for record in caplog.records] == [f"could not read the refused splits in {path}"]


def test_no_file_yet_is_no_problem_to_speak_of(tmp_path, caplog):
    assert SplitRefusals(tmp_path / "refused.json").refused == set() and caplog.records == []


def test_a_file_that_cannot_be_written_or_read_is_said_and_the_refusal_known_until_the_end(tmp_path, caplog):
    path = tmp_path / "refused.json"
    path.mkdir()
    refusals = SplitRefusals(path)
    refusals.note("release", "tensor", ["q8_0", "q8_0"])
    assert refusals.holds("release", "tensor", ["q8_0", "q8_0"])
    assert [record.getMessage().split(" (")[0] for record in caplog.records] == [
        f"could not read the refused splits in {path}", f"could not write the refused splits to {path}"]


def test_a_file_of_an_earlier_version_is_left_out_and_said_so_in_the_log(tmp_path, caplog):
    path = tmp_path / "refused.json"
    path.write_text('{"refused": [["release", "tensor", "q8_0", "q8_0"]]}')
    with caplog.at_level("INFO", logger="arty-engine.splits"):
        assert SplitRefusals(path).refused == set()
    assert [(record.levelname, record.getMessage()) for record in caplog.records] == [
        ("INFO", f"{path} is from an earlier version that could save a wrong reason; the splits are asked again")]


def test_only_a_line_that_names_the_split_the_cache_and_a_refusal_counts():
    assert refused_part(f"loading\n{MADE_UP_REFUSAL.decode()}") == CACHE_TYPE
    assert refused_part("split mode tensor\nkv cache of 40 MiB\nnot enough memory\n") == ""


@pytest.mark.parametrize("line", [OUT_OF_MEMORY.decode(), "split 1: could not allocate the kv cache", "kv cache of split 1 cannot get VRAM",
                                  "split 1: kv cache not created: ErrorOutOfDeviceMemory"])
def test_a_lack_of_memory_is_never_a_refusal(line):
    assert refused_part(line) == ""


@pytest.mark.parametrize("line", ["split 1: not enough room for the kv cache", "the kv cache does not fit on the card of split 1",
                                  "OOM: kv cache of split 1 not created", "split 1: alloc_oom, kv cache not created",
                                  "split 1: the kv cache doesn't fit, so it is not created", "split 1: kv cache not created, too large",
                                  "split 1: insufficient space, kv cache not created",
                                  "kv cache is not supported on split 1: out of device memory"])
def test_a_lack_of_room_in_other_words_is_no_refusal_either(line):
    assert refused_part(line) == ""


@pytest.mark.parametrize("line", ["split mode tensor is not supported when the runtime has to allocate a quantized kv cache",
                                  "the allocator does not support a quantized kv cache with split mode tensor",
                                  "split mode tensor: reallocation of a quantized kv cache is not implemented",
                                  "split mode tensor cannot hold a kv cache of this memory type"])
def test_a_refusal_that_speaks_of_allocating_or_memory_is_in_doubt_and_not_saved(line):
    assert refused_part(line) == ""


def test_a_function_name_with_memory_in_it_does_not_hide_a_refusal():
    assert refused_part("init_memory: split mode tensor and a quantized kv cache are not implemented together") == CACHE_TYPE


LACK_OF_MEMORY, IN_DOUBT, SOMETHING_ELSE = "lack of memory", "in doubt", "something else"
WHAT_A_LINE_MEANS = [
    ("runtime_init_from_model: simultaneous use of SPLIT_MODE_TENSOR and KV cache quantization not implemented", CACHE_TYPE),
    ("error: this split mode is not available with a cache of this type", CACHE_TYPE),
    ("split mode tensor doesn't support a quantized kv cache", CACHE_TYPE),
    ("split mode tensor doesn\u2019t support kv cache type q8_0", CACHE_TYPE),
    ("kv cache type q8_0 is not supported with split mode tensor", CACHE_TYPE),
    ("--cache-type-k q8_0 cannot be used with --split-mode row", CACHE_TYPE),
    ("a quantized kv cache is only supported with split mode layer", CACHE_TYPE),
    ("a quantized kv cache requires split mode layer", CACHE_TYPE),
    ("split mode row does not work with cache type q4_0", CACHE_TYPE),
    ("split mode tensor cannot create a quantized kv cache", IN_DOUBT),
    ("kv cache type q8_0 is not supported with split mode tensor for a mixture of experts", CACHE_TYPE),
    ("split mode tensor can't be used with a quantized kv cache", CACHE_TYPE),
    ("split mode tensor isn't implemented for kv cache type q8_0", CACHE_TYPE),
    ("moe cache is not supported with split mode tensor", EXPERT_CACHE),
    ("moe cache isn't supported with split mode tensor", EXPERT_CACHE),
    ("split mode tensor and moe cache are mutually exclusive", EXPERT_CACHE),
    ("the expert weight cache is not allowed with split mode tensor", EXPERT_CACHE),
    ("error: --moe-cache-mib cannot be combined with --split-mode tensor", EXPERT_CACHE),
    ("the MoE cache of 2048 MiB is not supported with split mode tensor", IN_DOUBT),
    ("split mode row doesn't support the expert cache", EXPERT_CACHE),
    ("moe_cache_init: split mode tensor is not implemented for the moe cache", EXPERT_CACHE),
    ("a cache for often used experts is only available with split mode layer", EXPERT_CACHE),
    ("error loading model: RUNTIME_SPLIT_MODE_TENSOR not implemented for architecture 'mix'", SPLIT_MODE),
    ("split mode tensor is not supported by this backend", SPLIT_MODE),
    ("error: unsupported split mode: tensor", SPLIT_MODE),
    ("this build doesn't support split mode row", SPLIT_MODE),
    ("split mode tensor: cannot reserve 2048 MiB for the kv cache", LACK_OF_MEMORY),
    ("split 1: cannot reserve 2147483648 bytes for the quantized kv cache", LACK_OF_MEMORY),
    ("split mode tensor: cannot reserve 512 MiB for the moe cache", LACK_OF_MEMORY),
    ("split 1: the kv cache of type q8_0 could not get a buffer", LACK_OF_MEMORY),
    ("split 1: failed to allocate buffer for kv cache", LACK_OF_MEMORY),
    ("runtime_kv_cache: split mode tensor, unable to allocate the kv cache buffer", LACK_OF_MEMORY),
    ("error: cannot allocate the kv cache for split 1: out of memory", LACK_OF_MEMORY),
    ("alloc_tensor_range: failed to allocate CUDA0 buffer of size 2147483648", LACK_OF_MEMORY),
    ("ErrorOutOfDeviceMemory: kv cache of split 1 not created", LACK_OF_MEMORY),
    ("runtime_init_from_model: SPLIT_MODE_TENSOR requires flash_attn to be enabled", SOMETHING_ELSE),
    ("runtime_init_from_model: V cache quantization requires flash_attn", SOMETHING_ELSE),
    ("split mode tensor is not supported with flash attention off", SOMETHING_ELSE),
    ("split mode tensor is not supported on 3 devices", SOMETHING_ELSE),
    ("split mode tensor is not supported by this model", SOMETHING_ELSE),
    ("a unified kv cache is not supported in split mode tensor", SOMETHING_ELSE),
    ("the prompt cache is not supported in split mode tensor", SOMETHING_ELSE),
    ("moe cache is not supported by this backend", SOMETHING_ELSE),
    ("split 1: the kv cache was not created", SOMETHING_ELSE),
    ("split 1: cannot use 2048 MiB of vram for the kv cache", LACK_OF_MEMORY),
    ("allocation of the kv cache didn't work for split 1", LACK_OF_MEMORY),
    ("split mode tensor: allocation of the kv cache didn't work", LACK_OF_MEMORY),
    ("split mode tensor: cannot use 2048 MiB of vram for the kv cache", LACK_OF_MEMORY),
    ("split mode tensor: cannot use 512 MiB for the moe cache", LACK_OF_MEMORY),
    ("split mode tensor: allocation of the expert cache didn't work", LACK_OF_MEMORY),
    ("split mode tensor: the moe cache is not supported at this size", LACK_OF_MEMORY),
    ("split mode tensor: kv cache type q8_0 is not supported, card is full", LACK_OF_MEMORY),
    ("split mode tensor: kv cache type q8_0 is not supported, 12 megabytes short", LACK_OF_MEMORY),
    ("kv cache type q8_0 is not supported with split mode tensor: out of", LACK_OF_MEMORY),
    ("kv cache type q8_0 is not supported on split 1: out of device mem", LACK_OF_MEMORY),
    ("kv cache type q8_0 is not supported with split mode tensor on a device with little free mem", LACK_OF_MEMORY),
    ("kv cache type q8_0 is not supported with split mode tensor for this memory", LACK_OF_MEMORY),
    ("kv cache type q8_0 is not supported with split mode tensor by this device", LACK_OF_MEMORY),
    ("kv cache type q8_0 is not supported with split mode tensor by the devices", LACK_OF_MEMORY),
    ("split mode tensor: the kv cache didn't work", IN_DOUBT),
    ("split mode tensor: cannot use the kv cache", IN_DOUBT),
    ("split mode tensor: cannot use the moe cache", IN_DOUBT),
    ("kv cache type q8_0 is not supported on split 1", IN_DOUBT),
    ("moe cache is not supported on split 1", IN_DOUBT),
    ("split file 2: kv entry 13 is not supported", SOMETHING_ELSE),
    ("unknown split mode: tensor", SPLIT_MODE),
    ("split mode tensor: unknown cache type q8_0", CACHE_TYPE),
    ("split mode tensor: unknown moe cache option", EXPERT_CACHE),
    ("split mode tensor: unknown kv cache", CACHE_TYPE),
    ("split mode tensor: unknown expert cache", EXPERT_CACHE),
    ("split mode tensor is incompatible with a quantized kv cache", CACHE_TYPE),
    ("split mode tensor is not compatible with a quantized kv cache", CACHE_TYPE),
    ("split mode tensor is not yet implemented for a quantized kv cache", CACHE_TYPE),
    ("split mode tensor is not known to this build", SPLIT_MODE),
    ("split mode tensor is not supported by this type of backend", SPLIT_MODE),
    ("split mode tensor does not support a quantized cache", CACHE_TYPE),
    ("split mode tensor isn't available with a quantized kv cache", CACHE_TYPE),
    ("split mode tensor and a quantized kv cache cannot be used together", CACHE_TYPE),
    ("a quantized kv cache can\u2019t be used in split mode tensor", CACHE_TYPE),
    ("a quantized kv cache is only implemented with split mode layer", CACHE_TYPE),
    ("quantized kv types require split mode layer", CACHE_TYPE),
    ("a quantized kv cache needs split mode layer", CACHE_TYPE),
    ("quantized kv types need split mode layer", CACHE_TYPE),
    ("--cache-type-k q8_0 requires --split-mode layer", CACHE_TYPE),
    ("split_mode tensor is not supported with a kv cache", CACHE_TYPE),
    ("split mode tensor does not support quantized weights in this cache", CACHE_TYPE),
    ("the expert kv cache is not supported with split mode tensor", CACHE_TYPE),
    ("a kv cache for often used experts is not supported with split mode tensor", CACHE_TYPE),
    ("the kv_cache for experts is not supported with split mode tensor", CACHE_TYPE),
    ("a cache of experts is not supported with split mode tensor", EXPERT_CACHE),
    ("the experts cache is not supported with split mode tensor", EXPERT_CACHE),
    ("a moe weight-cache is not supported with split mode tensor", EXPERT_CACHE),
    ("error - unsupported split mode: tensor", SPLIT_MODE),
    ("a moe weight cache is not supported with split mode tensor", EXPERT_CACHE),
    ("moe_weight_cache is not supported with split mode tensor", EXPERT_CACHE),
    ("the split of a quantized kv cache is not supported", SOMETHING_ELSE),
    ("split mode tensor is not supported for this cache", SOMETHING_ELSE),
    ("split mode tensor does not work with this backend", SOMETHING_ELSE),
    ("split mode tensor and split mode row are not supported", SOMETHING_ELSE),
    ("split mode tensor cannot be used together", SOMETHING_ELSE),
    ("only split mode layer is available, split mode tensor is not supported", SOMETHING_ELSE),
    ("split mode tensor is not supported, it requires split mode layer", SOMETHING_ELSE),
    ("split mode tensor is not supported, models require weights", SOMETHING_ELSE),
    ("split mode tensor is not supported, this build requires weights", SOMETHING_ELSE),
    ("split mode tensor is not supported, models need weights", SOMETHING_ELSE),
    ("split mode tensor is not supported, this build needs weights", SOMETHING_ELSE),
    ("split mode tensor is not supported by the model", SOMETHING_ELSE),
    ("error: invalid split file, version 9 is not supported", SOMETHING_ELSE),
    ("runtime_model_load: error loading model: unknown model architecture: 'mix'", SOMETHING_ELSE),
]


@pytest.mark.parametrize("line, meaning", WHAT_A_LINE_MEANS)
def test_what_a_line_of_a_runtime_means(line, meaning):
    assert refused_part(line, "mix") == ("" if meaning in (LACK_OF_MEMORY, IN_DOUBT, SOMETHING_ELSE) else meaning)


REFUSALS = [(MADE_UP_REFUSAL.decode().strip(), CACHE_TYPE), ("moe cache is not supported with split mode tensor", EXPERT_CACHE),
            ("unsupported split mode: tensor", SPLIT_MODE)]


@pytest.mark.parametrize("refusal, part", REFUSALS)
@pytest.mark.parametrize("around", ["{}\nneeded 2048 MiB", "card 1 has 300 MiB free\n{}", "{}\n\nneeded 2048 MiB", "{}\n\n \n\nneeded 2048 MiB", "{}\nstopped\nout of device mem",
                                    "failed to allocate a buffer\nstopped\n{}"])
def test_a_line_beside_the_refusal_that_speaks_of_memory_does_not_hide_it(refusal, part, around):
    assert refused_part(around.format(refusal)) == part


MODEL_PATHS = ["/x.gguf", "/models/" + "a long name/" * 400 + "x.gguf", "/models/split mode tensor/kv cache/x.gguf", "/models/tensor-split_12B (Q4 K).gguf",
               "/models/unsupported split mode tensor.gguf", "/models/moe cache is not supported with split mode tensor.gguf",
               "C:\\models\\x.gguf", "/mod\u00e8les/\u6a21\u578b's \"x\" ....gguf", "/models/out of memory/100 %.gguf"]
NAMES_THE_PATH = ["failed to create context with model '{}'", "0.00.123.456 E failed to load model, {}", "error: {}"]


@pytest.mark.parametrize("refusal, part", REFUSALS)
@pytest.mark.parametrize("path", MODEL_PATHS, ids=range(len(MODEL_PATHS)))
def test_a_model_path_beside_a_refusal_neither_hides_it_nor_is_one(refusal, part, path):
    for names_the_path in (line.format(path) for line in NAMES_THE_PATH):
        assert refused_part(names_the_path) == ""
        for lines in ([refusal, names_the_path], [names_the_path, refusal], [names_the_path, refusal, names_the_path], [refusal, "", "stopped", names_the_path]):
            assert refused_part("\n".join(lines)) == part


def test_a_refusal_beside_the_path_of_the_model_is_not_asked_again_after_a_restart(tmp_path):
    says = (b"runtime_init_from_model: simultaneous use of SPLIT_MODE_TENSOR and KV cache quantization not implemented\n"
            b"failed to create context with model '/x.gguf'\n")
    for tried in ([("tensor", "q8_0"), ("layer", "q8_0")], [("layer", "q8_0")]):
        pool, launcher = split_pool(tmp_path, SplitRuntime(says=says), **BY_TENSOR)
        load_once(pool)
        assert launcher.tried == tried
        pool.shutdown()


@pytest.mark.parametrize("refusal, part", REFUSALS)
@pytest.mark.parametrize("around", ["{}\nfailed to create the context\nfailed to load the model\nfreed 2048 MiB",
                                    "model buffer size = 4096 MiB\n......................\n{}\nfailed to load the model",
                                    "needed 2048 MiB\nfailed\nstopped\n{}", "needed 2048 MiB\n...\n{}", "needed 2048 MiB\r\n \t.... \t\r\n{}",
                                    "needed 2048 MiB\n{0}\nfailed\nstopped\nstarted again\n{0}"])
def test_memory_spoken_of_elsewhere_in_the_log_leaves_the_refusal_clear(refusal, part, around):
    assert refused_part(around.format(refusal)) == part


@pytest.mark.parametrize("words", ["12 megs short", "the card has nothing left", "try a smaller context", "3 of 4 tiles placed", "needs 2 GB more",
                                   "\u043d\u0435 \u0445\u0432\u0430\u0442\u0430\u0435\u0442", "100 %", "?", "stopped 1.5 again"])
@pytest.mark.parametrize("refusal, part", REFUSALS)
def test_words_nobody_listed_put_a_refusal_in_doubt_only_on_its_own_line(refusal, part, words):
    assert refused_part(f"{refusal}: {words}") == ""
    for clear in (refusal, f"{refusal}\n{words}", f"{words}\nstopped\n{refusal}"):
        assert refused_part(clear) == part


@pytest.mark.parametrize("before", ["0.00.123.456 E ", "E ", "W ", "I ", "D ", "0.00.123.456 "])
def test_the_time_and_the_level_before_a_line_are_no_words_of_it(before):
    assert refused_part(f"{before}{MADE_UP_REFUSAL.decode()}") == CACHE_TYPE


OF_THE_ARGUMENTS = [("error: --cache-type-k q8_0 cannot be used with --split-mode tensor", CACHE_TYPE),
                    ("error: --moe-cache-mib cannot be combined with --split-mode tensor", EXPERT_CACHE),
                    ("0.00.012.345 E Error: --split-mode tensor is not supported by this build", SPLIT_MODE)]


@pytest.mark.parametrize("refusal, part", OF_THE_ARGUMENTS)
@pytest.mark.parametrize("around", ["{}\nfreeing 3 buffers", "buffers of 512 tokens\n{}\n0 buffers left",
                                    "load_backend: loaded CUDA backend\nbuffers: 2\n{}\nfailed to allocate a buffer",
                                    "loading model\n{}\nfreeing 3 buffers", "failed to allocate 3 buffers\n{}", "CUDA0 buffer size = 12 MiB\n{}",
                                    "......\n{}\nfreeing 3 buffers", "load_tensors: 3 buffers\n\n\nstopped\nstopped\n{}\nfreeing 3 buffers",
                                    "Loading model\n{}\nfreeing 3 buffers", "main: load_backend: 3\n{}\nfreeing 3 buffers"])
def test_a_refusal_of_the_arguments_is_kept_beside_lines_about_buffers(refusal, part, around):
    assert refused_part(around.format(refusal)) == part


@pytest.mark.parametrize("refusal, part", OF_THE_ARGUMENTS)
def test_a_refusal_of_the_arguments_that_is_not_alone_on_its_line_stays_in_doubt(refusal, part):
    assert refused_part(f"{refusal}: 3 buffers") == ""


def test_a_refusal_of_the_arguments_beside_buffers_is_not_asked_again_after_a_restart(tmp_path):
    says = f"{OF_THE_ARGUMENTS[0][0]}\nfreeing 3 buffers\n".encode()
    for tried in ([("tensor", "q8_0"), ("layer", "q8_0")], [("layer", "q8_0")]):
        pool, launcher = split_pool(tmp_path, SplitRuntime(says=says), **BY_TENSOR)
        load_once(pool)
        assert launcher.tried == tried
        pool.shutdown()


@pytest.mark.parametrize("line, part, names_one", [
    ("SPLIT_MODE_TENSOR and KV cache quantization not implemented for architecture 'rwkv7'", CACHE_TYPE, True),
    ("split mode tensor: kv cache type q8_0 is not supported for arch rwkv7", CACHE_TYPE, True),
    ("split mode tensor: kv cache type q8_0 is not supported by this model", CACHE_TYPE, True),
    ("split mode tensor: kv cache type q8_0 is not supported with rwkv7", CACHE_TYPE, True),
    ("kv cache type q8_0 is not supported with split mode tensor for a mixture of experts", CACHE_TYPE, True),
    ("moe cache is not supported with split mode tensor for architecture 'rwkv7'", EXPERT_CACHE, True),
    ("moe cache is not supported with split mode tensor", EXPERT_CACHE, False),
    ("moe cache is not supported with split mode tensor for this arch", EXPERT_CACHE, True),
    ("moe cache is not supported with split mode tensor for this architecture", EXPERT_CACHE, True),
    ("moe cache is not supported with split mode tensor by often used architectures", EXPERT_CACHE, True),
    ("moe cache is not supported with split mode tensor by often used models", EXPERT_CACHE, True),
    ("moe cache is not supported with split mode tensor for RWKV7", EXPERT_CACHE, True),
    ("moe cache is not supported with split mode tensor for this model\nmoe cache is not supported with split mode tensor", EXPERT_CACHE, False),
    ("runtime_init_from_model: simultaneous use of SPLIT_MODE_TENSOR and KV cache quantization not implemented", CACHE_TYPE, False),
    ("moe cache is not supported with split mode tensor\nkv cache type q8_0 is not supported with split mode tensor by this model",
     EXPERT_CACHE, False),
])
def test_a_refusal_that_names_a_kind_of_model_is_told_from_one_for_all(line, part, names_one):
    assert refusal_in(line, "rwkv7") == (part, names_one)


@pytest.mark.parametrize("architecture, names_one", [("", False), ("tens", False), ("sor", False), ("m.e", False), ("MOE", True)])
def test_only_the_whole_name_of_the_architecture_names_a_kind_of_model(architecture, names_one):
    assert refusal_in("error: moe cache is not supported with split mode tensor", architecture) == (EXPERT_CACHE, names_one)


def test_the_architecture_is_a_known_word_in_capitals_too():
    assert refused_part("split mode tensor is not supported for architecture 'mix'", "MIX") == SPLIT_MODE


def test_an_architecture_that_ends_like_the_expert_cache_does_not_name_one():
    assert refused_part("olmoe cache type q8_0 is not supported with split mode tensor", "olmoe") == CACHE_TYPE


@pytest.mark.parametrize("dots", ["..", "... 3", "x...", "... stopped"])
def test_dots_beside_a_refusal_do_not_hide_it(dots):
    assert refused_part(f"needed 2048 MiB\n{dots}\n{MADE_UP_REFUSAL.decode()}") == CACHE_TYPE


def test_a_lack_of_memory_is_tried_again_after_a_restart(tmp_path):
    for says in (b"split 1: cannot use 2048 MiB of vram for the kv cache\n", b"split 1: allocation of the kv cache didn't work\n"):
        pool, _ = split_pool(tmp_path, SplitRuntime(says=says), **BY_TENSOR)
        load_once(pool)
        pool.shutdown()
        pool, launcher = split_pool(tmp_path, SplitRuntime(refused=()), **BY_TENSOR)
        assert load_once(pool).plan.split_note == "" and launcher.tried == [("tensor", "q8_0")]
        pool.shutdown()


def test_the_log_of_a_refused_start_is_looked_through_once(tmp_path, monkeypatch):
    looked_through, look_through = [], splits.clear_refusals
    monkeypatch.setattr(splits, "clear_refusals", lambda *arguments: looked_through.append(arguments) or look_through(*arguments))
    pool, launcher = split_pool(tmp_path, SplitRuntime(), **BY_TENSOR)
    load_once(pool)
    assert launcher.tried == [("tensor", "q8_0"), ("layer", "q8_0")] and len(looked_through) == 1
    pool.shutdown()


REPEATED = ["a", " ", ".", "-", "_", "'", "1 ", "1.", "E ", "\n", " \n", "...\n", ".... ", "cache ", "type ", "quanti", "cache of ", "cache for x ", "moe_",
            "expert ", "expert-a", "moe kv", "not ", "n't ", "not yet ", "only ", "cannot be ", "requires ", "split", "split mode ", "error: ", "--split",
            "load", "alloc ", "buffer ", "size ", "the model ", "memory", "memory ", "mix"]
LENGTHS = [32 * 1024, 64 * 1024, 128 * 1024]
MOST_GROWTH_WHEN_DOUBLED = 3
TOO_SHORT_TO_COMPARE_SECONDS = 0.002
MEASURED_AT_MOST = 3


def seconds_taken(work, text):
    began = time.thread_time()
    work(text)
    return max(time.thread_time() - began, TOO_SHORT_TO_COMPARE_SECONDS)


def grows_with_the_length(work, repeated):
    seconds = []
    for length in LENGTHS:
        seconds.append(seconds_taken(work, repeated * (length // len(repeated))))
        if len(seconds) > 1 and seconds[-1] > MOST_GROWTH_WHEN_DOUBLED * seconds[-2]:
            return False
    return True


def first_slow_text(work):
    return next((repeated for repeated in REPEATED if not any(grows_with_the_length(work, repeated) for _ in range(MEASURED_AT_MOST))), None)


def patterns_of_the_file():
    return {name: value for name, value in vars(splits).items() if isinstance(value, re.Pattern)}


@pytest.mark.parametrize("name", patterns_of_the_file())
def test_no_pattern_takes_longer_than_the_text_grows(name):
    pattern = patterns_of_the_file()[name]
    assert first_slow_text(lambda text: sum(1 for _ in pattern.finditer(text))) is None


def test_looking_through_a_log_takes_no_longer_than_it_grows():
    assert first_slow_text(lambda text: refusal_in(f"unsupported split mode {text}", "mix")) is None


def test_at_most_the_last_64_kb_of_a_log_are_read(tmp_path):
    log, refusal = tmp_path / "model.log", MADE_UP_REFUSAL.decode()
    earlier, last = "stopped\n" * 10, "x" * (64 * 1024 - 1) + "\n"
    log.write_text(f"{earlier}{last}")
    assert splits.last_part_of(log, len(earlier)) == last and splits.last_part_of(log, len(earlier) + 1) == last[1:]
    assert splits.last_part_of(log, 0) == splits.CUT_OFF + last and splits.last_part_of(tmp_path / "none.log", 0) == ""
    log.write_text(refusal + last)
    assert refused_part(splits.last_part_of(log, 0)) == ""
    log.write_text(last + "stopped\nstopped\n" + refusal)
    assert refused_part(splits.last_part_of(log, 0)) == CACHE_TYPE


@pytest.mark.parametrize("refusal", [MADE_UP_REFUSAL.decode(), "error: --cache-type-k q8_0 cannot be used with --split-mode tensor\n"])
def test_a_refusal_at_the_place_where_a_log_is_cut_off_is_in_doubt(tmp_path, refusal):
    log = tmp_path / "model.log"
    log.write_text("out of memory\n" + "stopped\n" * (64 * 1024 // 8) + refusal)
    assert refused_part(splits.last_part_of(log, 0)) == CACHE_TYPE
    for rest_of_the_line_before, part in (("", ""), ("ped\n", CACHE_TYPE)):
        kept = rest_of_the_line_before + refusal
        log.write_text("out of memory\nstop" + kept.ljust(64 * 1024, "\n"))
        assert refused_part(splits.last_part_of(log, 0)) == part


def test_a_refused_start_reads_no_more_than_the_last_part_of_its_log(tmp_path):
    says = MADE_UP_REFUSAL + b"x" * (64 * 1024) + b"\n"
    pool, _ = split_pool(tmp_path, SplitRuntime(says=says), **BY_TENSOR)
    read, look = [], splits.clear_refusals
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(splits, "clear_refusals", lambda *arguments: read.append(arguments[0]) or look(*arguments))
        load_once(pool)
    assert len(read) == 1 and len(read[0]) <= len(splits.CUT_OFF) + 64 * 1024
    pool.shutdown()


def test_the_part_named_most_exactly_is_the_refused_one():
    assert refused_part("unsupported split mode: tensor\nmoe cache is not supported with split mode tensor") == EXPERT_CACHE
    assert refused_part(f"unsupported split mode: tensor\n{MADE_UP_REFUSAL.decode()}") == CACHE_TYPE


def test_only_a_refused_cache_type_is_remembered_as_one(tmp_path):
    pool, launcher = split_pool(tmp_path, SplitRuntime(says=b"moe cache is not supported with split mode tensor\n"), **BY_TENSOR)
    load_once(pool)
    assert launcher.tried == [("tensor", "q8_0"), ("layer", "q8_0")]
    assert not pool.refused_splits.holds(*pool._split_pair(pool.plan(pool.store.get("mix:latest"), None), "tensor"))
    pool.shutdown()
