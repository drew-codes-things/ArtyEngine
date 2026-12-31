import logging
import os
from dataclasses import replace
from functools import partial

import pytest

from arty_engine import gpu, runner
from arty_engine.gpu import MIB, GpuMemory, room_before_the_kernel_kills_mb
from arty_engine.loadmode import DIRECT, LOCKED, MAPPED
from arty_engine.runner import FOREVER, LEAST_RUNTIME_RAM_MB, LOADED, NO_ROOM, RUNTIME_RAM_MB, TunedChoice, runtime_ram_mb
from fake_runner import FakeLauncher
from test_load_modes import ANSWER, make_pool, remember
from test_processor_wiring import hybrid

LARGE, SMALL, EMBEDDER, LOOKER = "qwen3:14b", "untemplated:latest", "nomic-embed-text:latest", "looker:9b"
LIMIT_MB, ENGINE_MB, SMALL_RUNTIME_MB = 6500, 100, 3230
CACHE_MB = 1024
BIG_FILE_MB, ROOMY_CARD_MB = 16000, 100000
CHAT_MB, EMBEDDER_MB, ONE_MODEL_AND_A_SMALL_ONE_MB = 3100, 500, 5120
LAYERS = 40
ONE_BIG_MODEL_MB = 18500
BESIDE_TWO_SMALL_ONES = {"limit_mb": ONE_BIG_MODEL_MB, "big": (LARGE,), "taken_mb": {LARGE: 16500, SMALL: 1200, EMBEDDER: 1200}}


class Machine:
    def __init__(self, tmp_path, limit_mb: int | None = LIMIT_MB, runtime_mb: int = SMALL_RUNTIME_MB, big: tuple = (LARGE, SMALL, LOOKER),
                 taken_mb: dict | None = None, **settings):
        self.launcher = FakeLauncher(ANSWER)
        self.limit_mb, self.runtime_mb, self.taken_mb = limit_mb, runtime_mb, taken_mb or {}
        self.pool, self.store, _ = make_pool(tmp_path, launcher=self.launcher, gpu_backend="cuda", free_mb=ROOMY_CARD_MB, **settings)
        for name in big:
            os.truncate(self.store.get(name).model_path, BIG_FILE_MB * MIB)
        self.pool.ram_under_limit = self.room_mb

    def room_mb(self) -> int | None:
        running = [process.arguments[process.arguments.index("-a") + 1] for process in self.launcher.launched if process.returncode is None]
        used_mb = sum(self.taken_mb.get(name, self.runtime_mb) for name in running)
        return None if self.limit_mb is None else max(0, self.limit_mb - ENGINE_MB - used_mb)

    def load(self, name: str, **request):
        return self.pool.acquire(self.store.get(name), None, **request)[0]

    def load_once(self, name: str, **request) -> None:
        self.pool.release(self.load(name, **request), FOREVER)

    @property
    def loaded(self) -> list[str]:
        return [runner.name for runner in self.pool.loaded()]


@pytest.fixture
def machine_with(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    machines = []

    def make(**settings) -> Machine:
        machines.append(Machine(tmp_path, **settings))
        return machines[-1]
    yield make
    for machine in machines:
        machine.pool.shutdown()


def test_an_idle_model_leaves_first_when_both_do_not_fit_in_the_machine_s_memory(machine_with, caplog):
    machine = machine_with()
    machine.load_once(SMALL)
    machine.load_once(LARGE)
    assert machine.loaded == [LARGE] and machine.pool.evictions == 1
    assert (f"unloading {SMALL} to make room for {LARGE}: it needs ~{RUNTIME_RAM_MB + CACHE_MB} MiB of the machine's memory and "
            "2658 MiB is usable under the engine's limit") in caplog.text


@pytest.mark.parametrize("settings", [{"limit_mb": None}, {"limit_mb": 10000}, {"cache_ram_mb": 0}])
def test_both_stay_without_a_limit_or_with_room_for_both(machine_with, settings):
    machine = machine_with(**settings)
    machine.load_once(SMALL)
    machine.load_once(LARGE)
    assert machine.loaded == [SMALL, LARGE] and machine.pool.evictions == 0


def test_only_as_many_models_leave_as_needed_the_longest_unused_first(machine_with):
    machine = machine_with(limit_mb=6000, runtime_mb=1000)
    for name in (SMALL, EMBEDDER, LARGE):
        machine.load_once(name)
    assert machine.loaded == [SMALL, EMBEDDER, LARGE]
    machine.load_once(LOOKER)
    assert machine.loaded == [EMBEDDER, LARGE, LOOKER]


def test_a_running_answer_is_not_cut_and_not_waited_for(machine_with, caplog):
    machine = machine_with()
    machine.load(SMALL)
    machine.load_once(LARGE)
    assert machine.loaded == [SMALL, LARGE]
    assert f"{LARGE} loads beside {SMALL} all the same" in caplog.text


def test_the_main_model_does_not_leave_for_a_smaller_one(machine_with):
    machine = machine_with(main_model=LARGE)
    machine.load_once(LARGE)
    machine.load_once(SMALL)
    assert machine.loaded == [LARGE, SMALL]


def test_a_smaller_main_model_leaves_for_a_larger_model(machine_with):
    machine = machine_with(main_model=SMALL)
    machine.load_once(SMALL)
    machine.load_once(LARGE)
    assert machine.loaded == [LARGE]


def test_warming_the_main_model_waits_until_it_fits_and_unloads_nothing(machine_with):
    machine = machine_with(main_model=LARGE)
    machine.load_once(SMALL)
    assert machine.pool.warm_load(machine.store.get(LARGE)) == NO_ROOM and machine.loaded == [SMALL]
    machine.pool.unload(SMALL)
    assert machine.pool.warm_load(machine.store.get(LARGE)) == LOADED and machine.loaded == [LARGE]


def test_a_model_alone_loads_however_low_the_limit_is(machine_with):
    machine = machine_with(limit_mb=200, main_model=LARGE)
    assert machine.pool.warm_load(machine.store.get(LARGE)) == LOADED
    machine.pool.unload(LARGE)
    machine.load_once(LARGE)
    assert machine.loaded == [LARGE]


def needed_beside_the_runtime(machine, name: str, **changes) -> int:
    plan = machine.pool.plan(machine.store.get(name), 1024, **changes)
    return machine.pool.ram_needed_mb(plan) - runtime_ram_mb(plan)


@pytest.mark.parametrize("extra_args, cache_mb", [([], 512), (["--cache-ram", "300"], 300), (["-cram=0"], 0), (["-cram", "-1"], CACHE_MB)])
def test_the_prompt_cache_counts_as_the_runtime_is_told(machine_with, extra_args, cache_mb):
    machine = machine_with(cache_ram_mb=512, extra_args={LARGE: extra_args})
    assert needed_beside_the_runtime(machine, LARGE) == cache_mb


def test_an_embedding_model_has_no_prompt_cache(machine_with):
    assert needed_beside_the_runtime(machine_with(), EMBEDDER) == 0


def test_what_does_not_go_on_the_card_counts(machine_with):
    machine = machine_with()
    whole_mb = machine.pool.full_estimate_mb(machine.pool.plan(machine.store.get(LARGE), 1024))
    assert needed_beside_the_runtime(machine, LARGE, cpu_only=True) == CACHE_MB + whole_mb
    machine.pool.memories = lambda: [GpuMemory(total_mb=whole_mb, used_mb=40)]
    assert needed_beside_the_runtime(machine, LARGE) == CACHE_MB + 40


@pytest.mark.parametrize("asked", [{}, {"cpu_only": True}], ids=["on the card", "on the processor"])
@pytest.mark.parametrize("first, second", [(SMALL, EMBEDDER), (EMBEDDER, SMALL)])
def test_a_chat_and_an_embedder_that_fit_stay_together_however_they_take_turns(machine_with, asked, first, second):
    machine = machine_with(limit_mb=ONE_MODEL_AND_A_SMALL_ONE_MB, big=(), taken_mb={SMALL: CHAT_MB, EMBEDDER: EMBEDDER_MB})
    for name in (first, second) * 3:
        machine.load_once(name, **(asked if name == SMALL else {}))
    assert machine.loaded == [first, second] and machine.pool.evictions == 0


def test_models_the_estimate_parted_stay_together_once_they_were_measured(machine_with):
    machine = machine_with(limit_mb=4500, runtime_mb=1000)
    machine.load_once(SMALL)
    machine.load_once(LARGE)
    assert machine.loaded == [LARGE]
    for name in (SMALL, LARGE) * 3:
        machine.load_once(name)
    assert machine.loaded == [LARGE, SMALL] and machine.pool.evictions == 1


def test_two_big_models_never_run_together_however_often_they_take_turns(machine_with):
    machine = machine_with()
    for name in (SMALL, LARGE) * 3:
        machine.load_once(name)
        assert machine.loaded == [name]


def test_what_a_runtime_grew_to_counts_for_its_next_load(machine_with):
    machine = machine_with(limit_mb=6000, taken_mb={SMALL: 1000, EMBEDDER: EMBEDDER_MB}, cache_ram_mb=0)
    machine.load_once(SMALL)
    machine.taken_mb[SMALL] = 5000
    machine.pool.unload(SMALL)
    assert machine.pool.ram_needed_mb(machine.pool.plan(machine.store.get(SMALL), None)) == 5000
    machine.load_once(EMBEDDER)
    machine.load_once(SMALL)
    assert machine.loaded == [SMALL]


def test_what_a_runtime_grew_to_counts_even_when_its_own_load_was_not_measured(machine_with):
    machine = machine_with(limit_mb=20000, taken_mb={LARGE: 1000})
    machine.load_once(LARGE)
    machine.pool.unload(LARGE)
    answering = machine.load(SMALL)
    machine.load_once(LARGE)
    machine.pool.release(answering, FOREVER)
    machine.taken_mb[LARGE] = 5000
    machine.pool.unload(LARGE)
    assert needed_mb(machine, LARGE) == 5000


def needed_mb(machine, name: str, ctx: int | None = None) -> int:
    return machine.pool.ram_needed_mb(machine.pool.plan(machine.store.get(name), ctx))


def test_a_measured_load_holds_for_its_context_and_smaller_ones(machine_with):
    machine = machine_with(taken_mb={LARGE: 1300})
    machine.pool.release(machine.pool.acquire(machine.store.get(LARGE), 8192)[0], FOREVER)
    machine.pool.unload(LARGE)
    assert [needed_mb(machine, LARGE, ctx) for ctx in (4096, 8192, 16384)] == [1300 + CACHE_MB, 1300 + CACHE_MB, RUNTIME_RAM_MB + CACHE_MB]


def test_what_no_longer_goes_on_the_card_counts_beside_a_measured_load(machine_with):
    machine = machine_with(taken_mb={LARGE: 1300})
    machine.load_once(LARGE)
    machine.pool.unload(LARGE)
    plan = machine.pool.plan(machine.store.get(LARGE), None)
    machine.pool.memories = lambda: [GpuMemory(total_mb=machine.pool.full_estimate_mb(plan), used_mb=700)]
    assert machine.pool.ram_needed_mb(plan) == 1300 + CACHE_MB + 700


def test_a_load_beside_a_running_answer_is_not_taken_as_measured(machine_with):
    machine = machine_with(limit_mb=20000)
    before = needed_mb(machine, LARGE)
    machine.load(SMALL)
    machine.load_once(LARGE)
    assert needed_mb(machine, LARGE) == before


@pytest.mark.parametrize("file_mb, runtime_mb", [(0, LEAST_RUNTIME_RAM_MB), (4096, 1024), (BIG_FILE_MB, RUNTIME_RAM_MB)])
def test_the_runtime_of_a_smaller_file_is_taken_to_need_less(machine_with, file_mb, runtime_mb):
    machine = machine_with(big=())
    if file_mb:
        os.truncate(machine.store.get(LARGE).model_path, file_mb * MIB)
    assert runtime_ram_mb(machine.pool.plan(machine.store.get(LARGE), 1024)) == runtime_mb


def test_a_model_with_a_request_waiting_stays(machine_with):
    machine = machine_with()
    machine.load_once(SMALL)
    machine.pool.queued = lambda name: name == SMALL
    machine.load_once(LARGE)
    assert machine.loaded == [SMALL, LARGE] and machine.pool.evictions == 0


def test_a_pool_reads_the_limit_the_kernel_kills_at(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "room_before_the_kernel_kills_mb", lambda: 4321)
    pool, _, _ = make_pool(tmp_path)
    assert pool.ram_under_limit() == 4321
    pool.shutdown()


def test_the_file_cache_counts_as_room_before_the_kernel_kills(tmp_path, monkeypatch):
    folder = tmp_path / "cgroup" / "engine"
    folder.mkdir(parents=True)
    for name, text in {"memory.max": 6500 * MIB, "memory.current": 6400 * MIB, "memory.stat": f"active_file {3000 * MIB}"}.items():
        (folder / name).write_text(f"{text}\n")
    (tmp_path / "listing").write_text("0::/engine\n")
    monkeypatch.setattr(gpu, "cgroup_room_mb", partial(gpu.cgroup_room_mb, tmp_path / "cgroup", tmp_path / "listing"))
    assert room_before_the_kernel_kills_mb() == 3100


def test_a_chat_measured_memory_mapped_does_not_count_for_direct_reads(machine_with):
    machine = machine_with(limit_mb=ONE_MODEL_AND_A_SMALL_ONE_MB, big=(), taken_mb={SMALL: 600, EMBEDDER: EMBEDDER_MB})
    os.truncate(machine.store.get(SMALL).model_path, 4000 * MIB)
    machine.load_once(SMALL, cpu_only=True)
    machine.pool.unload(SMALL)
    remember(machine.pool, machine.store, {MAPPED: 9.0, DIRECT: 4.0}, SMALL)
    machine.taken_mb[SMALL] = 4600
    machine.load_once(EMBEDDER)
    machine.load_once(SMALL, cpu_only=True)
    assert machine.loaded == [SMALL] and machine.room_mb() > 0


def reads_directly(machine) -> None:
    remember(machine.pool, machine.store, {MAPPED: 9.0, DIRECT: 4.0}, LARGE)


def is_locked(machine) -> None:
    remember(machine.pool, machine.store, {MAPPED: 9.0, LOCKED: 2.0}, LARGE)


def has_another_file(machine) -> None:
    os.utime(machine.store.get(LARGE).model_path, (1, 1))


def keeps_layers_in_ram(machine) -> None:
    machine.pool._tuned_choice = lambda plan: TunedChoice("tuned", {"gpu_layers": 7})


def has_another_cache(machine) -> None:
    machine.pool._tuned_choice = lambda plan: TunedChoice("tuned", {"kv_cache_type": "f16"})


def gets_two_slots(machine) -> None:
    machine.pool._with_guess_and_slots = lambda plan: replace(plan, fitted_slots=2)


def part_in_ram(whole_mb: int, layers: int) -> int:
    return -(-whole_mb * layers // LAYERS)


def layers_off_the_card_mb(machine, on_card: int) -> int:
    launched = machine.pool._as_it_would_launch(machine.pool.plan(machine.store.get(LARGE), None))
    return part_in_ram(machine.pool.full_estimate_mb(launched), LAYERS + 1 - on_card)


@pytest.mark.parametrize("change, on_card", [(reads_directly, None), (is_locked, None), (has_another_file, None), (keeps_layers_in_ram, 7),
                                             (has_another_cache, None), (gets_two_slots, None)])
def test_a_measured_load_counts_only_for_a_load_like_it(machine_with, change, on_card):
    machine = machine_with(taken_mb={LARGE: 1300}, parallel="auto")
    unmeasured_mb = needed_mb(machine, LARGE)
    machine.load_once(LARGE)
    machine.pool.unload(LARGE)
    assert needed_mb(machine, LARGE) == 1300 + CACHE_MB
    change(machine)
    assert needed_mb(machine, LARGE) == unmeasured_mb + (layers_off_the_card_mb(machine, on_card) if on_card else 0)
    machine.load_once(LARGE)
    assert needed_mb(machine, LARGE) == 1300 + CACHE_MB


@pytest.mark.parametrize("asked", [{"load_mode": "none"}, {"load_mode": LOCKED}, {"load_mode": DIRECT}, {"gpu_layers": 7}])
def test_a_measured_load_does_not_count_for_a_request_with_other_options(machine_with, asked):
    machine = machine_with(taken_mb={LARGE: 1300})
    unmeasured_mb = needed_mb(machine, LARGE)
    machine.load_once(LARGE)
    in_ram_mb = layers_off_the_card_mb(machine, asked["gpu_layers"]) if "gpu_layers" in asked else 0
    assert machine.pool.ram_needed_mb(machine.pool.plan(machine.store.get(LARGE), None, load_options=asked)) == unmeasured_mb + in_ram_mb


def test_a_load_measured_on_one_card_does_not_count_for_another(machine_with):
    machine = machine_with(taken_mb={LARGE: 1300})
    unmeasured_mb = needed_mb(machine, LARGE)
    machine.load_once(LARGE)
    plan = machine.pool.plan(machine.store.get(LARGE), None)
    assert machine.pool.ram_needed_mb(plan) == 1300 + CACHE_MB
    assert machine.pool.ram_needed_mb(replace(plan, settings={"gpu": "GPU-1"})) == unmeasured_mb


def test_what_was_measured_counts_again_once_the_model_loads_that_way_again(machine_with):
    machine = machine_with(taken_mb={LARGE: 1300})
    machine.load_once(LARGE)
    remember(machine.pool, machine.store, {DIRECT: 4.0}, LARGE)
    remember(machine.pool, machine.store, {MAPPED: 4.0}, LARGE)
    assert needed_mb(machine, LARGE) == RUNTIME_RAM_MB + CACHE_MB
    remember(machine.pool, machine.store, {}, LARGE)
    assert needed_mb(machine, LARGE) == 1300 + CACHE_MB


def test_a_load_while_another_model_was_used_is_not_taken_as_measured(machine_with):
    machine = machine_with(limit_mb=20000)
    before = needed_mb(machine, LARGE)
    machine.load_once(SMALL)
    launch = machine.pool.launcher

    def launch_while_the_other_answers(arguments, **kwargs):
        machine.pool.runners[SMALL].last_used += 1
        machine.taken_mb[SMALL] = 500
        return launch(arguments, **kwargs)
    machine.pool.launcher = launch_while_the_other_answers
    machine.load_once(LARGE)
    assert needed_mb(machine, LARGE) == before


def test_the_loads_of_a_load_test_are_not_taken_as_measured(machine_with):
    machine = machine_with(taken_mb={LARGE: 1300})
    before = needed_mb(machine, LARGE)
    assert machine.pool.time_load_modes(machine.store.get(LARGE))["recorded"]
    assert needed_mb(machine, LARGE) == before


def test_a_runtime_that_took_little_is_still_taken_to_need_the_least(machine_with):
    machine = machine_with(taken_mb={LARGE: 40})
    machine.load_once(LARGE)
    assert needed_mb(machine, LARGE) == LEAST_RUNTIME_RAM_MB + CACHE_MB


def test_an_extra_runtime_counts_in_full_at_its_first_load_however_small_the_model(machine_with):
    machine = machine_with(big=())
    plan = machine.pool.plan(machine.store.get(LARGE), 1024)
    assert machine.pool.ram_needed_mb(plan) == LEAST_RUNTIME_RAM_MB + CACHE_MB
    machine.pool.extras.is_extra = lambda name: True
    assert machine.pool.ram_needed_mb(plan) == RUNTIME_RAM_MB + CACHE_MB


def save_tuning(machine, settings: dict) -> None:
    machine.pool.processor = hybrid()
    key = machine.pool._tuning_key(machine.pool.plan(machine.store.get(LARGE), None))
    machine.pool.tuning.note_winner(key, {"model": LARGE, "settings": settings, "why": "made up"})


def test_a_model_kept_off_the_card_by_hand_still_needs_its_memory_after_a_tuning_of_its_threads(machine_with):
    machine = machine_with(**BESIDE_TWO_SMALL_ONES, model_settings={LARGE: {"gpu_layers": 0, "load_mode": DIRECT}})
    machine.load_once(LARGE)
    machine.pool.unload(LARGE)
    save_tuning(machine, {"threads": 2})
    for name in (SMALL, EMBEDDER, LARGE):
        machine.load_once(name)
    assert machine.loaded == [LARGE] and machine.pool.runners[LARGE].plan.tuned.settings == {"threads": 2}


@pytest.mark.parametrize("mode", [{}, {"load_mode": MAPPED}, {"load_mode": DIRECT}, {"load_mode": LOCKED}])
def test_layers_kept_off_the_card_count_at_the_first_load_in_every_load_mode(machine_with, mode):
    machine = machine_with(**BESIDE_TWO_SMALL_ONES, model_settings={LARGE: {"gpu_layers": 0, **mode}})
    for name in (SMALL, EMBEDDER, LARGE):
        machine.load_once(name)
    assert machine.loaded == [LARGE]


def has_tuned_threads(machine) -> dict:
    save_tuning(machine, {"threads": 2})
    return {}


@pytest.mark.parametrize("change", [has_tuned_threads, lambda machine: {"threads": 3}, lambda machine: {"prompt_threads": 3}])
def test_a_measured_load_counts_whatever_the_threads_are(machine_with, change):
    machine = machine_with(taken_mb={LARGE: 1300}, model_settings={LARGE: {"gpu_layers": 0}})
    machine.load_once(LARGE)
    asked = change(machine)
    assert machine.pool.ram_needed_mb(machine.pool.plan(machine.store.get(LARGE), None, load_options=asked)) == 1300 + CACHE_MB


@pytest.mark.parametrize("on_card, in_ram", [(0, LAYERS), (1, LAYERS), (10, 31), (LAYERS, 1), (LAYERS + 1, 0), (99, 0), ("all", 0),
                                             ("auto", 0)])
def test_the_layers_the_card_does_not_get_count(machine_with, on_card, in_ram):
    machine = machine_with(model_settings={LARGE: {"gpu_layers": on_card}})
    whole_mb = machine.pool.full_estimate_mb(machine.pool.plan(machine.store.get(LARGE), 1024))
    assert needed_beside_the_runtime(machine, LARGE) == CACHE_MB + part_in_ram(whole_mb, in_ram)


@pytest.mark.parametrize("settings, extra_args, asked", [({}, ["-ngl", "10"], {}), ({"gpu_layers": "all"}, ["--gpu-layers=10"], {}),
                                                         ({"gpu_layers": "all"}, [], {"gpu_layers": 10})])
def test_layers_kept_off_the_card_another_way_count_too(machine_with, settings, extra_args, asked):
    machine = machine_with(model_settings={LARGE: settings}, extra_args={LARGE: extra_args})
    whole_mb = machine.pool.full_estimate_mb(machine.pool.plan(machine.store.get(LARGE), 1024))
    assert needed_beside_the_runtime(machine, LARGE, load_options=asked) == CACHE_MB + part_in_ram(whole_mb, 31)


@pytest.mark.parametrize("settings, extra_args", [({"tensor_overrides": ["blk\\.1\\..*=CPU"]}, []), ({}, ["-ot", "blk=CPU"]),
                                                  ({}, ["--n-cpu-moe=4"])])
def test_a_model_with_an_unknown_part_off_the_card_counts_as_a_whole(machine_with, settings, extra_args):
    machine = machine_with(model_settings={LARGE: settings}, extra_args={LARGE: extra_args})
    whole_mb = machine.pool.full_estimate_mb(machine.pool.plan(machine.store.get(LARGE), 1024))
    assert needed_beside_the_runtime(machine, LARGE) == CACHE_MB + whole_mb


@pytest.mark.parametrize("settings, extra_args", [({"tensor_overrides": ["blk=CUDA1"]}, []), ({}, ["-ot", "blk=CUDA1"]),
                                                  ({}, ["--override-tensor=a=CUDA0,b=CUDA1"])])
def test_parts_put_on_another_card_do_not_count_as_kept_off_it(machine_with, settings, extra_args):
    machine = machine_with(model_settings={LARGE: settings}, extra_args={LARGE: extra_args})
    machine.pool.memories = lambda: [GpuMemory(ROOMY_CARD_MB, 0)] * 2
    assert needed_beside_the_runtime(machine, LARGE) == CACHE_MB


@pytest.mark.parametrize("by_setting", [False, True])
@pytest.mark.parametrize("place", ["CPU0", "CUDA2", "CUDA9", "ROCm0", "cuda0", "CUDA", "CUDA_Host", "made-up1"])
def test_a_place_that_is_no_card_of_this_machine_counts_as_its_memory(machine_with, place, by_setting):
    given = {"model_settings": {LARGE: {"tensor_overrides": [f"blk={place}"]}}} if by_setting else {"extra_args": {LARGE: ["-ot", f"blk={place}"]}}
    machine = machine_with(**given)
    machine.pool.memories = lambda: [GpuMemory(ROOMY_CARD_MB, 0)] * 2
    whole_mb = machine.pool.full_estimate_mb(machine.pool.plan(machine.store.get(LARGE), 1024))
    assert needed_beside_the_runtime(machine, LARGE) == CACHE_MB + whole_mb


@pytest.mark.parametrize("choice, cards", [("first", {"CUDA0"}), ("auto", {"CUDA0", "CUDA1"}),
                                          ([{"id": "first", "weight": 1}, {"id": "second", "weight": 1}], {"CUDA0", "CUDA1"})])
def test_a_model_kept_on_chosen_cards_knows_only_those(machine_with, choice, cards):
    machine = machine_with()
    machine.pool.memories = lambda: [GpuMemory(ROOMY_CARD_MB, 0)] * 2
    plan = machine.pool.plan(machine.store.get(LARGE), 1024)
    plan = replace(plan, settings={**plan.settings, "gpu": choice})
    assert machine.pool._names_of_cards(plan) == cards


@pytest.mark.parametrize("visible, is_there", [("0", False), ("0,1", True), ("", False)])
def test_a_card_hidden_from_the_runtime_is_not_there(machine_with, monkeypatch, visible, is_there):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    machine = machine_with(extra_args={LARGE: ["-ot", "blk=CUDA1"]})
    machine.pool.memories = lambda: [GpuMemory(ROOMY_CARD_MB, 0)] * 2
    whole_mb = machine.pool.full_estimate_mb(machine.pool.plan(machine.store.get(LARGE), 1024))
    assert machine.pool._kept_off_the_card_mb(machine.pool.plan(machine.store.get(LARGE), 1024)) == (0 if is_there else whole_mb)


@pytest.mark.parametrize("extra_args", [["-ot", "a=CUDA0,b=CPU"], ["-ot", "a=CPU", "-ot", "b=CUDA0"], ["-ot", "a=CUDA_Host"], ["-ot"],
                                        ["-ot", "a=CUDA0", "--cpu-moe"]])
def test_one_part_that_may_be_off_the_card_counts_the_whole_model(machine_with, extra_args):
    machine = machine_with(extra_args={LARGE: extra_args})
    whole_mb = machine.pool.full_estimate_mb(machine.pool.plan(machine.store.get(LARGE), 1024))
    assert needed_beside_the_runtime(machine, LARGE) == CACHE_MB + whole_mb


def test_layers_of_a_model_that_does_not_say_how_many_it_has_count_as_a_whole(machine_with):
    machine = machine_with(model_settings={LOOKER: {"gpu_layers": 10}})
    whole_mb = machine.pool.full_estimate_mb(machine.pool.plan(machine.store.get(LOOKER), 1024))
    assert needed_beside_the_runtime(machine, LOOKER) == CACHE_MB + whole_mb


def test_a_cache_kept_off_the_card_counts(machine_with):
    machine = machine_with(model_settings={LARGE: {"gpu_layers": "all", "kv_offload": False}})
    plan = machine.pool.plan(machine.store.get(LARGE), 1024)
    assert needed_beside_the_runtime(machine, LARGE) == CACHE_MB + machine.pool._cache_mb(plan, plan.model)


def test_experts_and_layers_kept_off_the_card_add_up_to_the_whole_model_at_most(machine_with):
    machine = machine_with(model_settings={LARGE: {"gpu_layers": 10, "cpu_moe": True}})
    model = machine.store.get(LARGE)
    whole_mb = machine.pool.full_estimate_mb(machine.pool.plan(model, 1024))
    machine.store.get = lambda name: model
    model.gguf.expert_bytes = 100 * MIB
    assert needed_beside_the_runtime(machine, LARGE) == CACHE_MB + part_in_ram(whole_mb, 31) + 100
    model.gguf.expert_bytes = BIG_FILE_MB * MIB
    assert needed_beside_the_runtime(machine, LARGE) == CACHE_MB + whole_mb


@pytest.mark.parametrize("settings", [{}, {"gpu_layers": "all"}, {"gpu_layers": 99}, {"gpu_layers": "auto"}, {"load_mode": DIRECT},
                                      {"gpu_layers": "all", "load_mode": LOCKED}])
@pytest.mark.parametrize("order", [(LARGE, EMBEDDER), (EMBEDDER, LARGE)])
def test_a_small_embedding_model_stays_beside_the_main_one_on_the_card(machine_with, settings, order):
    machine = machine_with(limit_mb=ONE_MODEL_AND_A_SMALL_ONE_MB, big=(LARGE,), taken_mb={LARGE: 2500, EMBEDDER: EMBEDDER_MB},
                           main_model=LARGE, model_settings={LARGE: settings} if settings else {})
    for name in order * 2:
        machine.load_once(name)
    assert machine.loaded == list(order) and machine.pool.evictions == 0


def test_a_load_whose_settings_cannot_be_read_goes_on_and_counts_with_the_estimate(machine_with, monkeypatch, caplog):
    def unreadable(*_):
        raise OSError("made up")
    machine = machine_with(taken_mb={LARGE: 1300})
    before = needed_mb(machine, LARGE)
    monkeypatch.setattr(runner, "ram_settings", unreadable)
    machine.load_once(LARGE)
    machine.load_once(EMBEDDER)
    assert machine.loaded == [LARGE, EMBEDDER] and needed_mb(machine, LARGE) == before
    assert f"what {LARGE} takes of the machine's memory is not measured: made up" in caplog.text
