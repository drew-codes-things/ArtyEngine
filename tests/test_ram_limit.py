import logging
import os
from functools import partial

import pytest

from arty_engine import gpu
from arty_engine.gpu import MIB, GpuMemory, room_before_the_kernel_kills_mb
from arty_engine.runner import FOREVER, LEAST_RUNTIME_RAM_MB, LOADED, NO_ROOM, RUNTIME_RAM_MB, runtime_ram_mb
from fake_runner import FakeLauncher
from test_load_modes import ANSWER, make_pool

LARGE, SMALL, EMBEDDER, LOOKER = "qwen3:14b", "untemplated:latest", "nomic-embed-text:latest", "looker:9b"
LIMIT_MB, ENGINE_MB, SMALL_RUNTIME_MB = 6500, 100, 3230
CACHE_MB = 1024
BIG_FILE_MB, ROOMY_CARD_MB = 16000, 100000
CHAT_MB, EMBEDDER_MB, ONE_MODEL_AND_A_SMALL_ONE_MB = 3100, 500, 5120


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
