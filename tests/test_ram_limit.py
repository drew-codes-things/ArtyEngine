import logging

import pytest

from arty_engine.gpu import GpuMemory
from arty_engine.runner import FOREVER, LOADED, NO_ROOM, RUNTIME_RAM_MB
from fake_runner import FakeLauncher
from test_load_modes import ANSWER, make_pool

LARGE, SMALL, EMBEDDER, LOOKER = "qwen3:14b", "untemplated:latest", "nomic-embed-text:latest", "looker:9b"
LIMIT_MB, ENGINE_MB, SMALL_RUNTIME_MB = 6500, 100, 3230
CACHE_MB = 1024


class Machine:
    def __init__(self, tmp_path, limit_mb: int | None = LIMIT_MB, runtime_mb: int = SMALL_RUNTIME_MB, **settings):
        self.launcher = FakeLauncher(ANSWER)
        self.limit_mb, self.runtime_mb = limit_mb, runtime_mb
        self.pool, self.store, _ = make_pool(tmp_path, launcher=self.launcher, gpu_backend="cuda", **settings)
        self.pool.ram_under_limit = self.room_mb

    def room_mb(self) -> int | None:
        running = sum(process.returncode is None for process in self.launcher.launched)
        return None if self.limit_mb is None else max(0, self.limit_mb - ENGINE_MB - running * self.runtime_mb)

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
    return machine.pool.ram_needed_mb(machine.pool.plan(machine.store.get(name), 1024, **changes)) - RUNTIME_RAM_MB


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
