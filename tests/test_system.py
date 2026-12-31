import sys

import pytest

from arty_engine import processgroup, system, wsl, worker
from arty_engine.backend import Backend
from arty_engine.config import Config
from arty_engine.processgroup import ProcessGroup
from arty_engine.runner import RunnerPool
from arty_engine.store import ModelStore
from arty_engine.system import LINUX, MAC, WINDOWS, System
from arty_engine.worker import WorkerConfig
from fake_mac import apple_silicon, intel_mac, run_on


@pytest.mark.parametrize(("platform", "name"), [("linux", LINUX), ("win32", WINDOWS), ("darwin", MAC), ("freebsd14", "")])
def test_the_system_is_named_in_one_place(monkeypatch, platform, name):
    monkeypatch.setattr(sys, "platform", platform)
    assert system.current().name == name


@pytest.mark.parametrize(("own", "is_apple_silicon"), [
    (apple_silicon(), True), (apple_silicon(machine="x86_64"), True), (intel_mac(), False),
    (System(LINUX, "arm64", lambda command: "1\n"), False), (System(WINDOWS, "ARM64"), False),
], ids=["arm64", "a Python for Intel on Apple Silicon", "Intel", "Linux on ARM", "Windows on ARM"])
def test_apple_silicon_is_told_apart(own, is_apple_silicon):
    assert own.is_apple_silicon is is_apple_silicon


def test_a_program_that_is_missing_or_fails_says_nothing():
    assert system.output_of(("/no/such/program",)) is None and system.output_of(("/bin/false",)) is None


@pytest.mark.parametrize(("own", "variable"), [(apple_silicon(), "DYLD_LIBRARY_PATH"), (System(LINUX), "LD_LIBRARY_PATH")])
def test_the_runtime_finds_its_libraries_by_the_variable_of_the_system(monkeypatch, tmp_path, own, variable):
    run_on(monkeypatch, own)
    for name in ("DYLD_LIBRARY_PATH", "LD_LIBRARY_PATH"):
        monkeypatch.delenv(name, raising=False)
    given = wsl.runtime_environment(["/one", "/two"], "cpu")
    assert {name: given[name] for name in given if name.endswith("LIBRARY_PATH")} == {variable: "/one:/two"}
    environment = worker.worker_environment(str(tmp_path / "arty-runtime-worker"), WorkerConfig(library_path=["/one"]))
    assert environment[variable] == f"/one:{tmp_path.resolve()}"


@pytest.mark.parametrize(("own", "is_guarded"), [(apple_silicon(), True), (intel_mac(), True), (System(LINUX), False), (System(WINDOWS), False)],
                         ids=["Apple Silicon", "Intel Mac", "Linux", "Windows"])
def test_every_runtime_on_a_mac_ends_with_an_engine_that_is_killed(tmp_path, monkeypatch, own, is_guarded):
    run_on(monkeypatch, own)
    config = Config(store=str(tmp_path / "own"), state_dir=str(tmp_path / "state"))
    pool = RunnerPool(config, ModelStore(config.roots), backend=Backend("cpu", "a test", "/opt/runtime/server", ()))
    assert (pool.launcher is ProcessGroup) == is_guarded and pool.extra_launcher is ProcessGroup


def test_a_group_ends_where_the_system_has_no_list_of_processes_in_files(tmp_path, monkeypatch):
    monkeypatch.setattr(processgroup, "PROCESSES", tmp_path / "no-proc")
    process = ProcessGroup(["/bin/sh", "-c", "sleep 60 & exit 0"], start_new_session=True)
    assert process.wait(30) == 0 and not processgroup.still_runs(process.pid)
