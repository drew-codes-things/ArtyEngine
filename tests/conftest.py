import os
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from arty_engine import backend, extrapath, gpu, runner, server

ONLY_THE_OWNER_WRITES = 0o022


@pytest.fixture
def closed(tmp_path):
    folder = tmp_path / "closed"
    folder.mkdir(mode=0)
    yield folder
    folder.chmod(0o700)


def pytest_configure(config):
    config.addinivalue_line("markers", "time_limit(seconds): fail the test when it is still running after that long")
    os.umask(ONLY_THE_OWNER_WRITES)


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    marker = pyfuncitem.get_closest_marker("time_limit")
    if marker is None:
        return None
    values = {name: pyfuncitem.funcargs[name] for name in pyfuncitem._fixtureinfo.argnames}
    raised = []

    def run():
        try:
            pyfuncitem.obj(**values)
        except BaseException as error:
            raised.append(error)

    running = threading.Thread(target=run, daemon=True)
    running.start()
    running.join(marker.args[0])
    if running.is_alive():
        pytest.fail(f"still running after {marker.args[0]} s")
    if raised:
        raise raised[0]
    return True


@pytest.fixture(scope="session")
def own_folder(tmp_path_factory):
    folder = tmp_path_factory.getbasetemp().resolve()
    if hasattr(os, "chown"):
        os.chown(folder, -1, os.getgid())
        folder.chmod(0o700)
    return folder


@pytest.fixture(autouse=True)
def a_temporary_folder_nobody_else_writes_to(own_folder, monkeypatch):
    above = own_folder.parents
    others_can_replace_in = extrapath.others_can_replace_in
    monkeypatch.setattr(extrapath, "others_can_replace_in", lambda folder: folder not in above and others_can_replace_in(folder))


@pytest.fixture(autouse=True)
def an_nvidia_machine_unless_a_test_names_another(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp("nvidia-machine")
    (root / "dev").mkdir()
    (root / "dev" / "nvidia0").write_text("")
    machine = backend.Machine(root=root)
    resolve = backend.resolve_backend

    def resolve_on_that_machine(config, chosen=None):
        return resolve(config, chosen or machine)
    monkeypatch.setattr(runner, "resolve_backend", resolve_on_that_machine)
    monkeypatch.setattr(server, "resolve_backend", resolve_on_that_machine)


@pytest.fixture(autouse=True)
def no_memory_limit_of_the_machine_the_tests_run_on(monkeypatch):
    monkeypatch.setattr(gpu, "room_before_the_kernel_kills_mb", lambda: None)
