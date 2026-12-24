import socket

import pytest

from arty_engine import readiness
from arty_engine.backend import Backend
from standalone_engine import StandaloneEngine


@pytest.fixture
def engine(tmp_path):
    standalone = StandaloneEngine(tmp_path)
    yield standalone
    standalone.stop()


def lines_of(finished) -> dict:
    return {line.split()[1].rstrip(":"): line for line in finished.stdout.splitlines() if line.startswith(("ok", "missing", "note"))}


def test_the_check_names_what_is_missing_then_says_ready(engine):
    first = engine.check()
    found = lines_of(first)
    assert first.returncode == 1 and found["settings"].startswith("ok")
    assert found["runtime"].startswith("missing") and f"--platform linux-x64 --dir {engine.runtime_folder}" in found["runtime"]
    assert found["model"].startswith("missing") and f"{engine.url}/api/pull" in found["model"]
    assert found["engine"].startswith("note") and "not running" in found["engine"]
    assert first.stdout.splitlines()[-1] == "not ready: 2 things are missing"
    assert not (engine.folder / "models").exists() and not (engine.folder / "state").exists()
    engine.install_stand_in()
    assert engine.check().stdout.splitlines()[-1] == "not ready: 1 thing is missing"
    engine.start()
    engine.add_models()
    last = engine.check()
    assert last.returncode == 0 and last.stdout.splitlines()[-1] == "ready"
    assert {line.split()[0] for line in lines_of(last).values()} == {"ok"}


def test_the_check_says_when_the_runtime_may_not_be_run(engine):
    engine.install_stand_in()
    (engine.runtime_folder / "server").resolve().chmod(0o644)
    assert "may not be run" in lines_of(engine.check())["runtime"]


def test_the_check_says_when_a_folder_cannot_be_written(engine):
    closed = engine.folder / "closed"
    closed.mkdir(mode=0o500)
    engine.write_settings(state_dir=str(closed / "state"))
    line = lines_of(engine.check())["state_dir"]
    assert line.startswith("missing") and str(closed) in line and "cannot write" in line


def test_the_check_says_when_another_program_has_the_address(engine):
    with socket.create_server(("127.0.0.1", int(engine.address.rsplit(":", 1)[1]))) as other:
        other.settimeout(0.1)
        line = lines_of(engine.check())["engine"]
    assert line.startswith("missing") and "another program" in line


def test_the_check_says_when_listen_has_no_port(engine):
    engine.write_settings(listen="11438")
    line = lines_of(engine.check())["engine"]
    assert line.startswith("missing") and "an address and a port" in line


def test_the_check_says_when_the_store_is_in_the_older_layout(engine):
    (engine.folder / "models" / "manifests").mkdir(parents=True)
    assert "tools/migrate_store.py" in lines_of(engine.check())["model"]


@pytest.mark.parametrize(("in_a_folder", "on_the_system", "noted"), [(False, None, ["note"]), (True, None, []),
                                                                     (False, "libcudart.so.12", [])])
def test_the_check_notes_a_cuda_runtime_without_its_libraries(tmp_path, monkeypatch, in_a_folder, on_the_system, noted):
    server, libraries = tmp_path / "server", tmp_path / "cuda"
    server.touch()
    libraries.mkdir()
    if in_a_folder:
        (libraries / "libcudart.so.12").touch()
    monkeypatch.setattr(readiness.ctypes.util, "find_library", lambda name: on_the_system)
    backend = Backend(name="cuda", reason="test", runner_binary=str(server), library_path=(str(libraries),))
    assert [finding.state for finding in readiness.cuda_library_findings(backend)] == noted


def test_the_check_says_what_is_wrong_with_the_settings(engine):
    engine.write_settings(stroe=1)
    finished = engine.check()
    assert finished.returncode == 1 and "unknown settings stroe" in lines_of(finished)["settings"]


def test_the_check_accepts_an_engine_that_only_forwards(engine):
    engine.write_settings(remote_models={"far": {"url": "http://127.0.0.1:9/v1", "key_env": "FAR_KEY"}})
    finished = engine.check()
    assert finished.returncode == 0, finished.stdout + finished.stderr
    assert lines_of(finished)["runtime"].startswith("note") and lines_of(finished)["model"].startswith("note")
