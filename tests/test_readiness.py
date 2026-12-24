import os
import signal
import socket
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from arty_engine import readiness, wsl
from arty_engine.backend import Backend
from arty_engine.config import Config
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


def put_a_server(engine, content: str) -> None:
    engine.runtime_folder.mkdir()
    server = engine.runtime_folder / "server"
    server.write_text(content)
    server.chmod(0o755)


def test_the_check_says_which_version_the_runtime_answers_with(engine):
    engine.install_stand_in()
    line = lines_of(engine.check())["runtime"]
    assert line.startswith("ok") and line.endswith("it answers version: 7 (stand-in)")


@pytest.mark.parametrize(("content", "expected"), [
    ("not a program", "Exec format error"), ("#!/no/such/shell\n", "No such file or directory"),
    ("#!/bin/sh\n", "it said nothing"), ("#!/bin/sh\necho hello\n", "it said: hello"),
    ("#!/bin/sh\necho libmissing.so.1: cannot open shared object file >&2\nexit 127\n",
     "it ended with code 127 and said: libmissing.so.1: cannot open shared object file"),
    ("#!/bin/sh\necho version: 7\nkill -9 $$\n", "it ended with code -9 and said: version: 7")])
def test_the_check_says_what_came_back_from_a_server_that_is_no_runtime(engine, content, expected):
    put_a_server(engine, content)
    finished = engine.check()
    line = lines_of(finished)["runtime"]
    assert finished.returncode == 1 and line.startswith("missing") and expected in line
    assert f"--platform linux-x64 --dir {engine.runtime_folder} --replace" in line and finished.stderr == ""


def test_the_check_names_the_system_package_of_a_library_the_runtime_misses(engine):
    put_a_server(engine, "#!/bin/sh\necho server: libgomp.so.1: cannot open shared object file: No such file or directory >&2\nexit 127\n")
    line = lines_of(engine.check())["runtime"]
    assert line.startswith("missing") and "sudo apt install libgomp1" in line and "--replace" not in line


GLIBC_MISSES = "server: error while loading shared libraries: {library}: cannot open shared object file: No such file or directory"
MUSL_MISSES = "Error loading shared library {library}: No such file or directory (needed by server)"


@pytest.mark.parametrize("said", [f"/{'long/' * 60}{GLIBC_MISSES}", MUSL_MISSES,
                                  f"{MUSL_MISSES}\nError relocating server: GOMP_parallel: symbol not found"],
                         ids=["behind a long path", "musl", "musl with more lines"])
@pytest.mark.parametrize(("library", "commands"), [
    ("libgomp.so.1", "on Debian and Ubuntu with sudo apt install libgomp1, on Fedora with sudo dnf install libgomp, "
                     "on Arch with sudo pacman -S gcc-libs, on Alpine with apk add libgomp"),
    ("libvulkan.so.1", "on Debian and Ubuntu with sudo apt install libvulkan1, on Fedora with sudo dnf install vulkan-loader, "
                       "on Arch with sudo pacman -S vulkan-icd-loader, on Alpine with apk add vulkan-loader")])
def test_the_check_names_the_package_of_a_missing_library_for_each_system(engine, said, library, commands):
    put_a_server(engine, f"#!/bin/sh\ncat <<'EOF'\n{said.format(library=library)}\nEOF\nexit 127\n")
    line = lines_of(engine.check())["runtime"]
    assert line.endswith(f"; install {library} on this system, {commands}")


@pytest.mark.parametrize("said", [GLIBC_MISSES, MUSL_MISSES], ids=["glibc", "musl"])
def test_the_check_names_a_library_without_a_known_package_and_shows_a_short_answer(engine, said):
    put_a_server(engine, f"#!/bin/sh\ncat <<'EOF'\n/{'long/' * 60}{said.format(library='libother.so.2')}\nEOF\nexit 127\n")
    line = lines_of(engine.check())["runtime"]
    assert "add the folder of libother.so.2 to library_path" in line and "long/" * 40 not in line


def test_the_check_gives_the_runtime_the_question_alone_and_the_folders_of_a_launch(engine):
    put_a_server(engine, '#!/bin/sh\necho "version 7 asked with $* in $LD_LIBRARY_PATH"\n')
    engine.write_settings(library_path=["/one", "/two"])
    line = lines_of(engine.check())["runtime"]
    assert line.endswith(f"version 7 asked with --version in /one:/two:{engine.runtime_folder}")


@pytest.mark.parametrize("word", ["version ", "x"])
def test_the_check_reads_only_the_start_of_an_answer_without_end(engine, word):
    put_a_server(engine, f"#!/bin/sh\nexec yes '{word * 200}'\n")
    started = time.monotonic()
    line = lines_of(engine.check())["runtime"]
    assert line.startswith("missing") and f"it wrote {readiness.MOST_READ_BYTES} bytes and more" in line
    assert time.monotonic() - started < readiness.VERSION_TIMEOUT_SECONDS


def test_the_check_asks_with_the_libraries_a_launch_through_wsl_gets(tmp_path, monkeypatch):
    monkeypatch.setattr(wsl, "reaches_the_card", lambda _backend: True)
    monkeypatch.setattr(wsl, "card_choice", dict)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib/wsl/lib")
    server = tmp_path / "server"
    server.write_text('#!/bin/sh\necho "version 7 in $LD_LIBRARY_PATH"\n')
    server.chmod(0o755)
    backend = Backend(name="rocm", reason="test", runner_binary=str(server), library_path=("/one",))
    assert readiness.ask_version(server, backend) == (f"version 7 in /usr/lib/wsl/lib:/one:{tmp_path}", "")


def test_the_check_stops_a_runtime_that_never_answers_with_everything_it_started(tmp_path, monkeypatch):
    server, started = tmp_path / "server", tmp_path / "started"
    server.write_text(f"#!/bin/sh\nsleep 60 &\necho $! > {started}\nwait\n")
    server.chmod(0o755)
    monkeypatch.setattr(readiness, "VERSION_TIMEOUT_SECONDS", 1)
    backend = Backend(name="cpu", reason="test", runner_binary=str(server), library_path=())
    found = readiness.runtime_finding(Config(), backend)
    assert found.state == "missing" and "no answer within 1 seconds" in found.text
    ends = time.monotonic() + 5
    while is_running(int(started.read_text())) and time.monotonic() < ends:
        time.sleep(0.05)
    assert not is_running(int(started.read_text()))


@pytest.mark.parametrize("last_line, answer", [("echo version 7", ("version 7", "")), ("exec sleep 60", ("", "there was no answer within 1 seconds"))])
def test_a_program_that_escaped_and_holds_the_output_does_not_hold_the_check(tmp_path, monkeypatch, last_line, answer):
    server, escaped = tmp_path / "server", tmp_path / "escaped"
    server.write_text(f"#!/bin/sh\nsetsid sh -c 'echo $$ > {escaped}; exec sleep 30' &\nwhile [ ! -s {escaped} ]; do sleep 0.01; done\n{last_line}\n")
    server.chmod(0o755)
    monkeypatch.setattr(readiness, "VERSION_TIMEOUT_SECONDS", 1)
    started = time.monotonic()
    try:
        assert readiness.ask_version(server, Backend(name="cpu", reason="test", runner_binary=str(server), library_path=())) == answer
        assert time.monotonic() - started < 10
    finally:
        os.kill(int(escaped.read_text()), signal.SIGKILL)


def is_running(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return False


@pytest.mark.parametrize("setting", ["store", "state_dir"])
def test_the_check_says_in_one_line_when_a_folder_cannot_be_read(engine, closed, setting):
    engine.write_settings(**{setting: str(closed)})
    finished = engine.check()
    line = lines_of(finished)["model" if setting == "store" else "settings"]
    assert finished.returncode == 1 and finished.stderr == ""
    assert line.startswith("missing") and str(closed) in line and "Permission denied" in line
    assert "run the check as the account the engine runs as" in line


@pytest.mark.parametrize("setting", ["store", "state_dir"])
def test_the_check_names_the_closed_folder_above_a_folder_to_be_made(engine, closed, setting):
    engine.write_settings(**{setting: str(closed / "inner" / "folder")})
    finished = engine.check()
    assert finished.returncode == 1 and finished.stderr == ""
    assert any(line.startswith("missing") and str(closed) in line for line in finished.stdout.splitlines())


def test_the_check_says_when_the_runtime_s_folder_is_closed(engine, closed):
    engine.write_settings(runner_binary=str(closed / "server"))
    finished = engine.check()
    assert finished.returncode == 1 and finished.stderr == ""
    assert lines_of(finished)["runtime"].startswith("missing") and str(closed) in lines_of(finished)["runtime"]


@pytest.mark.parametrize("setting", ["store", "state_dir"])
def test_the_check_says_when_a_folder_cannot_be_written(engine, setting):
    closed = engine.folder / "closed"
    closed.mkdir(mode=0o500)
    engine.write_settings(**{setting: str(closed / "inner")})
    line = lines_of(engine.check())[setting]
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


@pytest.mark.parametrize(("listen", "expected"), [
    ("127.0.0.1:port", "an address and a port"), ("127.0.0.1:99999", "an address and a port from 0 to 65535"),
    ("192.0.2.1:11438", "Cannot assign requested address"), ("[::1]:11438", "cannot listen on [::1]:11438: "),
    ("127.0.0.1:1", "Permission denied"), ("é" * 70 + ":11438", "cannot listen on ")])
def test_the_check_says_when_no_start_can_use_the_address(engine, listen, expected):
    engine.write_settings(listen=listen)
    finished = engine.check()
    line = lines_of(finished)["engine"]
    assert finished.returncode == 1 and line.startswith("missing") and expected in line and "such as 127.0.0.1:11438" in line


def test_the_check_leaves_the_address_free(engine):
    first, second = engine.check(), engine.check()
    assert lines_of(first)["engine"].startswith("note") and first.stdout == second.stdout
    with socket.socket() as strict:
        strict.bind(("127.0.0.1", int(engine.address.rsplit(":", 1)[1])))


def test_the_check_finds_an_address_that_is_held_without_answering(engine):
    with socket.socket() as holder:
        holder.bind(("127.0.0.1", int(engine.address.rsplit(":", 1)[1])))
        line = lines_of(engine.check())["engine"]
    assert line.startswith("missing") and "another program" in line


def test_the_check_reads_the_name_of_the_server_that_answers(engine):
    with ThreadingHTTPServer(("127.0.0.1", int(engine.address.rsplit(":", 1)[1])), BaseHTTPRequestHandler) as other:
        Thread(target=other.serve_forever, daemon=True).start()
        line = lines_of(engine.check())["engine"]
        other.shutdown()
    assert line.startswith("missing") and "another program" in line


def test_the_check_takes_a_listen_without_a_host_as_a_start_does(engine):
    engine.write_settings(listen=f":{engine.address.rsplit(':', 1)[1]}")
    assert lines_of(engine.check())["engine"].startswith("note")
    engine.start()
    assert lines_of(engine.check())["engine"].startswith("ok")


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


def test_the_check_wants_no_cuda_libraries_for_a_runtime_that_is_not_there(tmp_path, monkeypatch):
    monkeypatch.setattr(readiness.ctypes.util, "find_library", lambda name: None)
    backend = Backend(name="cuda", reason="test", runner_binary=str(tmp_path / "server"), library_path=())
    assert readiness.cuda_library_findings(backend) == []


def test_the_check_finds_the_cuda_libraries_in_the_runtime_s_own_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(readiness.ctypes.util, "find_library", lambda name: None)
    release = tmp_path / "release"
    release.mkdir()
    for name in ("arty-runtime-server", "libcudart.so.12"):
        (release / name).touch()
    (tmp_path / "server").symlink_to(release / "arty-runtime-server")
    backend = Backend(name="cuda", reason="test", runner_binary=str(tmp_path / "server"), library_path=())
    assert readiness.cuda_library_findings(backend) == []


@pytest.mark.parametrize("card", ["cuda", "vulkan"])
def test_the_check_says_when_a_card_has_the_processor_s_build(engine, card):
    engine.install_stand_in()
    engine.write_settings(gpu_backend=card)
    finished = engine.check()
    line = lines_of(finished)["runtime"]
    assert line.startswith("note") and "is the linux-x64 build, for the processor only" in line and f"--platform linux-{card}" in line
    assert "library_path" not in lines_of(finished) and "CUDA runtime" not in finished.stdout


def test_the_check_names_the_folder_to_install_into_as_a_shell_takes_it(engine):
    folder = engine.folder / "my runtime"
    engine.write_settings(runner_binary=str(folder / "server"))
    assert f"--dir '{folder}'," in lines_of(engine.check())["runtime"]
    folder.mkdir()
    engine.write_settings(runner_binary=str(folder))
    assert f"--dir '{folder}'," in lines_of(engine.check())["runtime"]


@pytest.mark.parametrize("setting", ["store", "state_dir"])
def test_the_check_says_when_a_folder_is_a_file(tmp_path, setting):
    (tmp_path / "file").touch(mode=0o755)
    config = Config(**{"store": str(tmp_path), "state_dir": str(tmp_path), setting: str(tmp_path / "file")})
    assert [(finding.state, finding.about) for finding in readiness.folder_findings(config)] == [("missing", setting)]


def test_the_check_says_what_is_wrong_with_the_settings(engine):
    engine.write_settings(stroe=1)
    finished = engine.check()
    assert finished.returncode == 1 and "unknown settings stroe" in lines_of(finished)["settings"]


def test_the_check_accepts_an_engine_that_only_forwards(engine):
    engine.write_settings(remote_models={"far": {"url": "http://127.0.0.1:9/v1", "key_env": "FAR_KEY"}})
    finished = engine.check()
    assert finished.returncode == 0, finished.stdout + finished.stderr
    assert lines_of(finished)["runtime"].startswith("note") and lines_of(finished)["model"].startswith("note")
