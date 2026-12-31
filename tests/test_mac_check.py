from pathlib import Path

import pytest

from arty_engine import readiness, runtime
from arty_engine.backend import Backend
from arty_engine.config import Config
from arty_engine.runtime import MAC_METAL, MAC_PROCESSOR
from arty_engine.system import MAC, System
from fake_mac import apple_silicon, intel_mac, run_on

METAL_BUILD, PROCESSOR_BUILD = MAC_METAL, MAC_PROCESSOR
VERSION_ANSWER = "#!/bin/sh\necho version: 7\n"
QUARANTINE_MARK = "0083;65a1b2c3;Safari;8A5B7C1D-0000-4000-8000-000000000000\n"


def runtime_line(monkeypatch, own, folder: Path, backend_name: str) -> readiness.Finding:
    run_on(monkeypatch, own)
    server = str(folder / "server")
    return readiness.runtime_finding(Config(runner_binary=server), Backend(backend_name, "a test", server, ()))


def put_server(folder: Path, content: str) -> None:
    folder.mkdir()
    (folder / "server").write_text(content)
    (folder / "server").chmod(0o755)


@pytest.mark.parametrize(("own", "backend_name", "platform"), [
    (apple_silicon(), "metal", METAL_BUILD), (apple_silicon(), "cpu", METAL_BUILD), (intel_mac(), "cpu", PROCESSOR_BUILD)])
def test_the_check_on_a_mac_says_how_to_get_a_runtime(monkeypatch, tmp_path, own, backend_name, platform):
    found = runtime_line(monkeypatch, own, tmp_path / "runtime", backend_name)
    assert found.state == "missing" and f"no runtime for this kind of Mac ({platform}) yet" in found.text
    assert found.text.endswith("or set runner_binary to one you have") and "runtime install" not in found.text
    listed = runtime.ReleaseInfo("runtime-b1", (platform,), {})
    monkeypatch.setattr(readiness.ReleaseInfo, "read", staticmethod(lambda: listed))
    found = runtime_line(monkeypatch, own, tmp_path / "runtime", backend_name)
    assert f"runtime install --platform {platform} --dir {tmp_path}/runtime" in found.text


def marked(*files: Path, mark: str = QUARANTINE_MARK) -> System:
    known = {("/usr/bin/xattr", "-p", "com.apple.quarantine", str(file)): mark for file in files}
    return System(MAC, "arm64", known.get)


def test_the_check_says_how_to_take_the_mark_off_a_downloaded_runtime_and_does_not_start_it(monkeypatch, tmp_path):
    folder = tmp_path / "own build"
    put_server(folder, f"#!/bin/sh\ntouch '{tmp_path}/started'\necho version: 7\n")
    found = runtime_line(monkeypatch, marked(folder / "server"), folder, "metal")
    assert found.state == "missing" and found.text.endswith(f"xattr -dr com.apple.quarantine '{folder}'")
    assert not (tmp_path / "started").exists()
    assert runtime_line(monkeypatch, marked(), folder, "metal").state == "ok"


@pytest.mark.parametrize(("mark", "state"), [
    ("00c3;65a1b2c3;Safari;", "ok"), ("01c1;65a1b2c3;Safari;", "ok"), ("0081;65a1b2c3;Safari;", "missing"), ("nonsense", "missing"),
    (";;", "missing")], ids=["approved", "approved with another flag", "not approved", "no flags", "empty flags"])
def test_the_check_lets_a_download_pass_that_the_owner_approved(monkeypatch, tmp_path, mark, state):
    put_server(tmp_path / "runtime", VERSION_ANSWER)
    own = marked(tmp_path / "runtime" / "server", mark=mark)
    assert runtime_line(monkeypatch, own, tmp_path / "runtime", "metal").state == state


def test_the_check_names_a_library_the_loader_of_a_mac_misses(monkeypatch, tmp_path):
    said = "dyld[4711]: Library not loaded: @rpath/libomp.dylib\n  Referenced from: <0> /opt/server\n  Reason: tried: '/x' (no such file)"
    put_server(tmp_path / "runtime", f"#!/bin/sh\ncat <<'EOF'\n{said}\nEOF\nexit 134\n")
    found = runtime_line(monkeypatch, apple_silicon(), tmp_path / "runtime", "metal")
    assert "add the folder of libomp.dylib to library_path, or build and install it again (docs/macos.md)" in found.text


def test_the_check_says_when_a_mac_with_metal_has_the_build_for_the_processor(monkeypatch, tmp_path):
    folder = tmp_path / f"runtime-b1-{PROCESSOR_BUILD}"
    put_server(folder, VERSION_ANSWER)
    found = runtime_line(monkeypatch, apple_silicon(), folder, "metal")
    assert found.state == "note" and f"is the {PROCESSOR_BUILD} build, for the processor only" in found.text
    assert runtime_line(monkeypatch, intel_mac(), folder, "cpu").state == "ok"
