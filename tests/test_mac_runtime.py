import hashlib
import os
import struct
import subprocess
import tarfile
import zipfile
from pathlib import Path

import pytest

from arty_engine import runtime
from arty_engine.runtime import RuntimeInstallError, install
from fake_machines import tool
from test_runtime import EARLIER_WORKER, GOOD_ZIP, INFO, LICENCE, UPSTREAM_WORD, FakeWeb, asset_url, package

REPO = Path(__file__).resolve().parents[1]
BUILDER = REPO / "tools" / "build-runtime-macos.sh"
METAL_BUILD, PROCESSOR_BUILD = "macos-metal-arm64", "macos-x64"
OWN_URL = "file:///tmp/own.zip"
ARM, INTEL = 0x0100000C, 0x01000007
SYSTEM_LIBRARY = "/usr/lib/libSystem.B.dylib"
METAL_LIBRARY = "/System/Library/Frameworks/Metal.framework/Versions/A/Metal"
SHARED_LIBRARY = "@rpath/libcore.0.dylib"


def mach_o(processor: int, *libraries: str, is_signed: bool = True, kind: int = 0xC, more: bytes = b"") -> bytes:
    commands = []
    for library in libraries:
        name = library.encode() + b"\0"
        name += bytes(-len(name) % 8)
        commands.append(struct.pack("<6I", kind, 24 + len(name), 24, 2, 0x10000, 0x10000) + name)
    if more:
        commands.append(more)
    if is_signed:
        commands.append(struct.pack("<4I", 0x1D, 16, 4096, 512))
    body = b"".join(commands)
    return struct.pack("<IiiIIIII", 0xFEEDFACF, processor, 0, 2, len(commands), len(body), 0x200085, 0) + body


def mac_archive(tmp_path: Path, binary: bytes) -> Path:
    folder = tmp_path / "built"
    folder.mkdir()
    for name in ("tool-server", EARLIER_WORKER):
        (folder / name).write_bytes(binary)
    (folder / "LICENSE").write_text(LICENCE)
    archive = tmp_path / "built.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        bundle.add(folder, arcname=".")
    return archive


@pytest.mark.parametrize("platform", [METAL_BUILD, PROCESSOR_BUILD])
def test_without_a_published_build_the_install_says_so_and_names_the_ways(tmp_path, platform):
    web = FakeWeb({})
    for given in ({}, {"custom_url": OWN_URL}, {"sha256": "0" * 64}, {"allow_unpinned": True}):
        with pytest.raises(RuntimeInstallError) as refused:
            install(platform, tmp_path / "runtime", info=INFO, opener=web, **given)
        words = str(refused.value)
        assert words.startswith(f"there is no runtime for this kind of Mac ({platform}) yet; build one with tools/build-runtime-macos.sh")
        assert "--url and --sha256" in words and "runner_binary" in words
    assert web.asked == [] and not (tmp_path / "runtime").exists()


def test_the_shipped_release_lists_no_mac_build_before_there_is_one():
    assert not [platform for platform in runtime.ReleaseInfo.read().platforms if platform.startswith("macos")]


def test_an_own_mac_build_is_installed_with_its_checksum_only(tmp_path):
    digest, web = hashlib.sha256(GOOD_ZIP).hexdigest(), FakeWeb({OWN_URL: GOOD_ZIP})
    with pytest.raises(RuntimeInstallError, match="nothing was installed"):
        install(METAL_BUILD, tmp_path / "runtime", OWN_URL, "0" * 64, info=INFO, opener=web)
    folder = install(METAL_BUILD, tmp_path / "runtime", OWN_URL, digest, info=INFO, opener=web)
    assert folder.name == f"runtime-b1-{METAL_BUILD}" and os.access(folder / "arty-runtime-server", os.X_OK)
    assert (tmp_path / "runtime" / "server").resolve() == (folder / "arty-runtime-server").resolve()


def test_a_published_mac_build_installs_like_every_other(tmp_path):
    info = runtime.ReleaseInfo(INFO.release, (*INFO.platforms, PROCESSOR_BUILD), {PROCESSOR_BUILD: hashlib.sha256(GOOD_ZIP).hexdigest()})
    folder = install(PROCESSOR_BUILD, tmp_path / "runtime", info=info, opener=FakeWeb({asset_url(PROCESSOR_BUILD): GOOD_ZIP}))
    assert folder.name == f"runtime-b1-{PROCESSOR_BUILD}"


@pytest.mark.parametrize(("platform", "binary"), [
    (METAL_BUILD, mach_o(ARM, SYSTEM_LIBRARY, METAL_LIBRARY)), (PROCESSOR_BUILD, mach_o(INTEL, SYSTEM_LIBRARY, is_signed=False))])
def test_the_packager_ships_a_mac_build_as_it_was_signed(tmp_path, platform, binary):
    finished = package(tmp_path, mac_archive(tmp_path, binary), platform)
    assert finished.returncode == 0, finished.stderr
    with zipfile.ZipFile(tmp_path / "out" / f"arty-runtime-{platform}.zip") as bundle:
        assert sorted(bundle.namelist()) == ["LICENSE", "THIRD_PARTY_NOTICES", "arty-runtime-server", "arty-runtime-worker"]
        assert bundle.read("arty-runtime-server") == bundle.read("arty-runtime-worker") == binary
        assert bundle.getinfo("arty-runtime-server").external_attr >> 16 & 0o111


@pytest.mark.parametrize(("platform", "binary", "message"), [
    (METAL_BUILD, mach_o(INTEL, SYSTEM_LIBRARY), "is not a macOS (Mach-O) binary for macos-metal-arm64"),
    (PROCESSOR_BUILD, b"\x7fELF", "is not a macOS (Mach-O) binary for macos-x64"),
    (METAL_BUILD, mach_o(ARM, SYSTEM_LIBRARY, SHARED_LIBRARY), f"loads {SHARED_LIBRARY}, which other Macs do not have"),
    (METAL_BUILD, mach_o(ARM, SYSTEM_LIBRARY, is_signed=False), "is not signed"),
    (METAL_BUILD, mach_o(ARM, SYSTEM_LIBRARY)[:60], "cut off"),
], ids=["another processor", "another system", "a library of its own", "not signed", "cut off"])
def test_the_packager_refuses_a_mac_build_that_would_not_start_elsewhere(tmp_path, platform, binary, message):
    finished = package(tmp_path, mac_archive(tmp_path, binary), platform)
    assert finished.returncode == 1 and message in finished.stderr
    assert not list(tmp_path.glob("out/*.zip"))


@pytest.mark.parametrize("kind", [0xC, 0x20, 0x80000018, 0x8000001F, 0x80000023], ids=["plain", "lazy", "weak", "passed on", "upward"])
def test_the_packager_takes_a_library_only_from_the_system_however_it_is_loaded(tmp_path, kind):
    (tmp_path / "own").mkdir()
    refused = package(tmp_path / "own", mac_archive(tmp_path / "own", mach_o(ARM, SHARED_LIBRARY, kind=kind)), METAL_BUILD)
    assert refused.returncode == 1 and f"loads {SHARED_LIBRARY}, which other Macs do not have" in refused.stderr
    taken = package(tmp_path, mac_archive(tmp_path, mach_o(ARM, SYSTEM_LIBRARY, METAL_LIBRARY, kind=kind)), METAL_BUILD)
    assert taken.returncode == 0, taken.stderr


@pytest.mark.parametrize("command", [struct.pack("<2I", 0xC, 8), struct.pack("<4I", 0xC, 16, 0, 0), struct.pack("<4I", 0xC, 16, 4096, 0)],
                         ids=["too short", "no name", "a name outside"])
def test_the_packager_says_when_a_library_has_no_name(tmp_path, command):
    finished = package(tmp_path, mac_archive(tmp_path, mach_o(ARM, SYSTEM_LIBRARY, more=command)), METAL_BUILD)
    assert finished.returncode == 1 and "has a load command for a library without its name" in finished.stderr
    assert "Traceback" not in finished.stderr


CMAKE = """echo "$*" >> "$CALLS"
if [ "$1" = -S ]; then mkdir -p "$4/bin"; else cp "$BUILT"/*-server "$2/bin/"; fi"""


def build(tmp_path: Path, processor: str, *extra: str, system: str = "Darwin", without: str = "") -> subprocess.CompletedProcess:
    tools, source, built = tmp_path / "tools", tmp_path / "source", tmp_path / "built"
    for folder in (source, built):
        folder.mkdir()
    (source / "CMakeLists.txt").write_text("")
    (source / "LICENSE").write_text(LICENCE)
    binary = mach_o(INTEL if processor == "x86_64" or "x86_64" in extra else ARM, SYSTEM_LIBRARY)
    for name in ("tool-server", EARLIER_WORKER):
        (built / name).write_bytes(binary)
    programs = {"uname": f'[ "$1" = -s ] && echo {system} || echo {processor}', "xcode-select": "echo /Library/Developer/CommandLineTools",
                "sysctl": "echo 8", "cmake": CMAKE, "shasum": 'sha256sum "$3"', **({without: "exit 2"} if without else {})}
    for name, body in programs.items():
        tool(tools, name, body)
    return subprocess.run(["bash", str(BUILDER), "--source", str(source), "--out", str(tmp_path / "out"), *extra], capture_output=True,
                          text=True, timeout=60, env={**os.environ, "PATH": f"{tools}:{os.environ['PATH']}", "BUILT": str(built),
                                                      "CALLS": str(tmp_path / "calls")})


@pytest.mark.parametrize(("processor", "extra", "platform", "architecture", "metal"), [
    ("arm64", (), METAL_BUILD, "arm64", "ON"), ("x86_64", (), PROCESSOR_BUILD, "x86_64", "OFF"),
    ("arm64", ("--processor", "x86_64"), PROCESSOR_BUILD, "x86_64", "OFF")])
def test_the_build_script_makes_the_zip_of_the_mac_it_runs_on(tmp_path, processor, extra, platform, architecture, metal):
    finished = build(tmp_path, processor, *extra)
    assert finished.returncode == 0, finished.stderr
    asset = tmp_path / "out" / f"arty-runtime-{platform}.zip"
    assert f"sha256 {hashlib.sha256(asset.read_bytes()).hexdigest()}" in finished.stdout
    calls = (tmp_path / "calls").read_text()
    assert f"-DCMAKE_OSX_ARCHITECTURES={architecture} " in calls and f"-DGGML_METAL={metal} " in calls
    assert "-DBUILD_SHARED_LIBS=OFF" in calls and f"-D{UPSTREAM_WORD.upper()}_BUILD_TESTS=OFF" in calls
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["SHA256SUMS", asset.name]


@pytest.mark.parametrize(("changes", "words"), [
    ({"system": "Linux"}, "on a Mac only"), ({"without": "xcode-select"}, "xcode-select --install"), ({"without": "cmake"}, "")])
def test_the_build_script_stops_when_something_is_missing(tmp_path, changes, words):
    finished = build(tmp_path, "arm64", **changes)
    assert finished.returncode != 0 and words in finished.stderr
    assert not list(tmp_path.glob("out/*"))
