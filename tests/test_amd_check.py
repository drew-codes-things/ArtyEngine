import base64
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import zipfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from fake_machines import BIG_CARD, INTEGRATED_CARD, WSL_LIBRARIES, amd_smi_usage, printing, rocminfo_listing

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "tools" / "amd-check.sh"
KIT_FILES = [SCRIPT, REPO / "tools" / "amd_check_steps.py", REPO / "docs" / "amd-check.md", REPO / "tools" / "amd-rented.md"]
SCRIPT_TIMEOUT_SECONDS = 120
FIRST_LIMIT_TRIED = 8
EXIT_FAILED, EXIT_NO_AMD, EXIT_TIME_UP, EXIT_PARTLY, EXIT_USAGE = 1, 2, 3, 4, 64
AMD_PCI = "03:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. [AMD/ATI] Navi 31 [1002:744c]"
INTEL_PCI = "00:02.0 VGA compatible controller [0300]: Intel Corporation TigerLake-LP GT2 [8086:9a49]"
ROCM_DEVICES = "Available devices:\n  ROCm0: Fake Radeon (16368 MiB, 16000 MiB free)"
VULKAN_DEVICES = "Available devices:\n  Vulkan0: Fake Radeon (RADV) (8192 MiB, 8000 MiB free)"
FAKE_CURL = """#!/bin/bash
out=""
while [ $# -gt 1 ]; do
  [ "$1" = -o ] && { out=$2; shift; }
  shift
done
echo "$1" >> "$FAKE_ROOT/curl-calls"
[ -z "${FAKE_CURL_SLOW:-}" ] || sleep "$FAKE_CURL_SLOW"
case "$1" in
  *api.github.com*) [ -f "$FAKE_ROOT/release.json" ] || exit 22; cp "$FAKE_ROOT/release.json" "$out" ;;
  *) cp "$FAKE_ROOT/runtime.zip" "$out" ;;
esac
"""
FAKE_DF = """#!/bin/bash
echo "Filesystem 1024-blocks Used Available Capacity Mounted on"
for folder in "${@:3}"; do
  if [ -n "${FAKE_SMALL_DISK:-}" ] && [[ "$folder" == "$FAKE_SMALL_DISK"* ]]; then
    echo "/dev/small 200000000 1 $FAKE_SMALL_DISK_KB 99% /small disk"
  else
    echo "/dev/fake 200000000 1 ${FAKE_FREE_KB:-100000000} 1% /"
  fi
done
"""
FAKE_LDD = """#!/bin/bash
if [ -n "${FAKE_LDD_MISSING:-}" ]; then
  [[ ":${LD_LIBRARY_PATH:-}:" == *"/_rocm_sdk_core/lib:"* ]] || printf '\\tlibamdhip64.so.7 => not found\\n'
  [[ ":${LD_LIBRARY_PATH:-}:" == *"/_rocm_sdk_libraries/lib:"* ]] || printf '\\tlibhipblas.so.3 => not found\\n\\tlibrocblas.so.5 => not found\\n'
fi
printf '\\tlibc.so.6 => /lib/libc.so.6\\n'
"""
FAKE_PYTHON = f"""#!/bin/bash
if [ "${{1:-}}" = -m ] && [ "${{2:-}}" = venv ]; then
  [ -z "${{FAKE_NO_VENV:-}}" ] || exit 1
  mkdir -p "$3/bin" "$3/lib/python3.13/site-packages"
  cp "$FAKE_ROOT/fake-pip" "$3/bin/pip"
  exit 0
fi
if [ -n "${{FAKE_ENGINE_LAYERS:-}}" ] && [ "${{1:-}}" = -m ] && [ "${{2:-}}" = arty_engine ]; then
  exec {sys.executable} "{REPO}/tests/fake_check_engine.py" "$4"
fi
exec {sys.executable} "$@"
"""
FAKE_PIP = """#!/bin/bash
echo "PIP_NO_CACHE_DIR=${PIP_NO_CACHE_DIR-unset} $* PIP_CACHE_DIR=${PIP_CACHE_DIR:-}" >> "$FAKE_ROOT/pip-calls"
[ -z "${FAKE_PIP_SAYS:-}" ] || echo "$FAKE_PIP_SAYS" >&2
[ -z "${FAKE_PIP_FAILS:-}" ] || exit 1
packages="$(dirname "$0")/../lib/python3.13/site-packages"
mkdir -p "$packages/_rocm_sdk_core/lib" "$packages/_rocm_sdk_libraries/lib"
touch "$packages/_rocm_sdk_core/lib/libamdhip64.so.7" "$packages/_rocm_sdk_libraries/lib/libhipblas.so.3" \\
  "$packages/_rocm_sdk_libraries/lib/librocblas.so.5"
target=$(echo "$*" | grep -o 'device-gfx[0-9a-f]*' | sed 's/device-//')
[ -z "$target" ] || mkdir -p "$packages/rocm_sdk_device_$target-10.0.0.dist-info"
"""
FAKE_AMD_SMI = """#!/bin/bash
[ -z "${FAKE_NO_CARD_MEMORY:-}" ] || exit 1
echo '[{"gpu": 0, "mem_usage": {"total_vram": {"value": 16368, "unit": "MB"}, "used_vram": {"value": 368, "unit": "MB"}}}]'
"""
RX_7900_XTX, RX_570 = 110000, 80003
INTEL_VULKAN_DEVICES = "Available devices:\n  Vulkan0: Intel(R) UHD Graphics 630 (CFL GT2) (8192 MiB, 8000 MiB free)"
ALLOWED_HOSTS = {"github.com", "api.github.com", "huggingface.co", "hf.co", "stable.repo.amd.com", "rocm.docs.amd.com", "127.0.0.1"}
FAKE_SERVER = """#!/bin/bash
if [ "$1" = --list-devices ]; then printf '%b\\n' "$FAKE_DEVICES"; exit 0; fi
exit 1
"""


def script_value(name: str) -> str:
    return re.search(rf"^{name}=(.*)$", SCRIPT.read_text(), re.M).group(1)


RELEASE = script_value("RELEASE")
ASSET_PREFIX = script_value("ASSET_URL_PREFIX").replace("$RELEASE", RELEASE).rsplit("/", 1)[1]
ROCM_KIND = script_value("ROCM_ASSET_KIND")
RUNTIME_LOG_LEVEL = "LL" "AMA_ARG_LOG_VERBOSITY"
VULKAN_KIND = script_value("VULKAN_ASSET_KIND")
ROCM_ASSET = f"{ASSET_PREFIX}{ROCM_KIND}.zip"
VULKAN_ASSET = f"{ASSET_PREFIX}{VULKAN_KIND}.zip"


def program(folder: Path, name: str, text: str) -> None:
    path = folder / name
    path.write_text(text)
    path.chmod(0o755)


CHAT_MODEL = "hf.co/Someone/Tiny-Chat-GGUF:Q8_0"
EMBED_MODEL = "hf.co/Someone/Tiny-Embed-GGUF:F16"
VISION_MODEL = "hf.co/Someone/Tiny-VL-GGUF:Q4_K_M"
KIT_MODELS = {"AMD_CHECK_CHAT_MODEL": CHAT_MODEL, "AMD_CHECK_EMBED_MODEL": EMBED_MODEL, "AMD_CHECK_VISION_MODEL": VISION_MODEL}


class Rig:
    def __init__(self, root: Path):
        self.root = root
        self.bin = root / "bin"
        self.bin.mkdir()
        (root / "tmp").mkdir()
        self.report = root / "report.txt"
        self.environment = {**os.environ, "PATH": f"{self.bin}:{os.environ['PATH']}", "FAKE_ROOT": str(root),
                            "AMD_CHECK_DRM": str(root / "sys" / "class" / "drm"), "AMD_CHECK_DEV": str(root / "dev"),
                            "AMD_CHECK_KFD": str(root / "kfd"), "TMPDIR": str(root / "tmp"), "FAKE_DEVICES": ROCM_DEVICES,
                            "AMD_CHECK_RETRY_SECONDS": "0",
                            **KIT_MODELS}
        self.runtime_digest = self.build_runtime()
        self.environment["AMD_CHECK_RUNTIME_SHA256"] = self.runtime_digest
        self.environment.pop("HSA_OVERRIDE_GFX_VERSION", None)
        self.environment.pop(RUNTIME_LOG_LEVEL, None)
        program(self.bin, "curl", FAKE_CURL)
        program(self.bin, "ldd", FAKE_LDD)
        program(self.bin, "df", FAKE_DF)
        program(self.bin, "python3", FAKE_PYTHON)
        program(self.bin, "amd-smi", FAKE_AMD_SMI)
        program(root, "fake-pip", FAKE_PIP)
        self.lspci(AMD_PCI)

    def lspci(self, line: str) -> None:
        program(self.bin, "lspci", f"#!/bin/bash\necho '{line}'\n")

    def render_node(self, name: str = "renderD128", driver: str = "amdgpu", in_dev: bool = True) -> None:
        driver_folder = self.root / "sys" / "bus" / "pci" / "drivers" / driver
        driver_folder.mkdir(parents=True, exist_ok=True)
        device = self.root / "sys" / "class" / "drm" / name / "device"
        device.mkdir(parents=True)
        (device / "driver").symlink_to(driver_folder)
        if in_dev:
            self.device(f"dri/{name}")

    def kfd_node(self, number: int, version: int) -> None:
        node = self.root / "kfd" / str(number)
        node.mkdir(parents=True)
        (node / "properties").write_text(f"cpu_cores_count 0\ngfx_target_version {version}\n")

    def pip_calls(self) -> list[str]:
        calls = self.root / "pip-calls"
        return calls.read_text().splitlines() if calls.exists() else []

    def device(self, relative: str) -> None:
        path = self.root / "dev" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")

    def build_runtime(self) -> str:
        archive = self.root / "runtime.zip"
        with zipfile.ZipFile(archive, "w") as bundle:
            bundle.writestr("arty-runtime-server", FAKE_SERVER)
            bundle.writestr("arty-runtime-worker", "#!/bin/bash\nexit 1\n")
            for library in ("libfake-hip.so", "libfake-vulkan.so"):
                bundle.writestr(library, "")
        return hashlib.sha256(archive.read_bytes()).hexdigest()

    def release_listing(self, digest: str) -> None:
        assets = [{"name": name, "digest": f"sha256:{digest}"} for name in (ROCM_ASSET, VULKAN_ASSET)]
        (self.root / "release.json").write_text(json.dumps({"assets": assets}))

    def start(self, *arguments: str, **extra) -> subprocess.Popen:
        return subprocess.Popen(["bash", str(SCRIPT), "--report", str(self.report), *arguments], cwd=self.root,
                                env={**self.environment, **extra}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, start_new_session=True)

    def run(self, *arguments: str, script: Path = SCRIPT, seconds: int = SCRIPT_TIMEOUT_SECONDS, **extra) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(script), "--report", str(self.report), *arguments], cwd=self.root,
                              env={**self.environment, **extra}, capture_output=True, text=True, timeout=seconds)

    def kit_with_pins(self, pins: dict[str, str]) -> Path:
        tools = self.root / "kit" / "tools"
        tools.mkdir(parents=True)
        shutil.copy(SCRIPT, tools)
        shutil.copy(SCRIPT.with_name("amd_check_steps.py"), tools)
        shutil.copytree(SCRIPT.parents[1] / "arty_engine", tools.parent / "arty_engine",
                        ignore=shutil.ignore_patterns("__pycache__"))
        release_file = tools.parent / "arty_engine" / "runtime_release.json"
        release = json.loads(release_file.read_text())
        release["sha256"] = pins
        release_file.write_text(json.dumps(release))
        self.environment.pop("AMD_CHECK_RUNTIME_SHA256")
        return tools / SCRIPT.name

    def kit_with(self, **values: str) -> Path:
        script = self.kit_with_pins({})
        text = script.read_text()
        for name, value in values.items():
            text, changed = re.subn(rf"^{name}=.*$", f"{name}={value}", text, flags=re.M)
            assert changed == 1
        script.write_text(text)
        self.environment["AMD_CHECK_RUNTIME_SHA256"] = self.runtime_digest
        return script

    def kit_pinned_to_this_runtime(self, kind: str) -> Path:
        return self.kit_with_pins({kind: self.runtime_digest})

    def curl_calls(self) -> list[str]:
        calls = self.root / "curl-calls"
        return calls.read_text().splitlines() if calls.exists() else []

    def leftover_work(self) -> list[Path]:
        return list((self.root / "tmp").iterdir())

    def steps(self) -> dict[str, str]:
        found = {}
        for line in self.report.read_text().splitlines():
            matched = re.match(r"  (PASS|PARTLY|FAIL|CHECK|INFO) ([\w-]+): (.*)", line)
            if matched:
                found[matched.group(2)] = f"{matched.group(1)} {matched.group(3)}"
        return found


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


def amd_with_rocm(rig: Rig, version: int = RX_7900_XTX) -> None:
    rig.render_node()
    rig.device("kfd")
    rig.kfd_node(0, 0)
    rig.kfd_node(1, version)
    rig.release_listing(rig.runtime_digest)


def result_line(rig: Rig) -> str:
    return next(line for line in rig.report.read_text().splitlines() if line.startswith("result: "))


def load_steps():
    spec = importlib.util.spec_from_file_location("amd_check_steps", REPO / "tools" / "amd_check_steps.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STEPS = load_steps()


def port_answers(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def test_a_dry_run_prints_the_plan_and_touches_nothing(rig):
    finished = rig.run("--dry-run")
    assert finished.returncode == 0, finished.stderr
    assert "1. detect the GPU" in finished.stdout and "9. stop the engine" in finished.stdout
    assert ROCM_KIND in finished.stdout and VISION_MODEL in finished.stdout
    assert rig.curl_calls() == [] and not rig.report.exists() and rig.leftover_work() == []


@pytest.mark.parametrize("missing", sorted(KIT_MODELS))
def test_the_kit_names_no_model_of_its_own_and_asks_for_all_three(rig, missing):
    rig.environment.pop(missing)
    finished = rig.run("--dry-run")
    assert finished.returncode == EXIT_USAGE
    assert "AMD_CHECK_CHAT_MODEL, AMD_CHECK_EMBED_MODEL and AMD_CHECK_VISION_MODEL" in finished.stderr
    assert rig.curl_calls() == [] and not rig.report.exists() and rig.leftover_work() == []


def test_no_amd_card_stops_at_detection_with_a_report(rig):
    rig.lspci(INTEL_PCI)
    rig.render_node(driver="i915")
    finished = rig.run()
    assert finished.returncode == EXIT_NO_AMD, finished.stdout
    assert rig.steps()["detect"].startswith("FAIL no AMD GPU found")
    assert "result: FAIL" in rig.report.read_text()
    assert rig.curl_calls() == [] and rig.leftover_work() == []


def test_an_amd_card_without_its_driver_says_to_install_it(rig):
    finished = rig.run()
    assert finished.returncode == EXIT_NO_AMD
    assert "install the driver" in rig.steps()["detect"]


def test_a_render_node_missing_from_dev_is_named(rig):
    rig.render_node(in_dev=False)
    finished = rig.run()
    assert finished.returncode == EXIT_NO_AMD and "not in" in rig.steps()["detect"]


def test_rocm_runs_through_download_config_and_engine_start_then_cleans_up(rig):
    amd_with_rocm(rig)
    finished = rig.run("--stop-after", "start")
    assert finished.returncode == 0, finished.stdout + finished.stderr
    steps = rig.steps()
    assert steps["detect"].startswith("PASS backend rocm.") and "/dev/kfd: yes" in steps["detect"]
    assert "card target: gfx1100" in steps["detect"]
    assert steps["download"] == f"PASS release {RELEASE}, {ROCM_KIND} build, sha256 {rig.runtime_digest} matches the pinned digest (the release listing agrees)"
    assert steps["libraries"].startswith("PASS every library of the rocm backend loads (ROCm libraries: system)")
    assert steps["devices"] == "PASS   ROCm0: Fake Radeon (16368 MiB, 16000 MiB free)"
    assert steps["start"].startswith("PASS version") and "GPU backend rocm (set in the config)" in steps["start"]
    assert "16000 MiB free of 16368 MiB (amd-smi)" in steps["start"]
    assert steps["cleanup"] == "PASS engine stopped, temporary folder removed"
    port = int(re.search(r"listen 127\.0\.0\.1:(\d+)", steps["config"]).group(1))
    assert not port_answers(port) and rig.leftover_work() == []
    assert any("rocm-10.0" in call for call in rig.curl_calls())
    assert result_line(rig) == "result: INCOMPLETE (stopped after start as asked; every step that ran passed)"
    assert f"runtime: release {RELEASE}, {ROCM_KIND} build" in rig.report.read_text()


def test_the_written_config_names_the_backend_and_its_runtime(rig):
    amd_with_rocm(rig)
    finished = rig.run("--stop-after", "config", "--keep")
    assert finished.returncode == 0, finished.stdout
    work = rig.leftover_work()[0]
    config = json.loads((work / "engine.json").read_text())
    assert config["gpu_backend"] == "rocm" and config["listen"].startswith("127.0.0.1:")
    assert config["runtimes"] == {"rocm": {"runner_binary": str(work / "runtime" / "arty-runtime-server"), "library_path": []}}
    assert config["store"] == str(work / "models") and config["pull_keep_free_mb"] == 512


def test_no_kfd_means_the_vulkan_build(rig):
    rig.render_node()
    rig.release_listing(rig.runtime_digest)
    finished = rig.run("--stop-after", "download", FAKE_DEVICES=VULKAN_DEVICES)
    assert finished.returncode == 0, finished.stdout
    steps = rig.steps()
    assert steps["detect"].startswith("PASS backend vulkan (no /dev/kfd)")
    assert f"{VULKAN_KIND} build" in steps["download"] and "Vulkan0" in steps["devices"]
    assert steps["libraries"].startswith("PASS every library of the vulkan backend loads (ROCm libraries: not used)")


def test_a_digest_that_does_not_match_the_release_stops_the_check(rig):
    amd_with_rocm(rig)
    rig.release_listing("0" * 64)
    finished = rig.run()
    assert finished.returncode == EXIT_FAILED
    assert rig.steps()["download"] == (f"FAIL release {RELEASE}, {ROCM_KIND} build has sha256 {rig.runtime_digest}, "
                                       f"but the release lists {'0' * 64}")
    assert "config" not in rig.steps() and rig.leftover_work() == []


def test_an_unreachable_release_listing_still_runs_a_runtime_that_matches_its_pinned_digest(rig):
    amd_with_rocm(rig)
    (rig.root / "release.json").unlink()
    rig.run("--stop-after", "download")
    download = rig.steps()["download"]
    assert download.startswith(f"PASS release {RELEASE}, {ROCM_KIND} build, sha256 {rig.runtime_digest} matches")
    assert "pinned" in download and "listing could not be read" in download


def test_a_runtime_that_does_not_match_its_pinned_digest_stops_the_check_even_when_the_listing_agrees(rig):
    amd_with_rocm(rig)
    finished = rig.run(AMD_CHECK_RUNTIME_SHA256="1" * 64)
    assert finished.returncode == EXIT_FAILED, finished.stdout
    download = rig.steps()["download"]
    assert download.startswith(f"FAIL release {RELEASE}, {ROCM_KIND} build has sha256 {rig.runtime_digest}")
    assert "1" * 64 in download and "libraries" not in rig.steps() and rig.leftover_work() == []


def test_the_readme_names_the_assets_the_kit_downloads():
    readme = (SCRIPT.parents[1] / "README.md").read_text()
    prefix = script_value("ASSET_URL_PREFIX").replace("$RELEASE", RELEASE)
    for asset in (ROCM_ASSET, VULKAN_ASSET):
        assert f"{prefix.rsplit('/', 1)[0]}/{asset}" in readme


def test_a_runtime_with_no_pinned_digest_is_refused_unless_allowed(rig):
    amd_with_rocm(rig)
    kit = rig.kit_with_pins({})
    finished = rig.run("--stop-after", "download", script=kit)
    assert finished.returncode == EXIT_FAILED, finished.stdout
    assert "pins no digest" in rig.steps()["download"] and "--allow-unpinned" in rig.steps()["download"]
    assert "libraries" not in rig.steps()


def test_a_runtime_with_no_pinned_digest_runs_when_allowed_and_the_release_listing_agrees(rig):
    amd_with_rocm(rig)
    kit = rig.kit_with_pins({})
    finished = rig.run("--stop-after", "download", "--allow-unpinned", script=kit)
    assert finished.returncode == 0, finished.stdout
    assert rig.steps()["download"] == (f"PASS release {RELEASE}, {ROCM_KIND} build, sha256 {rig.runtime_digest} matches the "
                                       "release listing (this kit pins no digest for it yet)")


def test_a_runtime_with_no_pinned_digest_and_no_release_listing_is_not_run(rig):
    amd_with_rocm(rig)
    (rig.root / "release.json").unlink()
    kit = rig.kit_with_pins({})
    finished = rig.run("--stop-after", "download", "--allow-unpinned", script=kit)
    assert finished.returncode == EXIT_FAILED, finished.stdout
    assert "pins no digest" in rig.steps()["download"] and "libraries" not in rig.steps()


def test_a_runtime_that_sees_no_gpu_fails(rig):
    amd_with_rocm(rig)
    finished = rig.run(FAKE_DEVICES="Available devices:\n  (none)")
    assert finished.returncode == EXIT_FAILED
    assert rig.steps()["devices"] == "FAIL the runtime lists no ROCm device, so models would run on the CPU"


def test_missing_rocm_libraries_without_amd_s_packages_fail_with_their_names(rig):
    amd_with_rocm(rig)
    finished = rig.run("--no-rocm-wheels", FAKE_LDD_MISSING="1")
    assert finished.returncode == EXIT_FAILED
    assert rig.steps()["libraries"].startswith("FAIL the rocm build cannot load: libamdhip64.so.7 libhipblas.so.3 librocblas.so.5")
    assert rig.pip_calls() == []


def test_amd_s_packages_that_do_not_install_fail_the_library_step(rig):
    amd_with_rocm(rig)
    finished = rig.run(FAKE_LDD_MISSING="1", FAKE_PIP_FAILS="1")
    assert finished.returncode == EXIT_FAILED
    assert rig.steps()["libraries"] == ("FAIL missing libamdhip64.so.7 libhipblas.so.3 librocblas.so.5, and AMD's ROCm "
                                        "packages did not install")


def test_amd_s_packages_bring_both_library_folders_and_the_card_s_kernels(rig):
    amd_with_rocm(rig)
    finished = rig.run("--stop-after", "config", "--keep", FAKE_LDD_MISSING="1")
    assert finished.returncode == 0, finished.stdout
    work = rig.leftover_work()[0]
    [call] = rig.pip_calls()
    assert "rocm[libraries,device-gfx1100]==10.0.0" in call and "--index-url https://stable.repo.amd.com/rocm/whl-next/" in call
    assert call.endswith(f"PIP_CACHE_DIR={work}/pip-cache")
    folders = json.loads((work / "engine.json").read_text())["runtimes"]["rocm"]["library_path"]
    packages = work / "rocm-libs" / "lib" / "python3.13" / "site-packages"
    assert folders == [str(packages / "_rocm_sdk_core" / "lib"), str(packages / "_rocm_sdk_libraries" / "lib")]
    assert "installed: rocm-sdk-device-gfx1100" in rig.steps()["libraries"]
    assert "rocm-sdk-device-gfx1100" in rig.report.read_text().split("ROCm libraries: ", 1)[1].splitlines()[0]


def test_a_card_target_given_by_override_picks_its_kernel_package(rig):
    amd_with_rocm(rig, RX_570)
    finished = rig.run("--backend", "rocm", "--stop-after", "download", FAKE_LDD_MISSING="1", HSA_OVERRIDE_GFX_VERSION="10.3.0")
    assert finished.returncode == 0, finished.stdout
    assert "rocm[libraries,device-gfx1030]==10.0.0" in rig.pip_calls()[0]


def test_no_kernel_package_is_guessed_for_a_card_target_that_cannot_be_read(rig):
    rig.render_node()
    rig.device("kfd")
    rig.release_listing(rig.runtime_digest)
    finished = rig.run("--backend", "rocm", FAKE_LDD_MISSING="1")
    assert finished.returncode == EXIT_FAILED
    assert "no kernel package for card target not readable" in rig.steps()["libraries"] and rig.pip_calls() == []


def test_a_card_the_rocm_build_has_no_code_for_is_checked_on_vulkan(rig):
    amd_with_rocm(rig, RX_570)
    finished = rig.run("--stop-after", "detect")
    assert finished.returncode == 0, finished.stdout
    assert rig.steps()["detect"].startswith("PASS backend vulkan (the ROCm build carries no code for card target gfx803)")


def test_a_missing_venv_module_fails_before_anything_is_downloaded(rig):
    amd_with_rocm(rig)
    finished = rig.run(FAKE_NO_VENV="1")
    assert finished.returncode == EXIT_FAILED
    assert "python3-venv" in rig.steps()["tools"] and rig.curl_calls() == []


def test_unreadable_card_memory_fails_the_start(rig):
    amd_with_rocm(rig)
    finished = rig.run("--stop-after", "start", FAKE_NO_CARD_MEMORY="1")
    assert finished.returncode == EXIT_FAILED
    assert "card memory not readable" in rig.steps()["start"] and rig.steps()["start"].startswith("FAIL")


def test_only_an_intel_vulkan_device_fails_the_device_step(rig):
    rig.render_node()
    rig.release_listing(rig.runtime_digest)
    finished = rig.run(FAKE_DEVICES=INTEL_VULKAN_DEVICES)
    assert finished.returncode == EXIT_FAILED
    assert rig.steps()["devices"].startswith("FAIL the runtime lists only other vendors' Vulkan devices")


def test_an_interrupted_check_is_never_a_pass(rig):
    amd_with_rocm(rig)
    check = rig.start(FAKE_CURL_SLOW="20")
    deadline = time.monotonic() + SCRIPT_TIMEOUT_SECONDS
    while not rig.curl_calls() and time.monotonic() < deadline:
        time.sleep(0.1)
    os.killpg(check.pid, signal.SIGINT)
    check.communicate(timeout=SCRIPT_TIMEOUT_SECONDS)
    assert check.returncode == 130
    assert result_line(rig) == "result: INCOMPLETE (interrupted; only the steps below ran)" and rig.leftover_work() == []


def wait_until(happened, seconds: int = SCRIPT_TIMEOUT_SECONDS) -> None:
    deadline = time.monotonic() + seconds
    while not happened():
        assert time.monotonic() < deadline
        time.sleep(0.05)


def test_a_dropped_connection_does_not_stop_the_check(rig):
    amd_with_rocm(rig)
    check = rig.start("--stop-after", "download", FAKE_CURL_SLOW="1")
    wait_until(rig.curl_calls)
    check.stdout.close()
    os.killpg(check.pid, signal.SIGHUP)
    assert check.wait(timeout=SCRIPT_TIMEOUT_SECONDS) == 0
    assert rig.steps()["devices"].startswith("PASS") and "stopped after download as asked" in result_line(rig)
    assert rig.leftover_work() == []


def test_the_reports_are_whole_and_up_to_date_after_every_step(rig):
    amd_through_wsl(rig)
    json_file = rig.root / "report.json"
    check = rig.start("--json", str(json_file), FAKE_ENGINE_LAYERS=json.dumps(ALL_ON_THE_CARD), FAKE_ENGINE_SLOW="/api/embed")
    seen = []
    try:
        wait_until(rig.report.exists)

        def reached_the_slow_step() -> bool:
            seen.append(rig.report.read_text())
            return "PASS offload-chat-cpu-only" in seen[-1] and "offload-chat-cpu-only" in json_file.read_text()
        wait_until(reached_the_slow_step)
        assert result_line(rig).startswith("result: INCOMPLETE (still running")
        assert json.loads(json_file.read_text())["result"] == "INCOMPLETE" and "PASS detect" in seen[-1]
        assert all("\nsteps:\n  " in text for text in seen)
    finally:
        os.killpg(check.pid, signal.SIGTERM)
        check.communicate(timeout=SCRIPT_TIMEOUT_SECONDS)


def test_a_second_start_goes_on_with_the_files_a_killed_check_left(rig):
    amd_with_rocm(rig)
    downloads = rig.root / "downloads"
    unfinished = downloads / "amd-check-unfinished.gone"
    unfinished.mkdir(parents=True)
    (downloads / f"{ROCM_KIND}.zip.part").write_bytes((rig.root / "runtime.zip").read_bytes()[:300])
    program(rig.bin, "curl", DROPPING_CURL)
    first = rig.run("--stop-after", "config", "--downloads", "downloads", FAKE_DROPS="0", FAKE_LDD_MISSING="1", PIP_NO_CACHE_DIR="1")
    assert first.returncode == 0 and rig.steps()["download"].startswith("PASS"), first.stdout
    assert not unfinished.exists() and f"downloads kept in {downloads}" in rig.steps()["cleanup"]
    assert len(rig.curl_calls()) == 1 and "--no-cache-dir" not in rig.pip_calls()[0]
    assert rig.pip_calls()[0].startswith("PIP_NO_CACHE_DIR=unset ")
    assert rig.pip_calls()[0].endswith(f"PIP_CACHE_DIR={downloads}/pip-cache")
    second = rig.run("--stop-after", "config", "--downloads", "downloads", "--keep", FAKE_DROPS="0")
    assert second.returncode == 0 and len(rig.curl_calls()) == 1, second.stdout
    [kept] = downloads.glob("amd-check.*")
    assert json.loads((kept / "engine.json").read_text())["store"] == str(downloads / "models")


def test_a_kept_runtime_that_is_damaged_is_thrown_away(rig):
    amd_with_rocm(rig)
    kept = rig.root / "downloads" / f"{ROCM_KIND}.zip"
    kept.parent.mkdir()
    kept.write_text("damaged")
    arguments = ("--stop-after", "download", "--downloads", str(kept.parent))
    assert rig.run(*arguments).returncode == EXIT_FAILED and not kept.exists()
    assert rig.run(*arguments).returncode == 0


def test_a_second_check_on_the_same_downloads_is_refused_and_leaves_the_report_alone(rig):
    amd_with_rocm(rig)
    arguments = ("--stop-after", "download", "--downloads", str(rig.root / "downloads"))
    check = rig.start(*arguments, FAKE_CURL_SLOW="3")
    wait_until(rig.curl_calls)
    report = rig.report.read_text()
    second = rig.run(*arguments)
    assert second.returncode == EXIT_FAILED and "still uses" in second.stderr and rig.report.read_text() == report
    check.communicate(timeout=SCRIPT_TIMEOUT_SECONDS)
    assert check.returncode == 0


def test_the_temporary_folder_defaults_to_a_disk_backed_place(rig):
    finished = rig.run("--dry-run", TMPDIR="")
    assert "temporary folder under /var/tmp" in finished.stdout


def test_the_kit_s_own_output_keeps_asset_and_library_names_out(rig):
    amd_with_rocm(rig)
    finished = rig.run("--stop-after", "start", FAKE_LDD_MISSING="1")
    assert finished.returncode == 0, finished.stdout
    assert ROCM_ASSET not in finished.stdout + rig.report.read_text()
    assert "libfake-hip.so" not in finished.stdout


@pytest.mark.parametrize("log, expect, passes", [
    ("load_tensors: offloaded 29/29 layers to GPU\n", "card", True),
    ("load_tensors: offloaded 0/29 layers to GPU\n", "card", False),
    ("load_tensors: offloaded 0/29 layers to GPU\n", "cpu", True),
    ("load_tensors: offloaded 29/29 layers to GPU\n", "cpu", False),
    ("nothing about layers\n", "card", False),
    ("nothing about layers\n", "cpu", False),
])
def test_the_offload_step_reads_only_what_the_step_logged(tmp_path, log, expect, passes):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "model.log").write_text("load_tensors: offloaded 29/29 layers to GPU\nload_tensors: offloaded 0/29 layers to GPU\n")
    since = tmp_path / "sizes.json"
    since.write_text(STEPS.log_sizes(logs))
    with open(logs / "model.log", "a") as appended:
        appended.write(log)
    if passes:
        assert "layers on the card" in STEPS.offload(logs, since, expect)
    else:
        with pytest.raises(STEPS.CheckFailed):
            STEPS.offload(logs, since, expect)


@pytest.mark.parametrize("answer", ['"ROCK 42"', "**ROCK 42**", "Rock 42!", "The text reads: ROCK 42."])
def test_the_picture_check_reads_past_punctuation(tmp_path, monkeypatch, answer):
    monkeypatch.setattr(STEPS, "call", lambda *args, **kwargs: {"message": {"content": answer}})
    assert STEPS.picture("http://127.0.0.1:1", "m", tmp_path / "p.png").startswith("m read")


def test_the_picture_check_still_fails_a_wrong_reading(tmp_path, monkeypatch):
    monkeypatch.setattr(STEPS, "call", lambda *args, **kwargs: {"message": {"content": "ROCKY 4"}})
    with pytest.raises(STEPS.CheckFailed):
        STEPS.picture("http://127.0.0.1:1", "m", tmp_path / "p.png")


def test_the_kit_s_rocm_targets_match_the_engine_s():
    from arty_engine.backend import ROCM_BUILD_TARGETS
    assert set(script_value("ROCM_BUILD_TARGETS").strip('"').split()) == ROCM_BUILD_TARGETS


class FakeEngine:
    def __init__(self, chat_answer: str = "Paris.", pulls: list[list[dict]] = ()):
        pulls = list(pulls)
        self.requests = []
        engine = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                engine.requests.append(("GET", self.path, None))
                self.answer({"models": [{"name": "m", "size_vram": 512 * 1024 * 1024}]} if self.path == "/api/ps" else {"version": "test"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                engine.requests.append(("POST", self.path, body))
                if self.path == "/api/pull":
                    self.answer(*(pulls.pop(0) if pulls else [{"status": "success"}]))
                elif self.path == "/api/embed":
                    self.answer({"embeddings": [[0.0] * 768]})
                elif body["messages"][0].get("images"):
                    self.answer({"message": {"content": "ROCK 42"}})
                else:
                    self.answer({"message": {"content": chat_answer}})

            def answer(self, *lines):
                data = "\n".join(map(json.dumps, lines)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}"

    def close(self):
        self.http.shutdown()
        self.http.server_close()


@pytest.fixture
def fake_engine():
    engines = []

    def start(**settings):
        engine = FakeEngine(**settings)
        engines.append(engine)
        return engine
    yield start
    for engine in engines:
        engine.close()


def test_the_model_checks_against_a_running_engine(rig, fake_engine):
    amd_with_rocm(rig)
    engine = fake_engine()
    finished = rig.run("--engine-url", engine.url)
    assert finished.returncode == 0, finished.stdout
    steps = rig.steps()
    for step in ("pull-chat", "pull-embed", "pull-vision", "chat", "chat-cpu-only", "embed", "picture", "loaded"):
        assert steps[step].startswith("PASS"), (step, steps[step])
    assert steps["memory"].startswith("INFO") and "download" not in steps
    assert result_line(rig).startswith("result: INCOMPLETE (not checked: GPU offload")
    posts = [body for method, path, body in engine.requests if method == "POST"]
    assert [body["model"] for body in posts if "messages" not in body and "input" not in body] == [
        CHAT_MODEL, EMBED_MODEL, VISION_MODEL]
    chats = [body for body in posts if "messages" in body]
    assert [body["options"].get("num_gpu") for body in chats[:2]] == [None, 0]
    image = base64.b64decode(chats[2]["messages"][0]["images"][0])
    assert image.startswith(b"\x89PNG\r\n\x1a\n")
    assert rig.leftover_work() == []


def test_a_wrong_answer_fails_its_check_and_the_rest_still_run(rig, fake_engine):
    amd_with_rocm(rig)
    finished = rig.run("--engine-url", fake_engine(chat_answer="London.").url)
    assert finished.returncode == EXIT_FAILED
    steps = rig.steps()
    assert steps["chat"].startswith(f"FAIL {CHAT_MODEL} answered 'London.'")
    assert steps["embed"].startswith("PASS") and steps["picture"].startswith("PASS")


def test_the_kit_holds_no_home_values_and_the_script_needs_no_sudo():
    home_values = re.compile(r"\b(?:10(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})\b"
                             r"|\bCT ?\d{3}\b|/home/|PRIVATE KEY|\bhf_[A-Za-z0-9]{20}")
    for path in KIT_FILES:
        text = path.read_text()
        assert not home_values.search(text), path
        hosts = set(re.findall(r"https?://([^/\s:)]+)", text))
        assert hosts <= ALLOWED_HOSTS, (path.name, hosts - ALLOWED_HOSTS)
    assert "sudo" not in SCRIPT.read_text() and "sudo" not in KIT_FILES[1].read_text()


def test_the_rocm_build_is_checked_against_the_rocm_pin(rig):
    amd_with_rocm(rig)
    kit = rig.kit_pinned_to_this_runtime(ROCM_KIND)
    finished = rig.run("--stop-after", "download", script=kit)
    assert finished.returncode == 0, finished.stdout
    assert rig.steps()["download"].startswith(f"PASS release {RELEASE}, {ROCM_KIND} build, sha256 {rig.runtime_digest}")
    assert rig.steps()["download"].endswith("(the release listing agrees)")


def test_the_vulkan_build_is_checked_against_the_vulkan_pin(rig):
    rig.render_node()
    rig.release_listing(rig.runtime_digest)
    kit = rig.kit_pinned_to_this_runtime(VULKAN_KIND)
    finished = rig.run("--stop-after", "download", script=kit, FAKE_DEVICES=VULKAN_DEVICES)
    assert finished.returncode == 0, finished.stdout
    assert rig.steps()["download"].startswith(f"PASS release {RELEASE}, {VULKAN_KIND} build, sha256 {rig.runtime_digest}")
    assert rig.steps()["download"].endswith("(the release listing agrees)")


def test_the_copied_kit_still_fails_a_runtime_the_release_listing_does_not_name(rig):
    amd_with_rocm(rig)
    rig.release_listing("0" * 64)
    kit = rig.kit_pinned_to_this_runtime(ROCM_KIND)
    finished = rig.run("--stop-after", "download", script=kit)
    assert finished.returncode == EXIT_FAILED, finished.stdout
    assert rig.steps()["download"].endswith(f"but the release lists {'0' * 64}")


def test_a_build_is_never_checked_against_the_other_build_s_pin(rig):
    rig.render_node()
    rig.release_listing(rig.runtime_digest)
    kit = rig.kit_with_pins({ROCM_KIND: rig.runtime_digest, VULKAN_KIND: "1" * 64})
    finished = rig.run("--stop-after", "download", script=kit, FAKE_DEVICES=VULKAN_DEVICES)
    assert finished.returncode == EXIT_FAILED
    assert f"this kit pins {'1' * 64}" in rig.steps()["download"]


def test_the_test_hook_that_replaces_the_pin_is_documented():
    guide = (SCRIPT.parents[1] / "docs" / "amd-check.md").read_text()
    assert "`AMD_CHECK_RUNTIME_SHA256`" in guide and "leave them unset on a real run" in guide


BIG_MODEL = "hf.co/Someone/Big-GGUF:Q8_0"
ALL_ON_THE_CARD = {"card": 30, "cpu": 0, "big": 20}
LIBRARY_ORDER = "library-order"
RUNTIME_VERBOSITY = "runtime-verbosity"
RECORDING_LDD = FAKE_LDD.replace("#!/bin/bash\n", "#!/bin/bash\n" f'echo "ldd $LD_LIBRARY_PATH" >> "$FAKE_ROOT/{LIBRARY_ORDER}"\n')
RECORDING_SERVER = ("#!/bin/bash\n" f'echo "server $LD_LIBRARY_PATH shown=${{ROCR_VISIBLE_DEVICES-all}}" >> "$FAKE_ROOT/{LIBRARY_ORDER}"\n'
                    f'echo "${{{RUNTIME_LOG_LEVEL}-unset}}" >> "$FAKE_ROOT/{RUNTIME_VERBOSITY}"\n'
                    + FAKE_SERVER.removeprefix("#!/bin/bash\n"))
ENGINE_ON_THE_FAKE_MACHINE = f"""
import os, sys
from pathlib import Path
sys.path.insert(0, {str(REPO)!r})
from arty_engine import wsl
wsl.ROOT = Path(os.environ["FAKE_ROOT"])
wsl.TOOL_TIMEOUT_SECONDS = 2
"""


def amd_through_wsl(rig: Rig, *cards: dict, rocm: str = "7.1.0-84") -> None:
    rig.device("dxg")
    program(rig.bin, "lspci", "#!/bin/bash\nexit 1\n")
    program(rig.bin, "rocminfo", f"#!/bin/bash\n{printing(rocminfo_listing(*(cards or (BIG_CARD,))))}\n")
    program(rig.bin, "amd-smi", f"#!/bin/bash\n{printing(amd_smi_usage((24464, 700)))}\n")
    program(rig.bin, "ldd", RECORDING_LDD)
    (rig.root / "rocm" / ".info").mkdir(parents=True)
    (rig.root / "rocm" / ".info" / "version").write_text(f"{rocm}\n")
    patches = rig.root / "python"
    patches.mkdir()
    (patches / "sitecustomize.py").write_text(ENGINE_ON_THE_FAKE_MACHINE)
    rig.environment.update(LD_LIBRARY_PATH=WSL_LIBRARIES, HSA_ENABLE_DXG_DETECTION="1", ROCM_PATH=str(rig.root / "rocm"),
                           PYTHONPATH=str(patches))
    for variable in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        rig.environment.pop(variable, None)
    archive = rig.root / "runtime.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("arty-runtime-server", RECORDING_SERVER)
        bundle.writestr("libfake-hip.so", "")
    rig.runtime_digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    rig.environment["AMD_CHECK_RUNTIME_SHA256"] = rig.runtime_digest
    rig.release_listing(rig.runtime_digest)


def environments_seen(rig: Rig) -> list[str]:
    return (rig.root / LIBRARY_ORDER).read_text().splitlines()


def test_an_amd_card_through_wsl_passes_detect_libraries_devices_and_start(rig):
    amd_through_wsl(rig)
    finished = rig.run("--stop-after", "start")
    assert finished.returncode == 0, finished.stdout + finished.stderr
    steps = rig.steps()
    for step in ("detect", "download", "libraries", "devices", "config", "recognise", "start"):
        assert steps[step].startswith("PASS"), (step, steps[step])
    assert steps["detect"].startswith("PASS backend rocm, AMD card through WSL.") and "card target: gfx1100" in steps["detect"]
    assert "AMD card through WSL found" in steps["recognise"] and "models run on the AMD card through WSL with rocm" in steps["recognise"]
    assert "23764 MiB free of 24464 MiB (amd-smi)" in steps["start"]
    report = rig.report.read_text()
    assert "\nmachine: AMD card through WSL (" in report and "amdgpu driver: none, Windows drives the card" in report


def test_the_machine_s_library_folders_stay_first_in_everything_the_check_starts(rig):
    amd_through_wsl(rig)
    finished = rig.run("--stop-after", "config", "--keep")
    assert finished.returncode == 0, finished.stdout
    seen = environments_seen(rig)
    assert [line.split()[0] for line in seen] == ["ldd", "ldd", "ldd", "server"]
    assert all(line.split()[1].startswith(f"{WSL_LIBRARIES}:") for line in seen)
    server = seen[-1].split()[1].removeprefix(f"{WSL_LIBRARIES}:").split(":")
    assert [Path(folder).parent.name for folder in server[:2]] == ["_rocm_sdk_core", "_rocm_sdk_libraries"]
    assert server[-1].endswith("/runtime")


def test_an_empty_library_variable_through_wsl_adds_no_empty_folder(rig):
    amd_through_wsl(rig)
    rig.environment["LD_LIBRARY_PATH"] = ""
    finished = rig.run("--stop-after", "start")
    assert finished.returncode == 0, finished.stdout
    assert not any(line.split()[1].startswith(":") or "::" in line for line in environments_seen(rig))


def test_through_wsl_amd_s_packages_are_used_even_when_the_image_has_libraries_of_the_same_name(rig):
    amd_through_wsl(rig)
    assert rig.run("--stop-after", "download").returncode == 0
    [call] = rig.pip_calls()
    assert "rocm[libraries,device-gfx1100]==10.0.0" in call and "installed: rocm-sdk-device-gfx1100" in rig.steps()["libraries"]


def test_the_integrated_card_is_hidden_and_the_big_one_is_checked(rig):
    amd_through_wsl(rig, INTEGRATED_CARD, BIG_CARD)
    finished = rig.run("--stop-after", "start")
    assert finished.returncode == 0, finished.stdout
    assert "card target: gfx1100" in rig.steps()["detect"] and "left out: AMD Radeon(TM) Graphics (gfx1036)" in rig.steps()["detect"]
    assert environments_seen(rig)[-1].endswith("shown=1") and "of 24464 MiB" in rig.steps()["start"]


def test_an_integrated_card_that_stays_visible_fails_the_device_step(rig):
    amd_through_wsl(rig, INTEGRATED_CARD, BIG_CARD)
    finished = rig.run(FAKE_DEVICES=f"{ROCM_DEVICES}\n  ROCm1: Fake Graphics (512 MiB, 500 MiB free)")
    assert finished.returncode == EXIT_FAILED and "did not hide the integrated graphics" in rig.steps()["devices"]


@pytest.mark.parametrize("rocminfo", [None, "exit 1", "sleep 30 & sleep 30", "echo 'WSL environment detected.'"],
                         ids=["missing", "failing", "hanging", "no card"])
def test_wsl_without_a_visible_amd_card_stops_at_detection(rig, rocminfo):
    amd_through_wsl(rig)
    (rig.bin / "rocminfo").unlink()
    if rocminfo:
        program(rig.bin, "rocminfo", f"#!/bin/bash\n{rocminfo}\n")
    started = time.monotonic()
    finished = rig.run()
    assert finished.returncode == EXIT_NO_AMD and time.monotonic() - started < 20
    assert rig.steps()["detect"].startswith("FAIL no AMD GPU found") and "as on every WSL machine" in rig.steps()["detect"]
    assert "machine: WSL without a visible AMD card" in rig.report.read_text() and rig.curl_calls() == []


def test_an_image_with_an_older_rocm_stops_before_anything_is_downloaded(rig):
    amd_through_wsl(rig, rocm="7.0.2-56")
    finished = rig.run()
    assert finished.returncode == EXIT_NO_AMD and "ROCm 7.0.2 in the image is older than the 7.1" in rig.steps()["detect"]
    assert rig.curl_calls() == []


def test_a_wsl_card_the_rocm_build_has_no_code_for_is_not_sent_to_vulkan(rig):
    amd_through_wsl(rig, {**BIG_CARD, "target": "gfx803"})
    finished = rig.run()
    assert finished.returncode == EXIT_NO_AMD and "no code for card target gfx803" in rig.steps()["detect"]


def test_a_broken_amd_smi_still_starts_and_the_report_says_where_the_memory_was_read(rig):
    amd_through_wsl(rig)
    program(rig.bin, "amd-smi", "#!/bin/bash\nexit 1\n")
    finished = rig.run("--stop-after", "start")
    assert finished.returncode == 0, finished.stdout
    assert "(rocminfo, which does not show what other programs use)" in rig.steps()["start"]


def test_ordinary_linux_is_named_in_the_report_and_keeps_replacing_the_library_variable(rig):
    amd_with_rocm(rig)
    program(rig.bin, "ldd", RECORDING_LDD)
    rig.environment["LD_LIBRARY_PATH"] = "/somewhere"
    assert rig.run("--stop-after", "download").returncode == 0
    assert "\nmachine: ordinary Linux with the amdgpu driver\n" in rig.report.read_text()
    assert environments_seen(rig)[0].split()[1].endswith("/runtime") and "/somewhere" not in environments_seen(rig)[0]


DROPPING_CURL = """#!/bin/bash
case "${@: -1}" in *api.github.com* | *huggingface.co*) exit 22 ;; https://github.com/) exit 0 ;; esac
echo "$*" >> "$FAKE_ROOT/curl-calls"
while [ $# -gt 1 ]; do
  [ "$1" = -o ] && { out=$2; shift; }
  shift
done
have=$(stat -c %s "$out" 2>/dev/null || echo 0)
tail -c +$((have + 1)) "$FAKE_ROOT/runtime.zip" | head -c 200 >> "$out"
[ "$(wc -l < "$FAKE_ROOT/curl-calls")" -lt "$FAKE_DROPS" ] && exit 18
tail -c +$((have + 201)) "$FAKE_ROOT/runtime.zip" >> "$out"
"""


@pytest.mark.parametrize("drops, status", [(3, "PASS"), (9, "FAIL")], ids=["comes through", "gives up"])
def test_a_dropped_runtime_download_goes_on_from_where_it_stopped_at_most_three_times(rig, drops, status):
    amd_with_rocm(rig)
    program(rig.bin, "curl", DROPPING_CURL)
    finished = rig.run("--stop-after", "download", FAKE_DROPS=str(drops))
    assert rig.steps()["download"].startswith(status), finished.stdout
    assert len(rig.curl_calls()) == 3
    for option in ("-C -", f"--connect-timeout {script_value('TOOL_SECONDS')}",
                   f"--speed-limit 1 --speed-time {script_value('STALLED_SECONDS')}"):
        assert all(f" {option} " in f" {call} " for call in rig.curl_calls())


def test_amd_s_packages_are_tried_three_times(rig):
    amd_with_rocm(rig)
    rig.run(FAKE_LDD_MISSING="1", FAKE_PIP_FAILS="1")
    assert len(rig.pip_calls()) == 3


def test_a_dropped_model_download_is_asked_for_again_and_shows_how_far_it_is(fake_engine, monkeypatch, capsys):
    monkeypatch.setattr(STEPS, "PROGRESS_SECONDS", 0)
    drop = [{"status": "pulling", "total": 3_000_000_000, "completed": 1_000_000_000}, {"error": "stopped, pull again to resume"}]
    engine = fake_engine(pulls=[drop, drop, [{"status": "success"}]])
    assert STEPS.pull(engine.url, "m", 0) == "m pulled"
    told = capsys.readouterr().err
    assert "m: 1000 of 3000 MB" in told and "try 2 of 3 stopped" in told and "pull again to resume" in told
    engine = fake_engine(pulls=[drop] * 4)
    with pytest.raises(STEPS.CheckFailed, match="pull again to resume"):
        STEPS.pull(engine.url, "m", 0)
    assert len(engine.requests) == 3


def test_a_model_whose_download_drops_once_is_still_checked(rig, fake_engine):
    amd_with_rocm(rig)
    finished = rig.run("--engine-url", fake_engine(pulls=[[{"error": "stopped"}]]).url)
    assert finished.returncode == 0, finished.stdout
    assert rig.steps()["pull-chat"].startswith("PASS") and rig.steps()["chat"].startswith("PASS")


def test_a_long_download_prints_a_line_now_and_then(rig):
    amd_with_rocm(rig)
    finished = rig.run("--stop-after", "download", FAKE_CURL_SLOW="2", AMD_CHECK_PROGRESS_SECONDS="0.5")
    assert finished.returncode == 0
    assert re.search(r"model runtime: \d+ MB written so far", finished.stdout + finished.stderr)


@pytest.mark.parametrize("hanging, text, step", [
    ("curl", FAKE_CURL.replace("  *api.github.com*) ", "  *api.github.com*) sleep 45; "), "download"),
    ("arty-runtime-server", "#!/bin/bash\nexec sleep 45\n", "devices")], ids=["release listing", "device list"])
def test_nothing_overruns_the_time_limit(rig, hanging, text, step):
    amd_with_rocm(rig)
    if hanging == "curl":
        program(rig.bin, "curl", text)
    else:
        with zipfile.ZipFile(rig.root / "runtime.zip", "w") as bundle:
            bundle.writestr(hanging, text)
            bundle.writestr("libfake-hip.so", "")
        rig.environment["AMD_CHECK_RUNTIME_SHA256"] = hashlib.sha256((rig.root / "runtime.zip").read_bytes()).hexdigest()
        rig.release_listing(rig.environment["AMD_CHECK_RUNTIME_SHA256"])
    started = time.monotonic()
    finished = rig.run("--max-minutes", "8", AMD_CHECK_MINUTE_SECONDS="1")
    assert finished.returncode == EXIT_TIME_UP and time.monotonic() - started < 30, finished.stdout
    assert step in rig.steps() and result_line(rig).startswith("result: INCOMPLETE (stopped at the limit")


def full_run(rig, *arguments, **extra):
    amd_through_wsl(rig)
    return run_through_wsl(rig, *arguments, **extra)


def run_through_wsl(rig, *arguments, layers=None, **extra):
    return rig.run(*arguments, FAKE_ENGINE_LAYERS=json.dumps({**ALL_ON_THE_CARD, **(layers or {})}), **extra)


def test_a_whole_run_through_wsl_passes_and_measures_nothing_unless_asked(rig):
    finished = full_run(rig)
    assert finished.returncode == 0, finished.stdout
    assert result_line(rig) == "result: PASS" and rig.steps()["offload-chat"] == "PASS 30/30 layers on the card"
    assert not {"speed-card", "speed-cpu", "tune", "big-model", "pull-big"} & set(rig.steps())


@pytest.mark.parametrize("set_by_hand", [{}, {RUNTIME_LOG_LEVEL: "1"}], ids=["unset", "too low"])
def test_the_check_sets_the_log_level_that_tells_where_the_layers_ran_on_its_own_engine_only(rig, set_by_hand):
    finished = full_run(rig, **set_by_hand)
    assert finished.returncode == 0, finished.stdout
    assert rig.steps()["offload-chat"] == "PASS 30/30 layers on the card"
    seen = (rig.root / RUNTIME_VERBOSITY).read_text().splitlines()
    assert set(seen) == {set_by_hand.get(RUNTIME_LOG_LEVEL, "unset")}


def test_a_missing_layers_line_says_the_log_did_not_tell_rather_than_that_the_cpu_ran_it(rig):
    finished = full_run(rig, layers={"card": None})
    assert finished.returncode == EXIT_FAILED, finished.stdout
    said = rig.steps()["offload-chat"]
    assert said.startswith("FAIL the log did not tell where the model ran")
    assert "which is not the same as running on the CPU" in said


def test_some_layers_on_the_card_is_partly_and_the_speed_line_says_what_ran_where(rig):
    json_file = rig.root / "report.json"
    reason = f"{CHAT_MODEL} needs ~9000 MiB but only 700 MiB is free on the card (used by other programs); the rest stays out"
    finished = full_run(rig, "--speed", "--json", str(json_file), layers={"card": 1}, FAKE_ENGINE_WARNING=reason)
    assert finished.returncode == EXIT_PARTLY, finished.stdout
    steps = rig.steps()
    assert result_line(rig).startswith("result: PARTLY (") and json.loads(json_file.read_text())["result"] == "PARTLY"
    for step in ("offload-chat", "offload-speed-card"):
        assert steps[step].startswith("PARTLY 1/30 layers on the card") and f"the engine said: {reason}" in steps[step]
    assert "the engine's log gives no reason" in steps["offload-embed"]
    assert steps["speed-card"] == (f"PASS {CHAT_MODEL}, 1/30 layers on the card and 29 on the CPU: reading 1000.0 tokens/s, "
                                   "writing 100.0 tokens/s")
    assert f"{CHAT_MODEL}, 0/30 layers on the card, all on the CPU: reading" in steps["speed-cpu"]


def test_a_failed_step_outranks_a_model_that_ran_partly_on_the_card(rig):
    finished = full_run(rig, layers={"card": 1, "cpu": 3})
    assert finished.returncode == EXIT_FAILED and result_line(rig) == "result: FAIL"


def test_the_speed_is_measured_on_a_fresh_load_and_does_not_guess_where_it_ran(tmp_path, monkeypatch):
    asked = []

    def answer(url, path, body=None, timeout=0):
        asked.append((path, body))
        return {"prompt_eval_count": 1000, "prompt_eval_duration": 10 ** 9, "eval_count": 100, "eval_duration": 10 ** 9}
    monkeypatch.setattr(STEPS, "call", answer)
    line = STEPS.speed("http://127.0.0.1:1", "m", False, tmp_path / "numbers.json")
    assert asked[0] == ("/api/generate", {"model": "m", "keep_alive": 0}) and all("prompt" in body for _, body in asked[1:])
    assert line.startswith("m, where its layers ran is not known: reading 1000.0")


def test_the_optional_steps_report_their_speeds_in_the_report_and_as_json(rig):
    json_file = rig.root / "report.json"
    finished = full_run(rig, "--speed", "--tune", "--big-model", BIG_MODEL, "--json", str(json_file), "--max-minutes", "30",
                        FAKE_ENGINE_MODEL_MB="30000")
    assert finished.returncode == 0, finished.stdout + finished.stderr
    steps = rig.steps()
    assert steps["speed-card"].endswith("on the card: reading 1000.0 tokens/s, writing 100.0 tokens/s")
    assert steps["speed-cpu"].endswith("on the CPU: reading 100.0 tokens/s, writing 10.0 tokens/s")
    assert "before reading 900.0 and writing 50.0 tokens/s, after reading 1500.0 and writing 51.0" in steps["tune"]
    assert steps["offload-big-model"] == "PASS 20/30 layers on the card" and "30000 MiB on a card with 24464 MiB" in steps["big-model"]
    written = json.loads(json_file.read_text())
    assert written["result"] == "PASS" and written["machine"].startswith("AMD card through WSL")
    assert written["measured"]["speed-card"] == {"reading_tokens_per_second": 1000.0, "writing_tokens_per_second": 100.0}
    assert written["measured"]["tune"]["settings"] == {"batch": 2048}
    assert written["measured"]["big-model"] == {"model_mb": 30000, "card_mb": 24464}
    assert {step["step"]: f"{step['status']} {step['detail']}" for step in written["steps"]} == steps
    assert "python" in written["versions"] and rig.leftover_work() == []


@pytest.mark.parametrize("layers, step", [({"card": 0}, "offload-speed-card"), ({"cpu": 3}, "offload-speed-cpu"),
                                          ({"card": 0}, "offload-tune"), ({"big": 0}, "offload-big-model"),
                                          ({"big": 30}, "offload-big-model")])
def test_an_optional_step_fails_when_the_layers_are_in_the_wrong_place(rig, layers, step):
    finished = full_run(rig, "--speed", "--tune", "--big-model", BIG_MODEL, layers=layers, FAKE_ENGINE_MODEL_MB="30000")
    assert finished.returncode == EXIT_FAILED and rig.steps()[step].startswith("FAIL"), rig.steps()
    assert result_line(rig) == "result: FAIL"


def test_experts_in_normal_memory_count_as_a_split(rig):
    finished = full_run(rig, "--big-model", BIG_MODEL, layers={"big": 30, "cpu_mb": 9000}, FAKE_ENGINE_MODEL_MB="30000")
    assert finished.returncode == 0, finished.stdout
    assert rig.steps()["offload-big-model"].startswith("PASS 30/30 layers on the card, 9000 MiB of the model in normal memory")


def test_a_big_model_that_is_not_bigger_than_the_card_fails(rig):
    finished = full_run(rig, "--big-model", BIG_MODEL, FAKE_ENGINE_MODEL_MB="20000")
    assert finished.returncode == EXIT_FAILED and "not bigger than the card's 24464 MiB" in rig.steps()["big-model"]


HANGING_DOWNLOAD_CURL = """#!/bin/bash
[ "${@: -1}" != https://github.com/ ] || exit 0
echo "$*" >> "$FAKE_ROOT/curl-calls"
touch "$FAKE_ROOT/slow-step-reached"
exec sleep 600
"""
HANGING_PIP = """#!/bin/bash
touch "$FAKE_ROOT/slow-step-reached"
exec sleep 600
"""


def full_run_cut_off_in_the_slow_step(rig, first_limit: int, *arguments, **extra):
    amd_through_wsl(rig)
    limit = first_limit
    while True:
        finished = run_through_wsl(rig, "--max-minutes", str(limit), *arguments, AMD_CHECK_MINUTE_SECONDS="1",
                                   seconds=limit + SCRIPT_TIMEOUT_SECONDS, **extra)
        assert finished.returncode == EXIT_TIME_UP, finished.stdout
        if (rig.root / "slow-step-reached").exists():
            return finished, limit
        limit *= 2


@pytest.mark.parametrize("slow, program_text, step", [("bin/curl", HANGING_DOWNLOAD_CURL, "download"),
                                                      ("fake-pip", HANGING_PIP, "libraries"), ("", "", "pull-chat")],
                         ids=["download", "packages", "model"])
def test_the_time_limit_stops_the_check_cleans_up_and_still_writes_both_reports(rig, slow, program_text, step):
    json_file = rig.root / "report.json"
    if slow:
        program(rig.root, slow, program_text)
    finished, limit = full_run_cut_off_in_the_slow_step(rig, FIRST_LIMIT_TRIED, "--json", str(json_file),
                                                        FAKE_ENGINE_SLOW="" if slow else "/api/pull")
    assert result_line(rig) == f"result: INCOMPLETE (stopped at the limit of {limit} minutes; only the steps below ran)"
    assert json.loads(json_file.read_text())["result"] == "INCOMPLETE" and rig.leftover_work() == []
    assert rig.steps()[step] == f"INFO not finished when the limit of {limit} minutes was reached"
    assert "trying again" not in finished.stdout


def test_a_failure_before_the_time_limit_stays_a_failure(rig):
    finished = full_run(rig, "--max-minutes", "25", layers={"card": 0}, AMD_CHECK_MINUTE_SECONDS="1", FAKE_ENGINE_SLOW="/api/embed")
    assert finished.returncode == EXIT_FAILED and result_line(rig) == "result: FAIL"


LISTING_CURL = """#!/bin/bash
case "${@: -1}" in
  *api.github.com*) cat "$FAKE_ROOT/release.json" ;;
  *huggingface.co*Tiny-VL*) exit 22 ;;
  *huggingface.co*) cat "$FAKE_ROOT/listing.json" ;;
  https://github.com/) exit 0 ;;
  *) exit 6 ;;
esac
"""


def test_the_size_of_the_downloads_is_estimated_before_the_first_one(rig):
    amd_with_rocm(rig)
    program(rig.bin, "curl", LISTING_CURL)
    release = {"assets": [{"name": ROCM_ASSET, "size": 260_000_000}]}
    (rig.root / "release.json").write_text(json.dumps(release))
    files = [{"rfilename": f"tiny-{quant}.gguf", "lfs": {"sha256": "1" * 64, "size": size}}
             for quant, size in (("Q8_0", 1_500_000_000), ("F16", 250_000_000))]
    (rig.root / "listing.json").write_text(json.dumps({"siblings": files}))
    finished = rig.run()
    size = rig.steps()["download-size"]
    assert size.startswith(f"INFO at least 2.01 GB: model runtime 0.26 GB, {CHAT_MODEL} 1.50 GB, {EMBED_MODEL} 0.25 GB, "
                           f"{VISION_MODEL} of unknown size") and "AMD's ROCm packages come on top" in size
    assert finished.stdout.index("PASS detect") < finished.stdout.index("INFO download-size") < finished.stdout.index("FAIL download:")


def test_a_wrong_machine_gets_a_clear_line_and_downloads_nothing(rig):
    rig.lspci(INTEL_PCI)
    finished = rig.run()
    assert finished.returncode == EXIT_NO_AMD
    assert "NO USABLE AMD CARD HERE: stopping, nothing was downloaded" in finished.stdout
    assert rig.curl_calls() == [] and rig.pip_calls() == []


def test_the_first_answer_takes_under_a_minute_even_when_every_tool_hangs():
    tools, versions = int(script_value("TOOL_SECONDS")), int(script_value("VERSION_SECONDS"))
    assert 2 * tools + 2 * versions + STEPS.LISTING_SECONDS + 1 + STEPS.DISK_SECONDS < 60


@pytest.mark.parametrize("rocblas_folder, fetched", [("/opt/rocm-host/lib", False), ("/usr/lib", True)],
                         ids=["machine's own win", "one is not the machine's"])
def test_amd_s_packages_are_not_fetched_when_the_machine_s_libraries_win_anyway(rig, rocblas_folder, fetched):
    amd_through_wsl(rig)
    listed = [("libamdhip64.so.7", "/usr/lib/wsl/lib"), ("libhipblas.so.3", "/opt/rocm-host/lib"), ("librocblas.so.5", rocblas_folder)]
    program(rig.bin, "ldd", "#!/bin/bash\n" + "".join(f"echo '\t{name} => {folder}/{name} (0x0)'\n" for name, folder in listed))
    assert rig.run("--stop-after", "download").returncode == 0
    libraries = rig.steps()["libraries"]
    assert bool(rig.pip_calls()) == fetched and ("were not fetched" in libraries) != fetched
    assert f"loaded from {' '.join(sorted({folder for _, folder in listed}))})" in libraries


@pytest.mark.parametrize("setting, shown", [("1", "HSA_ENABLE_DXG_DETECTION: 1;"), ("", "HSA_ENABLE_DXG_DETECTION: not set;")])
def test_the_detect_line_says_whether_the_dxg_variable_is_set(rig, setting, shown):
    amd_through_wsl(rig)
    rig.environment["HSA_ENABLE_DXG_DETECTION"] = setting
    rig.run("--stop-after", "detect")
    assert shown in rig.steps()["detect"]


def test_rocminfo_outside_the_path_is_found_and_named_in_the_report(rig):
    amd_through_wsl(rig)
    folder = rig.root / "rocm" / "bin"
    folder.mkdir()
    (rig.bin / "rocminfo").rename(folder / "rocminfo")
    assert rig.run("--stop-after", "detect").returncode == 0
    assert f"rocminfo: {folder}/rocminfo" in rig.report.read_text()


def test_the_rented_guide_starts_the_check_detached_and_keeps_its_downloads():
    guide = (REPO / "tools" / "amd-rented.md").read_text()
    start = next(line for line in guide.splitlines() if "--max-minutes 30" in line)
    for part in ("nohup setsid tools/amd-check.sh", "--downloads ../amd-downloads", ">>amd-check.log 2>&1 </dev/null &", "tail -f amd-check.log"):
        assert part in start
    assert "git clone --branch <branch>" in guide


def test_the_rented_guide_is_one_list_from_before_paying_to_ending_the_rental():
    guide = (REPO / "tools" / "amd-rented.md").read_text()
    in_order = ("Before you pay", "ROCm 7.1 or newer", "git bundle create", "The first minute", "scp -P <port> arty-engine.bundle", "git clone --branch",
                "\ndf -h ", "\nrocminfo | grep gfx", "\nexport AMD_CHECK_CHAT_MODEL=",
                "\ntools/amd-check.sh --stop-after detect --downloads ../amd-downloads\n", "\nnohup setsid", "Looking at its progress",
                "amd-check-report.*", "Ending the rental", "**End the rental")
    places = [guide.index(part) for part in in_order]
    assert places == sorted(places)


def test_the_tuning_is_not_started_when_too_little_time_is_left(rig):
    finished = full_run(rig, "--tune", "--max-minutes", "100", AMD_CHECK_MINUTE_SECONDS="1")
    assert finished.returncode == EXIT_TIME_UP and rig.steps()["tune"].startswith("INFO not started")
    assert result_line(rig).startswith("result: INCOMPLETE (stopped at the limit of 100 minutes")


@pytest.mark.parametrize("minutes", ["0", "1.5", "soon", ""])
def test_a_time_limit_that_is_no_whole_number_is_refused(rig, minutes):
    assert rig.run("--dry-run", "--max-minutes", minutes).returncode == EXIT_USAGE


def test_the_plan_names_the_optional_steps_only_when_asked(rig):
    assert "tuning" not in rig.run("--dry-run").stdout
    planned = rig.run("--dry-run", "--speed", "--tune", "--big-model", BIG_MODEL, "--max-minutes", "20").stdout
    assert "speed of the chat model" in planned and "tuning" in planned and BIG_MODEL in planned and "after 20 minutes" in planned


def test_the_unpacked_runtime_counts_as_a_pinned_release_so_it_can_be_tuned(rig):
    from arty_engine.runtime import runs_a_pinned_release
    amd_with_rocm(rig)
    assert rig.run("--stop-after", "config", "--keep").returncode == 0
    config = json.loads((rig.leftover_work()[0] / "engine.json").read_text())
    assert runs_a_pinned_release(config["runtimes"]["rocm"]["runner_binary"])


def test_the_space_check_and_the_texts_follow_the_measured_size_of_amd_s_packages(rig):
    amd_through_wsl(rig)
    assert rig.run("--stop-after", "detect").returncode == 0
    assert "counted at an assumed 1000 MB to download" in rig.steps()["space"]
    assert "about 0.75 GB to download and 3.1 GB on disk" in rig.steps()["download-size"]
    for name in ("docs/amd-check.md", "tools/amd-rented.md"):
        text = " ".join((REPO / name).read_text().split())
        assert "0.75 GB" in text and "3.1 GB" in text, name
        assert not re.search(r"assum\w+ (?:at )?(?:an )?(?:assumed )?3 GB|several GB|17 GB", text), name


def test_the_rented_guide_names_the_models_and_what_the_real_run_found_about_the_machine():
    guide = (REPO / "tools" / "amd-rented.md").read_text()
    for part in ("hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0", "hf.co/nomic-ai/nomic-embed-text-v1.5-GGUF:F16",
                 "hf.co/Qwen/Qwen3-VL-2B-Instruct-GGUF:Q4_K_M", "bash -s", "without a shell", "WebGL2"):
        assert part in guide, part
    assert "No such run has been done" not in guide


def test_the_amd_page_says_what_was_tested_and_what_was_not():
    page = " ".join((REPO / "docs" / "amd.md").read_text().split())
    for part in ("RX 7900 XTX", "gfx1100", "through WSL", "ROCm 10.0.0", "20,264", "221.5", "273", "45.6",
                 "other AMD cards", "a model bigger than the card", "plain Linux without WSL"):
        assert part in page, part
    assert "No real AMD run" not in page


def called_for_downloads(rig: Rig) -> list[str]:
    return [call for call in rig.curl_calls() if "/releases/download/" in call]


@pytest.mark.parametrize("arguments", [(), ("--stop-after", "detect")], ids=["whole run", "detect"])
def test_too_little_free_space_stops_before_any_download_and_names_the_folder(rig, arguments):
    amd_through_wsl(rig)
    finished = rig.run(*arguments, FAKE_FREE_KB="9000000")
    assert finished.returncode == EXIT_FAILED, finished.stdout
    assert rig.steps()["space"].startswith(
        f"FAIL not enough disk space: 9.2 GB free, 10.1 GB needed on the disk of {rig.root}/tmp; AMD's packages are counted")
    assert called_for_downloads(rig) == [] and rig.pip_calls() == [] and rig.leftover_work() == []


def test_enough_free_space_goes_on(rig):
    amd_through_wsl(rig)
    assert rig.run("--stop-after", "detect", FAKE_FREE_KB="10000000").returncode == 0
    assert rig.steps()["space"].startswith("INFO 10.2 GB free, 10.1 GB needed")


@pytest.mark.parametrize("small, needed", [("downloads/models", "3.4"), ("downloads/pip-cache", "1.0"), ("tmp", "0.1"),
                                           ("downloads", "11.0")])
def test_each_folder_is_held_against_the_disk_it_is_on(rig, small, needed):
    amd_through_wsl(rig)
    for folder in ("models", "pip-cache"):
        (rig.root / "downloads" / folder).mkdir(parents=True)
    finished = rig.run("--stop-after", "detect", "--downloads", "downloads", FAKE_SMALL_DISK=str(rig.root / small),
                       FAKE_SMALL_DISK_KB="50000")
    assert finished.returncode == EXIT_FAILED, finished.stdout
    assert f"0.1 GB free, {needed} GB needed on the disk of {rig.root / small}" in rig.steps()["space"]


def test_what_an_earlier_run_downloaded_needs_no_space_again(rig):
    amd_through_wsl(rig)
    downloads = rig.root / "downloads"
    for name, size in ((f"{ROCM_KIND}.zip", 260), ("models/blob", 2900), ("pip-cache/wheel", 1000), ("amd-check-unfinished.gone/x", 1)):
        (downloads / name).parent.mkdir(parents=True, exist_ok=True)
        with open(downloads / name, "wb") as kept:
            kept.truncate(size * 1_000_000)
    assert rig.run("--stop-after", "detect", "--downloads", "downloads").returncode == 0
    assert "6.9 GB needed" in rig.steps()["space"]
    assert not list(downloads.glob("amd-check-unfinished.*"))


def test_the_space_needed_follows_the_listed_sizes_and_the_steps_asked_for(rig):
    amd_with_rocm(rig)
    program(rig.bin, "curl", LISTING_CURL)
    files = [{"rfilename": f"tiny-{quant}.gguf", "lfs": {"sha256": "1" * 64, "size": size}}
             for quant, size in (("Q8_0", 20_000_000_000), ("F16", 250_000_000))]
    (rig.root / "listing.json").write_text(json.dumps({"siblings": files}))
    rig.run("--stop-after", "detect", "--no-rocm-wheels")
    assert "23.4 GB needed" in rig.steps()["space"]
    rig.run("--stop-after", "download", "--no-rocm-wheels")
    assert "1.7 GB needed" in rig.steps()["space"]


def test_unreadable_free_space_is_said_and_does_not_stop_the_check(rig):
    amd_with_rocm(rig)
    program(rig.bin, "df", "#!/bin/bash\nexit 1\n")
    assert rig.run("--stop-after", "detect").returncode == 0
    assert "is not readable, so it was not checked" in rig.steps()["space"]


def test_a_disk_too_full_for_the_package_folder_is_not_called_a_missing_program(rig):
    amd_with_rocm(rig)
    assert rig.run(FAKE_NO_VENV="1", FAKE_FREE_KB="10").returncode == EXIT_FAILED
    assert rig.steps()["space"].startswith("FAIL not enough disk space: 0.0 GB free") and "tools" not in rig.steps()


def test_a_disk_that_fills_up_during_the_runtime_download_is_named_and_not_tried_again(rig):
    amd_with_rocm(rig)
    program(rig.bin, "curl", DROPPING_CURL.replace("exit 18", "exit 23"))
    finished = rig.run("--downloads", "downloads", FAKE_DROPS="9")
    assert finished.returncode == EXIT_FAILED and len(rig.curl_calls()) == 1
    assert rig.steps()["download"].endswith(f"{ROCM_KIND}.zip: no space left on the disk of {rig.root}/downloads")


@pytest.mark.parametrize("said", ["ERROR: Could not install packages due to an OSError: [Errno 28] No space left on device",
                                  "ERROR: [Errno 28] Auf dem Geraet ist kein Speicherplatz mehr verfuegbar"])
def test_a_disk_that_fills_up_during_amd_s_packages_is_named_and_not_tried_again(rig, said):
    amd_with_rocm(rig)
    finished = rig.run(FAKE_LDD_MISSING="1", FAKE_PIP_FAILS="1", FAKE_PIP_SAYS=said)
    assert finished.returncode == EXIT_FAILED and len(rig.pip_calls()) == 1
    assert "did not install: no space left on the disk of" in rig.steps()["libraries"] and said in finished.stdout


def test_a_disk_that_fills_up_during_unpacking_is_named(rig):
    amd_with_rocm(rig)
    failing = "[ \"${2:-}\" != unpack ] || { echo 'OSError: [Errno 28] No space left on device' >&2; exit 1; }\n"
    program(rig.bin, "python3", FAKE_PYTHON.replace("#!/bin/bash\n", f"#!/bin/bash\n{failing}"))
    assert rig.run().returncode == EXIT_FAILED
    assert "could not unpack" in rig.steps()["download"] and "no space left on the disk of" in rig.steps()["download"]


@pytest.mark.parametrize("answer", ["exit 6", "exec sleep 45"], ids=["no name lookup", "hanging"])
def test_no_network_is_named_within_fifteen_seconds(rig, answer):
    amd_with_rocm(rig)
    program(rig.bin, "curl", f"#!/bin/bash\ndate +%s >> \"$FAKE_ROOT/curl-calls\"\n{answer}\n")
    finished = rig.run()
    assert finished.returncode == EXIT_FAILED and rig.steps()["network"].startswith("FAIL no network: "), finished.stdout
    assert time.time() - int(rig.curl_calls()[0]) < 15 and len(rig.curl_calls()) == 2


def test_a_single_missed_answer_is_not_called_no_network(rig):
    amd_with_rocm(rig)
    program(rig.bin, "curl", FAKE_CURL.replace('case "$1" in', '[ "$(wc -l < "$FAKE_ROOT/curl-calls")" -gt 1 ] || exit 6\ncase "$1" in'))
    assert rig.run("--stop-after", "download").returncode == 0 and "network" not in rig.steps()


def test_a_network_lost_during_the_download_is_named(rig):
    amd_with_rocm(rig)
    program(rig.bin, "curl", DROPPING_CURL.replace("exit 18", "exit 7"))
    rig.run(FAKE_DROPS="9")
    assert rig.steps()["download"].endswith(".zip: no network, or a connection that stalled")


def test_the_json_report_is_replaced_whole(tmp_path):
    report, out = tmp_path / "report.txt", tmp_path / "report.json"
    report.write_text("ArtyEngine AMD check, today\nresult: PASS\n")
    out.write_text("the whole old report")
    with open(out) as old:
        assert STEPS.main(["json-report", str(report), str(out)]) == 0
        assert old.read() == "the whole old report"
    assert json.loads(out.read_text())["result"] == "PASS"


def test_a_json_report_that_cannot_be_written_does_not_end_a_check_nobody_listens_to(rig):
    amd_with_rocm(rig)
    check = rig.start("--stop-after", "download", "--json", str(rig.root / "missing" / "report.json"))
    check.stdout.close()
    assert check.wait(timeout=SCRIPT_TIMEOUT_SECONDS) == 0
    assert rig.steps()["devices"].startswith("PASS") and rig.steps()["cleanup"].startswith("PASS")


def test_a_json_report_that_cannot_be_written_is_said(rig):
    rig.lspci(INTEL_PCI)
    assert "the JSON report could not be written" in rig.run("--json", str(rig.root / "missing" / "report.json")).stdout


def test_the_progress_lines_end_when_the_check_is_gone(tmp_path, monkeypatch):
    parents, lines_expected = iter([10, 10, 1]), iter(["one line"])
    monkeypatch.setattr(STEPS, "PROGRESS_SECONDS", 0)
    monkeypatch.setattr(STEPS.os, "getppid", lambda: next(parents))
    monkeypatch.setattr(STEPS, "tell", lambda line: next(lines_expected))
    assert STEPS.show_progress("runtime", tmp_path) == "runtime: the check is gone"
    assert list(lines_expected) == []


def test_progress_lines_go_on_without_a_terminal_to_print_to(monkeypatch):
    read_end, write_end = os.pipe()
    os.close(read_end)
    with monkeypatch.context() as patched, open(write_end, "w", buffering=1) as closed:
        patched.setattr(sys, "stderr", closed)
        STEPS.tell("still here")
        os.dup2(os.open(os.devnull, os.O_WRONLY), write_end)


def processes_naming(text: str) -> list[str]:
    return subprocess.run(["pgrep", "-af", text], capture_output=True, text=True).stdout.splitlines()


def test_ending_the_check_during_a_download_also_ends_its_progress_lines(rig):
    amd_with_rocm(rig)
    check = rig.start(FAKE_CURL_SLOW="2", AMD_CHECK_PROGRESS_SECONDS="20")
    wait_until(lambda: processes_naming(f"progress model runtime {rig.root}"))
    check.terminate()
    check.wait(timeout=SCRIPT_TIMEOUT_SECONDS)
    assert processes_naming(f"progress model runtime {rig.root}") == []
    check.stdout.close()


@pytest.mark.parametrize("folder", ["rocm-libs/bin", "runtime"])
def test_programs_left_behind_by_the_packages_and_the_runtime_are_ended(rig, folder):
    amd_through_wsl(rig)
    left = f'(exec -a "${{0%/rocm-libs/*}}/{folder}/left-behind" sleep 30) >/dev/null 2>&1 &\n'
    program(rig.root, "fake-pip", FAKE_PIP.replace("#!/bin/bash\n", f"#!/bin/bash\n{left}"))
    finished = rig.run("--stop-after", "start")
    assert finished.returncode == 0 and len(rig.pip_calls()) == 1, finished.stdout
    wait_until(lambda: not processes_naming(f"{rig.root}.*/left-behind"), seconds=3)


def test_a_release_listing_that_hangs_is_given_up_without_a_time_limit(rig):
    amd_with_rocm(rig)
    program(rig.bin, "curl", FAKE_CURL.replace("  *api.github.com*) ", '  *api.github.com*) [ -z "$out" ] || { sleep 30; touch "$FAKE_ROOT/hung-to-its-end"; }; '))
    finished = rig.run("--stop-after", "download", script=rig.kit_with(LISTING_SECONDS="1"))
    assert finished.returncode == 0 and any("api.github.com" in call for call in rig.curl_calls()), finished.stdout
    assert not (rig.root / "hung-to-its-end").exists()
    assert "listing could not be read as a second check" in rig.steps()["download"]


def test_a_size_listing_that_hangs_is_given_up(tmp_path, monkeypatch):
    program(tmp_path, "curl", "#!/bin/bash\nexec sleep 20\n")
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setattr(STEPS, "LISTING_SECONDS", 0)
    started = time.monotonic()
    assert STEPS.listing("https://github.com/") is None and time.monotonic() - started < 10


def test_a_runtime_the_release_listing_disagrees_with_is_thrown_away(rig):
    amd_with_rocm(rig)
    rig.release_listing("0" * 64)
    assert rig.run("--downloads", "downloads").returncode == EXIT_FAILED
    assert "but the release lists" in rig.steps()["download"] and not (rig.root / "downloads" / f"{ROCM_KIND}.zip").exists()


def test_a_hanging_version_question_is_given_the_short_limit(rig):
    rig.lspci(INTEL_PCI)
    program(rig.bin, "amd-smi", '#!/bin/bash\ntouch "$FAKE_ROOT/asked"\nsleep 20\ntouch "$FAKE_ROOT/hung-to-its-end"\n')
    rig.run(script=rig.kit_with(VERSION_SECONDS="1", TOOL_SECONDS="25"))
    assert "amd-smi: not installed" in rig.report.read_text()
    assert (rig.root / "asked").exists() and not (rig.root / "hung-to-its-end").exists()
