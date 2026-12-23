import threading
from http.server import ThreadingHTTPServer

import pytest

from arty_engine import gpu, hardware
from arty_engine.backend import Machine
from arty_engine.server import make_handler
from engine_harness import http_json
from fake_machines import (DISCRETE_METRICS, INTEGRATED_METRICS, big_desktop, engine_on, integrated_amd, old_nvidia, render_node,
                           small_laptop)


@pytest.fixture
def status_of():
    servers = []

    def ask(engine):
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
        servers.append((server, engine))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return http_json(f"http://127.0.0.1:{server.server_address[1]}/api/status")

    yield ask
    for server, engine in servers:
        server.shutdown()
        server.server_close()
        engine.pool.shutdown()


def test_a_4_gb_laptop_is_described_in_the_status(tmp_path, monkeypatch, status_of):
    status = status_of(small_laptop(tmp_path, monkeypatch))
    assert status["hardware"] == {
        "ram": {"total_mb": 8000, "available_mb": 5000}, "vram": {"total_mb": 4096, "free_mb": 3900},
        "device": {"name": "Laptop Card", "vendor": "NVIDIA", "kind": "discrete"}, "device_kind": "discrete",
        "devices": [{"name": "Laptop Card", "vendor": "NVIDIA", "kind": "discrete"}], "backend": "cuda",
        "backend_reason": "auto: /dev/nvidia0 found", "advice": "models run on the graphics card with cuda"}
    assert status["gpu_backend"] == "cuda" and status["card"]["free_mb"] == 3900


def test_an_integrated_amd_chip_runs_on_vulkan_and_says_it_shares_memory(tmp_path, monkeypatch, status_of):
    shown = status_of(integrated_amd(tmp_path, monkeypatch))["hardware"]
    assert (shown["backend"], shown["device_kind"]) == ("vulkan", "integrated")
    assert "renderD128" in shown["backend_reason"] and shown["vram"] == {"total_mb": 512, "free_mb": 400}
    assert shown["advice"] == "models run on the integrated graphics with vulkan, which share the computer's memory"


def test_an_integrated_chip_without_a_vulkan_runtime_is_told_what_to_do(tmp_path, monkeypatch, status_of):
    shown = status_of(integrated_amd(tmp_path, monkeypatch, runtimes={}))["hardware"]
    assert (shown["backend"], shown["device_kind"], shown["device"]) == ("cpu", "none", None)
    assert "runtimes.vulkan" in shown["advice"] and "AMD graphics (renderD128) is fitted but not used" in shown["advice"]


def test_an_old_nvidia_card_runs_on_vulkan(tmp_path, monkeypatch, status_of):
    shown = status_of(old_nvidia(tmp_path, monkeypatch))["hardware"]
    assert (shown["backend"], shown["device_kind"], shown["device"]["name"]) == ("vulkan", "discrete", "Old Card")
    assert "5.2" in shown["backend_reason"] and shown["advice"] == "models run on this older NVIDIA card with vulkan"


def test_an_old_nvidia_card_left_on_cuda_is_told_about_vulkan(tmp_path, monkeypatch, status_of):
    shown = status_of(old_nvidia(tmp_path, monkeypatch, vulkan_for_old_cards=False))["hardware"]
    assert shown["backend"] == "cuda"
    assert "older than the 7.5" in shown["advice"] and "vulkan_for_old_cards" in shown["advice"]


def test_a_big_desktop_uses_its_card_and_lists_the_integrated_one(tmp_path, monkeypatch, status_of):
    shown = status_of(big_desktop(tmp_path, monkeypatch))["hardware"]
    assert (shown["backend"], shown["device"]["name"], shown["device_kind"]) == ("cuda", "Big Card", "discrete")
    assert [(device["vendor"], device["kind"]) for device in shown["devices"]] == [("NVIDIA", "discrete"), ("Intel", "integrated")]


def test_a_machine_without_a_card_or_a_readable_memory_still_answers(tmp_path, monkeypatch, status_of):
    shown = status_of(engine_on(tmp_path, monkeypatch, tmp_path / "bare", ram=(None, None)))["hardware"]
    assert shown["ram"] == {"total_mb": None, "available_mb": None} and shown["vram"] is None and shown["devices"] == []
    assert shown["backend"] == "cpu" and shown["advice"] == "models run on the processor"


def test_the_fitted_devices_are_read_once(tmp_path, monkeypatch, status_of):
    engine = small_laptop(tmp_path, monkeypatch)
    reads = []
    monkeypatch.setattr(gpu, "nvidia_names", lambda: reads.append(1) or ["Laptop Card"])
    status_of(engine)
    status_of(engine)
    assert reads == [1]


@pytest.mark.parametrize("driver, address, revision, vendor, kind", [
    ("amdgpu", "0000:04:00.0", INTEGRATED_METRICS, "AMD", "integrated"),
    ("amdgpu", "0000:03:00.0", DISCRETE_METRICS, "AMD", "discrete"),
    ("amdgpu", "0000:03:00.0", None, "AMD", "unknown"),
    ("i915", "0000:00:02.0", None, "Intel", "integrated"),
    ("xe", "0000:03:00.0", None, "Intel", "discrete"),
    ("nouveau", "0000:01:00.0", None, "NVIDIA", "discrete"),
    ("virtio-pci", "", None, "", "unknown"),
])
def test_the_kind_of_a_render_device(tmp_path, driver, address, revision, vendor, kind):
    render_node(tmp_path, "renderD128", driver, address, revision)
    device, = hardware.render_devices(Machine(root=tmp_path))
    assert (device.vendor, device.kind) == (vendor, kind)


def test_a_cut_off_metrics_file_leaves_the_kind_unknown(tmp_path):
    render_node(tmp_path, "renderD128", "amdgpu", "0000:04:00.0", INTEGRATED_METRICS)
    (tmp_path / "sys" / "class" / "drm" / "renderD128" / "device" / "gpu_metrics").write_bytes(b"\x01")
    assert hardware.render_devices(Machine(root=tmp_path))[0].kind == "unknown"


def test_a_discrete_card_is_the_one_in_use_beside_an_integrated_one(tmp_path, monkeypatch):
    root = tmp_path / "both"
    render_node(root, "renderD128", "amdgpu", "0000:04:00.0", INTEGRATED_METRICS)
    render_node(root, "renderD129", "amdgpu", "0000:03:00.0", DISCRETE_METRICS)
    engine = engine_on(tmp_path, monkeypatch, root, runtimes={"vulkan": {"runner_binary": "/opt/vulkan-build/server"}})
    assert engine.hardware.in_use.name == "AMD graphics (renderD129)"


def test_the_total_memory_is_read_from_meminfo(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       16384000 kB\nMemAvailable:    8192000 kB\n")
    assert gpu.host_memory_total_mb(meminfo) == 16000
    assert gpu.host_memory_available_mb(meminfo, tmp_path / "none", tmp_path / "none") == 8000
    assert gpu.host_memory_total_mb(tmp_path / "missing") is None


@pytest.mark.parametrize("gpu_backend, says_auto", [("cuda", True), ("auto", False)])
def test_the_advice_for_an_old_card_names_every_setting_that_is_missing(tmp_path, monkeypatch, gpu_backend, says_auto):
    advice = old_nvidia(tmp_path, monkeypatch, gpu_backend=gpu_backend, vulkan_for_old_cards=False).hardware.advice
    assert "set vulkan_for_old_cards to true" in advice and ('gpu_backend to "auto"' in advice) == says_auto


def test_a_processor_chosen_in_the_config_is_not_told_to_use_the_card(tmp_path, monkeypatch):
    engine = integrated_amd(tmp_path, monkeypatch, gpu_backend="cpu")
    assert engine.hardware.devices and engine.hardware.advice == "models run on the processor"
