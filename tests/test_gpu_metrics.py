import subprocess

import pytest

from arty_engine import gpu
from arty_engine.backend import Backend
from arty_engine.config import Config
from arty_engine.gpu import CardMetrics
from arty_engine.runner import RunnerPool
from arty_engine.store import ModelStore
from engine_harness import RunningEngine, error_of, http_json

GIB = 1024 * gpu.MIB
TWO_CARDS = "Test Card A, 12288, 700, 35, 61, 180.52\nTest Card B, 8192, 0, [N/A], 40, [Not Supported]\n"


def answer_smi(monkeypatch, text):
    commands = []

    def run(command, **settings):
        commands.append(command)
        if text is None or command[0] != "nvidia-smi":
            raise FileNotFoundError(command[0])
        return subprocess.CompletedProcess(command, 0, stdout=text, stderr="")
    monkeypatch.setattr(gpu.subprocess, "run", run)
    return commands


def amd_card(drm, name, sensors: dict, **files):
    device = drm / name / "device"
    (device / "hwmon" / "hwmon3").mkdir(parents=True)
    for file, value in files.items():
        (device / file).write_text(f"{value}\n")
    for sensor, value in sensors.items():
        (device / "hwmon" / "hwmon3" / sensor).write_text(f"{value}\n")


@pytest.fixture
def drm(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "DRM_FOLDER", tmp_path / "drm")
    monkeypatch.setattr(gpu, "driver_name", lambda device: gpu.AMD_DRIVER)
    return tmp_path / "drm"


def test_every_nvidia_card_is_read_and_what_it_does_not_give_is_empty(monkeypatch):
    answer_smi(monkeypatch, TWO_CARDS)
    assert gpu.card_metrics("cuda") == [CardMetrics("Test Card A", 12288, 700, 35, 61, 180.52, "nvidia-smi"),
                                        CardMetrics("Test Card B", 8192, 0, None, 40, None, "nvidia-smi")]


@pytest.mark.parametrize("text", [None, "", "a line of something else\n"])
def test_an_nvidia_tool_that_is_missing_or_says_something_else_gives_no_cards(monkeypatch, text):
    answer_smi(monkeypatch, text)
    assert gpu.card_metrics("cuda") == []


def test_an_amd_card_is_read_from_the_driver_s_files(monkeypatch, drm):
    answer_smi(monkeypatch, None)
    amd_card(drm, "card1", {"temp1_input": 54000, "power1_average": 95_000_000}, mem_info_vram_total=8 * GIB,
             mem_info_vram_used=GIB, gpu_busy_percent=12)
    amd_card(drm, "card2", {"power1_input": 20_500_000})
    assert gpu.card_metrics("rocm") == [CardMetrics("card1", 8192, 1024, 12, 54, 95.0, "sysfs card1"),
                                        CardMetrics("card2", power_watts=20.5, source="sysfs card2")]


def test_an_amd_card_without_driver_files_still_shows_its_memory(monkeypatch, drm):
    monkeypatch.setattr(gpu, "amd_cards_memory", lambda: [gpu.GpuMemory(16368, 1024, "amd-smi")])
    assert gpu.card_metrics("vulkan") == [CardMetrics("card0", 16368, 1024, source="amd-smi")]


def test_the_cpu_backend_reads_no_card(monkeypatch):
    commands = answer_smi(monkeypatch, TWO_CARDS)
    assert gpu.card_metrics("cpu") == [] and commands == []


def test_an_nvidia_card_run_on_another_backend_is_still_read_as_one(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "card_metrics", lambda backend: [backend])
    config = Config(store=str(tmp_path / "own"), state_dir=str(tmp_path / "state"), runner_binary="/opt/runtime/server")
    backend = Backend("vulkan", "an old card", "/opt/runtime/server", (), memory_source="cuda")
    assert RunnerPool(config, ModelStore(config.roots), backend=backend).card_metrics() == ["cuda"]


@pytest.fixture
def running(tmp_path):
    engine = RunningEngine(tmp_path, {})
    engine.reads = []

    def cards():
        engine.reads.append(True)
        return [CardMetrics("Test Card A", 12288, 700, 35, 61, 180.5, "nvidia-smi"), CardMetrics("Test Card B")]
    engine.engine.pool.card_metrics = cards
    yield engine
    engine.close()


def test_the_status_shows_the_cards_when_asked(running):
    first, second = http_json(f"{running.url}/api/status?gpu=true")["gpus"]
    assert first == {"index": 0, "name": "Test Card A", "total_mb": 12288, "used_mb": 700, "free_mb": 11588,
                     "utilization_percent": 35, "temperature_c": 61, "power_watts": 180.5, "source": "nvidia-smi"}
    assert second["index"] == 1 and second["free_mb"] is None and second["temperature_c"] is None


@pytest.mark.parametrize("query", ["", "?gpu=false", "?gpu=0"])
def test_the_status_is_as_before_and_asks_no_card_otherwise(running, query):
    assert "gpus" not in http_json(f"{running.url}/api/status{query}") and running.reads == []


def test_another_value_for_the_switch_is_refused(running):
    status, body = error_of(lambda: http_json(f"{running.url}/api/status?gpu=maybe"))
    assert status == 400 and "gpu must be true or false" in body["error"]
