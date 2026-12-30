import json
import subprocess

import pytest

from arty_engine import gpu
from arty_engine.gpu import GpuMemory

NVIDIA_QUERY = ["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"]
GIB = 1024 * gpu.MIB


class FakeTools:
    def __init__(self, outputs: dict):
        self.outputs = outputs
        self.calls = []

    def __call__(self, command, **settings):
        self.calls.append((command, settings))
        answer = self.outputs.get(command[0], FileNotFoundError(command[0]))
        if isinstance(answer, BaseException):
            raise answer
        return subprocess.CompletedProcess(command, 0, stdout=answer, stderr="")


@pytest.fixture
def tools(monkeypatch):
    def install(outputs: dict) -> FakeTools:
        fake = FakeTools(outputs)
        monkeypatch.setattr(gpu.subprocess, "run", fake)
        return fake
    return install


def amd_card(drm, name, total_bytes, used_bytes, driver="amdgpu"):
    driver_folder = drm.parent / "drivers" / driver
    driver_folder.mkdir(parents=True, exist_ok=True)
    device = drm / name / "device"
    device.mkdir(parents=True)
    (device / "driver").symlink_to(driver_folder)
    (device / "mem_info_vram_total").write_text(f"{total_bytes}\n")
    (device / "mem_info_vram_used").write_text(f"{used_bytes}\n")


def test_the_nvidia_reading_runs_the_same_query_as_before(tools):
    fake = tools({"nvidia-smi": "12288, 700\n"})
    assert gpu.card_memory() == GpuMemory(total_mb=12288, used_mb=700, source="nvidia-smi")
    assert gpu.card_memory("cuda").free_mb == 11588
    command, settings = fake.calls[0]
    assert command == NVIDIA_QUERY
    assert settings["timeout"] == gpu.SMI_TIMEOUT_SECONDS == 10 and settings["check"] is True


def test_a_process_is_measured_on_each_card_it_uses(tools):
    tools({"nvidia-smi": "41, 700, GPU-a\n41, 300, GPU-b\n42, [N/A], GPU-b\n43, 5\n"})
    assert gpu.memory_by_process_and_card("cuda") == {41: {"GPU-a": 700, "GPU-b": 300}}
    assert gpu.memory_by_process_and_card("rocm") == {}


@pytest.mark.parametrize("unreadable", ["[N/A]", "", "[Not Supported]"])
def test_a_process_row_without_a_card_id_is_not_counted_as_a_card(tools, unreadable):
    tools({"nvidia-smi": f"41, 700, {unreadable}\n42, 500, GPU-b\n42, 100, {unreadable}\n"})
    assert gpu.memory_by_process_and_card("cuda") == {42: {"GPU-b": 500}}


def test_the_measured_card_is_the_one_card_memory_reads():
    small, large = gpu.Card("GPU-a", "Small", GpuMemory(8, 0)), gpu.Card("GPU-b", "Large", GpuMemory(16, 0))
    cards = [small, gpu.Card("GPU-c", "Unreadable", None), large]
    assert gpu.measured_card(cards, "cuda") is small and gpu.measured_card(cards, "rocm") is large
    assert gpu.measured_card([], "cuda") is None and gpu.measured_card([], "rocm") is None


def test_no_nvidia_tool_reads_as_unknown(tools):
    tools({})
    assert gpu.card_memory("cuda") is None and gpu.memory_by_process("cuda") == {}


def test_amd_smi_json_gives_the_card_memory(tools):
    usage = {"total_vram": {"value": 16368, "unit": "MB"}, "used_vram": {"value": 1024, "unit": "MB"}}
    tools({"amd-smi": json.dumps([{"gpu": 0, "mem_usage": usage}])})
    assert gpu.card_memory("rocm") == GpuMemory(total_mb=16368, used_mb=1024, source="amd-smi")


def test_amd_smi_wrapped_output_picks_the_card_with_the_most_memory(tools):
    small = {"total_vram": {"value": 512, "unit": "MB"}, "used_vram": {"value": 100, "unit": "MB"}}
    large = {"total_vram": {"value": 8192, "unit": "MB"}, "used_vram": {"value": 300, "unit": "MB"}}
    tools({"amd-smi": json.dumps({"gpu_data": [{"gpu": 0, "mem_usage": small}, {"gpu": 1, "mem_usage": large}]})})
    assert gpu.card_memory("vulkan") == GpuMemory(total_mb=8192, used_mb=300, source="amd-smi")


def test_rocm_smi_is_read_when_amd_smi_is_missing(tools):
    cards = {"card0": {"VRAM Total Memory (B)": str(16 * GIB), "VRAM Total Used Memory (B)": str(2 * GIB)}}
    fake = tools({"rocm-smi": json.dumps(cards)})
    assert gpu.card_memory("rocm") == GpuMemory(total_mb=16384, used_mb=2048, source="rocm-smi")
    assert [command for command, _ in fake.calls] == [gpu.AMD_SMI_MEMORY, gpu.ROCM_SMI_MEMORY]
    assert all(settings["timeout"] == gpu.SMI_TIMEOUT_SECONDS for _, settings in fake.calls)


def test_sysfs_is_read_when_neither_tool_answers(tools, tmp_path, monkeypatch):
    drm = tmp_path / "class" / "drm"
    amd_card(drm, "card1", 8 * GIB, GIB)
    amd_card(drm, "card0", 0, 0, driver="i915")
    monkeypatch.setattr(gpu, "DRM_FOLDER", drm)
    tools({"amd-smi": subprocess.TimeoutExpired("amd-smi", 10), "rocm-smi": subprocess.CalledProcessError(2, "rocm-smi")})
    assert gpu.card_memory("rocm") == GpuMemory(total_mb=8192, used_mb=1024, source="sysfs card1")


def test_unreadable_tool_output_falls_through_to_sysfs(tools, tmp_path, monkeypatch):
    drm = tmp_path / "class" / "drm"
    amd_card(drm, "card0", 4 * GIB, 0)
    monkeypatch.setattr(gpu, "DRM_FOLDER", drm)
    tools({"amd-smi": "not json", "rocm-smi": json.dumps({"card0": {"VRAM Total Memory (B)": "N/A"}})})
    assert gpu.card_memory("vulkan") == GpuMemory(total_mb=4096, used_mb=0, source="sysfs card0")


def test_no_amd_card_reads_as_unknown(tools, tmp_path, monkeypatch):
    drm = tmp_path / "class" / "drm"
    amd_card(drm, "card0", GIB, 0, driver="i915")
    monkeypatch.setattr(gpu, "DRM_FOLDER", drm)
    tools({})
    assert gpu.card_memory("rocm") is None


def test_the_cpu_backend_and_amd_processes_ask_no_tool(tools):
    fake = tools({"nvidia-smi": "1, 1\n"})
    assert gpu.card_memory("cpu") is None
    assert gpu.memory_by_process("rocm") == {} and gpu.memory_by_process("vulkan") == {}
    assert fake.calls == []


def test_any_card_memory_tries_nvidia_then_amd(tools):
    usage = {"total_vram": "2048 MB", "used_vram": "48 MB"}
    tools({"amd-smi": json.dumps([{"mem_usage": usage}])})
    assert gpu.any_card_memory() == GpuMemory(total_mb=2048, used_mb=48, source="amd-smi")


def test_the_nvidia_listing_gives_each_card_its_id_name_and_memory(tools):
    fake = tools({"nvidia-smi": "GPU-aa11-22, 24576, 1000, Test Card 24\nGPU-bb33-44, 12288, 300, Test Card, 12\n"})
    assert gpu.listed_cards("cuda") == [gpu.Card("GPU-aa11-22", "Test Card 24", GpuMemory(24576, 1000, "nvidia-smi")),
                                        gpu.Card("GPU-bb33-44", "Test Card, 12", GpuMemory(12288, 300, "nvidia-smi"))]
    assert len(fake.calls) == 1


def test_a_card_whose_memory_or_id_cannot_be_read_is_still_listed(tools):
    tools({"nvidia-smi": "GPU-aa11, [N/A], [N/A], Shared Memory Card\n[N/A], 8192, 0, No Id Card\nbroken\n"})
    assert gpu.listed_cards("cuda") == [gpu.Card("GPU-aa11", "Shared Memory Card", None),
                                        gpu.Card("", "No Id Card", GpuMemory(8192, 0, "nvidia-smi"))]


def test_the_amd_listing_builds_ids_from_the_unique_id_in_sysfs(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "driver_name", lambda device: gpu.AMD_DRIVER)
    monkeypatch.setattr(gpu, "DRM_FOLDER", tmp_path)
    described = {"card0": {"unique_id": "AB12CD34EF56AB12", "product_name": "Test Radeon", "mem_info_vram_total": 16 * GIB,
                           "mem_info_vram_used": GIB},
                 "card1": {"unique_id": "0000000000000000", "device": "0x744c"}, "card2": {}}
    for card, files in described.items():
        (tmp_path / card / "device").mkdir(parents=True)
        for name, value in files.items():
            (tmp_path / card / "device" / name).write_text(f"{value}\n")
    listed = [gpu.Card("GPU-ab12cd34ef56ab12", "Test Radeon", GpuMemory(16384, 1024, "sysfs card0")),
              gpu.Card("", "AMD card 0x744c", None), gpu.Card("", "AMD card", None)]
    assert gpu.listed_cards("rocm") == gpu.listed_cards("vulkan") == listed


def test_a_machine_without_a_readable_card_lists_none(tools):
    fake = tools({})
    assert gpu.listed_cards("cuda") == []
    calls = len(fake.calls)
    assert gpu.listed_cards("cpu") == [] and len(fake.calls) == calls


def test_the_nvidia_links_are_read_by_card_id_and_an_unreadable_one_is_left_out(tools):
    fake = tools({"nvidia-smi": "GPU-aa, 4, 16\nGPU-bb, [N/A], 16\nGPU-cc, 4, [N/A]\nGPU-dd, 4, 0\n[N/A], 4, 16\nGPU-ee, 9, 16\n\n"})
    assert gpu.card_links("cuda") == {"GPU-aa": gpu.CardLink(4, 16)}
    assert fake.calls[0][0][1] == "--query-gpu=uuid,pcie.link.gen.max,pcie.link.width.current"
    tools({})
    assert gpu.card_links("cuda") == {} == gpu.card_links("cpu")


def test_a_link_width_no_link_can_have_is_left_out(tools):
    tools({"nvidia-smi": f"GPU-aa, 4, 16\nGPU-bb, 4, {'9' * 5000}\nGPU-cc, 4, 99\n"})
    assert gpu.card_links("cuda") == {"GPU-aa": gpu.CardLink(4, 16)}


def pci_step(folder, speed, width):
    folder.mkdir()
    (folder / "max_link_speed").write_text(f"{speed}\n")
    (folder / "current_link_width").write_text(f"{width}\n")
    return folder


@pytest.mark.parametrize("slot, expected", [(("8.0 GT/s PCIe", 4), gpu.CardLink(3, 4)), (("32.0 GT/s PCIe", 16), gpu.CardLink(4, 16)),
                                            (("Unknown", 16), None), (("8.0 GT/s PCIe", 0), None)])
def test_an_amd_link_is_the_slowest_step_from_the_card_to_the_computer(tmp_path, monkeypatch, slot, expected):
    monkeypatch.setattr(gpu, "driver_name", lambda device: gpu.AMD_DRIVER)
    monkeypatch.setattr(gpu, "DRM_FOLDER", tmp_path / "drm")
    device = pci_step(pci_step(tmp_path / "slot", *slot) / "card", "16.0 GT/s PCIe", 16)
    (device / "unique_id").write_text("ab12cd34ef56ab12\n")
    (tmp_path / "drm" / "card0").mkdir(parents=True)
    (tmp_path / "drm" / "card0" / "device").symlink_to(device)
    assert gpu.card_links("rocm") == ({"GPU-ab12cd34ef56ab12": expected} if expected else {})


def test_a_link_through_wsl_is_unknown(monkeypatch):
    monkeypatch.setattr(gpu, "reads_through_wsl", lambda backend: True)
    monkeypatch.setattr(gpu, "amd_card_links", lambda: pytest.fail("the links were read"))
    assert gpu.card_links("rocm") == {}


def module_folder(tmp_path, name: str, version: str | None):
    (tmp_path / name).mkdir()
    if version is not None:
        (tmp_path / name / "version").write_text(f"{version}\n")
    return tmp_path


@pytest.mark.parametrize("backend, module, version, found", [
    ("cuda", "nvidia", "590.10", "590.10"), ("cuda", "nvidia", None, ""), ("cuda", "amdgpu", "6.1", ""),
    ("rocm", "amdgpu", "6.1", "6.1"), ("vulkan", "amdgpu", "6.1", "6.1"), ("rocm", "amdgpu", None, "the kernel"),
    ("rocm", "nvidia", "590.10", ""), ("vulkan", "nvidia", "590.10", ""), ("cpu", "amdgpu", None, "")])
def test_the_driver_is_read_from_its_own_kernel_module(tmp_path, monkeypatch, backend, module, version, found):
    monkeypatch.setattr(gpu.platform, "release", lambda: "the kernel")
    assert gpu.loaded_driver(backend, module_folder(tmp_path, module, version)) == found


@pytest.mark.parametrize("rows, found", [("16303, 12.0, 590.10, New Card\n12282, 8.6, 590.10, Older Card\n", "590.10"), ("16303, 12.0\n", ""), (None, "")])
def test_the_nvidia_driver_is_read_from_its_own_column(monkeypatch, rows, found):
    monkeypatch.setattr(gpu, "_output", lambda command: rows)
    assert gpu.nvidia_driver() == found
