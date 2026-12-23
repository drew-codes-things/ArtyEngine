import struct
from pathlib import Path

from arty_engine import backend, gpu, hardware
from arty_engine.backend import Machine, resolve_backend
from arty_engine.config import Config
from arty_engine.gpu import GpuMemory
from arty_engine.runner import RunnerPool
from arty_engine.server import Engine
from arty_engine.store import ModelStore

VULKAN_RUNTIMES = {"vulkan": {"runner_binary": "/opt/vulkan-build/server"}}
CUDA_12_SERVER = "/opt/runtime-b12110-linux-cuda-12.8-x64/server"
CUDA_13_SERVER = "/opt/runtime-b12110-linux-cuda-13.4-x64/server"
DISCRETE_METRICS, INTEGRATED_METRICS = 1, 2


def nvidia_node(root: Path) -> None:
    (root / "dev").mkdir(parents=True, exist_ok=True)
    (root / "dev" / "nvidia0").write_text("")


def render_node(root: Path, name: str, driver: str, address: str, metrics_revision: int | None = None) -> None:
    (root / "dev" / "dri").mkdir(parents=True, exist_ok=True)
    (root / "dev" / "dri" / name).write_text("")
    device = root / "sys" / "class" / "drm" / name / "device"
    device.mkdir(parents=True)
    (device / "uevent").write_text(f"DRIVER={driver}\nPCI_SLOT_NAME={address}\n")
    if metrics_revision is not None:
        (device / "gpu_metrics").write_bytes(struct.pack("<HBB", 120, metrics_revision, 1) + bytes(116))


def read_driver_from_uevent(device: Path) -> str:
    return hardware.device_properties(device).get("DRIVER", "")


def engine_on(tmp_path, monkeypatch, root: Path, cards=(), names=(), capabilities=(), ram=(16000, 12000), **settings) -> Engine:
    root.mkdir(exist_ok=True)
    total_mb, available_mb = ram
    monkeypatch.setattr(backend, "driver_name", read_driver_from_uevent)
    monkeypatch.setattr(backend, "nvidia_compute_capabilities", lambda: list(capabilities))
    monkeypatch.setattr(gpu, "nvidia_compute_capabilities", lambda: list(capabilities))
    monkeypatch.setattr(gpu, "nvidia_names", lambda: list(names))
    monkeypatch.setattr(gpu, "host_memory_total_mb", lambda: total_mb)
    monkeypatch.setattr(hardware, "Machine", lambda: Machine(root=root))
    for variable in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        monkeypatch.delenv(variable, raising=False)
    config = Config(**{"store": str(tmp_path / "own"), "state_dir": str(tmp_path / "state"), **settings})
    store = ModelStore(config.roots)
    listed = [GpuMemory(total_mb=total, used_mb=total - free) for total, free in cards]
    pool = RunnerPool(config, store, backend=resolve_backend(config, Machine(root=root)), memories=lambda: listed,
                      memory=lambda: listed[0] if listed else None, ram=lambda: available_mb)
    return Engine(config, pool=pool, store=store)


def small_laptop(tmp_path, monkeypatch, **settings) -> Engine:
    root = tmp_path / "laptop"
    nvidia_node(root)
    return engine_on(tmp_path, monkeypatch, root, cards=[(4096, 3900)], names=["Laptop Card"], capabilities=[(8, 6)],
                     ram=(8000, 5000), **{"runner_binary": CUDA_12_SERVER, **settings})


def integrated_amd(tmp_path, monkeypatch, **settings) -> Engine:
    root = tmp_path / "integrated"
    render_node(root, "renderD128", "amdgpu", "0000:04:00.0", INTEGRATED_METRICS)
    return engine_on(tmp_path, monkeypatch, root, cards=[(512, 400)], **{"runtimes": VULKAN_RUNTIMES, **settings})


def old_nvidia(tmp_path, monkeypatch, **settings) -> Engine:
    root = tmp_path / "old"
    nvidia_node(root)
    return engine_on(tmp_path, monkeypatch, root, cards=[(4096, 4000)], names=["Old Card"], capabilities=[(5, 2)],
                     **{"runner_binary": CUDA_13_SERVER, "runtimes": VULKAN_RUNTIMES, "vulkan_for_old_cards": True, **settings})


def big_desktop(tmp_path, monkeypatch, **settings) -> Engine:
    root = tmp_path / "desktop"
    nvidia_node(root)
    render_node(root, "renderD128", "i915", "0000:00:02.0")
    render_node(root, "renderD129", "nvidia", "0000:01:00.0")
    return engine_on(tmp_path, monkeypatch, root, cards=[(24576, 24000)], names=["Big Card"], capabilities=[(12, 0)],
                     ram=(64000, 60000), **{"runner_binary": CUDA_13_SERVER, "vram_budget_mb": 24000, **settings})
