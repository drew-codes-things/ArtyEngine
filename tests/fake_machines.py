import json
import struct
from pathlib import Path

from arty_engine import backend, gpu, hardware, wsl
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
ROCM_RUNTIMES = {"rocm": {"runner_binary": "/opt/rocm-build/server", "library_path": ["/opt/rocm-libs/lib"]}}
WSL_LIBRARIES = "/usr/lib/wsl/lib:/opt/rocm-host/lib"
BIG_CARD = {"target": "gfx1100", "name": "AMD Radeon RX 7900 XTX", "memory_kb": 25149440}
INTEGRATED_CARD = {"target": "gfx1036", "name": "AMD Radeon(TM) Graphics", "memory_kb": 33554432, "properties": "APU"}
ROCMINFO_HEAD = """WSL environment detected.
=====================
HSA System Attributes
=====================
Runtime Version:         1.18
==========
HSA Agents
==========
*******
Agent 1
*******
  Name:                    AMD Ryzen 9 7950X 16-Core Processor
  Uuid:                    CPU-XX
  Marketing Name:          AMD Ryzen 9 7950X 16-Core Processor
  Vendor Name:             CPU
  Device Type:             CPU
  Pool Info:
    Pool 1
      Segment:                 GLOBAL; FLAGS: KERNARG, FINE GRAINED
      Size:                    65536000(0x3e80000) KB
"""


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


def rocminfo_listing(*cards: dict) -> str:
    listing = ROCMINFO_HEAD
    for number, card in enumerate(cards, 2):
        listing += f"""*******
Agent {number}
*******
  Name:                    {card['target']}
  Uuid:                    {card.get('uuid', 'GPU-XX')}
  Marketing Name:          {card['name']}
  Vendor Name:             AMD
  Device Type:             GPU
  Memory Properties:       {card.get('properties', '')}
  Pool Info:
    Pool 1
      Segment:                 GLOBAL; FLAGS: COARSE GRAINED
      Size:                    {card['memory_kb']}(0x0) KB
    Pool 2
      Segment:                 GROUP
      Size:                    64(0x40) KB
  ISA Info:
    ISA 1
      Name:                    amdgcn-amd-amdhsa--{card['target']}
    ISA 2
      Name:                    amdgcn-amd-amdhsa--gfx11-generic
"""
    return listing + "*** Done ***\n"


def amd_smi_usage(*cards: tuple[int, int]) -> str:
    return json.dumps([{"gpu": number, "mem_usage": {"total_vram": {"value": total, "unit": "MB"},
                                                     "used_vram": {"value": used, "unit": "MB"}}}
                       for number, (total, used) in enumerate(cards)])


def tool(folder: Path, name: str, body: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(f"#!/bin/bash\n{body}\n")
    (folder / name).chmod(0o755)


def printing(text: str) -> str:
    return f"cat <<'END'\n{text}\nEND"


def wsl_root(root: Path) -> Path:
    (root / "dev").mkdir(parents=True, exist_ok=True)
    (root / "dev" / "dxg").write_text("")
    return root


def on_wsl(tmp_path, monkeypatch, *cards: dict, smi: str = "", libraries: str = WSL_LIBRARIES) -> Path:
    root, tools = wsl_root(tmp_path / "wsl"), tmp_path / "wsl-tools"
    if cards:
        tool(tools, "rocminfo", printing(rocminfo_listing(*cards)))
    tool(tools, "amd-smi", printing(smi) if smi else "exit 1")
    tool(tools, "rocm-smi", "exit 0")
    monkeypatch.setenv("PATH", f"{tools}:/usr/bin:/bin")
    monkeypatch.setenv("LD_LIBRARY_PATH", libraries)
    monkeypatch.setenv("HSA_ENABLE_DXG_DETECTION", "1")
    for variable in wsl.CARD_CHOICE_VARIABLES:
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(wsl, "ROOT", root)
    wsl.fitted_cards.cache_clear()
    return root
