import ctypes
import os
import platform
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import gpu
from .backend import Machine
from .hardware import AMD, NVIDIA, render_devices
from .processor import LINUX, SYSTEMS, WINDOWS, read_processor

ARCHITECTURES = {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "arm64", "aarch64": "arm64"}
NVIDIA_DRIVER_VERSION = "sys/module/nvidia/version"
GLIBC = "glibc"


class WindowsMemory(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32), ("total", ctypes.c_uint64), ("others", ctypes.c_uint64 * 6)]


@dataclass(frozen=True)
class CardFacts:
    name: str
    vendor: str
    memory_mb: int | None = None
    compute: str = ""
    target: str = ""


@dataclass(frozen=True)
class MachineFacts:
    system: str = ""
    architecture: str = ""
    instructions: dict = field(default_factory=dict)
    cards: tuple | None = None
    driver: str = ""
    memory_mb: int | None = None
    memory_is_limited: bool = False
    disk_free_mb: int | None = None
    c_library: str = ""
    windows_version: str = ""
    read_at: float = 0.0

    @property
    def platform(self) -> str:
        return f"{self.system}-{self.architecture}"


def nvidia_cards(rows: list[list[str]]) -> tuple[CardFacts, ...]:
    return tuple(CardFacts(", ".join(name), NVIDIA, int(total) if total.isdigit() else None, compute)
                 for total, compute, _, *name in rows)


def amd_cards(machine: Machine) -> tuple[CardFacts, ...]:
    listed, targets = gpu.amd_listed_cards(machine.root / "sys/class/drm"), machine.gfx_targets()
    target = targets[0] if len(targets) == len(listed) and len(set(targets)) == 1 else ""
    return tuple(CardFacts(card.name, AMD, card.memory.total_mb if card.memory else None, target=target) for card in listed)


def read_cards(machine: Machine, system: str, rows: list[list[str]]) -> tuple | None:
    if system != LINUX:
        return nvidia_cards(rows) or None
    unread = (CardFacts("an NVIDIA card that could not be read", NVIDIA),) if machine.has_nvidia() and not rows else ()
    amd = amd_cards(machine)
    others = tuple(CardFacts(device.name, device.vendor) for device in render_devices(machine) if not amd or device.vendor != AMD)
    return nvidia_cards(rows) + unread + amd + others


def windows_memory_mb() -> int | None:
    memory = WindowsMemory(length=ctypes.sizeof(WindowsMemory))
    return memory.total // gpu.MIB if ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(memory)) else None


def usable_memory_mb() -> tuple[int | None, bool]:
    if SYSTEMS.get(sys.platform) == WINDOWS:
        return windows_memory_mb(), False
    total, limit = gpu.host_memory_total_mb(), gpu.cgroup_memory_limit_mb()
    if total is None or limit is None or limit >= total:
        return total, False
    return limit, True


def free_disk_mb(folder: Path) -> int | None:
    existing = next((path for path in (folder, *folder.parents) if path.is_dir()), None)
    try:
        return shutil.disk_usage(existing).free // gpu.MIB if existing else None
    except OSError:
        return None


def glibc_version() -> str:
    name, version = platform.libc_ver()
    return version if name == GLIBC else ""


def read_facts(folder: Path, machine: Machine | None = None) -> MachineFacts:
    machine = machine or Machine()
    system = SYSTEMS.get(sys.platform, "")
    rows = [row for row in gpu.nvidia_card_rows() if len(row) >= 4]
    memory_mb, memory_is_limited = usable_memory_mb()
    return MachineFacts(system=system, architecture=ARCHITECTURES.get(platform.machine().lower(), ""),
                        instructions=dict(read_processor().instruction_sets), cards=read_cards(machine, system, rows),
                        driver=rows[0][2] if rows else "", memory_mb=memory_mb, memory_is_limited=memory_is_limited,
                        disk_free_mb=free_disk_mb(folder), c_library=glibc_version() if system == LINUX else "",
                        windows_version=platform.version() if system == WINDOWS else "",
                        read_at=time.time())


def hardware_marks(machine: Machine | None = None) -> tuple:
    machine = machine or Machine()
    try:
        driver = (machine.root / NVIDIA_DRIVER_VERSION).read_text().strip()
    except OSError:
        driver = ""
    return machine.has_nvidia(), tuple(machine.render_nodes()), driver, usable_memory_mb(), os.cpu_count()
