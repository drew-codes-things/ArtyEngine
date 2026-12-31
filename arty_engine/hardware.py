import struct
from dataclasses import dataclass
from pathlib import Path

from . import gpu, mac, system, wsl
from .backend import CPU, CUDA, DRM_SYSFS, METAL, ROCM, VULKAN, Machine, too_old_for_cuda
from .config import AUTO_BACKEND

INTEGRATED, DISCRETE, UNKNOWN_KIND, NO_DEVICE = "integrated", "discrete", "unknown", "none"
NVIDIA, AMD, INTEL, APPLE = "NVIDIA", "AMD", "Intel", "Apple"
NVIDIA_DRIVER = "nvidia"
VENDOR_OF_DRIVER = {gpu.AMD_DRIVER: AMD, "radeon": AMD, "i915": INTEL, "xe": INTEL, "nouveau": NVIDIA}
ROOT_BUS = "00"
METRICS_HEADER = struct.Struct("<HBB")
DISCRETE_METRICS_REVISION = 1
INTEGRATED_METRICS_REVISIONS = (2, 3)


@dataclass(frozen=True)
class Device:
    name: str
    vendor: str
    kind: str
    is_through_wsl: bool = False

    def describe(self) -> dict:
        return {"name": self.name, "vendor": self.vendor, "kind": self.kind}


def device_properties(folder: Path) -> dict[str, str]:
    try:
        lines = (folder / "uevent").read_text().splitlines()
    except OSError:
        return {}
    return {key: value for key, _, value in (line.partition("=") for line in lines)}


def kind_from_metrics(folder: Path) -> str:
    try:
        with open(folder / "gpu_metrics", "rb") as handle:
            header = handle.read(METRICS_HEADER.size)
    except OSError:
        return UNKNOWN_KIND
    if len(header) < METRICS_HEADER.size:
        return UNKNOWN_KIND
    _, revision, _ = METRICS_HEADER.unpack(header)
    if revision == DISCRETE_METRICS_REVISION:
        return DISCRETE
    return INTEGRATED if revision in INTEGRATED_METRICS_REVISIONS else UNKNOWN_KIND


def kind_of(vendor: str, properties: dict[str, str], folder: Path) -> str:
    if vendor == NVIDIA:
        return DISCRETE
    if vendor == AMD:
        return kind_from_metrics(folder)
    address = properties.get("PCI_SLOT_NAME", "").split(":")
    if vendor != INTEL or len(address) < 2:
        return UNKNOWN_KIND
    return INTEGRATED if address[1] == ROOT_BUS else DISCRETE


def render_devices(machine: Machine) -> list[Device]:
    found = []
    for node in machine.render_nodes():
        folder = machine.root / DRM_SYSFS / node / "device"
        properties = device_properties(folder)
        driver = properties.get("DRIVER", "")
        if driver == NVIDIA_DRIVER:
            continue
        vendor = VENDOR_OF_DRIVER.get(driver, "")
        found.append(Device(f"{vendor or 'unknown'} graphics ({node})", vendor, kind_of(vendor, properties, folder)))
    return found


def wsl_devices(machine: Machine, memory_backend: str) -> list[Device]:
    cards = machine.wsl_cards()
    if cards:
        return [Device(card.label, AMD, INTEGRATED if card.is_integrated else DISCRETE, True) for card in cards]
    is_chosen_by_hand = memory_backend == ROCM and wsl.is_wsl(machine.root)
    return [Device(wsl.LABEL, AMD, UNKNOWN_KIND, True)] if is_chosen_by_hand else []


def mac_devices(own: system.System) -> list[Device]:
    return [Device(mac.chip_name(), APPLE, INTEGRATED)] if own.is_apple_silicon else []


def fitted_devices(machine: Machine, memory_backend: str) -> list[Device]:
    own = system.current()
    if own.is_mac:
        return mac_devices(own)
    if not machine.has_nvidia() and memory_backend != CUDA:
        return wsl_devices(machine, memory_backend) + render_devices(machine)
    names = gpu.nvidia_names() or ["NVIDIA graphics"]
    return [Device(name, NVIDIA, DISCRETE) for name in names] + render_devices(machine)


def device_in_use(devices: list[Device], backend) -> Device | None:
    if backend.name == CPU:
        return None
    if backend.memory_backend == CUDA:
        candidates = [device for device in devices if device.vendor == NVIDIA]
    else:
        candidates = [device for device in devices if device.vendor == AMD] or (devices if backend.name in (VULKAN, METAL) else [])
    return min(candidates, key=lambda device: device.kind == INTEGRATED, default=None)


def advice_for(devices: list[Device], device: Device | None, backend, config, capabilities) -> str:
    if backend.name == CPU and devices and config.gpu_backend == AUTO_BACKEND:
        build, setting = ("ROCm", ROCM) if devices[0].is_through_wsl else ("Vulkan", VULKAN)
        return (f"{devices[0].name} is fitted but not used, so models run on the processor; install the {build} runtime build "
                f"and list it under runtimes.{setting} to use it")
    if backend.name == CPU:
        return "models run on the processor"
    if backend.name == CUDA:
        too_old = too_old_for_cuda(backend.runner_binary, capabilities())
        if too_old:
            needs_auto = "" if config.gpu_backend == AUTO_BACKEND else f' and gpu_backend to "{AUTO_BACKEND}"'
            return (f"{too_old}; list the Vulkan runtime build under runtimes.vulkan and set vulkan_for_old_cards to true"
                    f"{needs_auto} to run on the card with Vulkan")
    if device is not None and device.kind == INTEGRATED:
        return f"models run on the integrated graphics with {backend.name}, which share the computer's memory"
    if device is not None and device.is_through_wsl:
        return f"models run on the {wsl.LABEL} with {backend.name}"
    if backend.memory_backend != backend.name:
        return f"models run on this older NVIDIA card with {backend.name}"
    return f"models run on the graphics card with {backend.name}"


@dataclass(frozen=True)
class FittedHardware:
    devices: tuple
    in_use: Device | None
    advice: str
    ram_total_mb: int | None

    @property
    def kind(self) -> str:
        return self.in_use.kind if self.in_use else NO_DEVICE

    def describe(self, backend, card: gpu.GpuMemory | None, ram_available_mb: int | None) -> dict:
        return {"ram": {"total_mb": self.ram_total_mb, "available_mb": ram_available_mb},
                "vram": {"total_mb": card.total_mb, "free_mb": card.free_mb} if card else None,
                "device": self.in_use.describe() if self.in_use else None, "device_kind": self.kind,
                "devices": [device.describe() for device in self.devices], "backend": backend.name,
                "backend_reason": backend.reason, "advice": self.advice}


def read_hardware(config, backend, machine: Machine | None = None) -> FittedHardware:
    devices = fitted_devices(machine or Machine(), backend.memory_backend)
    device = device_in_use(devices, backend)
    advice = advice_for(devices, device, backend, config, gpu.nvidia_compute_capabilities)
    return FittedHardware(tuple(devices), device, advice, gpu.host_memory_total_mb())
