import re
from dataclasses import dataclass
from pathlib import Path

from . import system, wsl
from .config import AUTO_BACKEND, Config
from .gpu import AMD_DRIVER, driver_name, nvidia_compute_capabilities

CUDA, ROCM, VULKAN, METAL, CPU = "cuda", "rocm", "vulkan", "metal", "cpu"
HIDDEN_CUDA_DEVICES = {"CUDA_VISIBLE_DEVICES": ""}
HIDDEN_ROCM_DEVICES = {"ROCR_VISIBLE_DEVICES": ""}
HIDDEN_DEVICES = {CUDA: HIDDEN_CUDA_DEVICES, ROCM: HIDDEN_ROCM_DEVICES, VULKAN: {}, METAL: {},
                  CPU: {**HIDDEN_CUDA_DEVICES, **HIDDEN_ROCM_DEVICES}}
CARD_LIST_VARIABLES = {CUDA: "CUDA_VISIBLE_DEVICES", ROCM: "ROCR_VISIBLE_DEVICES"}
VARIABLES_THAT_NUMBER_CARDS = {ROCM: ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")}
DEVICE_NAMES = {CUDA: "CUDA", ROCM: "ROCm", VULKAN: "Vulkan"}
NVIDIA_DEVICE = "dev/nvidia0"
AMD_COMPUTE_DEVICE = "dev/kfd"
RENDER_NODES = "dev/dri"
DRM_SYSFS = "sys/class/drm"
KFD_NODES = "sys/class/kfd/kfd/topology/nodes"
KFD_TARGET_KEY = "gfx_target_version"
ROCM_BUILD_TARGETS = frozenset({
    "gfx908", "gfx90a", "gfx942", "gfx950", "gfx1010", "gfx1011", "gfx1012", "gfx1030", "gfx1031", "gfx1032", "gfx1033",
    "gfx1034", "gfx1035", "gfx1036", "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152",
    "gfx1200", "gfx1201",
})
CUDA_BUILD = re.compile(r"cuda-(\d+)\.(\d+)")
OLDEST_COMPUTE_BY_CUDA_MAJOR = {12: (5, 0), 13: (7, 5)}


@dataclass(frozen=True)
class Backend:
    name: str
    reason: str
    runner_binary: str
    library_path: tuple
    memory_source: str = ""

    @property
    def memory_backend(self) -> str:
        return self.memory_source or self.name

    @property
    def cpu_only_environment(self) -> dict[str, str]:
        return dict(HIDDEN_DEVICES[self.name])

    @property
    def card_list_variable(self) -> str:
        return CARD_LIST_VARIABLES.get(self.name, "")

    @property
    def variables_that_number_cards(self) -> tuple:
        return VARIABLES_THAT_NUMBER_CARDS.get(self.name, ())

    def device_names(self, count: int) -> set[str]:
        return {f"{DEVICE_NAMES[self.name]}{number}" for number in range(count)} if self.name in DEVICE_NAMES else set()

    @property
    def runs_everything_on_the_cpu(self) -> bool:
        return self.name == CPU

    @property
    def shares_memory_with_the_processor(self) -> bool:
        return self.name == METAL


def gfx_target(version: int) -> str:
    major, minor, stepping = version // 10000, version // 100 % 100, version % 100
    return f"gfx{major}{minor:x}{stepping:x}"


def kfd_target_version(properties: Path) -> int:
    try:
        lines = properties.read_text().splitlines()
    except OSError:
        return 0
    for line in lines:
        key, _, value = line.partition(" ")
        if key == KFD_TARGET_KEY:
            return int(value) if value.strip().isdigit() else 0
    return 0


@dataclass(frozen=True)
class Machine:
    root: Path = Path("/")

    def has_nvidia(self) -> bool:
        return (self.root / NVIDIA_DEVICE).exists()

    def gfx_targets(self) -> list[str]:
        try:
            nodes = sorted((self.root / KFD_NODES).glob("*/properties"))
        except OSError:
            return []
        versions = [kfd_target_version(properties) for properties in nodes]
        return [gfx_target(version) for version in versions if version]

    def has_amd_compute(self) -> bool:
        return (self.root / AMD_COMPUTE_DEVICE).exists()

    def wsl_cards(self) -> list[wsl.WslCard]:
        return wsl.cards(self.root)

    def render_nodes(self) -> list[str]:
        try:
            return sorted(node.name for node in (self.root / RENDER_NODES).glob("renderD*"))
        except OSError:
            return []

    def amd_render_nodes(self) -> list[str]:
        return [node for node in self.render_nodes() if driver_name(self.root / DRM_SYSFS / node / "device") == AMD_DRIVER]


def too_old_for_cuda(runner_binary: str, capabilities: list[tuple[int, int]]) -> str:
    server = Path(runner_binary).resolve()
    built = CUDA_BUILD.search(f"{server.parent.name}/{server.name}")
    oldest = OLDEST_COMPUTE_BY_CUDA_MAJOR.get(int(built.group(1))) if built else None
    if oldest is None or not capabilities or max(capabilities) >= oldest:
        return ""
    newest = max(capabilities)
    return (f"the card's compute capability {newest[0]}.{newest[1]} is older than the {oldest[0]}.{oldest[1]} a CUDA "
            f"{built.group(1)}.{built.group(2)} runtime needs")


def old_nvidia_reason(config: Config) -> str:
    if not config.vulkan_for_old_cards or VULKAN not in config.runtimes:
        return ""
    return too_old_for_cuda(config.runtime_for(CUDA).runner_binary, nvidia_compute_capabilities())


def mac_choice(own: system.System) -> tuple[str, str]:
    if own.is_apple_silicon:
        return METAL, "auto: a Mac with Apple Silicon, whose graphics run models with Metal"
    return CPU, "auto: a Mac with an Intel processor, which runs models on the processor only"


def choose_backend(config: Config, machine: Machine) -> tuple[str, str]:
    if config.gpu_backend != AUTO_BACKEND:
        return config.gpu_backend, "set in the config"
    own = system.current()
    if own.is_mac:
        return mac_choice(own)
    if machine.has_nvidia():
        too_old = old_nvidia_reason(config)
        if too_old:
            return VULKAN, f"auto: /{NVIDIA_DEVICE} found, but {too_old}; Vulkan runtime configured"
        return CUDA, f"auto: /{NVIDIA_DEVICE} found"
    amd_nodes = machine.amd_render_nodes()
    rocm_note = ""
    if amd_nodes and machine.has_amd_compute() and ROCM in config.runtimes:
        targets = machine.gfx_targets()
        built_for = [target for target in targets if target in ROCM_BUILD_TARGETS]
        if built_for:
            return ROCM, (f"auto: /{AMD_COMPUTE_DEVICE} and amdgpu render node {amd_nodes[0]} found, card {built_for[0]} "
                          f"is a ROCm build target, ROCm runtime configured")
        rocm_note = f"; not ROCm: the card's target ({', '.join(targets) or 'not readable'}) is not one the ROCm build carries"
    wsl_cards = machine.wsl_cards()
    if wsl_cards:
        name, reason = wsl_choice(config, wsl_cards)
        if name == ROCM:
            return name, reason
        rocm_note = f"; {reason}"
    nodes = amd_nodes or machine.render_nodes()
    if nodes and VULKAN in config.runtimes:
        return VULKAN, f"auto: render node {nodes[0]} found, Vulkan runtime configured{rocm_note}"
    return CPU, f"auto: {no_gpu_reason(config, amd_nodes, nodes)}{rocm_note}"


def wsl_choice(config: Config, cards: list[wsl.WslCard]) -> tuple[str, str]:
    built_for = next((card for card in cards if card.target in ROCM_BUILD_TARGETS), None)
    if built_for is None:
        targets = ", ".join(card.target for card in cards)
        return CPU, f"not ROCm: the {wsl.LABEL} is {targets}, which is not one the ROCm build carries"
    found = f"{wsl.LABEL} found: /{wsl.DXG_DEVICE}, and rocminfo shows {built_for.name}, {built_for.target}, a ROCm build target"
    if ROCM not in config.runtimes:
        return CPU, f"{found}, but no runtimes.rocm in the config"
    return ROCM, f"auto: {found}, ROCm runtime configured"


def no_gpu_reason(config: Config, amd_nodes: list[str], nodes: list[str]) -> str:
    if amd_nodes:
        return (f"amdgpu render node {amd_nodes[0]} found, but no usable runtime for it "
                f"(ROCm needs /{AMD_COMPUTE_DEVICE} and runtimes.rocm, Vulkan needs runtimes.vulkan)")
    if nodes:
        return f"render node {nodes[0]} found, but no runtimes.vulkan in the config"
    return "no NVIDIA card and no render node found"


def resolve_backend(config: Config, machine: Machine | None = None) -> Backend:
    machine = machine or Machine()
    name, reason = choose_backend(config, machine)
    runtime = config.runtime_for(name)
    is_old_nvidia_card = name == VULKAN and config.gpu_backend == AUTO_BACKEND and machine.has_nvidia()
    return Backend(name=name, reason=reason, runner_binary=runtime.runner_binary, library_path=tuple(runtime.library_path),
                   memory_source=CUDA if is_old_nvidia_card else "")
