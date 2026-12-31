import json
import math
import platform
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from . import mac, system, wsl

SMI_TIMEOUT_SECONDS = 10
MIB = 1024 * 1024
DRM_FOLDER = Path("/sys/class/drm")
MEMINFO = Path("/proc/meminfo")
CGROUP_ROOT = Path("/sys/fs/cgroup")
SELF_CGROUP = Path("/proc/self/cgroup")
FILE_CACHE_KINDS = ("active_file", "inactive_file")
UUID_PREFIX = "GPU-"
UNLIMITED_BYTES = 2 ** 60
LINK_GENERATIONS = {2.5: 1, 5.0: 2, 8.0: 3, 16.0: 4, 32.0: 5, 64.0: 6}
LINK_GENERATION_NUMBERS = tuple(map(str, LINK_GENERATIONS.values()))
LINK_WIDTH_NUMBERS = ("1", "2", "4", "8", "12", "16", "32")
LINK_SPEED, LINK_WIDTH = "max_link_speed", "current_link_width"
AMD_DRIVER = "amdgpu"
AMD_SMI_MEMORY = ["amd-smi", "metric", "--mem-usage", "--json"]
ROCM_SMI_MEMORY = ["rocm-smi", "--showmeminfo", "vram", "--json"]
ROCM_SMI_TOTAL = "VRAM Total Memory (B)"
ROCM_SMI_USED = "VRAM Total Used Memory (B)"
AMD_SMI_UNITS = ("MB", "MiB")
NVIDIA_METRICS = "name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw"
MILLIDEGREES = 1000
MICROWATTS = 1_000_000
NVIDIA_BACKENDS = ("cuda",)
AMD_BACKENDS = ("rocm", "vulkan")
METAL_BACKENDS = ("metal",)
METAL_SOURCE = "vm_stat and sysctl"
LOADED_MODULES = Path("/sys/module")
AMD_UNIQUE_ID = re.compile(r"[0-9a-f]{16}")
WSL_SAME_CARD_SHARE = 0.1
WSL_TOTAL_ONLY = "rocminfo, which does not show what other programs use"


@dataclass
class GpuMemory:
    total_mb: int
    used_mb: int
    source: str = ""

    @property
    def free_mb(self) -> int:
        return self.total_mb - self.used_mb


@dataclass(frozen=True)
class Card:
    id: str
    name: str
    memory: GpuMemory | None


@dataclass(frozen=True)
class CardLink:
    generation: int
    width: int

    @property
    def speed(self) -> int:
        return self.width * 2 ** (self.generation - 1)


@dataclass
class CardMetrics:
    name: str
    total_mb: int | None = None
    used_mb: int | None = None
    utilization_percent: int | None = None
    temperature_c: int | None = None
    power_watts: float | None = None
    source: str = ""

    def describe(self) -> dict:
        free = None if self.total_mb is None or self.used_mb is None else self.total_mb - self.used_mb
        return {"name": self.name, "total_mb": self.total_mb, "used_mb": self.used_mb, "free_mb": free,
                "utilization_percent": self.utilization_percent, "temperature_c": self.temperature_c,
                "power_watts": self.power_watts, "source": self.source}


def _output(command: list[str]) -> str | None:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=SMI_TIMEOUT_SECONDS, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def _query(arguments: list[str]) -> list[list[str]]:
    output = _output(["nvidia-smi", *arguments, "--format=csv,noheader,nounits"])
    if output is None:
        return []
    return [[cell.strip() for cell in line.split(",")] for line in output.splitlines() if line.strip()]


def nvidia_cards() -> list[GpuMemory]:
    cards = []
    for row in _query(["--query-gpu=memory.total,memory.used"]):
        try:
            cards.append(GpuMemory(total_mb=int(row[0]), used_mb=int(row[1]), source="nvidia-smi"))
        except (ValueError, IndexError):
            return []
    return cards


def nvidia_uuids() -> list[str]:
    return [row[0] for row in _query(["--query-gpu=uuid"]) if row]


def nvidia_names() -> list[str]:
    return [row[0] for row in _query(["--query-gpu=name"]) if row]


def amd_names(drm: Path | None = None) -> list[str]:
    return [name for card in amd_cards(drm) if (name := _text(card / "device" / "device"))]


def nvidia_listed_cards() -> list[Card]:
    listed = []
    for row in _query(["--query-gpu=uuid,memory.total,memory.used,name"]):
        if len(row) < 4:
            continue
        uuid, total, used, *name = row
        memory = GpuMemory(int(total), int(used), "nvidia-smi") if total.isdigit() and used.isdigit() else None
        listed.append(Card(uuid if uuid.startswith(UUID_PREFIX) else "", ", ".join(name), memory))
    return listed


def nvidia_card_links() -> dict[str, CardLink]:
    rows = [row for row in _query(["--query-gpu=uuid,pcie.link.gen.max,pcie.link.width.current"]) if len(row) == 3]
    return {uuid: CardLink(int(generation), int(width)) for uuid, generation, width in rows
            if uuid.startswith(UUID_PREFIX) and generation in LINK_GENERATION_NUMBERS and width in LINK_WIDTH_NUMBERS}


def nvidia_card_rows() -> list[list[str]]:
    return _query(["--query-gpu=memory.total,compute_cap,driver_version,name"])


def nvidia_driver() -> str:
    return next((row[2] for row in nvidia_card_rows() if len(row) >= 4), "")


def loaded_driver(backend: str, modules: Path = LOADED_MODULES) -> str:
    module = modules / ("nvidia" if backend in NVIDIA_BACKENDS else AMD_DRIVER)
    try:
        return (module / "version").read_text().strip()
    except OSError:
        return platform.release() if backend in AMD_BACKENDS and module.is_dir() else ""


def nvidia_compute_capabilities() -> list[tuple[int, int]]:
    capabilities = []
    for row in _query(["--query-gpu=compute_cap"]):
        major, _, minor = row[0].partition(".")
        if not major.isdigit() or not minor.isdigit():
            return []
        capabilities.append((int(major), int(minor)))
    return capabilities


def nvidia_card_memory() -> GpuMemory | None:
    cards = nvidia_cards()
    return cards[0] if cards else None


def _json_output(command: list[str], read=_output):
    output = read(command)
    if output is None:
        return None
    try:
        return json.loads(output)
    except ValueError:
        return None


def _memory_usages(data) -> list[dict]:
    if isinstance(data, list):
        return [usage for item in data for usage in _memory_usages(item)]
    if not isinstance(data, dict):
        return []
    if isinstance(data.get("mem_usage"), dict):
        return [data["mem_usage"]]
    return [usage for value in data.values() for usage in _memory_usages(value)]


def _mebibytes(value) -> int | None:
    if isinstance(value, dict):
        if value.get("unit") not in AMD_SMI_UNITS:
            return None
        value = value.get("value")
    if isinstance(value, str):
        number, _, unit = value.strip().partition(" ")
        if unit and unit not in AMD_SMI_UNITS:
            return None
        value = number
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _largest(cards: list[GpuMemory]) -> GpuMemory | None:
    return max(cards, key=lambda card: card.total_mb, default=None)


def amd_smi_cards(read=_output) -> list[GpuMemory]:
    cards = []
    for usage in _memory_usages(_json_output(AMD_SMI_MEMORY, read)):
        total, used = _mebibytes(usage.get("total_vram")), _mebibytes(usage.get("used_vram"))
        if total and used is not None:
            cards.append(GpuMemory(total_mb=total, used_mb=used, source="amd-smi"))
    return cards


def amd_smi_memory() -> GpuMemory | None:
    return _largest(amd_smi_cards())


def _bytes_in_mib(value) -> int | None:
    try:
        return int(str(value).strip()) // MIB
    except ValueError:
        return None


def rocm_smi_cards() -> list[GpuMemory]:
    data = _json_output(ROCM_SMI_MEMORY)
    if not isinstance(data, dict):
        return []
    cards = []
    for card in data.values():
        if not isinstance(card, dict) or ROCM_SMI_TOTAL not in card or ROCM_SMI_USED not in card:
            continue
        total, used = _bytes_in_mib(card[ROCM_SMI_TOTAL]), _bytes_in_mib(card[ROCM_SMI_USED])
        if total and used is not None:
            cards.append(GpuMemory(total_mb=total, used_mb=used, source="rocm-smi"))
    return cards


def rocm_smi_memory() -> GpuMemory | None:
    return _largest(rocm_smi_cards())


def driver_name(device: Path) -> str:
    try:
        return (device / "driver").resolve(strict=True).name
    except OSError:
        return ""


def amd_cards(drm: Path | None = None) -> list[Path]:
    folder = drm or DRM_FOLDER
    try:
        cards = sorted(path for path in folder.glob("card*") if path.name[len("card"):].isdigit())
    except OSError:
        return []
    return [card for card in cards if driver_name(card / "device") == AMD_DRIVER]


def _sysfs_number(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _sysfs_card_memory(card: Path) -> GpuMemory | None:
    total = _sysfs_number(card / "device" / "mem_info_vram_total")
    used = _sysfs_number(card / "device" / "mem_info_vram_used")
    if not total or used is None:
        return None
    return GpuMemory(total_mb=total // MIB, used_mb=used // MIB, source=f"sysfs {card.name}")


def sysfs_cards(drm: Path | None = None) -> list[GpuMemory]:
    return [memory for memory in map(_sysfs_card_memory, amd_cards(drm)) if memory]


def _amd_card_id(card: Path) -> str:
    unique_id = _text(card / "device" / "unique_id").lower()
    return f"{UUID_PREFIX}{unique_id}" if AMD_UNIQUE_ID.fullmatch(unique_id) and int(unique_id, 16) else ""


def amd_listed_cards(drm: Path | None = None) -> list[Card]:
    return [Card(_amd_card_id(card),
                 _text(card / "device" / "product_name") or f"AMD card {_text(card / 'device' / 'device')}".rstrip(),
                 _sysfs_card_memory(card)) for card in amd_cards(drm)]


def _link_step(folder: Path) -> CardLink | None:
    generation = LINK_GENERATIONS.get(_reading(_text(folder / LINK_SPEED).partition(" ")[0]))
    width = _sysfs_number(folder / LINK_WIDTH)
    return CardLink(generation, width) if generation and width else None


def _slowest_link_step(device: Path) -> CardLink | None:
    folder, steps = device.resolve(), []
    while (folder / LINK_WIDTH).exists():
        steps.append(_link_step(folder))
        folder = folder.parent
    return min(steps, key=lambda step: step.speed) if steps and None not in steps else None


def amd_card_links(drm: Path | None = None) -> dict[str, CardLink]:
    links = {_amd_card_id(card): _slowest_link_step(card / "device") for card in amd_cards(drm)}
    return {card_id: link for card_id, link in links.items() if card_id and link}


def reads_through_wsl(backend: str) -> bool:
    return backend == wsl.ROCM and wsl.is_wsl()


def _taken_reading(card: wsl.WslCard, readings: list[GpuMemory], is_only_card: bool) -> GpuMemory | None:
    nearest = min(readings, key=lambda reading: abs(reading.total_mb - card.total_mb), default=None)
    if nearest is not None:
        is_same_size = abs(nearest.total_mb - card.total_mb) <= WSL_SAME_CARD_SHARE * card.total_mb
        if is_same_size or (is_only_card and len(readings) == 1):
            readings.remove(nearest)
            return nearest
    return GpuMemory(card.total_mb, 0, WSL_TOTAL_ONLY) if card.total_mb else None


def wsl_listed_cards() -> list[Card]:
    cards, readings = wsl.cards(), amd_smi_cards(wsl.output_of)
    is_only_card = len(wsl.fitted_cards()) == 1
    return [Card(card.id, card.label, _taken_reading(card, readings, is_only_card)) for card in cards]


def wsl_cards_memory() -> list[GpuMemory]:
    listed = wsl_listed_cards()
    return [card.memory for card in listed if card.memory] if listed else amd_smi_cards(wsl.output_of)


def metal_memory() -> GpuMemory | None:
    found = mac.card_memory_mb()
    if found is None:
        return None
    total_mb, free_mb = found
    return GpuMemory(total_mb, total_mb - free_mb, METAL_SOURCE)


def left_beside_the_card_mb(ram_free_mb: int | None, card_free_mb: int) -> int | None:
    return None if ram_free_mb is None else max(0, ram_free_mb - mac.KEPT_FOR_THE_SYSTEM_MB - card_free_mb)


def metal_cards_memory() -> list[GpuMemory]:
    memory = metal_memory()
    return [memory] if memory else []


def listed_cards(backend: str = "cuda") -> list[Card]:
    if backend in METAL_BACKENDS:
        return [Card("", mac.chip_name(), metal_memory())]
    if backend in NVIDIA_BACKENDS:
        return nvidia_listed_cards()
    if reads_through_wsl(backend):
        return wsl_listed_cards()
    if backend in AMD_BACKENDS:
        return amd_listed_cards()
    return []


def card_links(backend: str = "cuda") -> dict[str, CardLink]:
    if backend in NVIDIA_BACKENDS:
        return nvidia_card_links()
    if backend in AMD_BACKENDS and not reads_through_wsl(backend):
        return amd_card_links()
    return {}


def sysfs_memory(drm: Path | None = None) -> GpuMemory | None:
    return _largest(sysfs_cards(drm))


def amd_card_memory(drm: Path | None = None) -> GpuMemory | None:
    return amd_smi_memory() or rocm_smi_memory() or sysfs_memory(drm)


def amd_cards_memory(drm: Path | None = None) -> list[GpuMemory]:
    return amd_smi_cards() or rocm_smi_cards() or sysfs_cards(drm)


def card_memories(backend: str = "cuda") -> list[GpuMemory]:
    if backend in METAL_BACKENDS:
        return metal_cards_memory()
    if backend in NVIDIA_BACKENDS:
        return nvidia_cards()
    if reads_through_wsl(backend):
        return wsl_cards_memory()
    if backend in AMD_BACKENDS:
        return amd_cards_memory()
    return []


def _reading(cell: str) -> float | None:
    try:
        value = float(cell)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _whole_reading(cell: str) -> int | None:
    value = _reading(cell)
    return None if value is None else int(value)


def nvidia_metrics() -> list[CardMetrics]:
    cards = []
    for row in _query([f"--query-gpu={NVIDIA_METRICS}"]):
        if len(row) != len(NVIDIA_METRICS.split(",")):
            return []
        name, total, used, busy, temperature, power = row
        cards.append(CardMetrics(name, _whole_reading(total), _whole_reading(used), _whole_reading(busy), _whole_reading(temperature),
                                 _reading(power), "nvidia-smi"))
    return cards


def _sensor(device: Path, *names: str) -> int | None:
    readings = (_sysfs_number(path) for name in names for path in sorted(device.glob(f"hwmon/hwmon*/{name}")))
    return next((reading for reading in readings if reading is not None), None)


def sysfs_metrics(drm: Path | None = None) -> list[CardMetrics]:
    cards = []
    for card in amd_cards(drm):
        device = card / "device"
        total, used = _sysfs_number(device / "mem_info_vram_total"), _sysfs_number(device / "mem_info_vram_used")
        temperature, power = _sensor(device, "temp1_input"), _sensor(device, "power1_average", "power1_input")
        cards.append(CardMetrics(card.name, None if total is None else total // MIB, None if used is None else used // MIB,
                                 _sysfs_number(device / "gpu_busy_percent"),
                                 None if temperature is None else temperature // MILLIDEGREES,
                                 None if power is None else power / MICROWATTS, f"sysfs {card.name}"))
    return cards


def card_metrics(backend: str = "cuda") -> list[CardMetrics]:
    if backend in METAL_BACKENDS:
        return [CardMetrics(mac.chip_name(), memory.total_mb, memory.used_mb, source=memory.source) for memory in metal_cards_memory()]
    if backend in NVIDIA_BACKENDS:
        return nvidia_metrics()
    if backend in AMD_BACKENDS:
        return sysfs_metrics() or [CardMetrics(f"card{index}", card.total_mb, card.used_mb, source=card.source)
                                   for index, card in enumerate(amd_cards_memory())]
    return []


def _cgroup_number(path: Path) -> int | None:
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    if not text.isdigit() or int(text) >= UNLIMITED_BYTES:
        return None
    return int(text)


def own_cgroup_paths(listing: Path = SELF_CGROUP, controller: str = "memory") -> dict[str, str]:
    try:
        lines = listing.read_text().splitlines()
    except OSError:
        return {}
    paths = {}
    for line in lines:
        _, _, rest = line.partition(":")
        controllers, _, path = rest.partition(":")
        if not path.startswith("/") or ".." in path.split("/"):
            path = "/"
        if controllers == "":
            paths["v2"] = path
        elif controller in controllers.split(","):
            paths["v1"] = path
    return paths


def _walk_up(folder: Path, root: Path):
    current = folder
    while True:
        yield current
        if current == root or root not in current.parents:
            return
        current = current.parent


def _file_cache_bytes(level: Path) -> int:
    numbers = dict(line.split() for line in _text(level / "memory.stat").splitlines())
    return sum(int(numbers.get(f"total_{kind}", numbers.get(kind, 0))) for kind in FILE_CACHE_KINDS)


def _room_in(folder: Path, root: Path, limit_file: str, usage_file: str, file_cache_is_room: bool) -> int | None:
    rooms = []
    for level in _walk_up(folder, root):
        limit, usage = _cgroup_number(level / limit_file), _cgroup_number(level / usage_file)
        if limit is not None and usage is not None:
            rooms.append(max(0, limit - usage + (_file_cache_bytes(level) if file_cache_is_room else 0)))
    return min(rooms) // MIB if rooms else None


def cgroup_room_mb(root: Path = CGROUP_ROOT, listing: Path = SELF_CGROUP, file_cache_is_room: bool = False) -> int | None:
    own = own_cgroup_paths(listing)
    v2_files, v1_files = ("memory.max", "memory.current"), ("memory.limit_in_bytes", "memory.usage_in_bytes")
    candidates = []
    if "v2" in own:
        candidates.append(_room_in(root / own["v2"].lstrip("/"), root, *v2_files, file_cache_is_room))
    if "v1" in own:
        candidates.append(_room_in(root / "memory" / own["v1"].lstrip("/"), root / "memory", *v1_files, file_cache_is_room))
    if not own:
        candidates.append(_room_in(root, root, *v2_files, file_cache_is_room))
        candidates.append(_room_in(root / "memory", root / "memory", *v1_files, file_cache_is_room))
    found = [room for room in candidates if room is not None]
    return min(found) if found else None


def room_before_the_kernel_kills_mb() -> int | None:
    return cgroup_room_mb(file_cache_is_room=True)


def cgroup_memory_limit_mb(root: Path = CGROUP_ROOT, listing: Path = SELF_CGROUP) -> int | None:
    own, older_root = own_cgroup_paths(listing), root / "memory"
    limits = [_cgroup_number(level / "memory.max") for level in _walk_up(root / own.get("v2", "/").lstrip("/"), root)]
    limits += [_cgroup_number(level / "memory.limit_in_bytes")
               for level in _walk_up(older_root / own.get("v1", "/").lstrip("/"), older_root)]
    return min((limit // MIB for limit in limits if limit is not None), default=None)


def _text(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def _whole_cpus(quota: str, period: str) -> int | None:
    if not quota.isdigit() or not period.isdigit() or int(period) == 0:
        return None
    return max(1, int(quota) // int(period))


def cgroup_cpu_limit(root: Path = CGROUP_ROOT, listing: Path = SELF_CGROUP) -> int | None:
    own = own_cgroup_paths(listing, "cpu")
    limits = []
    for level in _walk_up(root / own.get("v2", "/").lstrip("/"), root):
        quota, _, period = _text(level / "cpu.max").partition(" ")
        limits.append(_whole_cpus(quota, period))
    older_root = root / "cpu"
    for level in _walk_up(older_root / own.get("v1", "/").lstrip("/"), older_root):
        limits.append(_whole_cpus(_text(level / "cpu.cfs_quota_us"), _text(level / "cpu.cfs_period_us")))
    return min((limit for limit in limits if limit is not None), default=None)


def _meminfo_mb(meminfo: Path, key: str) -> int | None:
    try:
        lines = meminfo.read_text().splitlines()
        return next(int(line.split()[1]) * 1024 // MIB for line in lines if line.startswith(f"{key}:"))
    except (OSError, ValueError, IndexError, StopIteration):
        return None


def host_memory_total_mb(meminfo: Path = MEMINFO) -> int | None:
    if system.current().is_mac:
        return mac.memory_total_mb()
    return _meminfo_mb(meminfo, "MemTotal")


def host_memory_available_mb(meminfo: Path = MEMINFO, cgroup: Path = CGROUP_ROOT, listing: Path = SELF_CGROUP) -> int | None:
    if system.current().is_mac:
        return mac.memory_available_mb()
    available = _meminfo_mb(meminfo, "MemAvailable")
    if available is None:
        return None
    room = cgroup_room_mb(cgroup, listing)
    return available if room is None else min(available, room)


def device_numbers(value: str | None) -> list[int] | None:
    if value is None:
        return None
    text = value.strip()
    if text in ("", "-1"):
        return []
    parts = [part.strip() for part in text.split(",")]
    return [int(part) for part in parts] if all(part.isdigit() for part in parts) else None


def visible_cards(cards: list[GpuMemory], visible: str | None) -> list[GpuMemory] | None:
    numbers = device_numbers(visible)
    if visible is not None and numbers is None:
        return None
    if numbers is None:
        return list(cards)
    if len(set(numbers)) != len(numbers):
        return None
    valid = []
    for number in numbers:
        if number >= len(cards):
            break
        valid.append(number)
    return [cards[number] for number in valid]


def names_cards_by_uuid(visible: str | None) -> bool:
    if not visible:
        return False
    parts = [part.strip() for part in visible.split(",")]
    return all(part.startswith(UUID_PREFIX) for part in parts)


def cards_by_uuid(cards: list[GpuMemory], uuids: list[str], visible: str) -> list[GpuMemory] | None:
    if len(uuids) != len(cards):
        return None
    chosen = []
    for part in (part.strip() for part in visible.split(",")):
        matches = [position for position, uuid in enumerate(uuids) if uuid.startswith(part)]
        if len(matches) != 1 or matches[0] in chosen:
            return None
        chosen.append(matches[0])
    return [cards[position] for position in chosen]


def cards_are_alike(cards: list[GpuMemory], names) -> bool:
    if len({card.total_mb for card in cards}) != 1:
        return False
    found = names()
    return len(found) == len(cards) and len(set(found)) == 1


def smallest_cards(cards: list[GpuMemory], chosen: list[GpuMemory], names) -> list[GpuMemory]:
    if len(chosen) >= len(cards) or cards_are_alike(cards, names):
        return chosen
    return sorted(cards, key=lambda card: card.free_mb)[:len(chosen)]


def named_devices(cards: list[GpuMemory], names: list[str]) -> list[GpuMemory] | None:
    chosen = []
    for name in names:
        digits = name.strip().lstrip("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_")
        if not digits.isdigit() or int(digits) >= len(cards):
            return None
        chosen.append(cards[int(digits)])
    return chosen


def card_memory(backend: str = "cuda") -> GpuMemory | None:
    if backend in METAL_BACKENDS:
        return metal_memory()
    if backend in NVIDIA_BACKENDS:
        return nvidia_card_memory()
    if reads_through_wsl(backend):
        return _largest(wsl_cards_memory())
    if backend in AMD_BACKENDS:
        return amd_card_memory()
    return None


def measured_card(cards: list[Card], backend: str = "cuda") -> Card | None:
    if backend in NVIDIA_BACKENDS:
        return cards[0] if cards else None
    return max((card for card in cards if card.memory), key=lambda card: card.memory.total_mb, default=None)


def any_card_memory() -> GpuMemory | None:
    return nvidia_card_memory() or amd_card_memory()


def memory_by_process(backend: str = "cuda") -> dict[int, int]:
    if backend not in NVIDIA_BACKENDS:
        return {}
    usage = {}
    for row in _query(["--query-compute-apps=pid,used_memory"]):
        try:
            usage[int(row[0])] = int(row[1])
        except (ValueError, IndexError):
            continue
    return usage


def memory_by_process_and_card(backend: str = "cuda") -> dict[int, dict[str, int]]:
    if backend not in NVIDIA_BACKENDS:
        return {}
    usage: dict[int, dict[str, int]] = {}
    for row in _query(["--query-compute-apps=pid,used_memory,gpu_uuid"]):
        try:
            pid, used_mb, card_id = int(row[0]), int(row[1]), row[2]
        except (ValueError, IndexError):
            continue
        if card_id.startswith(UUID_PREFIX):
            usage.setdefault(pid, {})[card_id] = used_mb
    return usage
