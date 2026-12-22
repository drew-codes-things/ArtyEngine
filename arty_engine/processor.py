import ctypes
import logging
import os
import re
import struct
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .gpu import CGROUP_ROOT, SELF_CGROUP, cgroup_cpu_limit
from .runtime import runs_a_pinned_release
from .scrub import CORE_WORD, LIBRARY_WORD

log = logging.getLogger("arty-engine.processor")

LINUX, WINDOWS, MAC = "linux", "windows", "macos"
SYSTEMS = {"linux": LINUX, "win32": WINDOWS, "darwin": MAC}
BINDING_SYSTEMS = (LINUX, WINDOWS)
AVX2, AVX512, AMX = "avx2", "avx512", "amx"
INSTRUCTION_SETS = (AVX2, AVX512, AMX)
DOTPROD = "dotprod"
CPUINFO_ARM_DOTPROD = "asimddp"
CPUINFO_FLAGS = {AVX2: "avx2", AVX512: "avx512f", AMX: "amx_tile"}
CPUINFO = "proc/cpuinfo"
CPU_TOPOLOGY = "sys/devices/system/cpu/cpu{number}/topology"
PERFORMANCE_CPUS = "sys/devices/cpu_core/cpus"
KINDS_OF_CORES = "sys/devices/cpu_*/cpus"
RELATION_CORE, RELATION_PACKAGE, RELATION_ALL = 0, 3, 0xFFFF
RECORD_HEADER = struct.Struct("<II")
CORE_RECORD = struct.Struct("<BB20xH")
GROUP_AFFINITY = struct.Struct("<QH6x")
CPUS_PER_GROUP = 64
WINDOWS_AVX2_FEATURE, WINDOWS_AVX512_FEATURE = 40, 41
WINDOWS_ARM_DOTPROD_FEATURE = 43
WINDOWS_AMX_STATE_BIT = 18
WINDOWS_READ_PROCESS = 0x0400 | 0x0010
WINDOWS_ALL_MODULES = 3
MOST_WINDOWS_MODULES = 1024
LONGEST_MODULE_NAME = 260
MAC_AVX2, MAC_AVX512 = "hw.optional.avx2_0", "hw.optional.avx512f"
MAC_DOTPROD = "hw.optional.arm.FEAT_DotProd"
CORES_THAT_LEAVE_ONE_FREE = 4
MOST_BINDABLE_CPUS = 64
CPU_LIBRARY = re.compile(rf"{CORE_WORD}-cpu-(\w+)\.(?:so|dll)", re.IGNORECASE)
THREAD_FLAGS = frozenset({"-t", "--threads", "-tb", "--threads-batch", "-C", "--cpu-mask", "-Cr", "--cpu-range", "--cpu-strict",
                          "-Cb", "--cpu-mask-batch", "-Crb", "--cpu-range-batch", "--cpu-strict-batch"})
NUMA_FLAG = "--numa"
THREADS_VARIABLE = f"{LIBRARY_WORD.upper()}_ARG_THREADS"
NUMA_VARIABLE = f"{LIBRARY_WORD.upper()}_ARG_NUMA"
RUNTIME_DEFAULT = "the runtime's own default stays"
UNREADABLE = f"the processor could not be read, so {RUNTIME_DEFAULT}"
SET_BY_HAND = "the threads are set by hand"
OTHER_RUNTIME = f"the runtime is not a release this engine pins, so {RUNTIME_DEFAULT}"
NOT_ON_THE_PROCESSOR = f"no part of the model is known to run on the processor, so {RUNTIME_DEFAULT}"


@dataclass(frozen=True)
class Core:
    cpus: tuple = ()
    socket: int = 0
    fast: bool = True


@dataclass(frozen=True)
class Processor:
    system: str = ""
    cores: tuple = ()
    logical: int = 0
    sockets: int = 0
    cpu_limit: int | None = None
    instruction_sets: tuple = ()
    kinds_known: bool = True

    @property
    def performance_cores(self) -> int:
        return sum(core.fast for core in self.cores)

    @property
    def efficiency_cores(self) -> int:
        return len(self.cores) - self.performance_cores

    @property
    def is_hybrid(self) -> bool:
        return self.performance_cores > 0 and self.efficiency_cores > 0

    def cpus(self, fast_only: bool = False) -> tuple:
        return tuple(sorted(cpu for core in self.cores if core.fast or not fast_only for cpu in core.cpus))

    def within_limit(self, cores: int) -> int:
        return cores if self.cpu_limit is None else min(cores, self.cpu_limit)

    def describe(self) -> dict:
        found = dict(self.instruction_sets)
        counts_known = bool(self.cores) and self.kinds_known
        return {"cores": len(self.cores) or None, "logical_cpus": self.logical or None,
                "performance_cores": self.performance_cores if counts_known else None,
                "efficiency_cores": self.efficiency_cores if counts_known else None, "sockets": self.sockets or None,
                "cpu_limit": self.cpu_limit, "instruction_sets": {name: found.get(name) for name in INSTRUCTION_SETS}}


@dataclass(frozen=True)
class ThreadChoice:
    why: str
    threads: int = 0
    prompt_threads: int = 0
    performance_cpus: tuple = ()
    usable_cpus: tuple = ()

    @property
    def settings(self) -> dict:
        return {"threads": self.threads, "prompt_threads": self.prompt_threads} if self.threads else {}

    @property
    def binds(self) -> bool:
        return bool(self.performance_cpus)

    def describe(self) -> dict:
        return {"threads": self.threads or None, "prompt_threads": self.prompt_threads or None,
                "bound_to_performance_cores": self.binds, "why": self.why}

    @property
    def binding_arguments(self) -> list[str]:
        if not self.binds:
            return []
        return ["-C", cpu_mask(self.performance_cpus), "-Cb", cpu_mask(self.usable_cpus)]


def cpu_mask(cpus: tuple) -> str:
    return f"{sum(1 << cpu for cpu in cpus):x}"


def cpu_numbers(text: str) -> frozenset:
    numbers = set()
    for part in filter(None, text.strip().split(",")):
        first, _, last = part.partition("-")
        numbers.update(range(int(first), int(last or first) + 1))
    return frozenset(numbers)


def text_of(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def cpuinfo_blocks(text: str) -> list[dict]:
    blocks = []
    for block in text.split("\n\n"):
        pairs = (line.partition(":") for line in block.splitlines())
        fields = {key.strip(): value.strip() for key, separator, value in pairs if separator}
        if fields:
            blocks.append(fields)
    return blocks


def cpuinfo_instruction_sets(blocks: list[dict]) -> tuple:
    flags = next((block["flags"].split() for block in blocks if "flags" in block), None)
    if flags is None:
        features = next((block["Features"].split() for block in blocks if "Features" in block), ())
        return ((DOTPROD, True),) if CPUINFO_ARM_DOTPROD in features else ()
    return tuple((name, flag in flags) for name, flag in CPUINFO_FLAGS.items())


def grouped_cores(places: dict, slow: frozenset) -> tuple:
    members: dict = {}
    for cpu, (core, socket) in places.items():
        members.setdefault((core, socket), []).append(cpu)
    return tuple(Core(tuple(sorted(cpus)), socket, fast=cpus[0] not in slow) for (_, socket), cpus in members.items())


def slow_cpus(root: Path, cpus) -> frozenset | None:
    if not any(text_of(path) for path in root.glob(KINDS_OF_CORES)):
        return frozenset()
    performance = text_of(root / PERFORMANCE_CPUS)
    return frozenset(cpus) - cpu_numbers(performance) if performance else None


def sysfs_places(root: Path, allowed: list) -> dict:
    places = {}
    for cpu in allowed:
        folder = root / CPU_TOPOLOGY.format(number=cpu)
        siblings, package = text_of(folder / "thread_siblings_list"), text_of(folder / "physical_package_id")
        if not siblings:
            return {}
        places[cpu] = (cpu_numbers(siblings), max(0, int(package or 0)))
    return places


def cpuinfo_places(blocks: list[dict], allowed: list) -> dict:
    listed = {int(block["processor"]): block for block in blocks if block.get("processor", "").isdigit()}
    if not all("core id" in listed.get(cpu, {}) for cpu in allowed):
        return {}
    return {cpu: (int(listed[cpu]["core id"]), int(listed[cpu].get("physical id", 0))) for cpu in allowed}


def linux_processor(root: Path = Path("/"), allowed=None, cgroup: Path = CGROUP_ROOT, listing: Path = SELF_CGROUP) -> Processor:
    allowed = sorted(os.sched_getaffinity(0) if allowed is None else allowed)
    blocks = cpuinfo_blocks(text_of(root / CPUINFO))
    places = sysfs_places(root, allowed) or cpuinfo_places(blocks, allowed)
    slow = slow_cpus(root, places)
    cores = grouped_cores(places, slow or frozenset())
    return Processor(LINUX, cores, len(places), len({core.socket for core in cores}), cgroup_cpu_limit(cgroup, listing),
                     cpuinfo_instruction_sets(blocks), kinds_known=slow is not None)


def cpus_in_groups(record: bytes, count: int) -> tuple:
    cpus = []
    for position in range(count):
        mask, group = GROUP_AFFINITY.unpack_from(record, CORE_RECORD.size + position * GROUP_AFFINITY.size)
        cpus += [group * CPUS_PER_GROUP + bit for bit in range(CPUS_PER_GROUP) if mask >> bit & 1]
    return tuple(cpus)


def windows_records(data: bytes):
    offset = 0
    while offset < len(data):
        relation, size = RECORD_HEADER.unpack_from(data, offset)
        if size <= RECORD_HEADER.size:
            raise ValueError(f"a processor record of {size} bytes")
        if relation in (RELATION_CORE, RELATION_PACKAGE):
            record = data[offset + RECORD_HEADER.size:offset + size]
            _, efficiency, groups = CORE_RECORD.unpack_from(record)
            yield relation, efficiency, cpus_in_groups(record, groups)
        offset += size


def windows_processor(data: bytes, own_mask: int, instruction_sets: tuple) -> Processor:
    records = list(windows_records(data))
    packages = [set(cpus) for relation, _, cpus in records if relation == RELATION_PACKAGE]
    found = [(efficiency, cpus) for relation, efficiency, cpus in records if relation == RELATION_CORE]
    has_one_group = all(cpu < CPUS_PER_GROUP for _, cpus in found for cpu in cpus)
    fastest = max((efficiency for efficiency, _ in found), default=0)
    cores = []
    for efficiency, cpus in found:
        usable = tuple(cpu for cpu in cpus if not own_mask or not has_one_group or own_mask >> cpu & 1)
        if usable:
            socket = next((number for number, package in enumerate(packages) if usable[0] in package), 0)
            cores.append(Core(usable, socket, fast=efficiency == fastest))
    return Processor(WINDOWS, tuple(cores), sum(len(core.cpus) for core in cores), len({core.socket for core in cores}),
                     instruction_sets=instruction_sets)


def read_windows() -> Processor:
    if struct.calcsize("P") != ctypes.sizeof(ctypes.c_uint64):
        raise OSError("the processor is only read from 64-bit Python on Windows")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    topology = kernel.GetLogicalProcessorInformationEx
    topology.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    size = ctypes.c_uint32(0)
    topology(RELATION_ALL, None, ctypes.byref(size))
    buffer = ctypes.create_string_buffer(size.value)
    if not topology(RELATION_ALL, buffer, ctypes.byref(size)):
        raise ctypes.WinError(ctypes.get_last_error())
    return windows_processor(buffer.raw[:size.value], windows_own_mask(kernel), windows_instruction_sets(kernel))


def windows_own_mask(kernel) -> int:
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    own, machine = ctypes.c_size_t(0), ctypes.c_size_t(0)
    if not kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(), ctypes.byref(own), ctypes.byref(machine)):
        raise ctypes.WinError(ctypes.get_last_error())
    return own.value


def windows_instruction_sets(kernel) -> tuple:
    kernel.GetEnabledXStateFeatures.restype = ctypes.c_uint64
    sets = ((AVX2, bool(kernel.IsProcessorFeaturePresent(WINDOWS_AVX2_FEATURE))),
            (AVX512, bool(kernel.IsProcessorFeaturePresent(WINDOWS_AVX512_FEATURE))),
            (AMX, bool(kernel.GetEnabledXStateFeatures() >> WINDOWS_AMX_STATE_BIT & 1)))
    return sets + (((DOTPROD, True),) if kernel.IsProcessorFeaturePresent(WINDOWS_ARM_DOTPROD_FEATURE) else ())


def mac_number(name: str) -> int | None:
    value, size = ctypes.c_int64(0), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int64))
    failed = ctypes.CDLL(None).sysctlbyname(name.encode(), ctypes.byref(value), ctypes.byref(size), None, ctypes.c_size_t(0))
    return None if failed else value.value


def mac_processor(number=mac_number) -> Processor:
    performance = number("hw.perflevel0.physicalcpu") or number("hw.physicalcpu") or 0
    efficiency = number("hw.perflevel1.physicalcpu") or 0
    cores = (Core(fast=True),) * performance + (Core(fast=False),) * efficiency
    sets = ((AVX2, bool(number(MAC_AVX2))), (AVX512, bool(number(MAC_AVX512))), (AMX, False)) if cores else ()
    sets += ((DOTPROD, True),) if cores and number(MAC_DOTPROD) else ()
    return Processor(MAC, cores, number("hw.logicalcpu") or 0, number("hw.packages") or 0, instruction_sets=sets)


READERS = {LINUX: linux_processor, WINDOWS: read_windows, MAC: mac_processor}


def read_processor(platform: str = sys.platform, readers: dict | None = None) -> Processor:
    system = SYSTEMS.get(platform, "")
    reader = (readers or READERS).get(system)
    if reader is None:
        return Processor(system)
    try:
        return reader()
    except (OSError, ValueError, AttributeError, struct.error) as error:
        log.warning("the processor could not be read (%s: %s); models keep the runtime's own thread counts",
                    type(error).__name__, error)
        return Processor(system)


def choose_threads(processor: Processor) -> ThreadChoice:
    if not processor.cores:
        return ThreadChoice(UNREADABLE)
    fast = processor.within_limit(processor.performance_cores or len(processor.cores))
    leaves_one_free = fast >= CORES_THAT_LEAVE_ONE_FREE
    threads = fast - 1 if leaves_one_free else fast
    prompt_threads = processor.within_limit(len(processor.cores))
    everything, performance = processor.cpus(), processor.cpus(fast_only=True)
    can_bind = (processor.is_hybrid and threads > 1 and processor.system in BINDING_SYSTEMS and bool(everything)
                and max(everything) < MOST_BINDABLE_CPUS)
    kind = "performance cores" if processor.is_hybrid else "cores"
    limited = f" within a limit of {processor.cpu_limit} CPUs" if processor.cpu_limit is not None else ""
    why = (f"{fast} usable {kind}{limited}{', one left free' if leaves_one_free else ''}; prompts use {prompt_threads} cores"
           f"{', generation is bound to the performance cores' if can_bind else ''}")
    return ThreadChoice(why, threads, prompt_threads, performance if can_bind else (), everything if can_bind else ())


def names_a_flag(extra_args: list, flags) -> bool:
    return any(str(item).partition("=")[0] in flags for item in extra_args)


def threads_for_load(processor: Processor, run: dict, extra_args: list, runner_binary: str,
                     uses_processor: Callable[[], bool]) -> ThreadChoice:
    if "threads" in run or names_a_flag(extra_args, THREAD_FLAGS) or os.environ.get(THREADS_VARIABLE):
        return ThreadChoice(SET_BY_HAND)
    if not runs_a_pinned_release(runner_binary):
        return ThreadChoice(OTHER_RUNTIME)
    if not uses_processor():
        return ThreadChoice(NOT_ON_THE_PROCESSOR)
    places_threads = "numa" in run or names_a_flag(extra_args, {NUMA_FLAG}) or bool(os.environ.get(NUMA_VARIABLE))
    if places_threads:
        return choose_threads(without_cpu_numbers(processor))
    return choose_threads(processor)


def without_cpu_numbers(processor: Processor) -> Processor:
    return Processor(processor.system, tuple(Core((), core.socket, core.fast) for core in processor.cores), processor.logical,
                     processor.sockets, processor.cpu_limit, processor.instruction_sets, processor.kinds_known)


def library_in(text: str) -> str:
    found = CPU_LIBRARY.search(text)
    return found.group(1).lower() if found else ""


def windows_module_names(pid: int) -> str:
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel.K32EnumProcessModulesEx.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
                                               ctypes.c_uint32]
    kernel.K32GetModuleBaseNameW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
    process = kernel.OpenProcess(WINDOWS_READ_PROCESS, False, pid)
    if not process:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        modules, needed = (ctypes.c_void_p * MOST_WINDOWS_MODULES)(), ctypes.c_uint32(0)
        if not kernel.K32EnumProcessModulesEx(process, modules, ctypes.sizeof(modules), ctypes.byref(needed), WINDOWS_ALL_MODULES):
            raise ctypes.WinError(ctypes.get_last_error())
        name, names = ctypes.create_unicode_buffer(LONGEST_MODULE_NAME), []
        for module in modules[:needed.value // ctypes.sizeof(ctypes.c_void_p)]:
            if kernel.K32GetModuleBaseNameW(process, module, name, LONGEST_MODULE_NAME):
                names.append(name.value)
        return "\n".join(names)
    finally:
        kernel.CloseHandle(process)


def linux_module_names(pid: int, proc: Path = Path("/proc")) -> str:
    return (proc / str(pid) / "maps").read_text()


def loaded_cpu_library(pid: int, platform: str = sys.platform) -> str:
    readers = {LINUX: linux_module_names, WINDOWS: windows_module_names}
    reader = readers.get(SYSTEMS.get(platform, ""))
    try:
        return library_in(reader(pid)) if reader else ""
    except (OSError, ValueError, AttributeError) as error:
        log.debug("could not read which processor library process %d loaded: %s", pid, error)
        return ""


def cpu_load_choice(processor: Processor, runner_binary: str) -> ThreadChoice:
    return threads_for_load(processor, {}, [], runner_binary, lambda: True)


def summary(processor: Processor, choice: ThreadChoice | None = None) -> str:
    if not processor.cores:
        return UNREADABLE
    sets = [name for name, present in processor.instruction_sets if present]
    choice = choice or choose_threads(processor)
    given = (f"generate with {choice.threads} threads and read prompts with {choice.prompt_threads} ({choice.why})"
             if choice.threads else f": {choice.why}")
    kinds = (f"{processor.performance_cores} performance, {processor.efficiency_cores} efficiency" if processor.kinds_known
             else "which are performance cores is unknown")
    return (f"{len(processor.cores)} usable cores ({kinds}), {processor.logical} logical CPUs, sockets: {processor.sockets}, "
            f"instruction sets: {', '.join(sets) or 'none of ' + ', '.join(INSTRUCTION_SETS)}; models on the processor"
            f"{' ' if choice.threads else ''}{given}")
