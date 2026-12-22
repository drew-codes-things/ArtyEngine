import json
import logging
import os
import re
import statistics
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .processor import names_a_flag
from .runtime import runs_a_pinned_release
from .scrub import LIBRARY_WORD

log = logging.getLogger("arty-engine.loadmode")

MAPPED, DIRECT, LOCKED = "mmap", "dio", "mmap+mlock"
SSD, HDD, NETWORK, UNKNOWN_KIND = "ssd", "hdd", "network", "unknown"
TIMEABLE_KINDS = (SSD, HDD)
DIRECT_FILESYSTEMS = ("ext4", "xfs", "btrfs", "f2fs")
LOCAL_FILESYSTEMS = (*DIRECT_FILESYSTEMS, "ext2", "ext3")
NETWORK_FILESYSTEMS = ("nfs", "nfs4", "cifs", "smb3", "smbfs", "9p", "ceph", "glusterfs", "fuse.sshfs")
MOUNT_TABLE = "proc/self/mountinfo"
ROTATIONAL = "queue/rotational"
MOUNT_ESCAPE = re.compile(r"\\([0-7]{3})")
LOCK_RESERVE_MB = 2048
MOST_OF_FREE_RAM_TO_LOCK = 0.5
WORTHWHILE_GAIN = 0.95
MIB = 1024 * 1024
NO_LOCK_LIMIT = -1
KEPT_TIMES = 20
KEPT_TESTS = 200
LONGEST_LOAD_SECONDS = 365 * 24 * 3600
TIMED_MODES = (MAPPED, DIRECT, LOCKED)
LOCK_FAILED = "failed to mlock"
LOAD_FLAGS = frozenset({"-lm", "--load-mode", "--mlock", "--mmap", "--no-mmap", "-dio", "--direct-io", "-ndio", "--no-direct-io"})
LOAD_MODE_VARIABLE = f"{LIBRARY_WORD.upper()}_ARG_LOAD_MODE"
RUNTIME_DEFAULT = "the runtime's own default stays"
SET_BY_HAND = "the load mode is set by hand"
OTHER_RUNTIME = f"the runtime is not a release this engine pins, so {RUNTIME_DEFAULT}"
ON_WORKERS = f"the model is spread over rpc workers, so {RUNTIME_DEFAULT}"
NOT_TIMED = f"no timed load is recorded for this file on this disk with this runtime, so {RUNTIME_DEFAULT}"
UNKNOWN_DISK = f"the disk the model is on could not be told, so {RUNTIME_DEFAULT}"
CHOICE_FAILED = f"choosing a load mode failed, so {RUNTIME_DEFAULT}; the engine log has the details"
LOCK_REFUSED = "the runtime could not lock it in memory, so it is only memory mapped"
REMEMBERED = "the fastest in the timed load of this file on this disk"
REMEMBERED_WITHOUT_LOCK = "the fastest timed mode that is safe now; there is not enough free memory or lock limit to lock it"


@dataclass(frozen=True)
class LoadChoice:
    why: str
    mode: str = ""


@dataclass(frozen=True)
class Disk:
    kind: str = UNKNOWN_KIND
    filesystem: str = ""
    device: str = ""

    @property
    def is_timeable(self) -> bool:
        return self.kind in TIMEABLE_KINDS

    @property
    def identity(self) -> str:
        return f"{self.filesystem}:{self.device}:{self.kind}"

    def describe(self) -> dict:
        return {"kind": self.kind, "filesystem": self.filesystem or None}


@dataclass(frozen=True)
class Facts:
    key: str
    disk: Disk
    size_mb: int
    ram_free_mb: int | None
    lock_limit_bytes: int | None

    @property
    def can_lock(self) -> bool:
        if self.ram_free_mb is None or self.lock_limit_bytes is None:
            return False
        within_limit = self.lock_limit_bytes == NO_LOCK_LIMIT or self.size_mb * MIB <= self.lock_limit_bytes
        leaves_enough = self.ram_free_mb - self.size_mb >= LOCK_RESERVE_MB
        return within_limit and leaves_enough and self.size_mb <= self.ram_free_mb * MOST_OF_FREE_RAM_TO_LOCK


def unescaped(text: str) -> str:
    return MOUNT_ESCAPE.sub(lambda found: chr(int(found.group(1), 8)), text)


def mount_holding(path: str, table: str) -> tuple[str, str, str] | None:
    best, longest = None, -1
    for line in table.splitlines():
        before, separator, after = line.partition(" - ")
        fields, described = before.split(), after.split()
        if not separator or len(fields) < 5 or len(described) < 2:
            continue
        point = unescaped(fields[4])
        holds = path == point or path.startswith(point.rstrip("/") + "/")
        if holds and len(point) >= longest:
            best, longest = (described[0], unescaped(described[1]), fields[2]), len(point)
    return best


def rotational_flag(sys_folder: Path, device_numbers: str, source: str) -> str:
    candidates = [sys_folder / "dev" / "block" / device_numbers]
    if source.startswith("/dev/"):
        candidates.append(sys_folder / "class" / "block" / Path(source).name)
    for candidate in candidates:
        try:
            device = candidate.resolve()
            for folder in (device, device.parent):
                if (folder / ROTATIONAL).is_file():
                    return (folder / ROTATIONAL).read_text().strip()
        except OSError:
            continue
    return ""


def disk_of(path: Path, root: Path = Path("/"), real_path: Callable[[Path], str] = os.path.realpath) -> Disk:
    try:
        found = mount_holding(Path(real_path(path)).as_posix(), (root / MOUNT_TABLE).read_text())
    except (OSError, ValueError):
        return Disk()
    if found is None:
        return Disk()
    filesystem, source, device_numbers = found
    if filesystem in NETWORK_FILESYSTEMS:
        return Disk(NETWORK, filesystem, source)
    if filesystem not in LOCAL_FILESYSTEMS:
        return Disk(UNKNOWN_KIND, filesystem, source)
    flag = rotational_flag(root / "sys", device_numbers, source)
    return Disk({"0": SSD, "1": HDD}.get(flag, UNKNOWN_KIND), filesystem, source)


def lock_limit_bytes() -> int | None:
    try:
        import resource
    except ImportError:
        return None
    soft, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    return NO_LOCK_LIMIT if soft == resource.RLIM_INFINITY else soft


def drop_from_cache(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(descriptor)


def read_facts(files: list[Path], disk_reader, ram_free_mb: int | None, lock_limit: int | None,
               runtime: str) -> Facts | None:
    try:
        stats = [path.stat() for path in files]
    except OSError:
        return None
    disk = disk_reader(files[0])
    if not disk.is_timeable:
        return None
    names = "|".join(f"{path}|{found.st_size}|{found.st_mtime_ns}" for path, found in zip(files, stats))
    size_mb = -(-sum(found.st_size for found in stats) // MIB)
    return Facts(f"{names}|{disk.identity}|{runtime}", disk, size_mb, ram_free_mb, lock_limit)


def runtime_identity(name: str, runner_binary: str) -> str:
    return f"runtime {name}:{Path(runner_binary).resolve().parent.name}"


def allowed_modes(facts: Facts) -> list[str]:
    modes = [MAPPED]
    if facts.disk.filesystem in DIRECT_FILESYSTEMS:
        modes.append(DIRECT)
    if facts.can_lock:
        modes.append(LOCKED)
    return modes


def fastest(timed: dict, allowed: list[str]) -> str:
    best = ""
    for mode in allowed:
        if mode in timed and (not best or timed[mode] < timed[best] * WORTHWHILE_GAIN):
            best = mode
    return best


def hand_set_or_unknown(run: dict, extra_args: list, runner_binary: str, uses_workers: bool) -> str:
    if "load_mode" in run or names_a_flag(extra_args, LOAD_FLAGS) or os.environ.get(LOAD_MODE_VARIABLE):
        return SET_BY_HAND
    if not runs_a_pinned_release(runner_binary):
        return OTHER_RUNTIME
    return ON_WORKERS if uses_workers else ""


def remembered_choice(records: "LoadRecords", facts: Facts | None) -> LoadChoice:
    if facts is None:
        return LoadChoice(UNKNOWN_DISK)
    timed = records.timed(facts.key)
    mode = fastest(timed, allowed_modes(facts))
    if not mode:
        return LoadChoice(NOT_TIMED)
    unsafe_to_lock = LOCKED in timed and not facts.can_lock
    return LoadChoice(REMEMBERED_WITHOUT_LOCK if unsafe_to_lock else REMEMBERED, mode)


def is_seconds(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= LONGEST_LOAD_SECONDS


def is_list_of_seconds(value) -> bool:
    return isinstance(value, list) and all(is_seconds(item) for item in value)


def is_timed_test(entry) -> bool:
    return isinstance(entry, dict) and all(mode in TIMED_MODES and is_seconds(seconds) for mode, seconds in entry.items())


def is_model_times(entry) -> bool:
    return (isinstance(entry, dict) and all(is_list_of_seconds(entry.get(kind, [])) for kind in ("loads", "swaps"))
            and all(isinstance(entry.get(text, ""), str) for text in ("mode", "why")))


class LoadRecords:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.tests, self.models = self._read()

    def _read(self) -> tuple[dict, dict]:
        try:
            saved = json.loads(self.path.read_text())
            if not isinstance(saved, dict):
                raise ValueError("it is not an object")
        except FileNotFoundError:
            return {}, {}
        except (OSError, ValueError, RecursionError) as error:
            log.warning("could not read the saved load times in %s (%s); starting with none", self.path, error)
            return {}, {}
        return self._sound_entries(saved, "tests", is_timed_test), self._sound_entries(saved, "models", is_model_times)

    def _sound_entries(self, saved: dict, section: str, is_sound: Callable[[object], bool]) -> dict:
        entries = saved.get(section, {})
        if not isinstance(entries, dict):
            log.warning("%s in %s is not an object; starting with none", section, self.path)
            return {}
        sound = {}
        for name, entry in entries.items():
            if is_sound(entry):
                sound[name] = entry
            else:
                log.warning("dropped the saved load times of %r in %s of %s: they are not valid", name, section, self.path)
        return sound

    def _write(self) -> None:
        temporary = self.path.with_name(self.path.name + ".partial")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps({"tests": self.tests, "models": self.models}))
            temporary.replace(self.path)
        except OSError as error:
            log.warning("could not save the load times to %s: %s", self.path, error)

    @property
    def has_tests(self) -> bool:
        with self.lock:
            return bool(self.tests)

    def timed(self, key: str) -> dict:
        with self.lock:
            return dict(self.tests.get(key, {}))

    def note_test(self, key: str, seconds_by_mode: dict) -> None:
        with self.lock:
            self.tests.pop(key, None)
            self.tests[key] = dict(seconds_by_mode)
            for oldest in list(self.tests)[:-KEPT_TESTS]:
                del self.tests[oldest]
            self._write()

    def forget_mode(self, key: str, mode: str) -> None:
        with self.lock:
            if self.tests.get(key, {}).pop(mode, None) is not None:
                self._write()

    def note_load(self, name: str, seconds: float, swap_seconds: float | None, choice: LoadChoice) -> None:
        with self.lock:
            entry = self.models.setdefault(name, {})
            entry["loads"] = [*entry.get("loads", []), round(seconds, 3)][-KEPT_TIMES:]
            if swap_seconds is not None:
                entry["swaps"] = [*entry.get("swaps", []), round(swap_seconds, 3)][-KEPT_TIMES:]
            entry["mode"], entry["why"] = choice.mode, choice.why
            self._write()

    def describe(self) -> dict:
        with self.lock:
            return {name: {**times_of("load", entry.get("loads")), **times_of("swap", entry.get("swaps")),
                           "load_mode": entry.get("mode") or None, "why": entry.get("why", "")}
                    for name, entry in self.models.items()}


def times_of(kind: str, seconds: list | None) -> dict:
    return {f"last_{kind}_seconds": seconds[-1] if seconds else None,
            f"typical_{kind}_seconds": round(statistics.median(seconds), 3) if seconds else None}
