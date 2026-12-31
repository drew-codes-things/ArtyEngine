import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arty_engine import gpu
from arty_engine.keys import KEY_VARIABLE, client_headers

MARK = "ARTY_BENCH_SESSION"
SLICE_COMMAND_FD = "SLICE_COMMAND_FD"
PROCESSES = Path("/proc")
KILL_SECONDS = 15
KILL_POLL_SECONDS = 0.1
LIVE_TIMEOUT_SECONDS = 10
RELEASE_SECONDS = 30
RELEASE_POLL_SECONDS = 1
RELEASE_TOLERANCE_MB = 200
START_C = 60
UNKNOWN_USE = "so nobody can tell whether it is in use"


def own_environment(token: str) -> dict:
    kept = {name: value for name, value in os.environ.items() if name not in (KEY_VARIABLE, "ARTY_ENGINE_CONFIG")}
    return {**kept, MARK: token, "PYTHONDONTWRITEBYTECODE": "1"}


def own_processes(token: str) -> list[int]:
    mark, found = f"{MARK}={token}".encode(), []
    for folder in PROCESSES.glob("[0-9]*"):
        try:
            if mark in (folder / "environ").read_bytes().split(b"\0"):
                found.append(int(folder.name))
        except OSError:
            continue
    return found


def kill_own_processes(token: str, children: tuple = ()) -> list[int]:
    ends = time.monotonic() + KILL_SECONDS
    while (left := own_processes(token)) and time.monotonic() < ends:
        for pid in left:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                continue
        time.sleep(KILL_POLL_SECONDS)
        for child in children:
            child.poll()
    return left


def pipe_of_the_slice() -> tuple:
    try:
        held = int(os.environ.get(SLICE_COMMAND_FD, ""))
        return (held,) if stat.S_ISFIFO(os.fstat(held).st_mode) else ()
    except (OSError, ValueError, OverflowError):
        return ()


class Guard:
    def __init__(self, token: str):
        self.process = subprocess.Popen([sys.executable, __file__, token], stdin=subprocess.PIPE, start_new_session=True,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, pass_fds=pipe_of_the_slice())

    def dismiss(self) -> None:
        self.process.stdin.close()
        self.process.wait()


@dataclass(frozen=True)
class CardReading:
    total_mb: int
    used_mb: int
    temperature_c: int | None

    @property
    def free_mb(self) -> int:
        return self.total_mb - self.used_mb

    def describe(self) -> dict:
        return {"used_mb": self.used_mb, "free_mb": self.free_mb, "temperature_c": self.temperature_c}


def read_card(backend: str) -> CardReading | None:
    memory = gpu.card_memory(backend)
    if memory is None:
        return None
    temperatures = [card.temperature_c for card in gpu.card_metrics(backend) if card.temperature_c is not None]
    return CardReading(memory.total_mb, memory.used_mb, max(temperatures, default=None))


def use_of_live_service(url: str) -> str:
    request = urllib.request.Request(f"{url}/api/status", headers=client_headers())
    try:
        with urllib.request.urlopen(request, timeout=LIVE_TIMEOUT_SECONDS) as response:
            status = json.loads(response.read())
        requests = sum(status["queue"]["running"].values()) + sum(status["queue"]["waiting"].values())
        loaded = [model["name"] for model in status["loaded"]]
    except urllib.error.HTTPError as error:
        return f"the live service answered {error.code}, {UNKNOWN_USE} (a key goes in {KEY_VARIABLE})"
    except urllib.error.URLError as error:
        return "" if isinstance(error.reason, ConnectionRefusedError) else f"the live service cannot be asked ({error.reason}), {UNKNOWN_USE}"
    except (OSError, ValueError, LookupError, TypeError, AttributeError) as error:
        return f"the live service gave no readable answer ({type(error).__name__}), {UNKNOWN_USE}"
    if requests:
        return f"the live service is in use: {requests} request(s)"
    return f"the live service has {', '.join(loaded)} loaded" if loaded else ""


@dataclass(frozen=True)
class DiskLimit:
    place: Path
    keep_free_mb: int
    name: str


def free_disk_mb(place: Path) -> int:
    there = next(folder for folder in (place, *place.absolute().parents) if folder.exists())
    return shutil.disk_usage(there).free // gpu.MIB


def disk_problem(disks: tuple[DiskLimit, ...]) -> str:
    for disk in disks:
        try:
            free_mb = free_disk_mb(disk.place)
        except OSError as error:
            return f"the disk of {disk.place} cannot be read ({error})"
        if free_mb < disk.keep_free_mb:
            return f"the disk of {disk.place} has {free_mb} MiB free and {disk.keep_free_mb} MiB stay free ({disk.name})"
    return ""


@dataclass(frozen=True)
class Limits:
    backend: str
    live_url: str
    hottest_c: int
    least_free_mb: int
    until: datetime | None = None
    disks: tuple[DiskLimit, ...] = ()
    start_c: int = START_C

    def reason_to_end(self) -> str:
        if self.until and datetime.now() >= self.until:
            return f"it is {self.until:%H:%M}, the time set with --until"
        return self._card_problem(read_card(self.backend)) or disk_problem(self.disks) or use_of_live_service(self.live_url)

    def reason_not_to_start(self) -> str:
        why = self.reason_to_end()
        if why:
            return why
        card = read_card(self.backend)
        if card is None or card.free_mb < self.least_free_mb:
            free = "an unknown amount" if card is None else f"{card.free_mb} MiB"
            holders = ", ".join(str(pid) for pid in gpu.memory_by_process(self.backend)) or "not known"
            return f"the card has {free} free and a step needs {self.least_free_mb} MiB (processes on it: {holders})"
        return ""

    def _card_problem(self, card: CardReading | None) -> str:
        if card is None:
            return "the card cannot be read"
        if card.temperature_c is None:
            return "the temperature of the card cannot be read"
        return f"the card is at {card.temperature_c} C and the limit is {self.hottest_c} C" if card.temperature_c > self.hottest_c else ""


def card_not_released(backend: str, used_before_mb: int) -> str:
    ends = time.monotonic() + RELEASE_SECONDS
    while True:
        card = read_card(backend)
        if card and card.used_mb <= used_before_mb + RELEASE_TOLERANCE_MB:
            return ""
        if time.monotonic() >= ends:
            found = "the card cannot be read" if card is None else f"{card.used_mb} MiB of the card are in use"
            return f"{found}, {used_before_mb} MiB were before the step"
        time.sleep(RELEASE_POLL_SECONDS)


def main() -> None:
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, signal.SIG_IGN)
    sys.stdin.buffer.read()
    kill_own_processes(sys.argv[1])


if __name__ == "__main__":
    main()
