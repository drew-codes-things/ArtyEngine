import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .config import Runtime
from .guessahead import installed_server
from .runtimequestion import ask_runtime

KNOWN_OPTIONS: tuple[str, ...] = ("--moe-cache-mib",)
HELP_QUESTION = "--help"
HELP_TIMEOUT_SECONDS = 10
MOST_HELP_BYTES = 1_048_576
FAILURE_KEPT_SECONDS = 600
CANNOT = "this runtime has no option this engine knows for keeping often used experts on the card"
NOT_INSTALLED = "the runtime is not installed where it is configured"
NOT_READ = "the runtime's options have not been read since it was installed or changed; the next load reads them"


def options_listed_on(line: str) -> list[str]:
    listed = []
    for word in line.replace(",", " ").replace("=", " ").split():
        if not word.startswith("-"):
            break
        listed.append(word)
    return listed


def known_option_in(help_text: str) -> str:
    listed = {option for line in help_text.splitlines() for option in options_listed_on(line)}
    return next((option for option in KNOWN_OPTIONS if option in listed), "")


@dataclass(frozen=True)
class HelpRead:
    stamp: list[int]
    option: str
    problem: str
    read_at: float

    @property
    def is_settled(self) -> bool:
        return not self.problem or time.monotonic() - self.read_at < FAILURE_KEPT_SECONDS

    @property
    def answer(self) -> tuple[str, str]:
        return self.option, self.problem or ("" if self.option else CANNOT)


class ExpertCacheOptions:
    def __init__(self, backend_name: str):
        self.backend_name = backend_name
        self.asking: defaultdict[str, threading.Lock] = defaultdict(threading.Lock)
        self.found: dict[str, HelpRead] = {}

    def option_of(self, runtime: Runtime, folders: list[str]) -> tuple[str, str]:
        installed = installed_server(runtime) if KNOWN_OPTIONS else None
        if installed:
            binary, stamped = installed
            if not self._is_settled(binary, stamped):
                with self.asking[str(binary)]:
                    if not self._is_settled(binary, stamped):
                        self.found[str(binary)] = HelpRead(stamped, *self._ask(binary, folders), time.monotonic())
        return self.remembered(runtime)

    def remembered(self, runtime: Runtime) -> tuple[str, str]:
        if not KNOWN_OPTIONS:
            return "", CANNOT
        installed = installed_server(runtime)
        if installed is None:
            return "", NOT_INSTALLED
        read = self._read_of(*installed)
        return read.answer if read else ("", NOT_READ)

    def _read_of(self, binary: Path, stamped: list[int]) -> HelpRead | None:
        read = self.found.get(str(binary))
        return read if read and read.stamp == stamped else None

    def _is_settled(self, binary: Path, stamped: list[int]) -> bool:
        read = self._read_of(binary, stamped)
        return read is not None and read.is_settled

    def _ask(self, binary: Path, folders: list[str]) -> tuple[str, str]:
        answer = ask_runtime(binary, HELP_QUESTION, folders, self.backend_name, HELP_TIMEOUT_SECONDS, MOST_HELP_BYTES)
        problem = answer.problem or (f"it ended with code {answer.code}" if answer.code else "")
        if problem:
            return "", f"the runtime was asked for its options, but {problem}"
        return known_option_in(answer.text), ""
