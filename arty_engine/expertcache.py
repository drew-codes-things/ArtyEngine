import threading
from pathlib import Path

from .config import Runtime
from .guessahead import installed_server
from .runtimequestion import ask_runtime

KNOWN_OPTIONS: tuple[str, ...] = ("--moe-cache-mib",)
HELP_QUESTION = "--help"
HELP_TIMEOUT_SECONDS = 10
MOST_HELP_BYTES = 1_048_576
CANNOT = "this runtime has no option this engine knows for keeping often used experts on the card"
NOT_INSTALLED = "the runtime is not installed where it is configured"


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


class ExpertCacheOptions:
    def __init__(self, backend_name: str):
        self.backend_name = backend_name
        self.asking = threading.Lock()
        self.found: dict[str, tuple[list[int], str]] = {}

    def option_of(self, runtime: Runtime, folders: list[str]) -> tuple[str, str]:
        if not KNOWN_OPTIONS:
            return "", CANNOT
        installed = installed_server(runtime)
        if installed is None:
            return "", NOT_INSTALLED
        binary, stamped = installed
        with self.asking:
            known_stamp, option = self.found.get(str(binary), (None, ""))
            if known_stamp != stamped:
                option, problem = self._ask(binary, folders)
                if problem:
                    return "", problem
                self.found[str(binary)] = (stamped, option)
        return option, "" if option else CANNOT

    def _ask(self, binary: Path, folders: list[str]) -> tuple[str, str]:
        answer = ask_runtime(binary, HELP_QUESTION, folders, self.backend_name, HELP_TIMEOUT_SECONDS, MOST_HELP_BYTES)
        problem = answer.problem or (f"it ended with code {answer.code}" if answer.code else "")
        if problem:
            return "", f"the runtime was asked for its options, but {problem}"
        return known_option_in(answer.text), ""
