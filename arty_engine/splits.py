import json
import logging
import re
import threading
from pathlib import Path

from .tuning import write_json

log = logging.getLogger("arty-engine.splits")

PLAIN_LACK = (r"out.?of[\w ]*(?:memory|vram)|(?<![a-z])oom(?![a-z])|(?:not enough|insufficient)[\w ]* (?:memory|vram|room|space)\b"
              r"|(?:\bnot|\bcannot|n't) fit\b|\btoo (?:large|big)\b")
PLAIN_REFUSAL = (r"unsupported|incompatible|\bnot (?:yet )?(?:supported|implemented|compatible)\b|\bnot support\b"
                 r"|\bnot available with\b|\bcannot be (?:used|combined)\b")
ABOUT_MEMORY = r"\bmemory\b(?! types?\b)|alloc|vram"
REFUSING_LINE = re.compile(rf"(?!.*(?:{PLAIN_LACK}))(?=.*split)(?=.*(?:cache|kv))(?=.*(?:\bnot\b|unsupported|incompatible|cannot))"
                           rf"(?:(?=.*(?:{PLAIN_REFUSAL}))|(?!.*(?:{ABOUT_MEMORY})))", re.IGNORECASE)


def says_it_refuses(runtime_log: str) -> bool:
    return any(REFUSING_LINE.match(line) for line in runtime_log.splitlines())


class SplitRefusals:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.refused = self._read()

    def _read(self) -> set[tuple]:
        try:
            entries = json.loads(self.path.read_text())["refused"]
            if not all(isinstance(entry, list) and all(isinstance(part, str) for part in entry) for entry in entries):
                raise ValueError("an entry is not a list of texts")
            return {tuple(entry) for entry in entries}
        except FileNotFoundError:
            return set()
        except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
            log.warning("could not read the refused splits in %s (%s); starting with none", self.path, error)
            return set()

    def holds(self, runtime: str, mode: str, cache_types: list[str]) -> bool:
        with self.lock:
            return (runtime, mode, *cache_types) in self.refused

    def note(self, runtime: str, mode: str, cache_types: list[str]) -> None:
        with self.lock:
            self.refused.add((runtime, mode, *cache_types))
            try:
                write_json(self.path, {"refused": sorted(self.refused)})
            except OSError as error:
                log.warning("could not write the refused splits to %s (%s); they are known until the engine stops", self.path, error)
