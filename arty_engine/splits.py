import json
import logging
import re
import threading
from collections.abc import Iterator
from pathlib import Path

from .model_settings import SPLIT_MODE
from .tuning import CACHE_TYPE, EXPERT_CACHE, write_json

log = logging.getLogger("arty-engine.splits")

REFUSED_PARTS = "refused_parts"
SAVED_WITHOUT_THE_PART = "refused"

LINES_AROUND = 2
PROGRESS_LINE = re.compile(r"^[ \t]*\.{3,}[ \t\r]*$", re.MULTILINE)
SPEAKS_OF_ROOM = re.compile(r"(?<!init_)memory|mem\b|vram|\bram\b|alloc|reserv|buffer|\bsize[ds]?\b|bytes?\b|\d\s*[kmgt]i?b\b|out.?of"
                            r"|(?<![a-z])oom(?![a-z])|\brooms?\b|\bspace\b|\bfit(?:s|ted|ting)?\b|\bcapacity\b|\bfull\b|enough|insufficient"
                            r"|\bexceed|\btoo (?:large|big|small|little|much|many)\b", re.IGNORECASE)
PLAIN_REFUSAL = re.compile(r"unsupported|incompatible|mutually exclusive|\bunknown (?:split|cache|kv|moe|expert)"
                           r"|(?:\bnot|n['\u2019]t) (?:(?:yet )?(?:supported|implemented|compatible|allowed|known)|support)\b"
                           r"|(?:\bnot|n['\u2019]t) (?:work|available) with\b"
                           r"|\bcan(?:not|['\u2019]t) be (?:used|combined) (?:with|together|in)\b"
                           r"|\bonly (?:supported|available|implemented) with\b"
                           r"|\b(?:requires?|needs?) (?:--)?split", re.IGNORECASE)
NAMES_EXPERT_CACHE = re.compile(r"(?:(?<![a-z])moe|experts?)[ _-](?:(?!kv)\w+[ _-])?cache|(?<!kv )\bcache (?:for|of) [\w ]*experts", re.IGNORECASE)
NAMES_KV_CACHE = re.compile(r"kv|cache.*(?:type|quanti)|(?:type|quanti).*cache", re.IGNORECASE)
NAMES_ANOTHER_CACHE = re.compile(r"unified|offload|shift|reuse|prompt", re.IGNORECASE)
NAMES_SPLIT_MODE = re.compile(r"split[ _-]?mode", re.IGNORECASE)
NAMES_A_CONDITION = re.compile(r"cache|kv|\b(?:with|without|when|while|unless|if|and|together|only|requires?|needs?|devices?|gpus?|cards?"
                               r"|(?:this|the) model)\b", re.IGNORECASE)
NAMES_A_KIND_OF_MODEL = re.compile(r"\b(?:arch(?:itectures?)?|models?|mixtures?)\b", re.IGNORECASE)


def part_refused_on(line: str) -> str:
    if not NAMES_SPLIT_MODE.search(line) or not PLAIN_REFUSAL.search(line):
        return ""
    if NAMES_EXPERT_CACHE.search(line):
        return EXPERT_CACHE
    if NAMES_KV_CACHE.search(line) and not NAMES_ANOTHER_CACHE.search(line):
        return CACHE_TYPE
    return "" if NAMES_A_CONDITION.search(line) else SPLIT_MODE


def messages_in(runtime_log: str) -> Iterator[tuple[str, str]]:
    for stretch in PROGRESS_LINE.split(runtime_log):
        lines = [line for line in stretch.splitlines() if line.strip()]
        for position, line in enumerate(lines):
            yield line, "\n".join(lines[max(position - LINES_AROUND, 0):position + LINES_AROUND + 1])


def clear_refusals(runtime_log: str) -> list[tuple[str, str]]:
    return [(part_refused_on(line), line) for line, message in messages_in(runtime_log) if not SPEAKS_OF_ROOM.search(message)]


def refused_part(runtime_log: str) -> str:
    refused = {part for part, _ in clear_refusals(runtime_log)}
    return next((part for part in (EXPERT_CACHE, CACHE_TYPE, SPLIT_MODE) if part in refused), "")


def names_one_kind_of_model(runtime_log: str, part: str, architecture: str) -> bool:
    named = re.compile(rf"(?<![a-z0-9]){re.escape(architecture)}(?![a-z0-9])", re.IGNORECASE) if architecture else NAMES_A_KIND_OF_MODEL
    return all(NAMES_A_KIND_OF_MODEL.search(line) or named.search(line)
               for refused, line in clear_refusals(runtime_log) if refused == part)


class SplitRefusals:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.refused = self._read()
        self.extra_args_refused_in_this_run: set[tuple] = set()

    def _read(self) -> set[tuple]:
        try:
            saved = json.loads(self.path.read_text())
            if SAVED_WITHOUT_THE_PART in saved and REFUSED_PARTS not in saved:
                log.info("%s is from an earlier version that could save a wrong reason; the splits are asked again", self.path)
                return set()
            entries = saved[REFUSED_PARTS]
            if not all(isinstance(entry, list) and all(isinstance(part, str) for part in entry) for entry in entries):
                raise ValueError("an entry is not a list of texts")
            return {tuple(entry) for entry in entries}
        except FileNotFoundError:
            return set()
        except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
            log.warning("could not read the refused splits in %s (%s); starting with none", self.path, error)
            return set()

    def holds(self, runtime: str, mode: str, details: list[str], part: str = CACHE_TYPE) -> bool:
        with self.lock:
            return (runtime, mode, part, *details) in self.refused

    def refuses_extra_args(self, runtime: str, mode: str, architecture: str, extra_args: list) -> bool:
        with self.lock:
            return (runtime, mode, architecture, *map(str, extra_args)) in self.extra_args_refused_in_this_run

    def note_extra_args(self, runtime: str, mode: str, architecture: str, extra_args: list) -> None:
        with self.lock:
            self.extra_args_refused_in_this_run.add((runtime, mode, architecture, *map(str, extra_args)))

    def note(self, runtime: str, mode: str, details: list[str], part: str = CACHE_TYPE) -> None:
        with self.lock:
            self.refused.add((runtime, mode, part, *details))
            try:
                write_json(self.path, {REFUSED_PARTS: sorted(self.refused)})
            except OSError as error:
                log.warning("could not write the refused splits to %s (%s); they are known until the engine stops", self.path, error)
