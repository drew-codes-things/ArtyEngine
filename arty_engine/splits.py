import json
import logging
import re
import threading
from pathlib import Path

from .model_settings import SPLIT_MODE
from .tuning import CACHE_TYPE, EXPERT_CACHE, write_json

log = logging.getLogger("arty-engine.splits")

REFUSED_PARTS = "refused_parts"
SAVED_WITHOUT_THE_PART = "refused"

PLAIN_LACK = re.compile(r"out.?of[\w ]*(?:memory|vram)|(?<![a-z])oom(?![a-z])"
                        r"|(?:not enough|insufficient)[\w ]* (?:memory|vram|room|space)\b"
                        r"|(?:\bnot|\bcannot|n['\u2019]t) fit\b|\btoo (?:large|big)\b", re.IGNORECASE)
PLAIN_REFUSAL = re.compile(r"unsupported|incompatible|mutually exclusive"
                           r"|(?:\bnot|n['\u2019]t) (?:(?:yet )?(?:supported|implemented|compatible|allowed)|support|work|available with)\b"
                           r"|\bcan(?:not|['\u2019]t) (?:be )?(?:used?|combined?)\b|\bonly (?:supported|available|implemented) with\b"
                           r"|\b(?:requires?|needs?) (?:--)?split", re.IGNORECASE)
CANNOT_DO = re.compile(r"\bnot\b|\bcannot\b", re.IGNORECASE)
ABOUT_MEMORY = re.compile(r"\bmemory\b(?! types?\b)|alloc|vram|reserv|buffer|\bbytes\b|\d\s*[kmgt]i?b\b", re.IGNORECASE)
NAMES_EXPERT_CACHE = re.compile(r"(?:(?<![a-z])moe|experts?)[ _-](?:(?!kv)\w+[ _-])?cache|(?<!kv )\bcache (?:for|of) [\w ]*experts", re.IGNORECASE)
NAMES_KV_CACHE = re.compile(r"kv|cache.*(?:type|quanti)|(?:type|quanti).*cache", re.IGNORECASE)
NAMES_A_TYPE = re.compile(r"types?\b|quanti", re.IGNORECASE)
NAMES_ANOTHER_CACHE = re.compile(r"unified|offload|shift|reuse|prompt", re.IGNORECASE)
NAMES_SPLIT_MODE = re.compile(r"split[ _-]?mode", re.IGNORECASE)
NAMES_A_CONDITION = re.compile(r"cache|kv|\b(?:with|without|when|while|unless|if|and|together|only|requires?|needs?|devices?|gpus?|cards?"
                               r"|(?:this|the) model)\b", re.IGNORECASE)


def part_refused_on(line: str) -> str:
    if PLAIN_LACK.search(line) or "split" not in line.lower():
        return ""
    is_plain = bool(PLAIN_REFUSAL.search(line))
    if NAMES_EXPERT_CACHE.search(line):
        return EXPERT_CACHE if is_plain else ""
    if NAMES_KV_CACHE.search(line) and not NAMES_ANOTHER_CACHE.search(line):
        cannot_do_a_type = CANNOT_DO.search(line) and NAMES_A_TYPE.search(line) and not ABOUT_MEMORY.search(line)
        return CACHE_TYPE if is_plain or cannot_do_a_type else ""
    return SPLIT_MODE if is_plain and NAMES_SPLIT_MODE.search(line) and not NAMES_A_CONDITION.search(line) else ""


def refused_part(runtime_log: str) -> str:
    refused = {part_refused_on(line) for line in runtime_log.splitlines()}
    return next((part for part in (EXPERT_CACHE, CACHE_TYPE, SPLIT_MODE) if part in refused), "")


class SplitRefusals:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.refused = self._read()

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

    def note(self, runtime: str, mode: str, details: list[str], part: str = CACHE_TYPE) -> None:
        with self.lock:
            self.refused.add((runtime, mode, part, *details))
            try:
                write_json(self.path, {REFUSED_PARTS: sorted(self.refused)})
            except OSError as error:
                log.warning("could not write the refused splits to %s (%s); they are known until the engine stops", self.path, error)
