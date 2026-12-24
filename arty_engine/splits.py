import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import NamedTuple

from .model_settings import KV_CACHE_TYPES, SPLIT_MODE
from .tuning import CACHE_TYPE, EXPERT_CACHE, write_json

log = logging.getLogger("arty-engine.splits")

REFUSED_PARTS = "refused_parts"
SAVED_WITHOUT_THE_PART = "refused"

MOST_BYTES_READ = 64 * 1024
CUT_OFF = "cut off here, loading may have begun: "
LINES_AROUND = 2
PROGRESS_LINE = re.compile(r"^[ \t]*\.{3,}[ \t\r]*$", re.MULTILINE)
LOG_START = re.compile(r"^(?:\d+(?:\.\d+)+ )?(?:[DIWE] )?")
REFUSES_AN_ARGUMENT = re.compile(r"^error: .*--split-mode\b", re.IGNORECASE)
SPEAKS_OF_LOADING = re.compile(r"^(?!load_backend:).*(?:load|alloc|buffer size)", re.IGNORECASE)
WORD_OR_SIGN = re.compile(r"[\w'\u2019-]+|[^\s\w'\u2019:;,.\"()`-]")
QUOTES_AND_DASHES = "'\u2019-"
BETWEEN_PARTS_OF_A_WORD = re.compile(r"[_-]")
WORDS_OF_A_REFUSAL = frozenset("""
    a again allowed an and arch are architecture architectures available backend be both build by cache can't cannot combined compatible context
    create does doesn't error exclusive exiting expert experts failed for from implemented in incompatible init is isn't k known kv layer load
    loading main mixture mode model models modes moe mutually need needs not of often only option quantization quantized require requires row
    runtime simultaneous split started stopped support supported tensor the this to together type types unknown unsupported use used v weight
    weights with work yet init_memory moe-cache-mib
    """.split()).union(KV_CACHE_TYPES)
PLAIN_REFUSAL = re.compile(r"unsupported|incompatible|mutually exclusive|\bunknown (?:split|cache|kv|moe|expert)"
                           r"|(?:\bnot|n['\u2019]t) (?:(?:yet )?(?:supported|implemented|compatible|allowed|known)|support)\b"
                           r"|(?:\bnot|n['\u2019]t) (?:work|available) with\b"
                           r"|\bcan(?:not|['\u2019]t) be (?:used|combined) (?:with|together|in)\b"
                           r"|\bonly (?:supported|available|implemented) with\b"
                           r"|\b(?:requires?|needs?) (?:--)?split", re.IGNORECASE)
NAMES_EXPERT_CACHE = re.compile(r"(?:(?<![a-z])moe|experts?)[ _-](?:(?!kv)\w{1,32}[ _-])?cache|(?<!kv )\bcache (?:for|of) [\w ]{0,64}experts", re.IGNORECASE)
NAMES_KV_CACHE = re.compile(r"kv|^(?=.*cache).*(?:type|quanti)", re.IGNORECASE)
NAMES_ANOTHER_CACHE = re.compile(r"unified|offload|shift|reuse|prompt", re.IGNORECASE)
NAMES_SPLIT_MODE = re.compile(r"split[ _-]?mode", re.IGNORECASE)
NAMES_A_CONDITION = re.compile(r"cache|kv|\b(?:with|without|when|while|unless|if|and|together|only|requires?|needs?|devices?|gpus?|cards?"
                               r"|(?:this|the) model)\b", re.IGNORECASE)
NAMES_A_KIND_OF_MODEL = re.compile(r"\b(?:arch(?:itectures?)?|models?|mixtures?)\b", re.IGNORECASE)


def last_part_of(log_path: Path, offset: int) -> str:
    try:
        with open(log_path, "rb") as handle:
            start = max(offset, handle.seek(0, os.SEEK_END) - MOST_BYTES_READ)
            handle.seek(start)
            text = handle.read(MOST_BYTES_READ).decode("utf-8", errors="replace")
    except OSError:
        return ""
    return f"{CUT_OFF}{text}" if start > offset else text


def part_refused_on(line: str) -> str:
    if not NAMES_SPLIT_MODE.search(line) or not PLAIN_REFUSAL.search(line):
        return ""
    if NAMES_EXPERT_CACHE.search(line):
        return EXPERT_CACHE
    if NAMES_KV_CACHE.search(line) and not NAMES_ANOTHER_CACHE.search(line):
        return CACHE_TYPE
    return "" if NAMES_A_CONDITION.search(line) else SPLIT_MODE


def is_known(word: str, architecture: str) -> bool:
    return word in WORDS_OF_A_REFUSAL or word == architecture.lower() or all(
        not part or part in WORDS_OF_A_REFUSAL for part in BETWEEN_PARTS_OF_A_WORD.split(word))


def speaks_only_of_a_refusal(line: str, architecture: str) -> bool:
    words = (word.strip(QUOTES_AND_DASHES).replace("\u2019", "'") for word in WORD_OR_SIGN.findall(line.lower()))
    return all(is_known(word, architecture) for word in words)


def clear_refusals(runtime_log: str, architecture: str = "") -> list[tuple[str, str]]:
    found = []
    loading_began = False
    for stretch in PROGRESS_LINE.split(runtime_log):
        lines = [LOG_START.sub("", line) for line in stretch.splitlines() if line.strip()]
        is_clear = [speaks_only_of_a_refusal(line, architecture) for line in lines]
        for position, line in enumerate(lines):
            loading_began = loading_began or bool(SPEAKS_OF_LOADING.search(line))
            of_the_arguments = is_clear[position] and not loading_began and REFUSES_AN_ARGUMENT.search(line)
            if of_the_arguments or all(is_clear[max(position - LINES_AROUND, 0):position + LINES_AROUND + 1]):
                found.append((part_refused_on(line), line))
        loading_began = True
    return found


class Refusal(NamedTuple):
    part: str
    names_one_kind_of_model: bool


def refusal_in(runtime_log: str, architecture: str = "") -> Refusal | None:
    refusals = clear_refusals(runtime_log, architecture)
    for part in (EXPERT_CACHE, CACHE_TYPE, SPLIT_MODE):
        if lines := [line for refused, line in refusals if refused == part]:
            return Refusal(part, all(names_a_kind_of_model(line, architecture) for line in lines))
    return None


def names_a_kind_of_model(line: str, architecture: str) -> bool:
    if NAMES_A_KIND_OF_MODEL.search(line):
        return True
    return bool(architecture and re.search(rf"(?<![a-z0-9]){re.escape(architecture)}(?![a-z0-9])", line, re.IGNORECASE))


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
