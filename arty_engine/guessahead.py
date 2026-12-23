import json
import logging
import os
import re
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import gpu, loadmode
from .model_settings import GUESS_AHEAD
from .runtime import SERVER, binary_in
from .scrub import LIBRARY_WORD

log = logging.getLogger("arty-engine.guess-ahead")

OFF, ON, AUTO = "off", "on", "auto"
HELP_TIMEOUT_SECONDS = 30
LOOKUP_PREFIX = "ngram-"
PREFERRED_LOOKUPS = ("ngram-mod", "ngram-simple", "ngram-map-k", "ngram-map-k4v", "ngram-cache")
OPTION_LINE = re.compile(r"^(?:-[\w-]+,\s+)*(--[\w-]+)\s+(\S+)")
VALUE_SEPARATORS = re.compile(r"[,|\[\]{}<>()]+")
HAND_SET_FLAGS = ("--spec-", "--draft", "--model-draft", "-md")
HAND_SET_VARIABLES = tuple(f"{LIBRARY_WORD.upper()}_ARG_{name}" for name in ("SPEC", "MODEL_DRAFT"))
READS_PICTURES = "vision"
COMMAND = "arty-engine guess-test"

SET_OFF = "guess_ahead is off for this model"
NOT_FOR_EMBEDDINGS = "an embedding model writes no text, so there is nothing to guess"
SPECULATIVE_WINS = "speculative is set for this model in the config, and what is set by hand wins"
ARGUMENTS_WIN = "a speculation setting in extra_args or the runtime's environment wins"
NOT_MEASURED = "not measured on this machine yet"
NOT_FOR_THE_PROCESSOR = "measured with the card, so it is not used for a load on the processor"
NOT_FOR_PICTURES = "a model that reads pictures would be measured without them, so auto leaves it off"
NO_RUNTIME = "the runtime is not installed where it is configured"
NO_LOOKUP = "this runtime's help lists no lookup in the prompt, so nothing changes"
UNKNOWN_CARD = "the card or a file of the model cannot be told, so a measurement could not be voided when it changes"
SET_ON = "switched on by the guess_ahead setting"
DIFFERED = "the last measurement did not get the same answers with it"
CHANGED_PARTS = {"model": "model", "model_file": "model file", "card": "card", "backend": "card", "runtime": "runtime version"}
START_SETTINGS = "start settings"


@dataclass(frozen=True)
class Guess:
    setting: str = OFF
    why: str = ""
    arguments: tuple = ()

    def describe(self) -> dict:
        return {"setting": self.setting, "on": bool(self.arguments), "why": self.why}


@dataclass(frozen=True)
class Lookup:
    flag: str
    value: str

    @property
    def arguments(self) -> tuple:
        return (self.flag, self.value)


def lookup_in_help(help_text: str) -> Lookup | None:
    for line in help_text.splitlines():
        matched = OPTION_LINE.match(line.strip())
        if not matched:
            continue
        flag, values = matched.groups()
        offered = [value for value in VALUE_SEPARATORS.split(values) if value.startswith(LOOKUP_PREFIX)]
        if offered and VALUE_SEPARATORS.search(values):
            preferred = next((value for value in PREFERRED_LOOKUPS if value in offered), offered[0])
            return Lookup(flag, preferred)
    return None


def read_runtime_help(binary: str, library_path: list) -> str:
    environment = {**os.environ, "LD_LIBRARY_PATH": ":".join(library_path)}
    finished = subprocess.run([binary, "--help"], capture_output=True, text=True, errors="replace", env=environment,
                              timeout=HELP_TIMEOUT_SECONDS, check=True)
    return finished.stdout + finished.stderr


def read_card_names(backend: str) -> list[str]:
    if backend in gpu.NVIDIA_BACKENDS:
        return gpu.nvidia_names()
    if backend in gpu.AMD_BACKENDS:
        return gpu.amd_names()
    return []


def server_file(configured: str) -> Path | None:
    path = Path(configured)
    if path.is_dir():
        return binary_in(path, SERVER)
    return path if path.is_file() else None


def stamp(path: Path) -> list[int]:
    found = path.stat()
    return [found.st_size, found.st_mtime_ns]


def set_by_hand(extra_args: list) -> bool:
    named = any(str(item).startswith(HAND_SET_FLAGS) for item in extra_args)
    return named or any(name.startswith(HAND_SET_VARIABLES) for name in os.environ)


def is_record(entry) -> bool:
    return (isinstance(entry, dict) and isinstance(entry.get("identity"), dict) and isinstance(entry.get("helps"), bool)
            and isinstance(entry.get("why"), str))


class GuessRecords:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.models = self._read()

    def _read(self) -> dict:
        try:
            saved = json.loads(self.path.read_text())
            return {name: entry for name, entry in saved.items() if is_record(entry)}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, AttributeError, RecursionError) as error:
            log.warning("could not read the guessing measurements in %s (%s); starting with none", self.path, error)
            return {}

    def get(self, name: str) -> dict | None:
        with self.lock:
            return self.models.get(name)

    def all(self) -> dict:
        with self.lock:
            return dict(self.models)

    def note(self, name: str, entry: dict) -> None:
        with self.lock:
            self.models[name] = entry
            temporary = self.path.with_name(self.path.name + ".partial")
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                temporary.write_text(json.dumps(self.models))
                temporary.replace(self.path)
            except OSError as error:
                log.warning("could not save the guessing measurements to %s: %s", self.path, error)


class GuessAhead:
    def __init__(self, config, backend, path: Path, start_settings: Callable[[object], str]):
        self.config = config
        self.backend = backend
        self.records = GuessRecords(path)
        self.start_settings = start_settings
        self.read_help: Callable[[str, list], str] = read_runtime_help
        self.read_cards: Callable[[str], list] = read_card_names
        self.lookups: dict = {}
        self.cards: list = []
        self.decisions: dict[str, Guess] = {}

    def choose(self, plan, resolve=None) -> Guess:
        guess = self._decide(plan, resolve)
        self.decisions[plan.model.name] = guess
        return guess

    def _decide(self, plan, resolve) -> Guess:
        setting = plan.settings.get(GUESS_AHEAD, AUTO)
        off = self.ruled_out(plan, setting, resolve)
        if off:
            return Guess(setting, off)
        record = self.records.get(plan.model.name)
        if setting == AUTO:
            if record is None:
                return Guess(setting, f"{NOT_MEASURED}; run {COMMAND} {plan.model.name}")
            if plan.cpu_only and not self.backend.runs_everything_on_the_cpu:
                return Guess(setting, NOT_FOR_THE_PROCESSOR)
        lookup, problem = self.lookup_for(plan)
        if problem:
            return Guess(setting, problem)
        if setting == ON:
            differed = record is not None and record.get("same_text") is False
            return Guess(setting, f"{SET_ON}; {DIFFERED}" if differed else SET_ON, lookup.arguments)
        identity = self.identity(plan)
        if identity is None:
            return Guess(setting, UNKNOWN_CARD)
        changed = sorted({words for part, words in CHANGED_PARTS.items() if record["identity"].get(part) != identity[part]})
        if not changed and record["identity"].get("start") != identity["start"]:
            changed = [START_SETTINGS]
        if changed:
            return Guess(setting, f"the measurement is void because the {' and the '.join(changed)} changed; "
                                  f"run {COMMAND} {plan.model.name}")
        return Guess(setting, record["why"], lookup.arguments if record["helps"] else ())

    def ruled_out(self, plan, setting: str, resolve=None) -> str:
        if setting == OFF:
            return SET_OFF
        if plan.model.is_embedding:
            return NOT_FOR_EMBEDDINGS
        if self.config.speculative_for(plan.model.name, resolve).enabled:
            return SPECULATIVE_WINS
        if set_by_hand(plan.extra_args):
            return ARGUMENTS_WIN
        return NOT_FOR_PICTURES if setting == AUTO and READS_PICTURES in plan.model.capabilities else ""

    def lookup_for(self, plan) -> tuple[Lookup | None, str]:
        try:
            binary = server_file(plan.runtime.runner_binary)
            if binary is None:
                return None, NO_RUNTIME
            key = (str(binary), *stamp(binary))
        except OSError:
            return None, NO_RUNTIME
        if key not in self.lookups:
            self.lookups[key] = self._read_lookup(binary, plan.runtime.library_path)
        found = self.lookups[key]
        return found, "" if found else NO_LOOKUP

    def _read_lookup(self, binary: Path, library_path: list) -> Lookup | None:
        folders = [str(binary.resolve().parent), *library_path]
        try:
            return lookup_in_help(self.read_help(str(binary), folders))
        except (OSError, subprocess.SubprocessError) as error:
            log.warning("could not read the help of %s: %s", binary, error)
            return None

    def identity(self, plan) -> dict | None:
        card = ["processor"] if self.backend.runs_everything_on_the_cpu else self._card_names()
        if not card:
            return None
        try:
            binary = server_file(plan.runtime.runner_binary)
            return {"model": plan.model.load_digest, "model_file": stamp(plan.model.model_path),
                    "card": [*card, plan.settings.get("devices"), plan.settings.get("main_gpu")], "backend": self.backend.name,
                    "runtime": [loadmode.runtime_identity(plan.runtime_name, str(binary)), *stamp(binary)],
                    "start": self.start_settings(plan)}
        except (OSError, TypeError, ValueError):
            return None

    def _card_names(self) -> list:
        if not self.cards:
            self.cards = list(self.read_cards(self.backend.name))
        return self.cards

    def describe(self) -> dict:
        records = self.records.all()
        described = {}
        for name in sorted(set(records) | set(self.decisions)):
            decision = self.decisions.get(name)
            current = decision.describe() if decision else {"setting": None, "on": None, "why": "decided at the next request"}
            described[name] = {**current, "measurement": records.get(name)}
        return described
