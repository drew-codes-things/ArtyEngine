import json
import logging
import os
import re
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from . import gpu, loadmode, wsl
from .config import Runtime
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
FLAG_AND_VALUE = 2
COMMAND = "arty-engine guess-test"
LOOKUP_FILE = "guess_lookups.json"

SET_OFF = "guess_ahead is off for this model"
NOT_FOR_EMBEDDINGS = "an embedding model writes no text, so there is nothing to guess"
SPECULATIVE_WINS = "speculative is set for this model in the config, and what is set by hand wins"
ARGUMENTS_WIN = "a speculation setting in extra_args or the runtime's environment wins"
NOT_MEASURED = "not measured on this machine yet"
NOT_FOR_THE_PROCESSOR = "measured with the card, so it is not used for a load on the processor"
NOT_FOR_PICTURES = "a model that reads pictures would be measured without them, so auto leaves it off"
NO_RUNTIME = "the runtime is not installed where it is configured"
NO_LOOKUP = "this runtime's help lists no lookup in the prompt, so nothing changes"
HELP_UNREAD = "the runtime's help has not been read yet or could not be read; the next start of the model looks again"
UNKNOWN_CARD = "the card or a file of the model cannot be told, so a measurement could not be voided when it changes"
SET_ON = "switched on by the guess_ahead setting"
DIFFERED = "the last measurement did not get the same answers with it"
CHANGED_PARTS = {"model": "model", "model_file": "model file", "card": "card", "backend": "card", "runtime": "runtime version"}
START_SETTINGS = "start settings"
DECIDED_LATER = "decided at the next start"


@dataclass(frozen=True)
class Guess:
    setting: str = OFF
    why: str = ""
    arguments: tuple = ()
    is_settled: bool = False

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


def read_runtime_help(binary: str, library_path: list, backend: str = "") -> str:
    environment = wsl.runtime_environment(library_path, backend)
    finished = subprocess.run([binary, "--help"], capture_output=True, text=True, errors="replace", env=environment,
                              timeout=HELP_TIMEOUT_SECONDS, check=True)
    return finished.stdout + finished.stderr


def read_card_names(backend: str) -> list[str]:
    if backend in gpu.NVIDIA_BACKENDS:
        return gpu.nvidia_names()
    if backend in gpu.AMD_BACKENDS:
        return gpu.amd_names() or [card.name for card in gpu.listed_cards(backend) if gpu.reads_through_wsl(backend)]
    return []


def server_file(configured: str) -> Path | None:
    path = Path(configured)
    if path.is_dir():
        return binary_in(path, SERVER)
    return path if path.is_file() else None


def stamp(path: Path) -> list[int]:
    found = path.stat()
    return [found.st_size, found.st_mtime_ns]


def installed_server(runtime: Runtime) -> tuple[Path, list[int]] | None:
    try:
        binary = server_file(runtime.runner_binary)
        return (binary, stamp(binary)) if binary else None
    except OSError:
        return None


def set_by_hand(extra_args: list) -> bool:
    named = any(str(item).startswith(HAND_SET_FLAGS) for item in extra_args)
    return named or any(name.startswith(HAND_SET_VARIABLES) for name in os.environ)


def is_record(entry) -> bool:
    return (isinstance(entry, dict) and isinstance(entry.get("identity"), dict) and isinstance(entry.get("helps"), bool)
            and isinstance(entry.get("why"), str) and are_arguments(entry.get("arguments")))


def is_read_help(entry) -> bool:
    return (isinstance(entry, dict) and isinstance(entry.get("stamp"), list) and are_arguments(entry.get("arguments"))
            and len(entry["arguments"]) in (0, FLAG_AND_VALUE))


def are_arguments(value) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


class GuessRecords:
    def __init__(self, path: Path, is_sound: Callable[[object], bool] = is_record):
        self.path = path
        self.is_sound = is_sound
        self.lock = threading.Lock()
        self.models = self._read()

    def _read(self) -> dict:
        try:
            saved = json.loads(self.path.read_text())
            return {name: entry for name, entry in saved.items() if self.is_sound(entry)}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, AttributeError, RecursionError) as error:
            log.warning("could not read what is saved about guessing in %s (%s); starting with none", self.path, error)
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
                log.warning("could not save what is known about guessing to %s: %s", self.path, error)


class GuessAhead:
    def __init__(self, config, backend, path: Path, start_settings: Callable[[object], str]):
        self.config = config
        self.backend = backend
        self.records = GuessRecords(path)
        self.lookups = GuessRecords(path.with_name(LOOKUP_FILE), is_read_help)
        self.start_settings = start_settings
        self.read_help: Callable[[str, list], str] = partial(read_runtime_help, backend=backend.name)
        self.read_cards: Callable[[str], list] = read_card_names
        self.reading_help = threading.Lock()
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
            return Guess(setting, off, is_settled=True)
        record = self.records.get(plan.model.name)
        if setting == ON:
            return self._switched_on(plan, record)
        if record is None:
            return Guess(setting, f"{NOT_MEASURED}; run {COMMAND} {plan.model.name}")
        if plan.cpu_only and not self.backend.runs_everything_on_the_cpu:
            return Guess(setting, NOT_FOR_THE_PROCESSOR)
        return self._as_measured(plan, record)

    def _switched_on(self, plan, record: dict | None) -> Guess:
        lookup, problem = self.lookup_for(plan.runtime)
        if problem == HELP_UNREAD:
            threading.Thread(target=self.learn_lookup, args=(plan.runtime,), name="runtime-help", daemon=True).start()
        if problem:
            return Guess(ON, problem, is_settled=True)
        differed = record is not None and record.get("same_text") is False
        return Guess(ON, f"{SET_ON}; {DIFFERED}" if differed else SET_ON, lookup.arguments, True)

    def _as_measured(self, plan, record: dict) -> Guess:
        if installed_server(plan.runtime) is None:
            return Guess(AUTO, NO_RUNTIME)
        identity = self.identity(plan)
        if identity is None:
            return Guess(AUTO, UNKNOWN_CARD)
        measured = record["identity"]
        changed = sorted({words for part, words in CHANGED_PARTS.items() if measured.get(part) != identity[part]})
        if not changed and measured.get("start") != identity["start"]:
            changed = [START_SETTINGS]
        if changed:
            return Guess(AUTO, f"the measurement is void because the {' and the '.join(changed)} changed; "
                               f"run {COMMAND} {plan.model.name}")
        return Guess(AUTO, record["why"], tuple(record["arguments"]) if record["helps"] else (), True)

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

    def lookup_for(self, runtime: Runtime) -> tuple[Lookup | None, str]:
        found = installed_server(runtime)
        if found is None:
            return None, NO_RUNTIME
        binary, stamped = found
        known = self.lookups.get(str(binary))
        if known is None or known["stamp"] != stamped:
            return None, HELP_UNREAD
        return (Lookup(*known["arguments"]), "") if known["arguments"] else (None, NO_LOOKUP)

    def learn_lookup(self, runtime: Runtime) -> None:
        with self.reading_help:
            found = installed_server(runtime)
            if found is None or self.lookup_for(runtime)[1] != HELP_UNREAD:
                return
            binary, stamped = found
            folders = [str(binary.resolve().parent), *runtime.library_path]
            try:
                lookup = lookup_in_help(self.read_help(str(binary), folders))
            except (OSError, subprocess.SubprocessError) as error:
                log.warning("could not read the help of %s: %s", binary, error)
                return
            self.lookups.note(str(binary), {"stamp": stamped, "arguments": list(lookup.arguments) if lookup else []})

    def note_measurement(self, name: str, entry: dict) -> None:
        self.records.note(name, entry)
        self.decisions.pop(name, None)

    def identity(self, plan) -> dict | None:
        card = ["processor"] if self.backend.runs_everything_on_the_cpu else self._card_names()
        found = installed_server(plan.runtime)
        if not card or found is None:
            return None
        binary, stamped = found
        try:
            return {"model": plan.model.load_digest, "model_file": stamp(plan.model.model_path),
                    "card": [*card, plan.settings.get("devices"), plan.settings.get("main_gpu"),
                             *([share.id, share.weight] for share in plan.card_shares)], "backend": self.backend.name,
                    "runtime": [loadmode.runtime_identity(plan.runtime_name, str(binary)), *stamped],
                    "start": self.start_settings(plan)}
        except (OSError, ValueError):
            return None

    def _card_names(self) -> list:
        if not self.cards:
            self.cards = list(self.read_cards(self.backend.memory_backend))
        return self.cards

    def describe(self) -> dict:
        records = self.records.all()
        described = {}
        for name in sorted(set(records) | set(self.decisions)):
            decision = self.decisions.get(name)
            current = decision.describe() if decision else {"setting": None, "on": None, "why": DECIDED_LATER}
            described[name] = {**current, "measurement": records.get(name)}
        return described
