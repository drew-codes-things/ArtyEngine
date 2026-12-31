import json
import logging
import os
import re
import statistics
import subprocess
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

from . import VERSION, gpu, loadmode, wsl
from .config import Runtime
from .model_settings import GUESS_AHEAD
from .runtime import SERVER, binary_in
from .scrub import LIBRARY_WORD
from .translate import THINKING_SWITCH

log = logging.getLogger("arty-engine.guess-ahead")

OFF, ON, AUTO = "off", "on", "auto"
HELP_TIMEOUT_SECONDS = 30
LOOKUP_PREFIX, DRAFTER_PREFIX = "ngram-", "draft-"
OWN_LAYERS_WORD = "mtp"
NO_GUESSES = {"speculative.n_max": 0, "speculative.n_min": 0}
RESTS_WHILE_THINKING = "rests_while_thinking"
PREFERRED_LOOKUPS = ("ngram-mod", "ngram-simple", "ngram-map-k", "ngram-map-k4v", "ngram-cache")
OPTION_LINE = re.compile(r"^(?:-[\w-]+,\s+)*(--[\w-]+)\s+(\S+)")
VALUE_SEPARATORS = re.compile(r"[,|\[\]{}<>()]+")
HAND_SET_FLAGS = ("--spec-", "--draft", "--model-draft", "-md", "-hfd", "-hfrd", "--hf-repo-draft")
HAND_SET_VARIABLES = tuple(f"{LIBRARY_WORD.upper()}_ARG_{name}" for name in ("SPEC", "MODEL_DRAFT", "HFD_REPO"))
GUESSING_PREFIXES, OF_THE_DRAFT_MODEL = ("--spec-", "--no-spec-", "--draft"), "-draft"
SHORT_GUESSING_FLAGS = frozenset(("-md", "-hfd", "-hfrd", "-ngld", "-cd", "-devd", "-ctkd", "-ctvd", "-otd", "-cmoed", "-ncmoed", "-td",
                                  "-tbd", "-Cd", "-Crd", "-Cbd", "-Crbd", "-lcs", "-lcd", "--lookup-cache-static", "--lookup-cache-dynamic"))
SWITCHES = frozenset(("--spec-default", "--cpu-moe-draft", "-cmoed", "--spec-draft-cpu-moe", "--spec-draft-backend-sampling"))
VALUES_TAKEN = {"--spec-replace": 2}
READS_PICTURES = "vision"
FLAG_AND_VALUE = 2
COMMAND = "python3 -m arty_engine guess-test"
LOOKUP_FILE = "guess_lookups.json"

SET_OFF = "guess_ahead is off for this model"
NOT_FOR_EMBEDDINGS = "an embedding model writes no text, so there is nothing to guess"
SPECULATIVE_WINS = "speculative is set for this model in the config, and what is set by hand wins"
ARGUMENTS_WIN = "a speculation setting in extra_args or the runtime's environment wins"
ENVIRONMENT_WINS = "a speculation setting in the runtime's environment counts for every start, so nothing runs without it"
NOT_MEASURED = "not measured on this machine yet"
NOT_FOR_THE_PROCESSOR = "measured with the card, so it is not used for a load on the processor"
NOT_FOR_PICTURES = "a model that reads pictures would be measured without them, so auto leaves it off"
NO_RUNTIME = "the runtime is not installed where it is configured"
NO_LOOKUP = "this runtime's help lists no lookup in the prompt, so nothing changes"
NO_PREDICTION_LAYERS = "the model file carries no prediction layers"
NO_DRAFT_MODEL = "it needs a second model, which speculative.draft names"
HELP_UNREAD = "the runtime's help has not been read yet or could not be read; the next start of the model looks again"
UNKNOWN_CARD = "the card, its driver or a file of the model cannot be told, so a measurement could not be voided when it changes"
UNREADABLE_PLACE = "the card or its driver cannot be read, so the model stays on the normal runtime until they can"
SET_ON = "switched on by the guess_ahead setting"
DIFFERED = "the last measurement did not get the same answers with it"
CHANGED_PARTS = {"model": "model", "model_file": "model file", "card": "card", "backend": "card", "runtime": "runtime version"}
PLACE_PARTS = {"driver": "driver", "engine": "engine version", "context": "context"}
PAIR_PARTS = {"draft": "draft model", "draft_file": "draft model file", **PLACE_PARTS}
START_SETTINGS = "start settings"
DRAFT_GONE = "the draft model it was measured with is no longer installed"
NO_ROOM_FOR_BOTH = "both models together do not fit on the card with the room the engine keeps free"
PUT_OFF = "the measured draft model is put off"
JUDGED_REPLIES = 8
FEWEST_TOKENS_TO_JUDGE = 32
LONGEST_PROMPT_TO_JUDGE = 2048
MS_PER_SECOND = 1000
DECIDED_LATER = "decided at the next start"


@dataclass(frozen=True)
class Guess:
    setting: str = OFF
    why: str = ""
    arguments: tuple = ()
    is_settled: bool = False
    rests_while_thinking: bool = False
    draft: str = ""
    draft_path: Path | None = None

    def describe(self) -> dict:
        return {"setting": self.setting, "on": bool(self.arguments), "why": self.why, **({"draft": self.draft} if self.draft else {})}

    def fields_for(self, body: dict) -> dict:
        return NO_GUESSES if self.rests_while_thinking and may_think(body) else {}


@dataclass(frozen=True)
class Lookup:
    flag: str
    value: str

    @property
    def arguments(self) -> tuple:
        return (self.flag, self.value)


@dataclass(frozen=True)
class GuessTypes:
    flag: str = ""
    names: tuple = ()

    @property
    def lookup(self) -> Lookup | None:
        lookups = [name for name in self.names if name.startswith(LOOKUP_PREFIX)]
        preferred = next((name for name in PREFERRED_LOOKUPS if name in lookups), lookups[0] if lookups else "")
        return Lookup(self.flag, preferred) if preferred else None


def may_think(body: dict) -> bool:
    switches = body.get("chat_template_kwargs")
    return not isinstance(switches, dict) or switches.get(THINKING_SWITCH) is not False


def uses_own_layers(name: str) -> bool:
    return name.startswith(DRAFTER_PREFIX) and OWN_LAYERS_WORD in name


def needs_draft_model(name: str) -> bool:
    return name.startswith(DRAFTER_PREFIX) and not uses_own_layers(name)


def lookup_in_help(help_text: str) -> Lookup | None:
    return types_in_help(help_text).lookup


def types_in_help(help_text: str) -> GuessTypes:
    for line in help_text.splitlines():
        matched = OPTION_LINE.match(line.strip())
        if not matched:
            continue
        flag, values = matched.groups()
        offered = [value for value in VALUE_SEPARATORS.split(values) if value.startswith((LOOKUP_PREFIX, DRAFTER_PREFIX))]
        if offered and VALUE_SEPARATORS.search(values):
            return GuessTypes(flag, tuple(dict.fromkeys(offered)))
    return GuessTypes()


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


def is_about_guessing(flag: str) -> bool:
    return flag in SHORT_GUESSING_FLAGS or flag.startswith(GUESSING_PREFIXES) or flag.startswith("--") and flag.endswith(OF_THE_DRAFT_MODEL)


def values_taken(flag: str) -> int:
    return 0 if flag in SWITCHES or flag.startswith("--no-") else VALUES_TAKEN.get(flag, 1)


def without_hand_set(extra_args: list) -> list:
    kept, left_out = [], 0
    for item in extra_args:
        flag, joined, _ = str(item).partition("=")
        if left_out:
            left_out -= 1
        elif is_about_guessing(flag):
            left_out = 0 if joined else values_taken(flag)
        else:
            kept.append(item)
    return kept


def is_record(entry) -> bool:
    return (isinstance(entry, dict) and isinstance(entry.get("identity"), dict) and isinstance(entry.get("helps"), bool)
            and isinstance(entry.get("why"), str) and are_arguments(entry.get("arguments"))
            and all(isinstance(entry.get(name, ""), str) for name in ("draft", "put_off")))


def is_read_help(entry) -> bool:
    return (isinstance(entry, dict) and isinstance(entry.get("stamp"), list) and are_arguments(entry.get("arguments"))
            and len(entry["arguments"]) in (0, FLAG_AND_VALUE) and isinstance(entry.get("flag", ""), str)
            and are_arguments(entry.get("types", [])))


def are_arguments(value) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def changed_parts(measured: dict, now: dict, parts: dict) -> list[str]:
    changed = sorted({words for part, words in parts.items() if measured.get(part) != now[part]})
    return changed or ([START_SETTINGS] if measured.get("start") != now["start"] else [])


def seen_speed(timings) -> float | None:
    if not isinstance(timings, dict):
        return None
    try:
        written, milliseconds = float(timings.get("predicted_n") or 0), float(timings.get("predicted_ms") or 0)
        prompt = float(timings.get("prompt_n") or 0) + float(timings.get("cache_n") or 0)
    except (TypeError, ValueError):
        return None
    is_like_the_measured = written >= FEWEST_TOKENS_TO_JUDGE and prompt <= LONGEST_PROMPT_TO_JUDGE
    return written * MS_PER_SECOND / milliseconds if is_like_the_measured and milliseconds > 0 else None


def slowest_without(record: dict) -> float:
    return min((found.get("without_tokens_per_second", 0.0) for found in record.get("kinds", {}).values()), default=0.0)


def type_obstacle(plan, name: str) -> str:
    if uses_own_layers(name) and not plan.model.gguf.prediction_layers:
        return NO_PREDICTION_LAYERS
    return NO_DRAFT_MODEL if needs_draft_model(name) and plan.draft_path is None else ""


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
    def __init__(self, config, backend, path: Path, start_settings: Callable[[object], str], find_model=lambda name: None):
        self.config = config
        self.backend = backend
        self.records = GuessRecords(path)
        self.lookups = GuessRecords(path.with_name(LOOKUP_FILE), is_read_help)
        self.start_settings = start_settings
        self.find_model = find_model
        self.read_help: Callable[[str, list], str] = partial(read_runtime_help, backend=backend.name)
        self.read_cards: Callable[[str], list] = read_card_names
        self.reading_help = threading.Lock()
        self.read_driver: Callable[[str], str] = gpu.loaded_driver
        self.cards: list = []
        self.seen_speeds: dict[str, deque] = {}
        self.judging = threading.Lock()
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
        if record.get("put_off"):
            return Guess(AUTO, f"{PUT_OFF}: {record['put_off']}; run {COMMAND} {plan.model.name} --draft {record['draft']}")
        draft = self.find_model(record["draft"]) if record.get("draft") else None
        if record.get("draft") and draft is None:
            return Guess(AUTO, DRAFT_GONE)
        identity = self.identity(plan, draft)
        if identity is None:
            return Guess(AUTO, UNKNOWN_CARD)
        changed = changed_parts(record["identity"], identity, {**CHANGED_PARTS, **PAIR_PARTS} if draft else CHANGED_PARTS)
        if changed:
            return Guess(AUTO, f"the measurement is void because the {' and the '.join(changed)} changed; "
                               f"run {COMMAND} {plan.model.name}")
        guess = Guess(AUTO, record["why"], tuple(record["arguments"]) if record["helps"] else (), True,
                      record.get(RESTS_WHILE_THINKING) is True)
        return replace(guess, draft=draft.name, draft_path=draft.model_path) if draft and record["helps"] else guess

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

    def cannot_be_compared(self, plan) -> str:
        if plan.model.is_embedding:
            return NOT_FOR_EMBEDDINGS
        return ENVIRONMENT_WINS if set_by_hand(without_hand_set(plan.extra_args)) else ""

    def lookup_for(self, runtime: Runtime) -> tuple[Lookup | None, str]:
        known, problem = self._read_help_of(runtime)
        if problem:
            return None, problem
        return (Lookup(*known["arguments"]), "") if known["arguments"] else (None, NO_LOOKUP)

    def types_for(self, runtime: Runtime) -> tuple[GuessTypes, str]:
        known, problem = self._read_help_of(runtime)
        if problem or "types" not in known:
            return GuessTypes(), problem or HELP_UNREAD
        return GuessTypes(known.get("flag", ""), tuple(known["types"])), ""

    def _read_help_of(self, runtime: Runtime) -> tuple[dict, str]:
        found = installed_server(runtime)
        if found is None:
            return {}, NO_RUNTIME
        binary, stamped = found
        known = self.lookups.get(str(binary))
        return (known, "") if known and known["stamp"] == stamped else ({}, HELP_UNREAD)

    def types_to_compare(self, plan, wanted: list | None) -> tuple[list[Lookup], str]:
        obstacle = self.cannot_be_compared(plan)
        offered, unread = self.types_for(plan.runtime)
        if obstacle or unread:
            return [], obstacle or unread
        for name in wanted or ():
            if name not in offered.names:
                return [], f"this runtime's help does not list {name}; it lists {', '.join(offered.names) or 'no type'}"
            if obstacle := type_obstacle(plan, name):
                return [], f"{name}: {obstacle}"
        usual = [offered.lookup.value] if offered.lookup else []
        drafters = [name for name in offered.names if name.startswith(DRAFTER_PREFIX) and not type_obstacle(plan, name)]
        compared = list(dict.fromkeys(wanted or usual + drafters))
        return [Lookup(offered.flag, name) for name in compared], "" if compared else NO_LOOKUP

    def learn_lookup(self, runtime: Runtime) -> None:
        with self.reading_help:
            found = installed_server(runtime)
            if found is None or self.types_for(runtime)[1] != HELP_UNREAD:
                return
            binary, stamped = found
            folders = [str(binary.resolve().parent), *runtime.library_path]
            try:
                offered = types_in_help(self.read_help(str(binary), folders))
            except (OSError, subprocess.SubprocessError) as error:
                log.warning("could not read the help of %s: %s", binary, error)
                return
            self.lookups.note(str(binary), {"stamp": stamped, "arguments": list(offered.lookup.arguments) if offered.lookup else [],
                                            "flag": offered.flag, "types": list(offered.names)})

    def note_measurement(self, name: str, entry: dict) -> None:
        self.records.note(name, entry)
        self.decisions.pop(name, None)
        self.seen_speeds.pop(name, None)

    def leave_out(self, plan, why: str) -> Guess:
        guess = Guess(AUTO, why)
        self.decisions[plan.model.name] = guess
        return guess

    def put_off(self, name: str, why: str) -> None:
        with self.judging:
            record = self.records.get(name)
            if record is None or not record.get("draft") or record.get("put_off"):
                return
            self.note_measurement(name, {**record, "put_off": why})
        log.warning("%s no longer uses the draft model %s: %s", name, record["draft"], why)

    def is_put_off_after(self, plan, timings) -> bool:
        name, record = plan.model.name, self.records.get(plan.model.name)
        if not plan.guess.draft or record is None:
            return False
        if record.get("put_off"):
            return True
        speed = seen_speed(timings)
        if speed is None:
            return False
        with self.judging:
            speeds = self.seen_speeds.setdefault(name, deque(maxlen=JUDGED_REPLIES))
            speeds.append(speed)
            typical, is_enough = statistics.median(speeds), len(speeds) == JUDGED_REPLIES
        if not is_enough or typical >= slowest_without(record):
            return False
        self.put_off(name, f"its last {JUDGED_REPLIES} answers of normal length ran at {typical:.1f} tokens/s, and without it the "
                           f"slowest kind of text was measured at {slowest_without(record):.1f}")
        return True

    def place(self, plan) -> dict | None:
        driver = self._driver()
        return {"driver": driver, "engine": VERSION, "context": plan.ctx} if driver else None

    def place_problem(self) -> str:
        return "" if self._driver() and self._card_names() else UNREADABLE_PLACE

    def _driver(self) -> str:
        return self.read_driver(self.backend.memory_backend) or gpu.nvidia_driver()

    def identity(self, plan, draft=None) -> dict | None:
        card = ["processor"] if self.backend.runs_everything_on_the_cpu else self._card_names()
        found = installed_server(plan.runtime)
        place = self.place(plan) if draft else {}
        if not card or found is None or place is None:
            return None
        binary, stamped = found
        try:
            pair = {"draft": draft.load_digest, "draft_file": stamp(draft.model_path)} if draft else {}
            return {**place, **pair, "model": plan.model.load_digest, "model_file": stamp(plan.model.model_path),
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
