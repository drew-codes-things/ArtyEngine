import json
import logging
import math
import os
import secrets
import threading
from collections.abc import Callable
from pathlib import Path

from .config import Config, Runtime, configured_for
from .extracatalogue import GGUF, ExtraRuntime, Package, read_catalogue
from .extracheck import can_run, check, why_not
from .extrafacts import MachineFacts, free_disk_mb, hardware_marks, read_facts
from .extrainstall import MB, folder_of, install, terms
from .extrapath import program_problem
from .extrastamp import code_around, code_under, programs_behind, stamp_of_files
from .runtime import RuntimeInstallError, open_url
from .store import Model
from .tuning import write_json

log = logging.getLogger("arty-engine.extras")

SWITCH = "extra_runtimes"
CHOICES_FILE = "extra-runtimes.json"
TOKENS_PER_K = 1024
KEY_ENDING, SETTINGS_ENDING = "key", "json"
EXTRAS_FOLDER = "extra"
SWITCHED_OFF = f"extra runtimes are switched off; set {SWITCH} to true in engine.json and restart the engine"
PASSED_ON = frozenset((
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LANGUAGE", "TZ", "TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME", "XDG_RUNTIME_DIR",
    "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "USERPROFILE", "USERNAME", "HOMEDRIVE", "HOMEPATH", "APPDATA",
    "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
    "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "NVIDIA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL", "HSA_OVERRIDE_GFX_VERSION", "ZE_AFFINITY_MASK", "ONEAPI_DEVICE_SELECTOR", "OMP_NUM_THREADS"))
PASSED_ON_PREFIX = "LC_"
BYTECODE_FOLDER = "bytecode"
BYTECODE_NAME_BYTES = 8
NO_START = "this engine does not know how to start it yet, so no model can run on it"
PATHS = "extra_runtime_paths"
NEEDS_PINNING_NOTE = "it needs pinning: this engine does not hold the size and the checksum of its download yet"
NO_DOWNLOAD = "there is no download of it for this machine that this engine can check"
OWN_PATH = f"install it yourself and give its path under {PATHS} in engine.json"
FILES_MISSING = "its files are missing"
NOT_MEASURED = "not measured against the normal runtime yet, so the model stays on the normal one"
MEASURE_HINT = "python3 -m arty_engine extras measure"
UNTIL_THE_CARD_IS_BACK = "until_the_card_is_back"
NOTHING_FITS = "no extra runtime that can be installed from here fits this machine; the normal runtime stays the best choice"


class ExtraError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def is_measurement(value) -> bool:
    return value == {} or (isinstance(value, dict) and isinstance(value.get("identity"), dict) and value.get("helps") is True
                           and isinstance(value.get("why"), str))


def is_choice(value) -> bool:
    return (isinstance(value, dict) and isinstance(value.get("runtime"), str) and isinstance(value.get("went_back"), str)
            and is_measurement(value.get("measurement", {})))


def is_back_for_good(choice: dict) -> bool:
    return bool(choice["went_back"]) and choice.get(UNTIL_THE_CARD_IS_BACK) is not True


def read_choices(path: Path) -> dict:
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(saved, dict) or not isinstance(saved.get("models"), dict):
            raise ValueError("it holds no models")
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError) as error:
        log.warning("could not read the chosen extra runtimes in %s (%s); every model uses the normal runtime", path, error)
        return {}
    return {name: value for name, value in saved["models"].items() if is_choice(value)}


def install_note(entry: ExtraRuntime, package: Package | None) -> str:
    if entry.is_installable(package):
        return package.afterwards
    if entry.by_hand:
        return entry.by_hand
    note = NO_DOWNLOAD if package is None else package.lacks if entry.is_pinned(package) else NEEDS_PINNING_NOTE
    return f"{note}; {OWN_PATH}" if entry.launch else note


def start_note(entry: ExtraRuntime) -> str:
    return "" if entry.launch and entry.launch.binary else entry.by_hand or NO_START


def filled(value, values: dict):
    if isinstance(value, dict):
        return {name: filled(item, values) for name, item in value.items()}
    return values.get(value, value) if isinstance(value, str) else value


def needed_environment(environment) -> dict:
    return {name: value for name, value in environment.items() if name in PASSED_ON or name.startswith(PASSED_ON_PREFIX)}


def without_kept_bytecode(state_dir: Path) -> dict:
    never_made = state_dir / BYTECODE_FOLDER / secrets.token_hex(BYTECODE_NAME_BYTES)
    return {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONPYCACHEPREFIX": str(never_made)}


def start_values(plan, port: int, key: str) -> dict:
    return {"{model}": str(plan.model.model_path), "{name}": plan.model.name, "{port}": port, "{context}": plan.ctx,
            "{context_k}": f"{math.ceil(plan.ctx / TOKENS_PER_K)}k", "{key}": key}


class ExtraRuntimes:
    def __init__(self, config: Config, catalogue: dict[str, ExtraRuntime] | None = None, reader=read_facts, marks=hardware_marks,
                 opener=open_url):
        self.is_on = config.extra_runtimes
        self.catalogue = read_catalogue() if catalogue is None else catalogue
        self.taken_names = set(config.named_runtimes)
        self.folder = config.runtime_folder / EXTRAS_FOLDER
        self.own_paths = {runtime_id: Path(path) for runtime_id, path in config.extra_runtime_paths.items()}
        self.path = Path(config.state_dir) / CHOICES_FILE
        self.reader, self.marks, self.opener = reader, marks, opener
        self.lock = threading.Lock()
        self.reading = threading.Lock()
        self.installing = threading.Lock()
        self.choices = read_choices(self.path)
        self.facts: MachineFacts | None = None
        self.facts_marks: tuple = ()

    def machine(self, again: bool = False) -> MachineFacts:
        with self.reading:
            marks = self.marks()
            if again or self.facts is None or marks != self.facts_marks:
                self.facts, self.facts_marks = self.reader(self.folder), marks
            return self.facts

    def entry(self, runtime_id) -> ExtraRuntime:
        entry = self.catalogue.get(runtime_id) if isinstance(runtime_id, str) else None
        if entry is None:
            raise ExtraError(404, f"no extra runtime {runtime_id!r}; one of {', '.join(self.catalogue)}")
        return entry

    def is_extra(self, runtime_name: str) -> bool:
        return runtime_name in self.catalogue and runtime_name not in self.taken_names

    def is_installed(self, entry: ExtraRuntime) -> bool:
        if entry.id in self.own_paths:
            return not self.problem_with(entry)
        return folder_of(entry, self.folder).is_dir()

    def _root_of(self, entry: ExtraRuntime) -> Path:
        own = self.own_paths.get(entry.id)
        return own.parents[len(Path(entry.launch.script).parts) - 1] if own else folder_of(entry, self.folder)

    def server_of(self, entry: ExtraRuntime) -> Path:
        own = self.own_paths.get(entry.id)
        return own if own and not entry.launch.script else self._root_of(entry) / entry.launch.binary

    def _started_files(self, entry: ExtraRuntime) -> list[Path]:
        script = entry.launch.script
        return [self.server_of(entry), *([self._root_of(entry) / script] if script else [])]

    def problem_with(self, entry: ExtraRuntime) -> str:
        if start_note(entry):
            return start_note(entry)
        own, script = self.own_paths.get(entry.id), entry.launch.script
        if own and script and own.parts[-len(Path(script).parts):] != Path(script).parts:
            return f"its path must end in {script}"
        problem = program_problem(own) if own else ""
        server, *others = self._started_files(entry)
        if problem or not server.is_file() or not os.access(server, os.X_OK):
            return problem or FILES_MISSING
        found = (program_problem(path, must_be_own=False) for path in (server, *others) if path != own)
        return next(filter(None, found), "")

    def start_problem(self, runtime_id: str) -> str:
        return self.problem_with(self.catalogue[runtime_id])

    def runtime(self, runtime_id: str) -> Runtime:
        return Runtime(runner_binary=str(self.server_of(self.catalogue[runtime_id])), library_path=[])

    def private_file(self, plan, port: int, key: str) -> tuple[str, str]:
        settings = self.catalogue[plan.runtime_name].launch.settings
        return (json.dumps(filled(settings, start_values(plan, port, key))), SETTINGS_ENDING) if settings else (key, KEY_ENDING)

    def arguments(self, plan, port: int, key: str, private_file: Path) -> list[str]:
        entry = self.catalogue[plan.runtime_name]
        values = {**start_values(plan, port, key), "{key_file}": private_file, "{settings_file}": private_file,
                  "{script}": self._root_of(entry) / entry.launch.script}
        return [plan.runtime.runner_binary, *(str(filled(argument, values)) for argument in entry.launch.arguments)]

    def _unreadable(self, entry: ExtraRuntime, model: Model) -> str:
        if entry.by_hand:
            return entry.by_hand
        own_formats = {name for one in self.catalogue.values() for name in one.reads}
        ending = model.model_path.suffix.lstrip(".").lower()
        found = ending if ending in own_formats else GGUF
        if found in entry.reads:
            return ""
        return f"it reads {' and '.join(f'.{name}' for name in entry.reads)} files, and {model.name} is a .{found} file"

    def _describe(self, entry: ExtraRuntime, facts: MachineFacts, model: Model | None, unreadable_place: str) -> dict:
        lines, package = check(entry, facts), entry.package_for(facts.platform)
        fits, unreadable = can_run(lines), self._unreadable(entry, model) if model else ""
        own_problem = self.problem_with(entry) if entry.id in self.own_paths else ""
        with self.lock:
            chosen = {name: choice for name, choice in self.choices.items() if choice["runtime"] == entry.id}
        models = {name: choice["went_back"] for name, choice in chosen.items()}
        used = sorted(name for name, choice in chosen.items() if not choice["went_back"] and choice.get("measurement"))
        measured = {name: choice["measurement"]["why"] for name, choice in sorted(chosen.items()) if choice.get("measurement")}
        return {"id": entry.id, "name": entry.display_name, "summary": entry.summary, "version": entry.version,
                "licence": entry.licence, "licence_notice": entry.licence_notice, "official_project": entry.official_project,
                "download_mb": round(package.size_bytes / MB) if package and isinstance(package.size_bytes, int) else None,
                "requirements": [line.describe() for line in lines], "not_stated": list(entry.not_stated),
                "reads": list(entry.reads), "can_run": fits, "greyed_out": not fits or bool(unreadable),
                "why_not": "; ".join(filter(None, ("" if fits else why_not(lines), unreadable))),
                "can_be_installed": fits and entry.is_installable(package), "installed": self.is_installed(entry),
                "install_note": f"the path given under {PATHS} cannot be used: {own_problem}" if own_problem else
                                install_note(entry, package), "start_note": start_note(entry),
                "models": [] if unreadable_place else used,
                "held_back": dict.fromkeys(used, unreadable_place) if unreadable_place else {},
                "not_measured": sorted(name for name, went_back in models.items() if not went_back and name not in measured),
                "measured": measured,
                "went_back": {name: went_back for name, went_back in sorted(models.items()) if went_back}}

    def listing(self, again: bool = False, model: Model | None = None, read_place_problem: Callable[[], str] = str) -> dict:
        facts = self.machine(again)
        unreadable_place = read_place_problem() if any(choice.get("measurement") for choice in self.choices.values()) else ""
        entries = [self._describe(entry, facts, model, unreadable_place) for entry in self.catalogue.values()]
        return {"switched_on": self.is_on, "switch_note": "" if self.is_on else SWITCHED_OFF, "read_at": facts.read_at,
                "best_pick": self._best_pick(entries), "runtimes": entries}

    @staticmethod
    def _best_pick(entries: list[dict]) -> dict:
        fitting = [entry for entry in entries if entry["can_be_installed"] and not entry["greyed_out"]]
        best = min(fitting, key=lambda entry: bool(entry["start_note"]), default=None)
        if best is None:
            return {"id": None, "why": NOTHING_FITS}
        note = f"; {best['start_note']}" if best["start_note"] else ""
        return {"id": best["id"], "why": f"this machine meets every requirement and the download is pinned{note}"}

    def _allowed(self, runtime_id) -> tuple[ExtraRuntime, MachineFacts]:
        if not self.is_on:
            raise ExtraError(403, SWITCHED_OFF)
        entry = self.entry(runtime_id)
        facts = self.machine(again=True)
        lines = check(entry, facts)
        if not can_run(lines):
            raise ExtraError(409, f"{entry.id} cannot run on this machine: {why_not(lines)}")
        return entry, facts

    def install(self, runtime_id, agreed=False) -> dict:
        entry, facts = self._allowed(runtime_id)
        package = entry.package_for(facts.platform)
        if not entry.is_installable(package):
            raise ExtraError(409, f"{entry.id} was not installed: {install_note(entry, package)}")
        if self.is_installed(entry):
            raise ExtraError(409, f"{entry.id} {entry.version} is already installed")
        if agreed is not True:
            note = "" if entry.launch else f" Note: {NO_START}."
            raise ExtraError(428, f"{terms(entry, package)}.{note} Send agreed true to install it")
        room_mb = free_disk_mb(self.folder)
        if room_mb is not None and room_mb * MB < package.size_bytes:
            raise ExtraError(507, f"{entry.id} was not installed: the download does not fit on the disk")
        if not self.installing.acquire(blocking=False):
            raise ExtraError(409, "another extra runtime is being installed; wait for it to finish")
        try:
            install(entry, package, self.folder, self.opener)
        except RuntimeInstallError as error:
            raise ExtraError(502, str(error)) from error
        finally:
            self.installing.release()
        log.info("installed extra runtime %s %s", entry.id, entry.version)
        return {"id": entry.id, "version": entry.version, "installed": True}

    def check_usable(self, runtime_id, model) -> ExtraRuntime:
        entry, facts = self._allowed(runtime_id)
        if entry.id in self.taken_names:
            raise ExtraError(409, f"named_runtimes already uses the name {entry.id}; give that runtime another name first")
        if start_note(entry):
            raise ExtraError(409, f"{entry.id}: {start_note(entry)}")
        if entry.id not in self.own_paths and not self.is_installed(entry):
            note = install_note(entry, entry.package_for(facts.platform))
            raise ExtraError(409, f"{entry.id} is not installed" + (f": {note}" if note else ""))
        if problem := self.problem_with(entry):
            raise ExtraError(409, f"{entry.id} cannot be started: {problem}")
        if not isinstance(model, Model) or model.is_embedding or model.projector_path or model.adapter_paths:
            raise ExtraError(409, f"{model.name} needs the normal runtime: extra runtimes only run plain chat models")
        if unreadable := self._unreadable(entry, model):
            raise ExtraError(409, f"{entry.id} cannot run {model.name}: {unreadable}")
        return entry

    def use(self, runtime_id, model) -> dict:
        entry = self.check_usable(runtime_id, model)
        self._save(lambda choices: {**choices, model.name: {"runtime": entry.id, "went_back": ""}})
        return {"model": model.name, "runtime": entry.id, "note": f"{NOT_MEASURED}; run {MEASURE_HINT} {entry.id} {model.name}"}

    def note_measurement(self, runtime_id: str, model_name: str, found: dict) -> None:
        choice = {"runtime": runtime_id, "went_back": "" if found["helps"] else found["why"]}
        self._save(lambda choices: {**choices, model_name: {**choice, **({"measurement": found} if found["helps"] else {})}})
        log.info("%s on %s: %s", model_name, runtime_id, found["why"])

    def measurement_of(self, model_name: str, resolve) -> dict:
        choice = configured_for(self.choices, model_name, resolve) or {}
        return choice.get("measurement", {})

    def stamp_of(self, runtime_id: str) -> list:
        entry = self.catalogue[runtime_id]
        started = self._started_files(entry)
        is_a_lone_program = entry.id in self.own_paths and not entry.launch.script
        code = code_around(started[0]) if is_a_lone_program else code_under(self._root_of(entry))
        return [entry.id, entry.version, stamp_of_files([*programs_behind(started), *code])]

    def use_normal(self, model, resolve) -> dict:
        self._save(lambda choices: {name: choice for name, choice in choices.items() if model.name not in (name, resolve(name))})
        return {"model": model.name, "runtime": "normal"}

    def _save(self, change) -> None:
        with self.lock:
            choices = change(self.choices)
            write_json(self.path, {"models": choices})
            self.choices = choices

    def chosen_for(self, model, cpu_only: bool, resolve) -> str:
        if not self.is_on or cpu_only or model.is_embedding:
            return ""
        choice = configured_for(self.choices, model.name, resolve)
        if not choice or is_back_for_good(choice) or not self.is_extra(choice["runtime"]):
            return ""
        entry = self.catalogue[choice["runtime"]]
        if problem := self.problem_with(entry) or self._unreadable(entry, model):
            self.go_back(model.name, entry.id, problem, resolve)
            return ""
        return choice["runtime"]

    def has_gone_back(self, model_name: str, resolve) -> bool:
        choice = configured_for(self.choices, model_name, resolve)
        return self.is_on and bool(choice) and bool(choice["went_back"])

    def go_back(self, model_name: str, runtime_id: str, why: str, resolve, until_the_card_is_back: bool = False) -> None:
        with self.lock:
            choice = configured_for(self.choices, model_name, resolve)
            if not choice or choice["runtime"] != runtime_id or is_back_for_good(choice):
                return
            if until_the_card_is_back and choice["went_back"]:
                return
            log.warning("%s went back to the normal runtime because %s failed: %s", model_name, choice["runtime"], why)
            self._note_went_back(choice, why, until_the_card_is_back)

    def note_the_card_is_back(self, model_name: str, resolve) -> None:
        with self.lock:
            choice = configured_for(self.choices, model_name, resolve)
            if choice and choice["went_back"] and not is_back_for_good(choice):
                self._note_went_back(choice, "", False)
                log.info("%s is on the card %s was measured on again, so it uses it again", model_name, choice["runtime"])

    def _note_went_back(self, choice: dict, why: str, until_the_card_is_back: bool) -> None:
        noted = {**choice, "went_back": why, UNTIL_THE_CARD_IS_BACK: until_the_card_is_back}
        self.choices = {name: noted if kept is choice else kept for name, kept in self.choices.items()}
        try:
            write_json(self.path, {"models": self.choices})
        except OSError as error:
            log.warning("could not write that down in %s: %s", self.path, error)
