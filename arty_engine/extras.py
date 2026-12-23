import json
import logging
import os
import threading
from pathlib import Path

from .config import Config, Runtime, configured_for
from .extracatalogue import ExtraRuntime, read_catalogue
from .extracheck import can_run, check, why_not
from .extrafacts import MachineFacts, free_disk_mb, hardware_marks, read_facts
from .extrainstall import MB, folder_of, install, terms
from .runtime import RuntimeInstallError, open_url
from .scrub import scrub
from .store import Model
from .tuning import write_json

log = logging.getLogger("arty-engine.extras")

SWITCH = "extra_runtimes"
CHOICES_FILE = "extra-runtimes.json"
EXTRAS_FOLDER = "extra"
SWITCHED_OFF = f"extra runtimes are switched off; set {SWITCH} to true in engine.json and restart the engine"
NO_START = "this engine does not know how to start it yet, so no model can run on it"
NO_PIN = "it can only be looked at here: this engine pins no version and checksum of it for this machine"
NOTHING_FITS = "no extra runtime that can be installed from here fits this machine; the normal runtime stays the best choice"


class ExtraError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def is_choice(value) -> bool:
    return isinstance(value, dict) and isinstance(value.get("runtime"), str) and isinstance(value.get("went_back"), str)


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


class ExtraRuntimes:
    def __init__(self, config: Config, catalogue: dict[str, ExtraRuntime] | None = None, reader=read_facts, marks=hardware_marks,
                 opener=open_url):
        self.is_on = config.extra_runtimes
        self.catalogue = read_catalogue() if catalogue is None else catalogue
        self.taken_names = set(config.named_runtimes)
        self.folder = config.runtime_folder / EXTRAS_FOLDER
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
        return folder_of(entry, self.folder).is_dir()

    def server_of(self, entry: ExtraRuntime) -> Path | None:
        return folder_of(entry, self.folder) / entry.launch.binary if entry.launch else None

    def runtime(self, runtime_id: str) -> Runtime:
        return Runtime(runner_binary=str(self.server_of(self.catalogue[runtime_id])), library_path=[])

    def arguments(self, plan, port: int, key_file: Path) -> list[str]:
        values = {"{model}": str(plan.model.model_path), "{name}": plan.model.name, "{port}": str(port),
                  "{context}": str(plan.ctx), "{key_file}": str(key_file)}
        return [plan.runtime.runner_binary, *(values.get(argument, argument)
                                              for argument in self.catalogue[plan.runtime_name].launch.arguments)]

    def _describe(self, entry: ExtraRuntime, facts: MachineFacts) -> dict:
        lines, package = check(entry, facts), entry.package_for(facts.platform)
        fits = can_run(lines)
        with self.lock:
            models = {name: choice["went_back"] for name, choice in self.choices.items() if choice["runtime"] == entry.id}
        return {"id": entry.id, "name": entry.display_name, "summary": entry.summary, "version": entry.version,
                "licence": entry.licence, "licence_notice": entry.licence_notice, "official_project": entry.official_project,
                "download_mb": round(package.size_bytes / MB) if package else None,
                "requirements": [line.describe() for line in lines], "not_stated": list(entry.not_stated),
                "can_run": fits, "greyed_out": not fits, "why_not": "" if fits else why_not(lines),
                "can_be_installed": fits and entry.is_pinned(package), "installed": self.is_installed(entry),
                "install_note": "" if entry.is_pinned(package) else NO_PIN, "start_note": "" if entry.launch else NO_START,
                "models": sorted(name for name, went_back in models.items() if not went_back),
                "went_back": {name: went_back for name, went_back in sorted(models.items()) if went_back}}

    def listing(self, again: bool = False) -> dict:
        facts = self.machine(again)
        entries = [self._describe(entry, facts) for entry in self.catalogue.values()]
        return {"switched_on": self.is_on, "switch_note": "" if self.is_on else SWITCHED_OFF, "read_at": facts.read_at,
                "best_pick": self._best_pick(entries), "runtimes": entries}

    @staticmethod
    def _best_pick(entries: list[dict]) -> dict:
        fitting = [entry for entry in entries if entry["can_be_installed"]]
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
        if not entry.is_pinned(package):
            raise ExtraError(409, f"{entry.id} was not installed: {NO_PIN}")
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

    def use(self, runtime_id, model) -> dict:
        entry, _ = self._allowed(runtime_id)
        if entry.id in self.taken_names:
            raise ExtraError(409, f"named_runtimes already uses the name {entry.id}; give that runtime another name first")
        if entry.launch is None:
            raise ExtraError(409, f"{entry.id}: {NO_START}")
        if not self.is_installed(entry):
            raise ExtraError(409, f"{entry.id} is not installed")
        if not isinstance(model, Model) or model.is_embedding or model.projector_path or model.adapter_paths:
            raise ExtraError(409, f"{model.name} needs the normal runtime: extra runtimes only run plain chat models")
        self._save(lambda choices: {**choices, model.name: {"runtime": entry.id, "went_back": ""}})
        return {"model": model.name, "runtime": entry.id}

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
        if not choice or choice["went_back"] or not self.is_extra(choice["runtime"]):
            return ""
        server = self.server_of(self.catalogue[choice["runtime"]])
        if server is None or not server.is_file() or not os.access(server, os.X_OK):
            self.go_back(model.name, choice["runtime"], "its files are missing", resolve)
            return ""
        return choice["runtime"]

    def go_back(self, model_name: str, runtime_id: str, why: str, resolve) -> None:
        why = scrub(why)
        with self.lock:
            choice = configured_for(self.choices, model_name, resolve)
            if not choice or choice["went_back"] or choice["runtime"] != runtime_id:
                return
            self.choices = {name: {**kept, "went_back": why} if kept is choice else kept for name, kept in self.choices.items()}
            log.warning("%s went back to the normal runtime because %s failed: %s", model_name, choice["runtime"], why)
            try:
                write_json(self.path, {"models": self.choices})
            except OSError as error:
                log.warning("could not write that down in %s: %s", self.path, error)
