import json
import logging
import os
import threading
from pathlib import Path

from .store import LOCAL_HOST, ModelName, ModelNotFound, parse_name

log = logging.getLogger("arty-engine.names")
NAMES_FILE = "model_names.json"
MOST_ALIAS_STEPS = 16
FIRST_SUFFIX = 2
MOST_SUFFIXES = 999
DOWNLOAD_HOSTS = ("hf.co", "huggingface.co")
SAME_DOWNLOAD_HOST = "hf.co"
MOST_LABEL_CHARS = 200


class NameTaken(ValueError):
    pass


def display_of(name: str) -> str:
    return parse_name(name).display


def spelling_key(display: str) -> str:
    host, _, rest = display.partition("/")
    return f"{SAME_DOWNLOAD_HOST}/{rest}".lower() if host.lower() in DOWNLOAD_HOSTS else display


def cleaned_label(label: str) -> str:
    if not isinstance(label, str):
        raise ValueError("label must be text")
    printable = "".join(character if character.isprintable() else " " for character in label)
    cleaned = " ".join(printable.split())
    if len(cleaned) > MOST_LABEL_CHARS:
        raise ValueError(f"a label is at most {MOST_LABEL_CHARS} characters")
    return cleaned


def followed(name: str, aliases: dict[str, str]) -> str:
    seen = {name}
    for _ in range(MOST_ALIAS_STEPS):
        target = aliases.get(name)
        if target is None or target in seen:
            return name
        seen.add(target)
        name = target
    return name


class NameBook:
    def __init__(self, state_dir: Path, configured_aliases: dict[str, str]):
        self.path = Path(state_dir) / NAMES_FILE
        self.configured = dict(configured_aliases)
        self.lock = threading.Lock()
        self.saved_aliases, self.labels, self.restricted, self.retired = self._read()

    def _read(self) -> tuple[dict[str, str], dict[str, str], dict[str, bool], set[str]]:
        try:
            saved = json.loads(self.path.read_text())
        except FileNotFoundError:
            return {}, {}, {}, set()
        except (OSError, ValueError, RecursionError) as error:
            raise ValueError(f"{self.path} can't be read as the engine's model names: {error}") from error
        if not isinstance(saved, dict):
            raise ValueError(f"{self.path} must hold an aliases object and a labels object")
        aliases, labels = saved.get("aliases"), saved.get("labels")
        restricted, retired = saved.get("restricted", {}), saved.get("retired", [])
        if not isinstance(aliases, dict) or not isinstance(labels, dict):
            raise ValueError(f"{self.path} must hold an aliases object and a labels object")
        if not isinstance(restricted, dict) or not isinstance(retired, list):
            raise ValueError(f"{self.path}: restricted must be an object and retired a list")
        try:
            return ({display_of(old): display_of(new) for old, new in aliases.items()},
                    {display_of(name): label for name, label in labels.items() if isinstance(label, str) and label.strip()},
                    {display_of(name): flag for name, flag in restricted.items() if isinstance(flag, bool)},
                    {display_of(name) for name in retired if isinstance(name, str)})
        except ModelNotFound as error:
            raise ValueError(f"{self.path} names a model the engine can't read: {error}") from error

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_name(self.path.name + ".partial")
        saved = {"aliases": self.saved_aliases, "labels": self.labels, "restricted": self.restricted, "retired": sorted(self.retired)}
        partial.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
        os.replace(partial, self.path)

    def aliases(self) -> dict[str, str]:
        with self.lock:
            combined = {**self.saved_aliases, **self.configured}
        return {old: followed(old, combined) for old in combined}

    def _target_of(self, display: str) -> str | None:
        aliases = self.aliases()
        if display in aliases:
            return aliases[display]
        wanted = spelling_key(display)
        return next((target for old, target in aliases.items() if spelling_key(old) == wanted), None)

    def resolved(self, display: str) -> str:
        return self._target_of(display) or display

    def is_alias(self, display: str) -> bool:
        return self._target_of(display) is not None

    def restricted_choice(self, display: str) -> bool | None:
        with self.lock:
            return self.restricted.get(display)

    def label(self, display: str) -> str:
        with self.lock:
            return self.labels.get(display, "")

    def _is_free(self, name: str, taken, reserved: set[str]) -> bool:
        display = display_of(name)
        with self.lock:
            retired = display in self.retired
        return not taken(name) and not self.is_alias(display) and not retired and display not in reserved

    def free_name(self, wanted: str, taken, reserved: set[str] = frozenset()) -> str:
        if self._is_free(wanted, taken, reserved):
            return wanted
        for suffix in range(FIRST_SUFFIX, MOST_SUFFIXES + 1):
            candidate = f"{wanted}-{suffix}"
            if self._is_free(candidate, taken, reserved):
                return candidate
        raise NameTaken(f"{wanted} and its numbered forms up to -{MOST_SUFFIXES} are all taken, held by models, old names, "
                        "deleted models or the engine config")

    def record_rename(self, old: str, new: str, label: str | None) -> None:
        with self.lock:
            self.saved_aliases.pop(new, None)
            for alias, target in list(self.saved_aliases.items()):
                if target == old:
                    self.saved_aliases[alias] = new
            self.saved_aliases[old] = new
            kept = self.labels.pop(old, "")
            if label is None and kept:
                self.labels[new] = kept
            elif label:
                self.labels[new] = label
            if old in self.restricted:
                self.restricted[new] = self.restricted.pop(old)
            self._write()
        log.info("%s is now served as %s; %s stays as a hidden old name", old, new, old)

    def record_label(self, name: str, label: str) -> None:
        with self.lock:
            if label:
                self.labels[name] = label
            else:
                self.labels.pop(name, None)
            self._write()

    def record_restricted(self, name: str, restricted: bool) -> None:
        with self.lock:
            self.restricted[name] = restricted
            self._write()

    def record_delete(self, name: str) -> list[str]:
        with self.lock:
            dropped = sorted(old for old, target in self.saved_aliases.items() if target == name)
            for old in dropped:
                del self.saved_aliases[old]
            self.labels.pop(name, None)
            self.restricted.pop(name, None)
            self.retired.add(name)
            self._write()
        log.info("%s is deleted; its name is retired so a later pull gets a fresh one, and its old names %s are dropped",
                 name, ", ".join(dropped) or "(none)")
        return dropped


def new_local_name(name) -> ModelName:
    if not isinstance(name, str) or not name:
        raise ValueError("name is required: the new name to serve the model as")
    try:
        parsed = parse_name(name)
    except ModelNotFound as error:
        raise ValueError(str(error)) from error
    if parsed.host != LOCAL_HOST:
        raise ValueError(f"{name} names another host; a model is renamed to a short name such as qwen3-8b-q4km")
    return parsed
