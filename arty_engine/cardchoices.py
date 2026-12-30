import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

from .config import configured_for, display_or_empty
from .model_settings import ANY_CARD, GPU_CHOICE, card_shares, check_beside_card_choice, gpu_choice
from .tuning import write_json

log = logging.getLogger("arty-engine.cards")

CHOICES_FILE = "model-cards.json"
FROM_FILE, FROM_APP, FROM_NOTHING = "file", "app", "nothing"
SET_IN_WORDS = {FROM_FILE: f"{GPU_CHOICE} in model_settings", FROM_APP: "chosen in an app", FROM_NOTHING: "not set"}


@dataclass(frozen=True)
class CardSetting:
    settings: dict
    set_by: str
    note: str = ""

    @property
    def gpu(self):
        return self.settings.get(GPU_CHOICE, ANY_CARD)

    def describe(self) -> dict:
        return {GPU_CHOICE: self.gpu, "set_by": self.set_by, "note": self.note}


def cards_in_words(settings: dict) -> str:
    return " and ".join(share.id for share in card_shares(settings)) or "any card"


def is_choice(value) -> bool:
    try:
        gpu_choice(value, GPU_CHOICE)
    except ValueError:
        return False
    return True


def read_choices(path: Path) -> dict:
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(saved, dict) or not isinstance(saved.get("models"), dict):
            raise ValueError("it holds no models")
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError) as error:
        log.warning("could not read the cards chosen in an app in %s (%s); the settings in engine.json count", path, error)
        return {}
    full_names_last = sorted(saved["models"].items(), key=lambda entry: entry[0] == display_or_empty(entry[0]))
    return {display_or_empty(name): value for name, value in full_names_last if display_or_empty(name) and is_choice(value)}


class CardChoices:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.choices = read_choices(path)
        self.reported: set[str] = set()

    def over(self, settings: dict, model_name: str, resolve) -> CardSetting:
        in_file = CardSetting(settings, FROM_FILE if GPU_CHOICE in settings else FROM_NOTHING)
        chosen = configured_for(self.choices, model_name, resolve)
        if chosen is None:
            return in_file
        with_choice = {**settings, GPU_CHOICE: chosen}
        try:
            check_beside_card_choice(model_name, with_choice)
        except ValueError as error:
            return self._left_out(in_file, model_name, str(error))
        return CardSetting(with_choice, FROM_APP)

    def _left_out(self, in_file: CardSetting, model_name: str, problem: str) -> CardSetting:
        note = f"the card chosen in an app is not used: {problem}"
        if model_name not in self.reported:
            self.reported.add(model_name)
            log.warning("%s: %s", model_name, note)
        return CardSetting(in_file.settings, in_file.set_by, note)

    def names_a_card(self) -> bool:
        return any(choice != ANY_CARD for choice in self.choices.values())

    def choose(self, model_name: str, choice, resolve) -> None:
        self._change(model_name, {model_name: choice}, resolve)
        log.info("%s: %s chosen in an app, which counts over engine.json from its next load", model_name,
                 cards_in_words({GPU_CHOICE: choice}))

    def forget(self, model_name: str, resolve) -> None:
        self._change(model_name, {}, resolve)
        log.info("%s: the choice made in an app is taken back, so engine.json counts from its next load", model_name)

    def _change(self, model_name: str, chosen: dict, resolve) -> None:
        with self.lock:
            others = {name: choice for name, choice in self.choices.items() if model_name not in (name, resolve(name))}
            write_json(self.path, {"models": {**others, **chosen}})
            self.choices = {**others, **chosen}
            self.reported.discard(model_name)
