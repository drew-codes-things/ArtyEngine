import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass

from . import layout
from .autoctx import usable_mb
from .cardchoices import FROM_FILE
from .cards import listed_card_status, problem_with, share_on
from .config import load_config
from .gpu import Card
from .keys import client_headers
from .model_settings import ANY_CARD, GPU_CHOICE, SPLIT_MODE, card_shares, check_one_model
from .rename import error_text

ROUTE = "/api/model-cards"
TIMEOUT_SECONDS = 120
WHAT_TO_SEND = f"{GPU_CHOICE} is required: {ANY_CARD}, {FROM_FILE} for the setting in engine.json, one card id, or a list of cards"
NO_MEMORY_READ = "the memory of the cards could not be read"
FITS_WORDS = {True: "fits", False: "does not fit", None: "not known whether it fits"}


class CardRefused(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Room:
    on_cards: dict[str, int]
    for_auto_mb: list[int]
    overhead_mb: int


def room_in(pool) -> Room:
    memories = pool._cards_the_runner_can_use({}) or []
    return Room(layout.room_on(pool.cards()), [usable_mb(memory.total_mb) for memory in memories], pool.config.load_overhead_mb)


def fit_of(pool, need: layout.Need, settings: dict, room: Room) -> tuple[bool | None, str]:
    shares = card_shares(settings)
    problem = problem_with(shares, pool.cards(), pool.backend, os.environ) if shares else ""
    if problem or need.obstacle:
        return (False, problem) if problem else (None, need.obstacle)
    if not shares:
        if not room.for_auto_mb:
            return None, NO_MEMORY_READ
        needed_mb = need.needed_mb + room.overhead_mb * (len(room.for_auto_mb) - 1)
        return in_words(needed_mb <= sum(room.for_auto_mb), needed_mb, sum(room.for_auto_mb))
    if any(share.id not in room.on_cards for share in shares):
        return None, NO_MEMORY_READ
    needed_mb = need.needed_mb + room.overhead_mb * (len(shares) - 1)
    room_mb = int(min(room.on_cards[share.id] / share_on(shares, {share.id}) for share in shares))
    return in_words(needed_mb <= room_mb, needed_mb, room_mb)


def in_words(fits: bool, needed_mb: int, room_mb: int) -> tuple[bool, str]:
    return fits, f"it needs {needed_mb} MiB, and there is room for {room_mb} MiB when nothing else is loaded"


def card_entry(card: Card) -> dict:
    return {**listed_card_status(card), "room_mb": usable_mb(card.memory.total_mb) if card.memory else None}


def is_waiting(pool, name: str, settings: dict) -> bool:
    return any(card_shares(runner.plan.settings) != card_shares(settings) for runner in pool.loaded() if runner.name == name)


def describe(pool, need: layout.Need, room: Room, suggested: dict | None) -> dict:
    setting = pool.card_setting(need.model)
    fits, why = fit_of(pool, need, setting.settings, room)
    return {"model": need.model, **setting.describe(),
            "in_file": pool.config.settings_for(need.model, pool.resolve_name).get(GPU_CHOICE),
            "needed_mb": need.needed_mb, "context_length": need.context, "fits": fits, "fits_why": why,
            "waits_for_next_load": is_waiting(pool, need.model, setting.settings),
            "suggested": {key: suggested[key] for key in (GPU_CHOICE, SPLIT_MODE, "why")} if suggested else None}


def listing(engine) -> dict:
    pool = engine.pool
    needs = [layout.need_of(pool, model) for model in engine.listed_models()]
    layout_now, room = layout.suggest(engine, needs), room_in(pool)
    suggested = {entry["model"]: entry for entry in layout_now["models"]}
    return {"cards": [card_entry(card) for card in pool.cards()],
            "models": [describe(pool, need, room, suggested.get(need.model)) for need in needs],
            "note": layout_now["note"]}


def check_choice(pool, name: str, choice) -> None:
    settings = {**pool.config.settings_for(name, pool.resolve_name), GPU_CHOICE: choice}
    try:
        check_one_model(name, settings, {known for worker in pool.config.workers for known in (worker.label, worker.address)})
    except ValueError as error:
        raise CardRefused(400, str(error)) from error
    shares = card_shares(settings)
    problem = problem_with(shares, pool.cards(), pool.backend, os.environ) if shares else ""
    if problem:
        raise CardRefused(409, f"{name} cannot be set to run on chosen cards: {problem}")


def choose(pool, model, request: dict) -> dict:
    if GPU_CHOICE not in request:
        raise CardRefused(400, WHAT_TO_SEND)
    choice = request[GPU_CHOICE]
    if choice == FROM_FILE:
        pool.card_choices.forget(model.name, pool.resolve_name)
    else:
        check_choice(pool, model.name, choice)
        pool.card_choices.choose(model.name, choice, pool.resolve_name)
    setting = pool.card_setting(model.name)
    waits = is_waiting(pool, model.name, setting.settings)
    when = (f"{model.name} is loaded now and stays where it is; this counts from its next load" if waits
            else f"this counts from the next load of {model.name}")
    return {"model": model.name, **setting.describe(), "waits_for_next_load": waits, "when": when}


def asked(base_url: str, body: dict | None = None) -> dict:
    request = urllib.request.Request(f"{base_url.rstrip('/')}{ROUTE}", data=None if body is None else json.dumps(body).encode(),
                                     headers=client_headers())
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return json.loads(response.read())


def report(answer: dict) -> None:
    names = layout.report_cards(answer["cards"])
    for entry in answer["models"]:
        waits = ", from its next load" if entry["waits_for_next_load"] else ""
        print(f"{entry['model']}: {layout.choice_words(entry[GPU_CHOICE], names)} (set by: {entry['set_by']}){waits}; "
              f"{FITS_WORDS[entry['fits']]}: {entry['fits_why']}")
        if entry["note"]:
            print(f"  {entry['note']}")
        if entry["suggested"]:
            print(f"  suggested: {layout.choice_words(entry['suggested'][GPU_CHOICE], names)}; {entry['suggested']['why']}")
    if answer["note"]:
        print(f"no card is suggested: {answer['note']}")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="arty-engine model-cards",
                                     description="List which graphics card each installed model runs on and who chose it, or "
                                                 "choose one without editing engine.json. A choice counts from the next load.")
    parser.add_argument("--json", action="store_true", help="print the engine's whole answer as JSON")
    parser.add_argument("--engine", default="", help="the engine's address (default: the listen address in the engine config)")
    setting = parser.add_subparsers(dest="action").add_parser("set", help="choose the card of a model")
    setting.add_argument("model", help="an installed model")
    setting.add_argument("card", help=f"a card id as listed, {ANY_CARD} to leave it to the runtime, or {FROM_FILE} to go back to "
                                      "the setting in engine.json")
    arguments = parser.parse_args(argv)
    base_url = arguments.engine or f"http://{load_config().listen}"
    body = {"model": arguments.model, GPU_CHOICE: arguments.card} if arguments.action == "set" else None
    try:
        answer = asked(base_url, body)
    except urllib.error.HTTPError as error:
        print(f"not done: {error_text(error)}", file=sys.stderr)
        return 1
    except (urllib.error.URLError, OSError, ValueError) as error:
        print(f"couldn't reach the engine at {base_url}: {error}", file=sys.stderr)
        return 1
    if arguments.json:
        print(json.dumps(answer, indent=2))
    elif body:
        print(f"{answer['model']}: {layout.choice_words(answer[GPU_CHOICE], {})} (set by: {answer['set_by']}); {answer['when']}")
    else:
        report(answer)
    return 0
