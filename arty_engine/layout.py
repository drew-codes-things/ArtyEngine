import argparse
import json
import logging
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, replace

from .autoctx import usable_mb
from .cardchoices import FROM_NOTHING
from .cards import choosable_cards, listed_card_status, suggested_split_mode
from .config import load_config
from .gguf import GgufError
from .gpu import Card
from .keys import client_headers
from .model_settings import ANY_CARD, BY_LAYER, BY_TENSOR, GPU_CHOICE, RPC_ALWAYS, SPLIT_MODE, set_by_position
from .rename import error_text
from .runner import is_laid_out_on_the_cpu
from .store import ModelNotFound

log = logging.getLogger("arty-engine.layout")

REQUEST_TIMEOUT_SECONDS = 120
SPLIT_WORDS = {BY_LAYER: "by layers", BY_TENSOR: "inside each layer"}
UNREADABLE_MODEL = (ModelNotFound, GgufError, OSError, ValueError, RecursionError)


@dataclass(frozen=True)
class Need:
    model: str
    needed_mb: int | None = None
    context: int | None = None
    now: object = ANY_CARD
    now_set_by: str = FROM_NOTHING
    is_main: bool = False
    is_configured: bool = False
    obstacle: str = ""
    split_refusal: str = ""


@dataclass(frozen=True)
class Placement:
    need: Need
    gpu: object
    why: str
    split_mode: str | None = None

    @property
    def settings(self) -> dict:
        kind = {SPLIT_MODE: self.split_mode} if self.split_mode not in (None, BY_LAYER) else {}
        return {GPU_CHOICE: self.gpu, **kind}

    def describe(self) -> dict:
        return {"model": self.need.model, "needed_mb": self.need.needed_mb, "context_length": self.need.context,
                "now": self.need.now, "now_set_by": self.need.now_set_by, GPU_CHOICE: self.gpu, SPLIT_MODE: self.split_mode,
                "why": self.why}


def in_order_of_claim(need: Need) -> tuple:
    return not need.is_main, not need.is_configured, -(need.needed_mb or 0), need.model


def cards_for_a_split(needed_mb: int, room: dict[str, int], overhead_mb: int) -> list[str]:
    chosen = []
    for card_id in sorted(room, key=room.get, reverse=True):
        chosen.append(card_id)
        extra_overhead_mb = overhead_mb * (len(chosen) - 1)
        if len(chosen) > 1 and needed_mb + extra_overhead_mb <= sum(room[taken] for taken in chosen):
            return chosen
    return []


def place(need: Need, room: dict[str, int], left: dict[str, int], overhead_mb: int) -> Placement:
    if need.obstacle:
        return Placement(need, ANY_CARD, need.obstacle)
    needed = need.needed_mb
    beside_others = [card_id for card_id in left if left[card_id] >= needed]
    if beside_others:
        chosen = min(beside_others, key=left.get)
        left[chosen] -= needed
        return Placement(need, chosen, "fits on this card beside the models placed there before it")
    alone = [card_id for card_id in room if room[card_id] >= needed]
    if alone:
        chosen = max(alone, key=left.get)
        left[chosen] -= needed
        return Placement(need, chosen, "fits on this card, but takes turns with the other models there")
    split = cards_for_a_split(needed, room, overhead_mb)
    if not split:
        return Placement(need, ANY_CARD, "larger than all cards together, so the runtime fits what it can")
    whole = sum(room[card_id] for card_id in split)
    for card_id in split:
        left[card_id] -= (needed + overhead_mb * (len(split) - 1)) * room[card_id] // whole
    return Placement(need, [{"id": card_id, "weight": room[card_id]} for card_id in split],
                     "too large for one card, so it is split by the memory of each")


def room_on(cards: list[Card]) -> dict[str, int]:
    usable = {card.id: usable_mb(card.memory.total_mb) for card in cards if card.memory}
    return {card_id: megabytes for card_id, megabytes in usable.items() if megabytes}


def placements(needs: list[Need], room: dict[str, int], overhead_mb: int) -> list[Placement]:
    left = dict(room)
    return [place(need, room, left, overhead_mb) for need in sorted(needs, key=in_order_of_claim)]


def obstacle_to_choosing(plan) -> str:
    by_position = set_by_position(plan.settings)
    if by_position:
        return f"its {', '.join(by_position)} in model_settings already lays it out"
    if plan.settings.get("rpc") == RPC_ALWAYS:
        return "it always runs on rpc workers"
    if is_laid_out_on_the_cpu(plan):
        return "its settings keep part of it on the processor"
    return ""


def need_of(pool, model) -> Need:
    setting = pool.card_setting(model.name)
    settings = setting.settings
    known = {"model": model.name, "now": setting.gpu, "now_set_by": setting.set_by,
             "is_main": model.name == pool.main_model(), "is_configured": bool(settings)}
    if not model.runnable:
        return Need(**known, obstacle=model.unrunnable_reason)
    try:
        context = settings.get("ctx") or model.params.get("num_ctx") or pool.config.default_ctx
        plan = pool.plan(model, context, without_measured=True)
        return Need(**known, needed_mb=pool.full_estimate_mb(plan), context=plan.ctx, obstacle=obstacle_to_choosing(plan),
                    split_refusal=pool.split_refusal(plan, BY_TENSOR))
    except UNREADABLE_MODEL as error:
        log.warning("could not work out the memory %s needs: %s", model.name, error)
        return Need(**known, obstacle="the memory it needs could not be worked out; the engine log says why")


def with_split_mode(placement: Placement, cards: list[Card], links: dict) -> Placement:
    if isinstance(placement.gpu, str):
        return placement
    chosen = {share["id"] for share in placement.gpu}
    mode, reason = suggested_split_mode([card for card in cards if card.id in chosen], links, placement.need.context or 0,
                                        placement.need.split_refusal)
    return replace(placement, split_mode=mode, why=f"{placement.why}, {SPLIT_WORDS[mode]} because {reason}")


def suggest(engine, needs: list[Need] | None = None) -> dict:
    pool = engine.pool
    listed = pool.cards()
    described = [listed_card_status(card) for card in listed]
    choosable, problem = choosable_cards(listed, pool.backend, os.environ)
    room = room_on(choosable)
    if not problem and len(room) < 2:
        problem = "fewer than two cards with a readable id and memory were found, so there is nothing to choose"
    if problem:
        return {"cards": described, "models": [], "model_settings": {}, "vram_budget_mb": pool.config.vram_budget_mb,
                "suggested_vram_budget_mb": None, "note": problem}
    needs = [need_of(pool, model) for model in engine.listed_models()] if needs is None else needs
    placed = placements(needs, room, pool.config.load_overhead_mb)
    links = pool.card_links()
    placed = [with_split_mode(placement, choosable, links) for placement in placed]
    return {"cards": described, "models": [placement.describe() for placement in placed],
            "model_settings": {placement.need.model: placement.settings for placement in placed
                               if placement.gpu != ANY_CARD},
            "vram_budget_mb": pool.config.vram_budget_mb, "suggested_vram_budget_mb": sum(room.values()), "note": ""}


def asked_layout(base_url: str) -> dict:
    request = urllib.request.Request(f"{base_url.rstrip('/')}/api/gpu-layout", headers=client_headers())
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        return json.loads(response.read())


def choice_words(choice, names: dict[str, str]) -> str:
    if isinstance(choice, str):
        return names.get(choice, choice)
    whole = sum(share["weight"] for share in choice)
    return "split over " + " and ".join(f"{names.get(share['id'], share['id'])} ({share['weight'] / whole:.0%})" for share in choice)


def report_cards(cards: list[dict]) -> dict[str, str]:
    print("cards:" if cards else "no card was found")
    for card in cards:
        memory = "memory not readable" if card["total_mb"] is None else f"{card['free_mb']} MiB free of {card['total_mb']} MiB"
        print(f"  {card['id'] or 'no readable id'}  {card['name']}, {memory}")
    return {card["id"]: f"{card['name']} {card['id']}" for card in cards if card["id"]}


def report(answer: dict) -> None:
    names = report_cards(answer["cards"])
    if answer["note"]:
        print(f"no layout is suggested: {answer['note']}")
        return
    print("suggested:")
    for entry in answer["models"]:
        needed = "" if entry["needed_mb"] is None else f", needs {entry['needed_mb']} MiB at context {entry['context_length']}"
        print(f"  {entry['model']}{needed}: {choice_words(entry[GPU_CHOICE], names)}; {entry['why']}")
    if not answer["model_settings"]:
        print("nothing needs a card of its own, so there is nothing to add")
        return
    print(f"to use it, add this to engine.json beside each model's other settings, set vram_budget_mb to "
          f"{answer['suggested_vram_budget_mb']} (now {answer['vram_budget_mb']}) and restart the engine:")
    print(json.dumps({"model_settings": answer["model_settings"]}, indent=2))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="arty-engine gpu-layout",
                                     description="List the engine's graphics cards and suggest which card each installed "
                                                 "model should run on. Nothing is loaded or changed.")
    parser.add_argument("--json", action="store_true", help="print the engine's whole answer as JSON")
    parser.add_argument("--engine", default="", help="the engine's address (default: the listen address in the engine config)")
    arguments = parser.parse_args(argv)
    base_url = arguments.engine or f"http://{load_config().listen}"
    try:
        answer = asked_layout(base_url)
    except urllib.error.HTTPError as error:
        print(f"no layout: {error_text(error)}", file=sys.stderr)
        return 1
    except (urllib.error.URLError, OSError, ValueError) as error:
        print(f"couldn't reach the engine at {base_url}: {error}", file=sys.stderr)
        return 1
    if arguments.json:
        print(json.dumps(answer, indent=2))
    else:
        report(answer)
    return 0
