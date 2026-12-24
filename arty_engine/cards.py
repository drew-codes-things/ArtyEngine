import math
import re

from .backend import Backend
from .gpu import NVIDIA_BACKENDS, Card, CardLink, GpuMemory, cards_by_uuid, named_devices, names_cards_by_uuid
from .model_settings import BY_LAYER, BY_TENSOR, LIST_SEPARATOR, NO_SPLIT, CardShare

NO_DEVICE = "none"
SLOWEST_FAST_LINK = CardLink(generation=3, width=16)
LONGEST_USUAL_CONTEXT = 32768
BETWEEN_WEIGHTS = re.compile("[,/]+")


def listed_card_status(card: Card) -> dict:
    return {"id": card.id or None, "name": card.name, "free_mb": card.memory.free_mb if card.memory else None,
            "total_mb": card.memory.total_mb if card.memory else None}


def share_on(shares: tuple[CardShare, ...], ids: set[str]) -> float:
    return sum(share.weight for share in shares if share.id in ids) / sum(share.weight for share in shares)


def last_value(arguments: list[str], flags: tuple[str, ...]) -> str:
    last = ""
    for argument, following in zip(arguments, [*arguments[1:], ""]):
        flag, joined, value = argument.partition("=")
        if flag in flags:
            last = value if joined else following
    return last


def are_alike(cards: list[Card]) -> bool:
    return len({(card.name, card.memory and card.memory.total_mb) for card in cards}) == 1


def visible_in_order(cards: list[Card], backend: Backend, environment) -> tuple[list[Card], bool]:
    limit = environment.get(backend.card_list_variable)
    listed = cards_by_uuid(cards, [card.id for card in cards], limit) if names_cards_by_uuid(limit) else None
    if listed:
        return listed, True
    return cards, are_alike(cards) or backend.name not in NVIDIA_BACKENDS


def split_weights(split: str) -> list[float] | None:
    try:
        weights = [float(weight) for weight in BETWEEN_WEIGHTS.split(split.rstrip(",/"))] if split else []
    except ValueError:
        return None
    return weights if all(math.isfinite(weight) and weight >= 0 for weight in weights) else None


def main_card(cards: list[Card], number: str) -> list[Card]:
    return cards[int(number):][:1] if number.isdigit() else []


def can_be_weighed(cards: list[Card]) -> bool:
    return bool(cards) and len({card.id for card in cards if card.memory}) == len(cards)


def fractions_by_arguments(arguments: list[str], cards: list[Card], backend: Backend, environment) -> dict[str, float] | None:
    devices = last_value(arguments, ("-dev", "--device"))
    if devices == NO_DEVICE:
        return {}
    mode = last_value(arguments, ("-sm", "--split-mode")) or BY_LAYER
    split = last_value(arguments, ("-ts", "--tensor-split"))
    used, order_is_known = visible_in_order(cards, backend, environment) if cards else ([], False)
    goes_by_position = devices or split or mode == NO_SPLIT
    if mode not in (BY_LAYER, NO_SPLIT) or last_value(arguments, ("-ot", "--override-tensor")) or (goes_by_position and not order_is_known):
        return None
    if devices:
        used = named_devices(used, devices.split(LIST_SEPARATOR)) or []
    if mode == NO_SPLIT:
        used = main_card(used, last_value(arguments, ("-mg", "--main-gpu")) or "0")
    weights = split_weights(split)
    if weights is None or not can_be_weighed(used):
        return None
    weights = weights[:len(used)]
    if not any(weights):
        weights = [card.memory.free_mb for card in used]
    whole = sum(weights)
    return {card.id: weight / whole for card, weight in zip(used, weights) if weight and card.id} if 0 < whole < math.inf else None


def choosable_cards(cards: list[Card], backend: Backend, environment) -> tuple[list[Card], str]:
    variable = backend.card_list_variable
    if not variable:
        return [], f"the {backend.name} backend cannot keep a model on chosen cards (cuda and rocm can)"
    numbering = next((name for name in backend.variables_that_number_cards if name in environment), "")
    if numbering:
        return [], f"{numbering} is set for the engine and picks cards by number; list card ids in {variable} instead"
    with_id = [card for card in cards if card.id]
    limit = environment.get(variable)
    if limit is None:
        return with_id, ""
    allowed = cards_by_uuid(with_id, [card.id for card in with_id], limit) if names_cards_by_uuid(limit) else None
    if allowed is None:
        return [], f"{variable} is set for the engine to {limit!r}, which does not list ids of cards in this machine"
    return allowed, ""


def problem_with(shares: tuple[CardShare, ...], cards: list[Card], backend: Backend, environment) -> str:
    choosable, problem = choosable_cards(cards, backend, environment)
    if problem:
        return problem
    ids = {card.id for card in choosable}
    missing = [share.id for share in shares if share.id not in ids]
    if not missing:
        return ""
    present = ", ".join(f"{card.name} ({card.id})" for card in choosable) or "none"
    return f"the engine finds no card {' and no card '.join(missing)}; cards it can use: {present}"


def chosen_memories(shares: tuple[CardShare, ...], cards: list[Card]) -> list[GpuMemory] | None:
    found = {card.id: card.memory for card in cards if card.id}
    memories = [found.get(share.id) for share in shares]
    return None if None in memories else memories


def room_mb(shares: tuple[CardShare, ...], cards: list[Card], returned_mb: dict[str, float] | None = None) -> int | None:
    memories = chosen_memories(shares, cards)
    if memories is None:
        return None
    returned = returned_mb or {}
    return int(min(min(memory.total_mb, memory.free_mb + returned.get(share.id, 0)) / share_on(shares, {share.id})
                   for share, memory in zip(shares, memories)))


def suggested_split_mode(cards: list[Card], links: dict[str, CardLink], context: int, refusal: str = "") -> tuple[str, str]:
    if not are_alike(cards):
        return BY_LAYER, "the cards are not alike"
    if any(card.id not in links for card in cards):
        return BY_LAYER, "the speed of a card's link is unknown"
    slowest = min((links[card.id] for card in cards), key=lambda link: link.speed)
    described = f"PCIe {slowest.generation} x{slowest.width}"
    if slowest.speed < SLOWEST_FAST_LINK.speed:
        return BY_LAYER, f"a card's link is slow ({described})"
    if context > LONGEST_USUAL_CONTEXT:
        return BY_LAYER, f"a context above {LONGEST_USUAL_CONTEXT} is for very long prompts"
    if refusal:
        return BY_LAYER, refusal
    return BY_TENSOR, (f"the cards are alike and their links are fast ({described}), so replies should be quicker "
                       "(not tried on two real cards)")
