from .backend import Backend
from .gpu import Card, GpuMemory, cards_by_uuid, names_cards_by_uuid
from .model_settings import CardShare


def listed_card_status(card: Card) -> dict:
    return {"id": card.id or None, "name": card.name, "free_mb": card.memory.free_mb if card.memory else None,
            "total_mb": card.memory.total_mb if card.memory else None}


def share_on(shares: tuple[CardShare, ...], ids: set[str]) -> float:
    if not shares or not ids:
        return 1
    return sum(share.weight for share in shares if share.id in ids) / sum(share.weight for share in shares)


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
