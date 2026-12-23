import re
from dataclasses import dataclass, replace

from .extracatalogue import (C_LIBRARY, CARD, DISK, DRIVER, MEMORY, MEMORY_TOGETHER, PROCESSOR, SYSTEM, VIDEO_MEMORY, WINDOWS_VERSION,
                             ExtraRuntime)
from .extrafacts import CardFacts, MachineFacts
from .hardware import AMD, INTEL, NVIDIA
from .processor import LINUX, MAC, WINDOWS

MET, NOT_MET, NOT_SURE = "met", "not met", "not sure"
UNREAD = "could not be read"
MB_PER_GB = 1024
SHARE_A_FULL_SIZE_SHOWS = 0.94
SYSTEM_NAMES = {LINUX: "Linux", WINDOWS: "Windows", MAC: "macOS"}
VERSION_NUMBERS = re.compile(r"\d+(?:\.\d+)*")


@dataclass(frozen=True)
class Line:
    kind: str
    needs: str
    has: str
    status: str
    source: str = ""
    read_on: str = ""

    @property
    def in_words(self) -> str:
        if self.status == NOT_SURE:
            return f"not sure: needs {self.needs}, {self.has}"
        return f"needs {self.needs}, you have {self.has}"

    def describe(self) -> dict:
        return {"kind": self.kind, "needs": self.needs, "has": self.has, "status": self.status, "source": self.source,
                "read_on": self.read_on}


def version_of(text: str) -> tuple[int, ...] | None:
    return tuple(int(part) for part in text.split(".")) if VERSION_NUMBERS.fullmatch(text) else None


def status_of(is_met: bool | None) -> str:
    return NOT_SURE if is_met is None else MET if is_met else NOT_MET


def any_of(answers) -> bool | None:
    answers = list(answers)
    return True if True in answers else None if None in answers else False


def either(names: list[str]) -> str:
    return " or ".join(names)


def in_gb(size_mb: int) -> str:
    return f"{round(size_mb / MB_PER_GB)} GB"


def amount(size_mb: int, needed_gb: int, is_met: bool) -> str:
    if is_met or round(size_mb / MB_PER_GB) < needed_gb:
        return in_gb(size_mb)
    return f"{int(size_mb * 10 / MB_PER_GB) / 10} GB"


def check_size(size_mb: int | None, needed_gb: int, share: float) -> tuple[str, bool | None]:
    if size_mb is None:
        return UNREAD, None
    is_met = size_mb >= needed_gb * MB_PER_GB * share
    return amount(size_mb, needed_gb, is_met), is_met


def check_system(requirement: dict, facts: MachineFacts) -> tuple:
    needs = either([SYSTEM_NAMES[name] for name in requirement["any_of"]])
    if not facts.system:
        return needs, UNREAD, None
    return needs, SYSTEM_NAMES[facts.system], facts.system in requirement["any_of"]


def processor_words(architecture: str, instructions: str) -> str:
    return f"{architecture} with {instructions.upper()}" if instructions else architecture


def check_processor(requirement: dict, facts: MachineFacts) -> tuple:
    kinds = [processor_words(one["architecture"], one.get("instructions", "")) for one in requirement["any_of"]]
    needs = f"a processor of the kind {either(kinds)}"
    if not facts.architecture:
        return needs, UNREAD, None
    wanted = next((one.get("instructions", "") for one in requirement["any_of"] if one["architecture"] == facts.architecture), None)
    if wanted is None:
        return needs, facts.architecture, False
    has_them = facts.instructions.get(wanted) if wanted else True
    if has_them is None:
        return needs, f"whether this {facts.architecture} processor has {wanted.upper()} {UNREAD}", None
    return needs, processor_words(facts.architecture, wanted) if has_them else f"{facts.architecture} without {wanted.upper()}", has_them


def is_wanted_card(option: dict, card: CardFacts) -> bool | None:
    if not card.vendor:
        return None
    if card.vendor != option["vendor"]:
        return False
    if card.vendor == AMD:
        return card.target in option["targets"] if card.target else None
    if card.vendor == INTEL:
        return None
    compute = version_of(card.compute)
    if compute is None:
        return None
    newest = version_of(option.get("compute_to", ""))
    return compute >= version_of(option["compute_from"]) and (newest is None or compute <= newest)


def suits(requirement: dict, card: CardFacts) -> bool | None:
    return any_of(is_wanted_card(option, card) for option in requirement["any_of"])


def check_card(requirement: dict, facts: MachineFacts) -> tuple:
    if facts.cards is None:
        return requirement["words"], f"the graphics card {UNREAD}", None
    names = ", ".join(card.name for card in facts.cards) or "no graphics card"
    return requirement["words"], names, any_of(suits(requirement, card) for card in facts.cards)


def most_video_memory_mb(facts: MachineFacts, needed_gb: int) -> int | None:
    if facts.cards is None:
        return None
    largest = max((card.memory_mb for card in facts.cards if card.memory_mb is not None), default=0)
    is_enough = largest >= needed_gb * MB_PER_GB * SHARE_A_FULL_SIZE_SHOWS
    return largest if is_enough or all(card.memory_mb is not None for card in facts.cards) else None


def check_video_memory(requirement: dict, facts: MachineFacts) -> tuple:
    needed = requirement["minimum_gb"]
    return f"{needed} GB of video memory", *check_size(most_video_memory_mb(facts, needed), needed, SHARE_A_FULL_SIZE_SHOWS)


def check_driver(requirement: dict, facts: MachineFacts) -> tuple:
    minimum = requirement["minimum"].get(facts.system, "")
    needs = f"NVIDIA driver {minimum or either(sorted(set(requirement['minimum'].values())))} or newer"
    if facts.cards and all(card.vendor and card.vendor != NVIDIA for card in facts.cards):
        return needs, "a card that needs no NVIDIA driver", True
    found = version_of(facts.driver)
    if found is None or not minimum:
        return needs, f"the driver version {UNREAD}", None
    broken = requirement.get("broken", {}).get(facts.system)
    if broken and version_of(broken["from"]) <= found < version_of(broken["fixed_in"]):
        return f"{needs}, but {broken['from']} only from {broken['fixed_in']}", facts.driver, False
    return needs, facts.driver, found >= version_of(minimum)


def check_memory(requirement: dict, facts: MachineFacts) -> tuple:
    needed = requirement["minimum_gb"]
    has, is_met = check_size(facts.memory_mb, needed, SHARE_A_FULL_SIZE_SHOWS)
    return f"{needed} GB of memory", f"{has} (a limit set for the engine)" if facts.memory_is_limited else has, is_met


def check_memory_together(requirement: dict, facts: MachineFacts) -> tuple:
    needed = requirement["minimum_gb"]
    needs = f"{needed} GB of memory and video memory together"
    video_mb = most_video_memory_mb(facts, needed)
    if facts.memory_mb is None or video_mb is None:
        return needs, UNREAD, None
    has, is_met = check_size(facts.memory_mb + video_mb, needed, SHARE_A_FULL_SIZE_SHOWS)
    return needs, f"{has} (a limit set for the engine)" if facts.memory_is_limited else has, is_met


def check_disk(requirement: dict, facts: MachineFacts) -> tuple:
    needed = requirement["minimum_gb"]
    return f"{needed} GB of free disk", *check_size(facts.disk_free_mb, needed, 1)


def check_c_library(requirement: dict, facts: MachineFacts) -> tuple:
    needs = f"glibc {requirement['minimum']} or newer on Linux"
    if facts.system and facts.system != LINUX:
        return needs, f"{SYSTEM_NAMES[facts.system]}, which needs none", True
    found = version_of(facts.c_library)
    if found is None:
        return needs, f"the glibc version {UNREAD}", None
    return needs, facts.c_library, found >= version_of(requirement["minimum"])


def check_windows_version(requirement: dict, facts: MachineFacts) -> tuple:
    needs = f"{requirement['words']} or newer on Windows"
    if facts.system and facts.system != WINDOWS:
        return needs, f"{SYSTEM_NAMES[facts.system]}, which needs none", True
    found = version_of(facts.windows_version)
    if found is None:
        return needs, f"the Windows version {UNREAD}", None
    return needs, f"version {facts.windows_version}", found >= version_of(requirement["minimum"])


CHECKS = {SYSTEM: check_system, PROCESSOR: check_processor, CARD: check_card, VIDEO_MEMORY: check_video_memory,
          DRIVER: check_driver, MEMORY: check_memory, MEMORY_TOGETHER: check_memory_together, DISK: check_disk,
          C_LIBRARY: check_c_library, WINDOWS_VERSION: check_windows_version}


def with_the_suitable_cards(entry: ExtraRuntime, facts: MachineFacts) -> MachineFacts:
    wanted = next((requirement for requirement in entry.requirements if requirement["kind"] == CARD), None)
    suitable = tuple(card for card in facts.cards or () if wanted and suits(wanted, card))
    return replace(facts, cards=suitable) if suitable else facts


def check(entry: ExtraRuntime, facts: MachineFacts) -> list[Line]:
    suitable = with_the_suitable_cards(entry, facts)
    lines = []
    for requirement in entry.requirements:
        needs, has, is_met = CHECKS[requirement["kind"]](requirement, suitable)
        if requirement.get("note"):
            needs = f"{needs} ({requirement['note']})"
        lines.append(Line(requirement["kind"], needs, has, status_of(is_met), requirement["source"], requirement["read_on"]))
    return lines


def can_run(lines: list[Line]) -> bool:
    return all(line.status == MET for line in lines)


def why_not(lines: list[Line]) -> str:
    blocking = [line for line in lines if line.status == NOT_MET] or [line for line in lines if line.status == NOT_SURE]
    return "; ".join(line.in_words for line in blocking)
