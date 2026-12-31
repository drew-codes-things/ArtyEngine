import re
from pathlib import Path

from . import system

SYSCTL = ("/usr/sbin/sysctl", "-n")
MEMORY_BYTES = (*SYSCTL, "hw.memsize")
CARD_LIMIT_MB = (*SYSCTL, "iogpu.wired_limit_mb")
CHIP_NAME = (*SYSCTL, "machdep.cpu.brand_string")
MEMORY_PAGES = ("/usr/bin/vm_stat",)
QUARANTINE = "com.apple.quarantine"
QUARANTINE_OF = ("/usr/bin/xattr", "-p", QUARANTINE)
QUARANTINE_FLAGS = re.compile(r"[0-9a-fA-F]{1,8}(?=;)")
APPROVED_BY_THE_OWNER = 0x40
NUMBER = r"[0-9]{1,15}"
PAGE_SIZE = re.compile(rf"\(page size of (?!0)({NUMBER}) bytes\)")
PAGE_COUNT = re.compile(rf'^"?([^":]+)"?:\s+({NUMBER})\.?\s*$', re.MULTILINE)
PAGES_THAT_CAN_BE_USED = ("Pages free", "Pages purgeable", "File-backed pages")
MIB = 1024 * 1024
LEAST_SHARE_FOR_THE_CARD = 2 / 3
KEPT_FOR_THE_SYSTEM_MB = 2048
UNNAMED_CHIP = "Apple graphics"


def whole_number(command: tuple) -> int | None:
    text = (system.current().ask(command) or "").strip()
    return int(text) if re.fullmatch(NUMBER, text) else None


def memory_total_mb() -> int | None:
    found = whole_number(MEMORY_BYTES)
    return found // MIB if found and found >= MIB else None


def memory_available_mb() -> int | None:
    listing, total = system.current().ask(MEMORY_PAGES) or "", memory_total_mb()
    size, pages = PAGE_SIZE.search(listing), dict(PAGE_COUNT.findall(listing))
    if total is None or size is None or not all(kind in pages for kind in PAGES_THAT_CAN_BE_USED):
        return None
    available = sum(int(pages[kind]) for kind in PAGES_THAT_CAN_BE_USED) * int(size.group(1)) // MIB
    return available if available <= total else None


def card_limit_mb(total_mb: int) -> int:
    return min(whole_number(CARD_LIMIT_MB) or int(total_mb * LEAST_SHARE_FOR_THE_CARD), total_mb)


def card_memory_mb() -> tuple[int, int] | None:
    total, available = memory_total_mb(), memory_available_mb()
    if total is None or available is None:
        return None
    limit = card_limit_mb(total)
    return limit, max(0, min(limit, available - KEPT_FOR_THE_SYSTEM_MB))


def chip_name() -> str:
    return (system.current().ask(CHIP_NAME) or "").strip() or UNNAMED_CHIP


def is_quarantined(file: Path) -> bool:
    mark = system.current().is_mac and system.current().ask((*QUARANTINE_OF, str(file)))
    if not mark:
        return False
    flags = QUARANTINE_FLAGS.match(mark)
    return flags is None or not int(flags[0], 16) & APPROVED_BY_THE_OWNER
