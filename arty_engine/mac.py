import re

from . import system

SYSCTL = ("/usr/sbin/sysctl", "-n")
MEMORY_BYTES = (*SYSCTL, "hw.memsize")
MEMORY_PAGES = ("/usr/bin/vm_stat",)
PAGE_SIZE = re.compile(r"\(page size of (\d+) bytes\)")
PAGE_COUNT = re.compile(r'^"?([^":]+)"?:\s+(\d+)\.?\s*$', re.MULTILINE)
PAGES_THAT_CAN_BE_USED = ("Pages free", "Pages purgeable", "File-backed pages")
MIB = 1024 * 1024


def whole_number(command: tuple) -> int | None:
    text = (system.current().ask(command) or "").strip()
    return int(text) if text.isascii() and text.isdigit() else None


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
