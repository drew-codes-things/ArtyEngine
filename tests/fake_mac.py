from arty_engine import system
from arty_engine.system import MAC, System

GIB = 1024 ** 3
SYSCTL = ("/usr/sbin/sysctl", "-n")
PAGES = """Mach Virtual Memory Statistics: (page size of {page_size} bytes)
Pages free:                              {free:>8}.
Pages active:                              201000.
Pages inactive:                            198000.
Pages speculative:                           3000.
Pages throttled:                                0.
Pages wired down:                          120000.
Pages purgeable:                         {purgeable:>8}.
"Translation faults":                   912345678.
Pages copy-on-write:                     12345678.
Pages zero filled:                      456789012.
Pages reactivated:                        2345678.
Pages purged:                              345678.
File-backed pages:                       {file_backed:>8}.
Anonymous pages:                           250000.
Pages stored in compressor:                 90000.
Pages occupied by compressor:               30000.
Decompressions:                            456789.
Compressions:                              567890.
Pageins:                                  6789012.
Pageouts:                                   12345.
Swapins:                                        0.
Swapouts:                                       0.
"""


def pages(free_mb: int, purgeable_mb: int = 0, file_backed_mb: int = 0, page_size: int = 16384) -> str:
    in_pages = 1024 * 1024 // page_size
    return PAGES.format(page_size=page_size, free=free_mb * in_pages, purgeable=purgeable_mb * in_pages,
                        file_backed=file_backed_mb * in_pages)


def answers(memory_gib: int, listing: str, chip: str, **more: str) -> dict:
    return {(*SYSCTL, "hw.memsize"): f"{memory_gib * GIB}\n", ("/usr/bin/vm_stat",): listing,
            (*SYSCTL, "machdep.cpu.brand_string"): f"{chip}\n", **{(*SYSCTL, name): text for name, text in more.items()}}


def apple_silicon(memory_gib: int = 16, free_mb: int = 12000, limit: str = "0\n", machine: str = "arm64") -> System:
    known = {"hw.optional.arm64": "1\n", "iogpu.wired_limit_mb": limit}
    return System(MAC, machine, answers(memory_gib, pages(free_mb), "Apple M2", **known).get)


def intel_mac(memory_gib: int = 16, free_mb: int = 12000) -> System:
    chip = "Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz"
    return System(MAC, "x86_64", answers(memory_gib, pages(free_mb, page_size=4096), chip).get)


def run_on(monkeypatch, own: System) -> None:
    monkeypatch.setattr(system, "current", lambda: own)
