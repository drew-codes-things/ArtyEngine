import pytest

from arty_engine import gpu
from arty_engine.system import MAC, System
from fake_mac import SYSCTL, answers, pages, run_on


@pytest.mark.parametrize(("own", "available"), [
    (System(MAC, "arm64", answers(16, pages(1000, 200, 3000), "Apple M2").get), 4200),
    (System(MAC, "x86_64", answers(16, pages(1000, 200, 3000, page_size=4096), "Intel").get), 4200),
], ids=["pages of 16 KiB", "pages of 4 KiB"])
def test_the_memory_of_a_mac_is_what_is_free_or_can_be_dropped(monkeypatch, own, available):
    run_on(monkeypatch, own)
    assert (gpu.host_memory_total_mb(), gpu.host_memory_available_mb()) == (16384, available)


GOOD = pages(4000)
FREE_LINE = "Pages free:                                256000."


@pytest.mark.parametrize("listing", [
    None, "", "vm_stat: failed", GOOD.replace("(page size of 16384 bytes)", ""), GOOD.replace("File-backed pages", "Other pages"),
    GOOD.replace("Pages free: ", "Pages free: x"), GOOD[:200], pages(17000),
    GOOD.replace("size of 16384", f"size of {'9' * 5000}"), GOOD.replace("size of 16384", "size of 0"),
    GOOD.replace(FREE_LINE, f"Pages free: {'9' * 5000}."), GOOD.replace(FREE_LINE, "Pages free: \u0661.")],
    ids=["no program", "nothing", "a failure", "no page size", "a line less", "no number", "cut off", "more than is fitted",
         "an endless page size", "a page size of nothing", "an endless count", "other digits"])
def test_an_answer_that_cannot_be_right_makes_the_memory_unknown(monkeypatch, listing):
    run_on(monkeypatch, System(MAC, "arm64", answers(16, listing, "Apple M2").get))
    assert gpu.host_memory_available_mb() is None


@pytest.mark.parametrize("total", [None, "", "-1", "sixteen", "0", "17179869184 bytes", "9" * 5000, "\u0661\u0667\u0661\u0667\u0669\u0668\u0666\u0669", "\u00b2"],
                         ids=lambda total: str(total)[:20])
def test_a_total_that_cannot_be_read_is_unknown(monkeypatch, total):
    run_on(monkeypatch, System(MAC, "arm64", {**answers(16, GOOD, "Apple M2"), (*SYSCTL, "hw.memsize"): total}.get))
    assert gpu.host_memory_total_mb() is None and gpu.host_memory_available_mb() is None
