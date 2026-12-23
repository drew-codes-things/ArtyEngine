import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from arty_engine import extrafacts, gpu
from arty_engine.backend import Machine
from arty_engine.extracatalogue import CATALOGUE_FILE, KINDS, read_catalogue
from arty_engine.extracheck import CHECKS, can_run, check, why_not
from arty_engine.extrafacts import CardFacts
from extra_helpers import NEW_CARD, OLDER_CARD, PROJECT, entry_of, machine, needs, package_of
from fake_machines import INTEGRATED_METRICS, nvidia_node, read_driver_from_uevent, render_node

REPOSITORY = Path(__file__).resolve().parents[1]
NEW_CARDS_ONLY = needs("card", words="a new card", any_of=[{"vendor": "NVIDIA", "compute_from": "12.0", "compute_to": "12.1"}])
RTX_OR_AMD = needs("card", words="an RTX or RX card", any_of=[{"vendor": "NVIDIA", "compute_from": "7.5"},
                                                              {"vendor": "AMD", "targets": ["gfx1030"]}])
DRIVER = needs("driver", minimum={"linux": "580.95.05", "windows": "580"},
               broken={"linux": {"from": "615", "fixed_in": "615.71.09"}})


def result(requirement: dict, facts, *others) -> tuple:
    lines = check(entry_of(requirements=[*others, requirement]), facts)
    return lines[-1].status, lines[-1].has


def test_too_little_memory_is_said_in_plain_words():
    lines = check(entry_of(requirements=[needs("memory", minimum_gb=32)]), machine(memory_mb=15900))
    assert not can_run(lines) and why_not(lines) == "needs 32 GB of memory, you have 16 GB"


@pytest.mark.parametrize("memory_mb, status, has", [
    (31900, "met", "31 GB"), (32768, "met", "32 GB"), (30801, "not met", "30 GB"), (15900, "not met", "16 GB"),
    (None, "not sure", "could not be read"),
])
def test_memory_sold_as_32_gb_counts_as_32_gb(memory_mb, status, has):
    assert result(needs("memory", minimum_gb=32), machine(memory_mb=memory_mb)) == (status, has)


def test_an_amount_that_falls_short_is_never_rounded_up_to_the_need():
    assert result(needs("memory", minimum_gb=8), machine(memory_mb=7690)) == ("not met", "7.5 GB")
    assert result(needs("disk", minimum_gb=80), machine(disk_free_mb=81900)) == ("not met", "79.9 GB")


def test_a_limit_set_for_the_engine_is_what_counts_and_is_named():
    status, has = result(needs("memory", minimum_gb=32), machine(memory_mb=5120, memory_is_limited=True))
    assert (status, has) == ("not met", "5 GB (a limit set for the engine)")


def test_memory_and_video_memory_count_together():
    together = needs("memory_together", minimum_gb=32)
    assert result(together, machine(memory_mb=15900)) == ("met", "31 GB")
    assert result(together, machine(memory_mb=15900, cards=(OLDER_CARD,)))[0] == "not met"
    assert result(together, machine(memory_mb=None))[0] == "not sure"


@pytest.mark.parametrize("cards, status", [
    ((NEW_CARD,), "met"), ((OLDER_CARD,), "not met"), ((OLDER_CARD, NEW_CARD), "met"), ((), "not met"), (None, "not sure"),
    ((CardFacts("Newer Card", "NVIDIA", 16303, "13.0"),), "not met"), ((CardFacts("Unread", "NVIDIA"),), "not sure"),
    ((CardFacts("Radeon", "AMD", 16368, target="gfx1030"),), "not met"), ((CardFacts("Unknown", ""),), "not sure"),
])
def test_only_the_named_generation_of_cards_will_do(cards, status):
    assert result(NEW_CARDS_ONLY, machine(cards=cards))[0] == status


@pytest.mark.parametrize("target, status", [("gfx1030", "met"), ("gfx1010", "not met"), ("", "not sure")])
def test_an_amd_card_is_told_by_its_target(target, status):
    assert result(RTX_OR_AMD, machine(cards=(CardFacts("Radeon", "AMD", 16368, target=target),)))[0] == status


def test_video_memory_is_read_from_the_card_that_suits_and_not_from_another():
    small_new = CardFacts("Small New Card", "NVIDIA", 8151, "12.0")
    need = needs("video_memory", minimum_gb=12)
    assert result(need, machine(cards=(small_new, OLDER_CARD)), NEW_CARDS_ONLY) == ("not met", "8 GB")
    assert result(need, machine(cards=(OLDER_CARD,))) == ("met", "12 GB")
    assert result(need, machine(cards=(CardFacts("Unread", "NVIDIA"),)))[0] == "not sure"
    assert result(need, machine(cards=None))[0] == "not sure"


@pytest.mark.parametrize("system, driver, status", [
    ("linux", "580.95.05", "met"), ("linux", "580.90", "not met"), ("windows", "580.10", "met"), ("linux", "615.50", "not met"),
    ("linux", "615.71.09", "met"), ("linux", "", "not sure"), ("linux", "[N/A]", "not sure"), ("macos", "590", "not sure"),
])
def test_the_driver_must_be_new_enough_and_not_a_broken_one(system, driver, status):
    assert result(DRIVER, machine(system=system, driver=driver))[0] == status


def test_an_amd_card_needs_no_nvidia_driver():
    assert result(DRIVER, machine(driver="", cards=(CardFacts("Radeon", "AMD", 16368, target="gfx1030"),)))[0] == "met"


def test_the_processor_the_system_and_the_library_are_checked():
    processor = needs("processor", any_of=[{"architecture": "x86_64", "instructions": "avx2"}, {"architecture": "arm64"}])
    assert result(processor, machine()) == ("met", "x86_64 with AVX2")
    assert result(processor, machine(instructions={"avx2": False})) == ("not met", "x86_64 without AVX2")
    assert result(processor, machine(instructions={}))[0] == "not sure"
    assert result(processor, machine(architecture="arm64", instructions={}))[0] == "met"
    assert result(processor, machine(architecture=""))[0] == "not sure"
    assert result(needs("system", any_of=["linux"]), machine(system="windows")) == ("not met", "Windows")
    assert result(needs("system", any_of=["linux"]), machine(system=""))[0] == "not sure"
    library = needs("c_library", minimum="2.38")
    assert [result(library, machine(c_library=version))[0] for version in ("2.38", "2.4", "2.36", "")] == [
        "met", "not met", "not met", "not sure"]
    assert result(library, machine(system="windows", c_library=""))[0] == "met"


def test_what_is_not_sure_never_counts_as_met():
    lines = check(entry_of(requirements=[needs("system", any_of=["linux"]), needs("memory", minimum_gb=8)]), machine(memory_mb=None))
    assert not can_run(lines) and why_not(lines) == "not sure: needs 8 GB of memory, could not be read"


def test_every_kind_of_requirement_has_a_check():
    assert set(CHECKS) == set(KINDS)


def test_the_shipped_list_is_sound_and_gives_a_source_and_a_day_for_each_requirement():
    catalogue = read_catalogue()
    assert list(catalogue) == [f"extra-{number}" for number in range(1, len(catalogue) + 1)]
    for entry in catalogue.values():
        assert entry.requirements and entry.licence and entry.licence_notice
        for line in check(entry, machine()):
            assert line.source.startswith(entry.official_project) and line.read_on


@pytest.mark.parametrize("broken, message", [
    ({"requirements": [{"kind": "memory", "minimum_gb": 8, "source": "https://example.org/blog", "read_on": "2026-12-23"}]}, "official"),
    ({"requirements": [{"kind": "memory", "minimum_gb": 8, "source": f"{PROJECT}/README.md"}]}, "which day"),
    ({"requirements": [needs("colour")]}, "not a kind"),
    ({"packages": [package_of(b"x", url="https://example.net/extra.zip")]}, "official"),
    ({"packages": [package_of(b"x", url=f"{PROJECT}/releases/download/../../other/extra.zip")]}, "official"),
    ({"packages": [package_of(b"x", sha256="ABC")]}, "SHA-256"),
    ({"packages": [package_of(b"x", ".exe")]}, "must be one of"),
    ({"packages": [package_of(b"x", size_bytes=0)]}, "how big"),
    ({"version": "../1"}, "not a version"), ({"id": "extra"}, "not an id"), ({"licence": ""}, "licence"),
])
def test_an_entry_that_breaks_a_rule_is_refused(broken, message):
    with pytest.raises(ValueError, match=message):
        entry_of(**broken)


def test_the_names_of_the_projects_stand_only_in_the_data_file():
    names = [values["display_name"] for values in json.loads(CATALOGUE_FILE.read_text(encoding="utf-8"))["runtimes"]]
    listed = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=REPOSITORY,
                            capture_output=True, check=True).stdout.decode().split("\0")
    texts = [path for name in listed if name and (path := REPOSITORY / name).suffix in (".py", ".md", ".json", ".toml", "")
             and path.is_file() and path != CATALOGUE_FILE]
    named = re.compile("|".join(rf"\b{re.escape(name)}\b" for name in names), re.IGNORECASE)
    assert len(texts) > 50 and [path.name for path in texts if named.search(path.read_text(encoding="utf-8", errors="replace"))] == []


@pytest.fixture
def linux(tmp_path, monkeypatch):
    monkeypatch.setattr(extrafacts.sys, "platform", "linux")
    monkeypatch.setattr(gpu, "driver_name", lambda device: read_driver_from_uevent(device))
    monkeypatch.setattr(gpu, "nvidia_card_rows", list)
    monkeypatch.setattr(gpu, "host_memory_total_mb", lambda: 64000)
    monkeypatch.setattr(gpu, "cgroup_memory_limit_mb", lambda: None)
    return tmp_path


def test_an_nvidia_card_is_read_with_its_generation_and_driver(linux, monkeypatch):
    monkeypatch.setattr(gpu, "nvidia_card_rows", lambda: [["12288", "8.6", "590.10", "Card", "Special"], ["[N/A]", "", "590.10", "Odd"]])
    facts = extrafacts.read_facts(linux, Machine(linux))
    assert facts.cards == (CardFacts("Card, Special", "NVIDIA", 12288, "8.6"), CardFacts("Odd", "NVIDIA", None, ""))
    assert (facts.driver, facts.memory_mb, facts.memory_is_limited) == ("590.10", 64000, False) and facts.disk_free_mb > 0


def test_an_nvidia_card_that_does_not_answer_is_not_the_same_as_no_card(linux):
    assert extrafacts.read_facts(linux, Machine(linux)).cards == ()
    nvidia_node(linux)
    card, = extrafacts.read_facts(linux, Machine(linux)).cards
    assert (card.vendor, card.memory_mb, card.compute) == ("NVIDIA", None, "")


def test_other_cards_are_listed_with_what_is_known(linux):
    render_node(linux, "renderD128", "i915", "0000:00:02.0", INTEGRATED_METRICS)
    card, = extrafacts.read_facts(linux, Machine(linux)).cards
    assert (card.vendor, card.memory_mb) == ("Intel", None)


def test_a_system_whose_cards_cannot_be_listed_is_unknown_and_not_empty(linux, monkeypatch):
    monkeypatch.setattr(extrafacts.sys, "platform", "win32")
    monkeypatch.setattr(extrafacts, "windows_memory_mb", lambda: 16000)
    monkeypatch.setattr(extrafacts, "read_processor", lambda: type("Unread", (), {"instruction_sets": ()}))
    assert extrafacts.read_facts(linux, Machine(linux)).cards is None


def test_a_memory_limit_below_the_machine_s_memory_wins(linux, monkeypatch):
    monkeypatch.setattr(gpu, "cgroup_memory_limit_mb", lambda: 5120)
    assert extrafacts.usable_memory_mb() == (5120, True)


@pytest.mark.skipif(sys.platform != "win32", reason="reads the memory of a Windows machine")
def test_the_memory_of_a_windows_machine_is_read():
    memory_mb, is_limited = extrafacts.usable_memory_mb()
    assert memory_mb > 1024 and not is_limited


def test_the_tightest_memory_limit_above_the_engine_is_found(tmp_path):
    own = tmp_path / "system.slice" / "engine.service"
    own.mkdir(parents=True)
    listing = tmp_path / "listing"
    listing.write_text("0::/system.slice/engine.service\n")
    (own / "memory.max").write_text("max\n")
    assert gpu.cgroup_memory_limit_mb(tmp_path, listing) is None
    (own.parent / "memory.max").write_text(f"{5 * 1024 ** 3}\n")
    assert gpu.cgroup_memory_limit_mb(tmp_path, listing) == 5120


@pytest.mark.parametrize("targets, target", [(["gfx1030"], "gfx1030"), (["gfx1036", "gfx1030"], ""), ([], "")])
def test_an_amd_card_only_gets_a_target_that_is_surely_its_own(linux, monkeypatch, targets, target):
    monkeypatch.setattr(gpu, "amd_listed_cards", lambda drm: [gpu.Card("", "Radeon", gpu.GpuMemory(16368, 0))])
    monkeypatch.setattr(Machine, "gfx_targets", lambda machine: targets)
    assert extrafacts.read_facts(linux, Machine(linux)).cards == (CardFacts("Radeon", "AMD", 16368, target=target),)
