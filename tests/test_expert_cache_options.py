import time

import pytest

from arty_engine import expertcache
from arty_engine.config import Runtime

OPTION = "--made-up-expert-cache"
HELP = f"usage: server\n\n-c, --ctx-size N    size of the context\n-mec, {OPTION} MIB    card memory for often used experts\n"
HELP_WITHOUT = "usage: server\n\n-c, --ctx-size N    size of the context\n"


@pytest.fixture
def known(monkeypatch):
    monkeypatch.setattr(expertcache, "KNOWN_OPTIONS", (OPTION,))


def install(folder, script: str):
    folder.mkdir(parents=True, exist_ok=True)
    server = folder / "arty-runtime-server"
    server.write_text(f"#!/bin/sh\n{script}\n")
    server.chmod(0o755)
    return server


def says(help_text: str, asked=None) -> str:
    noted = f"echo \"$*\" >> {asked}\n" if asked else ""
    return f"{noted}cat <<'END'\n{help_text}END"


def option_of(server) -> tuple[str, str]:
    return expertcache.ExpertCacheOptions("cpu").option_of(Runtime(runner_binary=str(server), library_path=[]), [])


@pytest.mark.parametrize("line, found", [
    (f"{OPTION} MIB   keeps experts", OPTION), (f"  -mec, {OPTION} MIB   keeps experts", OPTION), (f"{OPTION}=MIB", OPTION),
    (f"-c N   see {OPTION}", ""), (f"{OPTION}-policy NAME", ""), (f"no{OPTION} MIB", ""), ("", "")])
def test_only_an_option_the_help_lists_counts(known, line, found):
    assert expertcache.known_option_in(f"usage: server\n{line}\n") == found


@pytest.mark.parametrize("script, problem", [
    ("exec sleep 60", "no answer within 1 seconds"), ("exec yes made-up", "bytes and more"), ("echo broken; exit 3", "code 3"),
    (says(HELP_WITHOUT), expertcache.CANNOT)])
def test_a_runtime_that_does_not_name_the_option_in_time_and_size_has_none(tmp_path, known, monkeypatch, script, problem):
    monkeypatch.setattr(expertcache, "HELP_TIMEOUT_SECONDS", 1)
    started = time.monotonic()
    option, why = option_of(install(tmp_path, script))
    assert option == "" and problem in why and time.monotonic() - started < 10


def test_a_runtime_that_is_not_there_has_no_option(tmp_path, known):
    assert option_of(tmp_path / "gone") == ("", expertcache.NOT_INSTALLED)


def test_the_runtime_is_asked_once_until_it_changes(tmp_path, known):
    asked = tmp_path / "asked"
    server = install(tmp_path, says(HELP, asked))
    options, runtime = expertcache.ExpertCacheOptions("cpu"), Runtime(runner_binary=str(server), library_path=[])
    assert [options.option_of(runtime, []) for _ in range(2)] == [(OPTION, "")] * 2
    assert asked.read_text().splitlines() == ["--help"]
    install(tmp_path, says(HELP_WITHOUT, asked))
    assert options.option_of(runtime, []) == ("", expertcache.CANNOT) and len(asked.read_text().splitlines()) == 2


def test_the_shipped_table_names_no_option_so_no_runtime_is_asked(tmp_path):
    asked = tmp_path / "asked"
    assert expertcache.KNOWN_OPTIONS == ()
    assert option_of(install(tmp_path, says(HELP, asked))) == ("", expertcache.CANNOT) and not asked.exists()
