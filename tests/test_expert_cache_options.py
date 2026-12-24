import threading
import time

import pytest

from arty_engine import expertcache
from arty_engine.config import Runtime

OPTION = "--made-up-expert-cache"
HELP = f"usage: server\n\n-c, --ctx-size N    size of the context\n-mec, {OPTION} MIB    card memory for often used experts\n"
HELP_OF_THE_RELEASE = """\
-cmoe, --cpu-moe                        keep all Mixture of Experts (MoE) weights in the CPU
-ncmoe, --n-cpu-moe N                   keep the Mixture of Experts (MoE) weights of the first N layers in the
                                        CPU
--moe-cache-mib N                       GPU cache size in MiB for the MoE experts kept in the CPU. with
                                        multiple GPUs, it is split among them like the layers (--tensor-split)
                                        (default: 0, disabled)
"""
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


def test_the_option_of_the_shipped_release_is_found_in_its_own_help(tmp_path):
    assert option_of(install(tmp_path, says(HELP_OF_THE_RELEASE))) == ("--moe-cache-mib", "")


def test_an_older_release_without_the_option_has_none(tmp_path):
    without = "".join(line for line in HELP_OF_THE_RELEASE.splitlines(True) if "--moe-cache-mib" not in line)
    assert option_of(install(tmp_path, says(without))) == ("", expertcache.CANNOT)


def test_an_empty_table_asks_no_runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(expertcache, "KNOWN_OPTIONS", ())
    asked = tmp_path / "asked"
    assert option_of(install(tmp_path, says(HELP, asked))) == ("", expertcache.CANNOT) and not asked.exists()


def test_a_runtime_that_hangs_is_asked_again_only_after_a_while_or_a_change(tmp_path, known, monkeypatch):
    monkeypatch.setattr(expertcache, "HELP_TIMEOUT_SECONDS", 1)
    asked, now = tmp_path / "asked", [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    server = install(tmp_path, f"echo asked >> {asked}\nexec sleep 60")
    options, runtime = expertcache.ExpertCacheOptions("cpu"), Runtime(runner_binary=str(server), library_path=[])
    answers = [options.option_of(runtime, []) for _ in range(2)]
    assert "no answer within 1 seconds" in answers[0][1] and answers[0] == answers[1] and len(asked.read_text().splitlines()) == 1
    now[0] += expertcache.FAILURE_KEPT_SECONDS
    assert options.option_of(runtime, []) == answers[0] and len(asked.read_text().splitlines()) == 2
    install(tmp_path, says(HELP, asked))
    assert options.option_of(runtime, []) == (OPTION, "")


def test_a_runtime_that_hangs_holds_up_no_question_to_another(tmp_path, known):
    started = tmp_path / "started"
    hanging = install(tmp_path / "hanging", f"echo started > {started}\nexec sleep 2")
    other = install(tmp_path / "other", says(HELP))
    options = expertcache.ExpertCacheOptions("cpu")
    asking = threading.Thread(target=options.option_of, args=(Runtime(runner_binary=str(hanging), library_path=[]), []))
    asking.start()
    while not started.exists():
        time.sleep(0.01)
    assert options.option_of(Runtime(runner_binary=str(other), library_path=[]), []) == (OPTION, "") and asking.is_alive()
    asking.join()
