import os
import re
import signal
import subprocess
from pathlib import Path

import pytest

WHEN_FREE_SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "container" / "when-free.sh"
SLICE_ENGINE_SCRIPT = WHEN_FREE_SCRIPT.with_name("slice-engine.sh")
SCRIPT_TIMEOUT_SECONDS = 60
MOST_KEPT_BYTES = 4096
MOST_REFUSALS = 40
WAITS = [1, 2, 4, 8, 16, 32] + [60] * 33
REFUSED = 3
HELD = "not started: the lock is held by process 12"
COUNTS_ITS_STARTS = 'echo start >> starts; count=$(wc -l < starts); [ $count -lt 100 ] || exit 9\n'


@pytest.fixture
def when_free(tmp_path):
    (tmp_path / "bin").mkdir()
    (tmp_path / "tmp").mkdir()
    stand_in = tmp_path / "bin" / "sleep"
    stand_in.write_text('#!/bin/bash\necho "$1" >> waits\n')
    stand_in.chmod(0o755)
    environment = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "TMPDIR": str(tmp_path / "tmp")}

    def run(command):
        finished = subprocess.run(["bash", str(WHEN_FREE_SCRIPT), "bash", "-c", COUNTS_ITS_STARTS + command], cwd=tmp_path, env=environment,
                                  capture_output=True, text=True, timeout=SCRIPT_TIMEOUT_SECONDS)
        waits = tmp_path / "waits"
        assert list((tmp_path / "tmp").iterdir()) == []
        return finished, [int(wait) for wait in waits.read_text().split()] if waits.exists() else []
    run.folder, run.environment = tmp_path, environment
    return run


def test_the_waits_are_longer_than_one_slice_of_the_bench(when_free):
    longest_slice = int(re.search(r"^timeout (\d+) ", SLICE_ENGINE_SCRIPT.read_text(), re.MULTILINE)[1])
    _, waits = when_free(f"echo '{HELD}' >&2; exit {REFUSED}")
    assert sum(waits) > longest_slice


def test_many_equal_refusals_end_with_the_reason_after_longer_and_longer_waits(when_free):
    finished, waits = when_free(f"echo '{HELD}' >&2; exit {REFUSED}")
    assert waits == WAITS
    assert finished.returncode == REFUSED and finished.stderr.splitlines() == [HELD] * MOST_REFUSALS + [f"gave up after {MOST_REFUSALS} equal refusals: {HELD}"]


def test_another_refusal_starts_the_count_and_the_waits_again(when_free):
    finished, waits = when_free(f"[ $count -ge {MOST_REFUSALS} ] || {{ echo 'held by process 11' >&2; exit {REFUSED}; }}; echo '{HELD}' >&2; exit {REFUSED}")
    assert waits == WAITS + WAITS
    assert finished.returncode == REFUSED and finished.stderr.endswith(f"gave up after {MOST_REFUSALS} equal refusals: {HELD}\n")


def test_a_refusal_without_a_word_is_counted_too(when_free):
    finished, waits = when_free(f"exit {REFUSED}")
    assert waits == WAITS and finished.returncode == REFUSED
    assert finished.stderr == f"gave up after {MOST_REFUSALS} equal refusals: no reason given\n"


@pytest.mark.parametrize("code", [0, 7])
def test_the_command_runs_once_the_card_is_free_and_its_exit_code_is_passed_on(when_free, code):
    finished, waits = when_free(f"[ $count -gt 2 ] || {{ echo '{HELD}' >&2; exit {REFUSED}; }}; echo done; echo said >&2; exit {code}")
    assert (finished.returncode, finished.stdout, waits) == (code, "done\n", [1, 2])
    assert finished.stderr == f"{HELD}\n{HELD}\nsaid\n"


def test_a_child_that_keeps_the_output_of_a_refused_command_does_not_hold_up_the_next_try(when_free):
    command = (f"[ $count -lt 3 ] || exit 0; /bin/sleep 300 > /dev/null & echo $! >> children; echo \"held by process $count\" >&2; exit {REFUSED}")
    said = when_free.folder / "said"
    try:
        with open(said, "w") as errors:
            finished = subprocess.run(["bash", str(WHEN_FREE_SCRIPT), "bash", "-c", COUNTS_ITS_STARTS + command], cwd=when_free.folder,
                                      env=when_free.environment, stderr=errors, timeout=SCRIPT_TIMEOUT_SECONDS)
    finally:
        for child in (when_free.folder / "children").read_text().split():
            os.kill(int(child), signal.SIGKILL)
    assert finished.returncode == 0 and said.read_text() == "held by process 1\nheld by process 2\n"
    assert (when_free.folder / "waits").read_text().split() == ["1", "1"]


def test_a_command_that_says_a_lot_fills_no_disk_and_is_heard_in_full(when_free):
    finished, _ = when_free("head -c 1000000 /dev/zero | tr '\\0' x >&2; read -t 1 <> <(:); cat \"$TMPDIR\"/* 2> /dev/null | wc -c")
    assert len(finished.stderr) == 1_000_000 and int(finished.stdout) <= MOST_KEPT_BYTES


def test_only_the_first_part_of_a_long_refusal_is_said_again(when_free):
    finished, waits = when_free(f"head -c 10000 /dev/zero | tr '\\0' x >&2; echo >&2; exit {REFUSED}")
    assert waits == WAITS and finished.stderr.splitlines() == ["x" * 10_000] * MOST_REFUSALS + [
        f"gave up after {MOST_REFUSALS} equal refusals: {'x' * MOST_KEPT_BYTES}"]


@pytest.mark.parametrize("stopping_signal", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_a_stop_that_reaches_the_whole_group_leaves_the_command_its_output(when_free, stopping_signal):
    command = f"trap 'echo stopping >&2; echo stopped >&2; exit 5' {stopping_signal.name}; echo ready >&2; while :; do read -t 0.1 <> <(:); done"
    process = subprocess.Popen(["bash", str(WHEN_FREE_SCRIPT), "bash", "-c", command], cwd=when_free.folder, env=when_free.environment,
                               stderr=subprocess.PIPE, text=True, start_new_session=True,
                               preexec_fn=lambda: signal.signal(stopping_signal, signal.SIG_DFL))
    try:
        assert process.stderr.readline() == "ready\n"
        os.killpg(process.pid, stopping_signal)
        assert process.stderr.read() == "stopping\nstopped\n"
        process.wait(SCRIPT_TIMEOUT_SECONDS)
        assert list((when_free.folder / "tmp").iterdir()) == []
    finally:
        process.kill()
        process.wait()
        process.stderr.close()
