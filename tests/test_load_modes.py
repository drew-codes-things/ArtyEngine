import json
import os
import threading
import time
import urllib.request
from dataclasses import replace
from pathlib import Path

import pytest

from arty_engine import loadmode
from arty_engine import runner as runner_module
from arty_engine import server
from arty_engine.config import Config
from arty_engine.gpu import GpuMemory
from arty_engine.loadmode import (DIRECT, HDD, LOCKED, MAPPED, NETWORK, SSD, UNKNOWN_KIND, Disk, Facts, LoadRecords,
                                  allowed_modes, disk_of, fastest, read_facts)
from arty_engine.runner import FOREVER, LoadError, LoadTestRefused, RunnerPool
from arty_engine.store import ModelStore
from engine_harness import RunningEngine, error_of, http_json
from fake_runner import FakeLauncher
from fake_store import build_store
from test_rpc import Listener

MODEL = "qwen3:14b"
OTHER = "looker:9b"
PINNED = "runtime-b12110-linux-cuda-12.8-x64"
ANSWER = {"/completion": {"json": {"content": "hi"}}}
ROOMY_RAM_MB = 64000
LOCAL_SSD = Disk(SSD, "ext4", "/dev/nvme0n1p2")
TEST_LIMIT_SECONDS = 120
LOAD_LIMIT_SECONDS = 30

pytestmark = pytest.mark.time_limit(TEST_LIMIT_SECONDS)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def make_pool(tmp_path, launcher=None, disk=LOCAL_SSD, ram_mb=ROOMY_RAM_MB, lock_limit=loadmode.NO_LOCK_LIMIT, free_mb=12000,
              folder=PINNED, **settings):
    settings.setdefault("auto_ctx", False)
    settings.setdefault("vram_budget_mb", 100000)
    settings.setdefault("load_timeout_seconds", LOAD_LIMIT_SECONDS)
    config = Config(store=str(tmp_path / "own"), model_roots=[str(tmp_path / "other")], state_dir=str(tmp_path / "state"),
                    runner_binary=str(tmp_path / folder / "arty-runtime-server"), load_overhead_mb=100, **settings)
    build_store(tmp_path / "other")
    store = ModelStore(config.roots)
    launcher = launcher or FakeLauncher(ANSWER)
    pool = RunnerPool(config, store, launcher=launcher, memory=lambda: GpuMemory(total_mb=12288, used_mb=12288 - free_mb),
                      ram=lambda: ram_mb, disks=lambda path: disk, lock_limit=lambda: lock_limit, drop_cache=lambda path: None)
    return pool, store, launcher


def taking_measurable_time(launcher):
    def launch(arguments, **kwargs):
        time.sleep(0.05)
        return launcher(arguments, **kwargs)
    return launch


def load_mode_flag(process):
    arguments = process.arguments
    return arguments[arguments.index("-lm") + 1] if "-lm" in arguments else None


def load_once(pool, store, name=MODEL, **request):
    runner, _ = pool.acquire(store.get(name), None, **request)
    pool.release(runner, FOREVER)
    return runner


def remember(pool, store, seconds, name=MODEL):
    plan = pool.plan(store.get(name), None)
    pool.records.note_test(pool._load_facts(plan).key, seconds)


def test_without_a_timed_load_the_command_line_is_unchanged(tmp_path):
    pool, store, launcher = make_pool(tmp_path)
    runner = load_once(pool, store)
    assert load_mode_flag(launcher.launched[0]) is None and runner.plan.load_choice.why == loadmode.NOT_TIMED
    pool.shutdown()


def test_a_remembered_mode_is_used_for_that_model_only(tmp_path):
    pool, store, launcher = make_pool(tmp_path)
    remember(pool, store, {MAPPED: 9.0, DIRECT: 4.0})
    load_once(pool, store)
    load_once(pool, store, OTHER)
    assert [load_mode_flag(process) for process in launcher.launched] == [DIRECT, None]
    pool.shutdown()


def test_what_is_remembered_survives_a_restart(tmp_path):
    pool, store, _ = make_pool(tmp_path)
    remember(pool, store, {MAPPED: 9.0, DIRECT: 4.0})
    pool.shutdown()
    again, store, launcher = make_pool_again(tmp_path)
    load_once(again, store)
    assert load_mode_flag(launcher.launched[0]) == DIRECT
    again.shutdown()


def make_pool_again(tmp_path):
    config = Config(store=str(tmp_path / "own"), model_roots=[str(tmp_path / "other")], state_dir=str(tmp_path / "state"),
                    runner_binary=str(tmp_path / PINNED / "arty-runtime-server"), auto_ctx=False)
    store = ModelStore(config.roots)
    launcher = FakeLauncher(ANSWER)
    pool = RunnerPool(config, store, launcher=launcher, memory=lambda: None, ram=lambda: ROOMY_RAM_MB,
                      disks=lambda path: LOCAL_SSD, lock_limit=lambda: None)
    return pool, store, launcher


def test_a_replaced_model_file_is_unknown_again(tmp_path):
    pool, store, launcher = make_pool(tmp_path)
    remember(pool, store, {DIRECT: 4.0})
    path = store.get(MODEL).model_path
    path.write_bytes(path.read_bytes() + b"replaced")
    load_once(pool, store)
    assert load_mode_flag(launcher.launched[0]) is None
    pool.shutdown()


def test_a_file_with_another_time_of_change_is_unknown(tmp_path):
    pool, store, launcher = make_pool(tmp_path)
    remember(pool, store, {DIRECT: 4.0})
    path = store.get(MODEL).model_path
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 10 ** 9))
    load_once(pool, store)
    assert load_mode_flag(launcher.launched[0]) is None
    pool.shutdown()


@pytest.mark.parametrize("folder", ["runtime-b12110-linux-vulkan-x64", "runtime-b12232-ptq-linux-cuda-12.8-x64"])
def test_a_time_measured_with_another_build_of_the_runtime_is_unknown(tmp_path, folder):
    pool, store, launcher = make_pool(tmp_path)
    remember(pool, store, {DIRECT: 4.0})
    pool.config = replace(pool.config, runner_binary=str(tmp_path / folder / "arty-runtime-server"))
    runner = load_once(pool, store)
    assert load_mode_flag(launcher.launched[0]) is None and runner.plan.load_choice.why == loadmode.NOT_TIMED
    pool.shutdown()


def test_the_name_of_the_runtime_is_part_of_what_a_time_is_kept_under(tmp_path):
    pool, store, _ = make_pool(tmp_path)
    plan = pool.plan(store.get(MODEL), None)
    assert pool._load_facts(plan).key != pool._load_facts(replace(plan, runtime_name="second")).key


def test_a_time_saved_without_the_runtime_is_measured_again(tmp_path):
    pool, store, launcher = make_pool(tmp_path)
    path = store.get(MODEL).model_path
    without_runtime = f"{path}|{path.stat().st_size}|{path.stat().st_mtime_ns}|{LOCAL_SSD.identity}"
    pool.records.note_test(without_runtime, {DIRECT: 4.0})
    runner = load_once(pool, store)
    assert load_mode_flag(launcher.launched[0]) is None and runner.plan.load_choice.why == loadmode.NOT_TIMED
    assert pool.time_load_modes(store.get(MODEL))["recorded"]
    assert load_once(pool, store).plan.load_choice.why == loadmode.REMEMBERED
    pool.shutdown()


def test_the_same_file_on_another_disk_is_unknown(tmp_path):
    pool, store, launcher = make_pool(tmp_path)
    remember(pool, store, {DIRECT: 4.0})
    pool.disks = lambda path: Disk(HDD, "ext4", "/dev/sdb1")
    load_once(pool, store)
    assert load_mode_flag(launcher.launched[0]) is None
    pool.shutdown()


@pytest.mark.parametrize("disk", [Disk(), Disk(NETWORK, "nfs4", "nas:/models"), Disk(UNKNOWN_KIND, "zfs", "tank")])
def test_a_disk_that_cannot_be_told_changes_nothing(tmp_path, disk):
    pool, store, launcher = make_pool(tmp_path)
    remember(pool, store, {DIRECT: 4.0})
    pool.disks = lambda path: disk
    runner = load_once(pool, store)
    assert load_mode_flag(launcher.launched[0]) is None and runner.plan.load_choice.why == loadmode.UNKNOWN_DISK
    pool.shutdown()


@pytest.mark.parametrize("settings, request_options, expected", [
    ({"model_settings": {MODEL: {"load_mode": "none"}}}, {}, "none"),
    ({"extra_args": {MODEL: ["--load-mode", "mmap"]}}, {}, None),
    ({"extra_args": {MODEL: ["--no-mmap"]}}, {}, None),
    ({}, {"load_options": {"load_mode": "mmap+mlock"}}, "mmap+mlock"),
])
def test_a_load_mode_set_by_hand_always_wins(tmp_path, settings, request_options, expected):
    pool, store, launcher = make_pool(tmp_path, **settings)
    remember(pool, store, {DIRECT: 4.0})
    runner = load_once(pool, store, **request_options)
    assert load_mode_flag(launcher.launched[0]) == expected
    assert DIRECT not in launcher.launched[0].arguments and runner.plan.load_choice.why == loadmode.SET_BY_HAND
    pool.shutdown()


def test_the_runtime_s_own_variable_counts_as_set_by_hand(tmp_path, monkeypatch):
    monkeypatch.setenv(loadmode.LOAD_MODE_VARIABLE, "none")
    pool, store, launcher = make_pool(tmp_path)
    remember(pool, store, {DIRECT: 4.0})
    load_once(pool, store)
    assert load_mode_flag(launcher.launched[0]) is None
    pool.shutdown()


def test_a_runtime_from_elsewhere_gets_no_load_mode(tmp_path):
    pool, store, launcher = make_pool(tmp_path, folder="build")
    remember(pool, store, {DIRECT: 4.0})
    load_once(pool, store)
    assert load_mode_flag(launcher.launched[0]) is None
    pool.shutdown()


@pytest.mark.parametrize("ram_mb, lock_limit, expected", [
    (ROOMY_RAM_MB, loadmode.NO_LOCK_LIMIT, LOCKED),
    (2000, loadmode.NO_LOCK_LIMIT, MAPPED),
    (ROOMY_RAM_MB, 1, MAPPED),
    (ROOMY_RAM_MB, None, MAPPED),
    (None, loadmode.NO_LOCK_LIMIT, MAPPED),
])
def test_a_remembered_lock_is_only_used_while_it_is_safe(tmp_path, ram_mb, lock_limit, expected):
    pool, store, launcher = make_pool(tmp_path, ram_mb=ram_mb, lock_limit=lock_limit)
    remember(pool, store, {MAPPED: 9.0, LOCKED: 2.0})
    load_once(pool, store)
    assert load_mode_flag(launcher.launched[0]) == expected
    pool.shutdown()


@pytest.mark.parametrize("size_mb, free_mb, safe", [(1000, 4000, True), (1000, 2900, False), (9000, 16000, False),
                                                    (7000, 16000, True)])
def test_locking_leaves_most_of_the_free_memory_alone(size_mb, free_mb, safe):
    facts = Facts("key", LOCAL_SSD, size_mb, free_mb, loadmode.NO_LOCK_LIMIT)
    assert (LOCKED in allowed_modes(facts)) is safe


def test_direct_reads_are_only_offered_where_the_file_system_takes_them():
    assert DIRECT not in allowed_modes(Facts("key", Disk(HDD, "ext2", "/dev/sda1"), 10, None, None))
    assert DIRECT in allowed_modes(Facts("key", Disk(HDD, "xfs", "/dev/sda1"), 10, None, None))


def test_a_mode_has_to_be_clearly_faster_to_replace_memory_mapping():
    assert fastest({MAPPED: 10.0, DIRECT: 9.8}, [MAPPED, DIRECT]) == MAPPED
    assert fastest({MAPPED: 10.0, DIRECT: 8.0}, [MAPPED, DIRECT]) == DIRECT
    assert fastest({DIRECT: 8.0}, [MAPPED]) == ""


def fake_machine(tmp_path, mounts, rotational):
    table = tmp_path / "proc" / "self" / "mountinfo"
    table.parent.mkdir(parents=True)
    table.write_text("".join(f"{number} 1 8:{number} / {point} rw - {filesystem} {source} rw\n"
                             for number, (point, filesystem, source) in enumerate(mounts, start=2)))
    for name, flag in rotational.items():
        queue = tmp_path / "sys" / "class" / "block" / name / "queue"
        queue.mkdir(parents=True)
        (queue / "rotational").write_text(f"{flag}\n")
    return tmp_path


def test_the_disk_is_read_from_the_mount_that_holds_the_file(tmp_path):
    root = fake_machine(tmp_path, [("/", "ext4", "/dev/sda1"), ("/srv/big\\040disk", "xfs", "/dev/sdb1"),
                                   ("/srv/nas", "nfs4", "nas:/x"), ("/tank", "zfs", "tank")], {"sda1": 0, "sdb1": 1})

    def disk(path):
        return disk_of(Path(path), root, real_path=lambda found: path)

    assert disk("/srv/models/a.gguf") == Disk(SSD, "ext4", "/dev/sda1")
    assert disk("/srv/big disk/a.gguf") == Disk(HDD, "xfs", "/dev/sdb1")
    assert disk("/srv/nas/a.gguf").kind == NETWORK
    assert disk("/tank/a.gguf").kind == UNKNOWN_KIND


def test_a_device_without_a_rotation_flag_and_a_machine_without_a_mount_table_are_unknown(tmp_path):
    root = fake_machine(tmp_path, [("/", "ext4", "/dev/vda1")], {})
    assert disk_of(Path("/a"), root, real_path=lambda found: "/a").kind == UNKNOWN_KIND
    assert disk_of(Path("/a"), tmp_path / "nothing") == Disk()


def test_a_missing_file_has_no_facts(tmp_path):
    assert read_facts([tmp_path / "gone"], lambda path: LOCAL_SSD, 100, None, "runtime") is None


@pytest.mark.parametrize("content", ["not json", "[]", '{"tests": [], "models": 1}', '{"tests": {"k": {"mmap": "x"}}, "models": {}}'])
def test_broken_saved_times_start_over(tmp_path, content):
    path = tmp_path / "load_times.json"
    path.write_text(content)
    records = LoadRecords(path)
    assert not records.has_tests and records.describe() == {}


GOOD_TEST = {MAPPED: 9.0, DIRECT: 4.0}
GOOD_TIMES = {"loads": [1.0, 2], "swaps": [3.0], "mode": DIRECT, "why": "timed"}
BAD_SECONDS = ["1", None, True, -1, float("nan"), float("inf"), 10 ** 400]


def saved_times(tmp_path, tests, models):
    path = tmp_path / "state" / "load_times.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"tests": tests, "models": models}))
    return path


@pytest.mark.parametrize("bad", [7, None, [], {"turbo": 1.0}, *({MAPPED: 1.0, DIRECT: value} for value in BAD_SECONDS)])
def test_a_bad_saved_test_is_dropped_alone(tmp_path, caplog, bad):
    records = LoadRecords(saved_times(tmp_path, {"bad": bad, "good": GOOD_TEST}, {MODEL: GOOD_TIMES}))
    assert records.tests == {"good": GOOD_TEST} and records.models == {MODEL: GOOD_TIMES}
    assert len(caplog.records) == 1 and "'bad'" in caplog.text


@pytest.mark.parametrize("bad", [7, None, [], {"loads": 5}, {"swaps": 5}, {"loads": {}}, {"mode": 5}, {"mode": None}, {"why": ["x"]},
                                 *({"loads": [1.0, value]} for value in BAD_SECONDS), *({"swaps": [value]} for value in BAD_SECONDS)])
def test_a_bad_saved_model_entry_is_dropped_alone(tmp_path, caplog, bad):
    records = LoadRecords(saved_times(tmp_path, {"good": GOOD_TEST}, {MODEL: bad, OTHER: GOOD_TIMES}))
    assert records.tests == {"good": GOOD_TEST} and records.models == {OTHER: GOOD_TIMES}
    assert len(caplog.records) == 1 and MODEL in caplog.text
    records.note_load(MODEL, 1.0, 2.0, loadmode.LoadChoice("why"))
    assert sorted(records.describe()) == sorted([MODEL, OTHER])


@pytest.mark.parametrize("content, kept", [({"tests": 1, "models": {MODEL: GOOD_TIMES}}, ({}, {MODEL: GOOD_TIMES})),
                                           ({"tests": {"good": GOOD_TEST}, "models": []}, ({"good": GOOD_TEST}, {}))])
def test_a_bad_section_does_not_take_the_other_with_it(tmp_path, caplog, content, kept):
    records = LoadRecords(saved_times(tmp_path, **content))
    assert (records.tests, records.models) == kept and len(caplog.records) == 1


def test_a_bad_saved_entry_does_not_break_requests_or_the_status(tmp_path):
    saved_times(tmp_path, {}, {MODEL: {"loads": 5}})
    running = RunningEngine(tmp_path, ANSWER, auto_ctx=False)
    try:
        assert http_json(f"{running.url}/api/status")["load_times"] == {}
        http_json(f"{running.url}/api/generate", {"model": MODEL})
        assert list(http_json(f"{running.url}/api/status")["load_times"]) == [MODEL]
    finally:
        running.close()
    assert [process.returncode for process in running.launcher.launched] == [-15]


def test_a_load_test_times_each_mode_and_the_next_load_uses_the_fastest(tmp_path):
    pool, store, launcher = make_pool(tmp_path, launcher=SlowModes({MAPPED: 2.0, DIRECT: 0.05, LOCKED: 2.0}))
    result = pool.time_load_modes(store.get(MODEL))
    assert sorted(result["seconds"]) == sorted([MAPPED, DIRECT, LOCKED])
    assert result["chosen"] == DIRECT and result["recorded"] and result["disk"] == {"kind": SSD, "filesystem": "ext4"}
    assert all(process.returncode == -15 for process in launcher.launched) and pool.loaded() == []
    load_once(pool, store)
    assert load_mode_flag(launcher.launched[-1]) == DIRECT
    pool.shutdown()


class SlowModes(FakeLauncher):
    def __init__(self, delays):
        super().__init__({})
        self.delays = delays

    def __call__(self, arguments, **kwargs):
        mode = arguments[arguments.index("-lm") + 1] if "-lm" in arguments else None
        delay = self.delays.get(mode, 0)

        def answer(body):
            time.sleep(delay)
            return {"json": {"content": "hi"}}

        self.replies = {"/completion": answer}
        return super().__call__(arguments, **kwargs)


def test_a_load_test_drops_the_file_from_the_cache_before_every_mode(tmp_path):
    pool, store, launcher = make_pool(tmp_path)
    dropped = []
    pool.drop_cache = lambda path: dropped.append((path, len(launcher.launched)))
    pool.time_load_modes(store.get(MODEL))
    assert dropped == [(store.get(MODEL).model_path, count) for count in range(3)]


def test_a_load_test_is_refused_while_a_model_is_answering(tmp_path):
    pool, store, launcher = make_pool(tmp_path)
    busy, _ = pool.acquire(store.get(OTHER), None)
    with pytest.raises(LoadTestRefused, match="answering"):
        pool.time_load_modes(store.get(MODEL))
    assert busy.alive and len(launcher.launched) == 1
    pool.shutdown()


@pytest.mark.parametrize("settings, disk", [({"model_settings": {MODEL: {"load_mode": "mmap"}}}, LOCAL_SSD), ({}, Disk())])
def test_a_load_test_with_nothing_to_choose_unloads_nothing(tmp_path, settings, disk):
    pool, store, launcher = make_pool(tmp_path, disk=disk, **settings)
    idle = load_once(pool, store, OTHER)
    with pytest.raises(LoadTestRefused, match="nothing to time"):
        pool.time_load_modes(store.get(MODEL))
    assert idle.alive and len(launcher.launched) == 1
    pool.shutdown()


def test_a_request_stops_a_load_test_and_nothing_is_remembered(tmp_path):
    hangs = FakeLauncher(ANSWER, loading_when=lambda arguments: arguments[arguments.index("-a") + 1] == MODEL)
    pool, store, launcher = make_pool(tmp_path, launcher=hangs, load_timeout_seconds=30)
    outcome = {}
    tester = threading.Thread(target=lambda: outcome.update(pool.time_load_modes(store.get(MODEL))), daemon=True)
    tester.start()
    wait_until(lambda: launcher.launched)
    other = load_once(pool, store, OTHER)
    tester.join(20)
    assert outcome["interrupted"] and not outcome["recorded"] and not pool.records.has_tests
    assert other.alive and launcher.launched[0].returncode == -15
    pool.shutdown()


def test_a_load_test_stopped_after_its_first_mode_remembers_nothing(tmp_path):
    hangs = FakeLauncher(ANSWER, loading_when=lambda arguments: DIRECT in arguments)
    pool, store, launcher = make_pool(tmp_path, launcher=hangs)
    outcome = {}
    tester = threading.Thread(target=lambda: outcome.update(pool.time_load_modes(store.get(MODEL))), daemon=True)
    tester.start()
    wait_until(lambda: len(launcher.launched) == 2)
    load_once(pool, store, OTHER)
    tester.join(20)
    assert list(outcome["seconds"]) == [MAPPED] and outcome["interrupted"]
    assert not outcome["recorded"] and outcome["chosen"] == "" and not pool.records.has_tests
    pool.shutdown()


def test_a_request_does_not_wait_for_the_first_answer_of_a_load_test(tmp_path):
    asked, may_answer = threading.Event(), threading.Event()

    def answer_late(body):
        asked.set()
        may_answer.wait(LOAD_LIMIT_SECONDS)
        return ANSWER["/completion"]
    pool, store, launcher = make_pool(tmp_path, launcher=FakeLauncher({"/completion": answer_late}))
    outcome = {}
    tester = threading.Thread(target=lambda: outcome.update(pool.time_load_modes(store.get(MODEL))), daemon=True)
    tester.start()
    assert asked.wait(LOAD_LIMIT_SECONDS)
    loading = threading.Thread(target=load_once, args=(pool, store, OTHER), daemon=True)
    loading.start()
    loading.join(LOAD_LIMIT_SECONDS / 3)
    is_loaded = pool.holds(OTHER)
    may_answer.set()
    tester.join(LOAD_LIMIT_SECONDS)
    assert is_loaded and "a request needed the engine" in outcome["interrupted"] and not pool.records.has_tests
    pool.shutdown()


def test_a_second_load_test_at_the_same_time_is_refused_and_the_first_goes_on(tmp_path):
    hangs = FakeLauncher(ANSWER, loading_when=lambda arguments: True)
    pool, store, launcher = make_pool(tmp_path, launcher=hangs)
    outcome = {}
    tester = threading.Thread(target=lambda: outcome.update(pool.time_load_modes(store.get(MODEL))), daemon=True)
    tester.start()
    wait_until(lambda: launcher.launched)
    with pytest.raises(LoadTestRefused, match="already running"):
        pool.time_load_modes(store.get(OTHER))
    hangs.loading_when = lambda arguments: False
    launcher.launched[0].server.loading = False
    tester.join(20)
    assert outcome["recorded"] and len(launcher.launched) == 3
    assert pool.time_load_modes(store.get(MODEL))["recorded"]
    pool.shutdown()


@pytest.fixture
def worker():
    listener = Listener()
    yield listener.address
    listener.close()


def test_a_model_spread_over_workers_gets_no_remembered_mode(tmp_path, worker):
    pool, store, launcher = make_pool(tmp_path, rpc_workers=[worker], model_settings={MODEL: {"rpc": "always"}})
    remember(pool, store, {DIRECT: 4.0})
    runner = load_once(pool, store)
    assert "--rpc" in launcher.launched[0].arguments and load_mode_flag(launcher.launched[0]) is None
    assert runner.plan.load_choice.why == loadmode.ON_WORKERS
    pool.shutdown()


@pytest.mark.parametrize("settings", [{"model_settings": {MODEL: {"rpc": "always"}}}, {"vram_budget_mb": 150}])
def test_a_model_that_would_be_spread_over_workers_is_not_timed(tmp_path, worker, settings):
    pool, store, launcher = make_pool(tmp_path, rpc_workers=[worker], **settings)
    with pytest.raises(LoadTestRefused, match="rpc workers"):
        pool.time_load_modes(store.get(MODEL))
    assert launcher.launched == []


def test_a_mode_whose_load_hangs_is_left_out(tmp_path):
    hangs = FakeLauncher(ANSWER, loading_when=lambda arguments: arguments[arguments.index("-lm") + 1] == DIRECT)
    pool, store, launcher = make_pool(tmp_path, launcher=hangs, load_timeout_seconds=1)
    result = pool.time_load_modes(store.get(MODEL))
    assert DIRECT in result["failed"] and sorted(result["seconds"]) == sorted([MAPPED, LOCKED])
    assert all(process.returncode == -15 for process in launcher.launched)
    pool.shutdown()


class RefusedLock(FakeLauncher):
    def __init__(self, state_dir):
        super().__init__(ANSWER)
        self.log = state_dir / "logs" / "qwen3_14b.log"

    def __call__(self, arguments, **kwargs):
        if "mmap+mlock" in arguments:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log, "a") as handle:
                handle.write("warning: failed to mlock 10-byte buffer\n")
        return super().__call__(arguments, **kwargs)


def test_a_lock_the_runtime_refuses_is_not_timed_or_remembered(tmp_path):
    pool, store, _ = make_pool(tmp_path, launcher=RefusedLock(tmp_path / "state"))
    result = pool.time_load_modes(store.get(MODEL))
    assert LOCKED in result["failed"] and LOCKED not in result["seconds"]
    pool.shutdown()


def test_a_lock_refused_in_a_real_load_is_forgotten_and_not_claimed(tmp_path):
    pool, store, launcher = make_pool(tmp_path, launcher=RefusedLock(tmp_path / "state"))
    remember(pool, store, {MAPPED: 9.0, LOCKED: 2.0})
    runner = load_once(pool, store)
    assert load_mode_flag(launcher.launched[0]) == LOCKED
    assert runner.plan.run["load_mode"] == MAPPED and runner.plan.load_choice.why == loadmode.LOCK_REFUSED
    assert pool.records.timed(pool._load_facts(runner.plan).key) == {MAPPED: 9.0}
    pool.shutdown()


@pytest.mark.parametrize("holder, is_kept", [("plain", True), ("", False)])
def test_what_a_restricted_key_asks_for_never_forgets_locking(tmp_path, holder, is_kept):
    pool, store, launcher = make_pool(tmp_path, launcher=RefusedLock(tmp_path / "state"))
    remember(pool, store, {MAPPED: 9.0, LOCKED: 2.0})
    runner = load_once(pool, store, load_options={"threads": 1}, holder=holder)
    assert load_mode_flag(launcher.launched[0]) == LOCKED
    assert (LOCKED in pool.records.timed(pool._load_facts(runner.plan).key)) is is_kept
    pool.shutdown()


def broken(*args, **kwargs):
    raise RuntimeError("made up fault")


def alive(launcher):
    return [process for process in launcher.launched if process.returncode is None]


@pytest.mark.parametrize("break_it", [lambda pool: setattr(pool, "disks", broken), lambda pool: setattr(pool, "ram", broken),
                                      lambda pool: setattr(pool.records, "timed", broken)])
def test_a_fault_while_the_mode_is_chosen_loads_with_the_default_mode(tmp_path, break_it):
    pool, store, launcher = make_pool(tmp_path)
    remember(pool, store, {DIRECT: 4.0})
    break_it(pool)
    runner = load_once(pool, store)
    assert load_mode_flag(launcher.launched[0]) is None and runner.plan.load_choice.why == loadmode.CHOICE_FAILED
    pool.shutdown()
    assert alive(launcher) == []


@pytest.mark.parametrize("load", [load_once, lambda pool, store: pool.warm_load(store.get(MODEL))])
def test_a_fault_while_a_load_is_recorded_leaves_the_runtime_in_the_pool(tmp_path, caplog, load):
    pool, store, launcher = make_pool(tmp_path)
    pool.records.note_load = broken
    load(pool, store)
    assert [runner.name for runner in pool.loaded()] == [MODEL] and "could not record the load" in caplog.text
    pool.shutdown()
    assert alive(launcher) == []


def test_a_fault_while_a_refused_lock_is_forgotten_stops_the_runtime(tmp_path):
    pool, store, launcher = make_pool(tmp_path, launcher=RefusedLock(tmp_path / "state"))
    remember(pool, store, {LOCKED: 2.0})
    pool.records.forget_mode = broken
    with pytest.raises(LoadError, match="unexpected error; the engine log has the details"):
        load_once(pool, store)
    assert len(launcher.launched) == 1 and alive(launcher) == [] and pool.loading == {} and pool.loaded() == []


@pytest.mark.parametrize("step", ["start_scrubbed_log", "loaded_cpu_library"])
def test_a_fault_after_the_runtime_started_stops_it(tmp_path, monkeypatch, step):
    pool, store, launcher = make_pool(tmp_path)
    monkeypatch.setattr(runner_module, step, broken)
    with pytest.raises(LoadError, match="unexpected error"):
        load_once(pool, store)
    assert len(launcher.launched) == 1 and alive(launcher) == [] and pool.loading == {}


def test_load_and_swap_times_are_kept_per_model(tmp_path):
    pool, store, launcher = make_pool(tmp_path, vram_budget_mb=150)
    pool.launcher = taking_measurable_time(launcher)
    load_once(pool, store)
    load_once(pool, store, OTHER)
    times = pool.records.describe()
    assert times[MODEL]["last_load_seconds"] > 0 and times[MODEL]["last_swap_seconds"] is None
    assert times[OTHER]["last_swap_seconds"] >= times[OTHER]["last_load_seconds"]
    assert times[OTHER]["typical_load_seconds"] == times[OTHER]["last_load_seconds"] and times[OTHER]["load_mode"] is None
    saved = json.loads((tmp_path / "state" / "load_times.json").read_text())
    assert sorted(saved["models"]) == sorted([MODEL, OTHER])
    pool.shutdown()


def test_typical_is_the_middle_of_the_kept_times(tmp_path):
    records = LoadRecords(tmp_path / "load_times.json")
    for seconds in (1.0, 100.0, 2.0):
        records.note_load(MODEL, seconds, None, loadmode.LoadChoice("why", DIRECT))
    entry = records.describe()[MODEL]
    assert (entry["last_load_seconds"], entry["typical_load_seconds"], entry["load_mode"]) == (2.0, 2.0, DIRECT)


def test_the_load_test_route_and_the_state_routes(tmp_path):
    running = RunningEngine(tmp_path, ANSWER, runner_binary=str(tmp_path / PINNED / "arty-runtime-server"),
                            default_keep_alive="-1", auto_ctx=False, vram_budget_mb=100000)
    pool = running.engine.pool
    pool.disks, pool.drop_cache, pool.ram = lambda path: LOCAL_SSD, lambda path: None, lambda: ROOMY_RAM_MB
    pool.lock_limit = lambda: None
    pool.launcher = taking_measurable_time(running.launcher)
    try:
        result = http_json(f"{running.url}/api/load-test", {"model": MODEL})
        assert result["recorded"] and sorted(result["seconds"]) == sorted([MAPPED, DIRECT])
        http_json(f"{running.url}/api/generate", {"model": MODEL})
        status = http_json(f"{running.url}/api/status")
        assert status["load_times"][MODEL]["last_load_seconds"] > 0 and status["main_model"] is None
        assert status["loaded"][0]["load_mode"] == {"mode": result["chosen"], "why": loadmode.REMEMBERED}
        assert error_of(lambda: http_json(f"{running.url}/api/load-test", {}))[0] == 400
    finally:
        running.close()


@pytest.fixture
def testable_engine(tmp_path):
    running = RunningEngine(tmp_path, ANSWER, runner_binary=str(tmp_path / PINNED / "arty-runtime-server"), auto_ctx=False,
                            default_keep_alive="-1", vram_budget_mb=100000)
    pool = running.engine.pool
    pool.disks, pool.drop_cache = lambda path: LOCAL_SSD, lambda path: None
    yield running
    running.close()


def ask_for_a_load_test(running, headers=None):
    request = urllib.request.Request(f"{running.url}/api/load-test", data=json.dumps({"model": MODEL}).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def test_a_load_test_is_only_started_from_the_engine_s_own_machine(testable_engine, monkeypatch):
    asked = []
    monkeypatch.setattr(server, "is_this_machine", lambda address: asked.append(address))
    status, answer = error_of(lambda: ask_for_a_load_test(testable_engine))
    assert status == 403 and "own machine" in answer["error"] and asked == ["127.0.0.1"]
    assert testable_engine.launcher.launched == []


@pytest.mark.parametrize("address, is_own", [("127.0.0.1", True), ("::1", True), ("::ffff:127.0.0.1", True), ("192.0.2.7", False),
                                             ("::ffff:192.0.2.7", False), ("fe80::1%eth0", False), ("", False)])
def test_only_a_loopback_address_is_the_engine_s_own_machine(address, is_own):
    assert server.is_this_machine(address) is is_own


@pytest.mark.parametrize("header", ["Forwarded", "X-Forwarded-For", "x-forwarded-host", "X-Forwarded-Proto", "X-Original-Forwarded-For",
                                    "X-Real-IP", "Via"])
def test_a_load_test_passed_on_by_a_proxy_is_refused(testable_engine, header):
    status, answer = error_of(lambda: ask_for_a_load_test(testable_engine, {header: "127.0.0.1"}))
    assert status == 403 and "proxy" in answer["error"] and testable_engine.launcher.launched == []
    assert ask_for_a_load_test(testable_engine)["recorded"]


def wait_until(condition, seconds=10):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.02)
