import dataclasses
import hashlib
import json
import os
import resource
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

import stand_in_card
from engine_harness import RunningEngine, http_json
from arty_engine.config import Config
from arty_engine.gpu import MIB
from bench import session
from fake_store import QWEN3, add_model
from test_compat import REPLIES
from test_promptdisk import SETUP

REPOSITORY = Path(__file__).resolve().parents[1]
RELEASE = "runtime-b12110-linux-cuda-12.8-x64"
SMALL, BIG, EXPERTS, LOOKER = "small:1b", "big:14b", "mix:30b", "looker:9b"
TOTAL_MB, IDLE_MB = 12288, 300
WAIT_SECONDS = 240
MOST_SECONDS_WITHOUT_A_STEP = 60
SCORING = """from dataclasses import dataclass
@dataclass
class Outcome:
    text: str
    tools: tuple = ()
    seconds: float = 0
    error: str = ""
def score(case, outcome):
    return {"passed": case.wanted in outcome.text, "tools_used": outcome.tools}
def summarise(results):
    return {"passed": sum(result["passed"] for result in results), "cases": len(results)}
"""
BATTERY = """from dataclasses import dataclass
@dataclass
class Case:
    message: str
    wanted: str
    tools: tuple = ()
CHAT_CASES = [Case("is it fine?", "fine"), Case("say no", "no")]
"""

pytestmark = pytest.mark.time_limit(500)


DISK_THAT_FILLS_UP = """import collections, os, pathlib, shutil
def disk_usage(path):
    told = pathlib.Path(os.environ["STAND_IN_CARD"], "disk.txt")
    known = dict(line.rsplit(" ", 1) for line in told.read_text().splitlines()) if told.exists() else {}
    free = int(known[str(path)]) * 1024 * 1024 if str(path) in known else 10**14
    return collections.namedtuple("usage", "total used free")(10**15, 0, free)
shutil.disk_usage = disk_usage
"""


DISK_THAT_CANNOT_BE_READ = """import shutil
measured = shutil.disk_usage
def disk_usage(path):
    if str(path) == {place!r}:
        raise OSError(5, "Input/output error", str(path))
    return measured(path)
shutil.disk_usage = disk_usage
"""


SETTLES_AT_ONCE = """import time
wait = time.sleep
time.sleep = lambda seconds: wait(0.1 if seconds == 2 else seconds)
"""


def is_a_child_of(session_pid: int, folder: Path) -> bool:
    try:
        return int((folder / "stat").read_text().rpartition(")")[2].split()[1]) == session_pid
    except OSError:
        return False


def answer_of(record: dict) -> dict:
    assert len(record["runs"]) == 3
    return record["runs"][1]["answer"]


def script(path: Path, *arguments: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\nexec {" ".join(arguments)} "$@"\n')
    path.chmod(0o755)


class Bench:
    def __init__(self, tmp_path: Path):
        self.tmp_path = tmp_path
        self.card_folder, self.folder, self.tools = tmp_path / "card", tmp_path / "session", tmp_path / "bin"
        (self.card_folder / stand_in_card.RUNNING).mkdir(parents=True)
        self.card()
        self.runtime()
        script(self.tools / "nvidia-smi", sys.executable, stand_in_card.__file__, "smi")
        script(self.tools / "systemd-run", "false")
        script(tmp_path / RELEASE / "arty-runtime-server", sys.executable, stand_in_card.__file__, "serve")
        self.store = tmp_path / "live-models"
        add_model(self.store, "small", "1b", QWEN3, {"blk.0.w": (10, 10)})
        add_model(self.store, "big", "14b", QWEN3, {"blk.0.w": (1000, 1000)})
        add_model(self.store, "mix", "30b", {**QWEN3, "general.architecture": "mix", **{name.replace("qwen3.", "mix."): value
                                                                                       for name, value in QWEN3.items() if "qwen3." in name}},
                  {"blk.0.w": (10, 10), "blk.0.ffn_up_exps.weight": (10, 10)}, tensor_bytes={"blk.0.ffn_up_exps.weight": 64 * MIB})
        self.live = RunningEngine(tmp_path, REPLIES, vram_budget_mb=100000)
        self.live_config = tmp_path / "live.json"
        self.settings()
        (tmp_path / "support").mkdir()
        (tmp_path / "support" / "eval_scoring.py").write_text(SCORING)
        (tmp_path / "support" / "e2e_battery.py").write_text(BATTERY)
        (tmp_path / "prompt.md").write_text("You are Arty.")
        self.started = []
        self.start_code = ""
        self.at_start_of_python(SETTLES_AT_ONCE)
        self.at_start_of_python(DISK_THAT_FILLS_UP)

    def settings(self, **changed) -> None:
        self.live_config.write_text(json.dumps({
            "listen": self.live.url.removeprefix("http://"), "store": str(self.store), "state_dir": str(self.tmp_path / "live-state"),
            "runner_binary": str(self.tmp_path / RELEASE / "arty-runtime-server"), "library_path": [], "gpu_backend": "cuda",
            "load_overhead_mb": 100, "default_ctx": 2048, "speculative": {BIG: {"draft": SMALL}}, **changed}))

    def card(self, used: int = IDLE_MB, temperature: int = 50) -> None:
        self._write(stand_in_card.CARD, {"total": TOTAL_MB, "used": used, "temperature": temperature})

    def runtime(self, **behaviour) -> None:
        self._write(stand_in_card.RUNTIME, behaviour)

    def disk(self, free_mb: int, *places: Path) -> None:
        told = self.card_folder / "disk.partial"
        told.write_text("\n".join(f"{place} {free_mb}" for place in places))
        told.replace(self.card_folder / "disk.txt")

    def at_start_of_python(self, code: str) -> None:
        folder = self.tmp_path / "at-start"
        folder.mkdir(exist_ok=True)
        self.start_code += "" if code in self.start_code else code
        (folder / "sitecustomize.py").write_text(self.start_code)
        self.python_path = f"{folder}:{REPOSITORY}"

    def plan(self, *options: str, models: str = SMALL):
        return session.Plan(session.parser().parse_args([
            "--models", models, "--folder", str(self.folder), "--live-config", str(self.live_config),
            "--system-prompt", str(self.tmp_path / "prompt.md"), *options]))

    def _write(self, name: str, value: dict) -> None:
        partial = self.card_folder / f"{name}.partial"
        partial.write_text(json.dumps(value))
        partial.replace(self.card_folder / name)

    @property
    def environment(self) -> dict:
        kept = {name: value for name, value in os.environ.items() if name not in ("ARTY_ENGINE_KEY", "CUDA_VISIBLE_DEVICES")}
        return {**kept, "PATH": f"{self.tools}:{os.environ['PATH']}", stand_in_card.FOLDER: str(self.card_folder),
                "PYTHONPATH": self.python_path}

    def command(self, *options: str, models: str = SMALL) -> list[str]:
        return [sys.executable, str(REPOSITORY / "bench" / "session.py"), "--models", models, "--folder", str(self.folder), "--live-config",
                   str(self.live_config), "--support", str(self.tmp_path / "support"), "--system-prompt", str(self.tmp_path / "prompt.md"),
                   "--num-ctx", "4096", "--context-lengths", "500", *options]

    def start(self, *options: str, models: str = SMALL) -> subprocess.Popen:
        process = subprocess.Popen(self.command(*options, models=models), env=self.environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.started.append(process)
        return process

    def run(self, *options: str, models: str = SMALL) -> tuple[int, str]:
        process = self.start(*options, models=models)
        return self.finish(process)

    def finish(self, process: subprocess.Popen, seconds: float = WAIT_SECONDS) -> tuple[int, str]:
        said = process.communicate(timeout=seconds)[0]
        return process.returncode, said

    def records(self) -> dict:
        return json.loads((self.folder / "results.json").read_text())["steps"]

    def launches(self) -> list[dict]:
        path = self.card_folder / stand_in_card.LAUNCHES
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def wait_for_launch(self, count: int = 1) -> dict:
        ends = time.monotonic() + WAIT_SECONDS
        while len(self.launches()) < count:
            assert time.monotonic() < ends
            time.sleep(0.05)
        return self.launches()[-1]

    def wait_for_status(self, step: str, status: str) -> None:
        ends = time.monotonic() + WAIT_SECONDS
        while not (self.folder / "results.json").exists() or self.records().get(step, {}).get("status") != status:
            assert time.monotonic() < ends
            time.sleep(0.05)

    def own_processes(self) -> list[str]:
        mark, found = f"{stand_in_card.FOLDER}={self.card_folder}".encode(), []
        for folder in Path("/proc").glob("[0-9]*"):
            try:
                if mark in (folder / "environ").read_bytes().split(b"\0"):
                    found.append((folder / "cmdline").read_text())
            except OSError:
                continue
        return found

    def is_as_it_was(self) -> bool:
        ends = time.monotonic() + 20
        while self.own_processes() and time.monotonic() < ends:
            time.sleep(0.1)
        return self.own_processes() == [] and not list(self.folder.glob("session-state-*"))

    def close(self) -> None:
        for process in self.started:
            if process.poll() is None:
                process.kill()
                process.wait()
        self.live.close()


@pytest.fixture
def bench(tmp_path):
    made = Bench(tmp_path)
    yield made
    made.close()


def test_the_dry_run_lists_every_step_with_a_time_and_starts_nothing(bench):
    code, said = bench.run("--dry-run", "--until", "06:30", models=f"{SMALL},{BIG},gone:7b")
    assert code == 0 and bench.launches() == [] and not bench.folder.exists()
    for step in (f"context:{SMALL}", f"guess:{BIG}", f"pair:{BIG}", f"prompt:{SMALL}", f"sizes:{BIG}"):
        assert any(f" {step}: about " in line and line.endswith("min") for line in said.splitlines()), step
    assert f"experts:{SMALL}: left out, the model has no expert layers" in said
    assert "sizes:gone:7b: left out, model 'gone:7b' not found" in said
    assert "together about" in said and "before 06:30" in said


def test_the_plan_stops_at_a_missing_support_folder(bench):
    absent = bench.tmp_path / "absent"
    code, said = bench.run("--dry-run", "--support", str(absent))
    assert code == 2 and bench.launches() == [] and not bench.folder.exists()
    assert said == f"not started: there is no folder {absent}; --support names the one with eval_scoring.py and e2e_battery.py\n"


def test_a_guess_step_that_would_take_over_an_hour_is_split_by_type(bench, monkeypatch):
    for name, value in bench.environment.items():
        monkeypatch.setenv(name, value)
    arguments = session.parser().parse_args(["--models", BIG, "--folder", str(bench.folder), "--live-config", str(bench.live_config),
                                             "--system-prompt", str(bench.tmp_path / "prompt.md"), "--steps", "guess"])
    assert [step.id for step in session.Plan(arguments).steps()] == [f"guess:{BIG}"]
    monkeypatch.setattr(sys.modules["session_plan"], "LONGEST_SHARED_GUESS_SECONDS", 1)
    split = session.Plan(arguments).steps()
    assert [step.id for step in split] == [f"guess:{BIG}:ngram-simple", f"guess:{BIG}:ngram-mod"]
    assert [step.command("", Path())[-4] for step in split] == ["--type=ngram-simple", "--type=ngram-mod"]


def test_a_pair_of_two_families_or_one_that_does_not_fit_is_left_out(bench):
    assert "is of another family" in bench.run("--dry-run", "--steps", "pair", "--pairs", f"{BIG}={EXPERTS}", models=BIG)[1]
    bench.settings(vram_budget_mb=300)
    assert f"the pair with {SMALL} does not fit" in bench.run("--dry-run", "--steps", "pair", models=BIG)[1]


def test_a_whole_session_measures_each_step_alone_and_leaves_everything_as_it_was(bench):
    files = lambda: {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in [*bench.store.rglob("*"), bench.live_config] if path.is_file()}
    before = files()
    code, said = bench.run("--steps", "context,guess,pair,sizes", models=f"{BIG},gone:7b")
    records = bench.records()
    assert code == 0, said
    assert {step: record["status"] for step, record in records.items()} == {
        f"context:{BIG}": "done", "context:gone:7b": "skipped", f"guess:{BIG}": "done", "guess:gone:7b": "skipped",
        f"pair:{BIG}": "done", "pair:gone:7b": "skipped", f"sizes:{BIG}": "done", "sizes:gone:7b": "skipped"}
    assert records[f"context:{BIG}"]["verdict"]["passes"] is True
    assert records[f"context:{BIG}"]["verdict"]["setting"]["model_settings"][BIG]["ctx"] > 2048
    guess = records[f"guess:{BIG}"]
    answer = answer_of(guess)
    assert set(answer["types"]) == {"ngram-simple", "ngram-mod"} and {"thinking", "code edit"} <= set(answer["kinds"])
    assert guess["verdict"]["passes"] and guess["verdict"]["setting"]["speculative"][BIG]["spec_type"].startswith("ngram-")
    assert records[f"pair:{BIG}"]["verdict"]["setting"] == {"speculative": {BIG: {"draft": SMALL, "spec_type": "draft-simple"}}}
    assert answer_of(records[f"sizes:{BIG}"])["chat"]["summary"] == {"passed": 1, "cases": 2}
    runs = [run for record in records.values() for run in record.get("runs", [])]
    assert len(runs) == 12 and all(run["card"]["released"] and run["card"]["after"]["used_mb"] == IDLE_MB for run in runs)
    assert all(run["temperature_c"] == {"start": 50, "end": 50} for run in runs)
    assert all(launch["others"] == [] for launch in bench.launches())
    page = (bench.folder / "table.md").read_text()
    assert "What each size can do" in page and f"| {BIG} |" in page and page in said
    assert files() == before and bench.live.launcher.launched == [] and not (bench.tmp_path / "live-state").exists()
    assert bench.is_as_it_was()


@pytest.mark.parametrize("model, extra_args, says", [
    (LOOKER, {}, True), (BIG, {BIG: ["--spec-type", "ngram-simple"]}, False)], ids=["reads pictures", "set by hand"])
def test_a_model_auto_leaves_alone_is_measured_when_it_is_named(bench, model, extra_args, says):
    add_model(bench.store, "looker", "9b", QWEN3, {"blk.0.w": (10, 10)}, projector={"general.architecture": "clip"})
    bench.settings(extra_args=extra_args)
    before = bench.live_config.read_bytes()
    code, said = bench.run("--steps", "guess", models=model)
    record = bench.records()[f"guess:{model}"]
    assert code == 0 and record["status"] == "done" and record["verdict"]["passes"], said
    assert record["verdict"]["setting"]["speculative"][model]["spec_type"].startswith("ngram-")
    assert ("only text answers were measured, pictures were not" in record["verdict"]["why"]) is says
    assert ("pictures were not" in (bench.folder / "table.md").read_text()) is says
    guessed = [launch["arguments"].count("--spec-type") for launch in bench.launches()]
    assert guessed == [0, 1, 1] * 18 and bench.live_config.read_bytes() == before
    assert bench.live.launcher.launched == [] and bench.is_as_it_was()


def test_the_expert_cache_is_compared_off_against_the_sizes(bench):
    bench.settings(vram_budget_mb=320)
    code, said = bench.run("--steps", "experts", "--expert-sizes", "8,16,500", "--tune-seconds", "60", "--num-ctx", "2048", models=EXPERTS)
    assert code == 1
    records = bench.records()
    assert [step.rpartition(":")[2] for step in records] == ["off", "8", "16", "500", "tune"], said
    assert records[f"experts:{EXPERTS}:off"]["verdict"]["passes"] is None
    for size in (8, 16):
        found = records[f"experts:{EXPERTS}:{size}"]
        assert found["status"] == "done", said
        assert found["verdict"]["passes"] is True
        assert found["verdict"]["setting"]["model_settings"][EXPERTS]["expert_cache_mb"] == size
    refused = records[f"experts:{EXPERTS}:500"]
    assert refused["status"] == "failed" and "the cards have too little room for it" in refused["why"], said
    given = [launch["arguments"][launch["arguments"].index("--moe-cache-mib") + 1] for launch in bench.launches()
             if "--moe-cache-mib" in launch["arguments"]]
    assert {"8", "16"} <= set(given) and "--moe-cache-mib" not in bench.launches()[0]["arguments"]
    assert records[f"experts:{EXPERTS}:tune"]["status"] == "done", said


def test_sizes_are_compared_only_with_the_step_without_the_cache_of_their_own_session(bench):
    bench.settings(vram_budget_mb=320)
    options = ("--steps", "experts", "--tune-seconds", "60", "--num-ctx", "2048")
    code, said = bench.run(*options, "--expert-sizes", "8", models=EXPERTS)
    assert code == 0, said
    off, first, second = (f"experts:{EXPERTS}:{label}" for label in ("off", "8", "16"))
    before = bench.records()
    code, said = bench.run(*options, "--expert-sizes", "8,16", models=EXPERTS)
    after = bench.records()
    assert code == 0 and f"{first}: done before" in said and f"{off}: started" in said, said
    assert after[first] == before[first] and after[first]["verdict"]["passes"] is True
    assert after[off]["session"] == after[second]["session"] != after[first]["session"]
    assert after[second]["verdict"]["passes"] is True
    assert after[f"{off} @ {before[off]['session']}"]["runs"] == before[off]["runs"]


def test_a_size_whose_comparison_failed_is_measured_again_beside_it(bench, monkeypatch):
    bench.settings(vram_budget_mb=320)
    steps = bench.plan("--steps", "experts", "--expert-sizes", "8", "--num-ctx", "2048", models=EXPERTS).steps()
    if len(steps) == 1:
        pytest.fail(steps[0].skip)
    off, size, tune = steps
    done = {"status": "done", "session": "one", "conditions": size.conditions}
    records = {size.id: {**done, "asked": size.asked, "about": size.about}, tune.id: {**done, "asked": tune.asked, "about": tune.about},
               off.id: {**done, "status": "failed", "asked": off.asked, "about": off.about, "failures": 1}}
    assert session.unfinished(records, steps) == {off.id, size.id}
    records[off.id]["failures"] = 3
    assert session.unfinished(records, steps) == set()
    records[off.id]["status"] = "done"
    assert session.unfinished(records, steps) == set()


@pytest.mark.parametrize("changed", ["model", "runtime", "system prompt", "tools"])
def test_a_changed_file_makes_the_step_run_again(bench, changed):
    tools = bench.tmp_path / "tools.json"
    tools.write_text("[]")
    options = ("--steps", "sizes", "--tools", str(tools))
    before = bench.plan(*options).steps()[0]
    path = {"model": bench.plan(*options).store.get(SMALL).model_path, "runtime": bench.tmp_path / RELEASE / "arty-runtime-server",
            "system prompt": bench.tmp_path / "prompt.md", "tools": tools}[changed]
    known = {before.id: {"status": "done", "asked": before.asked, "about": before.about}}
    assert session.unfinished(known, bench.plan(*options).steps()) == set()
    found = path.stat()
    os.utime(path, ns=(found.st_atime_ns, found.st_mtime_ns + 1))
    after = bench.plan(*options).steps()[0]
    assert session.unfinished(known, [after]) == {before.id} and after.conditions != before.conditions


def test_a_runtime_put_behind_the_same_link_makes_the_step_run_again(bench):
    link = bench.tmp_path / "server"
    link.symlink_to(bench.tmp_path / RELEASE / "arty-runtime-server")
    bench.settings(runner_binary=str(link))
    before = bench.plan("--steps", "sizes").steps()[0]
    other = bench.tmp_path / "runtime-b12111-linux-cuda-12.8-x64" / "arty-runtime-server"
    script(other, sys.executable, stand_in_card.__file__, "serve")
    link.unlink()
    link.symlink_to(other)
    assert bench.plan("--steps", "sizes").steps()[0].asked != before.asked


def test_the_runs_of_steps_that_are_compared_go_there_and_back(bench):
    code, said = bench.run("--steps", "sizes", models=f"{SMALL},{BIG}")
    started = [line.split(": ")[0].removeprefix("sizes:") for line in said.splitlines() if ": started " in line]
    assert code == 0 and started == [SMALL, BIG, BIG, SMALL, SMALL, BIG], said
    page = (bench.folder / "table.md").read_text()
    assert "| 3 | 50 to 50, 50 to 50, 50 to 50 |" in page and "20 (20 to 20)" in page


def test_a_run_waits_until_the_card_has_cooled(bench):
    bench.card(temperature=61)
    process = bench.start("--steps", "sizes", "--start-at", "55")
    time.sleep(4)
    assert bench.launches() == [] and process.poll() is None
    bench.card(temperature=55)
    code, said = bench.finish(process)
    assert code == 0 and "waits for the card to cool from 61 C to 55 C" in said, said


def test_a_wait_for_a_cooler_card_can_be_stopped(bench):
    bench.card(temperature=61)
    process = bench.start("--steps", "sizes", "--start-at", "55")
    time.sleep(4)
    process.send_signal(signal.SIGINT)
    code, said = bench.finish(process)
    assert code == 3 and "stopped by hand (SIGINT)" in said and bench.launches() == []


@pytest.mark.time_limit(60)
def test_a_card_that_does_not_cool_ends_the_session(bench, monkeypatch, capsys):
    for name, value in bench.environment.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(session, "MOST_COOLING_SECONDS", 0)
    monkeypatch.setattr(session.signal, "signal", lambda number, handler: None)
    bench.card(temperature=61)
    bench.folder.mkdir()
    limits = session.Limits("cuda", "http://127.0.0.1:9", 80, 1000, start_c=60)
    assert session.Session(bench.folder, [session.Step("sizes:x", "sizes", "x")], {}, limits, 60).run() == session.STOPPED_EARLY
    assert "still at 61 C" in capsys.readouterr().err


def test_the_limits_hold_while_the_card_cools(bench, monkeypatch, capsys):
    for name, value in bench.environment.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(session, "MOST_COOLING_SECONDS", 2)
    monkeypatch.setattr(session.signal, "signal", lambda number, handler: None)
    bench.card(temperature=81)
    bench.folder.mkdir()
    limits = session.Limits("cuda", "http://127.0.0.1:9", 80, 1000, start_c=60)
    assert session.Session(bench.folder, [session.Step("sizes:x", "sizes", "x")], {}, limits, 60).run() == session.STOPPED_EARLY
    assert "the card is at 81 C and the limit is 80 C (while the card cooled)" in capsys.readouterr().err


def test_a_long_session_offers_a_short_form_with_fewer_sizes_and_as_many_runs(bench):
    bench.settings(vram_budget_mb=320)
    options = ("--dry-run", "--steps", "experts,context", "--expert-sizes", "8,16,24", "--context-lengths", "500,1000,2000", "--num-ctx", "2048")
    code, said = bench.run(*options, models=EXPERTS)
    assert code == 0 and "each step runs 3 times" in said and "--short" not in said, said
    code, said = bench.run(*options, "--until", f"{datetime.now() + timedelta(minutes=5):%H:%M}", models=EXPERTS)
    assert "too long" in said and "--short takes about" in said and "expert sizes 16" in said and "context lengths 1000" in said, said
    code, short = bench.run(*options, "--short", models=EXPERTS)
    assert f"{EXPERTS}:16: about" in short and f"{EXPERTS}:8:" not in short and "each step runs 3 times" in short


def test_the_saved_prompt_step_times_reading_memory_and_disk(bench):
    (bench.tmp_path / "prompt.md").write_text(SETUP)
    bench.runtime(keeps_slots=True)
    bench.settings(prompt_disk_mb=100_000)
    bench.at_start_of_python("from arty_engine import promptdisk\npromptdisk.QUIET_SECONDS = 0.5\npromptdisk.TICK_SECONDS = 0.5\n")
    code, said = bench.run("--steps", "prompt")
    found = bench.records()[f"prompt:{SMALL}"]
    assert code == 0 and found["status"] == "done", said
    answer = answer_of(found)
    assert answer["problem"] == "" and answer["tokens"] > 1024 and answer["restore_seconds"] >= 0 and answer["read_seconds"] > 0
    assert set(answer["first_word_seconds"]) == {"read", "memory", "disk"} and "from disk (restore" in found["verdict"]["why"]
    with_tools = answer_of(bench.records()[f"prompt:{SMALL}:tools"])
    assert with_tools["tool_count"] == 40 and with_tools["tokens"] > answer["tokens"] and with_tools["problem"] == ""
    assert bench.is_as_it_was()


def test_the_prompt_step_has_a_case_with_forty_tools(bench):
    plain, with_tools = bench.plan("--steps", "prompt").steps()
    assert [plain.id, with_tools.id] == [f"prompt:{SMALL}", f"prompt:{SMALL}:tools"]
    assert with_tools.command("", Path())[-4:-2] == ["--prompt-tools", "40"] and "--prompt-tools" not in plain.command("", Path())
    assert with_tools.seconds > plain.seconds


def test_without_room_on_disk_for_a_saved_prompt_the_step_is_left_out(bench):
    bench.settings(prompt_disk_mb=0)
    assert ["prompt_disk_mb is 0" in step.skip for step in bench.plan("--steps", "prompt").steps()] == [True]


def test_a_session_stopped_halfway_goes_on_with_what_is_not_done(bench):
    first = bench.start("--steps", "context,sizes")
    bench.wait_for_launch()
    bench.wait_for_status(f"context:{SMALL}", "done")
    bench.runtime(waits=60)
    bench.wait_for_launch(len(bench.launches()) + 1)
    first.send_signal(signal.SIGINT)
    code, said = bench.finish(first)
    assert code == 3 and "stopped by hand (SIGINT)" in said and "goes on from here" in said
    assert bench.records()[f"context:{SMALL}"]["status"] == "done" and bench.records()[f"sizes:{SMALL}"]["status"] == "stopped"
    assert bench.is_as_it_was()
    kept = bench.records()[f"context:{SMALL}"]
    bench.runtime()
    code, said = bench.run("--steps", "context,sizes")
    assert code == 0 and f"context:{SMALL}: done before" in said
    assert bench.records()[f"context:{SMALL}"] == kept and bench.records()[f"sizes:{SMALL}"]["status"] == "done"
    code, said = bench.run("--steps", "context", "--num-ctx", "2048")
    assert "done before" not in said


@pytest.mark.parametrize("reason", ["too hot", "taken", "unreadable", "in use"])
def test_no_step_starts_while_something_speaks_against_it(bench, reason):
    if reason == "too hot":
        bench.card(temperature=81)
        wanted = "the card is at 81 C and the limit is 80 C"
    elif reason == "taken":
        bench.card(used=6000)
        wanted = "the card has 6288 MiB free and a step needs 10444 MiB"
    elif reason == "unreadable":
        bench.card(temperature="[N/A]")
        wanted = "the temperature of the card cannot be read"
    else:
        http_json(f"{bench.live.url}/api/generate", {"model": "qwen3:14b"})
        wanted = "the live service has qwen3:14b loaded"
    code, said = bench.finish(bench.start("--steps", "sizes"), MOST_SECONDS_WITHOUT_A_STEP)
    assert code == 3 and wanted in said, said
    assert bench.launches() == [] and bench.is_as_it_was()


@pytest.mark.parametrize("minutes, code", [(-1, session.STOPPED_EARLY), (5, session.SOME_FAILED)])
def test_no_step_starts_after_the_time_that_was_set(bench, monkeypatch, capsys, minutes, code):
    for name, value in bench.environment.items():
        monkeypatch.setenv(name, value)
    bench.folder.mkdir()
    limits = session.Limits("cuda", "http://127.0.0.1:9", 80, 1000, datetime.now() + timedelta(minutes=minutes))
    step = session.Step("sizes:x", "sizes", "x", command=lambda url, output: ["false"], config={"no such setting": 1})
    handlers = [signal.getsignal(number) for number in session.STOP_SIGNALS]
    monkeypatch.setattr(session.signal, "signal", lambda number, handler: None)
    assert session.Session(bench.folder, [step], {}, limits, 60).run() == code
    assert ("the time set with --until" in capsys.readouterr().err) is (minutes < 0)
    assert [signal.getsignal(number) for number in session.STOP_SIGNALS] == handlers and bench.is_as_it_was()


def test_a_time_of_day_that_has_passed_is_tomorrow():
    earlier = datetime.now() - timedelta(minutes=2)
    assert timedelta(hours=23) < session.time_of_day(f"{earlier:%H:%M}") - datetime.now() < timedelta(hours=24)


def test_a_live_service_that_is_not_running_is_in_nobody_s_way(bench):
    bench.settings(listen="127.0.0.1:9")
    assert bench.run("--steps", "sizes")[0] == 0


def test_a_live_service_that_cannot_be_asked_counts_as_in_use(bench):
    bench.live.engine.turns.status = lambda: "broken"
    code, said = bench.run("--steps", "sizes")
    assert code == 3 and "nobody can tell whether it is in use" in said and bench.launches() == []


@pytest.mark.parametrize("kind", ["running", "waiting"])
def test_a_request_to_the_live_service_counts_as_use_without_a_loaded_model(bench, kind):
    queue = {"running": {"chat": 0}, "waiting": {"chat": 0}, **{kind: {"chat": 1, "voice": 1}}}
    bench.live.engine.turns.status = lambda: queue
    code, said = bench.run("--steps", "sizes")
    assert code == 3 and "the live service is in use: 2 request(s)" in said and bench.launches() == [], said


def test_the_live_extra_arguments_reach_the_runtime_and_a_change_forces_a_new_run(bench):
    bench.settings(extra_args={SMALL: ["--made-up-option", "7"], BIG: ["--other"]})
    step = bench.plan("--steps", "sizes").steps()[0]
    assert step.config["extra_args"] == {SMALL: ["--made-up-option", "7"]}
    assert bench.run("--steps", "sizes")[0] == 0
    given = [launch["arguments"] for launch in bench.launches()]
    assert given and all(arguments[arguments.index("--made-up-option") + 1] == "7" and "--other" not in arguments for arguments in given)
    bench.settings(extra_args={SMALL: ["--made-up-option", "8"]})
    assert session.unfinished(bench.records(), bench.plan("--steps", "sizes").steps()) == {step.id}


def test_a_killed_slice_stops_the_session_and_the_live_model_comes_back_after_it(bench):
    bench.runtime(waits=100)
    port = bench.live.url.rpartition(":")[2]
    slice_script = REPOSITORY / "tools" / "container" / "slice.sh"
    script(bench.tools / "systemctl", "false")
    environment = {**bench.environment, "SLICE_LOCK": str(bench.tmp_path / "gpu-lock"), "SLICE_ENGINE_PORT": port, "SLICE_CONTROLLER": "none",
                   "SLICE_WORK_DIR": str(REPOSITORY), "ARTY_ENGINE_SITE": "", "ARTY_MAIN_MODEL": "qwen3:14b"}
    process = subprocess.Popen(["bash", str(slice_script), *bench.command("--steps", "sizes")], env=environment, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
    bench.started.append(process)
    runtime = bench.wait_for_launch()["pid"]
    process.kill()
    ends = time.monotonic() + WAIT_SECONDS
    while not bench.live.launcher.launched:
        assert time.monotonic() < ends
        time.sleep(0.02)
    assert not Path(f"/proc/{runtime}").exists() and bench.records()[f"sizes:{SMALL}"]["status"] == "stopped"
    while (bench.tmp_path / "gpu-lock").exists():
        assert time.monotonic() < ends
        time.sleep(0.05)
    assert len(bench.live.launcher.launched) == 1 and bench.is_as_it_was()


@pytest.mark.parametrize("change", ["heat", "use"])
def test_a_step_ends_when_the_card_gets_too_hot_or_the_live_service_is_used(bench, change):
    bench.runtime(waits=100)
    process = bench.start("--steps", "sizes")
    bench.wait_for_launch()
    if change == "heat":
        bench.card(temperature=90)
    else:
        http_json(f"{bench.live.url}/api/generate", {"model": "qwen3:14b"})
    code, said = bench.finish(process)
    assert code == 3 and "(during a step)" in said and bench.records()[f"sizes:{SMALL}"]["status"] == "stopped"
    assert bench.is_as_it_was()


def test_card_memory_that_stays_taken_ends_the_session_loudly(bench):
    bench.runtime(waits=1)
    process = bench.start("--steps", "sizes", models=f"{SMALL},{BIG}")
    bench.wait_for_launch()
    bench.card(used=4000)
    code, said = bench.finish(process)
    assert code == 4 and "LOOK AT THE CARD" in said and "4000 MiB of the card are in use, 300 MiB were before the step" in said
    assert f"sizes:{BIG}" not in bench.records() and bench.records()[f"sizes:{SMALL}"]["runs"][-1]["card"]["released"] is False
    assert bench.is_as_it_was()


PROTECTIVE = {"pull_keep_free_mb": 20000, "vram_budget_mb": 9000, "load_overhead_mb": 900, "fit_target_mb": 300, "cache_ram_mb": 512,
              "parallel": 2, "queue_limit": 9, "load_timeout_seconds": 77, "pull_rate_bytes": 1000, "prompt_disk_mb": 99}
ABOUT_SPEED = {"runner_binary", "library_path", "gpu_backend", "runtimes", "named_runtimes", "vulkan_for_old_cards", "kv_cache_type",
               "flash_attn", "batch", "ubatch", "compact_tool_json"}
SET_BY_THE_SESSION = {"listen", "store", "model_roots", "state_dir", "default_ctx", "auto_ctx", "extra_args", "model_settings", "speculative"}
OF_NO_USE_TO_THE_SESSION = {
    "background_wait_seconds", "stop_background_for_urgent", "carry_on_wait_seconds", "guests", "voice_callers", "owner_key_file",
    "default_keep_alive", "trainer_url",
    "internal_models", "thinking_leakers", "allowed_hosts", "allowed_origins", "remote_models", "rpc_workers", "runtime_url",
    "model_aliases", "short_names_file", "bench_report", "restricted_words", "main_model", "capability_records", "drain_seconds",
    "api_keys", "extra_runtimes", "extra_runtime_paths"}


def test_every_live_setting_that_protects_the_machine_is_taken_over(bench):
    bench.settings(**PROTECTIVE)
    steps = bench.plan("--steps", "context,sizes").steps()
    assert len(steps) == 2 and all({name: step.config[name] for name in PROTECTIVE} == PROTECTIVE for step in steps)
    plan = sys.modules["session_plan"]
    assert set(plan.PROTECTS_THE_MACHINE) == set(PROTECTIVE) and set(plan.KEPT_FROM_LIVE) == ABOUT_SPEED


def test_a_new_setting_has_to_be_sorted_into_taken_over_or_not():
    sorted_in = [*PROTECTIVE, *ABOUT_SPEED, *SET_BY_THE_SESSION, *OF_NO_USE_TO_THE_SESSION]
    assert sorted(sorted_in) == sorted(item.name for item in dataclasses.fields(Config))


@pytest.mark.parametrize("live, kept", [(None, 15360), (2048, 15360), (20000, 20000)])
def test_the_larger_of_the_live_value_and_15_gib_stays_free(bench, live, kept):
    bench.settings(**({} if live is None else {"pull_keep_free_mb": live}))
    assert bench.plan("--steps", "sizes").steps()[0].config["pull_keep_free_mb"] == kept


SYSTEM = Path("/")
OWNERS_LIMIT = "pull_keep_free_mb of the live service"
DISKS = [("folder", 15360, f"{OWNERS_LIMIT}, for the session's folder"), ("store", 15360, f"{OWNERS_LIMIT}, for the model store"),
         ("system", 4096, "the session's own limit for the system disk")]


def place_of(bench, name: str) -> Path:
    return {"folder": bench.folder, "store": bench.store, "system": SYSTEM}[name]


@pytest.mark.parametrize("name, keeps, limit", DISKS)
def test_no_step_starts_on_a_disk_that_is_too_full(bench, name, keeps, limit):
    bench.settings(pull_keep_free_mb=15360)
    full = place_of(bench, name)
    bench.disk(keeps - 1, full)
    code, said = bench.run("--steps", "sizes")
    assert code == 3 and f"the disk of {full} has {keeps - 1} MiB free and {keeps} MiB stay free ({limit})" in said, said
    assert bench.launches() == [] and bench.is_as_it_was()


@pytest.mark.parametrize("name", ["folder", "store", "system"])
def test_no_step_starts_on_a_disk_that_cannot_be_read(bench, name):
    unreadable = place_of(bench, name)
    bench.folder.mkdir()
    bench.at_start_of_python(DISK_THAT_CANNOT_BE_READ.format(place=str(unreadable)))
    told = f"the disk of {unreadable} cannot be read ([Errno 5] Input/output error: '{unreadable}')"
    code, said = bench.run("--dry-run", "--steps", "sizes")
    assert code == 0 and f"the session would not start a step now: {told}" in said, said
    code, said = bench.run("--steps", "sizes")
    assert code == 3 and f"stopped: {told} (before sizes:{SMALL})" in said and "Traceback" not in said, said
    assert bench.launches() == [] and bench.is_as_it_was()


def test_a_session_runs_beside_a_small_system_disk(bench):
    bench.disk(5670, SYSTEM)
    code, said = bench.run("--steps", "sizes")
    assert code == 0 and bench.records()[f"sizes:{SMALL}"]["status"] == "done", said


def test_a_machine_with_one_disk_keeps_the_owners_limit(bench):
    bench.disk(15359, SYSTEM, bench.folder, bench.store)
    code, said = bench.run("--steps", "sizes")
    assert code == 3 and f"the disk of {bench.folder} has 15359 MiB free and 15360 MiB stay free" in said, said
    assert bench.launches() == [] and bench.is_as_it_was()


def test_a_limit_above_the_owners_is_told_as_the_least_of_the_session(bench):
    bench.settings(pull_keep_free_mb=2048)
    bench.disk(15359, bench.store)
    said = bench.run("--dry-run", "--steps", "sizes")[1]
    assert "15360 MiB stay free (the session's least, as pull_keep_free_mb of the live service is 2048, for the model store)" in said, said


@pytest.mark.parametrize("name, keeps, limit", DISKS)
def test_the_dry_run_tells_that_a_disk_is_too_full(bench, name, keeps, limit):
    bench.settings(pull_keep_free_mb=15360)
    full = place_of(bench, name)
    measured = bench.tmp_path if name == "folder" else full
    bench.disk(keeps, measured)
    code, said = bench.run("--dry-run", "--steps", "sizes")
    assert code == 0 and "would not start" not in said and f"{keeps} MiB free on the disk of {full}" in said, said
    bench.disk(keeps - 1, measured)
    code, said = bench.run("--dry-run", "--steps", "sizes")
    told = f"the session would not start a step now: the disk of {full} has {keeps - 1} MiB free and {keeps} MiB stay free ({limit})"
    assert code == 0 and told in said and not bench.folder.exists(), said


def test_the_dry_run_of_a_finished_session_says_nothing_about_a_full_disk(bench):
    assert bench.run("--steps", "sizes")[0] == 0
    bench.disk(100, SYSTEM)
    said = bench.run("--dry-run", "--steps", "sizes")[1]
    assert f"sizes:{SMALL}: done before" in said and "would not start" not in said


@pytest.mark.parametrize("name, keeps", [(name, keeps) for name, keeps, _ in DISKS])
def test_a_step_ends_when_the_disk_fills_up(bench, name, keeps):
    bench.runtime(waits=100)
    filling = place_of(bench, name)
    bench.disk(keeps, filling)
    process = bench.start("--steps", "sizes")
    bench.wait_for_launch()
    bench.disk(keeps - 1, filling)
    code, said = bench.finish(process, 60)
    assert code == 3 and f"{keeps - 1} MiB free" in said and "(during a step)" in said, said
    assert bench.is_as_it_was()


@pytest.mark.parametrize("ignores_stop", [False, True])
@pytest.mark.parametrize("killed", ["engine", "bench", "session"])
def test_nothing_is_left_when_a_process_is_killed(bench, killed, ignores_stop):
    bench.runtime(waits=100, ignores_stop=ignores_stop)
    process = bench.start("--steps", "sizes")
    runtime = bench.wait_for_launch()["pid"]
    time.sleep(1)
    engine = int(Path(f"/proc/{runtime}/stat").read_text().rpartition(")")[2].split()[1])
    children = {int(pid): Path(f"/proc/{pid}/cmdline").read_text()
                for pid in Path(f"/proc/{process.pid}/task/{process.pid}/children").read_text().split()}
    measuring = next(pid for pid, command in children.items() if "bench.py" in command)
    os.kill({"engine": engine, "bench": measuring, "session": process.pid}[killed], signal.SIGKILL)
    code, said = bench.finish(process)
    if killed == "session":
        ends = time.monotonic() + 20
        while bench.own_processes() and time.monotonic() < ends:
            time.sleep(0.1)
        assert bench.own_processes() == []
        return
    assert code == 1 and bench.records()[f"sizes:{SMALL}"]["status"] == "failed", said
    assert bench.records()[f"sizes:{SMALL}"]["runs"][-1]["card"]["released"] and bench.is_as_it_was()


def test_the_guard_keeps_the_slice_waiting_until_it_has_ended_everything(monkeypatch):
    waiting, held = os.pipe()
    monkeypatch.setenv("SLICE_COMMAND_FD", str(held))
    os.set_blocking(waiting, False)
    guard = session.Guard("no such token")
    os.close(held)
    with pytest.raises(BlockingIOError):
        os.read(waiting, 1)
    guard.dismiss()
    assert os.read(waiting, 1) == b""
    os.close(waiting)


@pytest.mark.parametrize("value", ["", "no number", "999"])
def test_a_guard_without_a_slice_starts_as_before(monkeypatch, value):
    monkeypatch.setenv("SLICE_COMMAND_FD", value)
    guard = session.Guard("no such token")
    guard.dismiss()
    assert guard.process.returncode == 0


def test_nothing_the_session_starts_leaves_a_core_dump(bench):
    bench.runtime(waits=100)
    most = resource.getrlimit(resource.RLIMIT_CORE)[1]
    assert most != 0, "this machine allows no core dump at all, so the test would show nothing"
    bench.at_start_of_python(f"import resource\nif 'session.py' in ' '.join(__import__('sys').orig_argv):\n"
                             f"    resource.setrlimit(resource.RLIMIT_CORE, ({most}, {most}))\n")
    limits_of_runtimes, runtime = bench.tmp_path / "limits", bench.tmp_path / RELEASE / "arty-runtime-server"
    runtime.write_text(runtime.read_text().replace("exec ", f'echo "$1 $(ulimit -c) $(ulimit -Hc)" >> {limits_of_runtimes}\nexec '))
    process = bench.start("--steps", "guess")
    bench.wait_for_launch()
    children = [int(folder.name) for folder in Path("/proc").glob("[0-9]*") if is_a_child_of(process.pid, folder)]
    limits = {Path(f"/proc/{pid}/cmdline").read_text(): resource.prlimit(pid, resource.RLIMIT_CORE) for pid in children}
    process.send_signal(signal.SIGINT)
    bench.finish(process)
    for program in ("session_guard.py", "arty_engine\0--config", "guess-test"):
        assert [limit for command, limit in limits.items() if program in command] == [(0, 0)], program
    asked = [line.split() for line in limits_of_runtimes.read_text().splitlines()]
    assert asked[0] == ["--help", "0", "0"] and len(asked) > 1 and all(limit == ["0", "0"] for _, *limit in asked)


def test_a_killed_runtime_is_loaded_again_by_the_engine_and_nothing_is_left(bench):
    bench.runtime(waits=100)
    process = bench.start("--steps", "sizes")
    first = bench.wait_for_launch()["pid"]
    time.sleep(1)
    bench.runtime()
    os.kill(first, signal.SIGKILL)
    code, said = bench.finish(process)
    assert code == 0 and len({launch["pid"] for launch in bench.launches()}) > 1, said
    assert bench.records()[f"sizes:{SMALL}"]["runs"][-1]["card"]["released"] and bench.is_as_it_was()


def test_a_child_that_ignores_the_stop_is_gone_after_ctrl_c(bench):
    bench.runtime(waits=100, ignores_stop=True)
    process = bench.start("--steps", "sizes")
    bench.wait_for_launch()
    process.send_signal(signal.SIGINT)
    time.sleep(1)
    process.send_signal(signal.SIGINT)
    code, said = bench.finish(process)
    assert code == 3 and "stopped by hand" in said and bench.is_as_it_was()


def test_a_broken_answer_fails_its_step_and_the_next_one_runs(bench):
    bench.runtime(broken=True)
    code, said = bench.run("--steps", "guess,sizes")
    assert code == 1 and {record["status"] for record in bench.records().values()} == {"failed"}, said
    assert "Traceback" not in said and bench.is_as_it_was()


def test_a_failed_step_says_why_and_is_tried_again_twice_at_most(bench):
    bench.runtime(refuses=True)
    for start in range(3):
        code, said = bench.run("--steps", "context")
        found = bench.records()[f"context:{SMALL}"]
        assert code == 1 and found["status"] == "failed" and "500" in found["why"] and found["failures"] == start + 1, said
    launched = len(bench.launches())
    code, said = bench.run("--steps", "context")
    assert code == 1 and "failed 3 times and is not tried again" in said and len(bench.launches()) == launched
    bench.runtime()
    code, said = bench.run("--steps", "context", "--context-seconds", "900")
    assert code == 0 and "failures" not in bench.records()[f"context:{SMALL}"], said


def test_a_stop_does_not_forget_or_count_as_a_failure(bench):
    bench.runtime(refuses=True)
    bench.run("--steps", "context")
    bench.runtime(waits=100)
    process = bench.start("--steps", "context")
    bench.wait_for_launch(len(bench.launches()) + 1)
    process.send_signal(signal.SIGINT)
    assert bench.finish(process)[0] == 3
    found = bench.records()[f"context:{SMALL}"]
    assert found["status"] == "stopped" and found["failures"] == 1


def test_a_step_that_takes_too_long_fails(bench):
    bench.runtime(waits=100)
    code, said = bench.run("--steps", "sizes", "--most-step-seconds", "2")
    assert code == 1 and "it was not done in 2 s" in said and bench.is_as_it_was()


def test_a_folder_that_holds_other_things_keeps_them(bench):
    kept = bench.folder / "state" / "tuning.json"
    kept.parent.mkdir(parents=True)
    kept.write_text("of the live service")
    assert bench.run("--steps", "sizes")[0] == 0 and kept.read_text() == "of the live service"


@pytest.mark.parametrize("place", ["live-models", "live-state", "live-state/inside"])
def test_a_folder_inside_the_live_service_s_own_is_refused(bench, place):
    bench.folder = bench.tmp_path / place
    code, said = bench.run("--steps", "sizes")
    assert code == 2 and "belongs to the live service" in said and bench.launches() == []
    assert not (bench.folder / "session.lock").exists()


@pytest.mark.parametrize("name", ["session.lock", "results.json", "results.json.partial", "table.md", "table.md.partial", "made-folders.json",
                                  "made-folders.json.partial"])
def test_a_linked_file_in_the_folder_is_refused_and_its_target_kept(bench, name):
    target = bench.tmp_path / "precious"
    target.write_text("{}")
    bench.folder.mkdir()
    (bench.folder / name).symlink_to(target)
    code, said = bench.run("--steps", "sizes")
    assert code == 2 and f"{bench.folder / name} is a link" in said, said
    assert target.read_text() == "{}" and bench.launches() == []


def test_a_hard_link_planted_as_a_partial_file_is_replaced_and_its_target_kept(bench):
    target = bench.tmp_path / "precious"
    target.write_text("kept")
    bench.folder.mkdir()
    for name in ("results.json", "table.md", "made-folders.json"):
        os.link(target, bench.folder / f"{name}.partial")
    assert bench.run("--steps", "sizes")[0] == 0 and target.read_text() == "kept"
    assert not list(bench.folder.glob("*.partial")) and target.stat().st_nlink == 1


@pytest.mark.parametrize("step, most_bytes, file", [("experts", 0, "results.json"), ("sizes", 0, "results.json"), ("sizes", 2500, "results.json")])
def test_a_disk_without_room_is_told_in_a_sentence(bench, step, most_bytes, file):
    bench.at_start_of_python(f"import resource\nresource.setrlimit(resource.RLIMIT_FSIZE, ({most_bytes}, {most_bytes}))\n")
    code, said = bench.run("--steps", step)
    assert code == 3 and "Traceback" not in said, said
    assert f"stopped: {bench.folder / file} cannot be written or read (File too large). The same command goes on from here" in said, said
    assert bench.is_as_it_was()


@pytest.mark.parametrize("inside", ["", "session"])
@pytest.mark.parametrize("options", [(), ("--dry-run",)], ids=["start", "dry run"])
def test_a_folder_behind_a_broken_link_is_told_in_a_sentence(bench, options, inside):
    link, gone = bench.tmp_path / "link", bench.tmp_path / "gone"
    link.symlink_to(gone)
    bench.folder = link / inside
    code, said = bench.run("--steps", "sizes", *options)
    assert (code, said) == (2, f"not started: {link} is a link to {gone}, which is not there; make that folder or name another --folder\n")
    assert not gone.exists() and bench.launches() == []


def test_a_folder_that_cannot_be_made_is_told_in_a_sentence(bench):
    bench.folder = Path("/proc/no-such-folder")
    code, said = bench.run("--steps", "sizes")
    assert code == 2 and f"not started: {bench.folder} cannot be written or read (No such file or directory)" in said and "Traceback" not in said, said


def test_card_memory_that_stays_taken_is_told_also_when_nothing_can_be_written(bench, monkeypatch, capsys):
    for name, value in bench.environment.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(session.signal, "signal", lambda number, handler: None)
    monkeypatch.setattr(session, "card_not_released", lambda backend, before: "4000 MiB are in use")
    bench.folder.mkdir()
    (bench.folder / "results.json").mkdir()
    limits = session.Limits("cuda", "http://127.0.0.1:9", 80, 1000)
    step = session.Step("sizes:x", "sizes", "x", command=lambda url, output: ["false"], config={"no such setting": 1})
    assert session.Session(bench.folder, [step], {}, limits, 60).run() == session.CARD_NOT_FREE
    assert "4000 MiB are in use" in capsys.readouterr().err


def test_a_hard_link_as_the_lock_keeps_its_contents(bench):
    target = bench.tmp_path / "precious"
    target.write_text("kept")
    bench.folder.mkdir()
    os.link(target, bench.folder / "session.lock")
    assert bench.run("--steps", "sizes")[0] == 0 and target.read_text() == "kept"


def test_a_linked_logs_folder_is_refused_and_nothing_is_written_outside(bench):
    outside = bench.tmp_path / "outside"
    outside.mkdir()
    bench.folder.mkdir()
    (bench.folder / "logs").symlink_to(outside)
    code, said = bench.run("--steps", "sizes")
    assert code == 2 and "logs is a link" in said and list(outside.iterdir()) == []


@pytest.mark.parametrize("make_link", [os.symlink, os.link])
def test_a_log_that_is_a_link_is_replaced_and_its_target_kept(bench, make_link):
    (bench.folder / "logs").mkdir(parents=True)
    target = bench.tmp_path / "precious"
    target.write_text("kept")
    names = [f"sizes_{SMALL.replace(':', '_')}{ending}" for ending in ("", ".1", ".engine", ".1.engine")]
    for name in names:
        make_link(target, bench.folder / "logs" / f"{name}.log")
    assert bench.run("--steps", "sizes")[0] == 0 and target.read_text() == "kept"


def test_only_folders_the_session_wrote_down_are_removed(bench):
    foreign, own, swapped = (bench.folder / f"session-state-{name}" for name in ("foreign", "own", "swapped"))
    for folder in (foreign, own, swapped):
        folder.mkdir(parents=True)
        (folder / "file").write_text("x")
    outside = bench.tmp_path / "session-state-outside"
    outside.mkdir()
    marks = {folder.name: [folder.stat().st_dev, folder.stat().st_ino] for folder in (own, swapped)}
    marks[f"../{outside.name}"] = [outside.stat().st_dev, outside.stat().st_ino]
    swapped.rename(bench.folder / "moved")
    swapped.mkdir()
    (bench.folder / "made-folders.json").write_text(json.dumps(marks))
    assert bench.run("--steps", "sizes")[0] == 0
    assert foreign.exists() and swapped.exists() and outside.exists() and not own.exists()
    assert json.loads((bench.folder / "made-folders.json").read_text()) == {}


def test_the_folder_a_killed_session_left_is_removed_by_the_next_one(bench):
    bench.runtime(waits=100)
    process = bench.start("--steps", "sizes")
    bench.wait_for_launch()
    process.kill()
    bench.finish(process)
    left = list(bench.folder.glob("session-state-*"))
    assert len(left) == 1
    bench.runtime()
    assert bench.run("--steps", "sizes")[0] == 0 and bench.is_as_it_was()


def test_results_that_cannot_be_read_are_not_overwritten(bench):
    bench.folder.mkdir()
    (bench.folder / "results.json").write_text("{")
    code, said = bench.run()
    assert code == 2 and "move it away" in said and (bench.folder / "results.json").read_text() == "{"
