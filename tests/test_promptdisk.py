import json
import os
import threading
import time
from collections import namedtuple
from dataclasses import replace

import pytest

from arty_engine import promptdisk
from arty_engine.config import Config
from arty_engine.gpu import GpuMemory
from arty_engine.promptdisk import CHATS_NEEDED, FILE_PREFIX, MOST_FILES, Chat, chat_in, fixed_text
from arty_engine.runner import FOREVER, RunnerPool, launch_fingerprint
from arty_engine.server import Engine
from arty_engine.store import ModelStore
from fake_slots import Held, SlotRuntime
from fake_store import build_store

MODEL = "qwen3:14b"
OTHER = "untemplated:latest"
RELEASE = "runtime-b12110-linux-cuda-12.8-x64"
SETUP = "".join(f"Rule {number}: always answer in the house style.\n" for number in range(60))
QUESTIONS = ["Where did my grandmother hide the letters?", "How long do eggs boil at altitude?", "Name three rivers in Portugal please"]
FIXED = f"<system>\n{SETUP}\n<user>\n"
DiskUsage = namedtuple("DiskUsage", "total used free")

pytestmark = pytest.mark.time_limit(60)


@pytest.fixture(autouse=True)
def no_quiet_time(monkeypatch):
    monkeypatch.setattr(promptdisk, "QUIET_SECONDS", 0.0)


class Machine:
    def __init__(self, tmp_path):
        self.tmp_path = tmp_path
        self.runtime = SlotRuntime(tmp_path)
        self.started: list[Engine] = []
        build_store(tmp_path / "other")

    def start(self, release=RELEASE, **settings) -> Engine:
        for engine in self.started:
            engine.pool.shutdown()
        settings = {"main_model": MODEL, "auto_ctx": False, "vram_budget_mb": 100000, "pull_keep_free_mb": 0, **settings}
        config = Config(store=str(self.tmp_path / "own"), model_roots=[str(self.tmp_path / "other")],
                        state_dir=str(self.tmp_path / "state"), runner_binary=str(self.tmp_path / release / "arty-runtime-server"),
                        **settings)
        store = ModelStore(config.roots)
        pool = RunnerPool(config, store, launcher=self.runtime.launch, memory=lambda: GpuMemory(total_mb=12288, used_mb=0),
                          ram=lambda: 64000)
        engine = Engine(config, pool=pool, store=store)
        self.started.append(engine)
        return engine

    def folder(self):
        return self.runtime.folder

    def files(self) -> list[str]:
        return sorted(path.name for path in self.folder().glob("*")) if self.folder().is_dir() else []

    def state_file(self):
        return next(self.folder().glob("*.state"))


@pytest.fixture
def machine(tmp_path):
    made = Machine(tmp_path)
    yield made
    for engine in made.started:
        engine.pool.shutdown()


def chat_body(question: str, setup: str = SETUP, earlier=()) -> dict:
    return {"messages": [{"role": "system", "content": setup}, *earlier, {"role": "user", "content": question}]}


def ask(engine: Engine, question: str, setup: str = SETUP, name: str = MODEL, ctx=None) -> dict:
    runner, _ = engine.pool.acquire(engine.store.get(name), ctx)
    try:
        body = chat_body(question, setup)
        reply = promptdisk.PromptWork(runner).post("/v1/chat/completions", body)
        engine.pool.prompts.note_chat(runner, body, reply["timings"])
        return reply["timings"]
    finally:
        engine.pool.release(runner, FOREVER)


def ask_all(engine: Engine, **options) -> None:
    for question in QUESTIONS:
        ask(engine, question, **options)


def saved_by(machine: Machine, **settings) -> Engine:
    engine = machine.start(**settings)
    ask_all(engine)
    engine.pool.prompts.tick()
    assert len(machine.files()) == 2, engine.pool.prompts.describe()
    return engine


def looked_at(*bodies: dict) -> list[Chat]:
    chats = [chat_in(body) for body in bodies]
    for chat in chats:
        chat.head = SlotRuntime.rendered({**chat.setup, "messages": [*chat.setup["messages"]]})
    return chats


def test_two_chats_are_too_few_and_three_give_the_shared_setup():
    chats = looked_at(*(chat_body(question) for question in QUESTIONS))
    assert CHATS_NEEDED == 3 and fixed_text(chats[:2]) == ""
    assert SETUP in fixed_text(chats) and not any(question in fixed_text(chats) for question in QUESTIONS)


def test_what_differs_between_chats_is_cut_at_the_line_before_it():
    names = ("Alice", "Alan", "Albert")
    text = fixed_text(looked_at(*(chat_body(question, f"{SETUP}The user is called {name}\n")
                                  for name, question in zip(names, QUESTIONS))))
    assert text == f"<system>\n{SETUP}"


def test_a_setup_that_quotes_a_chat_gives_nothing():
    setup = f"{SETUP}Earlier: {QUESTIONS[0]}\n"
    assert fixed_text(looked_at(*(chat_body(question, setup) for question in QUESTIONS))) == ""


def test_a_short_shared_setup_gives_nothing():
    assert fixed_text(looked_at(*(chat_body(question, "Be brief.") for question in QUESTIONS))) == ""


@pytest.mark.parametrize("body", [{"messages": [{"role": "user", "content": SETUP}]}, {"messages": []}, {},
                                  {"messages": [{"role": "system", "content": SETUP}, {"role": "user", "content": "hi"}]}])
def test_a_chat_that_cannot_be_told_apart_or_has_no_setup_is_not_compared(body):
    assert chat_in(body) is None


def test_the_fixed_part_is_saved_once_and_nothing_of_a_chat_reaches_the_disk(machine):
    engine = saved_by(machine)
    kept = "".join(map(chr, json.loads(machine.state_file().read_bytes())))
    assert kept == FIXED
    everything = b"".join(path.read_bytes() for path in (machine.tmp_path / "state").rglob("*") if path.is_file())
    assert not any(question.encode() in everything for question in QUESTIONS)
    ask(engine, "One more question about the weather")
    engine.pool.prompts.tick()
    assert machine.runtime.calls.count("save") == 1


def test_the_reading_that_is_timed_reuses_nothing(machine):
    asked = []
    machine.runtime.overrides["read"] = lambda body: asked.append(body) or machine.runtime.read(body)
    saved_by(machine)
    assert [(body["cache_prompt"], body["n_predict"], body["id_slot"]) for body in asked] == [(False, 0, 0)]


def test_only_the_engine_s_account_can_read_the_files(machine):
    saved_by(machine)
    assert machine.folder().stat().st_mode & 0o777 == 0o700
    assert {path.stat().st_mode & 0o777 for path in machine.folder().iterdir()} == {0o600}


def test_turns_of_one_chat_never_count_as_several_chats(machine):
    engine = machine.start()
    runner, _ = engine.pool.acquire(engine.store.get(MODEL), None)
    turns = [{"role": "user", "content": f"Question number {number} of this chat"} for number in range(8)]
    for first, last in ((0, 2), (2, 4), (4, 6), (0, 1), (2, 3), (5, 7)):
        engine.pool.prompts.note_chat(runner, {"messages": [{"role": "system", "content": SETUP}, *turns[first:last + 1]]}, {})
    engine.pool.release(runner, FOREVER)
    engine.pool.prompts.tick()
    assert machine.files() == [] and "read" not in machine.runtime.calls


def test_it_is_restored_after_a_restart_before_the_first_request(machine):
    saved_by(machine)
    machine.runtime.calls.clear()
    engine = machine.start()
    timings = ask(engine, "A new question after the restart")
    assert machine.runtime.calls == ["launch", "restore", "chat"] and timings["cache_n"] >= len(SETUP)
    entry = engine.pool.prompts.describe()["saved"][0]
    assert entry["reused_tokens"] == timings["cache_n"] and entry["restored_at"]
    assert entry["gained_seconds"] == round(entry["read_seconds"] - entry["restore_seconds"], 3)


def test_the_warm_load_of_the_main_model_restores_it_too(machine):
    saved_by(machine)
    machine.runtime.calls.clear()
    machine.start().warm.tick()
    assert machine.runtime.calls == ["launch", "restore"]


def test_no_gain_is_shown_when_the_first_chat_did_not_use_it(machine):
    saved_by(machine)
    engine = machine.start()
    ask(engine, "A question with another setup", setup="Something else entirely")
    entry = engine.pool.prompts.describe()["saved"][0]
    assert entry["restore_seconds"] is not None and entry["gained_seconds"] is None


@pytest.mark.parametrize("changed", [
    {"default_ctx": 8192}, {"kv_cache_type": "f16"}, {"flash_attn": "off"}, {"ubatch": 256},
    {"release": "runtime-b12232-ptq-linux-cuda-12.8-x64"}, {"model_settings": {MODEL: {"threads": 3}}},
    {"model_settings": {MODEL: {"gpu_layers": 7}}}, {"compact_tool_json": False}, {"extra_args": {MODEL: ["--swa-full"]}}])
def test_a_state_of_another_launch_is_ignored_and_a_new_one_written(machine, changed):
    saved_by(machine)
    machine.runtime.calls.clear()
    engine = machine.start(**changed)
    ask_all(engine)
    engine.pool.prompts.tick()
    assert "restore" not in machine.runtime.calls and machine.runtime.calls.count("save") == 1


def test_the_fingerprint_follows_the_model_file_the_template_and_the_backend(machine):
    engine = machine.start()
    plan = engine.pool.plan(engine.store.get(MODEL), None)
    first = launch_fingerprint(engine.pool.config, plan, "cuda")
    assert launch_fingerprint(engine.pool.config, plan, "vulkan") != first
    plan.template_file.write_text("another template")
    second = launch_fingerprint(engine.pool.config, plan, "cuda")
    os.utime(plan.model.model_path, ns=(0, 0))
    assert len({first, second, launch_fingerprint(engine.pool.config, plan, "cuda")}) == 3


def test_changed_setup_text_is_written_new_and_then_restored(machine):
    engine = saved_by(machine)
    changed = SETUP.replace("house", "new")
    for number in range(3):
        ask(engine, f"Question {number} under the new setup", setup=changed)
    engine.pool.prompts.tick()
    engine = machine.start()
    assert ask(engine, "And after a restart?", setup=changed)["cache_n"] >= len(changed)


def damage_a_byte(path):
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 1
    path.write_bytes(data)


def cut_short(path):
    path.write_bytes(path.read_bytes()[:-10])


def make_foreign(path):
    path.with_suffix(".json").write_text(json.dumps({"model": MODEL, "size": path.stat().st_size}))


def lose_the_record(path):
    path.with_suffix(".json").unlink()


def point_elsewhere(path):
    moved = path.rename(path.parent.parent / "elsewhere")
    path.symlink_to(moved)


@pytest.mark.parametrize("spoil", [damage_a_byte, cut_short, make_foreign, lose_the_record, point_elsewhere])
def test_a_spoiled_file_is_never_given_to_the_runtime(machine, spoil):
    saved_by(machine)
    spoil(machine.state_file())
    engine = machine.start()
    assert ask(engine, "Does it still answer?")["cache_n"] == 0
    assert "restore" not in machine.runtime.calls and machine.files() == []


def test_a_half_written_file_is_removed_at_start(machine):
    machine.folder().mkdir(parents=True)
    (machine.folder() / f"{FILE_PREFIX}abc.state.partial").write_bytes(b"half")
    (machine.folder() / "chat.bin").write_bytes(b"saved through the api")
    machine.start()
    assert machine.files() == ["chat.bin"]


def refuse(body):
    return {"error": "cannot", "status": 400}


@pytest.mark.parametrize("answer", [refuse, lambda body: {"json": {"n_restored": 3}}])
def test_a_failed_restore_falls_back_to_reading(machine, answer):
    saved_by(machine)
    machine.runtime.calls.clear()
    machine.runtime.overrides["restore"] = answer
    engine = machine.start()
    assert ask(engine, "Does it still answer?")["cache_n"] == 0
    assert machine.runtime.calls == ["launch", "restore", "erase", "chat"] and machine.files() == []
    assert "restoring failed" in engine.pool.prompts.describe()["problems"][MODEL]


def test_a_restore_that_takes_too_long_is_given_up(machine, monkeypatch):
    saved_by(machine)
    monkeypatch.setattr(promptdisk, "SHORTEST_RESTORE_LIMIT_SECONDS", 0.3)
    held = Held(machine.runtime.restore)
    machine.runtime.overrides["restore"] = held
    engine = machine.start()
    started = time.monotonic()
    ask(engine, "Does it still answer?")
    assert held.reached.is_set() and time.monotonic() - started < 10 and machine.files() == []
    held.go_on.set()


def test_a_runtime_that_dies_restoring_does_not_get_the_file_again(machine):
    saved_by(machine)
    engine = machine.start()

    def die(body):
        machine.runtime.launcher.launched[-1].returncode = 1
        return refuse(body)
    machine.runtime.overrides["restore"] = die
    engine.pool.acquire(engine.store.get(MODEL), None)
    assert machine.files() == []


def test_two_requests_at_once_load_and_restore_once(machine):
    saved_by(machine)
    machine.runtime.calls.clear()
    engine = machine.start()
    asking = [threading.Thread(target=ask, args=(engine, question)) for question in QUESTIONS[:2]]
    for thread in asking:
        thread.start()
    for thread in asking:
        thread.join()
    assert machine.runtime.calls.count("launch") == machine.runtime.calls.count("restore") == 1


def in_background(work) -> threading.Thread:
    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    return thread


def test_a_request_does_not_wait_for_the_reading_before_a_save(machine):
    engine = machine.start()
    ask_all(engine)
    held = Held(machine.runtime.read)
    machine.runtime.overrides["read"] = held
    saving = in_background(engine.pool.prompts.tick)
    assert held.reached.wait(10)
    ask(engine, "Can I get an answer now?")
    saving.join(10)
    assert not saving.is_alive() and "save" not in machine.runtime.calls and machine.files() == []
    held.go_on.set()
    del machine.runtime.overrides["read"]
    engine.pool.prompts.tick()
    assert len(machine.files()) == 2


def test_a_chat_cannot_reach_the_slot_while_it_is_written(machine):
    engine = machine.start()
    ask_all(engine)
    machine.runtime.calls.clear()
    held = Held(machine.runtime.save)
    machine.runtime.overrides["save"] = held
    saving = in_background(engine.pool.prompts.tick)
    assert held.reached.wait(10)
    asking = in_background(lambda: ask(engine, "A secret that must stay off the disk"))
    time.sleep(0.3)
    assert "chat" not in machine.runtime.calls
    held.go_on.set()
    asking.join(10)
    saving.join(10)
    kept = "".join(map(chr, json.loads(machine.state_file().read_bytes())))
    assert kept == FIXED and "chat" in machine.runtime.calls


def test_a_request_does_not_wait_for_the_check_of_the_written_file(machine, monkeypatch):
    engine = machine.start()
    ask_all(engine)
    held = Held(promptdisk.contents_sha256)
    monkeypatch.setattr(promptdisk, "contents_sha256", held)
    saving = in_background(engine.pool.prompts.tick)
    assert held.reached.wait(10)
    ask(engine, "Can I get an answer now?")
    held.go_on.set()
    saving.join(10)
    assert len(machine.files()) == 2


def test_a_state_with_more_than_the_fixed_part_is_thrown_away(machine):
    engine = machine.start()
    ask_all(engine)

    def save_a_whole_chat(body):
        machine.runtime.slot = [*machine.runtime.slot, 1, 2, 3]
        return machine.runtime.save(body)
    machine.runtime.overrides["save"] = save_a_whole_chat
    engine.pool.prompts.tick()
    assert machine.files() == [] and "nothing was saved" in engine.pool.prompts.describe()["problems"][MODEL]


def test_a_runtime_that_hangs_while_writing_is_stopped(machine, monkeypatch):
    monkeypatch.setattr(promptdisk, "SAVE_TIMEOUT_SECONDS", 0.3)
    engine = machine.start()
    ask_all(engine)
    held = Held(machine.runtime.save)
    machine.runtime.overrides["save"] = held
    engine.pool.prompts.tick()
    assert engine.pool.loaded() == [] and machine.files() == [] and engine.pool.prompts.describe()["problems"][MODEL]
    ask(engine, "Is there a fresh one?")
    held.go_on.set()


def test_an_unload_in_the_middle_leaves_nothing(machine):
    engine = machine.start()
    ask_all(engine)

    def write_and_unload(body):
        answer = machine.runtime.save(body)
        in_background(lambda: engine.pool.unload(MODEL))
        while engine.pool.loaded():
            time.sleep(0.01)
        return answer
    machine.runtime.overrides["save"] = write_and_unload
    engine.pool.prompts.tick()
    assert machine.files() == []


def test_a_full_disk_leaves_nothing_and_is_not_tried_again_at_once(machine):
    engine = machine.start()
    ask_all(engine)

    def fill_up(body):
        (machine.folder() / body["filename"]).write_bytes(b"part")
        return {"error": "no space left", "status": 500}
    machine.runtime.overrides["save"] = fill_up
    engine.pool.prompts.tick()
    engine.pool.prompts.tick()
    assert machine.files() == [] and machine.runtime.calls.count("save") == 1
    assert ask(engine, "Does it still answer?")


def test_nothing_is_read_or_written_when_too_little_disk_is_free(machine, monkeypatch):
    monkeypatch.setattr(promptdisk.shutil, "disk_usage", lambda path: DiskUsage(0, 0, 100 * promptdisk.MIB))
    engine = machine.start(pull_keep_free_mb=2048)
    ask_all(engine)
    engine.pool.prompts.tick()
    assert "read" not in machine.runtime.calls and "too full" in engine.pool.prompts.describe()["problems"][MODEL]


def test_a_state_over_the_size_limit_is_not_kept(machine):
    engine = machine.start(prompt_disk_mb=1)
    ask_all(engine)
    engine.pool.prompts.tick()
    assert machine.files() == [] and "prompt_disk_mb" in engine.pool.prompts.describe()["problems"][MODEL]


def copies(engine: Engine, count: int, size: int = 0) -> list:
    files = engine.pool.prompts.files
    first = files.records()[0]
    data = files.path(first).read_bytes()
    made = []
    for number in range(count):
        record = replace(first, text_sha256=f"{number:064x}", used_at=first.used_at + number + 1, size=size or first.size)
        partial = files.path(record, ".state.partial")
        partial.write_bytes(data)
        files.publish(record, partial)
        made.append(record)
    return made


def test_the_oldest_goes_when_there_are_too_many(machine):
    engine = saved_by(machine)
    made = copies(engine, MOST_FILES + 1)
    assert {record.key for record in engine.pool.prompts.files.records()} == {record.key for record in made[1:]}


def test_the_oldest_goes_when_they_are_too_large(machine):
    engine = saved_by(machine)
    made = copies(engine, 3, size=engine.pool.prompts.files.limit_bytes // 2)
    assert {record.key for record in engine.pool.prompts.files.records()} == {record.key for record in made[1:]}


def test_only_the_main_model_is_kept_unless_the_setting_says_otherwise(machine):
    engine = machine.start(model_settings={OTHER: {"prompt_on_disk": True}})
    assert engine.pool.keeps_prompt(MODEL) and engine.pool.keeps_prompt(OTHER) and not engine.pool.keeps_prompt("looker:9b")
    engine = machine.start(model_settings={MODEL: {"prompt_on_disk": False}})
    assert not engine.pool.keeps_prompt(MODEL) and not engine.pool.keeps_prompt(OTHER)


@pytest.mark.parametrize("off", [{"model_settings": {MODEL: {"prompt_on_disk": False}}}, {"prompt_disk_mb": 0}, {"main_model": ""}])
def test_turning_it_off_removes_the_files_and_saves_no_more(machine, off):
    saved_by(machine)
    engine = machine.start(**off)
    assert machine.files() == []
    ask_all(engine)
    engine.pool.prompts.tick()
    assert machine.files() == [] and "restore" not in machine.runtime.calls


def test_a_runtime_that_is_not_a_pinned_release_saves_nothing(machine):
    engine = machine.start(release="some-build")
    ask_all(engine)
    engine.pool.prompts.tick()
    assert machine.files() == [] and engine.pool.prompts.describe()["on_for"] == []


def test_a_replaced_model_takes_its_file_with_it(machine):
    saved_by(machine)
    manifest = next((machine.tmp_path / "other").rglob("14b*"))
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "note": "new"}))
    engine = machine.start()
    assert engine.store.get(MODEL).name == MODEL and machine.files() == []


@pytest.mark.parametrize("settings", [{"prompt_disk_mb": -1}, {"prompt_disk_mb": "2"}, {"model_settings": {MODEL: {"prompt_on_disk": "yes"}}}])
def test_a_wrong_setting_is_refused(settings):
    with pytest.raises(ValueError, match="prompt_"):
        Config(**settings)
