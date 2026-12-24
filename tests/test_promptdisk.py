import json
import os
import threading
import time
from collections import namedtuple
from dataclasses import replace

import pytest

from arty_engine import promptdisk, server, stopping
from arty_engine.config import Config
from arty_engine.gpu import GpuMemory
from arty_engine.promptdisk import FILE_PREFIX, MOST_FILES
from arty_engine.runner import FOREVER, RUNTIME_VARIABLE_PREFIX, RunnerPool, launch_fingerprint
from arty_engine.server import Engine
from arty_engine.store import ModelStore
from arty_engine.translate import RequestError
from fake_slots import Held, SlotRuntime
from fake_store import build_store

MODEL = "qwen3:14b"
OTHER = "untemplated:latest"
RELEASE = "runtime-b12110-linux-cuda-12.8-x64"
SETUP = "".join(f"Rule {number}: always answer in the house style.\n" for number in range(60))
QUESTIONS = ["Where did my grandmother hide the letters?", "How long do eggs boil at altitude?", "Name three rivers in Portugal please"]
FIXED = f"<system>\n{SETUP}"
FIRST_MESSAGE = {"messages": 1}
ON = {"prompt_on_disk": True}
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
        settings = {"main_model": MODEL, "model_settings": {MODEL: ON}, "auto_ctx": False, "vram_budget_mb": 100000, "pull_keep_free_mb": 0, **settings}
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


def ask(engine: Engine, question: str, setup: str = SETUP, name: str = MODEL, mark=FIRST_MESSAGE, **more) -> dict:
    runner, _ = engine.pool.acquire(engine.store.get(name), None)
    try:
        body = {**chat_body(question, setup), **more}
        reply = promptdisk.PromptWork(runner).post("/v1/chat/completions", body)
        engine.pool.prompts.note_setup(runner, promptdisk.marked_part({**body, "fixed_prompt": mark}), body)
        return reply["timings"]
    finally:
        engine.pool.release(runner, FOREVER)


def saved_by(machine: Machine, **settings) -> Engine:
    engine = machine.start(**settings)
    ask(engine, QUESTIONS[0])
    engine.pool.prompts.tick()
    assert len(machine.files()) == 2, engine.pool.prompts.describe()
    return engine


def kept_text(machine: Machine) -> str:
    return "".join(map(chr, json.loads(machine.state_file().read_bytes())))


def everything_sent(machine: Machine) -> str:
    return json.dumps([request["body"] for process in machine.runtime.launcher.launched for request in process.server.requests
                       if request["path"] != "/v1/chat/completions"])


QUIET_SECONDS = promptdisk.QUIET_SECONDS
PRIVATE = "Alice lives in the blue house"


@pytest.mark.parametrize("setup, mark, more", [
    (f"{SETUP}{PRIVATE}", {"characters": len(SETUP)}, {}),
    (SETUP, {"characters": len(SETUP)}, {}),
    (SETUP, FIRST_MESSAGE, {"messages": [{"role": "system", "content": SETUP}, {"role": "system", "content": PRIVATE},
                                         {"role": "user", "content": QUESTIONS[0]}]})])
def test_only_the_marked_text_is_read_and_saved(machine, setup, mark, more):
    engine = machine.start()
    ask(engine, QUESTIONS[0], setup=setup, mark=mark, **more)
    engine.pool.prompts.tick()
    assert kept_text(machine) == FIXED
    assert PRIVATE not in everything_sent(machine) and QUESTIONS[0] not in everything_sent(machine)


def test_several_marked_messages_are_saved_together(machine):
    engine = machine.start()
    messages = [{"role": "system", "content": SETUP}, {"role": "developer", "content": "Be brief."}, {"role": "user", "content": "hi"}]
    ask(engine, "", mark={"messages": 2}, messages=messages)
    engine.pool.prompts.tick()
    assert kept_text(machine) == f"{FIXED}\n<developer>\nBe brief."


def test_tools_are_never_saved(machine):
    tools = [{"type": "function", "function": {"name": "find", "description": PRIVATE}}]
    engine = machine.start()
    ask(engine, QUESTIONS[0], tools=tools)
    engine.pool.prompts.tick()
    assert machine.files() == [] and "marked text" in engine.pool.prompts.describe()["problems"][MODEL]

    def with_the_tools_last(body):
        first, *others = body["messages"]
        with_tools = {**first, "content": first["content"] + json.dumps(body.get("tools", ""))}
        return {"json": {"prompt": SlotRuntime.rendered({"messages": [with_tools, *others]})}}
    machine.runtime.overrides["render"] = with_the_tools_last
    engine = machine.start()
    ask(engine, QUESTIONS[0], tools=tools)
    engine.pool.prompts.tick()
    assert kept_text(machine) == FIXED


TOOLS_TOO = {**FIRST_MESSAGE, "tools": True}


def tool(name: str) -> dict:
    return {"type": "function", "function": {"name": name, "description": f"Use {name} in the house"}}


HOUSE_TOOLS = [tool("find"), tool("open")]


def test_tools_marked_as_fixed_are_saved_and_restored(machine):
    engine = machine.start()
    ask(engine, QUESTIONS[0], mark=TOOLS_TOO, tools=HOUSE_TOOLS)
    engine.pool.prompts.tick()
    fixed = f"{json.dumps(HOUSE_TOOLS)}\n{FIXED}"
    assert kept_text(machine) == fixed and QUESTIONS[0] not in everything_sent(machine)
    engine = machine.start()
    assert ask(engine, QUESTIONS[1], mark=TOOLS_TOO, tools=HOUSE_TOOLS)["cache_n"] >= len(fixed)
    engine.pool.prompts.tick()
    assert machine.runtime.calls.count("save") == 1


@pytest.mark.parametrize("others", [HOUSE_TOOLS[::-1], [tool("find")], [tool("find"), tool("shut")]])
def test_other_tools_or_another_order_are_read_afresh_and_saved_beside(machine, others):
    engine = machine.start()
    ask(engine, QUESTIONS[0], mark=TOOLS_TOO, tools=HOUSE_TOOLS)
    engine.pool.prompts.tick()
    engine = machine.start()
    assert ask(engine, QUESTIONS[1], mark=TOOLS_TOO, tools=others)["cache_n"] < len(json.dumps(HOUSE_TOOLS))
    engine.pool.prompts.tick()
    assert len(machine.files()) == 4


def test_marked_tools_of_another_launch_are_not_restored(machine):
    engine = machine.start()
    ask(engine, QUESTIONS[0], mark=TOOLS_TOO, tools=HOUSE_TOOLS)
    engine.pool.prompts.tick()
    engine = machine.start(kv_cache_type="f16")
    assert ask(engine, QUESTIONS[1], mark=TOOLS_TOO, tools=HOUSE_TOOLS)["cache_n"] == 0
    assert "restore" not in machine.runtime.calls


def test_marked_tools_do_not_take_the_other_fields_of_the_request_along(machine):
    def with_every_field(body):
        return {"json": {"prompt": json.dumps(body.get("response_format", "")) + SlotRuntime.rendered(body)}}
    machine.runtime.overrides["render"] = with_every_field
    engine = machine.start()
    ask(engine, QUESTIONS[0], mark=TOOLS_TOO, tools=HOUSE_TOOLS, response_format={"type": PRIVATE})
    engine.pool.prompts.tick()
    assert machine.files() == []


@pytest.mark.parametrize("tools, mark, words", [
    (None, TOOLS_TOO, "the request has none"), ([], TOOLS_TOO, "the request has none"),
    (HOUSE_TOOLS, {**FIRST_MESSAGE, "tools": 2}, "true or false"), (HOUSE_TOOLS, {"tools": True}, "must be")])
def test_a_wrong_mark_on_the_tools_is_refused(tools, mark, words):
    with pytest.raises(RequestError, match=words):
        promptdisk.marked_part({**chat_body("hi"), "tools": tools, "fixed_prompt": mark})


def test_the_cut_is_where_the_tokens_are_the_same_whatever_follows(machine):
    def in_pairs(body):
        text = body["content"]
        return {"json": {"tokens": [sum(ord(letter) << 8 * place for place, letter in enumerate(text[start:start + 2]))
                                    for start in range(0, len(text), 2)]}}
    machine.runtime.overrides["tokenize"] = in_pairs
    engine = machine.start()
    odd = SETUP if len(FIXED) % 2 else f"{SETUP}."
    ask(engine, QUESTIONS[0], setup=odd)
    engine.pool.prompts.tick()
    assert len(json.loads(machine.state_file().read_bytes())) == len(f"<system>\n{odd}") // 2


def test_a_marked_text_that_is_too_short_is_not_saved_and_the_status_says_so(machine):
    engine = machine.start()
    ask(engine, QUESTIONS[0], setup="Be brief.")
    engine.pool.prompts.tick()
    assert machine.files() == [] and "read" not in machine.runtime.calls
    assert "18 tokens" in engine.pool.prompts.describe()["problems"][MODEL]


@pytest.mark.parametrize("mark, words", [
    ({"messages": 2}, "role 'user'"), ({"messages": 3}, "role 'user'"), ({"messages": 9}, "the request has 4"),
    ({"characters": 9}, "has 8"), ({}, "must be"), ({"messages": 1, "characters": 1}, "must be"), ({"messages": 0}, "at least 1"),
    ({"messages": -1}, "at least 1"), ({"messages": True}, "at least 1"), ({"characters": "8"}, "at least 1"), ({"text": 1}, "must be"),
    (1, "must be"), (True, "must be"), ([1], "must be"), ("", "must be")])
def test_a_wrong_mark_is_refused(mark, words):
    messages = [{"role": "system", "content": "Be kind."}, *({"role": role, "content": "x"} for role in ("user", "assistant", "tool"))]
    with pytest.raises(RequestError, match=words):
        promptdisk.marked_messages({"messages": messages, "fixed_prompt": mark})


@pytest.mark.parametrize("role", ["user", "assistant", "tool", "someone", None])
@pytest.mark.parametrize("mark", [{"messages": 1}, {"characters": 1}])
def test_a_mark_on_a_message_of_a_person_is_refused(role, mark):
    with pytest.raises(RequestError, match="covers message 0 with the role"):
        promptdisk.marked_messages({"messages": [{"role": role, "content": "a secret"}], "fixed_prompt": mark})


@pytest.mark.parametrize("messages", [["text"], [{"role": "system", "content": [{"type": "text", "text": "x"}]}], "text", None])
def test_a_mark_on_something_other_than_text_is_refused(messages):
    with pytest.raises(RequestError):
        promptdisk.marked_messages({"messages": messages, "fixed_prompt": FIRST_MESSAGE})


def test_the_fixed_part_is_saved_once_and_nothing_of_a_chat_reaches_the_disk(machine):
    engine = saved_by(machine)
    assert kept_text(machine) == FIXED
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


def test_the_file_is_private_before_the_runtime_writes_into_it(machine):
    modes = []

    def look_and_save(body):
        modes.append(((machine.folder() / body["filename"]).stat().st_mode & 0o777, machine.folder().stat().st_mode & 0o777))
        return machine.runtime.save(body)
    machine.runtime.overrides["save"] = look_and_save
    saved_by(machine)
    assert modes == [(0o600, 0o700)]


def test_it_is_restored_after_a_restart_before_the_first_request(machine):
    saved_by(machine)
    machine.runtime.calls.clear()
    engine = machine.start()
    timings = ask(engine, "A new question after the restart")
    assert machine.runtime.calls == ["launch", "restore", "chat"] and timings["cache_n"] >= len(SETUP)
    entry = engine.pool.prompts.describe()["saved"][0]
    assert entry["restored_at"] and entry["restore_seconds"] is not None


def test_the_warm_load_of_the_main_model_restores_it_too(machine):
    saved_by(machine)
    machine.runtime.calls.clear()
    machine.start().warm.tick()
    assert machine.runtime.calls == ["launch", "restore"]


@pytest.mark.parametrize("changed", [
    {"default_ctx": 8192}, {"kv_cache_type": "f16"}, {"flash_attn": "off"}, {"ubatch": 256},
    {"release": "runtime-b12232-ptq-linux-cuda-12.8-x64"}, {"model_settings": {MODEL: {**ON, "threads": 3}}},
    {"model_settings": {MODEL: {**ON, "gpu_layers": 7}}}, {"compact_tool_json": False}, {"extra_args": {MODEL: ["--swa-full"]}}])
def test_a_state_of_another_launch_is_ignored_and_a_new_one_written(machine, changed):
    saved_by(machine)
    machine.runtime.calls.clear()
    engine = machine.start(**changed)
    ask(engine, QUESTIONS[0])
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


def test_the_fingerprint_follows_the_environment_the_runtime_reads(machine, monkeypatch):
    engine = machine.start()
    plan = engine.pool.plan(engine.store.get(MODEL), None)
    first = launch_fingerprint(engine.pool.config, plan, "cuda")
    monkeypatch.setenv("UNRELATED", "1")
    assert launch_fingerprint(engine.pool.config, plan, "cuda") == first
    monkeypatch.setenv(f"{RUNTIME_VARIABLE_PREFIX}N_GPU_LAYERS", "3")
    assert launch_fingerprint(engine.pool.config, plan, "cuda") != first


def test_changed_setup_text_is_written_new_and_then_restored(machine):
    engine = saved_by(machine)
    changed = SETUP.replace("house", "new")
    ask(engine, "A question under the new setup", setup=changed)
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


def restore_half(machine: Machine):
    def answer(body):
        machine.runtime.restore(body)
        machine.runtime.slot = machine.runtime.slot[:len(machine.runtime.slot) // 2]
        return refuse(body)
    return answer


def test_a_half_restored_slot_that_cannot_be_emptied_is_never_used(machine):
    saved_by(machine)
    machine.runtime.calls.clear()
    machine.runtime.overrides.update(restore=restore_half(machine), erase=refuse)
    engine = machine.start()
    assert ask(engine, "Does it still answer?")["cache_n"] == 0
    assert machine.runtime.calls == ["launch", "restore", "erase", "launch", "chat"] and machine.files() == []
    assert len(engine.pool.loaded()) == 1


def test_a_second_saved_prompt_is_not_tried_on_the_fresh_load(machine):
    engine = saved_by(machine)
    copies(engine, 2)
    machine.runtime.calls.clear()
    machine.runtime.overrides.update(restore=restore_half(machine), erase=refuse)
    engine = machine.start()
    assert ask(engine, "Does it still answer?")["cache_n"] == 0
    assert machine.runtime.calls == ["launch", "restore", "erase", "launch", "chat"]


def test_an_unload_during_a_failed_restore_still_counts_after_the_fresh_load(machine):
    saved_by(machine)
    engine = machine.start()

    def unload_and_refuse(body):
        engine.pool.unload(MODEL)
        return refuse(body)
    machine.runtime.overrides.update(restore=refuse, erase=unload_and_refuse)
    ask(engine, "Does it still answer?")
    assert engine.pool.loaded() == []


def test_a_restore_that_takes_too_long_is_given_up(machine, monkeypatch):
    saved_by(machine)
    monkeypatch.setattr(promptdisk, "SHORTEST_RESTORE_LIMIT_SECONDS", 0.3)
    held = Held(machine.runtime.restore)
    machine.runtime.overrides["restore"] = held
    engine = machine.start()
    started = time.monotonic()
    ask(engine, "Does it still answer?")
    assert held.reached.is_set() and time.monotonic() - started < 10 and machine.files() == []
    assert "erase" in machine.runtime.calls
    held.go_on.set()


def test_a_runtime_that_dies_restoring_does_not_get_the_file_again(machine):
    saved_by(machine)
    engine = machine.start()

    def die(body):
        machine.runtime.launcher.launched[-1].returncode = 1
        return refuse(body)
    machine.runtime.overrides["restore"] = die
    runner, _ = engine.pool.acquire(engine.store.get(MODEL), None)
    assert machine.files() == [] and runner.alive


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
    ask(engine, QUESTIONS[0])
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
    ask(engine, QUESTIONS[0])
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
    assert kept_text(machine) == FIXED and "chat" in machine.runtime.calls


def test_a_chat_that_came_and_went_before_the_write_stops_it(machine, monkeypatch):
    engine = machine.start()
    ask(engine, QUESTIONS[0])
    begin = engine.pool.begin_prompt_write

    def begin_after_a_chat(runner, work):
        ask(engine, PRIVATE, mark=None)
        return begin(runner, work)
    monkeypatch.setattr(engine.pool, "begin_prompt_write", begin_after_a_chat)
    engine.pool.prompts.tick()
    assert "save" not in machine.runtime.calls and machine.files() == []


def test_a_request_that_takes_the_loaded_model_waits_for_the_write_too(machine):
    engine = machine.start()
    ask(engine, QUESTIONS[0])
    held = Held(machine.runtime.save)
    machine.runtime.overrides["save"] = held
    saving = in_background(engine.pool.prompts.tick)
    assert held.reached.wait(10)
    borrowed = []
    borrowing = in_background(lambda: borrowed.append(engine.pool.borrow(MODEL)))
    time.sleep(0.3)
    assert borrowed == []
    held.go_on.set()
    borrowing.join(10)
    saving.join(10)
    assert borrowed == engine.pool.loaded() and len(machine.files()) == 2
    engine.pool.give_back(borrowed[0])


def test_nothing_is_read_or_saved_until_the_model_was_quiet_for_a_minute(machine, monkeypatch):
    monkeypatch.setattr(promptdisk, "QUIET_SECONDS", QUIET_SECONDS)
    engine = machine.start()
    ask(engine, QUESTIONS[0])
    runner = engine.pool.loaded()[0]
    runner.last_used -= 55
    engine.pool.prompts.tick()
    assert machine.runtime.calls == ["launch", "chat"]
    runner.last_used -= 10
    engine.pool.prompts.tick()
    assert len(machine.files()) == 2


def test_a_request_does_not_wait_for_the_check_of_the_written_file(machine, monkeypatch):
    engine = machine.start()
    ask(engine, QUESTIONS[0])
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
    ask(engine, QUESTIONS[0])

    def save_a_whole_chat(body):
        machine.runtime.slot = [*machine.runtime.slot, 1, 2, 3]
        return machine.runtime.save(body)
    machine.runtime.overrides["save"] = save_a_whole_chat
    engine.pool.prompts.tick()
    assert machine.files() == [] and "nothing was saved" in engine.pool.prompts.describe()["problems"][MODEL]


def save_too_slowly(machine: Machine, monkeypatch) -> Held:
    monkeypatch.setattr(promptdisk, "SAVE_TIMEOUT_SECONDS", 0.3)
    held = Held(machine.runtime.save)
    machine.runtime.overrides["save"] = held
    return held


def ask_and_tick(engine: Engine, **options) -> None:
    ask(engine, "One more question", **options)
    engine.pool.prompts.tick()


def test_a_slow_save_leaves_a_runtime_that_still_answers_alone_and_is_not_tried_again(machine, monkeypatch):
    monkeypatch.setattr(promptdisk, "RETRY_SECONDS", 0.0, raising=False)
    engine = machine.start()
    held = save_too_slowly(machine, monkeypatch)
    ask_and_tick(engine)
    ask_and_tick(engine)
    engine.pool.unload(MODEL)
    ask_and_tick(engine)
    assert machine.runtime.calls.count("launch") == 2 and machine.runtime.calls.count("save") == 1 and machine.files() == []
    problem = engine.pool.prompts.describe()["problems"][MODEL]
    assert "longer than 0.3 s" in problem and "not tried again until the marked text, the model or its settings change" in problem
    held.go_on.set()
    del machine.runtime.overrides["save"]
    ask_and_tick(engine, setup=SETUP.replace("house", "new"))
    assert machine.runtime.calls.count("save") == 2 and len(machine.files()) == 2
    assert engine.pool.prompts.describe()["problems"] == {}


def test_a_request_waits_for_a_slow_save_no_longer_than_the_limit(machine, monkeypatch):
    engine = machine.start()
    ask(engine, QUESTIONS[0])
    held = save_too_slowly(machine, monkeypatch)
    saving = in_background(engine.pool.prompts.tick)
    assert held.reached.wait(10)
    started = time.monotonic()
    ask(engine, "Can I get an answer now?")
    assert time.monotonic() - started < 5 and machine.runtime.calls.count("launch") == 1
    held.go_on.set()
    saving.join(10)


def test_a_file_the_runtime_writes_after_the_limit_is_removed(machine, monkeypatch):
    engine = machine.start()
    held = save_too_slowly(machine, monkeypatch)
    ask_and_tick(engine)
    held.go_on.set()
    while not machine.files():
        time.sleep(0.01)
    engine.pool.prompts.tick()
    assert machine.files() == []


def test_a_runtime_that_no_longer_answers_after_a_slow_save_is_stopped_and_may_be_warmed_again(machine, monkeypatch):
    engine = machine.start()
    held = save_too_slowly(machine, monkeypatch)
    ask(engine, QUESTIONS[0])
    machine.runtime.launcher.launched[-1].server.loading = True
    engine.pool.prompts.tick()
    assert engine.pool.loaded() == [] and not engine.pool.is_rested(MODEL) and machine.files() == []
    assert ask(engine, "Is there a fresh one?")
    held.go_on.set()


def test_an_unload_is_not_remembered_as_a_failed_save(machine):
    engine = machine.start()
    held = Held(machine.runtime.read)
    machine.runtime.overrides["read"] = held
    ask(engine, QUESTIONS[0])
    saving = in_background(engine.pool.prompts.tick)
    assert held.reached.wait(10)
    unloading = in_background(lambda: engine.pool.unload(MODEL))
    while engine.pool.loaded():
        time.sleep(0.01)
    held.answer = lambda body: {"error": "stopping", "status": 503}
    held.go_on.set()
    saving.join(10)
    unloading.join(10)
    del machine.runtime.overrides["read"]
    ask_and_tick(engine)
    assert len(machine.files()) == 2


def test_an_unload_in_the_middle_leaves_nothing(machine):
    engine = machine.start()
    ask(engine, QUESTIONS[0])

    def write_and_unload(body):
        answer = machine.runtime.save(body)
        in_background(lambda: engine.pool.unload(MODEL))
        while engine.pool.loaded():
            time.sleep(0.01)
        return answer
    machine.runtime.overrides["save"] = write_and_unload
    engine.pool.prompts.tick()
    assert machine.files() == []


def test_a_full_disk_leaves_nothing_and_is_not_tried_again(machine, monkeypatch):
    monkeypatch.setattr(promptdisk, "RETRY_SECONDS", 0.0, raising=False)
    engine = machine.start()
    ask(engine, QUESTIONS[0])

    def fill_up(body):
        (machine.folder() / body["filename"]).write_bytes(b"part")
        return {"error": "no space left", "status": 500}
    machine.runtime.overrides["save"] = fill_up
    engine.pool.prompts.tick()
    ask_and_tick(engine)
    assert machine.files() == [] and machine.runtime.calls.count("save") == 1
    assert ask(engine, "Does it still answer?")


def test_nothing_is_read_or_written_when_too_little_disk_is_free(machine, monkeypatch):
    monkeypatch.setattr(promptdisk.shutil, "disk_usage", lambda path: DiskUsage(0, 0, 100 * promptdisk.MIB))
    engine = machine.start(pull_keep_free_mb=2048)
    ask(engine, QUESTIONS[0])
    engine.pool.prompts.tick()
    assert "read" not in machine.runtime.calls and "too full" in engine.pool.prompts.describe()["problems"][MODEL]


def test_a_state_over_the_size_limit_is_not_kept(machine):
    engine = machine.start(prompt_disk_mb=1)
    ask(engine, QUESTIONS[0])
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


def test_it_is_off_until_the_setting_of_the_model_turns_it_on(machine):
    engine = machine.start(model_settings={OTHER: ON})
    assert engine.pool.keeps_prompt(OTHER) and not engine.pool.keeps_prompt(MODEL)
    ask(engine, QUESTIONS[0])
    engine.pool.prompts.tick()
    assert machine.files() == [] and "render" not in machine.runtime.calls and engine.pool.prompts.describe()["on_for"] == []


@pytest.mark.parametrize("off", [{"model_settings": {MODEL: {"prompt_on_disk": False}}}, {"prompt_disk_mb": 0}, {"model_settings": {}}])
def test_turning_it_off_removes_the_files_and_saves_no_more(machine, off):
    saved_by(machine)
    engine = machine.start(**off)
    assert machine.files() == []
    ask(engine, QUESTIONS[0])
    engine.pool.prompts.tick()
    assert machine.files() == [] and "restore" not in machine.runtime.calls


def follow(engine: Engine, path, text: str) -> None:
    path.write_text(text)
    engine.pool.prompts.settings_file = str(path)
    engine.pool.prompts.follow_settings()


def settings_text(**settings) -> str:
    return json.dumps({"model_settings": {MODEL: ON}, **settings})


SWITCHED_OFF = [{"model_settings": {MODEL: {"prompt_on_disk": False}}}, {"model_settings": {}}, {"prompt_disk_mb": 0}]


@pytest.mark.parametrize("off", SWITCHED_OFF)
def test_switching_it_off_in_the_settings_file_removes_the_files_without_a_restart(machine, tmp_path, off):
    engine = saved_by(machine)
    follow(engine, tmp_path / "engine.json", settings_text())
    assert len(machine.files()) == 2 and engine.pool.prompts.describe()["on_for"] == [MODEL]
    follow(engine, tmp_path / "engine.json", settings_text(**off))
    assert machine.files() == [] and engine.pool.prompts.describe()["on_for"] == [] and engine.pool.loaded()
    ask(engine, QUESTIONS[0])
    engine.pool.prompts.tick()
    assert machine.files() == [] and machine.runtime.calls.count("save") == 1


def test_a_settings_file_that_cannot_be_read_changes_nothing(machine, tmp_path):
    engine = saved_by(machine)
    follow(engine, tmp_path / "engine.json", "{")
    assert len(machine.files()) == 2
    (tmp_path / "engine.json").unlink()
    engine.pool.prompts.follow_settings()
    assert len(machine.files()) == 2


@pytest.mark.parametrize("step", ["read", "save"])
def test_switching_it_off_while_it_is_being_saved_leaves_nothing(machine, tmp_path, step):
    engine = machine.start()
    held = Held(getattr(machine.runtime, step))
    machine.runtime.overrides[step] = held
    ask(engine, QUESTIONS[0])
    saving = in_background(engine.pool.prompts.tick)
    assert held.reached.wait(10)
    follow(engine, tmp_path / "engine.json", settings_text(**SWITCHED_OFF[0]))
    held.go_on.set()
    saving.join(10)
    assert machine.files() == [] and machine.runtime.calls.count("save") == (step == "save")


def test_the_settings_file_is_looked_at_while_the_engine_runs(machine, tmp_path, monkeypatch):
    monkeypatch.setattr(promptdisk, "SETTINGS_SECONDS", 0.01)
    engine = saved_by(machine)
    path = tmp_path / "engine.json"
    path.write_text(settings_text(**SWITCHED_OFF[0]))
    monkeypatch.setattr(server, "Engine", lambda config, backend: engine)

    class ServesUntilTheFilesAreGone:
        def __init__(self, *arguments):
            pass

        def serve_forever(self):
            deadline = time.monotonic() + 10
            while machine.files() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert machine.files() == []
    monkeypatch.setattr(server, "EngineServer", ServesUntilTheFilesAreGone)
    monkeypatch.setattr(server, "make_handler", lambda engine: None)
    monkeypatch.setattr(stopping.signal, "signal", lambda *arguments: None)
    server.main(["--config", str(path)])


def test_a_runtime_that_is_not_a_pinned_release_saves_nothing(machine):
    engine = machine.start(release="some-build")
    ask(engine, QUESTIONS[0])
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
