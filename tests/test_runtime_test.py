import json
import logging
import os
import threading
import time
from dataclasses import replace
from random import Random

import pytest

from arty_engine import extrascommand, guessahead, guesstest, runner, runtimetest
from arty_engine.config import Config
from arty_engine.extrainstall import folder_of
from arty_engine.extras import CHOICES_FILE, ExtraError
from arty_engine.gpu import GpuMemory
from arty_engine.knownanswers import FEWEST_RIGHT, JSON_OBJECT, MOST_LOST, TEXT, TOOL_CALL, WEATHER, Question, drawn_questions
from arty_engine.remote import RemoteModel
from arty_engine.runner import FOREVER, LoadError, LoadTestRefused, RunnerPool
from arty_engine.store import ModelStore
from arty_engine.tuning import TunedChoice
from engine_harness import RunningEngine, error_of, http_json
from extra_helpers import SERVER
from fake_runner import FakeProcess
from fake_store import build_store
from test_extras import (MODEL, change, config_file, extras_on, folders_need_no_sync, is_extra_launch, new_files_are_closed_to_others,
                         settings, went_back)
from test_guessahead import fake_runtimes_that_stop_at_once, fake_the_machine, runtime_binary

__all__ = ["fake_runtimes_that_stop_at_once", "folders_need_no_sync", "new_files_are_closed_to_others"]

pytestmark = [pytest.mark.usefixtures("fake_runtimes_that_stop_at_once"), pytest.mark.time_limit(90)]

RUNTIME = "extra-1"
NORMAL, EXTRA = "normal", "extra"
WORDS = 50
QUESTIONS = drawn_questions(Random(38))
BY_PROMPT = {question.prompt: question for question in QUESTIONS}
SUMS = [question.prompt for question in QUESTIONS if question.kind == TEXT]
JSON_PROMPT, TOOL_PROMPT = (next(question.prompt for question in QUESTIONS if question.kind == kind) for kind in (JSON_OBJECT, TOOL_CALL))


def called(arguments: str, name: str = WEATHER) -> dict:
    return {"content": None, "tool_calls": [{"type": "function", "function": {"name": name, "arguments": arguments}}]}


def right_answer(question: Question) -> dict:
    if question.kind == TOOL_CALL:
        return called(json.dumps({"city": question.answers[0]}))
    return {"content": json.dumps(dict(zip(("city", "days"), question.answers))) if question.kind == JSON_OBJECT else question.answers[0]}


def instead(kind: str, prompts, message: dict) -> dict:
    return {(kind, prompt): message for prompt in prompts}


class Clock:
    def __init__(self):
        self.now = 1000.0
        self.lock = threading.Lock()

    def monotonic(self) -> float:
        return self.now

    def pass_by(self, seconds: float) -> None:
        with self.lock:
            self.now += seconds


class TwoRuntimes:
    def __init__(self, clock, extra=2.0, normal=1.0, text=lambda kind, prompt: "same answer", failing=(), written=None, answers=None):
        self.clock, self.seconds, self.text, self.failing = clock, {NORMAL: 1 / normal, EXTRA: 1 / extra}, text, failing
        self.answers = answers or {}
        self.written = written or {NORMAL: WORDS, EXTRA: WORDS}
        self.launched, self.kinds, self.before_an_answer = [], [], lambda kind: None

    def __call__(self, arguments, **kwargs):
        kind = EXTRA if is_extra_launch(arguments) else NORMAL
        self.kinds.append(kind)
        if kind in self.failing:
            return FakeProcess(arguments, {}, fail=True)
        process = FakeProcess(arguments, {"/v1/chat/completions": lambda body: self.answer(kind, body)})
        self.launched.append(process)
        return process

    def answer(self, kind, body):
        self.before_an_answer(kind)
        seconds = self.seconds[kind]
        self.clock.pass_by(seconds() if callable(seconds) else seconds)
        prompt = body["messages"][0]["content"]
        message = self.answers.get((kind, prompt)) or (right_answer(BY_PROMPT[prompt]) if prompt in BY_PROMPT else {"content": self.text(kind, prompt)})
        return {"json": {"choices": [{"finish_reason": "stop", "message": message}], "usage": {"completion_tokens": self.written[kind]}}}


@pytest.fixture
def clock(monkeypatch):
    found = Clock()
    monkeypatch.setattr(runtimetest, "drawn_questions", lambda: QUESTIONS)
    monkeypatch.setattr(runtimetest, "time", type("Time", (), {"monotonic": staticmethod(found.monotonic), "time": staticmethod(time.time)}))
    return found


def pool_with(tmp_path, launcher, **changes):
    if not (tmp_path / "other").exists():
        build_store(tmp_path / "other")
    config = Config(**{"store": str(tmp_path / "own"), "model_roots": [str(tmp_path / "other")], "load_overhead_mb": 100, "auto_ctx": False,
                       **settings(tmp_path), "runner_binary": str(runtime_binary(tmp_path)), **changes})
    pool = RunnerPool(config, ModelStore(config.roots), launcher=launcher, memory=lambda: GpuMemory(total_mb=12288, used_mb=0))
    fake_the_machine(pool)
    pool.guesses.read_driver = lambda backend: "590.10"
    pool.extras = extras_on(tmp_path)
    if not pool.extras.is_installed(pool.extras.catalogue[RUNTIME]):
        pool.extras.install(RUNTIME, True)
    return pool


def compare(pool):
    return runtimetest.measure(pool, pool.store.get(MODEL), RUNTIME)


def load(pool, ctx=None) -> str:
    loaded, _ = pool.acquire(pool.store.get(MODEL), ctx)
    pool.release(loaded, FOREVER)
    pool.unload(MODEL)
    return loaded.plan.runtime_name


def choose_by_file(pool, tmp_path, choice: dict) -> None:
    (tmp_path / "state").mkdir(exist_ok=True)
    (tmp_path / "state" / CHOICES_FILE).write_text(json.dumps({"models": {MODEL: choice}}))
    pool.extras = extras_on(tmp_path)


def shown(pool) -> dict:
    return pool.extras.listing()["runtimes"][0]


def test_a_pick_alone_does_not_move_the_model(tmp_path, clock):
    pool = pool_with(tmp_path, TwoRuntimes(clock))
    assert "not measured" in pool.extras.use(RUNTIME, pool.store.get(MODEL))["note"]
    assert load(pool) == "default" and shown(pool)["not_measured"] == [MODEL] and shown(pool)["models"] == [] and went_back(pool) == {}


def test_a_runtime_that_is_clearly_faster_is_used_from_then_on(tmp_path, clock):
    launcher = TwoRuntimes(clock)
    pool = pool_with(tmp_path, launcher)
    result = compare(pool)
    assert launcher.kinds == [NORMAL, EXTRA] * guesstest.ALL_RUNS and result["recorded"] and result["helps"]
    assert result["kinds"]["free chat"]["gain"] == pytest.approx(1.0) and load(pool) == RUNTIME
    assert shown(pool)["models"] == [MODEL] and shown(pool)["measured"] == {MODEL: result["why"]}
    assert load(pool_with(tmp_path, TwoRuntimes(clock))) == RUNTIME


def test_both_runtimes_get_the_same_context_and_questions(tmp_path, clock):
    launcher = TwoRuntimes(clock)
    pool = pool_with(tmp_path, launcher, model_settings={MODEL: {"ctx": 5000}})
    assert compare(pool)["context_length"] == 5000
    normal, extra = launcher.launched[:2]
    asked = [[request["body"] for request in process.server.requests if request["body"].get("max_tokens") == guesstest.ANSWER_TOKENS]
             for process in (normal, extra)]
    assert normal.arguments[normal.arguments.index("-c") + 1] == "5000" and asked[0] and sorted(map(json.dumps, asked[0])) == sorted(map(json.dumps, asked[1]))
    assert {body["temperature"] for body in asked[0]} == {0}


def test_every_comparison_draws_its_own_questions_and_asks_both_runtimes_the_same(tmp_path, clock, monkeypatch):
    monkeypatch.setattr(runtimetest, "drawn_questions", drawn_questions)
    launcher, runs = TwoRuntimes(clock), []
    pool = pool_with(tmp_path, launcher)
    for _ in range(2):
        launcher.launched.clear()
        compare(pool)
        chats = [[request["body"]["messages"][0]["content"] for request in process.server.requests][-40:] for process in launcher.launched[:2]]
        assert chats[0] == chats[1] and len(set(chats[0])) == 40
        runs.append(chats[0])
    assert runs[0] != runs[1] and set(runs[0]) != set(runs[1])


@pytest.mark.parametrize("changes, why", [
    ({"extra": 1.0}, "it needs +10%"), ({"extra": 1.05}, "it needs +10%"),
    ({"text": lambda kind, prompt: "same" if kind == EXTRA else "same answer, with more text"}, "it needs +10%"),
    ({"text": lambda kind, prompt: "" if kind == EXTRA else "same answer"}, "it gave an empty answer to a timed question"),
    ({"text": lambda kind, prompt: "\x00\ufffd\ufffd!" if kind == EXTRA else "same answer"}, "it gave broken characters to a timed question"),
    ({"text": lambda kind, prompt: "and on " * 20 if kind == EXTRA else "same answer"}, "it gave text that repeats itself to a timed"),
    ({"answers": instead(EXTRA, SUMS[:MOST_LOST + 1], {"content": "no idea"})}, "it missed 3 answers the normal runtime got right"),
    ({"answers": instead(EXTRA, SUMS[:1], {"content": ""})}, "it gave an empty answer to: " + SUMS[0]),
    ({"answers": instead(EXTRA, SUMS[:1], {"content": "12 \ufffd\ufffd"})}, "it gave broken characters to: " + SUMS[0]),
    ({"answers": instead(EXTRA, SUMS[:1], {"content": "12 " * 30})}, "it gave text that repeats itself to: " + SUMS[0]),
    ({"answers": instead(EXTRA, SUMS[:1], {"content": ["12"]})}, "it gave no answer to: " + SUMS[0]),
    ({"answers": instead(EXTRA, [JSON_PROMPT], {"content": "Oslo, 3 days"})}, "it gave no valid JSON"),
    ({"answers": instead(EXTRA, [JSON_PROMPT], {"content": "[" * 100_000})}, "it gave text that repeats itself"),
    ({"answers": instead(EXTRA, [TOOL_PROMPT], {"content": "It is sunny."})}, "it gave no tool call"),
    ({"answers": instead(EXTRA, [TOOL_PROMPT], called("{city: Paris"))}, "it gave a tool call that is not valid"),
    ({"answers": instead(EXTRA, [TOOL_PROMPT], called('{"city": "Paris"}', "another_tool"))}, "it gave a tool call that is not valid"),
    ({"failing": (EXTRA,)}, "the runtime failed with it"),
    ({"written": {NORMAL: WORDS, EXTRA: 5 * WORDS}, "extra": 1.0}, "it needs +10%"),
    ({"written": {NORMAL: WORDS, EXTRA: 0}}, "the runtime failed with it"),
], ids=["a tie", "hardly faster", "shorter answers", "empty texts", "broken texts", "looping texts", "three wrong answers", "an empty answer",
        "a broken answer", "a looping answer", "an unreadable answer", "no JSON", "nested JSON", "no tool call", "a broken tool call",
        "a call of another tool", "does not start", "counts more words", "counts no words"])
def test_a_runtime_that_does_not_win_goes_back_to_the_normal_one(tmp_path, clock, changes, why):
    pool = pool_with(tmp_path, TwoRuntimes(clock, **changes))
    result = compare(pool)
    assert not result["helps"] and why in result["why"]
    assert load(pool) == "default" and went_back(pool) == {MODEL: result["why"]} and shown(pool)["measured"] == {}


def test_a_gain_smaller_than_the_spread_does_not_count(tmp_path, clock):
    launcher = TwoRuntimes(clock)
    launcher.seconds[EXTRA] = lambda: (0.5, 0.87, 0.87)[launcher.kinds.count(EXTRA) % 3]
    pool = pool_with(tmp_path, launcher)
    result = compare(pool)
    assert not result["helps"] and all(found["spread"] > found["gain"] > 0.1 for found in result["kinds"].values())


def test_a_model_only_the_other_runtime_can_run_stays_there(tmp_path, clock):
    launcher = TwoRuntimes(clock, failing=(NORMAL,))
    pool = pool_with(tmp_path, launcher)
    result = compare(pool)
    assert result["helps"] and "the normal runtime cannot run this model" in result["why"] and launcher.kinds == [NORMAL, NORMAL, EXTRA]
    assert "40 of 40 on the extra one" in result["why"] and load(pool) == RUNTIME


@pytest.mark.parametrize("changes, why", [
    ({"text": lambda kind, prompt: ""}, "it gave an empty answer to a timed question"),
    ({"text": lambda kind, prompt: "\ufffd\x01\ufffd."}, "it gave broken characters to a timed question"),
    ({"answers": instead(EXTRA, BY_PROMPT, {"content": ""})}, "it gave an empty answer to: "),
    ({"answers": instead(EXTRA, BY_PROMPT, {"content": "\ufffd\ufffd\ufffd"})}, "it gave broken characters to: "),
    ({"answers": instead(EXTRA, SUMS[:len(QUESTIONS) - FEWEST_RIGHT + 1], {"content": "no idea"})}, "it must get 30 right"),
])
def test_a_model_only_the_other_runtime_starts_is_not_given_to_it_when_it_answers_badly(tmp_path, clock, changes, why):
    pool = pool_with(tmp_path, TwoRuntimes(clock, failing=(NORMAL,), **changes))
    result = compare(pool)
    assert not result["helps"] and why in result["why"] and "of 40 on the extra one" in result["why"]
    assert load_fails(pool) and MODEL in went_back(pool)


def load_fails(pool) -> bool:
    with pytest.raises(LoadError):
        load(pool)
    return True


@pytest.mark.parametrize("missed, is_used", [(MOST_LOST, True), (MOST_LOST + 1, False)])
def test_the_other_runtime_may_miss_two_answers(tmp_path, clock, missed, is_used):
    pool = pool_with(tmp_path, TwoRuntimes(clock, answers=instead(EXTRA, SUMS[:missed], {"content": "no idea"})))
    result = compare(pool)
    assert result["helps"] is is_used and result["questions"] == {"asked": 40, "right_on_normal": 40, "right_on_extra": 40 - missed,
                                                                  "lost": SUMS[:missed]}
    assert f"right answers: 40 of 40 on the normal runtime and {40 - missed} of 40 on the extra one" in result["why"]


def test_an_answer_the_normal_runtime_got_wrong_too_is_not_a_miss(tmp_path, clock):
    wrong = {"content": "no idea"}
    answers = {**instead(NORMAL, SUMS[:10], wrong), **instead(EXTRA, SUMS[:12], wrong)}
    result = compare(pool_with(tmp_path, TwoRuntimes(clock, answers=answers)))
    assert result["helps"] and result["questions"]["right_on_normal"] == FEWEST_RIGHT and result["questions"]["lost"] == SUMS[10:12]


@pytest.mark.parametrize("was_measured", [False, True])
def test_nothing_is_decided_when_the_normal_runtime_knows_too_little(tmp_path, clock, was_measured):
    launcher = TwoRuntimes(clock)
    pool = pool_with(tmp_path, launcher)
    if was_measured:
        compare(pool)
    before = pool.extras.choices
    launcher.answers = instead(NORMAL, SUMS[:11], {"content": "no idea"})
    result = compare(pool)
    assert not result["recorded"] and not result["helps"] and "nothing decided" in result["why"] and "29 of 40 on the normal" in result["why"]
    assert pool.extras.choices == before and load(pool) == (RUNTIME if was_measured else "default")


def test_a_model_without_tools_may_go_without_a_tool_call_on_both(tmp_path, clock):
    says = {"content": "It is sunny."}
    result = compare(pool_with(tmp_path, TwoRuntimes(clock, answers={(NORMAL, TOOL_PROMPT): says, (EXTRA, TOOL_PROMPT): says})))
    assert result["helps"] and result["questions"]["right_on_extra"] == 39


def test_other_words_at_temperature_0_do_not_count_against_a_runtime(tmp_path, clock):
    result = compare(pool_with(tmp_path, TwoRuntimes(clock, text=lambda kind, prompt: f"another answer of {kind}")))
    assert result["helps"] and "same_text" not in result and "differs" not in result


def test_a_model_no_runtime_can_run_is_not_given_to_the_other_one(tmp_path, clock):
    pool = pool_with(tmp_path, TwoRuntimes(clock, failing=(NORMAL, EXTRA)))
    assert not compare(pool)["helps"] and MODEL in went_back(pool)


def test_the_second_try_of_the_normal_runtime_uses_nothing_that_was_chosen_for_the_model(tmp_path, clock, monkeypatch):
    pool, tried = pool_with(tmp_path, TwoRuntimes(clock, failing=[NORMAL])), []
    would_load = pool.as_it_would_load
    chosen = {"tuned": TunedChoice("tuned", {"batch": 256}), "guess": guessahead.Guess(draft="untemplated:latest"), "draft_path": pool.store.get(MODEL).model_path}
    monkeypatch.setattr(pool, "as_it_would_load", lambda plan: replace(would_load(plan), **chosen))
    run = runtimetest.run_arm
    monkeypatch.setattr(runtimetest, "run_arm", lambda pool, plan, *given: (tried.append(plan), run(pool, plan, *given))[1])
    assert compare(pool)["helps"]
    first, second, extra = tried
    assert first.tuned.settings == {"batch": 256} and first.guess.draft and first.draft_path
    assert second.runtime_name == first.runtime_name and second.tuned.settings == {} and not second.guess.draft and second.draft_path is None
    assert extra.runtime_name == RUNTIME


@pytest.mark.parametrize("card, driver", [([], "590.10"), (["New Card"], "")])
def test_nothing_is_compared_while_the_card_or_the_driver_cannot_be_read(tmp_path, clock, monkeypatch, card, driver):
    monkeypatch.setattr(guessahead.gpu, "nvidia_driver", lambda: "")
    launcher = TwoRuntimes(clock)
    pool = pool_with(tmp_path, launcher)
    pool.guesses.read_cards, pool.guesses.read_driver = lambda backend: card, lambda backend: driver
    with pytest.raises(LoadTestRefused, match="the card, its driver or a file"):
        compare(pool)
    assert launcher.kinds == [] and pool.extras.choices == {}


def test_a_runtime_whose_files_cannot_be_read_is_not_used(tmp_path, clock, monkeypatch, caplog):
    pool = pool_with(tmp_path, TwoRuntimes(clock))
    compare(pool)

    def refuse(runtime_id):
        raise PermissionError("no access")
    monkeypatch.setattr(pool.extras, "stamp_of", refuse)
    assert load(pool) == "default" and went_back(pool) == {}
    assert f"{RUNTIME} is not used for {MODEL}: its files cannot be stamped: no access" in caplog.text
    with pytest.raises(LoadTestRefused, match="the card, its driver or a file"):
        compare(pool)


def test_a_normal_runtime_that_failed_only_once_decides_nothing(tmp_path, clock):
    launcher = TwoRuntimes(clock, failing=[NORMAL])
    pool = pool_with(tmp_path, launcher)
    start = pool.launcher

    def recovers(arguments, **kwargs):
        process = start(arguments, **kwargs)
        launcher.failing = ()
        return process
    pool.launcher = recovers
    with pytest.raises(LoadError, match="only the second time"):
        compare(pool)
    assert pool.extras.choices == {}


def touch_the_program(pool, monkeypatch):
    os.utime(folder_of(pool.extras.catalogue[RUNTIME], pool.extras.folder) / SERVER, ns=(1, 1))


@pytest.mark.parametrize("change, named", [
    (lambda pool, monkeypatch: os.utime(pool.store.get(MODEL).model_path, ns=(1, 1)), "model file"),
    (lambda pool, monkeypatch: setattr(pool.guesses, "cards", ["another card"]), "card"),
    (lambda pool, monkeypatch: setattr(pool.guesses, "read_driver", lambda backend: "600.1"), "driver"),
    (lambda pool, monkeypatch: monkeypatch.setattr(guessahead, "VERSION", "99"), "engine version"),
    (lambda pool, monkeypatch: os.utime(pool.config.runner_binary, ns=(1, 1)), "runtime version"),
    (touch_the_program, "extra runtime"),
])
def test_a_change_of_what_it_was_measured_for_sends_the_model_back(tmp_path, clock, monkeypatch, caplog, change, named):
    pool = pool_with(tmp_path, TwoRuntimes(clock))
    compare(pool)
    change(pool, monkeypatch)
    with caplog.at_level(logging.WARNING):
        assert load(pool) == load(pool) == "default"
    assert f"void because the {named} changed" in went_back(pool)[MODEL] and caplog.text.count("went back to the normal runtime") == 1


@pytest.mark.parametrize("later, runs_on", [("590.10", RUNTIME), ("600.1", "default"), ("", "default")])
def test_a_driver_only_its_tool_can_tell_is_read_again_at_every_load(tmp_path, clock, monkeypatch, later, runs_on):
    found = ["590.10"]
    monkeypatch.setattr(guessahead.gpu, "nvidia_driver", lambda: found[-1])
    pool = pool_with(tmp_path, TwoRuntimes(clock))
    pool.guesses.read_driver = lambda backend: ""
    compare(pool)
    assert load(pool) == RUNTIME
    found.append(later)
    assert load(pool) == runs_on and bool(went_back(pool)) == (later == "600.1")


@pytest.mark.parametrize("card, driver", [([], "590.10"), (["New Card"], "")])
def test_a_model_is_not_listed_as_in_use_while_its_card_or_driver_cannot_be_read(tmp_path, clock, monkeypatch, capsys, card, driver):
    monkeypatch.setattr(guessahead.gpu, "nvidia_driver", lambda: "")
    pool = pool_with(tmp_path, TwoRuntimes(clock))
    compare(pool)
    listed = pool.extras.listing(read_place_problem=pool.guesses.place_problem)["runtimes"][0]
    assert listed["models"] == [MODEL] and listed["held_back"] == {}
    pool.guesses.cards, pool.guesses.read_cards, pool.guesses.read_driver = [], lambda backend: card, lambda backend: driver
    listing = pool.extras.listing(read_place_problem=pool.guesses.place_problem)
    listed = listing["runtimes"][0]
    assert load(pool) == "default" and listed["models"] == [] and listed["not_measured"] == [] and listed["went_back"] == {}
    assert listed["held_back"] == {MODEL: guessahead.UNREADABLE_PLACE}
    extrascommand.report(listing)
    assert f"{MODEL} is not used here now: the card or its driver cannot be read" in capsys.readouterr().out


def test_the_place_is_not_read_for_a_list_without_a_measured_model(tmp_path, clock):
    pool, reads = pool_with(tmp_path, TwoRuntimes(clock)), []
    pool.extras.use(RUNTIME, pool.store.get(MODEL))
    pool.extras.listing(read_place_problem=lambda: reads.append(1) or "")
    assert reads == []


@pytest.mark.parametrize("name", ["lib/libpart.so.1.2", "bin/helper.dll", "lib/site/part.py", "kernels/one.cubin"])
@pytest.mark.parametrize("change", ["changed", "added", "removed"])
def test_a_changed_file_the_runtime_loads_sends_the_model_back(tmp_path, clock, name, change):
    pool = pool_with(tmp_path, TwoRuntimes(clock))
    root = folder_of(pool.extras.catalogue[RUNTIME], pool.extras.folder)
    part = root / name
    part.parent.mkdir(parents=True, exist_ok=True)
    if change != "added":
        part.write_text("first")
    compare(pool)
    assert load(pool) == RUNTIME
    part.unlink() if change == "removed" else part.write_text("another")
    assert load(pool) == "default" and "extra runtime changed" in went_back(pool)[MODEL]


def test_what_the_runtime_writes_beside_its_program_changes_nothing(tmp_path, clock):
    pool = pool_with(tmp_path, TwoRuntimes(clock))
    compare(pool)
    root = folder_of(pool.extras.catalogue[RUNTIME], pool.extras.folder)
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "part.pyc").write_text("written at a start")
    (root / "server.log").write_text("a line")
    (root / "gone.so").symlink_to(root / "nowhere")
    assert load(pool) == RUNTIME


def test_a_running_model_answers_without_another_look_at_the_machine(tmp_path, clock):
    pool, reads = pool_with(tmp_path, TwoRuntimes(clock)), []
    compare(pool)
    first, _ = pool.acquire(pool.store.get(MODEL), None)
    pool.guesses.read_driver = lambda backend: reads.append(backend) or "590.10"
    again, _ = pool.acquire(pool.store.get(MODEL), None)
    assert again is first and first.plan.runtime_name == RUNTIME and reads == []


@pytest.mark.parametrize("ctx, load_options", [(None, None), (2048, None), (None, {"batch": 256})])
def test_the_files_of_the_runtime_are_looked_at_once_for_a_start_and_never_for_a_loaded_model(tmp_path, clock, monkeypatch, ctx, load_options):
    pool, looks = pool_with(tmp_path, TwoRuntimes(clock)), []
    compare(pool)
    stamp_of = pool.extras.stamp_of
    monkeypatch.setattr(pool.extras, "stamp_of", lambda runtime_id: looks.append(runtime_id) or stamp_of(runtime_id))
    first, _ = pool.acquire(pool.store.get(MODEL), ctx, load_options=load_options)
    assert looks == [RUNTIME]
    again, _ = pool.acquire(pool.store.get(MODEL), ctx, load_options=load_options)
    assert again is first and looks == [RUNTIME]


def test_another_context_runs_on_the_normal_runtime_and_the_measured_one_still_counts(tmp_path, clock):
    pool = pool_with(tmp_path, TwoRuntimes(clock))
    compare(pool)
    assert load(pool, 2048) == "default" and went_back(pool) == {} and load(pool) == RUNTIME


def test_a_measured_runtime_that_fails_later_goes_back(tmp_path, clock):
    launcher = TwoRuntimes(clock)
    pool = pool_with(tmp_path, launcher)
    compare(pool)
    launcher.failing = (EXTRA,)
    assert load(pool) == "default" and MODEL in went_back(pool)
    launcher.failing = ()
    assert load(pool) == "default"


def test_a_choice_kept_by_an_older_version_waits_for_a_measurement(tmp_path, clock):
    pool = pool_with(tmp_path, TwoRuntimes(clock))
    choose_by_file(pool, tmp_path, {"runtime": RUNTIME, "went_back": ""})
    assert load(pool) == "default" and shown(pool)["not_measured"] == [MODEL]


@pytest.mark.parametrize("measurement", ["yes", {"helps": True}, {"helps": False, "why": "", "identity": {}}])
def test_a_broken_measurement_is_not_believed(tmp_path, clock, measurement):
    pool = pool_with(tmp_path, TwoRuntimes(clock))
    choose_by_file(pool, tmp_path, {"runtime": RUNTIME, "went_back": "", "measurement": measurement})
    assert pool.extras.choices == {} and load(pool) == "default"


def test_a_runtime_open_without_its_key_is_not_measured(tmp_path, clock, monkeypatch):
    def open_to_all(*_):
        raise ValueError("it answers without its key")
    monkeypatch.setattr(runner, "check_it_is_closed_to_others", open_to_all)
    pool = pool_with(tmp_path, TwoRuntimes(clock))
    assert not compare(pool)["helps"] and load(pool) == "default"


def test_a_request_stops_the_comparison_and_nothing_is_kept(tmp_path, clock):
    launcher, asking = TwoRuntimes(clock), []
    pool = pool_with(tmp_path, launcher)

    def someone_asks(kind):
        if kind == EXTRA and not asking:
            asking.append(threading.Thread(target=lambda: pool.acquire(pool.store.get(MODEL), None), daemon=True))
            asking[0].start()
            threading.Event().wait(0.3)
    launcher.before_an_answer = someone_asks
    result = compare(pool)
    asking[0].join(20)
    assert "a request needed the engine" in result["interrupted"] and pool.extras.choices == {} and pool.holds(MODEL)


def test_a_model_spread_over_rpc_workers_is_not_measured(tmp_path, clock):
    launcher = TwoRuntimes(clock)
    pool = pool_with(tmp_path, launcher, rpc_workers=["127.0.0.1:9"], model_settings={MODEL: {"rpc": "always"}})
    with pytest.raises(LoadTestRefused, match="rpc workers"):
        compare(pool)
    assert launcher.kinds == [] and pool.extras.choices == {}


def test_nothing_is_compared_while_a_model_answers(tmp_path, clock):
    launcher = TwoRuntimes(clock)
    pool = pool_with(tmp_path, launcher)
    pool.acquire(pool.store.get(MODEL), None)
    with pytest.raises(LoadTestRefused, match="answering a request"):
        compare(pool)
    assert launcher.kinds == [NORMAL]


@pytest.mark.parametrize("prepare, message", [
    (lambda pool: setattr(pool.extras, "is_on", False), "switched off"),
    (lambda pool: setattr(pool.extras, "catalogue", {}), "no extra runtime"),
])
def test_a_runtime_that_cannot_be_picked_is_not_compared(tmp_path, clock, prepare, message):
    launcher = TwoRuntimes(clock)
    pool = pool_with(tmp_path, launcher)
    prepare(pool)
    with pytest.raises(ExtraError, match=message):
        compare(pool)
    assert launcher.kinds == []


@pytest.fixture
def engine(tmp_path, clock):
    running = RunningEngine(tmp_path, {}, auto_ctx=False, extra_runtimes=True, runner_binary=str(runtime_binary(tmp_path)))
    pool = running.engine.pool
    fake_the_machine(pool)
    pool.guesses.read_driver = lambda backend: "590.10"
    pool.launcher = pool.extra_launcher = TwoRuntimes(clock)
    pool.extras = extras_on(tmp_path)
    yield running
    running.close()


def test_the_comparison_is_asked_for_through_the_api(engine):
    assert error_of(lambda: change(engine, action="measure", id=RUNTIME, model=MODEL))[0] == 409
    change(engine, action="install", id=RUNTIME, agreed=True)
    assert change(engine, action="measure", id=RUNTIME, model=MODEL)["helps"]
    assert http_json(f"{engine.url}/api/extra-runtimes")["runtimes"][0]["models"] == [MODEL]
    engine.engine.remotes.model = lambda name: RemoteModel(name=name, remote="far", upstream="small", capabilities=[])
    assert error_of(lambda: change(engine, action="measure", id=RUNTIME, model="remote/far/small"))[0] == 400
    assert error_of(lambda: change(engine, action="measure", id="extra-9", model=MODEL))[0] == 404


@pytest.mark.parametrize("driver, field", [("590.10", "models"), ("", "held_back")])
def test_the_server_and_the_command_list_a_model_as_in_use_only_when_it_is(engine, tmp_path, monkeypatch, capsys, driver, field):
    change(engine, action="install", id=RUNTIME, agreed=True)
    change(engine, action="measure", id=RUNTIME, model=MODEL)
    monkeypatch.setattr(guessahead.gpu, "nvidia_driver", lambda: "")
    monkeypatch.setattr(guessahead.gpu, "loaded_driver", lambda backend: driver)
    monkeypatch.setattr(guessahead, "read_card_names", lambda backend: ["New Card"])
    engine.engine.pool.guesses.read_driver = lambda backend: driver
    assert extrascommand.main(["--config", config_file(tmp_path), "--json"]) == 0
    listings = [http_json(f"{engine.url}/api/extra-runtimes"), change(engine, action="check"), json.loads(capsys.readouterr().out)]
    entries = [next(entry for entry in listing["runtimes"] if entry["id"] == RUNTIME) for listing in listings]
    assert [[name for name in ("models", "held_back") if MODEL in entry[name]] for entry in entries] == [[field]] * 3


def test_the_command_says_when_nothing_was_decided(engine, tmp_path, capsys):
    engine.engine.pool.launcher.answers = instead(NORMAL, SUMS[:11], {"content": "no idea"})
    change(engine, action="install", id=RUNTIME, agreed=True)
    assert extrascommand.main(["--config", config_file(tmp_path), "--engine", engine.url, "measure", RUNTIME, MODEL]) == 1
    shown = capsys.readouterr().out
    assert f"{MODEL}: nothing decided" in shown and "29 of 40 on the normal runtime" in shown and "from its next load" not in shown


def test_only_this_machine_may_start_a_comparison(engine, monkeypatch):
    monkeypatch.setattr("arty_engine.server.is_this_machine", lambda address: False)
    assert error_of(lambda: change(engine, action="measure", id=RUNTIME, model=MODEL))[0] == 403
    assert engine.engine.pool.launcher.kinds == []


@pytest.mark.parametrize("extra_speed, runs_on", [(2.0, RUNTIME), (1.0, "the normal runtime")])
def test_the_command_compares_and_says_where_the_model_runs(engine, tmp_path, capsys, extra_speed, runs_on):
    engine.engine.pool.launcher.seconds[EXTRA] = 1 / extra_speed
    change(engine, action="install", id=RUNTIME, agreed=True)
    command = ["--config", config_file(tmp_path), "--engine", engine.url]
    assert extrascommand.main([*command, "use", RUNTIME, MODEL]) == 0 and "not measured" in capsys.readouterr().out
    assert extrascommand.main([*command, "measure", RUNTIME, MODEL]) == 0
    assert f"{MODEL} runs on {runs_on} from its next load" in capsys.readouterr().out
    extrascommand.report(engine.engine.pool.extras.listing())
    assert ("used: measured" if runs_on == RUNTIME else "went back to the normal runtime") in capsys.readouterr().out
