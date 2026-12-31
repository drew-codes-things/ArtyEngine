import json
import os
import shutil
import sys
import threading
import time
import urllib.request
from dataclasses import replace

import pytest

import fake_runner
from arty_engine import cli, guesstest
from arty_engine.config import DEFAULT_RUNTIME_NAME, Config
from arty_engine.gpu import GpuMemory
from arty_engine.guessahead import Lookup, lookup_in_help, read_runtime_help, without_hand_set
from arty_engine.runner import FOREVER, LoadTestRefused, RunnerPool
from arty_engine.scrub import LIBRARY_WORD
from arty_engine.store import ModelStore
from engine_harness import RunningEngine, error_of, http_json
from fake_runner import FakeLauncher, FakeProcess
from fake_store import build_store

MODEL = "qwen3:14b"
EMBEDDER = "nomic-embed-text:latest"
PICTURE_MODEL = "looker:9b"
RELEASE_FOLDER = "runtime-b1-linux-x64"
HELP = """--spec-draft-n-max N                    number of tokens to draft
--spec-type none,draft-simple,ngram-simple,ngram-mod,ngram-cache
                                        comma-separated list of types of speculative decoding to use
--spec-ngram-mod-n-min N                minimum number of ngram tokens
"""
HELP_WITHOUT_LOOKUP = """--spec-draft-n-max N                    number of tokens to draft
--model-draft FNAME                     draft model
"""
GUESSING = "--spec-type"



@pytest.fixture(autouse=True)
def fake_runtimes_that_stop_at_once(monkeypatch):
    monkeypatch.setattr(fake_runner, "STOP_POLL_SECONDS", 0.02)


class Answers:
    def __init__(self, without=10.0, with_guessing=13.0, changed_text="", changed_speeds=None, changed_reply=None):
        self.without = without
        self.with_guessing = with_guessing
        self.changed_text = changed_text
        self.changed_speeds = changed_speeds or {}
        self.changed_reply = changed_reply or (lambda guessing, asked, reply: reply)
        self.hold = None

    def replies(self, guessing: bool) -> dict:
        asked = []

        def answer(body):
            hold = self.hold
            if hold:
                hold.wait(10)
            prompt = body["messages"][0]["content"]
            asked.append(prompt)
            speed = self.with_guessing if guessing else self.without
            for start, changed in self.changed_speeds.items():
                if guessing and prompt.startswith(start):
                    speed = changed
            text = "same answer"
            if guessing and self.changed_text and prompt.startswith(self.changed_text):
                text = "another answer"
            timings = {"predicted_per_second": speed}
            if guessing:
                timings.update(draft_n=10, draft_n_accepted=6)
            message = {"content": text}
            return self.changed_reply(guessing, asked, {"json": {"choices": [{"message": message}], "timings": timings}})
        return {"/v1/chat/completions": answer}


class GuessingLauncher(FakeLauncher):
    def __init__(self, answers: Answers):
        super().__init__()
        self.answers = answers

    def __call__(self, arguments, **kwargs):
        process = FakeProcess(arguments, self.answers.replies(GUESSING in arguments))
        self.launched.append(process)
        return process


def runtime_binary(tmp_path):
    binary = tmp_path / RELEASE_FOLDER / "arty-runtime-server"
    binary.parent.mkdir(parents=True, exist_ok=True)
    if not binary.exists():
        binary.write_text("runtime")
    return binary


def fake_the_machine(pool, help_text=HELP, cards=("card one",)):
    pool.guesses.read_help = lambda binary, folders: help_text
    pool.guesses.read_cards = lambda backend: list(cards)


def make_pool(tmp_path, answers=None, help_text=HELP, setting=None, **settings):
    if setting:
        settings["model_settings"] = {MODEL: {"guess_ahead": setting}}
    if not (tmp_path / "other").exists():
        build_store(tmp_path / "other")
    config = Config(store=str(tmp_path / "own"), model_roots=[str(tmp_path / "other")], state_dir=str(tmp_path / "state"),
                    runner_binary=str(runtime_binary(tmp_path)), load_overhead_mb=100, auto_ctx=False, **settings)
    launcher = GuessingLauncher(answers or Answers())
    pool = RunnerPool(config, ModelStore(config.roots), launcher=launcher, memory=lambda: GpuMemory(12288, 0))
    fake_the_machine(pool, help_text)
    if setting == "on":
        pool.guesses.learn_lookup(default_runtime(pool))
    return pool, launcher


def default_runtime(pool):
    return pool._configured_runtime(DEFAULT_RUNTIME_NAME)


def wait_until(is_true, seconds=5):
    deadline = time.monotonic() + seconds
    while not is_true() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert is_true()


def load(pool, launcher, model=MODEL, cpu_only=False):
    runner, _ = pool.acquire(pool.store.get(model), 1024, cpu_only)
    pool.release(runner, FOREVER)
    pool.unload(model)
    return launcher.launched[-1].arguments, runner.plan.guess


def measured(pool, model=MODEL):
    return guesstest.measure(pool, pool.store.get(model))


@pytest.mark.parametrize("help_text, found", [
    (HELP, Lookup("--spec-type", "ngram-mod")),
    ("  --guess-kind [none|ngram-simple|ngram-map-k]   kind\n", Lookup("--guess-kind", "ngram-simple")),
    ("-x,    --spec-kind {none,ngram-new}\n", Lookup("--spec-kind", "ngram-new")),
    (HELP_WITHOUT_LOOKUP, None),
    ("--spec-ngram-mod-n-min N   ngram-mod only\n--note ngram-mod   one value is not a list\n", None),
])
def test_the_lookup_flag_is_read_from_the_help(help_text, found):
    assert lookup_in_help(help_text) == found


def test_nothing_changes_before_a_measurement_and_the_help_is_not_read(tmp_path):
    pool, launcher = make_pool(tmp_path)
    pool.guesses.read_help = lambda binary, folders: pytest.fail("the help was read")
    arguments, guess = load(pool, launcher)
    assert GUESSING not in arguments and guess.why.startswith("not measured")


def test_on_passes_the_lookup_the_help_names(tmp_path):
    arguments, guess = load(*make_pool(tmp_path, setting="on"))
    assert arguments[arguments.index(GUESSING) + 1] == "ngram-mod"
    assert guess.describe() == {"setting": "on", "on": True, "why": "switched on by the guess_ahead setting"}


@pytest.mark.parametrize("settings, why", [
    ({"help_text": HELP_WITHOUT_LOOKUP}, "lists no lookup"),
    ({"speculative": {MODEL: {"spec_type": "ngram-simple"}}}, "speculative is set"),
    ({"extra_args": {MODEL: ["--spec-type", "ngram-cache"]}}, "extra_args"),
    ({"extra_args": {MODEL: ["-md", "/models/draft.gguf"]}}, "extra_args"),
])
def test_on_says_why_it_changes_nothing(tmp_path, settings, why):
    with_setting, guess = load(*make_pool(tmp_path / "on", setting="on", **settings))
    without_setting, _ = load(*make_pool(tmp_path / "off", setting="off", **settings))
    assert [item for item in with_setting if item == GUESSING] == [item for item in without_setting if item == GUESSING]
    assert why in guess.why and not guess.arguments


def test_an_argument_that_only_starts_alike_is_not_a_speculation_setting(tmp_path):
    assert GUESSING in load(*make_pool(tmp_path, setting="on", extra_args={MODEL: ["--special"]}))[0]


@pytest.mark.parametrize("name", ["SPEC_TYPE", "MODEL_DRAFT", "HFD_REPO"])
def test_a_runtime_variable_for_speculation_wins(tmp_path, monkeypatch, name):
    monkeypatch.setenv(f"{LIBRARY_WORD.upper()}_ARG_{name}", "set by hand")
    arguments, guess = load(*make_pool(tmp_path, setting="on"))
    assert GUESSING not in arguments and "environment wins" in guess.why


def test_an_embedding_model_never_guesses(tmp_path):
    pool, launcher = make_pool(tmp_path, model_settings={EMBEDDER: {"guess_ahead": "on"}})
    arguments, guess = load(pool, launcher, EMBEDDER)
    assert GUESSING not in arguments and "embedding" in guess.why


def test_a_wrong_setting_is_refused(tmp_path):
    with pytest.raises(ValueError, match="guess_ahead"):
        Config(model_settings={MODEL: {"guess_ahead": "yes"}})


def test_a_gain_is_saved_and_switches_auto_on(tmp_path):
    pool, launcher = make_pool(tmp_path)
    result = measured(pool)
    assert result["helps"] and result["same_text"] and result["recorded"]
    assert result["kinds"]["code edit"] == {"without_tokens_per_second": 10.0, "with_tokens_per_second": 13.0, "gain": 0.3,
                                            "accepted_share": 0.6}
    assert all(process.poll() is not None for process in launcher.launched) and not pool.loaded() and not pool.loading
    arguments, guess = load(pool, launcher)
    assert arguments[arguments.index(GUESSING) + 1] == "ngram-mod" and guess.why.startswith("used: measured")
    restarted, second_launcher = make_pool(tmp_path)
    assert GUESSING in load(restarted, second_launcher)[0]


def test_both_arms_ask_at_temperature_0_with_one_seed_and_slots_together(tmp_path):
    pool, launcher = make_pool(tmp_path, parallel=2)
    assert "several slots" not in measured(pool)["differs"]
    plain, guessed = [[request["body"] for process in launcher.launched if (GUESSING in process.arguments) is guessing
                       for request in process.server.requests] for guessing in (False, True)]
    assert sorted(map(json.dumps, plain)) == sorted(map(json.dumps, guessed))
    assert {(body["temperature"], body["seed"], body["cache_prompt"]) for body in plain} == {(0, 7, False)}
    assert any("grammar" in body for body in plain) and any("response_format" in body for body in plain)
    assert any("tools" in body for body in plain)
    assert any(body.get("chat_template_kwargs") == {"enable_thinking": True} for body in plain)


def slots_and_guess(pool):
    runner, _ = pool.acquire(pool.store.get(MODEL), 1024)
    pool.release(runner, FOREVER)
    pool.unload(MODEL)
    return runner.slots, bool(runner.plan.guess.arguments), runner.plan.slots_note


def test_a_measurement_with_automatic_slots_counts_for_the_next_start(tmp_path):
    pool, launcher = make_pool(tmp_path, parallel="auto")
    slots_before, guesses_before, _ = slots_and_guess(pool)
    assert slots_before > 1 and not guesses_before
    launcher.launched.clear()
    assert measured(pool)["helps"]
    assert {process.arguments[process.arguments.index("-np") + 1] for process in launcher.launched} == {"1"}
    slots, guesses, note = slots_and_guess(pool)
    assert (slots, guesses) == (1, True) and "guesses ahead" in note


def test_a_measurement_without_a_gain_leaves_the_automatic_slots_alone(tmp_path):
    pool, _ = make_pool(tmp_path, Answers(with_guessing=10.0), parallel="auto")
    slots_before, _, _ = slots_and_guess(pool)
    assert not measured(pool)["helps"]
    slots, guesses, _ = slots_and_guess(pool)
    assert slots == slots_before > 1 and not guesses


def test_automatic_slots_are_one_when_guessing_is_switched_on(tmp_path):
    slots, guesses, note = slots_and_guess(make_pool(tmp_path, setting="on", parallel="auto")[0])
    assert (slots, guesses) == (1, True) and "guesses ahead" in note


@pytest.mark.parametrize("answers, helps", [
    (Answers(with_guessing=10.9), False),
    (Answers(with_guessing=11.0), True),
    (Answers(with_guessing=10.0, changed_speeds={"Rename": 12.0, "Suggest": 9.6}), False),
    (Answers(with_guessing=10.0, changed_speeds={"Rename": 12.0, "Suggest": 9.7}), True),
])
def test_auto_needs_a_gain_in_one_kind_and_no_loss_in_another(tmp_path, answers, helps):
    pool, launcher = make_pool(tmp_path, answers)
    assert measured(pool)["helps"] is helps
    assert (GUESSING in load(pool, launcher)[0]) is helps


@pytest.mark.parametrize("prompt, named", [("Rewrite", "text rewrite"), ("List some fruit", "grammar"),
                                           ("What is the weather", "tool calls"), ("What is 17", "thinking")])
def test_other_answers_refuse_auto(tmp_path, prompt, named):
    pool, launcher = make_pool(tmp_path, Answers(changed_text=prompt))
    result = measured(pool)
    assert result["differs"] == [named] and not result["helps"] and named in result["why"]
    assert GUESSING not in load(pool, launcher)[0]


def test_on_says_that_the_answers_differed(tmp_path):
    pool, launcher = make_pool(tmp_path, Answers(changed_text="Rewrite"), setting="on")
    measured(pool)
    assert "did not get the same answers" in load(pool, launcher)[1].why


def another_model_file(pool):
    path = pool.store.get(MODEL).model_path
    os.utime(path, ns=(1, 1))


def another_card(pool):
    pool.guesses.cards = ["card two"]


def another_backend(pool):
    pool.guesses.backend = replace(pool.guesses.backend, name="vulkan")


def another_model(pool):
    model = pool.store.get(MODEL)
    pool.store.get = lambda name: replace(model, manifest={**model.manifest, "changed": True})


def another_runtime(pool):
    binary = pool.config.runner_binary
    os.utime(binary, ns=(1, 1))


@pytest.mark.parametrize("change, named", [(another_model_file, "model file"), (another_card, "card"),
                                           (another_backend, "card"), (another_model, "model"),
                                           (another_runtime, "runtime version")])
def test_a_change_voids_the_measurement(tmp_path, change, named):
    pool, launcher = make_pool(tmp_path)
    measured(pool)
    change(pool)
    arguments, guess = load(pool, launcher)
    assert GUESSING not in arguments and f"void because the {named} changed" in guess.why


@pytest.mark.parametrize("settings", [
    {"parallel": 2}, {"kv_cache_type": "f16"}, {"gpu_layers": 10}, {"rope_freq_base": 5000}, {"ctx": 2048}, {"batch": 64},
    {"extra_args": ["--no-mmap"]}, {"variable": "FLASH_ATTN"}])
def test_a_changed_start_voids_the_measurement(tmp_path, monkeypatch, settings):
    pool, _ = make_pool(tmp_path)
    measured(pool)
    settings = dict(settings)
    if "variable" in settings:
        monkeypatch.setenv(f"{LIBRARY_WORD.upper()}_ARG_{settings.pop('variable')}", "on")
    extra_args = {MODEL: settings.pop("extra_args")} if "extra_args" in settings else {}
    restarted, launcher = make_pool(tmp_path, model_settings={MODEL: settings}, extra_args=extra_args)
    arguments, guess = load(restarted, launcher)
    assert GUESSING not in arguments and "void because the start settings changed" in guess.why


def test_an_engine_setting_or_a_request_that_changes_the_start_voids_the_measurement(tmp_path):
    pool, launcher = make_pool(tmp_path)
    measured(pool)
    runner, _ = pool.acquire(pool.store.get(MODEL), 1024, load_options={"gpu_layers": 3})
    assert "start settings changed" in runner.plan.guess.why
    pool.shutdown()
    restarted, launcher = make_pool(tmp_path, kv_cache_type="f16")
    assert "start settings changed" in load(restarted, launcher)[1].why


def test_other_devices_void_the_measurement(tmp_path):
    measured(make_pool(tmp_path)[0])
    restarted, launcher = make_pool(tmp_path, model_settings={MODEL: {"devices": ["CUDA0"]}})
    assert "void because the card changed" in load(restarted, launcher)[1].why


def test_a_card_that_cannot_be_told_keeps_auto_off(tmp_path):
    measured(make_pool(tmp_path)[0])
    restarted, launcher = make_pool(tmp_path)
    fake_the_machine(restarted, cards=())
    arguments, guess = load(restarted, launcher)
    assert GUESSING not in arguments and "card" in guess.why and "cannot be told" in guess.why


def move_the_runtime(pool):
    shutil.move(pool.config.runner_binary, f"{pool.config.runner_binary}.moved")


@pytest.mark.parametrize("setting", ["on", None])
@pytest.mark.parametrize("change", [another_runtime, move_the_runtime])
@pytest.mark.time_limit(20)
def test_a_changed_or_missing_runtime_never_takes_a_working_model_away(tmp_path, setting, change):
    pool, launcher = make_pool(tmp_path, setting=setting)
    if not setting:
        measured(pool)
    started = len(launcher.launched)
    first, _ = pool.acquire(pool.store.get(MODEL), 1024)
    assert GUESSING in launcher.launched[-1].arguments
    change(pool)
    beside, _ = pool.acquire(pool.store.get(MODEL), 1024)
    pool.release(first, FOREVER)
    pool.release(beside, FOREVER)
    after, _ = pool.acquire(pool.store.get(MODEL), 1024)
    assert first is beside is after and after.alive and len(launcher.launched) == started + 1
    pool.shutdown()


@pytest.mark.parametrize("setting", ["on", None])
def test_a_missing_runtime_is_named_as_the_reason(tmp_path, setting):
    pool, launcher = make_pool(tmp_path, setting=setting)
    if not setting:
        measured(pool)
    move_the_runtime(pool)
    arguments, guess = load(pool, launcher)
    assert GUESSING not in arguments and "not installed" in guess.why


@pytest.mark.time_limit(20)
def test_no_request_waits_for_the_help(tmp_path):
    pool, launcher = make_pool(tmp_path, model_settings={MODEL: {"guess_ahead": "on"}})
    may_finish = threading.Event()

    def slow_help(binary, folders):
        may_finish.wait(15)
        return HELP

    pool.guesses.read_help = slow_help
    asked_at = time.monotonic()
    arguments, guess = load(pool, launcher)
    assert time.monotonic() - asked_at < 5
    assert GUESSING not in arguments and "help has not been read yet" in guess.why
    may_finish.set()
    wait_until(lambda: not pool.guesses.lookup_for(default_runtime(pool))[1])
    assert GUESSING in load(pool, launcher)[0]


@pytest.mark.time_limit(20)
def test_a_help_that_could_not_be_read_is_read_again_at_the_next_start(tmp_path):
    pool, launcher = make_pool(tmp_path, model_settings={MODEL: {"guess_ahead": "on"}})
    reads = []

    def fails_once(binary, folders):
        reads.append(binary)
        if len(reads) == 1:
            raise OSError("no help")
        return HELP

    pool.guesses.read_help = fails_once
    assert GUESSING not in load(pool, launcher)[0]
    wait_until(lambda: len(reads) == 1 and not pool.guesses.reading_help.locked())
    load(pool, launcher)
    wait_until(lambda: not pool.guesses.lookup_for(default_runtime(pool))[1])
    assert GUESSING in load(pool, launcher)[0] and len(reads) == 2


def test_the_help_is_read_once_and_kept_across_restarts(tmp_path):
    pool, launcher = make_pool(tmp_path, model_settings={MODEL: {"guess_ahead": "on"}})
    reads = []
    pool.guesses.read_help = lambda binary, folders: reads.append(binary) or HELP
    for _ in range(3):
        pool.guesses.learn_lookup(default_runtime(pool))
        assert GUESSING in load(pool, launcher)[0]
    restarted, second_launcher = make_pool(tmp_path, model_settings={MODEL: {"guess_ahead": "on"}})
    restarted.guesses.read_help = pool.guesses.read_help
    assert GUESSING in load(restarted, second_launcher)[0] and len(reads) == 1


def test_auto_never_reads_the_help(tmp_path):
    pool, launcher = make_pool(tmp_path)
    measured(pool)
    reads = []
    pool.guesses.read_help = lambda binary, folders: reads.append(binary) or HELP
    os.remove(pool.guesses.lookups.path)
    restarted, second_launcher = make_pool(tmp_path)
    restarted.guesses.read_help = pool.guesses.read_help
    assert GUESSING in load(restarted, second_launcher)[0]
    assert "runtime-help" not in [thread.name for thread in threading.enumerate()] and reads == []


def test_a_model_that_reads_pictures_is_left_out_of_auto(tmp_path):
    pool, launcher = make_pool(tmp_path)
    arguments, guess = load(pool, launcher, PICTURE_MODEL)
    assert GUESSING not in arguments and "pictures" in guess.why
    assert "pictures" in pool.guesses.describe()[PICTURE_MODEL]["why"]


def test_text_answers_of_a_model_that_reads_pictures_are_compared_and_auto_stays_off(tmp_path):
    pool, launcher = make_pool(tmp_path)
    result = measured(pool, PICTURE_MODEL)
    assert [GUESSING in process.arguments for process in launcher.launched] == [False, True] * 6
    assert all("--mmproj" in process.arguments for process in launcher.launched)
    assert result["types"]["ngram-mod"]["helps"] and result["kinds"]["code edit"]["gain"] == 0.3
    assert result["note"] == "only text answers were measured, pictures were not"
    assert not result["helps"] and not result["recorded"] and "auto leaves it off" in result["why"]
    assert pool.guesses.records.all() == {}
    arguments, guess = load(pool, launcher, PICTURE_MODEL)
    assert GUESSING not in arguments and "pictures" in guess.why


@pytest.mark.parametrize("by_hand", [
    {"speculative": {MODEL: {"spec_type": "ngram-simple"}}},
    {"extra_args": {MODEL: ["--threads-http", "2", "--spec-type", "ngram-simple", "--spec-draft-p-min=-1", "--no-mmap"]}}],
    ids=["speculative", "extra_args"])
def test_a_model_whose_guessing_is_set_by_hand_is_compared_with_and_without_and_keeps_its_setting(tmp_path, by_hand):
    pool, launcher = make_pool(tmp_path, **by_hand)
    result = measured(pool)
    types = [[value for flag, value in zip(process.arguments, process.arguments[1:]) if flag == GUESSING] for process in launcher.launched]
    assert types == [[], ["ngram-mod"]] * 6
    if "extra_args" in by_hand:
        assert all(process.arguments[process.arguments.index("--threads-http"):][:3] == ["--threads-http", "2", "--no-mmap"]
                   and not any(argument.startswith("--spec-draft") for argument in process.arguments) for process in launcher.launched)
    assert result["types"]["ngram-mod"]["helps"] and result["note"] == ""
    assert not result["helps"] and not result["recorded"] and result["why"].startswith("only compared") and "wins" in result["why"]
    assert pool.guesses.records.all() == {}
    arguments, _ = load(pool, launcher)
    assert arguments[arguments.index(GUESSING) + 1] == "ngram-simple" and arguments.count(GUESSING) == 1


@pytest.mark.parametrize("given, kept", [
    (["--spec-type", "ngram-mod", "-b", "512"], ["-b", "512"]), (["-b", 512, "--spec-type=ngram-mod"], ["-b", 512]),
    (["--draft-min", "-1", "-np", "2"], ["-np", "2"]), (["--spec-default", "-np", "2"], ["-np", "2"]),
    (["-md", "/models/small.gguf"], []), (["-np", "2"], ["-np", "2"]), (["-md", "-odd.gguf", "-np", "2"], ["-np", "2"]),
    (["--spec-type=ngram-mod", "loose"], ["loose"]), (["-hfd", "owner/small", "--hf-repo-draft", "-odd", "-hfrd=x", "-b", "1"], ["-b", "1"]),
    (["-ngld", "99", "-cmoed", "--ctx-size-draft", "512", "-td", "4", "-t", "8"], ["-t", "8"]),
    (["--spec-replace", "-a", "-b", "--no-spec-draft-backend-sampling", "-lcd", "x", "-b", "1"], ["-b", "1"]),
    (["--alias", "my-draft", "-hf", "owner/big"], ["--alias", "my-draft", "-hf", "owner/big"])])
def test_only_the_arguments_about_guessing_are_left_out(given, kept):
    assert without_hand_set(given) == kept


@pytest.mark.parametrize("flag", ["-hfd", "-hfrd", "--hf-repo-draft"])
def test_a_draft_model_named_by_its_repository_is_set_by_hand(tmp_path, flag):
    pool, launcher = make_pool(tmp_path, extra_args={MODEL: [flag, "owner/small"]})
    result = measured(pool)
    assert not any(flag in process.arguments for process in launcher.launched)
    assert not result["recorded"] and "extra_args" in result["why"] and pool.guesses.records.all() == {}


def test_an_embedding_model_is_not_compared(tmp_path):
    pool, launcher = make_pool(tmp_path)
    with pytest.raises(LoadTestRefused, match="an embedding model writes no text"):
        measured(pool, EMBEDDER)
    assert not launcher.launched


def test_a_guessing_setting_in_the_environment_cannot_be_compared(tmp_path, monkeypatch):
    monkeypatch.setenv(f"{LIBRARY_WORD.upper()}_ARG_SPEC_TYPE", "ngram-mod")
    pool, launcher = make_pool(tmp_path)
    with pytest.raises(LoadTestRefused, match="environment"):
        measured(pool)
    assert not launcher.launched


def test_a_model_that_reads_pictures_can_be_switched_on(tmp_path):
    pool, launcher = make_pool(tmp_path, model_settings={PICTURE_MODEL: {"guess_ahead": "on"}})
    pool.guesses.learn_lookup(default_runtime(pool))
    assert GUESSING in load(pool, launcher, PICTURE_MODEL)[0]


def test_a_load_on_the_processor_does_not_use_the_card_s_measurement(tmp_path):
    pool, launcher = make_pool(tmp_path)
    measured(pool)
    assert GUESSING not in load(pool, launcher, cpu_only=True)[0]


@pytest.mark.parametrize("settings, why", [
    ({"help_text": HELP_WITHOUT_LOOKUP}, "lists no lookup"),
])
def test_there_is_nothing_to_measure_without_a_choice(tmp_path, settings, why):
    pool, launcher = make_pool(tmp_path, **settings)
    with pytest.raises(LoadTestRefused, match=why):
        measured(pool)
    assert not launcher.launched


def test_a_measurement_does_not_start_while_a_model_answers(tmp_path):
    pool, launcher = make_pool(tmp_path)
    runner, _ = pool.acquire(pool.store.get(MODEL), 1024)
    with pytest.raises(LoadTestRefused, match="the guess test"):
        measured(pool)
    assert len(launcher.launched) == 1 and runner.alive
    pool.shutdown()


def test_a_hold_that_is_lifted_while_a_question_arrives_is_still_answered():
    answers = Answers()

    class LiftedWhenLookedAt:
        def __bool__(self):
            answers.hold = None
            return True

        def wait(self, seconds):
            return True

    answers.hold = LiftedWhenLookedAt()
    assert "json" in answers.replies(False)["/v1/chat/completions"]({"messages": [{"content": "hello"}]})


@pytest.mark.time_limit(30)
def test_a_request_stops_the_measurement_at_once(tmp_path):
    answers = Answers()
    answers.hold = threading.Event()
    pool, launcher = make_pool(tmp_path, answers)
    results = []
    testing = threading.Thread(target=lambda: results.append(measured(pool)), daemon=True)
    testing.start()
    while not (launcher.launched and launcher.launched[0].server.requests):
        time.sleep(0.01)
    answers.hold, held = None, answers.hold
    asked_at = time.monotonic()
    runner, _ = pool.acquire(pool.store.get(MODEL), 1024)
    assert time.monotonic() - asked_at < 5
    testing.join(5)
    assert not testing.is_alive()
    held.set()
    assert "a request needed the engine" in results[0]["interrupted"] and not results[0]["recorded"]
    assert launcher.launched[0].poll() is not None and runner.alive
    assert pool.guesses.records.all() == {}
    pool.shutdown()


@pytest.mark.parametrize("saved", ["not json", "[]", '{"qwen3:14b": {"helps": "yes"}}',
                                   '{"qwen3:14b": {"helps": true, "why": "used", "arguments": ["--spec-type", "ngram-mod"]}}',
                                   '{"qwen3:14b": {"helps": true, "why": "used", "identity": {}}}'])
def test_a_broken_record_file_is_ignored(tmp_path, saved):
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "guess_ahead.json").write_text(saved)
    pool, launcher = make_pool(tmp_path)
    arguments, guess = load(pool, launcher)
    assert GUESSING not in arguments and guess.why.startswith("not measured")


@pytest.mark.parametrize("arguments", ['["--spec-type"]', '"text"', "[1, 2]"])
def test_a_broken_file_of_read_helps_is_ignored(tmp_path, arguments):
    (tmp_path / "state").mkdir()
    binary = runtime_binary(tmp_path)
    found = binary.stat()
    saved = f'{{"{binary}": {{"stamp": [{found.st_size}, {found.st_mtime_ns}], "arguments": {arguments}}}}}'
    (tmp_path / "state" / "guess_lookups.json").write_text(saved)
    pool, launcher = make_pool(tmp_path, setting="on")
    assert GUESSING in load(pool, launcher)[0]


def test_the_command_measures_and_the_status_says_why(tmp_path, capsys):
    running = RunningEngine(tmp_path, {}, runner_binary=str(runtime_binary(tmp_path)), auto_ctx=False)
    try:
        running.engine.pool.launcher = GuessingLauncher(Answers())
        fake_the_machine(running.engine.pool)
        assert cli.run(["guess-test", MODEL, "--engine", running.url]) == 0
        printed = capsys.readouterr().out
        assert "used: measured" in printed and "60% of guesses accepted" in printed
        http_json(f"{running.url}/api/generate", {"model": MODEL})
        status = http_json(f"{running.url}/api/status")
        assert status["guess_ahead"][MODEL]["on"] and status["guess_ahead"][MODEL]["measurement"]["helps"]
        assert http_json(f"{running.url}/api/ps")["models"][0]["guess_ahead"]["on"]
        assert error_of(lambda: http_json(f"{running.url}/api/guess-test", {"model": "nope"}))[0] == 404
    finally:
        running.close()


def test_a_proxy_cannot_start_a_measurement(tmp_path):
    running = RunningEngine(tmp_path, {})
    try:
        request = urllib.request.Request(f"{running.url}/api/guess-test", data=json.dumps({"model": MODEL}).encode(),
                                         headers={"X-Forwarded-For": "10.0.0.2"}, method="POST")
        status, body = error_of(lambda: urllib.request.urlopen(request, timeout=10))
        assert status == 403 and "a guess test unloads idle models" in body["error"]
    finally:
        running.close()


def test_the_help_of_a_real_program_is_read():
    assert "usage" in read_runtime_help(sys.executable, []).lower()
