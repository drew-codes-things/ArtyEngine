import json
import os

import pytest

from arty_engine import cli, guesstest
from arty_engine.guessahead import GuessTypes, types_in_help
from arty_engine.runner import LoadTestRefused
from engine_harness import RunningEngine, error_of, http_json
from fake_runner import FakeProcess
from fake_store import QWEN3, add_model, build_store
from test_guessahead import (GUESSING, HELP, MODEL, Answers, GuessingLauncher, default_runtime, fake_runtimes_that_stop_at_once,
                             fake_the_machine, load, make_pool, runtime_binary)

pytestmark = pytest.mark.usefixtures("fake_runtimes_that_stop_at_once")

PREDICTS = "predicts:latest"
OWN_LAYERS = "draft-mtp"
HELP_WITH_LAYERS = HELP.replace("draft-simple", f"draft-simple,{OWN_LAYERS}")
LISTED = ("draft-simple", OWN_LAYERS, "ngram-simple", "ngram-mod", "ngram-cache")
GUESSES_OFF = {"speculative.n_max": 0, "speculative.n_min": 0}
FASTER, SLOWER, EQUAL = 13.0, 7.0, 10.0


def type_of(arguments) -> str:
    return arguments[arguments.index(GUESSING) + 1] if GUESSING in arguments else ""


def is_thinking(body) -> bool:
    return body.get("chat_template_kwargs") == {"enable_thinking": True}


class TypedLauncher(GuessingLauncher):
    def __init__(self, speeds=None, thinking=FASTER, can_rest=True, changed_text=None, failing=()):
        super().__init__(Answers())
        self.speeds = speeds or {}
        self.thinks_at: dict[str, float] = {}
        self.thinking, self.can_rest, self.changed_text, self.failing = thinking, can_rest, changed_text or {}, failing

    def __call__(self, arguments, **kwargs):
        kind = type_of(arguments)
        if kind and kind in self.failing:
            return FakeProcess(arguments, {}, fail=True)
        process = FakeProcess(arguments, {"/v1/chat/completions": lambda body: self.answer(kind, body)})
        self.launched.append(process)
        return process

    def answer(self, kind, body):
        rests = not kind or (self.can_rest and body.get("speculative.n_max") == 0)
        speed = EQUAL if rests else self.thinks_at.get(kind, self.thinking) if is_thinking(body) else self.speeds.get(kind, FASTER)
        prompt = body["messages"][0]["content"]
        changed = kind and prompt.startswith(self.changed_text.get(kind, "nothing"))
        timings = {"predicted_per_second": speed, **({} if rests else {"draft_n": 10, "draft_n_accepted": 6})}
        return {"json": {"choices": [{"message": {"content": "another answer" if changed else "same answer"}}], "timings": timings}}


def store_with_layers(tmp_path):
    root = tmp_path / "other"
    if not root.exists():
        build_store(root)
        add_model(root, "predicts", "latest", {**QWEN3, "qwen3.nextn_predict_layers": 1},
                  {"blk.0.w": (10, 10), "blk.1.nextn.eh_proj.weight": (4, 4)})


def typed_pool(tmp_path, launcher=None, help_text=HELP_WITH_LAYERS, **settings):
    store_with_layers(tmp_path)
    pool, _ = make_pool(tmp_path, help_text=help_text, **settings)
    pool.launcher = launcher or TypedLauncher()
    return pool, pool.launcher


def compare(pool, model=PREDICTS, types=None):
    return guesstest.measure(pool, pool.store.get(model), types)


def launched_types(launcher):
    return [type_of(process.arguments) for process in launcher.launched]


def test_every_type_is_read_from_the_help():
    assert types_in_help(HELP_WITH_LAYERS) == GuessTypes("--spec-type", LISTED)
    assert types_in_help("--spec-draft-n-max N   draft-simple only\n") == GuessTypes()
    assert types_in_help(f"--guess [none|{OWN_LAYERS}]\n") == GuessTypes("--guess", (OWN_LAYERS,))


def test_a_model_with_prediction_layers_is_measured_with_them_too_and_the_faster_type_is_used(tmp_path):
    pool, launcher = typed_pool(tmp_path, TypedLauncher({"ngram-mod": 11.5, OWN_LAYERS: 14.0}))
    result = compare(pool)
    assert launched_types(launcher) == ["", "ngram-mod", OWN_LAYERS] * 6
    assert result["runtime_arguments"] == [GUESSING, OWN_LAYERS] and result["helps"] and result["recorded"]
    assert {name: found["helps"] for name, found in result["types"].items()} == {"ngram-mod": True, OWN_LAYERS: True}
    arguments, guess = load(pool, launcher, PREDICTS)
    assert type_of(arguments) == OWN_LAYERS and guess.why.startswith("used: measured")


def test_a_type_that_changes_an_answer_loses_to_a_slower_one_that_does_not(tmp_path):
    launcher = TypedLauncher({"ngram-mod": 11.5, OWN_LAYERS: 20.0}, changed_text={OWN_LAYERS: "Rewrite"})
    pool, _ = typed_pool(tmp_path, launcher)
    result = compare(pool)
    assert result["types"][OWN_LAYERS]["differs"] == ["text rewrite"]
    assert type_of(load(pool, launcher, PREDICTS)[0]) == "ngram-mod"


def test_the_loss_a_drafter_avoids_by_resting_does_not_count_against_it(tmp_path):
    launcher = TypedLauncher({"ngram-mod": 11.5, OWN_LAYERS: 12.0}, thinking=5.0)
    launcher.thinks_at = {"ngram-mod": 11.5}
    pool, _ = typed_pool(tmp_path, launcher)
    result = compare(pool)
    assert result["types"][OWN_LAYERS]["rests_while_thinking"] and not result["types"]["ngram-mod"]["rests_while_thinking"]
    assert guesstest.worth_of(result["types"][OWN_LAYERS]) == (True, pytest.approx(0.15))


@pytest.mark.parametrize("speed, helps", [(10.9, False), (11.0, True)])
def test_the_limits_are_the_same_for_a_drafter(tmp_path, speed, helps):
    pool, launcher = typed_pool(tmp_path, TypedLauncher({OWN_LAYERS: speed}, thinking=EQUAL))
    assert compare(pool, types=[OWN_LAYERS])["helps"] is helps
    assert type_of(load(pool, launcher, PREDICTS)[0]) == (OWN_LAYERS if helps else "")


def test_a_type_that_fails_does_not_stop_the_others(tmp_path):
    pool, launcher = typed_pool(tmp_path, TypedLauncher(failing=(OWN_LAYERS,)))
    result = compare(pool)
    assert "the runtime failed with it" in result["types"][OWN_LAYERS]["why"]
    assert result["helps"] and result["runtime_arguments"] == [GUESSING, "ngram-mod"]
    assert launched_types(launcher) == ["", "ngram-mod"] * 6


@pytest.mark.parametrize("setting", [None, "on"])
def test_prediction_layers_are_never_used_without_a_measurement(tmp_path, setting):
    settings = {"model_settings": {PREDICTS: {"guess_ahead": setting}}} if setting else {}
    pool, launcher = typed_pool(tmp_path, **settings)
    pool.guesses.learn_lookup(default_runtime(pool))
    assert type_of(load(pool, launcher, PREDICTS)[0]) == ("ngram-mod" if setting else "")


def test_a_measurement_of_one_model_switches_nothing_on_for_another(tmp_path):
    pool, launcher = typed_pool(tmp_path)
    assert compare(pool)["helps"]
    arguments, guess = load(pool, launcher, MODEL)
    assert GUESSING not in arguments and guess.why.startswith("not measured")


def test_a_replaced_model_file_voids_what_was_measured_with_its_layers(tmp_path):
    pool, launcher = typed_pool(tmp_path)
    compare(pool)
    os.utime(pool.store.get(PREDICTS).model_path, ns=(1, 1))
    arguments, guess = load(pool, launcher, PREDICTS)
    assert GUESSING not in arguments and "void because the model file changed" in guess.why


@pytest.mark.parametrize("model, types, why", [
    (MODEL, [OWN_LAYERS], "carries no prediction layers"), (MODEL, ["draft-simple"], "needs a second model"),
    (MODEL, ["draft-new"], "does not list draft-new; it lists draft-simple")])
def test_a_type_that_cannot_be_measured_is_refused_with_the_reason(tmp_path, model, types, why):
    pool, launcher = typed_pool(tmp_path)
    with pytest.raises(LoadTestRefused, match=why):
        compare(pool, model, types)
    assert not launcher.launched


def test_any_listed_lookup_can_be_asked_for(tmp_path):
    pool, launcher = typed_pool(tmp_path)
    compare(pool, MODEL, ["ngram-simple", "ngram-cache"])
    assert set(launched_types(launcher)) == {"", "ngram-simple", "ngram-cache"}


def test_a_configured_draft_model_is_compared_and_nothing_is_recorded(tmp_path):
    pool, launcher = typed_pool(tmp_path, speculative={MODEL: {"draft": "untemplated", "draft_max": 5}})
    result = compare(pool, MODEL)
    assert launched_types(launcher) == ["", "ngram-mod", "draft-simple"] * 6
    has_draft = {type_of(process.arguments): "--model-draft" in process.arguments for process in launcher.launched}
    assert has_draft == {"": False, "ngram-mod": False, "draft-simple": True}
    assert result["types"]["draft-simple"]["helps"] and not result["helps"] and not result["recorded"]
    assert "set by hand wins" in result["why"] and pool.guesses.records.all() == {}


def test_a_draft_model_beside_a_speculation_argument_is_compared_without_the_argument(tmp_path):
    pool, launcher = typed_pool(tmp_path, speculative={MODEL: {"draft": "untemplated"}}, extra_args={MODEL: ["--spec-type", "ngram-mod"]})
    result = compare(pool, MODEL)
    assert launched_types(launcher) == ["", "ngram-mod", "draft-simple"] * 6
    assert all(process.arguments.count(GUESSING) == bool(type_of(process.arguments)) for process in launcher.launched)
    assert not result["recorded"] and pool.guesses.records.all() == {}


def test_the_command_says_that_pictures_were_not_measured(running, capsys):
    assert cli.run(["guess-test", "looker:9b", "--type", "ngram-mod", "--engine", running.url]) == 0
    printed = capsys.readouterr().out
    assert "only text answers were measured, pictures were not" in printed and "code edit: 10.0 tokens/s without, 13.0 with" in printed


def test_a_help_read_before_the_types_were_kept_is_read_again_only_for_a_test(tmp_path):
    pool, launcher = typed_pool(tmp_path, setting="on")
    path = pool.guesses.lookups.path
    path.write_text(json.dumps({binary: {"stamp": entry["stamp"], "arguments": entry["arguments"]}
                                for binary, entry in json.loads(path.read_text()).items()}))
    restarted, launcher = typed_pool(tmp_path, model_settings={MODEL: {"guess_ahead": "on"}})
    assert type_of(load(restarted, launcher, MODEL)[0]) == "ngram-mod"
    assert compare(restarted)["types"].keys() == {"ngram-mod", OWN_LAYERS}


def test_a_drafter_that_is_slower_while_thinking_rests_then(tmp_path):
    pool, launcher = typed_pool(tmp_path, TypedLauncher(thinking=SLOWER))
    result = compare(pool, types=[OWN_LAYERS])
    assert result["helps"] and result["rests_while_thinking"] and "it rests in chats that think" in result["why"]
    assert result["kinds"]["thinking"]["gain"] == -0.3 and result["kinds"]["thinking without guesses"]["gain"] == 0
    guess = load(pool, launcher, PREDICTS)[1]
    assert guess.fields_for({}) == guess.fields_for({"chat_template_kwargs": {"enable_thinking": True}}) == GUESSES_OFF
    assert guess.fields_for({"chat_template_kwargs": {"enable_thinking": False}}) == {}


def test_a_drafter_that_is_slower_while_thinking_and_cannot_rest_is_not_used(tmp_path):
    pool, launcher = typed_pool(tmp_path, TypedLauncher(thinking=SLOWER, can_rest=False))
    result = compare(pool, types=[OWN_LAYERS])
    assert not result["helps"] and not result["rests_while_thinking"]
    assert GUESSING not in load(pool, launcher, PREDICTS)[0]


@pytest.mark.parametrize("drafted, drafted_at_rest, rests", [(10, 0, True), (10, 1, False), (0, 0, False)])
def test_a_rest_counts_only_when_the_runtime_stopped_guessing_for_it(drafted, drafted_at_rest, rests):
    kinds = (guesstest.THINKING, guesstest.THINKING_AT_REST)

    def arm(speeds, drafts):
        return {"texts": dict.fromkeys(kinds, "same"), "speeds": dict(zip(kinds, speeds)), "drafted": dict(zip(kinds, drafts))}
    rounds = [(arm((EQUAL, EQUAL), (0, 0)), arm((SLOWER, EQUAL), (drafted, drafted_at_rest)))] * guesstest.ALL_RUNS
    assert guesstest.is_better_at_rest_while_thinking(rounds) is rests


def test_a_drafter_that_is_not_slower_while_thinking_does_not_rest(tmp_path):
    pool, launcher = typed_pool(tmp_path, TypedLauncher(thinking=9.8))
    result = compare(pool, types=[OWN_LAYERS])
    assert result["helps"] and not result["rests_while_thinking"] and "thinking without guesses" not in result["kinds"]
    assert load(pool, launcher, PREDICTS)[1].fields_for({}) == {}


def test_thinking_is_timed_with_prompts_no_other_question_has(tmp_path):
    pool, launcher = typed_pool(tmp_path)
    compare(pool, types=[OWN_LAYERS])
    asked = [[request["body"]["messages"][0]["content"] for request in process.server.requests] for process in launcher.launched]
    puzzles = [[prompt for prompt in prompts if prompt.startswith("Work out")] for prompts in asked]
    assert [len(prompts) for prompts in puzzles] == [2] * 12 and len({prompt for prompts in puzzles for prompt in prompts}) == 12


@pytest.fixture
def running(tmp_path):
    store_with_layers(tmp_path)
    engine = RunningEngine(tmp_path, {}, runner_binary=str(runtime_binary(tmp_path)), auto_ctx=False)
    add_model(tmp_path / "other", "predicts", "latest", {**QWEN3, "qwen3.nextn_predict_layers": 1},
              {"blk.0.w": (10, 10), "blk.1.nextn.eh_proj.weight": (4, 4)})
    fake_the_machine(engine.engine.pool, HELP_WITH_LAYERS)
    engine.engine.pool.launcher = TypedLauncher({OWN_LAYERS: 14.0}, thinking=SLOWER)
    yield engine
    engine.close()


@pytest.mark.parametrize("path, thinks, does_not", [
    ("/api/chat", {"think": True}, {"think": False}),
    ("/v1/chat/completions", {}, {"chat_template_kwargs": {"enable_thinking": False}})])
@pytest.mark.parametrize("stream", [False, True])
def test_only_a_chat_that_thinks_is_sent_without_guesses(running, path, thinks, does_not, stream):
    pool = running.engine.pool
    assert compare(pool, types=[OWN_LAYERS])["rests_while_thinking"]
    pool.launcher.answer = lambda kind, body: (
        {"sse": ['data: {"choices": [{"delta": {"content": "fine"}, "finish_reason": "stop"}]}', "data: [DONE]"]}
        if body.get("stream") else {"json": {"choices": [{"finish_reason": "stop", "message": {"content": "fine"}}]}})
    sent = []
    for extra in (thinks, does_not):
        body = {"model": PREDICTS, "stream": stream, "messages": [{"role": "user", "content": "hi"}], **extra}
        guesstest.urllib.request.urlopen(guesstest.urllib.request.Request(
            f"{running.url}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=30).read()
        sent.append(pool.launcher.launched[-1].server.requests[-1]["body"])
    assert GUESSES_OFF.items() <= sent[0].items() and not GUESSES_OFF.keys() & sent[1].keys()


def test_the_command_names_the_types_and_prints_each(running, capsys):
    assert cli.run(["guess-test", PREDICTS, "--type", "ngram-mod", "--type", OWN_LAYERS, "--engine", running.url]) == 0
    printed = capsys.readouterr().out
    assert "ngram-mod: " in printed and f"{OWN_LAYERS}: used: measured" in printed
    assert set(launched_types(running.engine.pool.launcher)) == {"", "ngram-mod", OWN_LAYERS}


@pytest.mark.parametrize("types", ["ngram-mod", [], [1], [""], {}])
def test_types_that_are_not_a_list_of_names_are_refused(running, types):
    status, answer = error_of(lambda: http_json(f"{running.url}/api/guess-test", {"model": PREDICTS, "types": types}))
    assert status == 400 and "types must be a list" in answer["error"]
