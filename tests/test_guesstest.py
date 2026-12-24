import random
import re
import threading
from contextlib import suppress

import pytest

from arty_engine import guesstest
from arty_engine.runner import LoadError, LoadTestRefused
from engine_harness import RunningEngine, error_of, http_json
from fake_runner import FakeProcess
from test_guessahead import (GUESSING, HELP, HELP_WITHOUT_LOOKUP, MODEL, Answers, GuessingLauncher, fake_runtimes_that_stop_at_once,
                             fake_the_machine, load, make_pool, measured, move_the_runtime, runtime_binary)

NAMED_RELEASE = "runtime-b2-linux-x64"
CARD_MB = {False: 1000, True: 1200}
LONGEST_SHARED_RUN = 9
TRIALS = 3000

pytestmark = pytest.mark.usefixtures("fake_runtimes_that_stop_at_once")


def with_speed(speed_of):
    def changed(guessing, asked, reply):
        reply["json"]["timings"]["predicted_per_second"] = speed_of(guessing, asked)
        return reply
    return Answers(changed_reply=changed)


def launches(launcher):
    return [GUESSING in process.arguments for process in launcher.launched]


def prompts_of(process):
    return [request["body"]["messages"][0]["content"] for request in process.server.requests]


def pieces(prompt):
    words = re.findall(r"\w+|[^\w\s]", prompt.partition("\n\n")[2])
    return {tuple(words[start:start + LONGEST_SHARED_RUN + 1]) for start in range(len(words) - LONGEST_SHARED_RUN)}


def test_a_pool_that_remembers_earlier_prompts_is_not_a_gain(tmp_path):
    pool, launcher = make_pool(tmp_path, with_speed(lambda guessing, asked: 30.0 if guessing and asked.count(asked[-1]) > 1 else 10.0))
    result = measured(pool)
    assert not result["helps"] and result["kinds"]["code edit"]["gain"] == 0
    assert GUESSING not in load(pool, launcher)[0]


@pytest.mark.parametrize("written, fewest", [(lambda guessing, asked: 1 if guessing and len(asked) == 2 else 90, 1), (lambda guessing, asked: None, None)])
def test_the_shortest_answer_behind_every_speed_is_told(tmp_path, written, fewest):
    def changed(guessing, asked, reply):
        reply["json"]["timings"]["predicted_n"] = written(guessing, asked)
        return reply
    counted = measured(make_pool(tmp_path, Answers(changed_reply=changed))[0])["fewest_tokens"]
    assert set(counted) == set(guesstest.KIND_PROMPTS) and counted["code edit"] == fewest


def test_every_run_has_its_own_prompt_of_the_same_length_and_kind():
    for kind in guesstest.KIND_PROMPTS:
        prompts = [guesstest.prompt_for(kind, run) for run in range(guesstest.TOGETHER_RUN + 1)]
        assert len(set(prompts)) == len(prompts) and len({len(prompt) for prompt in prompts}) == 1
        assert len({" ".join(prompt.split()[:2]) for prompt in prompts}) == 1
        material = [pieces(prompt) for prompt in prompts]
        assert not any(one & other for position, one in enumerate(material) for other in material[:position])


def test_the_runs_alternate_and_no_runtime_sees_a_prompt_twice(tmp_path):
    pool, launcher = make_pool(tmp_path, parallel=2)
    measured(pool)
    assert launches(launcher) == [False, True] * 6
    asked = [prompts_of(process) for process in launcher.launched]
    assert all(len(set(prompts)) == len(prompts) for prompts in asked)
    assert [len(prompts) for prompts in asked[2:]] == [4] * 10
    plain, guessed = asked[::2], asked[1::2]
    assert [sorted(prompts) for prompts in plain] == [sorted(prompts) for prompts in guessed]
    assert len({prompt for prompts in plain for prompt in prompts[:4]}) == 24


def test_the_first_run_of_each_runtime_is_thrown_away(tmp_path):
    pool, _ = make_pool(tmp_path, with_speed(lambda guessing, asked: 90.0 if guessing and len(asked) == 1 else 10.0))
    result = measured(pool)
    assert not result["helps"] and {found["with_tokens_per_second"] for found in result["kinds"].values()} == {10.0}


def test_one_odd_run_in_each_measurement_does_not_decide(tmp_path):
    odd = [guesstest.prompt_for("code edit", run) for run in (1, 4)]
    pool, _ = make_pool(tmp_path, with_speed(lambda guessing, asked: 90.0 if guessing and asked[-1] in odd else 10.0))
    result = measured(pool)
    assert not result["helps"] and result["kinds"]["code edit"]["gain"] == 0


def test_a_gain_in_only_one_of_the_two_measurements_does_not_decide(tmp_path):
    first = [guesstest.prompt_for("code edit", run) for run in range(3)]
    pool, _ = make_pool(tmp_path, with_speed(lambda guessing, asked: 30.0 if guessing and asked[-1] in first else 10.0))
    result = measured(pool)
    assert [gains["code edit"] for gains in result["measurements"]] == [2.0, 0.0]
    assert not result["helps"] and "each of 2 measurements" in result["why"]


def test_a_gain_just_under_the_limit_is_not_used(tmp_path):
    result = measured(make_pool(tmp_path, Answers(with_guessing=10.96))[0])
    assert result["kinds"]["code edit"]["gain"] == 0.096 and not result["helps"]


def noisy_arm(chance):
    kinds = dict.fromkeys(guesstest.KIND_PROMPTS, 1)
    return {"speeds": {kind: chance.gauss(50, 2.5) for kind in kinds}, "texts": kinds, "drafted": kinds, "accepted": kinds,
            "checks": {}, "card_mb": None, "ram_mb": None}


def test_noise_of_five_percent_is_taken_for_a_gain_in_under_half_a_percent():
    chance = random.Random(1)
    wrong = sum(guesstest.judged([(noisy_arm(chance), noisy_arm(chance)) for _ in range(guesstest.ALL_RUNS)])["helps"]
                for _ in range(TRIALS))
    assert wrong / TRIALS < 0.005


@pytest.mark.parametrize("start, changed, named", [
    ("What is the weather", {"tool_calls": [{"function": {"name": "get_weather", "arguments": "{}"}}]}, "tool calls"),
    ("What is 17", {"reasoning_content": "another thought"}, "thinking"),
])
def test_another_tool_call_or_thought_refuses_auto(tmp_path, start, changed, named):
    def answer(guessing, asked, reply):
        if guessing and asked[-1].startswith(start):
            reply["json"]["choices"][0]["message"].update(changed)
        return reply
    assert measured(make_pool(tmp_path, Answers(changed_reply=answer))[0])["differs"] == [named]


def test_a_check_that_fails_both_ways_refuses_auto(tmp_path):
    def answer(guessing, asked, reply):
        return {"error": "no grammar here"} if asked[-1].startswith("List some fruit") else reply
    result = measured(make_pool(tmp_path, Answers(changed_reply=answer))[0])
    assert result["differs"] == ["grammar"] and not result["helps"]


def test_a_runtime_that_fails_without_guessing_records_nothing(tmp_path):
    pool, _ = make_pool(tmp_path, Answers(changed_reply=lambda guessing, asked, reply: reply if guessing else {"error": "broken"}))
    with pytest.raises(LoadError, match="without guessing"):
        measured(pool)
    assert pool.guesses.records.all() == {}


class FailingToGuess(GuessingLauncher):
    def __call__(self, arguments, **kwargs):
        if GUESSING not in arguments:
            return super().__call__(arguments, **kwargs)
        return FakeProcess(arguments, {}, fail=True)


def test_a_runtime_that_fails_with_guessing_is_remembered_as_no_help(tmp_path):
    pool, launcher = make_pool(tmp_path)
    pool.launcher = FailingToGuess(Answers())
    result = measured(pool)
    assert result["recorded"] and not result["helps"] and "the runtime failed with it" in result["why"]
    pool.launcher = launcher
    arguments, guess = load(pool, launcher)
    assert GUESSING not in arguments and "the runtime failed with it" in guess.why


def test_extra_memory_is_what_guessing_adds(tmp_path, monkeypatch):
    pool, launcher = make_pool(tmp_path)
    used = lambda: {process.pid: CARD_MB[GUESSING in process.arguments] for process in launcher.launched}
    pool.process_memory = used
    monkeypatch.setattr(guesstest, "own_memory_mb", lambda pid: used()[pid] // 10)
    result = measured(pool)
    assert (result["extra_card_mb"], result["extra_ram_mb"]) == (200, 20)


@pytest.mark.parametrize("asked, timed", [({}, False), ({"thinking": True}, True)])
def test_thinking_is_timed_beside_a_lookup_only_when_asked_for(tmp_path, asked, timed):
    running = RunningEngine(tmp_path, {}, runner_binary=str(runtime_binary(tmp_path)), auto_ctx=False)
    try:
        fake_the_machine(running.engine.pool)
        running.engine.pool.launcher = GuessingLauncher(Answers())
        found = http_json(f"{running.url}/api/guess-test", {"model": MODEL, **asked})
        assert (guesstest.THINKING in found["kinds"]) is timed
    finally:
        running.close()


def test_a_wish_for_thinking_that_is_no_switch_is_refused(tmp_path):
    running = RunningEngine(tmp_path, {})
    try:
        status, answer = error_of(lambda: http_json(f"{running.url}/api/guess-test", {"model": MODEL, "thinking": "yes"}))
        assert status == 400 and "thinking must be true or false" in answer["error"]
    finally:
        running.close()


def test_only_one_test_runs_at_a_time(tmp_path):
    pool, launcher = make_pool(tmp_path)
    with pool.test_lock, pytest.raises(LoadTestRefused, match="already running"):
        measured(pool)
    seen = []

    def answer(guessing, asked, reply):
        if not seen:
            seen.append(pool.test_lock.locked())
        return reply
    pool.launcher.answers.changed_reply = answer
    measured(pool)
    assert seen == [True] and not pool.test_lock.locked()


@pytest.mark.time_limit(30)
def test_unloading_the_model_stops_its_measurement(tmp_path):
    def answer(guessing, asked, reply):
        if asked[-1].startswith("What is 17"):
            pool.unload(MODEL)
        return reply
    pool, launcher = make_pool(tmp_path, Answers(changed_reply=answer))
    result = measured(pool)
    assert "was unloaded" in result["interrupted"] and not result["recorded"] and len(launcher.launched) == 1
    assert pool.guesses.records.all() == {} and not pool.loading


def test_a_model_spread_over_rpc_workers_is_not_measured(tmp_path):
    pool, launcher = make_pool(tmp_path, rpc_workers=["127.0.0.1:9"], model_settings={MODEL: {"rpc": "always"}})
    with pytest.raises(LoadTestRefused, match="rpc workers"):
        measured(pool)
    assert not launcher.launched


def test_a_named_runtime_is_the_one_measured(tmp_path):
    folder = runtime_binary(tmp_path).parent / NAMED_RELEASE
    folder.mkdir()
    named = folder / "arty-runtime-server"
    named.write_text("another runtime")
    named.chmod(0o755)
    choices = {"named_runtimes": {"second": {"runner_binary": str(folder)}}, "model_settings": {MODEL: {"runtime": "second"}}}
    pool, launcher = make_pool(tmp_path, **choices)
    helps_read = []
    pool.guesses.read_help = lambda binary, folders: helps_read.append(binary) or HELP
    assert measured(pool)["helps"]
    assert {process.arguments[0] for process in launcher.launched} == {str(named)} == set(helps_read)
    assert GUESSING in load(pool, launcher)[0]


def test_nothing_is_measured_when_the_card_or_the_runtime_cannot_be_told(tmp_path):
    pool, launcher = make_pool(tmp_path)
    fake_the_machine(pool, cards=())
    with pytest.raises(LoadTestRefused, match="card"):
        measured(pool)
    move_the_runtime(pool)
    with pytest.raises(LoadTestRefused, match="not installed"):
        measured(pool)
    assert not launcher.launched


def test_a_help_that_cannot_be_read_refuses_and_the_next_test_reads_it_again(tmp_path):
    pool, launcher = make_pool(tmp_path)
    read_help = pool.guesses.read_help

    def no_help(binary, folders):
        raise OSError("no help")
    pool.guesses.read_help = no_help
    with pytest.raises(LoadTestRefused, match="could not be read"):
        measured(pool)
    pool.guesses.read_help = read_help
    assert not launcher.launched and measured(pool)["recorded"]


@pytest.mark.time_limit(20)
def test_a_request_is_served_while_the_test_reads_the_help(tmp_path):
    pool, launcher = make_pool(tmp_path)
    reading, may_finish = threading.Event(), threading.Event()

    def slow_help(binary, folders):
        reading.set()
        may_finish.wait(15)
        return HELP_WITHOUT_LOOKUP
    pool.guesses.read_help = slow_help
    served = threading.Event()

    def measure_quietly():
        with suppress(LoadTestRefused):
            measured(pool)
    testing = threading.Thread(target=measure_quietly, daemon=True)
    testing.start()
    assert reading.wait(5)
    asking = threading.Thread(target=lambda: load(pool, launcher) and served.set(), daemon=True)
    asking.start()
    assert served.wait(5)
    may_finish.set()
    testing.join(5)


def test_a_new_measurement_replaces_the_reason_in_the_status(tmp_path):
    pool, launcher = make_pool(tmp_path)
    load(pool, launcher)
    assert pool.guesses.describe()[MODEL]["why"].startswith("not measured")
    measured(pool)
    assert pool.guesses.describe()[MODEL]["why"] == "decided at the next start"


def test_the_trainer_is_told_about_a_measurement(tmp_path):
    running = RunningEngine(tmp_path, {}, runner_binary=str(runtime_binary(tmp_path)), auto_ctx=False)
    calls = []
    try:
        fake_the_machine(running.engine.pool, HELP_WITHOUT_LOOKUP)
        running.engine.trainer.busy = lambda request_id: calls.append("busy")
        running.engine.trainer.done = lambda request_id: calls.append("done")
        assert error_of(lambda: http_json(f"{running.url}/api/guess-test", {"model": MODEL}))[0] == 409
        assert calls == ["busy", "done"]
    finally:
        running.close()
