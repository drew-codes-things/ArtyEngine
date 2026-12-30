import json
import logging
import time
import urllib.error
from dataclasses import replace
from functools import partial

from .guessahead import UNKNOWN_CARD, Guess
from .guesstest import FAILED, REQUEST_FAILURES, REQUEST_TIMEOUT_SECONDS, ask_together, chat, compared, judged, run_arm
from .knownanswers import (FEWEST_RIGHT, MOST_LOST, NO_ANSWER, Outcome, Question, count_right, drawn_questions, fault_in, first_fault,
                           judged_answer, lacks_tools, lost_answers)
from .model_settings import positive_number
from .runner import (CHAT_ROUTE, RUNTIME_TEST, LaunchPlan, LoadAborted, LoadError, LoadTestRefused, Runner, RunnerExited, RunnerPool,
                     ask_runner, slots_of)
from .tuning import TunedChoice

log = logging.getLogger("arty-engine.runtime-test")

ONLY_THIS_ONE = "used: the normal runtime cannot run this model"
UNDECIDED = "undecided"
ANSWER_FAILURES = (urllib.error.HTTPError, ValueError, LookupError, TypeError, AttributeError)


def ask(runner: Runner, body: dict) -> dict:
    return json.loads(ask_runner(runner, CHAT_ROUTE, {"model": runner.name, **body}, REQUEST_TIMEOUT_SECONDS))


def timed_by_clock(runner: Runner, body: dict) -> dict:
    started = time.monotonic()
    reply = ask(runner, body)
    seconds = time.monotonic() - started
    written = positive_number(reply["usage"]["completion_tokens"], "completion_tokens")
    return {**reply, "timings": {"predicted_n": written, "predicted_per_second": written / seconds}}


def ask_question(pool: RunnerPool, runner: Runner, question: Question) -> Outcome:
    body = chat(question.prompt, "thinking" in runner.plan.model.capabilities, **question.fields)
    try:
        return judged_answer(question, ask_together(pool, runner, [body], ask)[0]["choices"][0]["message"])
    except ANSWER_FAILURES as error:
        log.warning("%s on %s gave no answer that can be read: %s", runner.name, runner.plan.runtime_name, error)
        return Outcome(False, NO_ANSWER)


def ask_questions(questions: tuple, pool: RunnerPool, runner: Runner, *_) -> list[Outcome]:
    return [ask_question(pool, runner, question) for question in questions]


def spoken(said: str) -> str:
    return "".join(part for part in json.loads(said)[:2] if isinstance(part, str))


def tokens_of_the_same_size(plain: dict, extra: dict, kind: str) -> float:
    plain_size, extra_size = (len(spoken(arm["texts"][kind])) / arm["written"][kind] for arm in (plain, extra))
    return extra["speeds"][kind] * extra_size / plain_size


def counted_alike(rounds: list) -> list:
    return [(plain, {**extra, "speeds": {kind: tokens_of_the_same_size(plain, extra, kind) for kind in extra["speeds"]}})
            for plain, extra in rounds]


def fault_in_timed_texts(arms: list) -> str:
    faults = (fault_in(spoken(said), may_be_cut_off=True) for arm in arms for said in arm["texts"].values())
    return next((f"it gave {fault} to a timed question" for fault in faults if fault), "")


def in_words(asked: int, right_on_normal: int | None, right_on_extra: int) -> str:
    on_normal = "" if right_on_normal is None else f"{right_on_normal} of {asked} on the normal runtime and "
    return f"right answers: {on_normal}{right_on_extra} of {asked} on the extra one"


def judged_runtime(asked: tuple, rounds: list) -> dict:
    normal, extra = (arm["checks"] for arm in rounds[0])
    right_on_normal, right_on_extra, lost = count_right(normal), count_right(extra), lost_answers(asked, normal, extra)
    questions = {"questions": {"asked": len(asked), "right_on_normal": right_on_normal, "right_on_extra": right_on_extra, "lost": lost}}
    words = in_words(len(asked), right_on_normal, right_on_extra)
    if right_on_normal < FEWEST_RIGHT or not all(spoken(said) for plain, _ in rounds for said in plain["texts"].values()):
        return {"helps": False, UNDECIDED: True, **questions,
                "why": f"nothing decided: the normal runtime must get {FEWEST_RIGHT} right and answer every timed question; {words}"}
    problem = first_fault(asked, extra, lacks_tools(asked, normal)) or fault_in_timed_texts([arm for _, arm in rounds])
    if not problem and len(lost) > MOST_LOST:
        problem = f"it missed {len(lost)} answers the normal runtime got right, and {MOST_LOST} are allowed"
    if problem:
        return {"helps": False, "why": f"not used: {problem}; {words}", **questions}
    found = judged(counted_alike(rounds), must_beat_spread=True, must_be_same=False)
    return {**found, "why": f"{found['why']}; {words}", **questions}


def judged_alone(asked: tuple, measured: dict, model, failure: RunnerExited) -> dict:
    extra = measured["checks"]
    right = count_right(extra)
    problem = first_fault(asked, extra, "tools" not in model.capabilities) or fault_in_timed_texts([measured])
    if not problem and right < FEWEST_RIGHT:
        problem = f"it must get {FEWEST_RIGHT} right"
    why = f"not used: {problem}" if problem else f"{ONLY_THIS_ONE}: {failure}"
    return {"helps": not problem, "why": f"{why}; {in_words(len(asked), None, right)}",
            "questions": {"asked": len(asked), "right_on_normal": None, "right_on_extra": right, "lost": []}}


def without_what_was_chosen(plan: LaunchPlan) -> LaunchPlan:
    draft_path = plan.draft_path if plan.speculative.draft else None
    return replace(plan, tuned=TunedChoice(), guess=Guess(), draft_path=draft_path)


def measured_alone(asked: tuple, arm, normal: LaunchPlan, extra: LaunchPlan, failure: RunnerExited) -> dict:
    try:
        arm(without_what_was_chosen(normal), 0)
    except RunnerExited:
        pass
    else:
        raise LoadError(f"{normal.model.name} started on the normal runtime only the second time; measure again")
    try:
        measured = arm(extra, 0)
    except LoadAborted:
        raise
    except (LoadError, *REQUEST_FAILURES) as error:
        log.warning("%s failed on %s too: %s", extra.model.name, extra.runtime_name, error)
        return {"helps": False, "why": FAILED}
    return judged_alone(asked, measured, extra.model, failure)


def measure(pool: RunnerPool, model, runtime_id) -> dict:
    pool.extras.check_usable(runtime_id, model)
    with pool._test_turn(RUNTIME_TEST, partial(pool.prepare_guess_test, model)):
        return _measure(pool, model, runtime_id)


def _measure(pool: RunnerPool, model, runtime_id: str) -> dict:
    extra = pool.plan_on(runtime_id, model, None)
    normal = pool.plan_on(pool.normal_runtime_of(model), model, extra.ctx)
    pool._check_chosen_cards(normal)
    place = pool.measured_place(extra)
    normal = pool._on_installed_runtime(normal)
    if place is None:
        raise LoadTestRefused(f"there is nothing to measure for {model.name}: {UNKNOWN_CARD}")
    if pool._would_use_workers(normal):
        raise LoadTestRefused(f"there is nothing to measure for {model.name}: it is spread over rpc workers")
    pool._unload_everything_idle(RUNTIME_TEST, normal)
    normal = pool.as_it_would_load(normal)
    asked = drawn_questions()

    def arm(plan: LaunchPlan, run: int) -> dict:
        return run_arm(pool, plan, run, pool.estimate_mb(plan), slots_of(pool.config, extra), False, timed_by_clock,
                       partial(ask_questions, asked))
    result = {"model": model.name, "runtime": runtime_id, "context_length": extra.ctx, "recorded": False, "interrupted": ""}
    try:
        try:
            found = compared(arm, normal, {runtime_id: extra}, partial(judged_runtime, asked), "on the normal runtime")[runtime_id]
        except RunnerExited as error:
            found = measured_alone(asked, arm, normal, extra, error)
    except LoadAborted as error:
        return {**result, "interrupted": str(error)}
    if found.pop(UNDECIDED, False):
        return {**result, **found}
    pool.extras.note_measurement(runtime_id, model.name, {"identity": place, "measured_at": int(time.time()), **found})
    return {**result, **found, "recorded": True}
