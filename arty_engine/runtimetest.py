import json
import logging
import time
from dataclasses import replace
from functools import partial

from .guessahead import UNKNOWN_CARD, Guess
from .guesstest import FAILED, REQUEST_FAILURES, REQUEST_TIMEOUT_SECONDS, compared, judged, run_arm
from .model_settings import positive_number
from .runner import (CHAT_ROUTE, RUNTIME_TEST, LaunchPlan, LoadAborted, LoadError, LoadTestRefused, Runner, RunnerExited, RunnerPool,
                     ask_runner, slots_of)
from .tuning import TunedChoice

log = logging.getLogger("arty-engine.runtime-test")

ONLY_THIS_ONE = "used: the normal runtime cannot run this model"


def timed_by_clock(runner: Runner, body: dict) -> dict:
    started = time.monotonic()
    reply = json.loads(ask_runner(runner, CHAT_ROUTE, {"model": runner.name, **body}, REQUEST_TIMEOUT_SECONDS))
    seconds = time.monotonic() - started
    written = positive_number(reply["usage"]["completion_tokens"], "completion_tokens")
    return {**reply, "timings": {"predicted_n": written, "predicted_per_second": written / seconds}}


def counted_alike(rounds: list) -> list:
    return [(plain, {**extra, "speeds": {kind: speed * plain["written"][kind] / extra["written"][kind]
                                         for kind, speed in extra["speeds"].items()}}) for plain, extra in rounds]


def judged_runtime(rounds: list) -> dict:
    return judged(counted_alike(rounds), must_beat_spread=True)


def without_what_was_chosen(plan: LaunchPlan) -> LaunchPlan:
    draft_path = plan.draft_path if plan.speculative.draft else None
    return replace(plan, tuned=TunedChoice(), guess=Guess(), draft_path=draft_path)


def measured_alone(arm, normal: LaunchPlan, extra: LaunchPlan, failure: RunnerExited) -> dict:
    try:
        arm(without_what_was_chosen(normal), 0)
    except RunnerExited:
        pass
    else:
        raise LoadError(f"{normal.model.name} started on the normal runtime only the second time; measure again")
    try:
        arm(extra, 0)
    except LoadAborted:
        raise
    except (LoadError, *REQUEST_FAILURES) as error:
        log.warning("%s failed on %s too: %s", extra.model.name, extra.runtime_name, error)
        return {"helps": False, "why": FAILED}
    return {"helps": True, "why": f"{ONLY_THIS_ONE}: {failure}"}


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

    def arm(plan: LaunchPlan, run: int) -> dict:
        return run_arm(pool, plan, run, pool.estimate_mb(plan), slots_of(pool.config, extra), False, timed_by_clock)
    result = {"model": model.name, "runtime": runtime_id, "context_length": extra.ctx, "recorded": False, "interrupted": ""}
    try:
        try:
            found = compared(arm, normal, {runtime_id: extra}, judged_runtime, "on the normal runtime")[runtime_id]
        except RunnerExited as error:
            found = measured_alone(arm, normal, extra, error)
    except LoadAborted as error:
        return {**result, "interrupted": str(error)}
    pool.extras.note_measurement(runtime_id, model.name, {"identity": place, "measured_at": int(time.time()), **found})
    return {**result, **found, "recorded": True}
