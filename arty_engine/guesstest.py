import argparse
import json
import logging
import math
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import replace
from functools import partial
from http.client import HTTPException
from pathlib import Path

from .config import SpeculativeSettings, load_config
from .guessahead import (AUTO, DRAFTER_PREFIX, NO_GUESSES, NO_ROOM_FOR_BOTH, NOT_FOR_THE_PROCESSOR, READS_PICTURES, RESTS_WHILE_THINKING,
                         SPECULATIVE_WINS, UNKNOWN_CARD, Guess, needs_draft_model, without_hand_set)
from .keys import client_headers
from .rename import error_text
from .runner import GUESS_TEST, LaunchPlan, LoadAborted, LoadError, LoadTestRefused, Runner, RunnerPool, slots_of

log = logging.getLogger("arty-engine.guess-test")

SEED = 7
ANSWER_TOKENS = 160
MEASUREMENTS = 2
RUNS_PER_MEASUREMENT = 3
ALL_RUNS = MEASUREMENTS * RUNS_PER_MEASUREMENT
WORTHWHILE_GAIN = 0.10
ACCEPTABLE_LOSS = 0.03
ABANDON_CHECK_SECONDS = 0.05
REQUEST_TIMEOUT_SECONDS = 120
WHOLE_TEST_TIMEOUT_SECONDS = 7200
PROCESS_STATUS = "/proc/{pid}/status"
RESIDENT_OWN_MEMORY = "RssAnon:"

WORDS = """apple beach cabin daisy eagle flute grape honey ivory jewel kayak lemon mango night olive piano queen river sugar tiger
uncle wagon yacht zebra amber bread cedar delta ember field ghost hotel inlet jelly knife linen maple north ocean pearl quilt
robin stone tulip urban vapor wheat youth acorn bacon coral dairy earth forge giant heart igloo judge koala melon novel onion
pasta radio salad""".split()
WORDS_PER_PROMPT = 12
WORDS_BETWEEN_PROMPTS = 5
CODE = """Rename the variable {0} to {1} in this code and return the whole code.

def {2}_{3}({4}):
    {0} = 0
    for {5} in {4}:
        {0} = {0} + {5}.{6} * {5}.{7}
    return {0}


def {8}_{9}({4}):
    {0} = 1
    for {10} in {4}:
        {0} = {0} * {10}.{11}
    return {0}
"""
TEXT = """Rewrite this paragraph in the past tense and return the whole paragraph.

The {0} van leaves the {1} gate at seven. The driver checks the {2} load, reads the {3} sheet and signs for the {4} box. \
Orders to the {5} shops go first, because {6} shops open early, and orders to the {7} homes follow. The {8} van returns at \
four, the {9} crew cleans it and the {10} clerk files the {11} sheet."""
CHAT = "Suggest what to cook for a {0} party and a {1} evening, and say why the {2} guests will like it."
KIND_PROMPTS = {"code edit": CODE, "text rewrite": TEXT, "free chat": CHAT}
THROWN_AWAY_KIND = "code edit"
THINKING, THINKING_AT_REST = "thinking", "thinking without guesses"
PUZZLE = "Work out in which order a {0}, a {1} and a {2} cross a river in a boat for two, and check every crossing."
ONLY_COMPARED = "only compared, nothing is switched on"
WITHOUT_PICTURES = "only text answers were measured, pictures were not"
NO_TYPE_FOR_A_DRAFT = "none of the types compared uses a draft model"
FAILED = "not used: the runtime failed with it; the engine log has the details"
TOGETHER_RUN = 2 * ALL_RUNS
SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
          "required": ["city", "days"], "additionalProperties": False}
GRAMMAR = 'root ::= item (", " item)*\nitem ::= "apple" | "pear"'
WEATHER_TOOL = {"type": "function", "function": {"name": "get_weather", "description": "Read the weather of a city",
                                                 "parameters": {"type": "object", "required": ["city"],
                                                                "properties": {"city": {"type": "string"}}}}}
REQUEST_FAILURES = (urllib.error.URLError, OSError, ValueError, LookupError, TypeError, AttributeError, HTTPException)


def filled(prompt: str, run: int) -> str:
    start = run * WORDS_BETWEEN_PROMPTS
    return prompt.format(*[WORDS[(start + position) % len(WORDS)] for position in range(WORDS_PER_PROMPT)])


def prompt_for(kind: str, run: int) -> str:
    return filled(KIND_PROMPTS[kind], run)


def thinking_chats(run: int) -> dict:
    thinks = {"chat_template_kwargs": {"enable_thinking": True}}
    return {THINKING: chat(filled(PUZZLE, run), True, **thinks),
            THINKING_AT_REST: chat(filled(PUZZLE, ALL_RUNS + run), True, **thinks, **NO_GUESSES)}


def chat(prompt: str, thinks: bool, **extra) -> dict:
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "seed": SEED, "max_tokens": ANSWER_TOKENS,
            "cache_prompt": False, "stream": False, **extra}
    if thinks:
        body.setdefault("chat_template_kwargs", {"enable_thinking": False})
    return body


def feature_checks(capabilities: list) -> dict:
    thinks = "thinking" in capabilities
    checks = {
        "structured answers": chat("Name a city and a number of days to stay there.", thinks,
                                   response_format={"type": "json_schema",
                                                    "json_schema": {"name": "response", "schema": SCHEMA}}),
        "grammar": chat("List some fruit.", thinks, grammar=GRAMMAR),
    }
    if "tools" in capabilities:
        checks["tool calls"] = chat("What is the weather in Paris? Use the tool.", thinks, tools=[WEATHER_TOOL])
    if thinks:
        checks["thinking"] = chat("What is 17 times 23?", thinks, chat_template_kwargs={"enable_thinking": True})
    return checks


def said(reply: dict) -> str:
    message = reply["choices"][0]["message"]
    calls = [call.get("function") for call in message.get("tool_calls") or []]
    return json.dumps([message.get("content"), message.get("reasoning_content"), calls], sort_keys=True)


def post(runner: Runner, body: dict) -> dict:
    request = urllib.request.Request(f"{runner.base_url}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers=runner.headers, method="POST")
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        return json.loads(response.read())


def ask_together(pool: RunnerPool, runner: Runner, bodies: list, send=post) -> list:
    replies: list = [None] * len(bodies)

    def ask(position: int) -> None:
        try:
            replies[position] = send(runner, bodies[position])
        except REQUEST_FAILURES as error:
            replies[position] = error

    asking = [threading.Thread(target=ask, args=(position,), daemon=True) for position in range(len(bodies))]
    for thread in asking:
        thread.start()
    for thread in asking:
        while thread.is_alive():
            pool._check_abandoned(runner)
            thread.join(ABANDON_CHECK_SECONDS)
    pool._check_abandoned(runner)
    for reply in replies:
        if isinstance(reply, Exception):
            raise reply
    return replies


def own_memory_mb(pid: int) -> int | None:
    try:
        lines = Path(PROCESS_STATUS.format(pid=pid)).read_text().splitlines()
        return next(int(line.split()[1]) // 1024 for line in lines if line.startswith(RESIDENT_OWN_MEMORY))
    except (OSError, ValueError, IndexError, StopIteration):
        return None


def run_arm(pool: RunnerPool, plan, run: int, estimate: int, slots: int, times_thinking: bool, send=post, check=None) -> dict:
    thinks = "thinking" in plan.model.capabilities
    with pool._test_runner(plan, estimate) as runner:
        ask_together(pool, runner, [chat(prompt_for(THROWN_AWAY_KIND, ALL_RUNS + run), thinks)], send)
        chats = {kind: chat(prompt_for(kind, run), thinks) for kind in KIND_PROMPTS}
        if thinks and times_thinking:
            chats.update(thinking_chats(run))
        replies = {kind: ask_together(pool, runner, [body], send)[0] for kind, body in chats.items()}
        timings = {kind: reply["timings"] for kind, reply in replies.items()}
        measured = {"speeds": {kind: found["predicted_per_second"] for kind, found in timings.items()},
                    "drafted": {kind: found.get("draft_n", 0) for kind, found in timings.items()},
                    "accepted": {kind: found.get("draft_n_accepted", 0) for kind, found in timings.items()},
                    "written": {kind: found.get("predicted_n") for kind, found in timings.items()},
                    "texts": {kind: said(reply) for kind, reply in replies.items()}}
        checks = (check or run_checks)(pool, runner, slots, send) if run == 0 else {}
        return {**measured, "checks": checks, "card_mb": runner.vram_mb() or None, "ram_mb": own_memory_mb(runner.process.pid)}


def run_checks(pool: RunnerPool, runner: Runner, slots: int, send) -> dict:
    capabilities = runner.plan.model.capabilities
    asked = {name: [body] for name, body in feature_checks(capabilities).items()}
    if slots > 1:
        asked["several slots"] = [chat(prompt_for(kind, TOGETHER_RUN), "thinking" in capabilities)
                                  for kind in list(KIND_PROMPTS)[:slots]]
    return {name: answers_or_none(pool, runner, bodies, send) for name, bodies in asked.items()}


def answers_or_none(pool: RunnerPool, runner: Runner, bodies: list, send) -> list | None:
    try:
        return [said(reply) for reply in ask_together(pool, runner, bodies, send)]
    except REQUEST_FAILURES as error:
        log.warning("a check of %s failed: %s", runner.name, error)
        return None


def difference(rounds: list, kinds: list) -> list[str]:
    differing = [kind for kind in kinds if any(plain["texts"][kind] != guessed["texts"][kind] for plain, guessed in rounds)]
    plain, guessed = rounds[0]
    return differing + [name for name, without in plain["checks"].items()
                        if without is None or guessed["checks"].get(name) != without]


def typical_speeds(rounds: list, kind: str) -> tuple[float, float]:
    without, with_guessing = zip(*[(plain["speeds"][kind], guessed["speeds"][kind]) for plain, guessed in rounds])
    return statistics.median(without), statistics.median(with_guessing)


def spread_of(rounds: list, kind: str) -> float:
    arms = [[arm["speeds"][kind] for arm in arms] for arms in zip(*rounds)]
    return round(max((max(speeds) - min(speeds)) / (statistics.median(speeds) or math.inf) for speeds in arms), 4)


def gain_of(rounds: list, kind: str) -> float:
    without, with_guessing = typical_speeds(rounds, kind)
    return round(with_guessing / without - 1, 4) if without else 0.0


def difference_in_memory(without: int | None, with_guessing: int | None) -> int | None:
    return None if without is None or with_guessing is None else with_guessing - without


def drafts_of(rounds: list, kind: str) -> int:
    return sum(guessed["drafted"][kind] for _, guessed in rounds)


def fewest_tokens(rounds: list, kind: str) -> int | None:
    counts = [arm.get("written", {}).get(kind) for both in rounds for arm in both]
    return None if None in counts else min(counts)


def is_better_at_rest_while_thinking(rounds: list) -> bool:
    if THINKING not in rounds[0][0]["texts"] or gain_of(rounds, THINKING) >= -ACCEPTABLE_LOSS:
        return False
    rest_works = drafts_of(rounds, THINKING) > 0 and drafts_of(rounds, THINKING_AT_REST) == 0
    return rest_works and gain_of(rounds, THINKING_AT_REST) >= -ACCEPTABLE_LOSS


def judged(rounds: list, must_beat_spread: bool = False, must_be_same: bool = True) -> dict:
    kinds = {}
    rests = is_better_at_rest_while_thinking(rounds)
    shown = [kind for kind in rounds[0][0]["texts"] if rests or kind != THINKING_AT_REST]
    served = [kind for kind in shown if not (rests and kind == THINKING)]
    for kind in shown:
        without, with_guessing = typical_speeds(rounds, kind)
        drafted, accepted = drafts_of(rounds, kind), sum(guessed["accepted"][kind] for _, guessed in rounds)
        kinds[kind] = {"without_tokens_per_second": round(without, 2), "with_tokens_per_second": round(with_guessing, 2),
                       "gain": gain_of(rounds, kind), "accepted_share": round(accepted / drafted, 4) if drafted else None,
                       **({"spread": spread_of(rounds, kind)} if must_beat_spread else {})}
    measurements = [{kind: gain_of(rounds[start:start + RUNS_PER_MEASUREMENT], kind) for kind in shown}
                    for start in range(0, len(rounds), RUNS_PER_MEASUREMENT)]
    gains_every_time = any(all(gains[kind] >= WORTHWHILE_GAIN for gains in measurements)
                           and kinds[kind]["gain"] > kinds[kind].get("spread", 0) for kind in served)
    differing = difference(rounds, shown) if must_be_same else []
    helps = not differing and gains_every_time and min(kinds[kind]["gain"] for kind in served) >= -ACCEPTABLE_LOSS
    listed = ", ".join(f"{kind} {found['gain']:+.0%}" for kind, found in kinds.items())
    if differing:
        why = f"not used: the answers at temperature 0 were not the same or failed for {', '.join(differing)}"
    elif helps:
        why = f"used: measured {listed}{'; it rests in chats that think' if rests else ''}"
    else:
        why = (f"not used: measured {listed}; it needs +{WORTHWHILE_GAIN:.0%} in one kind in each of {MEASUREMENTS} measurements "
               f"and no loss over {ACCEPTABLE_LOSS:.0%} in another"
               f"{', and a gain above the spread of the runs' if must_beat_spread else ''}")
    plain, guessed = rounds[0]
    return {"kinds": kinds, "fewest_tokens": {kind: fewest_tokens(rounds, kind) for kind in shown}, "measurements": measurements,
            **({"same_text": not differing, "differs": differing} if must_be_same else {}), "helps": helps, "why": why, RESTS_WHILE_THINKING: rests,
            "extra_card_mb": difference_in_memory(plain["card_mb"], guessed["card_mb"]),
            "extra_ram_mb": difference_in_memory(plain["ram_mb"], guessed["ram_mb"])}


def checked_types(value) -> list | None:
    if value is None or (isinstance(value, list) and value and all(isinstance(name, str) and name for name in value)):
        return value
    raise ValueError("types must be a list of the types to compare, by the names the runtime's help lists")


def checked_thinking(value) -> bool:
    if not isinstance(value, bool):
        raise ValueError("thinking must be true or false")
    return value


def with_draft(pool: RunnerPool, plan: LaunchPlan, draft) -> LaunchPlan:
    name = plan.model.name
    read = lambda plan: pool.free_memory_for(name, plan.settings, plan.cpu_only)
    paired = replace(plan, guess=Guess(draft=draft.name, draft_path=draft.model_path), draft_path=draft.model_path)
    if draft.name == name or draft.is_embedding:
        obstacle = f"{draft.name} cannot guess for it"
    elif plan.speculative.enabled:
        obstacle = SPECULATIVE_WINS
    elif pool.extras.is_extra(plan.runtime_name):
        obstacle = f"it runs on {plan.runtime_name}, and only the normal runtime takes a draft model"
    elif plan.cpu_only:
        obstacle = NOT_FOR_THE_PROCESSOR
    else:
        obstacle = "" if pool.has_room_for_both(paired, read) else NO_ROOM_FOR_BOTH
    if obstacle:
        raise LoadTestRefused(f"there is nothing to measure for {name}: {obstacle}")
    return paired


def measure(pool: RunnerPool, model, types: list | None = None, times_thinking: bool = False, draft=None) -> dict:
    with pool._test_turn(GUESS_TEST, partial(pool.prepare_guess_test, model)):
        return _measure(pool, model, types, times_thinking, draft)


def _measure(pool: RunnerPool, model, types: list | None, times_thinking: bool, draft) -> dict:
    plan = pool.plan(model, None)
    pool._check_chosen_cards(plan)
    plan = pool._on_installed_runtime(plan)
    left_off = pool.guesses.ruled_out(plan, AUTO, pool.resolve_name)
    plan = replace(plan, extra_args=without_hand_set(plan.extra_args))
    alone = plan
    plan = with_draft(pool, plan, draft) if draft else plan
    lookups, problem = pool.guesses.types_to_compare(plan, types)
    if draft and not problem and not any(needs_draft_model(lookup.value) for lookup in lookups):
        problem = NO_TYPE_FOR_A_DRAFT
    identity = None if problem else pool.guesses.identity(alone, draft)
    if identity is None:
        raise LoadTestRefused(f"there is nothing to measure for {model.name}: {problem or UNKNOWN_CARD}")
    if pool._would_use_workers(plan):
        raise LoadTestRefused(f"there is nothing to measure for {model.name}: it is spread over rpc workers")
    pool._unload_everything_idle(GUESS_TEST, plan)
    estimate = pool.estimate_mb(plan)
    plan = replace(plan, thread_choice=pool._thread_choice(plan))
    slots = slots_of(pool.config, plan)
    arm = partial(run_arm, pool, estimate=estimate, slots=slots,
                  times_thinking=times_thinking or any(lookup.value.startswith(DRAFTER_PREFIX) for lookup in lookups))
    result = {"model": model.name, "runtime_arguments": list(lookups[0].arguments), "recorded": False, "interrupted": "",
              "note": WITHOUT_PICTURES if READS_PICTURES in model.capabilities else ""}
    without = replace(plan, speculative=SpeculativeSettings(), draft_path=None, guess=Guess())
    try:
        by_type = compared(arm, without, {lookup.value: with_type(plan, without, lookup) for lookup in lookups},
                           partial(judged, must_beat_spread=draft is not None))
    except LoadAborted as error:
        return {**result, "interrupted": str(error)}
    best = max(lookups, key=lambda lookup: worth_of(by_type[lookup.value]))
    found = {**by_type[best.value], "types": by_type}
    result["runtime_arguments"] = list(best.arguments)
    if left_off:
        return {**result, **found, "helps": False, "why": f"{ONLY_COMPARED}: {left_off}"}
    if draft and needs_draft_model(best.value):
        found["draft"] = draft.name
    pool.guesses.note_measurement(model.name, {"identity": identity, "arguments": list(best.arguments),
                                               "measured_at": int(time.time()), **found})
    return {**result, **found, "recorded": True}


def with_type(plan: LaunchPlan, without: LaunchPlan, lookup) -> LaunchPlan:
    guess = Guess(arguments=lookup.arguments)
    if needs_draft_model(lookup.value):
        guess = replace(guess, draft=plan.guess.draft, draft_path=plan.guess.draft_path)
        return replace(plan, speculative=replace(plan.speculative, spec_type=""), guess=guess)
    return replace(without, guess=guess)


def worth_of(found: dict) -> tuple[bool, float]:
    gains = [measured["gain"] for kind, measured in found.get("kinds", {}).items()
             if not (kind == THINKING and found[RESTS_WHILE_THINKING])]
    return found["helps"], sum(gains) / len(gains) if gains else -math.inf


def compared(arm, without: LaunchPlan, with_types: dict[str, LaunchPlan], judge=judged,
             first_arm: str = "without guessing") -> dict[str, dict]:
    name = without.model.name
    rounds: dict[str, list] = {kind: [] for kind in with_types}
    failed: dict[str, dict] = {}
    for run in range(ALL_RUNS):
        try:
            plain = arm(without, run)
        except REQUEST_FAILURES as error:
            raise LoadError(f"{name} could not be measured {first_arm}: {error}") from error
        for kind in [kind for kind in with_types if kind not in failed]:
            try:
                rounds[kind].append((plain, arm(with_types[kind], run)))
            except LoadAborted:
                raise
            except (LoadError, *REQUEST_FAILURES) as error:
                log.warning("measuring %s with %s failed: %s", name, kind, error)
                failed[kind] = {"helps": False, "why": FAILED}
        if len(failed) == len(with_types):
            break
    return {kind: failed.get(kind) or judge(rounds[kind]) for kind in with_types}


def measured(base_url: str, model: str, types: list | None = None, times_thinking: bool = False, draft: str = "") -> dict:
    asked = {"model": model, **({"types": types} if types else {}), **({"thinking": True} if times_thinking else {}),
             **({"draft": draft} if draft else {})}
    request = urllib.request.Request(f"{base_url.rstrip('/')}/api/guess-test", data=json.dumps(asked).encode(),
                                     headers=client_headers(), method="POST")
    with urllib.request.urlopen(request, timeout=WHOLE_TEST_TIMEOUT_SECONDS) as response:
        return json.loads(response.read())


def report(answer: dict) -> None:
    if answer["interrupted"]:
        print(f"{answer['model']}: stopped, nothing was recorded: {answer['interrupted']}")
        return
    print(f"{answer['model']}: {answer['why']}")
    if answer.get("note"):
        print(f"  {answer['note']}")
    if len(answer.get("types") or {}) > 1:
        for name, found in answer["types"].items():
            print(f"  {name}: {found['why']}")
        print(f"  the best of these was {answer['runtime_arguments'][-1]}:")
    for kind, found in (answer.get("kinds") or {}).items():
        share = "no guesses made" if found["accepted_share"] is None else f"{found['accepted_share']:.0%} of guesses accepted"
        print(f"  {kind}: {found['without_tokens_per_second']} tokens/s without, {found['with_tokens_per_second']} with, "
              f"{share}")
    for label, key in (("card", "extra_card_mb"), ("processor", "extra_ram_mb")):
        if key in answer:
            print(f"  extra {label} memory: {'not readable' if answer[key] is None else f'{answer[key]} MiB'}")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="arty-engine guess-test",
                                     description="Measure on the running engine whether guessing ahead helps a model. Idle "
                                                 "models are unloaded, and any request stops the test.")
    parser.add_argument("model", help="an installed model")
    parser.add_argument("--type", action="append", dest="types", metavar="TYPE",
                        help="a type of guessing the runtime's help lists; give it again for more (default: the lookup in "
                             "the chat and every drafter this model can use)")
    parser.add_argument("--thinking", action="store_true",
                        help="time thinking as a kind of text of its own also when no drafter is compared")
    parser.add_argument("--draft", default="", metavar="MODEL",
                        help="a small installed model to guess for this one; when the pair wins clearly the engine uses it from then on")
    parser.add_argument("--json", action="store_true", help="print the engine's whole answer as JSON")
    parser.add_argument("--engine", default="", help="the engine's address (default: the listen address in the engine config)")
    arguments = parser.parse_args(argv)
    base_url = arguments.engine or f"http://{load_config().listen}"
    try:
        answer = measured(base_url, arguments.model, arguments.types, arguments.thinking, arguments.draft)
    except urllib.error.HTTPError as error:
        print(f"not measured: {error_text(error)}", file=sys.stderr)
        return 1
    except (urllib.error.URLError, OSError, ValueError) as error:
        print(f"couldn't reach the engine at {base_url}: {error}", file=sys.stderr)
        return 1
    if arguments.json:
        print(json.dumps(answer, indent=2))
    else:
        report(answer)
    return 0
