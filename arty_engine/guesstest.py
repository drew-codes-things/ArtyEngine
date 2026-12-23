import argparse
import json
import logging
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

from .config import DEFAULT_RUNTIME_NAME, SpeculativeSettings, load_config
from .guessahead import AUTO, UNKNOWN_CARD, Guess
from .model_settings import RPC_ALWAYS, RPC_NEVER, RUNTIME_CHOICE
from .rename import error_text
from .runner import STOP_GRACE_SECONDS, TEST, LaunchPlan, LoadAborted, LoadError, LoadTestRefused, Runner, RunnerPool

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
TOGETHER_RUN = 2 * ALL_RUNS
SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
          "required": ["city", "days"], "additionalProperties": False}
GRAMMAR = 'root ::= item (", " item)*\nitem ::= "apple" | "pear"'
WEATHER_TOOL = {"type": "function", "function": {"name": "get_weather", "description": "Read the weather of a city",
                                                 "parameters": {"type": "object", "required": ["city"],
                                                                "properties": {"city": {"type": "string"}}}}}
REQUEST_FAILURES = (urllib.error.URLError, OSError, ValueError, LookupError, TypeError, AttributeError, HTTPException)


def prompt_for(kind: str, run: int) -> str:
    start = run * WORDS_BETWEEN_PROMPTS
    return KIND_PROMPTS[kind].format(*[WORDS[(start + position) % len(WORDS)] for position in range(WORDS_PER_PROMPT)])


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


def ask_together(pool: RunnerPool, runner: Runner, bodies: list) -> list:
    replies: list = [None] * len(bodies)

    def ask(position: int) -> None:
        try:
            replies[position] = post(runner, bodies[position])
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


def run_arm(pool: RunnerPool, plan, run: int, estimate: int, slots: int) -> dict:
    runner = pool._launch(replace(plan, purpose=TEST), estimate)
    with pool.state:
        pool.loading[id(runner)] = runner
    thinks = "thinking" in plan.model.capabilities
    try:
        ask_together(pool, runner, [chat(prompt_for(THROWN_AWAY_KIND, ALL_RUNS + run), thinks)])
        replies = {kind: ask_together(pool, runner, [chat(prompt_for(kind, run), thinks)])[0] for kind in KIND_PROMPTS}
        timings = {kind: reply["timings"] for kind, reply in replies.items()}
        measured = {"speeds": {kind: found["predicted_per_second"] for kind, found in timings.items()},
                    "drafted": {kind: found.get("draft_n", 0) for kind, found in timings.items()},
                    "accepted": {kind: found.get("draft_n_accepted", 0) for kind, found in timings.items()},
                    "texts": {kind: said(reply) for kind, reply in replies.items()}}
        checks = run_checks(pool, runner, slots) if run == 0 else {}
        return {**measured, "checks": checks, "card_mb": runner.vram_mb() or None, "ram_mb": own_memory_mb(runner.process.pid)}
    finally:
        pool._stop(runner)
        with pool.state:
            pool.loading.pop(id(runner), None)


def run_checks(pool: RunnerPool, runner: Runner, slots: int) -> dict:
    capabilities = runner.plan.model.capabilities
    asked = {name: [body] for name, body in feature_checks(capabilities).items()}
    if slots > 1:
        asked["several slots"] = [chat(prompt_for(kind, TOGETHER_RUN), "thinking" in capabilities)
                                  for kind in list(KIND_PROMPTS)[:slots]]
    return {name: answers_or_none(pool, runner, bodies) for name, bodies in asked.items()}


def answers_or_none(pool: RunnerPool, runner: Runner, bodies: list) -> list | None:
    try:
        return [said(reply) for reply in ask_together(pool, runner, bodies)]
    except REQUEST_FAILURES as error:
        log.warning("a check of %s failed: %s", runner.name, error)
        return None


def difference(rounds: list) -> list[str]:
    differing = [kind for kind in KIND_PROMPTS if any(plain["texts"][kind] != guessed["texts"][kind] for plain, guessed in rounds)]
    plain, guessed = rounds[0]
    return differing + [name for name, without in plain["checks"].items()
                        if without is None or guessed["checks"].get(name) != without]


def typical_speeds(rounds: list, kind: str) -> tuple[float, float]:
    without, with_guessing = zip(*[(plain["speeds"][kind], guessed["speeds"][kind]) for plain, guessed in rounds])
    return statistics.median(without), statistics.median(with_guessing)


def gain_of(rounds: list, kind: str) -> float:
    without, with_guessing = typical_speeds(rounds, kind)
    return round(with_guessing / without - 1, 4) if without else 0.0


def difference_in_memory(without: int | None, with_guessing: int | None) -> int | None:
    return None if without is None or with_guessing is None else with_guessing - without


def judged(rounds: list) -> dict:
    kinds = {}
    for kind in KIND_PROMPTS:
        without, with_guessing = typical_speeds(rounds, kind)
        drafted, accepted = (sum(guessed[counted][kind] for _, guessed in rounds) for counted in ("drafted", "accepted"))
        kinds[kind] = {"without_tokens_per_second": round(without, 2), "with_tokens_per_second": round(with_guessing, 2),
                       "gain": gain_of(rounds, kind), "accepted_share": round(accepted / drafted, 4) if drafted else None}
    measurements = [{kind: gain_of(rounds[start:start + RUNS_PER_MEASUREMENT], kind) for kind in KIND_PROMPTS}
                    for start in range(0, len(rounds), RUNS_PER_MEASUREMENT)]
    gains_every_time = any(all(gains[kind] >= WORTHWHILE_GAIN for gains in measurements) for kind in KIND_PROMPTS)
    differing = difference(rounds)
    helps = not differing and gains_every_time and min(found["gain"] for found in kinds.values()) >= -ACCEPTABLE_LOSS
    listed = ", ".join(f"{kind} {found['gain']:+.0%}" for kind, found in kinds.items())
    if differing:
        why = f"not used: the answers at temperature 0 were not the same or failed for {', '.join(differing)}"
    elif helps:
        why = f"used: measured {listed}"
    else:
        why = (f"not used: measured {listed}; it needs +{WORTHWHILE_GAIN:.0%} in one kind in each of {MEASUREMENTS} measurements "
               f"and no loss over {ACCEPTABLE_LOSS:.0%} in another")
    plain, guessed = rounds[0]
    return {"kinds": kinds, "measurements": measurements, "same_text": not differing, "differs": differing, "helps": helps,
            "why": why, "extra_card_mb": difference_in_memory(plain["card_mb"], guessed["card_mb"]),
            "extra_ram_mb": difference_in_memory(plain["ram_mb"], guessed["ram_mb"])}


def measure(pool: RunnerPool, model) -> dict:
    if not pool.test_lock.acquire(blocking=False):
        raise LoadTestRefused("a load test or guess test is already running")
    try:
        read_help_without_the_load_lock(pool, model)
        if not pool.load_lock.acquire(timeout=STOP_GRACE_SECONDS):
            raise LoadTestRefused("a model is loading; start the guess test when it is done")
        try:
            return _measure(pool, model)
        finally:
            pool.load_lock.release()
    finally:
        pool.test_lock.release()


def read_help_without_the_load_lock(pool: RunnerPool, model) -> None:
    name = pool.config.settings_for(model.name, pool.resolve_name).get(RUNTIME_CHOICE, DEFAULT_RUNTIME_NAME)
    plan = LaunchPlan(model=model, ctx=0, speculative=SpeculativeSettings(), runtime=pool._configured_runtime(name),
                      runtime_name=name)
    pool.guesses.learn_lookup(pool._installed_runtime(plan) if plan.uses_named_runtime else plan.runtime)


def _measure(pool: RunnerPool, model) -> dict:
    plan = pool.plan(model, None)
    if plan.uses_named_runtime:
        plan.runtime = pool._installed_runtime(plan)
    lookup, problem = pool.guesses.lookup_for(plan.runtime)
    problem = pool.guesses.ruled_out(plan, AUTO, pool.resolve_name) or problem
    identity = None if problem else pool.guesses.identity(plan)
    if identity is None:
        raise LoadTestRefused(f"there is nothing to measure for {model.name}: {problem or UNKNOWN_CARD}")
    spreads = bool(pool.health.workers) and plan.rpc_mode != RPC_NEVER and (
        plan.rpc_mode == RPC_ALWAYS or pool.full_estimate_mb(plan) > pool.config.vram_budget_mb)
    if spreads:
        raise LoadTestRefused(f"there is nothing to measure for {model.name}: it is spread over rpc workers")
    pool._unload_everything_idle("the guess test")
    estimate = pool.estimate_mb(plan)
    plan = replace(plan, thread_choice=pool._thread_choice(plan))
    slots = plan.run.get("parallel", pool.config.parallel)
    arm = partial(run_arm, pool, estimate=estimate, slots=slots)
    result = {"model": model.name, "runtime_arguments": list(lookup.arguments), "recorded": False, "interrupted": ""}
    try:
        found = compared(arm, replace(plan, guess=Guess()), replace(plan, guess=Guess(arguments=lookup.arguments)))
    except LoadAborted as error:
        return {**result, "interrupted": str(error)}
    pool.guesses.note_measurement(model.name, {"identity": identity, "arguments": list(lookup.arguments),
                                               "measured_at": int(time.time()), **found})
    return {**result, **found, "recorded": True}


def compared(arm, without: LaunchPlan, with_guessing: LaunchPlan) -> dict:
    name, rounds = without.model.name, []
    for run in range(ALL_RUNS):
        try:
            plain = arm(without, run)
        except REQUEST_FAILURES as error:
            raise LoadError(f"{name} could not be measured without guessing: {error}") from error
        try:
            rounds.append((plain, arm(with_guessing, run)))
        except LoadAborted:
            raise
        except (LoadError, *REQUEST_FAILURES) as error:
            log.warning("guessing ahead failed for %s: %s", name, error)
            return {"helps": False, "why": "not used: the runtime failed with it; the engine log has the details"}
    return judged(rounds)


def measured(base_url: str, model: str) -> dict:
    request = urllib.request.Request(f"{base_url.rstrip('/')}/api/guess-test", data=json.dumps({"model": model}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=WHOLE_TEST_TIMEOUT_SECONDS) as response:
        return json.loads(response.read())


def report(answer: dict) -> None:
    if answer["interrupted"]:
        print(f"{answer['model']}: stopped, nothing was recorded: {answer['interrupted']}")
        return
    print(f"{answer['model']}: {answer['why']}")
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
    parser.add_argument("--json", action="store_true", help="print the engine's whole answer as JSON")
    parser.add_argument("--engine", default="", help="the engine's address (default: the listen address in the engine config)")
    arguments = parser.parse_args(argv)
    base_url = arguments.engine or f"http://{load_config().listen}"
    try:
        answer = measured(base_url, arguments.model)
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
