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

from .config import load_config
from .guessahead import UNKNOWN_CARD, Guess
from .model_settings import RPC_ALWAYS, RPC_NEVER
from .rename import error_text
from .runner import STOP_GRACE_SECONDS, TEST, LoadAborted, LoadError, LoadTestRefused, Runner, RunnerPool

log = logging.getLogger("arty-engine.guess-test")

SEED = 7
ANSWER_TOKENS = 160
RUNS_PER_KIND = 3
WORTHWHILE_GAIN = 0.10
ACCEPTABLE_LOSS = 0.03
ABANDON_CHECK_SECONDS = 0.05
REQUEST_TIMEOUT_SECONDS = 120
WHOLE_TEST_TIMEOUT_SECONDS = 3600
PROCESS_STATUS = "/proc/{pid}/status"
RESIDENT_OWN_MEMORY = "RssAnon:"

CODE = """def total_price(items):
    total = 0
    for item in items:
        total = total + item.price * item.quantity
    return total


def total_weight(items):
    total = 0
    for item in items:
        total = total + item.weight * item.quantity
    return total
"""
TEXT = ("The delivery van leaves the depot at seven each morning. The driver checks the load, reads the route sheet and "
        "signs for the parcels before setting off. Deliveries to shops are made first, because shops open early, and "
        "deliveries to homes follow after ten.")
KIND_PROMPTS = {
    "code edit": f"Rename the variable total to result in this code and return the whole code.\n\n{CODE}",
    "text rewrite": f"Rewrite this paragraph in the past tense and return the whole paragraph.\n\n{TEXT}",
    "free chat": "Suggest what to cook on a cold evening and say why.",
}
SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
          "required": ["city", "days"], "additionalProperties": False}
GRAMMAR = 'root ::= item (", " item)*\nitem ::= "apple" | "pear"'
WEATHER_TOOL = {"type": "function", "function": {"name": "get_weather", "description": "Read the weather of a city",
                                                 "parameters": {"type": "object", "required": ["city"],
                                                                "properties": {"city": {"type": "string"}}}}}
REQUEST_FAILURES = (urllib.error.URLError, OSError, ValueError, LookupError, TypeError, AttributeError, HTTPException)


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
    while any(thread.is_alive() for thread in asking):
        pool._check_abandoned(runner)
        time.sleep(ABANDON_CHECK_SECONDS)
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


def run_arm(pool: RunnerPool, plan, estimate: int, slots: int) -> dict:
    runner = pool._launch(replace(plan, purpose=TEST), estimate)
    with pool.state:
        pool.loading[id(runner)] = runner
    thinks = "thinking" in plan.model.capabilities
    speeds, texts, checks, drafted, accepted = {}, {}, {}, {}, {}
    try:
        ask_together(pool, runner, [chat("Say hello.", thinks)])
        for kind, prompt in KIND_PROMPTS.items():
            replies = [ask_together(pool, runner, [chat(prompt, thinks)])[0] for _ in range(RUNS_PER_KIND)]
            speeds[kind] = statistics.median(reply["timings"]["predicted_per_second"] for reply in replies)
            drafted[kind] = sum(reply["timings"].get("draft_n", 0) for reply in replies)
            accepted[kind] = sum(reply["timings"].get("draft_n_accepted", 0) for reply in replies)
            texts[kind] = {said(reply) for reply in replies}
        for name, body in feature_checks(plan.model.capabilities).items():
            checks[name] = attempt(lambda: {said(ask_together(pool, runner, [body])[0])}, pool, runner)
        if slots > 1:
            bodies = [chat(prompt, thinks) for prompt in list(KIND_PROMPTS.values())[:slots]]
            checks["several slots"] = attempt(lambda: {f"{position}:{said(reply)}" for position, reply in
                                                       enumerate(ask_together(pool, runner, bodies))}, pool, runner)
        card_mb, ram_mb = runner.vram_mb() or None, own_memory_mb(runner.process.pid)
    finally:
        pool._stop(runner)
        with pool.state:
            pool.loading.pop(id(runner), None)
    return {"speeds": speeds, "texts": texts, "checks": checks, "drafted": drafted, "accepted": accepted,
            "card_mb": card_mb, "ram_mb": ram_mb}


def attempt(ask, pool: RunnerPool, runner: Runner) -> set | None:
    try:
        return ask()
    except REQUEST_FAILURES as error:
        pool._check_abandoned(runner)
        log.warning("a check of %s failed: %s", runner.name, error)
        return None


def difference(plain: dict, guessed: dict) -> list[str]:
    differing = [kind for kind in KIND_PROMPTS if len(plain["texts"][kind] | guessed["texts"][kind]) != 1]
    for name, without in plain["checks"].items():
        with_guessing = guessed["checks"].get(name)
        if without is None or with_guessing != without:
            differing.append(name)
    return differing


def difference_in_memory(without: int | None, with_guessing: int | None) -> int | None:
    return None if without is None or with_guessing is None else with_guessing - without


def judged(plain: dict, guessed: dict) -> dict:
    kinds = {}
    for kind in KIND_PROMPTS:
        without, with_guessing = plain["speeds"][kind], guessed["speeds"][kind]
        drafted = guessed["drafted"][kind]
        kinds[kind] = {"without_tokens_per_second": round(without, 2), "with_tokens_per_second": round(with_guessing, 2),
                       "gain": round(with_guessing / without - 1, 4) if without else 0.0,
                       "accepted_share": round(guessed["accepted"][kind] / drafted, 4) if drafted else None}
    differing = difference(plain, guessed)
    gains = [found["gain"] for found in kinds.values()]
    helps = not differing and max(gains) >= WORTHWHILE_GAIN and min(gains) >= -ACCEPTABLE_LOSS
    listed = ", ".join(f"{kind} {found['gain']:+.0%}" for kind, found in kinds.items())
    if differing:
        why = f"not used: the answers at temperature 0 were not the same or failed for {', '.join(differing)}"
    elif helps:
        why = f"used: measured {listed}"
    else:
        why = (f"not used: measured {listed}; it needs +{WORTHWHILE_GAIN:.0%} in one kind and no loss over "
               f"{ACCEPTABLE_LOSS:.0%} in another")
    return {"kinds": kinds, "same_text": not differing, "differs": differing, "helps": helps, "why": why,
            "extra_card_mb": difference_in_memory(plain["card_mb"], guessed["card_mb"]),
            "extra_ram_mb": difference_in_memory(plain["ram_mb"], guessed["ram_mb"])}


def measure(pool: RunnerPool, model) -> dict:
    if not pool.test_lock.acquire(blocking=False):
        raise LoadTestRefused("a load test or guess test is already running")
    try:
        if not pool.load_lock.acquire(timeout=STOP_GRACE_SECONDS):
            raise LoadTestRefused("a model is loading; start the guess test when it is done")
        try:
            return _measure(pool, model)
        finally:
            pool.load_lock.release()
    finally:
        pool.test_lock.release()


def _measure(pool: RunnerPool, model) -> dict:
    plan = pool.plan(model, None)
    if plan.uses_named_runtime:
        plan.runtime = pool._installed_runtime(plan)
    lookup, problem = pool.guesses.lookup_for(plan, pool.resolve_name)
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
        try:
            plain = arm(replace(plan, guess=Guess()))
        except REQUEST_FAILURES as error:
            raise LoadError(f"{model.name} could not be measured without guessing: {error}") from error
        try:
            found = judged(plain, arm(replace(plan, guess=Guess(arguments=lookup.arguments))))
        except LoadAborted:
            raise
        except (LoadError, *REQUEST_FAILURES) as error:
            log.warning("guessing ahead failed for %s: %s", model.name, error)
            found = {"helps": False, "why": "not used: the runtime failed with it; the engine log has the details"}
    except LoadAborted as error:
        return {**result, "interrupted": str(error)}
    pool.guesses.records.note(model.name, {"identity": identity, "measured_at": int(time.time()), **found})
    return {**result, **found, "recorded": True}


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
