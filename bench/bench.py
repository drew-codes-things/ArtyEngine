import argparse
import ast
import base64
import json
import math
import operator
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from contextlib import contextmanager
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arty_engine import gpu
from coding_tasks import TASKS
from long_context import (CHARACTERS_PER_TOKEN, CLEARLY_FAILED, SHORTEST_LENGTH, TOOL_CHAT, cases_of, characters, clearly_failed,
                          cut_by_the_server, is_right, longest_useful_prompt)
from throughput import (UNAVAILABLE, fewest_tokens, generated_rate, is_amount, median_rate, median_seconds, prompt_rate, shown, token_total,
                        unavailable_count)

TIMEOUT_SECONDS = 900
DEFAULT_CONTEXT_TOKENS = 24576
BRAIN_OPTIONS = {"temperature": 0.4, "num_predict": 2048, "repeat_penalty": 1.1}
CODE_OPTIONS = {"temperature": 0, "seed": 7, "num_predict": 2048}
MAX_TOOL_ROUNDS = 4
CHECK_TIMEOUT_SECONDS = 20
CHECK_ROOT = "/run/arty-bench-checks"
SANDBOX_START_SECONDS = 10
SANDBOX_FOLDER = "/check"
SANDBOX_PROPERTIES = ("DynamicUser=yes", "PrivateNetwork=yes", "ProtectSystem=strict", "ProtectHome=yes",
                      "InaccessiblePaths=/srv/ai", "NoNewPrivileges=yes", "MemoryMax=512M", "LimitCORE=0",
                      f"RuntimeMaxSec={CHECK_TIMEOUT_SECONDS}")
SANDBOX_PROBE = """import os
import socket
assert os.getuid() != 0, "the check runs as root"
assert not os.access("/srv/ai", os.R_OK), "/srv/ai is readable"
try:
    socket.create_connection(("127.0.0.1", 11434), timeout=2).close()
except OSError:
    pass
else:
    raise SystemExit("the network is reachable")
"""
VRAM_SETTLE_SECONDS = 30
SPEED_REPEATS = 2
STORY_TOKENS = 400
CONTEXT_LENGTHS = [2000, 4000, 8000, 16000, 32000, 64000, 128000]
CONTEXT_SECONDS = 1200
LEAST_RECALL = 0.9
MOST_FIRST_WORD_SECONDS = 30
CONTEXT_ANSWER_TOKENS = 256
COLD_CACHED_SHARE = 0.1
ENGINE_S_CHOICE = 0
SAVE_WAIT_SECONDS = 300
SAVE_POLL_SECONDS = 2
FIRST_WORD_TOKENS = 16
TOOL_VERBS = ("find", "list", "add", "move", "remove", "count", "compare", "describe")
TOOL_THINGS = ("lamps", "books", "plants", "keys", "recipes", "photos", "letters", "tools")
OUT_OF_TIME = "the set time ran out"
STOP_ASKED = "the stop file appeared"
CODE_SYSTEM = ("You are a coding assistant working in a project. Change files only with edit_file: copy old_text exactly from the "
               "file as shown (without line numbers), with 2 or 3 lines around the change, and put the whole replacement in new_text. "
               "Make every change the request needs, then reply with one short sentence.")
FAKE_TOOL_RESULTS = {
    "weather": "Tomorrow: light rain from 14:00, 70% chance of rain, 12C.",
    "calendar_events": "Nothing on the calendar this week.",
    "deadlines_show": "No deadlines.",
    "schedule_task": "Scheduled reminder #7 in 3 hours: {text}",
    "calendar_add": "Added to the calendar: {text}",
    "list_add": "Added to the list: {text}",
    "draft": "Draft saved.",
}
ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
              ast.Pow: operator.pow, ast.USub: operator.neg, ast.Mod: operator.mod}


@contextmanager
def opened(request: urllib.request.Request, timeout: float):
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            yield response
    except urllib.error.HTTPError as error:
        said = error.read().decode(errors="replace").strip()
        reason = f"{error.reason}: {said}" if said else error.reason
        raise urllib.error.HTTPError(error.url, error.code, reason, error.headers, None) from error


def call(base: str, path: str, body: dict | None = None, timeout: float = TIMEOUT_SECONDS):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(f"{base}{path}", data=data, headers={"Content-Type": "application/json"})
    with opened(request, timeout) as response:
        return json.loads(response.read() or b"{}")


def stream(base: str, body: dict, deadline: float = math.inf) -> dict:
    request = urllib.request.Request(f"{base}/api/chat", data=json.dumps({**body, "stream": True}).encode(),
                                     headers={"Content-Type": "application/json"})
    started = time.monotonic()
    first = None
    content, tools_used, last = [], [], {}
    with opened(request, min(TIMEOUT_SECONDS, deadline - started)) as response:
        for line in response:
            if time.monotonic() > deadline:
                raise TimeoutError(OUT_OF_TIME)
            if not line.strip():
                continue
            last = json.loads(line)
            if last.get("error"):
                raise RuntimeError(last["error"])
            piece = last.get("message") or {}
            if first is None and (piece.get("content") or piece.get("thinking")):
                first = time.monotonic() - started
            content.append(piece.get("content") or "")
            tools_used += [(tool_call.get("function") or {}).get("name", "") for tool_call in piece.get("tool_calls") or []]
    return {**last, "tools_used": tools_used, "first_token_seconds": first, "wall_seconds": time.monotonic() - started, "content": "".join(content)}


def vram_used_mb() -> int | None:
    memory = gpu.any_card_memory()
    return memory.used_mb if memory else None


def vram_growth_mb(before: int | None, after: int | None) -> int | None:
    if before is None or after is None:
        return None
    return after - before


def seconds_left(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError(OUT_OF_TIME)
    return left


def unload_all(base: str, deadline: float = math.inf) -> None:
    def call_in_time(path: str, body: dict | None = None):
        return call(base, path, body, timeout=min(TIMEOUT_SECONDS, seconds_left(deadline)))
    for model in call_in_time("/api/ps").get("models", []):
        call_in_time("/api/generate", {"model": model["name"], "keep_alive": 0})
    settled_by = time.monotonic() + VRAM_SETTLE_SECONDS
    while call_in_time("/api/ps").get("models") and time.monotonic() < settled_by:
        time.sleep(0.5)
    time.sleep(min(2, seconds_left(deadline)))


def long_prompt(system_prompt: str) -> list[dict]:
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": "what's on my calendar this week?"}]


def never() -> bool:
    return False


def speed(base: str, model: str, system_prompt: str, tools: list, context: int = DEFAULT_CONTEXT_TOKENS, show_inputs: bool = False) -> dict:
    brain_options = {**BRAIN_OPTIONS, "num_ctx": context}
    unload_all(base)
    baseline = vram_used_mb()
    started = time.monotonic()
    call(base, "/api/generate", {"model": model, "keep_alive": -1, "options": {"num_ctx": context}})
    load_seconds = time.monotonic() - started
    vram = vram_growth_mb(baseline, vram_used_mb())
    short = [stream(base, {"model": model, "think": False, "keep_alive": -1, "options": {**brain_options, "num_predict": 16},
                           "messages": [{"role": "user", "content": f"say hi ({attempt})"}]}) for attempt in range(SPEED_REPEATS)]
    long_cold = stream(base, {"model": model, "think": False, "keep_alive": -1, "tools": tools, "options": {**brain_options, "num_predict": 64},
                              "messages": long_prompt(system_prompt)})
    long_warm = stream(base, {"model": model, "think": False, "keep_alive": -1, "tools": tools, "options": {**brain_options, "num_predict": 64},
                              "messages": long_prompt(system_prompt)})
    stories = [call(base, "/api/chat", {"model": model, "stream": False, "think": False, "keep_alive": -1,
                                        "options": {"temperature": 0, "seed": 1, "num_ctx": context, "num_predict": STORY_TOKENS},
                                        "messages": [{"role": "user", "content": "Write a 500-word story about a lighthouse keeper."}]})
               for _ in range(SPEED_REPEATS)]
    story_speeds, fresh = [generated_rate([story]) for story in stories], [without_cached_tokens(long_cold)]
    return {
        "load_seconds": round(load_seconds, 2), "vram_mb": vram,
        "first_token_short_seconds": median_seconds(item["first_token_seconds"] for item in short),
        "first_token_long_cold_seconds": first_word_after_reading(long_cold),
        "first_token_long_warm_seconds": round(long_warm["first_token_seconds"] or long_warm["wall_seconds"], 3),
        "long_prompt_tokens": token_total([long_cold], "prompt_eval_count"), "prompt_tokens_read": token_total(fresh, "prompt_eval_count"),
        "prompt_tokens_per_second": shown(prompt_rate(fresh), fresh, "prompt_eval_count", "prompt_eval_duration", show_inputs),
        "generate_tokens_per_second": shown(median_rate(story_speeds), stories, "eval_count", "eval_duration", show_inputs),
        "unavailable_speeds": unavailable_count(story_speeds),
        "story_tokens": fewest_tokens(stories, "eval_count"),
    }


def thread_counts(text: str) -> list[int]:
    counts = [int(part) for part in text.split(",")]
    if any(count < 0 for count in counts):
        raise argparse.ArgumentTypeError("thread counts are whole numbers of 0 or more")
    return counts


def cpu_speed(base: str, model: str, system_prompt: str, tools: list, counts: list[int], context: int = DEFAULT_CONTEXT_TOKENS,
              stop: Callable[[], bool] = never, show_inputs: bool = False) -> dict:
    results, stopped_early = [], False
    for count in counts:
        if stop():
            stopped_early = True
            break
        unload_all(base)
        chosen = {"num_thread": count} if count else {}
        request = {"model": model, "stream": False, "think": False, "keep_alive": -1, "tools": tools,
                   "options": {"temperature": 0, "seed": 1, "num_gpu": 0, "num_ctx": context, "num_predict": STORY_TOKENS, **chosen}}
        replies = [call(base, "/api/chat", {**request, "messages": long_prompt(f"Run {attempt}. {system_prompt}")})
                   for attempt in range(SPEED_REPEATS)]
        loaded = next(iter(call(base, "/api/ps").get("models", [])), {})
        prompt_speeds, speeds = [prompt_rate([reply]) for reply in replies], [generated_rate([reply]) for reply in replies]
        results.append({"asked_threads": count or "engine's choice", "processor": loaded.get("processor"),
                        "prompt_tokens_per_second": shown(median_rate(prompt_speeds), replies, "prompt_eval_count",
                                                          "prompt_eval_duration", show_inputs),
                        "generate_tokens_per_second": shown(median_rate(speeds), replies, "eval_count", "eval_duration", show_inputs),
                        "unavailable_speeds": unavailable_count(prompt_speeds + speeds)})
    return {"machine": call(base, "/api/status").get("processor"), "results": results, "stopped_early": stopped_early}


def context_lengths(text: str) -> list[int]:
    lengths = sorted({int(part) for part in text.split(",")})
    if lengths[0] < SHORTEST_LENGTH:
        raise argparse.ArgumentTypeError(f"a length is a whole number of tokens of {SHORTEST_LENGTH} or more")
    return lengths


def share(text: str) -> float:
    value = float(text)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError("a share is over 0 and at most 1")
    return value


def seconds_above_zero(text: str) -> float:
    value = float(text)
    if not 0 < value < math.inf:
        raise argparse.ArgumentTypeError("a time is a number of seconds over 0")
    return value


def was_read_cold(reply: dict) -> bool:
    cached, count = reply.get("prompt_eval_cached_count"), reply.get("prompt_eval_count")
    return not is_amount(cached) or not is_amount(count) or cached <= COLD_CACHED_SHARE * count


def without_cached_tokens(reply: dict) -> dict:
    cached, count = reply.get("prompt_eval_cached_count"), reply.get("prompt_eval_count")
    return {**reply, "prompt_eval_count": count - cached} if is_amount(cached) and is_amount(count) else reply


def first_word_after_reading(reply: dict):
    seconds = reply["first_token_seconds"] or (reply["wall_seconds"] if reply.get("tools_used") else None)
    return round(seconds, 3) if seconds and was_read_cold(reply) else UNAVAILABLE


def median_first_word(replies: list[dict]):
    times = [reply["first_token_seconds"] for reply in replies]
    return median_seconds(times) if all(map(is_amount, times)) else UNAVAILABLE


def ask_at_length(base: str, request: dict, length: int, cases: list, tools: list, least_recall: float, deadline: float,
                  stop: Callable[[], bool], show_inputs: bool) -> dict:
    results, first_replies, right, ended, failure = [], {}, 0, "", ""
    for case in cases:
        if stop():
            ended = STOP_ASKED
            break
        if time.monotonic() >= deadline:
            ended = OUT_OF_TIME
            break
        try:
            reply = stream(base, {**request, "messages": case.messages, **({"tools": tools} if case.setting == TOOL_CHAT else {})}, deadline)
        except Exception as error:
            failure = "" if time.monotonic() >= deadline else f"{type(error).__name__}: {error}"
            ended = failure or OUT_OF_TIME
            break
        first_replies.setdefault(case.setting, reply)
        ended = cut_by_the_server(case.messages, reply.get("prompt_eval_count"))
        if ended:
            break
        passed = is_right(case.question, reply["content"])
        right += passed
        results.append({"setting": case.setting, "kind": case.question.kind, "depths": case.question.depths, "question": case.question.text,
                        "expected": case.question.answer, "answer": reply["content"][:200], "tools_used": reply["tools_used"], "right": passed,
                        "first_word_seconds": median_seconds([reply["first_token_seconds"]])})
        if clearly_failed(right, len(cases) - len(results), len(cases), least_recall):
            ended = CLEARLY_FAILED
            break
    cold = [reply for reply in first_replies.values() if was_read_cold(reply)]
    fresh = [without_cached_tokens(reply) for reply in cold]
    first_words = [round(reply["first_token_seconds"] or reply["wall_seconds"], 3) for reply in first_replies.values()]
    counts = {setting: token_total([reply], "prompt_eval_count") for setting, reply in first_replies.items()}
    return {"length": length, "questions": len(cases), "asked": len(results), "right": right,
            "prompt_tokens": min(counts.values()) if counts and UNAVAILABLE not in counts.values() else UNAVAILABLE,
            "prompt_tokens_by_setting": counts,
            "first_word_seconds": max(first_words) if cold and len(cold) == len(first_replies) else UNAVAILABLE,
            "reading_tokens_per_second": shown(prompt_rate(fresh), fresh, "prompt_eval_count", "prompt_eval_duration", show_inputs),
            "ended": ended, "error": failure, "results": results}


def load_with_context(base: str, model: str, context: int, timeout: float = TIMEOUT_SECONDS) -> int:
    chosen = {"options": {"num_ctx": context}} if context != ENGINE_S_CHOICE else {}
    call(base, "/api/generate", {"model": model, "keep_alive": -1, **chosen}, timeout=timeout)
    return context or call(base, "/api/ps")["models"][0]["context_length"]


def context_eval(base: str, model: str, system_prompt: str, tools: list, lengths: list[int], seed: int, most_seconds: float,
                 least_recall: float, most_first_word: float, context: int = DEFAULT_CONTEXT_TOKENS, stop: Callable[[], bool] = never,
                 show_inputs: bool = False) -> dict:
    started = time.monotonic()
    deadline = started + most_seconds
    rows, ended, failure, characters_per_token = [], "", "", CHARACTERS_PER_TOKEN
    try:
        unload_all(base, deadline)
        context = load_with_context(base, model, context, min(TIMEOUT_SECONDS, seconds_left(deadline)))
    except Exception as error:
        ended = failure = f"the model did not load ({type(error).__name__}: {error})"
        lengths = []
    request = {"model": model, "think": False, "keep_alive": -1, "truncate": False,
               "options": {"temperature": 0, "seed": seed, "num_ctx": context, "num_predict": CONTEXT_ANSWER_TOKENS}}
    for length in lengths:
        cases = cases_of(seed, length, system_prompt)
        largest = max(characters(case.messages, tools if case.setting == TOOL_CHAT else []) for case in cases)
        if largest / characters_per_token + CONTEXT_ANSWER_TOKENS > context:
            ended = f"length {length}: does not fit with the tools in a context of {context} tokens, so it was not asked, a larger --num-ctx is needed"
            break
        row = ask_at_length(base, request, length, cases, tools, least_recall, deadline, stop, show_inputs)
        rows.append(row)
        failure = f"length {length}: {row['error']}" if row["error"] else ""
        print(f"context {model}", json.dumps({**row, "results": len(row["results"])}), file=sys.stderr, flush=True)
        if row["ended"] or (is_amount(row["first_word_seconds"]) and row["first_word_seconds"] > most_first_word):
            break
        if is_amount(row["prompt_tokens"]) and row["prompt_tokens"]:
            characters_per_token = min(characters(case.messages, []) for case in cases) / row["prompt_tokens"]
    return {"longest_useful_prompt": longest_useful_prompt(rows, ended, least_recall, most_first_word), "seed": seed, "num_ctx": context,
            "lengths": rows, "ended": ended, "error": failure, "seconds": round(time.monotonic() - started, 1),
            "stopped_early": any(row["ended"] == STOP_ASKED for row in rows)}


def saved_prompt(base: str, model: str) -> tuple[dict, str]:
    kept = call(base, "/api/status")["saved_prompts"]
    entry = next((entry for entry in kept["saved"] if entry["model"] == model), {})
    return entry, kept["problems"].get(model, "")


def wait_for_saved_prompt(base: str, model: str, most_seconds: float, stop: Callable[[], bool]) -> str:
    ends = time.monotonic() + most_seconds
    while time.monotonic() < ends and not stop():
        entry, problem = saved_prompt(base, model)
        if entry or problem:
            return problem
        time.sleep(SAVE_POLL_SECONDS)
    return "nothing was saved in time"


def made_up_tools(count: int) -> list[dict]:
    def described(what: str) -> dict:
        return {"type": "string", "description": f"{what}, in plain words as the user said it"}
    made = []
    for number in range(count):
        verb, thing = TOOL_VERBS[number % len(TOOL_VERBS)], TOOL_THINGS[number // len(TOOL_VERBS) % len(TOOL_THINGS)]
        about = f"{verb.capitalize()} the {thing} of one place in the house. Use it when the user asks for it, not to answer from memory."
        fields = {"place": described(f"the room or shelf whose {thing} it is about"), "reason": described("why the user wants it"),
                  "limit": {"type": "integer", "description": "how many entries to return (default 5)"}}
        made.append({"type": "function", "function": {
            "name": f"{verb}_{thing}_{number}", "description": about,
            "parameters": {"type": "object", "properties": fields, "required": ["place"]}}})
    return made


def with_another_start(tools: list, attempt: int) -> list:
    if not tools:
        return []
    function = tools[0]["function"]
    return [{**tools[0], "function": {**function, "name": f"run_{attempt}_{function['name']}"}}, *tools[1:]]


def prompt_eval(base: str, model: str, system_prompt: str, context: int = DEFAULT_CONTEXT_TOKENS, stop: Callable[[], bool] = never,
                save_wait: float = SAVE_WAIT_SECONDS, tools: list | None = None) -> dict:
    tools = tools or []
    mark = {"messages": 1, **({"tools": True} if tools else {})}
    read, remembered, restored, restore_seconds = [], [], [], []

    def ask(question: str, setup: str, given: list, **more) -> dict:
        return stream(base, {"model": model, "think": False, "keep_alive": -1, **({"tools": given} if given else {}), **more,
                             "options": {"temperature": 0, "num_ctx": context, "num_predict": FIRST_WORD_TOKENS},
                             "messages": [{"role": "system", "content": setup}, {"role": "user", "content": question}]})

    def load_afresh() -> None:
        unload_all(base)
        load_with_context(base, model, context)

    def read_afresh(attempt: int) -> str:
        load_afresh()
        changed = f"Run {attempt}. {system_prompt}", with_another_start(tools, attempt)
        read.append(ask(f"say hi ({attempt})", *changed))
        remembered.append(ask(f"say bye ({attempt})", *changed))
        return "" if was_read_cold(read[-1]) else "the setup was not read afresh"

    def take_from_disk(attempt: int) -> str:
        load_afresh()
        entry, problem = saved_prompt(base, model)
        if problem or not entry.get("restored_at"):
            return problem or "the saved setup was not restored"
        restore_seconds.append(entry["restore_seconds"])
        restored.append(ask(f"say thanks ({attempt})", system_prompt, tools, fixed_prompt=mark))
        return ""

    load_afresh()
    ask("say hello", system_prompt, tools, fixed_prompt=mark)
    problem = wait_for_saved_prompt(base, model, save_wait, stop)
    order = []
    for attempt in range(SPEED_REPEATS):
        turns = [("read", read_afresh), ("disk", take_from_disk)]
        for name, measure in turns if attempt % 2 == 0 else reversed(turns):
            if problem or stop():
                break
            order.append(name)
            problem = measure(attempt)
    entry = saved_prompt(base, model)[0]
    asked = {"read": read, "memory": remembered, "disk": restored}
    first_words = {name: median_first_word(replies) for name, replies in asked.items()}
    prompt_tokens = {name: fewest_tokens(replies, "prompt_eval_count") for name, replies in asked.items()}
    return {"tokens": entry.get("tokens"), "size_bytes": entry.get("size_bytes"), "read_seconds": entry.get("read_seconds"),
            "restore_seconds": median_seconds(restore_seconds), "first_word_seconds": first_words, "prompt_tokens": prompt_tokens,
            "tool_count": len(tools), "order": order, "problem": problem, "stopped_early": stop()}


def safe_arithmetic(expression: str) -> str:
    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in ARITHMETIC:
            return ARITHMETIC[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ARITHMETIC:
            return ARITHMETIC[type(node.op)](evaluate(node.operand))
        raise ValueError("not arithmetic")
    text = str(expression).replace("^", "**").replace("x", "*").replace("×", "*")
    if "% of" in text:
        percent, whole = text.split("% of", 1)
        return str(float(percent) / 100 * float(whole))
    try:
        return str(evaluate(ast.parse(text, mode="eval")))
    except (ValueError, SyntaxError, ZeroDivisionError):
        return "calculate couldn't read that expression"


def fake_tool(name: str, arguments) -> str:
    arguments = arguments if isinstance(arguments, dict) else {}
    if name == "calculate":
        return safe_arithmetic(arguments.get("expression", ""))
    template = FAKE_TOOL_RESULTS.get(name, "Done.")
    return template.format(text=json.dumps(arguments)[:200])


def chat_case(base: str, model: str, system_prompt: str, tools: list, message: str, context: int = DEFAULT_CONTEXT_TOKENS) -> tuple:
    from eval_scoring import Outcome
    history = [{"role": "system", "content": system_prompt}, {"role": "user", "content": message}]
    used, structured, started = [], 0, time.monotonic()
    try:
        for _ in range(MAX_TOOL_ROUNDS):
            reply = call(base, "/api/chat", {"model": model, "stream": False, "think": False, "keep_alive": -1, "tools": tools,
                                             "options": {**BRAIN_OPTIONS, "num_ctx": context}, "messages": history})
            message_out = reply["message"]
            calls = message_out.get("tool_calls") or []
            if not calls:
                return Outcome(message_out.get("content") or "", tuple(used), time.monotonic() - started), structured, ""
            history.append({"role": "assistant", "content": message_out.get("content") or "", "tool_calls": calls})
            for tool_call in calls:
                function = tool_call.get("function") or {}
                used.append(function.get("name", ""))
                structured += isinstance(function.get("arguments"), dict)
                history.append({"role": "tool", "content": fake_tool(function.get("name", ""), function.get("arguments")),
                                "tool_name": function.get("name", "")})
        return Outcome("", tuple(used), time.monotonic() - started, "ran out of tool rounds"), structured, ""
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
        return Outcome("", tuple(used), time.monotonic() - started, failure), structured, failure


def chat_eval(base: str, model: str, system_prompt: str, tools: list, context: int = DEFAULT_CONTEXT_TOKENS,
              stop: Callable[[], bool] = never) -> dict:
    from e2e_battery import CHAT_CASES
    from eval_scoring import score, summarise
    native = {tool["function"]["name"] for tool in tools}
    results, skipped, errors, structured_calls, stopped_early = [], [], [], 0, False
    for case in CHAT_CASES:
        if case.tools and not set(case.tools) & native:
            skipped.append(case.message)
            continue
        if stop():
            stopped_early = True
            break
        outcome, structured, failure = chat_case(base, model, system_prompt, tools, case.message, context)
        errors += [failure] if failure else []
        structured_calls += structured
        results.append(score(case, outcome))
    calls = sum(len(result["tools_used"]) for result in results)
    return {"summary": summarise(results), "results": results, "errors": errors, "skipped_needs_hub_tools": skipped,
            "tool_calls": calls, "tool_calls_with_object_arguments": structured_calls, "stopped_early": stopped_early}


def numbered(source: str) -> str:
    return "\n".join(f"{number:>4}\t{line}" for number, line in enumerate(source.splitlines(), 1))


def apply_edits(source: str, calls: list) -> tuple[str, str]:
    for tool_call in calls:
        function = tool_call.get("function") or {}
        arguments = function.get("arguments") if isinstance(function.get("arguments"), dict) else {}
        if function.get("name") != "edit_file":
            return source, f"called {function.get('name')}"
        old, new = arguments.get("old_text", ""), arguments.get("new_text", "")
        count = source.count(old) if old else 0
        if count == 0:
            return source, "old_text not found"
        if count > 1 and not arguments.get("replace_all"):
            return source, "old_text matched more than once"
        source = source.replace(old, new) if arguments.get("replace_all") else source.replace(old, new, 1)
    return source, ""


def check_command(folder: str) -> list[str]:
    properties = [*SANDBOX_PROPERTIES, f"BindReadOnlyPaths={folder}:{SANDBOX_FOLDER}"]
    return ["systemd-run", "--wait", "--pipe", "--quiet", "--collect", f"--working-directory={SANDBOX_FOLDER}",
            "-E", "PYTHONDONTWRITEBYTECODE=1", *[part for value in properties for part in ("-p", value)],
            sys.executable, "-E", "-s", "check.py"]


def run_check(path: str, source: str, check: str) -> str:
    Path(CHECK_ROOT).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CHECK_ROOT) as folder:
        Path(folder).chmod(0o755)
        Path(folder, path).write_text(source)
        Path(folder, "check.py").write_text(check)
        for written in (Path(folder, path), Path(folder, "check.py")):
            written.chmod(0o644)
        try:
            finished = subprocess.run(check_command(folder), capture_output=True, text=True,
                                      timeout=CHECK_TIMEOUT_SECONDS + SANDBOX_START_SECONDS)
        except subprocess.TimeoutExpired:
            return "check timed out"
        return "" if finished.returncode == 0 else (finished.stderr.strip().splitlines() or ["check failed"])[-1]


def sandbox_problem() -> str:
    try:
        return run_check("probe.py", "", SANDBOX_PROBE)
    except OSError as error:
        return f"{type(error).__name__}: {error}"


def code_eval(base: str, model: str, edit_tools: list, context: int = DEFAULT_CONTEXT_TOKENS, stop: Callable[[], bool] = never,
              show_inputs: bool = False) -> dict:
    results, speeds, errors, stopped_early = [], [], [], False
    for task in TASKS:
        if stop():
            stopped_early = True
            break
        source, history = task.source, [{"role": "system", "content": CODE_SYSTEM}, {"role": "user", "content":
                   f"{task.request}\n\n{task.path}:\n{numbered(task.source)}"}]
        started, replies, problem = time.monotonic(), [], ""
        try:
            for _ in range(MAX_TOOL_ROUNDS):
                reply = call(base, "/api/chat", {"model": model, "stream": False, "think": False, "keep_alive": -1, "tools": edit_tools,
                                                 "options": {**CODE_OPTIONS, "num_ctx": context}, "messages": history})
                replies.append(reply)
                calls = reply["message"].get("tool_calls") or []
                if not calls:
                    break
                source, problem = apply_edits(source, calls)
                history.append({"role": "assistant", "content": reply["message"].get("content") or "", "tool_calls": calls})
                for tool_call in calls:
                    history.append({"role": "tool", "content": problem or "Edited.", "tool_name": "edit_file"})
                if problem:
                    break
        except Exception as error:
            problem = f"{type(error).__name__}: {error}"
            errors.append(problem)
        failure = problem or ("no edit made" if source == task.source else run_check(task.path, source, task.check))
        speed_of_task = generated_rate(replies)
        speeds.append(speed_of_task)
        results.append({"task": task.name, "passed": not failure, "failure": failure, "seconds": round(time.monotonic() - started, 1),
                        "generated_tokens": token_total(replies, "eval_count"),
                        "tokens_per_second": shown(speed_of_task, replies, "eval_count", "eval_duration", show_inputs)})
    passed = sum(result["passed"] for result in results)
    tokens = token_total(results, "generated_tokens")
    seconds = sum(result["seconds"] for result in results)
    return {"passed": passed, "cases": len(results), "total_seconds": round(seconds, 1), "generated_tokens": tokens,
            "median_tokens_per_second": median_rate(speeds), "unavailable_speeds": unavailable_count(speeds), "results": results,
            "errors": errors, "stopped_early": stopped_early}


def vision_eval(base: str, model: str, images: Path, context: int = DEFAULT_CONTEXT_TOKENS, stop: Callable[[], bool] = never) -> dict:
    from e2e_battery import VISION_CASES
    from eval_scoring import Outcome, score, summarise
    results, stopped_early = [], False
    for case in VISION_CASES:
        if stop():
            stopped_early = True
            break
        picture = base64.b64encode((images / case.image).read_bytes()).decode()
        started = time.monotonic()
        try:
            reply = call(base, "/api/chat", {"model": model, "stream": False, "keep_alive": "1m", "options": {"num_ctx": context, "num_predict": 2048},
                                             "messages": [{"role": "user", "content": case.message, "images": [picture]}]})
            outcome = Outcome(reply["message"].get("content") or "", (), time.monotonic() - started)
        except Exception as error:
            outcome = Outcome("", (), time.monotonic() - started, f"{type(error).__name__}: {error}")
        results.append(score(case, outcome))
    return {"summary": summarise(results), "results": results, "stopped_early": stopped_early}


def stop_file_appeared(stop_file: str) -> bool:
    return bool(stop_file) and Path(stop_file).exists()


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark of a model server for Arty that speaks the engine's HTTP API")
    parser.add_argument("base", help="for example http://127.0.0.1:11438")
    parser.add_argument("label")
    parser.add_argument("--parts", default="speed,chat,code,vision")
    parser.add_argument("--model", default="qwen3:14b")
    parser.add_argument("--code-models", default="bonsai2.5-27b-ptq1:latest,qwen3.8-27b-q2:latest")
    parser.add_argument("--vision-model", default="qwen2.5vl:7b")
    parser.add_argument("--speed-models", default="bonsai2.5-27b-ptq1:latest,qwen3.8-27b-q2:latest")
    parser.add_argument("--cpu-models", default="qwen3-0.6b-q8:latest", help="models the cpu part runs without a GPU")
    parser.add_argument("--thread-counts", type=thread_counts, default=[0],
                        help="thread counts the cpu part compares, such as 0,4,6 (0 leaves the choice to the engine)")
    parser.add_argument("--context-models", default="qwen3:14b", help="models the context part looks for the longest useful prompt of")
    parser.add_argument("--context-lengths", type=context_lengths, default=CONTEXT_LENGTHS, help="text lengths in tokens, such as 2000,8000,32000")
    parser.add_argument("--context-seed", type=int, default=1, help="the same seed gives the same texts and questions")
    parser.add_argument("--context-seconds", type=seconds_above_zero, default=CONTEXT_SECONDS, help="the most time the context part takes per model")
    parser.add_argument("--least-recall", type=share, default=LEAST_RECALL, help="share of right answers a useful length needs")
    parser.add_argument("--most-first-word-seconds", type=seconds_above_zero, default=MOST_FIRST_WORD_SECONDS,
                        help="longest wait for the first word at a useful length")
    parser.add_argument("--context-from-engine", action="store_true",
                        help="the context part asks with the context the engine itself chooses for the model, not --num-ctx")
    parser.add_argument("--prompt-models", default="qwen3:14b",
                        help="models the prompt part reads the system prompt with, afresh, from memory and from disk")
    parser.add_argument("--prompt-tools", type=int, default=0,
                        help="how many made-up tools the prompt part sends, marked as fixed like the system prompt (default: none)")
    parser.add_argument("--support", required=True, help="folder with eval_scoring.py, e2e_battery.py and eval_images/")
    parser.add_argument("--system-prompt", required=True)
    parser.add_argument("--tools", required=True, help="the brain's native tool definitions (JSON list)")
    parser.add_argument("--edit-tools", required=True, help="the CLI's read_file and edit_file definitions (JSON list)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-ctx", type=int, default=DEFAULT_CONTEXT_TOKENS, help="context size sent with every request")
    parser.add_argument("--show-inputs", action="store_true", help="report the token counts and seconds behind every tokens-per-second figure")
    parser.add_argument("--stop-file", default="", help="when this file appears, finish the case in progress and stop")
    arguments = parser.parse_args()
    sys.path.insert(0, arguments.support)
    system_prompt = Path(arguments.system_prompt).read_text()
    tools = json.loads(Path(arguments.tools).read_text())
    edit_tools = json.loads(Path(arguments.edit_tools).read_text())
    output = Path(arguments.output)
    report = json.loads(output.read_text()) if output.exists() else {"label": arguments.label, "base": arguments.base}
    parts = arguments.parts.split(",")

    def save(key, value):
        report[key] = value
        output.write_text(json.dumps(report, indent=1))
        print(key, json.dumps(value)[:400], file=sys.stderr, flush=True)

    base, context = arguments.base, arguments.num_ctx
    stop = partial(stop_file_appeared, arguments.stop_file)
    save("num_ctx", context)
    jobs = []
    if "speed" in parts:
        jobs += [(f"speed:{model}", partial(speed, base, model, system_prompt, tools, context, arguments.show_inputs)) for model in arguments.speed_models.split(",")]
    if "cpu" in parts:
        jobs += [(f"cpu:{model}", partial(cpu_speed, base, model, system_prompt, tools, arguments.thread_counts, context, stop,
                                          arguments.show_inputs)) for model in arguments.cpu_models.split(",")]
    if "context" in parts:
        jobs += [(f"context:{model}", partial(context_eval, base, model, system_prompt, tools, arguments.context_lengths, arguments.context_seed,
                                              arguments.context_seconds, arguments.least_recall, arguments.most_first_word_seconds,
                                              ENGINE_S_CHOICE if arguments.context_from_engine else context, stop,
                                              arguments.show_inputs)) for model in arguments.context_models.split(",")]
    if "prompt" in parts:
        jobs += [(f"prompt:{model}", partial(prompt_eval, base, model, system_prompt, context, stop,
                                             tools=made_up_tools(arguments.prompt_tools))) for model in arguments.prompt_models.split(",")]
    if "chat" in parts:
        jobs.append((f"chat:{arguments.model}", partial(chat_eval, base, arguments.model, system_prompt, tools, context, stop)))
    if "code" in parts:
        problem = sandbox_problem()
        if problem:
            save("code", {"skipped": f"sandbox check failed: {problem}"})
        else:
            jobs += [(f"code:{model}", partial(code_eval, base, model, edit_tools, context, stop, arguments.show_inputs)) for model in arguments.code_models.split(",")]
    if "vision" in parts:
        images = Path(arguments.support) / "eval_images"
        jobs.append((f"vision:{arguments.vision_model}", partial(vision_eval, base, arguments.vision_model, images, context, stop)))
    for key, run in jobs:
        if stop():
            break
        save(key, run())
    if stop():
        save("stopped", f"stop file {arguments.stop_file} appeared")
    return 0


if __name__ == "__main__":
    sys.exit(main())
