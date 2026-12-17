import json
import logging
import re
import uuid

from .schemacheck import Unsupported, fits

log = logging.getLogger("arty-engine.toolcalls")

REQUIRED_CHOICE = "required"
NO_CALLS_CHOICE = "none"
CORRECTION = {"role": "user", "content": "Call one of the given tools now. Answer with the tool call only."}
CALL_OPENER = re.compile(r'\{\s*"name"\s*:')
CALL_TAGS = re.compile(r"</?tool_call>")
FENCE_OPENING = re.compile(r"```(?:json)?\s*$")
FENCE_CLOSING = re.compile(r"^\s*```")
BEFORE_LEFTOVERS = " \n,["
AFTER_LEFTOVERS = " \n,]"
USAGE_TIMINGS = ("prompt_n", "cache_n", "predicted_n", "prompt_ms", "predicted_ms")
LENGTH_STOP = "length"
TOOL_STOP = "tool_calls"


class ToolCallError(Exception):
    pass


class NoValidCall(ToolCallError):
    pass


class TruncatedCall(ToolCallError):
    pass


def tool_function(tool) -> dict | None:
    if not isinstance(tool, dict) or tool.get("type") != "function":
        return None
    function = tool.get("function")
    if not isinstance(function, dict) or not isinstance(function.get("name"), str):
        return None
    return function


def declared_tools(tools) -> dict:
    if not isinstance(tools, list):
        return {}
    functions = [tool_function(tool) for tool in tools]
    return {function["name"]: function.get("parameters") or {} for function in functions if function}


def forced_name(tool_choice) -> str | None:
    if isinstance(tool_choice, dict):
        function = tool_choice.get("function")
        return function.get("name") if isinstance(function, dict) else None
    return None


def requires_call(tool_choice) -> bool:
    return tool_choice == REQUIRED_CHOICE or forced_name(tool_choice) is not None


def arguments_fit(schema: dict, arguments) -> bool:
    try:
        return fits(schema, arguments)
    except Unsupported as problem:
        log.warning("a tool schema cannot be checked, so its call is taken as it is: %s", problem)
        return True


def parsed_arguments(raw):
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw) if raw else {}
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def is_valid_call(call, tools: dict, only: str | None) -> bool:
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict) or function.get("name") not in tools:
        return False
    if only is not None and function["name"] != only:
        return False
    arguments = parsed_arguments(function.get("arguments"))
    return arguments is not None and arguments_fit(tools[function["name"]], arguments)


def objects_in(text: str) -> list[tuple[int, int, dict]]:
    decoder = json.JSONDecoder()
    found, position = [], 0
    while (start := text.find("{", position)) != -1:
        try:
            value, end = decoder.raw_decode(text, start)
        except ValueError:
            position = start + 1
            continue
        found.append((start, end, value))
        position = end
    return found


def call_in(value, tools: dict):
    if not isinstance(value, dict) or set(value) != {"name", "arguments"}:
        return None
    arguments = value["arguments"]
    if value["name"] not in tools or not isinstance(arguments, dict) or not arguments_fit(tools[value["name"]], arguments):
        return None
    return value["name"], arguments


def tool_call(name: str, arguments: dict) -> dict:
    return {"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}


def spoken_call(content: str, tools: dict):
    candidates = objects_in(content)
    if len(candidates) != 1:
        return None
    start, end, value = candidates[0]
    if not (call := call_in(value, tools)):
        return None
    before = FENCE_OPENING.sub("", CALL_TAGS.sub("", content[:start])).rstrip(BEFORE_LEFTOVERS)
    after = FENCE_CLOSING.sub("", CALL_TAGS.sub("", content[end:])).lstrip(AFTER_LEFTOVERS)
    return tool_call(*call), " ".join(part for part in (before.strip(), after.strip()) if part)


def is_cut_mid_call(message: dict, content: str, tools: dict, only: str | None) -> bool:
    if not all(is_valid_call(call, tools, only) for call in message.get("tool_calls") or []):
        return True
    finished = [(start, end) for start, end, _ in objects_in(content)]
    return any(not any(start <= opener.start() < end for start, end in finished) for opener in CALL_OPENER.finditer(content))


def message_and_choice(reply: dict):
    choices = reply.get("choices") if isinstance(reply, dict) else None
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
    message = choice.get("message") if choice else None
    return (message, choice) if isinstance(message, dict) else (None, None)


def with_calls(reply: dict, choice: dict, message: dict, calls: list, content: str) -> dict:
    shaped = {**message, "content": content, "tool_calls": calls}
    finish = LENGTH_STOP if choice.get("finish_reason") == LENGTH_STOP else TOOL_STOP
    return {**reply, "choices": [{**choice, "message": shaped, "finish_reason": finish}, *reply["choices"][1:]]}


def settle(reply: dict, tools: dict, tool_choice):
    message, choice = message_and_choice(reply)
    if message is None:
        return reply if not requires_call(tool_choice) else None
    content = message.get("content") if isinstance(message.get("content"), str) else ""
    only = forced_name(tool_choice)
    if choice.get("finish_reason") == LENGTH_STOP and is_cut_mid_call(message, content, tools, only):
        raise TruncatedCall("the reply was cut off in the middle of a tool call; raise the output limit and ask again")
    made = message.get("tool_calls") or []
    if made:
        if all(is_valid_call(call, tools, only) for call in made):
            return with_calls(reply, choice, message, made, "") if requires_call(tool_choice) else reply
        return None if requires_call(tool_choice) else reply
    if recovered := spoken_call(content, tools):
        call, rest = recovered
        if only is None or call["function"]["name"] == only:
            return with_calls(reply, choice, message, [call], "" if requires_call(tool_choice) else rest)
    return None if requires_call(tool_choice) else reply


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def added(first, second, names) -> dict:
    first, second = first or {}, second or {}
    return {name: first.get(name, 0) + second.get(name, 0) for name in names
            if (name in first or name in second) and is_number(first.get(name, 0)) and is_number(second.get(name, 0))}


def with_usage_of_both(settled: dict, first: dict) -> dict:
    shaped = dict(settled)
    usage = {*(first.get("usage") or {}), *(settled.get("usage") or {})}
    if usage:
        shaped["usage"] = {**settled.get("usage", {}), **added(first.get("usage"), settled.get("usage"), usage)}
    if first.get("timings") or settled.get("timings"):
        shaped["timings"] = {**settled.get("timings", {}), **added(first.get("timings"), settled.get("timings"), USAGE_TIMINGS)}
    return shaped


def answer_with_calls(post, body: dict) -> dict:
    tools = declared_tools(body.get("tools"))
    tool_choice = body.get("tool_choice")
    if not tools or tool_choice == NO_CALLS_CHOICE:
        return post(body)
    first = post(body)
    settled = settle(first, tools, tool_choice)
    if settled is not None:
        return settled
    log.info("no valid tool call came back although one was required; asking once more")
    retried = post({**body, "messages": [*body["messages"], CORRECTION]})
    settled = settle(retried, tools, tool_choice)
    if settled is None:
        raise NoValidCall("the model did not make a valid tool call, even after being asked once more")
    return with_usage_of_both(settled, first)
