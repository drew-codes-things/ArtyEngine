import json
import logging
import re
from contextlib import closing

from . import toolcalls

log = logging.getLogger("arty-engine.streamcalls")

LONGEST_BLANK_RUN = 16
OPENER_KEYS = ("name", "arguments")
CALL_FRAMES = ("```json", "<tool_call>", "</tool_call>", "```")
FRAME_START = re.compile(r"[{<`]")
OPENING_KEY = re.compile(r'\{\s*"(name|arguments)"\s*:\s*')
UNFINISHED_TOKEN = re.compile(r"[\w.+\\-]{0,6}")
UNTERMINATED_STRING = "Unterminated string"
BLANKS = " \n\t\r"
WITHOUT_STATS = ("usage", "timings")
REFUTED = "refuted"
UNDECIDED = "undecided"


def choice_of(event):
    choices = event.get("choices") if isinstance(event, dict) else None
    return choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None


def delta_of(choice: dict) -> dict:
    delta = choice.get("delta")
    return delta if isinstance(delta, dict) else {}


def reshaped(event: dict, delta: dict, finish, keep_stats: bool = False) -> dict:
    choice = choice_of(event) or {"index": 0}
    kept = {key: value for key, value in event.items() if keep_stats or key not in WITHOUT_STATS}
    return {**kept, "choices": [{**choice, "delta": delta, "finish_reason": finish}, *(event.get("choices") or [])[1:]]}


def content_chunk(event: dict, text: str) -> dict:
    return reshaped(event, {"content": text}, None)


def call_chunk(event: dict, calls: list) -> dict:
    pieces = [{"index": index, "id": call["id"], "type": "function", "function": call["function"]} for index, call in enumerate(calls)]
    return reshaped(event, {"tool_calls": pieces}, None)


def stats_of(events: list) -> dict:
    found = {}
    for event in events:
        for name in WITHOUT_STATS:
            if event.get(name):
                found[name] = event[name]
    return found


class Gathered:
    def __init__(self):
        self.content = ""
        self.calls: dict[int, dict] = {}
        self.finish = None

    def add(self, event: dict) -> None:
        choice = choice_of(event)
        if choice is None:
            return
        delta = delta_of(choice)
        if isinstance(delta.get("content"), str):
            self.content += delta["content"]
        for piece in delta.get("tool_calls") or []:
            self._add_call_piece(piece)
        if choice.get("finish_reason"):
            self.finish = choice["finish_reason"]

    def _add_call_piece(self, piece: dict) -> None:
        slot = self.calls.setdefault(int(piece.get("index", len(self.calls))),
                                     {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
        if piece.get("id"):
            slot["id"] = piece["id"]
        function = piece.get("function") or {}
        slot["function"]["name"] += function.get("name") or ""
        slot["function"]["arguments"] += function.get("arguments") or ""

    def reply(self) -> dict:
        message = {"role": "assistant", "content": self.content}
        if self.calls:
            message["tool_calls"] = [self.calls[index] for index in sorted(self.calls)]
        return {"choices": [{"index": 0, "finish_reason": self.finish or "stop", "message": message}]}


def opener_verdict(rest: str):
    stripped = rest.lstrip(BLANKS)
    if len(rest) - len(stripped) > LONGEST_BLANK_RUN:
        return REFUTED
    if not stripped:
        return UNDECIDED
    for key in OPENER_KEYS:
        literal = f'"{key}"'
        if literal.startswith(stripped):
            return UNDECIDED
        if stripped.startswith(literal):
            after = stripped[len(literal):]
            tail = after.lstrip(BLANKS)
            if len(after) - len(tail) > LONGEST_BLANK_RUN:
                return REFUTED
            if not tail:
                return UNDECIDED
            if tail[0] == ":":
                return "open"
    return REFUTED


def frames_then_object(tail: str):
    position = 0
    while True:
        while position < len(tail) and tail[position] in BLANKS:
            position += 1
        if position == len(tail):
            return UNDECIDED, 0
        rest = tail[position:]
        if any(frame.startswith(rest) and len(frame) > len(rest) for frame in CALL_FRAMES):
            return UNDECIDED, 0
        frame = next((frame for frame in CALL_FRAMES if rest.startswith(frame)), None)
        if frame is None:
            break
        position += len(frame)
    if tail[position] != "{":
        return REFUTED, 0
    return opener_verdict(tail[position + 1:]), position


def may_still_grow(tail: str, error: json.JSONDecodeError) -> bool:
    if error.msg.startswith(UNTERMINATED_STRING):
        return True
    return UNFINISHED_TOKEN.fullmatch(tail[error.pos:]) is not None


def names_a_declared_tool(tail: str, position: int, tools: dict):
    opening = OPENING_KEY.match(tail, position)
    if opening is None or opening.group(1) != "name":
        return True
    value = tail[opening.end():]
    if not value:
        return UNDECIDED
    if value[0] != '"':
        return False
    try:
        name, _ = json.JSONDecoder().raw_decode(value)
    except ValueError:
        return UNDECIDED
    return name in tools


def judged(tail: str, tools: dict):
    verdict, position = frames_then_object(tail)
    if verdict != "open":
        return verdict, 0
    named = names_a_declared_tool(tail, position, tools)
    if named is not True:
        return (UNDECIDED if named == UNDECIDED else REFUTED), 0
    try:
        value, end = json.JSONDecoder().raw_decode(tail, position)
    except json.JSONDecodeError as error:
        return (UNDECIDED if may_still_grow(tail, error) else REFUTED), 0
    return ("call" if toolcalls.call_in(value, tools) else "object"), end


def before_leftovers(text: str, start: int) -> int:
    while start > 0 and text[start - 1] in toolcalls.BEFORE_LEFTOVERS:
        start -= 1
    return start


def release_point(text: str, tools: dict) -> int:
    position = 0
    while True:
        found = FRAME_START.search(text, position)
        if found is None:
            return len(text)
        verdict, end = judged(text[found.start():], tools)
        if verdict in (UNDECIDED, "call"):
            return before_leftovers(text, found.start())
        position = found.start() + (end if verdict == "object" else 1)


class TextHold:
    def __init__(self, tools: dict):
        self.tools = tools
        self.pending = ""

    def feed(self, text: str) -> str:
        self.pending += text
        cut = release_point(self.pending, self.tools)
        released, self.pending = self.pending[:cut], self.pending[cut:]
        return released

    def take(self) -> str:
        taken, self.pending = self.pending, ""
        return taken


class PromptCalls:
    def __init__(self, tools: dict, tool_choice):
        self.tools = tools
        self.tool_choice = tool_choice
        self.hold = TextHold(tools)
        self.gathered = Gathered()
        self.prelude: list[dict] = []
        self.sent_text = False
        self.finished = False
        self.last = None

    def feed(self, event: dict) -> list[dict]:
        choice = choice_of(event)
        if self.finished or choice is None:
            return self._send([event])
        self.gathered.add(event)
        self.last = event
        delta = delta_of(choice)
        text = delta.get("content") if isinstance(delta.get("content"), str) else ""
        carried = {key: value for key, value in delta.items() if key != "content"}
        out = []
        calls = carried.pop("tool_calls", None)
        if carried.get("reasoning_content"):
            out.append(reshaped(event, carried, None))
        elif carried and not calls and not choice.get("finish_reason"):
            self.prelude.append(reshaped(event, carried, None))
        if text and (released := self.hold.feed(text)):
            self.sent_text = True
            out.append(content_chunk(event, released))
        if calls:
            if held := self.hold.take():
                self.sent_text = True
                out.append(content_chunk(event, held))
            out.append(reshaped(event, {"tool_calls": calls}, None))
        sent = self._send(out)
        return sent + self.finish(event) if choice.get("finish_reason") else sent

    def finish(self, event: dict) -> list[dict]:
        self.finished = True
        settled = toolcalls.settle(self.gathered.reply(), self.tools, self.tool_choice)
        message, choice = toolcalls.message_and_choice(settled)
        pending = self.hold.take()
        calls, text = [], pending
        if message.get("tool_calls") and not self.gathered.calls and (recovered := toolcalls.spoken_call(pending, self.tools)):
            calls, text = [recovered[0]], recovered[1]
        out = []
        if text:
            out.append(content_chunk(event, f" {text}" if self.sent_text and calls else text))
        if calls:
            out.append(call_chunk(event, calls))
        finish = choice["finish_reason"] if calls else (choice_of(event) or {}).get("finish_reason")
        out.append(reshaped(event, {}, finish, keep_stats=True))
        return self._send(out)

    def _send(self, events: list[dict]) -> list[dict]:
        if not events:
            return []
        sent, self.prelude = [*self.prelude, *events], []
        return sent


def collected(events) -> tuple[list[dict], Gathered]:
    gathered, kept = Gathered(), []
    with closing(events):
        for event in events:
            gathered.add(event)
            kept.append(event)
    return kept, gathered


def replayed(events: list[dict], settled: dict, earlier: dict):
    message, choice = toolcalls.message_and_choice(settled)
    finishing = next((event for event in reversed(events) if (found := choice_of(event)) and found.get("finish_reason")), None)
    shown, trailing = [], []
    for event in events:
        found = choice_of(event)
        if found is None:
            trailing.append(event)
            continue
        kept = {key: value for key, value in delta_of(found).items() if key not in ("content", "tool_calls")}
        if kept:
            shown.append(reshaped(event, kept, None))
    template = finishing or events[-1]
    if message.get("content"):
        shown.append(content_chunk(template, message["content"]))
    if message.get("tool_calls"):
        shown.append(call_chunk(template, message["tool_calls"]))
    final = reshaped(template, {}, choice["finish_reason"], keep_stats=True)
    ordered = [*shown, final, *trailing]
    for name in WITHOUT_STATS:
        if earlier.get(name):
            index = next((at for at in range(len(ordered) - 1, -1, -1) if ordered[at].get(name)), ordered.index(final))
            ordered[index] = toolcalls.with_usage_of_both(ordered[index], {name: earlier[name]})
    return ordered


def required_stream(open_stream, body: dict, tools: dict):
    tool_choice = body.get("tool_choice")
    events, gathered = collected(open_stream(body))
    settled = toolcalls.settle(gathered.reply(), tools, tool_choice)
    earlier = {}
    if settled is None:
        log.info("no valid tool call came back although one was required; asking once more")
        earlier = stats_of(events)
        events, gathered = collected(open_stream({**body, "messages": [*body["messages"], toolcalls.CORRECTION]}))
        settled = toolcalls.settle(gathered.reply(), tools, tool_choice)
        if settled is None:
            raise toolcalls.NoValidCall("the model did not make a valid tool call, even after being asked once more")
    yield from replayed(events, settled, earlier)


def prompt_stream(open_stream, body: dict, tools: dict):
    guard = PromptCalls(tools, body.get("tool_choice"))
    with closing(open_stream(body)) as events:
        for event in events:
            yield from guard.feed(event)
        if guard.last is not None and not guard.finished:
            yield from guard.finish(guard.last)


def guarded_stream(open_stream, body: dict, fail):
    tools = toolcalls.declared_tools(body.get("tools"))
    tool_choice = body.get("tool_choice")
    if not tools or tool_choice == toolcalls.NO_CALLS_CHOICE:
        yield from open_stream(body)
        return
    run = required_stream if toolcalls.requires_call(tool_choice) else prompt_stream
    try:
        yield from run(open_stream, body, tools)
    except toolcalls.ToolCallError as error:
        raise fail(str(error)) from error
