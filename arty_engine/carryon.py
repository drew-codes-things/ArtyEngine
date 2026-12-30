import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .guessahead import NO_GUESSES
from .promptdisk import MARK_FIELD
from .runner import CHAT_ROUTE
from .streamcalls import choice_of, delta_of, reshaped
from .toolcalls import LENGTH_STOP, NO_CALLS_CHOICE, TOOL_STOP, is_number, requires_call, tool_call
from .translate import OPTION_FIELDS, THINK_CLOSE, THINK_OPEN, RequestError, is_context_overflow
from .turns import Preempted, Turn, too_late

CARRY_ON_FIELD = "carry_on"
TEXT_ROUTE = "/completion"
TEMPLATE_ROUTE = "/apply-template"
PROPS_ROUTE = "/props"
CALL_OPEN, CALL_CLOSE = "<tool_call>", "</tool_call>"
CALL_FORM = "<args-json-object>"
STOP = "stop"
CUT_BY_LENGTH = ("limit", LENGTH_STOP)
LIMIT_FIELDS = ("n_predict", "max_completion_tokens", "max_tokens")
PASSED_ON = (*OPTION_FIELDS.values(), "n_keep", "cache_prompt", *NO_GUESSES)
SHAPES_NOTHING_LATER = ("model", "messages", "stream", "stream_options", "tools", "tool_choice", "parallel_tool_calls",
                        "chat_template_kwargs", "reasoning_effort", "user", "n", "logprobs", "id_slot", MARK_FIELD, *LIMIT_FIELDS)
PLAIN_FORMAT = {"type": "text"}
LOOK_SECONDS = 1.0
NOTE_SECONDS = 10.0
BLANKS = " \n\t\r"


@dataclass(frozen=True)
class Route:
    events: Callable
    ask: Callable


def asks_to_carry_on(request: dict) -> bool:
    asked = request.get(CARRY_ON_FIELD)
    if asked is not None and not isinstance(asked, bool):
        raise RequestError(f"{CARRY_ON_FIELD} must be true or false")
    if asked and (request.get("n") not in (None, 1) or request.get("logprobs")):
        raise RequestError(f"{CARRY_ON_FIELD} takes one answer (n) and no logprobs")
    return bool(asked)


class WaitNotes:
    def __init__(self, write, clock=time.monotonic):
        self.write = write
        self.clock = clock
        self.noted_at: float | None = None

    def waiting(self) -> None:
        now = self.clock()
        if self.noted_at is None or now - self.noted_at >= NOTE_SECONDS:
            self.noted_at = now
            self.write(True)

    def over(self) -> None:
        if self.noted_at is not None:
            self.noted_at = None
            self.write(False)


def text_messages_only(messages) -> bool:
    contents = [message.get("content") for message in messages or [] if isinstance(message, dict)]
    parts = [part for content in contents if isinstance(content, list) for part in content]
    return all(isinstance(part, dict) and part.get("type") == "text" for part in parts)


def can_be_taken_up_later(body: dict) -> bool:
    given = {name: value for name, value in body.items() if value is not None}
    if given.pop("response_format", PLAIN_FORMAT) != PLAIN_FORMAT or requires_call(given.get("tool_choice")):
        return False
    return not set(given) - set(PASSED_ON) - set(SHAPES_NOTHING_LATER) and text_messages_only(given.get("messages"))


@dataclass(frozen=True)
class Form:
    prompt: str = ""
    has_calls: bool = False
    tags_its_thinking: bool = False
    is_known: bool = False

    @property
    def opens_thinking(self) -> bool:
        return self.prompt.rstrip().endswith(THINK_OPEN)


def form_of(route: Route, body: dict) -> Form:
    if not can_be_taken_up_later(body):
        return Form()
    prompt = route.ask(TEMPLATE_ROUTE, {**body, "stream": False}).get("prompt")
    if not isinstance(prompt, str) or not prompt:
        return Form()
    template = route.ask(PROPS_ROUTE).get("chat_template")
    has_calls = bool(body.get("tools")) and body.get("tool_choice") != NO_CALLS_CHOICE
    writes_calls_as_known = CALL_OPEN in prompt and CALL_FORM in prompt
    return Form(prompt, has_calls, isinstance(template, str) and THINK_CLOSE in template, not has_calls or writes_calls_as_known)


@dataclass
class Written:
    thinking: str = ""
    content: str = ""
    calls: list = field(default_factory=list)
    tokens: int = 0

    def __bool__(self) -> bool:
        return bool(self.thinking or self.content or self.calls)

    @property
    def is_past_thinking(self) -> bool:
        return bool(self.content or self.calls)

    def add(self, delta: dict, tokens: int) -> None:
        self.thinking += delta.get("reasoning_content") or ""
        self.content += delta.get("content") or ""
        self.calls += delta.get("tool_calls") or []
        self.tokens = tokens

    def as_text(self, form: Form) -> str:
        text = ""
        if self.thinking and not form.opens_thinking:
            text = f"{THINK_OPEN}\n"
        elif form.prompt.endswith(THINK_OPEN):
            text = "\n"
        text += self.thinking
        if self.is_past_thinking and (self.thinking or form.opens_thinking):
            text = f"{text.rstrip(BLANKS)}\n{THINK_CLOSE}\n\n"
        text += self.content
        for call in self.calls:
            text += ("" if not text or text.endswith("\n") else "\n") + call_text(call)
        return text


def call_text(call: dict) -> str:
    function = call["function"]
    try:
        arguments = json.dumps(json.loads(function["arguments"] or "{}"), ensure_ascii=False)
    except (ValueError, RecursionError):
        arguments = function["arguments"]
    return f'{CALL_OPEN}\n{{"name": {json.dumps(function["name"])}, "arguments": {arguments}}}\n{CALL_CLOSE}\n'


def beginning_of(text: str, tag: str) -> int:
    return next((length for length in range(min(len(tag) - 1, len(text)), 0, -1) if tag.startswith(text[-length:])), 0)


class PlainText:
    def __init__(self, form: Form, written: Written):
        self.is_thinking = not written.is_past_thinking and bool(written.thinking or form.opens_thinking)
        self.has_calls = form.has_calls
        self.in_call = False
        self.after_thinking = False
        self.calls = len(written.calls)
        self.pending = ""

    def feed(self, text: str) -> list[dict]:
        self.pending += text
        deltas = []
        while (found := self._step()) is not None:
            deltas += [delta for delta in found if any(delta.values())]
        return deltas

    def finish(self, is_cut: bool = False) -> list[dict]:
        rest, self.pending = (CALL_OPEN if self.in_call else "") + self.pending, ""
        if is_cut and not self.is_thinking and self.has_calls:
            rest = "" if self.in_call else rest[:len(rest) - beginning_of(rest, CALL_OPEN)]
        if not rest.strip() and (self.is_thinking or self.after_thinking):
            return []
        return [{"reasoning_content" if self.is_thinking else "content": rest}] if rest else []

    def _step(self) -> list[dict] | None:
        if self.is_thinking:
            return self._thinking()
        if self.in_call:
            return self._call()
        return self._content()

    def _cut(self, tag: str) -> tuple[str, bool]:
        before, found, after = self.pending.partition(tag)
        if found:
            self.pending = after
            return before, True
        keep = beginning_of(self.pending, tag)
        ready = self.pending[:len(self.pending) - keep]
        self.pending = self.pending[len(ready):]
        return ready, False

    def _thinking(self) -> list[dict] | None:
        ready, closed = self._cut(THINK_CLOSE)
        if closed:
            self.is_thinking, self.after_thinking = False, True
            return [{"reasoning_content": ready.rstrip(BLANKS)}]
        settled = ready.rstrip(BLANKS)
        self.pending = ready[len(settled):] + self.pending
        return [{"reasoning_content": settled}] if settled else None

    def _content(self) -> list[dict] | None:
        if self.after_thinking:
            self.pending = self.pending.lstrip(BLANKS)
        if not self.has_calls:
            ready, self.pending, opened = self.pending, "", False
        else:
            ready, opened = self._cut(CALL_OPEN)
            settled = ready.rstrip(BLANKS)
            self.pending = ("" if opened else ready[len(settled):]) + self.pending
            ready = settled
        self.in_call = opened
        self.after_thinking = self.after_thinking and not ready and not opened
        return [{"content": ready}] if ready or opened else None

    def _call(self) -> list[dict] | None:
        inside, closed, after = self.pending.partition(CALL_CLOSE)
        if not closed:
            return None
        self.pending, self.in_call = after.lstrip(BLANKS), False
        try:
            said = json.loads(inside)
        except (ValueError, RecursionError):
            said = None
        if not isinstance(said, dict) or not isinstance(said.get("name"), str):
            return [{"content": f"{CALL_OPEN}{inside}{CALL_CLOSE}"}]
        self.calls += 1
        arguments = said.get("arguments") or {}
        made = tool_call(said["name"], arguments)
        return [{"tool_calls": [{"index": self.calls - 1, **made}]}]


class WholeCalls:
    def __init__(self):
        self.open: dict[int, dict] = {}
        self.tokens = 0

    def feed(self, pieces: list) -> list[dict]:
        done = []
        for piece in pieces:
            index = int(piece.get("index", len(self.open)))
            if index not in self.open:
                done += self.finish()
            call = self.open.setdefault(index, {"index": index, "id": "", "type": "function", "function": {"name": "", "arguments": ""}})
            call["id"] = piece.get("id") or call["id"]
            function = piece.get("function") or {}
            for name in call["function"]:
                call["function"][name] += function.get(name) or ""
        return done

    def finish(self) -> list[dict]:
        done = [self.open[index] for index in sorted(self.open)]
        self.open = {}
        return done


def number_in(source, name: str):
    value = source.get(name) if isinstance(source, dict) else None
    return value if is_number(value) else 0


@dataclass
class Spent:
    prompt_tokens: int = 0
    timings: dict = field(default_factory=dict)

    def note_prompt(self, tokens: int) -> None:
        self.prompt_tokens = self.prompt_tokens or max(0, tokens)

    def add(self, timings: dict, tokens: int) -> None:
        if not self.timings:
            self.timings = {name: number_in(timings, name) for name in ("prompt_n", "cache_n", "prompt_ms", "predicted_ms")}
        else:
            for name in ("prompt_ms", "predicted_ms"):
                self.timings[name] += number_in(timings, name)
        self.timings["predicted_n"] = tokens

    def stats(self, tokens: int) -> dict:
        usage = {"completion_tokens": tokens, "prompt_tokens": self.prompt_tokens, "total_tokens": tokens + self.prompt_tokens}
        return {"usage": usage, "timings": {**self.timings, "predicted_n": tokens}}


def limit_of(body: dict) -> int | None:
    limit = next((body[name] for name in LIMIT_FIELDS if is_number(body.get(name))), None)
    return None if limit is None or limit < 0 else int(limit)


class Part:
    def __init__(self, carried: "Carried", body: dict, shows_usage: bool):
        self.carried = carried
        self.body = body
        self.shows_usage = shows_usage
        self.form: Form | None = None
        self.kept: list[dict] = []
        self.written = Written()
        self.spent = Spent()
        self.head: dict = {}
        self.is_done = False
        self.is_held_back = False

    def events(self, route: Route):
        yield from list(self.kept)
        if self.is_done:
            self.carried.note_end(is_whole=False)
            return
        if self.form is None:
            self.form = form_of(route, self.body)
            self.is_held_back = not self.form.is_known
        held = []
        for event in self._fresh(route):
            if self.is_held_back:
                held.append(event)
                continue
            self.kept.append(event)
            yield event
        self.kept += held
        self.is_done = True
        yield from held

    def _fresh(self, route: Route):
        if self.written and self.is_held_back:
            self.carried.begun_again += 1
            self.written, self.head = Written(), {}
        if self.written:
            return self._going_on(route)
        return self._from_the_start(route)

    def _from_the_start(self, route: Route):
        asked = {**self.body, "stream": True, "stream_options": {"include_usage": True}, "timings_per_token": True}
        calls, timings, count = WholeCalls(), {}, 0
        self.spent = Spent()
        try:
            for event in self.carried.watched(route.events(CHAT_ROUTE, asked)):
                self.head = self.head or {name: value for name, value in event.items() if name not in ("choices", "usage", "timings")}
                timings = event.get("timings") or timings
                choice = choice_of(event)
                if choice is None:
                    if self.shows_usage:
                        yield event
                    continue
                self.spent.note_prompt(number_in(timings, "prompt_n") + number_in(timings, "cache_n"))
                delta, finish = delta_of(choice), choice.get("finish_reason")
                count = number_in(timings, "predicted_n") or count + bool(any(delta.get(name) for name in ("content", "reasoning_content",
                                                                                                        "tool_calls")))
                yield from self._shown(event, delta, calls, count, bool(finish))
                if finish:
                    yield reshaped(event, {}, finish, keep_stats=True)
            self.carried.note_end(is_whole=True)
        except Preempted:
            self.spent.add(timings, self.written.tokens)
            raise

    def _shown(self, event: dict, delta: dict, calls: WholeCalls, count: int, is_last: bool):
        pieces = delta.get("tool_calls")
        said = {name: value for name, value in delta.items() if name != "tool_calls" and value}
        whole = calls.feed(pieces or []) + (calls.finish() if is_last else [])
        tokens_of_calls = calls.tokens
        if pieces:
            calls.tokens = count
        if said.get("reasoning_content") and not self.form.tags_its_thinking:
            self.is_held_back = True
        if said and not (self.kept and set(said) == {"role"}):
            self.written.add(said, count)
            yield reshaped(event, said, None)
        if whole:
            self.written.add({"tool_calls": whole}, tokens_of_calls)
            yield reshaped(event, {"tool_calls": whole}, None)

    def _going_on(self, route: Route):
        before, limit = self.written.tokens, limit_of(self.body)
        left = -1 if limit is None else limit - before
        if limit is not None and left <= 0:
            self.carried.note_end(is_whole=False)
            yield from self._ending(LENGTH_STOP)
            return
        text = PlainText(self.form, self.written)
        asked = {**{name: self.body[name] for name in PASSED_ON if self.body.get(name) is not None},
                 "prompt": self.form.prompt + self.written.as_text(self.form), "n_predict": left, "stream": True,
                 "timings_per_token": True, "preserved_tokens": [THINK_OPEN, THINK_CLOSE, CALL_OPEN, CALL_CLOSE]}
        timings, count, stopped_by = {}, 0, ""
        try:
            for event in self.carried.watched(route.events(TEXT_ROUTE, asked)):
                timings = event.get("timings") or timings
                count = number_in(event, "tokens_predicted") or count + bool(event.get("content"))
                evaluated = number_in(event, "tokens_evaluated")
                self.spent.note_prompt(evaluated - before)
                before = max(before, evaluated - self.spent.prompt_tokens)
                deltas = text.feed(event.get("content") or "")
                if event.get("stop"):
                    stopped_by = event.get("stop_type") or (LENGTH_STOP if event.get("stopped_limit") else STOP)
                    deltas += text.finish(is_cut=stopped_by in CUT_BY_LENGTH)
                elif limit is not None and before + count >= limit:
                    stopped_by = LENGTH_STOP
                    deltas += text.finish(is_cut=True)
                for delta in deltas:
                    self.written.add(delta, before + count)
                    yield self._chunk(delta, None)
                if event.get("stop"):
                    self.carried.note_end(is_whole=True)
                if stopped_by:
                    break
        except Preempted:
            self.spent.add(timings, self.written.tokens)
            raise
        except Exception as error:
            if not is_context_overflow(str(error)):
                raise
            stopped_by = "limit"
            self.carried.note_end(is_whole=False)
        self.written.tokens = before + count
        self.spent.add(timings, self.written.tokens)
        yield from self._ending(LENGTH_STOP if stopped_by in CUT_BY_LENGTH else TOOL_STOP if self.written.calls else STOP)

    def _chunk(self, delta: dict, finish) -> dict:
        return {**self.head, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    def _ending(self, finish: str):
        stats = self.spent.stats(self.written.tokens)
        if self.shows_usage:
            yield self._chunk({}, finish)
            yield {**self.head, "choices": [], **stats}
        else:
            yield {**self._chunk({}, finish), "timings": stats["timings"]}


def whole_reply(events) -> dict:
    head, reply = {}, {}
    message = {"role": "assistant", "content": ""}
    finish = None
    for event in events:
        head = head or {name: value for name, value in event.items() if name != "choices"}
        reply.update({name: event[name] for name in ("usage", "timings") if event.get(name)})
        choice = choice_of(event)
        if choice is None:
            continue
        delta = delta_of(choice)
        message["content"] += delta.get("content") or ""
        if delta.get("reasoning_content"):
            message["reasoning_content"] = message.get("reasoning_content", "") + delta["reasoning_content"]
        if delta.get("tool_calls"):
            message.setdefault("tool_calls", []).extend({name: value for name, value in call.items() if name != "index"}
                                                        for call in delta["tool_calls"])
        finish = choice.get("finish_reason") or finish
    return {**head, "object": "chat.completion", "choices": [{"index": 0, "finish_reason": finish, "message": message}], **reply}


class Carried:
    def __init__(self, seconds: float | None = None, clock=time.monotonic):
        self.clock = clock
        self.seconds = seconds
        self.began = clock()
        self.waited = 0.0
        self.stops = 0
        self.begun_again = 0
        self.parts: list[Part] = []
        self.position = 0
        self.turn: Turn | None = None
        self.looked_at = 0.0

    def begin_attempt(self) -> None:
        self.position = 0

    def note_end(self, is_whole: bool) -> None:
        self.turn.was_cut = not is_whole

    def seconds_left(self) -> float:
        return float("inf") if self.seconds is None else self.began + self.seconds - self.clock()

    def check_time(self) -> None:
        if self.seconds_left() <= 0:
            raise too_late(f"an answer may take {self.seconds:g} s in all")

    def watched(self, events):
        for event in events:
            self.note_end(is_whole=False)
            yield event
            if self.clock() - self.looked_at >= LOOK_SECONDS:
                self.looked_at = self.clock()
                self.check_time()
                if self.turn.gone():
                    raise ConnectionResetError("the client went away during its answer")

    def stream(self, route: Route, body: dict):
        shows_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        return self._part_events(route, body, shows_usage)

    def post(self, route: Route, body: dict) -> dict:
        return whole_reply(self._part_events(route, body, shows_usage=True))

    def _part_events(self, route: Route, body: dict, shows_usage: bool):
        if self.position == len(self.parts):
            self.parts.append(Part(self, body, shows_usage))
        part = self.parts[self.position]
        self.position += 1
        try:
            yield from part.events(route)
        except (Preempted, GeneratorExit):
            raise
        except Exception:
            self.check_time()
            if not part.kept:
                self.parts.remove(part)
                self.position -= 1
            raise

    def describe(self, state: str, model: str) -> dict:
        return {"state": state, "model": model, "seconds": round(self.clock() - self.began, 1), "waited_seconds": round(self.waited, 1),
                "stops": self.stops, "begun_again": self.begun_again}


def carried_turn(kind: str, gone, seconds: float | None = None) -> Turn:
    carried = Carried(seconds)
    turn = Turn(kind, gone, may_stop=True, carried=carried)
    carried.turn = turn
    return turn

