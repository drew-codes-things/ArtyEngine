from .compat import RelayError
from .toolcalls import is_number

ROLES = ("system", "developer", "user", "assistant", "tool")
NUMBERS = ("temperature", "top_p", "min_p", "presence_penalty", "frequency_penalty", "repeat_penalty")
WHOLE_NUMBERS = ("top_k", "seed")
SWITCHES = ("stream", "parallel_tool_calls")
LIMITS_ON_LENGTH = ("max_tokens", "max_completion_tokens")
EFFORTS = ("none", "minimal", "low", "medium", "high")
CHOICES = ("none", "auto", "required")
IGNORED = ("user", "metadata", "store", "service_tier", "priority", "carry_on")
REPEATS = ("minItems", "maxItems", "minLength", "maxLength", "minProperties", "maxProperties")
EXPRESSIONS = ("pattern", "patternProperties")
NAMED_SCHEMAS = ("properties", "$defs", "definitions", "dependentSchemas", "dependencies")
DEFINITIONS = ("$defs", "definitions")
PLAIN_VALUES = ("enum", "const", "default", "example", "examples", "required", "dependentRequired")
OTHER_REFERENCES = ("$dynamicRef", "$recursiveRef")
MOST_REPEATS = 2000
MOST_REPEATS_IN_ALL = 20000
DEEPEST_SCHEMA = 24
MOST_SCHEMA_PARTS = 1000
MOST_PARTS_IN_ALL = 4000
LARGEST_IN_A_SCHEMA = 2 ** 64
MOST_STOPS = 16
MOST_TOOLS = 128
LARGEST_WHOLE_NUMBER = 2 ** 32 - 1


class Unwelcome(RelayError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(status, message)


def need(is_good, message: str) -> None:
    if not is_good:
        raise Unwelcome(message)


def is_within(value, most: int) -> bool:
    return is_number(value) and abs(value) <= most


def is_whole(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    need(isinstance(content, list), "the content of a message must be text")
    need(all(isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str) for part in content),
         "messages can hold text only, no pictures, sound, files or addresses of them")
    return "\n".join(part["text"] for part in content)


def clean_call(call) -> dict:
    function = call.get("function") if isinstance(call, dict) else None
    need(isinstance(function, dict) and isinstance(function.get("name"), str) and isinstance(function.get("arguments"), str)
         and isinstance(call.get("id", ""), str), "a tool call needs an id, and a function with a name and arguments as text")
    return {"id": call.get("id", ""), "type": "function", "function": {"name": function["name"], "arguments": function["arguments"]}}


def clean_message(message) -> dict:
    need(isinstance(message, dict) and message.get("role") in ROLES, f"a message needs a role: {', '.join(ROLES)}")
    calls = message.get("tool_calls")
    need(calls is None or isinstance(calls, list), "tool_calls must be a list")
    content = message.get("content")
    clean = {"role": message["role"], "content": "" if content is None and calls else text_of(content)}
    for name in ("name", "tool_call_id", "reasoning_content"):
        if message.get(name) is not None:
            need(isinstance(message[name], str), f"{name} must be text")
            clean[name] = message[name]
    if calls:
        clean["tool_calls"] = [clean_call(call) for call in calls]
    return clean


class SchemaCheck:
    def __init__(self):
        self.parts = 0
        self.repeats = 0

    def check(self, schema) -> None:
        before = self.parts
        self._schema(schema, schema, 0, before + MOST_SCHEMA_PARTS)

    def _count(self, depth: int, most: int) -> None:
        self.parts += 1
        need(depth <= DEEPEST_SCHEMA, "a schema is nested too deeply")
        need(self.parts <= min(most, MOST_PARTS_IN_ALL), "a schema has too many parts")

    def _number(self, value) -> None:
        need(not is_number(value) or is_within(value, LARGEST_IN_A_SCHEMA), "a schema holds a number that is too large")

    def _value(self, value, depth: int, most: int) -> None:
        self._count(depth, most)
        self._number(value)
        for part in value.values() if isinstance(value, dict) else value if isinstance(value, list) else ():
            self._value(part, depth + 1, most)

    def _schema(self, schema, root: dict, depth: int, most: int) -> None:
        if not isinstance(schema, (dict, list)):
            self._number(schema)
            return
        self._count(depth, most)
        if isinstance(schema, list):
            for part in schema:
                self._schema(part, root, depth + 1, most)
            return
        need(not any(name in schema for name in EXPRESSIONS), "a schema can't hold a regular expression here")
        need(not any(name in schema for name in OTHER_REFERENCES), "a schema can refer to its own definitions only")
        for name, value in schema.items():
            if name == "$ref":
                self._schema(definition_of(value, root), root, depth + 1, most)
            elif name in REPEATS:
                self._repeats(value)
            elif name in NAMED_SCHEMAS:
                need(isinstance(value, dict), f"{name} of a schema must be an object")
                for part in value.values():
                    self._schema(part, root, depth + 1, most)
            elif name in PLAIN_VALUES:
                self._value(value, depth + 1, most)
            else:
                self._schema(value, root, depth + 1, most)

    def _repeats(self, value) -> None:
        need(is_within(value, MOST_REPEATS) and value >= 0, "a schema asks for too many repeats")
        self.repeats += value
        need(self.repeats <= MOST_REPEATS_IN_ALL, "a schema asks for too many repeats in all")


def definition_of(reference, root: dict):
    start, _, place = reference.partition("/") if isinstance(reference, str) else ("", "", "")
    kind, _, name = place.partition("/")
    listed = root.get(kind) if start == "#" and kind in DEFINITIONS else None
    need(isinstance(listed, dict) and name in listed, "a schema can refer to its own definitions only")
    return listed[name]


def clean_tool(tool, schemas: SchemaCheck) -> dict:
    function = tool.get("function") if isinstance(tool, dict) else None
    need(isinstance(function, dict) and tool.get("type") == "function" and isinstance(function.get("name"), str),
         "a tool must be a function with a name")
    need(isinstance(function.get("description") or "", str) and isinstance(function.get("parameters") or {}, dict),
         "a tool's description must be text and its parameters an object")
    schemas.check(function.get("parameters") or {})
    return {"type": "function", "function": {name: function[name] for name in ("name", "description", "parameters")
                                             if function.get(name) is not None}}


def clean_choice(choice):
    if choice in CHOICES:
        return choice
    function = choice.get("function") if isinstance(choice, dict) else None
    need(isinstance(function, dict) and isinstance(function.get("name"), str), "tool_choice must be none, auto, required or a function")
    return {"type": "function", "function": {"name": function["name"]}}


def clean_format(asked) -> dict:
    kind = asked.get("type") if isinstance(asked, dict) else None
    if kind in ("text", "json_object"):
        return {"type": kind}
    described = asked.get("json_schema") if kind == "json_schema" else None
    need(isinstance(described, dict) and isinstance(described.get("schema"), dict),
         "response_format must be text, json_object or json_schema with a schema")
    SchemaCheck().check(described["schema"])
    return {"type": kind, "json_schema": {"name": str(described.get("name", "")), "schema": described["schema"]}}


def clean_stops(stops) -> list[str]:
    listed = [stops] if isinstance(stops, str) else stops
    need(isinstance(listed, list) and len(listed) <= MOST_STOPS and all(isinstance(stop, str) and stop for stop in listed),
         f"stop must be text or a list of at most {MOST_STOPS} texts")
    return listed


def clean_messages(messages) -> list[dict]:
    need(isinstance(messages, list) and messages, "messages must be a list with at least one message")
    return [clean_message(message) for message in messages]


def clean_tools(tools) -> list[dict]:
    need(isinstance(tools, list) and len(tools) <= MOST_TOOLS, f"tools must be a list of at most {MOST_TOOLS}")
    schemas = SchemaCheck()
    return [clean_tool(tool, schemas) for tool in tools]


def clean_stream_options(options) -> dict:
    need(isinstance(options, dict) and isinstance(options.get("include_usage", False), bool), "stream_options takes include_usage")
    return {"include_usage": options.get("include_usage", False)}


def clean_effort(effort) -> str:
    need(effort in EFFORTS, f"reasoning_effort must be one of {', '.join(EFFORTS)}")
    return effort


REBUILT = {"messages": clean_messages, "tools": clean_tools, "tool_choice": clean_choice, "response_format": clean_format,
           "stop": clean_stops, "stream_options": clean_stream_options, "reasoning_effort": clean_effort}


def clean_request(asked: dict, most_tokens: int) -> dict:
    given = {name: value for name, value in asked.items() if value is not None and name not in IGNORED}
    clean = {"model": given.pop("model", None), "messages": clean_messages(given.pop("messages", None)), "max_tokens": most_tokens}
    need(given.pop("n", 1) == 1, "n must be 1")
    need(given.pop("logprobs", False) is False, "logprobs are not given here")
    for name, value in given.items():
        if name in REBUILT:
            clean[name] = REBUILT[name](value)
        elif name in LIMITS_ON_LENGTH:
            need(is_whole(value) and value > 0, f"{name} must be a whole number above 0")
            clean["max_tokens"] = min(clean["max_tokens"], value)
        elif name in SWITCHES:
            need(isinstance(value, bool), f"{name} must be true or false")
            clean[name] = value
        elif name in NUMBERS:
            need(is_within(value, LARGEST_WHOLE_NUMBER), f"{name} must be a number of a usable size")
            clean[name] = value
        elif name in WHOLE_NUMBERS:
            need(is_whole(value) and is_within(value, LARGEST_WHOLE_NUMBER), f"{name} must be a whole number")
            clean[name] = value
        else:
            raise Unwelcome(f"{name[:40]} is not taken here")
    return clean


def shown_choice(choice: dict) -> dict:
    shown = {"index": choice.get("index", 0), "finish_reason": choice.get("finish_reason")}
    for part in ("delta", "message"):
        if isinstance(choice.get(part), dict):
            shown[part] = {name: choice[part][name] for name in ("role", "content", "reasoning_content", "tool_calls") if name in choice[part]}
    return shown


def shown_answer(answer: dict, model: str) -> dict:
    shown = {name: answer[name] for name in ("id", "object", "created") if name in answer}
    shown |= {"model": model, "choices": [shown_choice(choice) for choice in answer.get("choices") or []]}
    if isinstance(answer.get("usage"), dict):
        shown["usage"] = {name: answer["usage"].get(name, 0) for name in ("prompt_tokens", "completion_tokens", "total_tokens")}
    return shown
