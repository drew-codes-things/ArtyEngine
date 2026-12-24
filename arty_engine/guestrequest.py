from .compat import RelayError
from .toolcalls import is_number

ROLES = ("system", "developer", "user", "assistant")
NUMBERS = ("temperature", "top_p", "min_p", "presence_penalty", "frequency_penalty", "repeat_penalty")
WHOLE_NUMBERS = ("top_k", "seed")
LIMITS_ON_LENGTH = ("max_tokens", "max_completion_tokens")
EFFORTS = ("none", "minimal", "low", "medium", "high")
FORMATS = ("text", "json_object")
IGNORED = ("user", "metadata", "store", "service_tier", "priority", "carry_on")
MOST_STOPS = 16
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


def clean_message(message) -> dict:
    need(isinstance(message, dict) and message.get("role") in ROLES, f"a message needs a role: {', '.join(ROLES)}")
    need(message.get("tool_calls") is None, "tools are not taken here")
    clean = {"role": message["role"], "content": text_of(message.get("content"))}
    for name in ("name", "reasoning_content"):
        if message.get(name) is not None:
            need(isinstance(message[name], str), f"{name} must be text")
            clean[name] = message[name]
    return clean


def clean_format(asked) -> dict:
    kind = asked.get("type") if isinstance(asked, dict) else None
    need(kind in FORMATS, f"response_format must be {' or '.join(FORMATS)}")
    return {"type": kind}


def clean_stops(stops) -> list[str]:
    listed = [stops] if isinstance(stops, str) else stops
    need(isinstance(listed, list) and len(listed) <= MOST_STOPS and all(isinstance(stop, str) and stop for stop in listed),
         f"stop must be text or a list of at most {MOST_STOPS} texts")
    return listed


def clean_messages(messages) -> list[dict]:
    need(isinstance(messages, list) and messages, "messages must be a list with at least one message")
    return [clean_message(message) for message in messages]


def clean_stream_options(options) -> dict:
    need(isinstance(options, dict) and isinstance(options.get("include_usage", False), bool), "stream_options takes include_usage")
    return {"include_usage": options.get("include_usage", False)}


def clean_effort(effort) -> str:
    need(effort in EFFORTS, f"reasoning_effort must be one of {', '.join(EFFORTS)}")
    return effort


REBUILT = {"response_format": clean_format, "stop": clean_stops, "stream_options": clean_stream_options, "reasoning_effort": clean_effort}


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
        elif name == "stream":
            need(isinstance(value, bool), "stream must be true or false")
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
            shown[part] = {name: choice[part][name] for name in ("role", "content", "reasoning_content") if name in choice[part]}
    return shown


def shown_answer(answer: dict, model: str) -> dict:
    shown = {name: answer[name] for name in ("id", "object", "created") if name in answer}
    shown |= {"model": model, "choices": [shown_choice(choice) for choice in answer.get("choices") or []]}
    if isinstance(answer.get("usage"), dict):
        shown["usage"] = {name: answer["usage"].get(name, 0) for name in ("prompt_tokens", "completion_tokens", "total_tokens")}
    return shown
