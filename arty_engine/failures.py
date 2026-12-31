import json
import logging
import re
import urllib.error
from dataclasses import dataclass
from http import HTTPStatus
from http.client import HTTPException, IncompleteRead

from .scrub import failure_to_log, json_text_without_chat, without_chat, without_quotes
from .translate import CONTEXT_OVERFLOW

log = logging.getLogger("arty-engine")

MODEL_FAILED = "the model failed to answer, and the engine's log says more"
FAILED_EVENT = "error"
FAILED_EVENT_TYPES = ("response.failed", FAILED_EVENT)
ERROR_TOKEN = '"error"'
PLAIN_KIND = re.compile(r"(?=.{3,40}$)[a-z]+(?:_[a-z]+)+")
SHAPE_WORD = re.compile(r"(?=.{2,40}$)[a-z]+(?:[._][a-z]+)*")
ERROR_CODES = range(100, 600)
CLIENT_ERRORS = range(400, 500)
TOLD_ERROR = re.compile(r'"error"\s*:\s*[{\["].*|"type"\s*:\s*"error".*', re.DOTALL)
NOT_READABLE = "a line with an error that could not be read"
TOO_DEEP = "an error nested too deeply to write down"
TOO_LONG_KIND = "exceed_context_size_error"
TOO_LONG_KINDS = re.compile(r"exceed_context_size|context_length_exceeded", re.IGNORECASE)
TOO_LONG_PHRASES = re.compile(r"exceeds the available context|longer than the context|maximum context (?:size|length|window)", re.IGNORECASE)
CONTEXT_NAMED = re.compile(r"context (?:size|length|window)", re.IGNORECASE)
GOES_PAST = re.compile(r"\bexceed|\btoo (?:long|large|big|many)\b|\b(?:longer|larger|greater|more) than\b|(?:\bnot|n't) fit\b|\boverflow",
                       re.IGNORECASE)
AT_ITS_CONTEXT = re.compile(r"\brequested \d[\d,]* tokens\b[^.;]{0,40}\bcontext (?:size|length|window) is (?:only )?\d"
                            r"|\breached (?:the |its )?(?:maximum )?context (?:size|length|window)", re.IGNORECASE)
COULD_NOT_LOAD = re.compile(r"\b(?:fail(?:ed|ure)? to|cannot|can't|could not|couldn't|unable to) (?:load|allocate|create|reserve|init\w*)\b"
                            r"|\berror loading\b|\bout of memory\b", re.IGNORECASE)
NEVER_ABOUT_THE_LENGTH = frozenset(("401", "403", "429", "503"))
TOKEN_COUNTS = re.compile(r"request \((\d+) tokens\) exceeds the available context size \((\d+) tokens\)")
KEPT_WORDINGS = re.compile(
    r"failed to parse grammar|failed to initialize samplers|error parsing tool call|every loaded model is busy"
    r"|is still answering another request"
    r"|(?:image|audio|video) input is not supported(?: - hint: if this is unexpected, you may need to provide the mmproj)?"
    r"|(?:tools?|tool use|tool calling|function calling|images?|vision|audio|infill) (?:is|are) not supported(?: by this model)?"
    r"|(?:does not|doesn't) support (?:tools?|tool use|tool calling|function calling|images? input|images?|vision|audio|thinking|chat"
    r"|completions?|embeddings?)\b"
    r"|\bnot found\b", re.IGNORECASE)
WORDS_OF_AN_ERROR = ("error", "message", "detail", "type", "code")
SHAPE_FIELDS = ("type", "object", "status", "finish_reason", "stop_type")
ANSWER_FIELDS = frozenset((
    "id", "model", "created_at", "item_id", "previous_response_id", "system_fingerprint", "choices", "content", "output", "response",
    "delta", "text", "tokens", "logprobs", "completion_probabilities", "reasoning_content", "usage", "timings", "prompt", "input",
    "instructions", "metadata", "tools", "tool_choice", "reasoning", "incomplete_details"))
NAME_FIELDS = ("id", "model", "item_id", "previous_response_id", "system_fingerprint")
FIELDS_WITH_NAMES_INSIDE = ("response", "message")
A_FILE_PATH = (r"(?:[a-z]:/|.*:/|.*/.*\.(?:gguf|ggml|bin|safetensors|pth?|onnx)$"
               r"|(?:home|users|root)/|(?:srv|mnt|media|data|opt|var|usr|etc|tmp)/[^/]+/)")
A_NETWORK_ADDRESS = r"(?:.*:\d+/|(?:.*[/@])?\d{1,3}(?:\.\d{1,3}){3}(?![\w.]))"
PLAIN_NAME = re.compile(rf"(?=.{{1,200}}$)(?!{A_FILE_PATH})(?!{A_NETWORK_ADDRESS})@?\w[\w.:@+-]*(?:/\w[\w.:@+-]*)*", re.IGNORECASE)


def plain_kind(value) -> str:
    return value if isinstance(value, str) and PLAIN_KIND.fullmatch(value) else ""


def plain_code(value) -> int | str:
    return value if type(value) is int and value in ERROR_CODES else plain_kind(value)


@dataclass(frozen=True)
class Failure:
    kind: str = ""
    code: int | str = ""
    words: str = ""
    is_too_long: bool = False
    is_told: bool = True

    @property
    def known(self) -> str:
        known = ", ".join(part for part in (self.kind, f"code {self.code}" if self.code else "") if part)
        return f" ({known})" if known else ""

    @property
    def message(self) -> str:
        return (self.words or MODEL_FAILED) + self.known

    @property
    def status(self) -> int:
        return self.code if self.code in CLIENT_ERRORS or self.code == HTTPStatus.NOT_IMPLEMENTED else 500

    def as_member(self) -> dict:
        return {"message": self.message, **({"type": self.kind} if self.kind else {}), **({"code": self.code} if self.code else {})}


def too_long_words(said: str) -> str:
    counts = TOKEN_COUNTS.search(said)
    if not counts:
        return f"the request {CONTEXT_OVERFLOW}"
    asked, available = counts.groups()
    return f"the request ({asked} tokens) {CONTEXT_OVERFLOW} ({available} tokens)"


def tells_too_long(said: str) -> bool:
    if TOO_LONG_KINDS.search(said):
        return True
    if COULD_NOT_LOAD.search(said):
        return False
    return bool(TOO_LONG_PHRASES.search(said) or AT_ITS_CONTEXT.search(said) or CONTEXT_NAMED.search(said) and GOES_PAST.search(said))


def unless_too_long(told: int | str) -> int | str:
    return "" if TOO_LONG_KINDS.search(str(told)) else told


def failure_told_by(said: str, kind: str = "", code: int | str = "", is_told: bool = True, statuses: set[str] = frozenset()) -> Failure:
    if statuses & NEVER_ABOUT_THE_LENGTH:
        kind, code = unless_too_long(kind), unless_too_long(code)
    elif tells_too_long(said):
        return Failure(TOO_LONG_KIND, HTTPStatus.BAD_REQUEST.value, too_long_words(said), is_too_long=True)
    words = ", ".join(dict.fromkeys(found.group(0) for found in KEPT_WORDINGS.finditer(said)))
    return Failure(kind, code, words, is_told=is_told or bool(words))


def written_out(detail, cleaned=lambda detail: detail) -> str:
    try:
        return json.dumps(cleaned(detail), ensure_ascii=False)
    except RecursionError:
        return TOO_DEEP


def keys_in(headers: dict | None) -> set[str]:
    key = (headers or {}).get("Authorization", "").removeprefix("Bearer ")
    return {key} if key else set()


def places_of_an_error(payload: dict) -> list[dict]:
    choices = payload.get("choices")
    places = [payload.get("response"), *(choices if isinstance(choices, list) else [])]
    return [place for place in places if isinstance(place, dict) and place.get("error")]


def holds_an_error(payload) -> bool:
    return isinstance(payload, dict) and bool(payload.get("error") or places_of_an_error(payload))


def reports_a_failure(payload) -> bool:
    return holds_an_error(payload) or isinstance(payload, dict) and payload.get("type") in FAILED_EVENT_TYPES


def is_a_single_value(value) -> bool:
    return isinstance(value, (str, int, float)) and value != ""


def cause_in(payload: dict) -> dict:
    beside = {name: value for name, value in payload.items() if name not in ANSWER_FIELDS and is_a_single_value(value)}
    cause = {**beside, **{name: payload[name] for name in ("error", "detail") if payload.get(name)}}
    inside = [{name: place[name] for name in WORDS_OF_AN_ERROR if name == "error" or is_a_single_value(place.get(name))}
              for place in places_of_an_error(payload)]
    return {**cause, **({"inside": inside} if inside else {})}


def errors_in(cause: dict) -> list[dict]:
    return [layer["error"] if isinstance(layer.get("error"), dict) else layer for layer in (cause, *cause.get("inside", ()))]


def words_in(errors: list[dict]) -> str:
    return written_out([error[name] for error in errors for name in WORDS_OF_AN_ERROR if not isinstance(error.get(name), (dict, type(None)))])


def first_plain(plain, errors: list[dict], name: str):
    return next((found for error in errors if (found := plain(error.get(name)))), "")


def statuses_in(errors: list[dict], status: int | None) -> set[str]:
    return {str(status), *(str(error.get(name)) for error in errors for name in ("code", "status"))}


def failure_in(payload: dict, keys: set[str] = frozenset(), level: int = logging.WARNING, status: int | None = None) -> Failure:
    cause = cause_in(payload)
    errors = errors_in(cause)
    said = words_in([cause, *cause.get("inside", ()), *errors])
    failure = failure_told_by(said, first_plain(plain_kind, errors, "type"), first_plain(plain_code, errors, "code"), bool(cause),
                              statuses_in(errors, status))
    if cause:
        log.log(level, "the model answered with an error%s: %s", failure.known, failure_to_log(written_out(cause, without_chat), keys))
    return failure


def unreadable_failure(text: str, keys: set[str], untold: str, level: int = logging.WARNING, status: int | None = None) -> Failure:
    told = TOLD_ERROR.search(text)
    cause = json_text_without_chat(told.group(0)) if told else untold
    log.log(level, "the model answered with an error: %s", failure_to_log(cause, keys))
    return failure_told_by(cause, is_told=False, statuses={str(status)})


def refusal_in(error: urllib.error.HTTPError, keys: set[str] = frozenset(), level: int = logging.WARNING) -> Failure:
    try:
        text = error.read().decode("utf-8", "replace")
        payload = json.loads(text or "{}")
    except (OSError, HTTPException) as broken:
        log.log(level, "the error of the model could not be read: %s", broken)
        return Failure(is_told=False)
    except (ValueError, RecursionError):
        return unreadable_failure(text, keys, written_out(without_quotes(text)), level, error.code)
    return failure_in(payload if isinstance(payload, dict) else {"error": payload}, keys, level, error.code)


def detail_of_a_cut(error: Exception) -> str:
    return "" if isinstance(error, IncompleteRead) else f": {error}"


def is_kept_beside_an_error(name: str, value) -> bool:
    if value is None or isinstance(value, (int, float)):
        return True
    if name in SHAPE_FIELDS:
        return isinstance(value, str) and bool(SHAPE_WORD.fullmatch(value))
    if name in NAME_FIELDS:
        return isinstance(value, str) and bool(PLAIN_NAME.fullmatch(value))
    if name == "message":
        return isinstance(value, dict) and "role" in value
    return name in ANSWER_FIELDS


def with_plain_names(name: str, value):
    if name not in FIELDS_WITH_NAMES_INSIDE or not isinstance(value, dict):
        return value
    return {inner: found for inner, found in value.items() if inner not in NAME_FIELDS or is_kept_beside_an_error(inner, found)}


def plain_payload(payload: dict, failure: Failure) -> dict:
    plain = {name: with_plain_names(name, value) for name, value in payload.items() if is_kept_beside_an_error(name, value)}
    if payload.get("error"):
        plain["error"] = failure.message if isinstance(payload["error"], str) else failure.as_member()
    elif payload.get("type") == FAILED_EVENT:
        plain = {**plain, **failure.as_member(), "type": FAILED_EVENT}
    if isinstance(payload.get("message"), str):
        plain["message"] = failure.message
    return plain


def is_an_error_event(payload) -> bool:
    return isinstance(payload, dict) and payload.get("type") == FAILED_EVENT and bool(payload.get("message"))


def told_plainly(payload, keys: set[str]) -> dict | None:
    if not holds_an_error(payload) and not is_an_error_event(payload):
        return None
    failure, places = failure_in(payload, keys), places_of_an_error(payload)
    plain = plain_payload(payload, failure)
    if any(place is payload.get("response") for place in places):
        plain["response"] = plain_payload(payload["response"], failure)
    if isinstance(payload.get("choices"), list):
        plain["choices"] = [plain_payload(choice, failure) if any(choice is place for place in places) else choice
                            for choice in payload["choices"]]
    return plain


def with_errors_told_plainly(text: str, keys: set[str] = frozenset()) -> str | None:
    try:
        payload = told_plainly(json.loads(text), keys)
        return None if payload is None else json.dumps(payload)
    except (ValueError, RecursionError):
        return json.dumps({"error": unreadable_failure(text, keys, NOT_READABLE).as_member()})
