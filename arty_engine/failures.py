import json
import logging
import re
import urllib.error
from dataclasses import dataclass
from http import HTTPStatus
from http.client import HTTPException

from .scrub import failure_to_log, json_text_without_chat, without_chat, without_quotes
from .translate import CONTEXT_OVERFLOW

log = logging.getLogger("arty-engine")

MODEL_FAILED = "the model failed to answer, and the engine's log says more"
FAILED_EVENT = "error"
ERROR_TOKEN = '"error"'
PLAIN_KIND = re.compile(r"(?=.{3,40}$)[a-z]+(?:_[a-z]+)+")
ERROR_CODES = range(100, 600)
CLIENT_ERRORS = range(400, 500)
TOLD_ERROR = re.compile(r'"error"\s*:\s*[{\["].*|"type"\s*:\s*"error".*', re.DOTALL)
NOT_READABLE = "a line with an error that could not be read"
TOO_DEEP = "an error nested too deeply to write down"
TOO_LONG_KIND = "exceed_context_size_error"
TOO_LONG = re.compile(r"context (?:size|length|window)|exceeds the available context|longer than the context"
                      r"|exceed_context_size|context_length_exceeded", re.IGNORECASE)
TOKEN_COUNTS = re.compile(r"request \((\d+) tokens\) exceeds the available context size \((\d+) tokens\)")
KEPT_WORDINGS = re.compile(
    r"failed to parse grammar|failed to initialize samplers|error parsing tool call|every loaded model is busy"
    r"|is still answering another request"
    r"|(?:image|audio|video) input is not supported(?: - hint: if this is unexpected, you may need to provide the mmproj)?"
    r"|(?:tools?|tool use|tool calling|function calling|images?|vision|audio|infill) (?:is|are) not supported(?: by this model)?"
    r"|(?:does not|doesn't) support (?:tools?|tool use|tool calling|function calling|images? input|images?|vision|audio|thinking|chat"
    r"|completions?|embeddings?)\b"
    r"|\bnot found\b", re.IGNORECASE)
WORDS_OF_AN_ERROR = ("message", "detail", "type", "code")
OWN_WORDS_OF_AN_EVENT = ("message", "param", "code")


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


def failure_told_by(said: str, kind: str = "", code: int | str = "", is_told: bool = True) -> Failure:
    if TOO_LONG.search(said):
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


def logged_failure(detail, keys: set[str] = frozenset(), level: int = logging.WARNING) -> Failure:
    told = detail if isinstance(detail, dict) else {"message": detail}
    said = written_out([told.get(name) for name in WORDS_OF_AN_ERROR])
    failure = failure_told_by(said, plain_kind(told.get("type")), plain_code(told.get("code")))
    log.log(level, "the model answered with an error%s: %s", failure.known, failure_to_log(written_out(detail, without_chat), keys))
    return failure


def failure_in(payload: dict, keys: set[str] = frozenset(), level: int = logging.WARNING) -> Failure:
    return logged_failure(payload.get("error") or payload, keys, level)


def unreadable_failure(text: str, keys: set[str], untold: str, level: int = logging.WARNING) -> Failure:
    told = TOLD_ERROR.search(text)
    cause = json_text_without_chat(told.group(0)) if told else untold
    log.log(level, "the model answered with an error: %s", failure_to_log(cause, keys))
    return failure_told_by(cause, is_told=False)


def refusal_in(error: urllib.error.HTTPError, keys: set[str] = frozenset(), level: int = logging.WARNING) -> Failure:
    try:
        text = error.read().decode("utf-8", "replace")
        payload = json.loads(text or "{}")
    except (OSError, HTTPException) as broken:
        log.log(level, "the error of the model could not be read: %s", broken)
        return Failure(is_told=False)
    except (ValueError, RecursionError):
        return unreadable_failure(text, keys, written_out(without_quotes(text)), level)
    if not payload or payload in ({"error": None}, {"error": {}}):
        return Failure(is_told=False)
    return failure_in(payload if isinstance(payload, dict) else {"error": payload}, keys, level)


def plain_member(detail, keys: set[str]):
    failure = logged_failure(detail, keys)
    return failure.message if isinstance(detail, str) else failure.as_member()


def told_plainly(payload, keys: set[str]) -> dict | None:
    if not isinstance(payload, dict):
        return None
    response = payload.get("response")
    if payload.get("error"):
        payload = {**payload, "error": plain_member(payload["error"], keys)}
    elif payload.get("type") == FAILED_EVENT and payload.get("message"):
        return {**{name: value for name, value in payload.items() if name not in OWN_WORDS_OF_AN_EVENT}, **plain_member(payload, keys), "type": FAILED_EVENT}
    elif not isinstance(response, dict) or not response.get("error"):
        return None
    if isinstance(response, dict) and response.get("error"):
        payload = {**payload, "response": {**response, "error": plain_member(response["error"], keys)}}
    return payload


def with_errors_told_plainly(text: str, keys: set[str] = frozenset()) -> str | None:
    try:
        payload = told_plainly(json.loads(text), keys)
        return None if payload is None else json.dumps(payload)
    except (ValueError, RecursionError):
        return json.dumps({"error": unreadable_failure(text, keys, NOT_READABLE).as_member()})
