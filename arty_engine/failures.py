import json
import logging
import re
from dataclasses import dataclass
from http import HTTPStatus

from .scrub import failure_to_log, json_text_without_chat, without_chat
from .translate import CONTEXT_OVERFLOW

log = logging.getLogger("arty-engine")

MODEL_FAILED = "the model failed to answer, and the engine's log says more"
CHAT_TOO_LONG = f"the request {CONTEXT_OVERFLOW}"
FAILED_EVENT = "error"
ERROR_TOKEN = '"error"'
PLAIN_KIND = re.compile(r"(?=.{3,40}$)[a-z]+(?:_[a-z]+)+")
ERROR_CODES = range(100, 600)
CLIENT_ERRORS = range(400, 500)
TOLD_ERROR = re.compile(r'"error"\s*:\s*[{\["].*|"type"\s*:\s*"error".*', re.DOTALL)
NOT_READABLE = "a line with an error that could not be read"
TOO_DEEP = "an error nested too deeply to write down"
OWN_WORDS_OF_AN_EVENT = ("message", "param", "code")


def plain_kind(value) -> str:
    return value if isinstance(value, str) and PLAIN_KIND.fullmatch(value) else ""


def plain_code(value) -> int | str:
    return value if type(value) is int and value in ERROR_CODES else plain_kind(value)


@dataclass(frozen=True)
class Failure:
    kind: str = ""
    code: int | str = ""
    is_too_long: bool = False

    @property
    def known(self) -> str:
        known = ", ".join(part for part in (self.kind, f"code {self.code}" if self.code else "") if part)
        return f" ({known})" if known else ""

    @property
    def message(self) -> str:
        return (CHAT_TOO_LONG if self.is_too_long else MODEL_FAILED) + self.known

    @property
    def status(self) -> int:
        return self.code if self.code in CLIENT_ERRORS or self.code == HTTPStatus.NOT_IMPLEMENTED else 500

    def as_member(self) -> dict:
        return {"message": self.message, **({"type": self.kind} if self.kind else {}), **({"code": self.code} if self.code else {})}


def written_out(detail, cleaned=lambda detail: detail) -> str:
    try:
        return json.dumps(cleaned(detail), ensure_ascii=False)
    except RecursionError:
        return TOO_DEEP


def keys_in(headers: dict | None) -> set[str]:
    key = (headers or {}).get("Authorization", "").removeprefix("Bearer ")
    return {key} if key else set()


def logged_failure(detail, keys: set[str] = frozenset()) -> Failure:
    told = detail if isinstance(detail, dict) else {"message": detail}
    failure = Failure(plain_kind(told.get("type")), plain_code(told.get("code")), CONTEXT_OVERFLOW in str(told.get("message")))
    log.warning("the model answered with an error%s: %s", failure.known, failure_to_log(written_out(detail, without_chat), keys))
    return failure


def failure_in(payload: dict, keys: set[str] = frozenset()) -> Failure:
    return logged_failure(payload.get("error") or payload, keys)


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
        return {**{name: value for name, value in payload.items() if name not in OWN_WORDS_OF_AN_EVENT}, **plain_member(payload, keys)}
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
        told = TOLD_ERROR.search(text)
        log.warning("the model answered with an error: %s",
                    failure_to_log(json_text_without_chat(told.group(0)), keys) if told else NOT_READABLE)
        return json.dumps({"error": Failure().as_member()})
