import argparse
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass

from .model_settings import model_names, switch, whole
from .scrub import ENGINE_KEY_PREFIX

KEY_BYTES = 32
KEY_VARIABLE = "ARTY_ENGINE_KEY"
HASH_FORM = re.compile(r"sha256:[0-9a-f]{64}")
KEY_IN_CONFIG = ("key", "api_key", "token", "secret")
KEY_CHECKS = {"requests_per_minute": whole(1), "max_concurrent": whole(1), "models": model_names, "manage": switch}
MINUTE_SECONDS = 60
BEARER = "bearer"


class KeyLimitReached(Exception):
    pass


@dataclass(frozen=True)
class ApiKey:
    name: str
    hash: str
    requests_per_minute: int = 0
    max_concurrent: int = 0
    models: tuple = ()
    manage: bool = False


OWNER = ApiKey("the owner", "", manage=True)
EVERYBODY = "everybody"


def hash_of(key: str) -> str:
    return f"sha256:{hashlib.sha256(key.encode()).hexdigest()}"


def caller_of(key: ApiKey | None) -> str:
    return hash_of(f"{key.name}|{key.hash}") if key else EVERYBODY


def parse_api_keys(value) -> list[ApiKey]:
    if not isinstance(value, dict):
        raise ValueError("api_keys must be an object of key name to its settings")
    keys = [parsed_key(name, settings) for name, settings in value.items()]
    if len({key.hash for key in keys}) != len(keys):
        raise ValueError("api_keys: two names have the same hash; make a key of its own for each")
    return keys


def parsed_key(name: str, settings) -> ApiKey:
    label = f"api_keys.{name}"
    if not name.strip():
        raise ValueError("api_keys: a key needs a name")
    if not isinstance(settings, dict):
        raise ValueError(f"{label} must be an object")
    if any(word in settings for word in KEY_IN_CONFIG):
        raise ValueError(f"{label} holds a key itself; the config only takes its hash (python3 -m arty_engine key makes both)")
    unknown = sorted(set(settings) - set(KEY_CHECKS) - {"hash"})
    if unknown:
        raise ValueError(f"{label}: unknown settings {', '.join(unknown)}")
    if not isinstance(settings.get("hash"), str) or not HASH_FORM.fullmatch(settings["hash"]):
        raise ValueError(f"{label}.hash must be sha256: and 64 lowercase hex digits (python3 -m arty_engine key makes it)")
    for setting, check in KEY_CHECKS.items():
        if setting in settings:
            check(settings[setting], f"{label}.{setting}")
    if settings.get("models") == []:
        raise ValueError(f"{label}.models is empty, which would allow no model; leave it out to allow every model")
    if settings.get("manage") and "models" in settings:
        raise ValueError(f"{label}: a key with manage reaches every model, so it can't have models too")
    return ApiKey(name, **{**settings, "models": tuple(settings.get("models", ()))})


class KeyRing:
    def __init__(self, keys: list[ApiKey], clock=time.monotonic):
        self.keys = keys
        self.clock = clock
        self.lock = threading.Lock()
        self.running: Counter[str] = Counter()
        self.recent: dict[str, deque] = {key.name: deque() for key in keys}

    def find(self, presented: str) -> ApiKey | None:
        wanted = hash_of(presented)
        matches = [key for key in self.keys if hmac.compare_digest(key.hash, wanted)]
        return matches[0] if matches else None

    @contextmanager
    def in_use(self, key: ApiKey):
        self._start(key)
        try:
            yield
        finally:
            with self.lock:
                self.running[key.name] -= 1

    def _start(self, key: ApiKey) -> None:
        with self.lock:
            now, recent = self.clock(), self.recent[key.name]
            while recent and now - recent[0] >= MINUTE_SECONDS:
                recent.popleft()
            if key.max_concurrent and self.running[key.name] >= key.max_concurrent:
                raise KeyLimitReached(f"the key {key.name} has {key.max_concurrent} request(s) running, which is its limit; "
                                      "try again when one is done")
            if key.requests_per_minute and len(recent) >= key.requests_per_minute:
                wait = int(MINUTE_SECONDS - (now - recent[0])) + 1
                raise KeyLimitReached(f"the key {key.name} is at its limit of {key.requests_per_minute} request(s) a minute; "
                                      f"try again in {wait} s")
            if key.requests_per_minute:
                recent.append(now)
            self.running[key.name] += 1


def presented_key(headers) -> str:
    scheme, _, key = (headers.get("Authorization") or "").strip().partition(" ")
    if scheme.lower() == BEARER and key.strip():
        return key.strip()
    return (headers.get("x-api-key") or "").strip()


def client_headers() -> dict:
    key = os.environ.get(KEY_VARIABLE, "")
    return {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="arty-engine key",
                                     description="Make an API key. The key is shown once; the config only gets its hash. "
                                                 "Nothing is written.")
    parser.add_argument("name", help="who or what the key is for")
    arguments = parser.parse_args(argv)
    key = ENGINE_KEY_PREFIX + secrets.token_urlsafe(KEY_BYTES)
    entry = {arguments.name: {"hash": hash_of(key)}}
    try:
        parse_api_keys(entry)
    except ValueError as error:
        parser.error(str(error))
    print(f"key (shown this once): {key}")
    print(f"add to api_keys in the engine config and restart the engine: {json.dumps(entry)}")
    return 0
