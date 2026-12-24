import hmac
import os
import threading
import time
from collections import Counter
from contextlib import contextmanager

from .keys import KEY_IN_CONFIG, hash_of
from .model_settings import model_names, whole
from .remote import OTHERS_CAN_READ, is_remote_name
from .turns import QUEUE_FULL_STATUS, RETRY_AFTER_SECONDS, TurnRefused

SHORTEST_KEY = 16
OFF, OPEN, CLOSED = "off", "open", "closed"
LIMITS = {"max_body_bytes": 1024 * 1024, "max_tokens": 4096, "max_per_caller": 4, "max_requests": 8, "max_seconds": 870}
SETTINGS = {"listen", "models", "key_file", "key_env", *LIMITS}


class NoKey(Exception):
    pass


def check_guests(settings) -> None:
    if not isinstance(settings, dict):
        raise ValueError("guests must be an object with listen, models and key_file or key_env")
    if not settings:
        return
    if any(word in settings for word in KEY_IN_CONFIG):
        raise ValueError("guests holds a key itself; name a file with key_file or a variable with key_env")
    unknown = sorted(set(settings) - SETTINGS)
    if unknown:
        raise ValueError(f"guests: unknown settings {', '.join(unknown)}")
    if not isinstance(settings.get("listen"), str):
        raise ValueError("guests.listen must be an address and a port of its own, such as 127.0.0.1:11439")
    if not settings.get("models"):
        raise ValueError("guests.models must name the models guests may use")
    if any(is_remote_name(name) for name in model_names(settings["models"], "guests.models")):
        raise ValueError("guests.models can't name a model of a remote server")
    sources = [settings.get(name, "") for name in ("key_file", "key_env")]
    if not all(isinstance(source, str) for source in sources) or len(list(filter(None, sources))) != 1:
        raise ValueError("guests needs either key_file, a file with the guests' key, or key_env, a variable with it")
    for name in LIMITS:
        if name in settings:
            whole(1)(settings[name], f"guests.{name}")


class GuestDoor:
    def __init__(self, settings: dict, clock=time.monotonic):
        self.listen = settings.get("listen", "")
        self.models = list(settings.get("models", []))
        self.key_file = settings.get("key_file", "")
        self.key_env = settings.get("key_env", "")
        self.limits = {name: settings.get(name, value) for name, value in LIMITS.items()}
        self.clock = clock
        self.state = CLOSED if settings else OFF
        self.why = ""
        self.lock = threading.Lock()
        self.inside: Counter[str] = Counter()

    @property
    def is_wanted(self) -> bool:
        return self.state != OFF

    def close(self, why: str) -> None:
        self.state, self.why = CLOSED, why

    def describe(self) -> dict:
        return {"state": self.state, **({"why": self.why} if self.why else {}), "requests": self.inside.total()}

    def key(self) -> str:
        key = self._key_in_file() if self.key_file else os.environ.get(self.key_env, "").strip()
        if len(key) < SHORTEST_KEY:
            raise NoKey(f"the guests' key in {self.key_file or f'${self.key_env}'} is missing or shorter than {SHORTEST_KEY} characters")
        return key

    def _key_in_file(self) -> str:
        try:
            with open(self.key_file) as handle:
                if os.fstat(handle.fileno()).st_mode & OTHERS_CAN_READ:
                    raise NoKey(f"other users can read {self.key_file}; run chmod 600 on it")
                return handle.read().strip()
        except (OSError, ValueError) as error:
            raise NoKey(f"couldn't read the guests' key in {self.key_file}: {getattr(error, 'strerror', None) or 'it is not text'}") from None

    def admits(self, given: str) -> bool:
        return hmac.compare_digest(hash_of(given), hash_of(self.key()))

    @contextmanager
    def let_in(self, caller: str):
        with self.lock:
            if self.inside[caller] >= self.limits["max_per_caller"] or self.inside.total() >= self.limits["max_requests"]:
                raise TurnRefused(QUEUE_FULL_STATUS, "too many requests at once", RETRY_AFTER_SECONDS)
            self.inside[caller] += 1
        try:
            yield
        finally:
            with self.lock:
                self.inside[caller] -= 1
                if not self.inside[caller]:
                    del self.inside[caller]
