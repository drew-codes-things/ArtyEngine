import logging
import threading
import time

from .gguf import GgufError
from .runner import LOADED, NO_ROOM, LoadAborted, LoadError, RunnerPool
from .store import ModelStore

log = logging.getLogger("arty-engine.warm")

TICK_SECONDS = 1.0
FIRST_WAIT_SECONDS = 5.0
LONGEST_WAIT_SECONDS = 600.0
RECHECK_SECONDS = 10.0
STABLE_SECONDS = 300.0
MOST_DOUBLINGS = 16


def wait_after(failures: int) -> float:
    return min(FIRST_WAIT_SECONDS * 2 ** min(max(failures - 1, 0), MOST_DOUBLINGS), LONGEST_WAIT_SECONDS)


class WarmKeeper:
    def __init__(self, pool: RunnerPool, store: ModelStore, clock=time.monotonic):
        self.pool = pool
        self.store = store
        self.clock = clock
        self.failures = 0
        self.seen_crashes = 0
        self.next_try = 0.0
        self.up_since = None
        self.state = "waiting"
        self.why = ""

    def start(self) -> None:
        threading.Thread(target=self._run_forever, name="warm-model", daemon=True).start()

    def _run_forever(self) -> None:
        while not self.pool.closing:
            try:
                self.tick()
            except Exception:
                log.exception("keeping the main model warm failed")
                self._failed("an unexpected error; the engine log has the details")
            time.sleep(TICK_SECONDS)

    def tick(self) -> None:
        name = self.pool.main_model()
        if not name or self.pool.closing:
            return
        now = self.clock()
        self._count_crashes(name, now)
        if self.pool.holds(name):
            self._note_up(now)
            return
        if self.pool.is_rested(name):
            self.up_since = None
            self.state, self.why = "asleep", "it was unloaded or went to sleep; the next request for it loads it"
            return
        if self.up_since is not None:
            self.up_since = None
            self.next_try = max(self.next_try, now + FIRST_WAIT_SECONDS)
            self.state, self.why = "waiting", "it is no longer loaded"
        if now >= self.next_try:
            self._load(name)

    def _count_crashes(self, name: str, now: float) -> None:
        crashes = self.pool.crashes[name]
        if crashes == self.seen_crashes:
            return
        self.seen_crashes = crashes
        self.failures += 1
        self.up_since = None
        self.next_try = now + wait_after(self.failures)
        self.state, self.why = "waiting", "its runner crashed"

    def _note_up(self, now: float) -> None:
        self.state, self.why = "loaded", ""
        if self.up_since is None:
            self.up_since = now
        elif now - self.up_since >= STABLE_SECONDS:
            self.failures = 0

    def _load(self, name: str) -> None:
        try:
            outcome = self.pool.warm_load(self.store.get(name))
        except LoadAborted as error:
            self.next_try = self.clock() + RECHECK_SECONDS
            self.state, self.why = "waiting", str(error)
            return
        except (LoadError, LookupError, GgufError, OSError, ValueError, RecursionError) as error:
            self._failed(str(error))
            log.warning("could not load the main model %s (%s); trying again in %.0f s", name, error,
                        self.next_try - self.clock())
            return
        if outcome == LOADED:
            self._note_up(self.clock())
            return
        self.next_try = self.clock() + RECHECK_SECONDS
        self.state = "waiting"
        self.why = ("it does not fit beside what is loaded now" if outcome == NO_ROOM
                    else "another model is loading or answering")

    def _failed(self, why: str) -> None:
        self.failures += 1
        self.next_try = self.clock() + wait_after(self.failures)
        self.state, self.why = "waiting", why

    def status(self) -> dict | None:
        name = self.pool.main_model()
        if not name:
            return None
        waits = self.state == "waiting"
        return {"model": name, "state": self.state, "why": self.why,
                "retry_in_seconds": round(max(0.0, self.next_try - self.clock()), 1) if waits else None}
