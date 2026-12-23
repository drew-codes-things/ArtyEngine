import http.client
import io
import itertools
import selectors
import socket
import threading
import time
import urllib.error
from collections import Counter
from urllib.parse import urlsplit

from .translate import PREEMPTED, RequestError

PRIORITY_FIELD = "priority"
VOICE = "voice"
DEFAULT_KIND = "chat"
BACKGROUND = "background"
KINDS = (VOICE, DEFAULT_KIND, BACKGROUND)
BACKGROUND_RANK = KINDS.index(BACKGROUND)
POLL_SECONDS = 0.1
HANDOVER_SECONDS = 2.0
STARTS_AHEAD_OF_A_SWAP = 4
QUEUE_FULL_STATUS = 429
RETRY_AFTER_SECONDS = 5
UNAVAILABLE_STATUS = 503
INTERIM_ANSWER = b"HTTP/1.1 100 Continue\r\n\r\n"
RESET_WAIT_SECONDS = 0.05
RESET_POLL_SECONDS = 0.005


class TurnRefused(Exception):
    def __init__(self, status: int, message: str, retry_after: int | None = None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


class Preempted(Exception):
    def __init__(self):
        super().__init__(f"{PREEMPTED}: this background answer was stopped to make room for a voice or chat request; "
                         "ask again")


def kind_of(request: dict) -> str:
    asked = request.get(PRIORITY_FIELD)
    if asked is None or asked == "":
        return DEFAULT_KIND
    if asked not in KINDS:
        raise RequestError(f"{PRIORITY_FIELD} must be one of {', '.join(KINDS)}")
    return asked


class Turn:
    def __init__(self, kind: str = DEFAULT_KIND, gone=lambda: False, may_stop: bool = False):
        self.kind = kind
        self.gone = gone
        self.may_stop = may_stop
        self.lane = ""
        self.order = 0
        self.arrived = 0.0
        self.granted = threading.Event()
        self.granted_at = 0.0
        self.started = False
        self.thread = 0
        self.needs_load = False
        self.waited = False
        self.stoppable = False
        self.stopped = False


class TurnQueue:
    def __init__(self, pool, limit: int, promote_after: float, stop_background: bool, clock=time.monotonic):
        self.pool = pool
        self.limit = limit
        self.promote_after = promote_after
        self.stop_background = stop_background
        self.clock = clock
        self.lock = threading.Lock()
        self.waiting: dict[Turn, None] = {}
        self.running: list[Turn] = []
        self.ahead: Counter[str] = Counter()
        self.arrivals = itertools.count()
        self.pumped_at = 0.0

    def enter(self, turn: Turn, lane: str) -> None:
        with self.lock:
            turn.lane, turn.order, turn.arrived = lane, next(self.arrivals), self.clock()
            turn.thread = threading.get_ident()
            self.waiting[turn] = None
            now, busy, slots = self._grant_free_slots()
            turn.waited = not turn.granted.is_set()
            if turn.waited and self._others_that_count(turn) >= self.limit:
                del self.waiting[turn]
                raise TurnRefused(QUEUE_FULL_STATUS, f"{self.limit} requests are already waiting for a slot (queue_limit); "
                                                     "ask again later", RETRY_AFTER_SECONDS)
            self._stop_background_in_the_way(now, busy, slots)
        try:
            self._wait(turn)
        except BaseException:
            self.leave(turn)
            raise

    def _wait(self, turn: Turn) -> None:
        while not turn.granted.wait(POLL_SECONDS):
            self._check_still_wanted(turn)
            with self.lock:
                if self.clock() - self.pumped_at >= POLL_SECONDS:
                    self._pump()
        self._check_still_wanted(turn)

    def _check_still_wanted(self, turn: Turn) -> None:
        if turn.waited and turn.gone():
            raise ConnectionResetError("the client went away while its request was waiting")
        if self.pool.closing:
            raise TurnRefused(UNAVAILABLE_STATUS, "the engine is stopping; ask again")

    def start(self, turn: Turn) -> None:
        with self.lock:
            turn.started = True
            self._pump()

    def load_needed(self) -> None:
        with self.lock:
            for turn in self.running:
                if turn.thread == threading.get_ident():
                    turn.needs_load = True
            self._pump()

    def review(self) -> None:
        with self.lock:
            self._pump()

    def leave(self, turn: Turn) -> None:
        with self.lock:
            self.waiting.pop(turn, None)
            if turn in self.running:
                self.running.remove(turn)
            self._pump()

    def queued(self, lane: str) -> bool:
        with self.lock:
            now = self.clock()
            fresh = [turn for turn in self.running if turn.lane == lane and not turn.started]
            if fresh:
                return any(now - turn.granted_at < HANDOVER_SECONDS for turn in fresh)
            if self._held_for_a_swap(lane):
                return False
            urgent = self._urgent_pending(now)
            return any(turn.lane == lane and not (urgent and self._rank(turn, now) == BACKGROUND_RANK)
                       for turn in self.waiting)

    def status(self) -> dict:
        with self.lock:
            now = self.clock()
            pending = [*self.waiting] + [turn for turn in self.running if not turn.started]
            started = [turn for turn in self.running if turn.started]
            longest = max((now - turn.arrived for turn in pending), default=0.0)
        return {"running": count_by_kind(started), "waiting": count_by_kind(pending),
                "longest_wait_seconds": round(longest, 1), "queue_limit": self.limit}

    def _rank(self, turn: Turn, now: float) -> int:
        return max(0, KINDS.index(turn.kind) - int((now - turn.arrived) // self.promote_after))

    def _urgent_pending(self, now: float) -> bool:
        pending = [*self.waiting] + [turn for turn in self.running if not turn.started]
        return any(self._rank(turn, now) < BACKGROUND_RANK for turn in pending)

    def _urgent_held_up(self, now: float) -> bool:
        held_up = [*self.waiting] + [turn for turn in self.running if turn.needs_load and not turn.started]
        return any(self._rank(turn, now) < BACKGROUND_RANK for turn in held_up)

    def _held_for_a_swap(self, lane: str) -> bool:
        return self.pool.is_awaited(lane) and self.ahead[lane] >= STARTS_AHEAD_OF_A_SWAP

    def _others_that_count(self, turn: Turn) -> int:
        if turn.kind == BACKGROUND:
            return len(self.waiting) - 1
        return sum(other.kind != BACKGROUND for other in self.waiting) - 1

    def _pump(self) -> None:
        self._stop_background_in_the_way(*self._grant_free_slots())

    def _ranked(self, now: float) -> list[tuple[int, Turn]]:
        by_rank: list[list[Turn]] = [[] for _ in KINDS]
        for turn in self.waiting:
            by_rank[self._rank(turn, now)].append(turn)
        if self._urgent_pending(now):
            by_rank[BACKGROUND_RANK].clear()
        return [(rank, turn) for rank, turns in enumerate(by_rank) for turn in turns]

    def _grant_free_slots(self) -> tuple[float, Counter, dict[str, int]]:
        now = self.pumped_at = self.clock()
        for lane in [lane for lane in self.ahead if not self.pool.is_awaited(lane)]:
            del self.ahead[lane]
        busy = Counter(turn.lane for turn in self.running)
        slots: dict[str, int] = {}
        for rank, turn in self._ranked(now):
            if turn.lane not in slots:
                slots[turn.lane] = self.pool.slots_for(turn.lane)
            if busy[turn.lane] >= slots[turn.lane] or self._held_for_a_swap(turn.lane):
                continue
            if self.pool.is_awaited(turn.lane):
                self.ahead[turn.lane] += 1
            busy[turn.lane] += 1
            self._grant(turn, rank, now)
        return now, busy, slots

    def _grant(self, turn: Turn, rank: int, now: float) -> None:
        turn.stoppable = self.stop_background and turn.may_stop and rank == BACKGROUND_RANK
        turn.granted_at = now
        del self.waiting[turn]
        self.running.append(turn)
        turn.granted.set()

    def _stop_background_in_the_way(self, now: float, busy: Counter, slots: dict) -> None:
        if not self.stop_background:
            return
        blocked = Counter(turn.lane for turn in self.waiting
                          if self._rank(turn, now) < BACKGROUND_RANK and busy[turn.lane] >= slots.get(turn.lane, 0))
        urgent = self._urgent_held_up(now)
        for lane in {turn.lane for turn in self.running}:
            here = [turn for turn in self.running if turn.lane == lane]
            swap_blocked = urgent and self.pool.is_awaited(lane)
            wanted = len(here) if swap_blocked else blocked[lane] - sum(turn.stopped for turn in here)
            candidates = [turn for turn in here if turn.stoppable and not turn.stopped]
            for turn in sorted(candidates, key=lambda turn: turn.order, reverse=True)[:max(wanted, 0)]:
                turn.stopped = True


def count_by_kind(turns: list[Turn]) -> dict:
    return {kind: sum(turn.kind == kind for turn in turns) for kind in KINDS}


def readable(connection: socket.socket, timeout: float) -> bool:
    with selectors.DefaultSelector() as selector:
        selector.register(connection, selectors.EVENT_READ)
        return bool(selector.select(timeout))


class ClientWatch:
    def __init__(self, connection: socket.socket, takes_interim_answers: bool):
        self.connection = connection
        self.takes_interim_answers = takes_interim_answers
        self.probed = False
        self.left = False

    def gone(self) -> bool:
        try:
            self.left = self.left or self._stopped_sending() and self.takes_interim_answers and self._refuses_an_answer()
        except (OSError, ValueError):
            self.left = True
        return self.left

    def _stopped_sending(self) -> bool:
        return readable(self.connection, 0) and not self.connection.recv(1, socket.MSG_PEEK)

    def _refuses_an_answer(self) -> bool:
        if self.probed:
            return self._was_reset()
        self.connection.sendall(INTERIM_ANSWER)
        self.probed = True
        deadline = time.monotonic() + RESET_WAIT_SECONDS
        while not self._was_reset():
            if time.monotonic() > deadline:
                return False
            time.sleep(RESET_POLL_SECONDS)
        return True

    def _was_reset(self) -> bool:
        return self.connection.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR) != 0


def open_stoppable(url: str, data: bytes, headers: dict, turn: Turn, timeout: float):
    parts = urlsplit(url)
    path = f"{parts.path}?{parts.query}" if parts.query else parts.path
    connection = http.client.HTTPConnection(parts.hostname, parts.port, timeout=timeout)
    try:
        connection.request("POST", path, body=data, headers={**headers, "Connection": "close"})
        deadline = time.monotonic() + timeout
        while not readable(connection.sock, POLL_SECONDS):
            if turn.stopped:
                raise Preempted()
            if time.monotonic() > deadline:
                raise TimeoutError("timed out")
        response = connection.getresponse()
        if response.status >= 400:
            raise urllib.error.HTTPError(url, response.status, response.reason, response.headers, io.BytesIO(response.read()))
    except http.client.HTTPException as error:
        connection.close()
        raise OSError(str(error)) from error
    except BaseException:
        connection.close()
        raise
    return response
