import contextlib
import http.client
import io
import itertools
import selectors
import socket
import threading
import time
import urllib.error
from collections import Counter
from functools import partial
from urllib.parse import urlsplit

from .translate import PREEMPTED, RequestError

PRIORITY_FIELD = "priority"
VOICE = "voice"
DEFAULT_KIND = "chat"
BACKGROUND = "background"
KINDS = (VOICE, DEFAULT_KIND, BACKGROUND)
BACKGROUND_RANK = KINDS.index(BACKGROUND)
GUEST_RANK = BACKGROUND_RANK + 1
POLL_SECONDS = 0.1
HANDOVER_SECONDS = 2.0
STARTS_AHEAD_OF_A_SWAP = 4
QUEUE_FULL_STATUS = 429
RETRY_AFTER_SECONDS = 5
UNAVAILABLE_STATUS = 503
TOO_LATE = "this answer took too long"
INTERIM_ANSWER = b"HTTP/1.1 100 Continue\r\n\r\n"
RESET_WAIT_SECONDS = 0.05
RESET_POLL_SECONDS = 0.005
RESUME_QUIET_SECONDS = 1.0
SWAP_QUIET_SECONDS = 10.0
LONGEST_CARRIED_WAIT_SECONDS = 3600


class TurnRefused(Exception):
    def __init__(self, status: int, message: str, retry_after: int | None = None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


def too_late(why: str) -> TurnRefused:
    return TurnRefused(UNAVAILABLE_STATUS, f"{TOO_LATE}: {why}; ask again later", RETRY_AFTER_SECONDS)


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


def do_nothing() -> None:
    pass


class Turn:
    def __init__(self, kind: str = DEFAULT_KIND, gone=lambda: False, may_stop: bool = False, carried=None):
        self.kind = kind
        self.gone = gone
        self.may_stop = may_stop
        self.carried = carried
        self.notes = None
        self.is_back = False
        self.lane = ""
        self.order = 0
        self.arrived = 0.0
        self.granted = threading.Event()
        self.granted_at = 0.0
        self.started = False
        self.thread = 0
        self.needs_load = False
        self.waits_for_rest = False
        self.waited = False
        self.stoppable = False
        self.stopped = False
        self.was_cut = False
        self.hang_up = do_nothing

    def ended_early(self) -> bool:
        return self.stopped or self.was_cut

    def stop(self) -> None:
        self.stopped = True
        self.hang_up()

    def line_up_again(self) -> None:
        self.carried.stops += 1
        self.is_back = True
        self.granted.clear()
        self.started = self.needs_load = self.stoppable = self.stopped = self.was_cut = False
        self.hang_up = do_nothing


class TurnQueue:
    def __init__(self, pool, limit: int, promote_after: float, stop_background: bool, clock=time.monotonic,
                 longest_carried_wait: float = LONGEST_CARRIED_WAIT_SECONDS):
        self.pool = pool
        self.limit = limit
        self.promote_after = promote_after
        self.stop_background = stop_background
        self.clock = clock
        self.longest_carried_wait = longest_carried_wait
        self.guests_start_at = float("-inf")
        self.lock = threading.Lock()
        self.waiting: dict[Turn, None] = {}
        self.running: list[Turn] = []
        self.beside: list[Turn] = []
        self.ahead: Counter[str] = Counter()
        self.arrivals = itertools.count()
        self.pumped_at = 0.0

    def enter(self, turn: Turn, lane: str) -> None:
        with self.lock:
            turn.lane, turn.arrived = lane, self.clock()
            turn.thread = threading.get_ident()
            if turn.is_back:
                self.waiting = {turn: None, **self.waiting}
            else:
                turn.order = next(self.arrivals)
                self.waiting[turn] = None
            now, busy, slots = self._grant_free_slots()
            turn.waited = not turn.granted.is_set()
            if turn.waited and not turn.is_back and self._others_that_count(turn) >= self.limit:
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
            if turn.notes:
                turn.notes.waiting()
            with self.lock:
                if self.clock() - self.pumped_at >= POLL_SECONDS:
                    self._pump()
        self._check_still_wanted(turn)
        if turn.notes:
            turn.notes.over()

    def _check_still_wanted(self, turn: Turn) -> None:
        if turn.waited and turn.gone():
            raise ConnectionResetError("the client went away while its request was waiting")
        if self.pool.closing:
            raise TurnRefused(UNAVAILABLE_STATUS, "the engine is stopping; ask again")
        if turn.carried and not turn.granted.is_set():
            turn.carried.check_time()
            if turn.carried.waited + self.clock() - turn.arrived >= self.longest_carried_wait:
                raise too_late(f"more urgent requests kept it waiting for {self.longest_carried_wait:g} s (carry_on_wait_seconds)")

    def start(self, turn: Turn) -> None:
        with self.lock:
            turn.started = True
            self._pump()

    def load_needed(self) -> None:
        with self.lock:
            mine = [turn for turn in [*self.running, *self.beside] if turn.thread == threading.get_ident()]
            for turn in mine:
                turn.needs_load = True
                turn.waits_for_rest = bool(turn.carried) and self._owner_is_at_work()
            self._pump()
        if any(turn.waits_for_rest for turn in mine):
            raise Preempted()

    @contextlib.contextmanager
    def without_a_slot(self):
        turn = Turn(BACKGROUND)
        turn.thread, turn.arrived = threading.get_ident(), self.clock()
        with self.lock:
            self.beside.append(turn)
        try:
            yield
        finally:
            with self.lock:
                self.beside.remove(turn)
                if turn.needs_load:
                    self.guests_start_at = max(self.guests_start_at, self.clock() + SWAP_QUIET_SECONDS)
                self._pump()

    def review(self) -> None:
        with self.lock:
            self._pump()

    def leave(self, turn: Turn) -> None:
        with self.lock:
            self.waiting.pop(turn, None)
            if turn in self.running:
                self.running.remove(turn)
                if not turn.carried:
                    self.guests_start_at = max(self.guests_start_at, self.clock() + RESUME_QUIET_SECONDS)
            self._pump()

    def queued(self, lane: str) -> bool:
        with self.lock:
            now = self.clock()
            guests_count = not self._urgent_pending(now, GUEST_RANK)
            fresh = [turn for turn in self.running if turn.lane == lane and not turn.started and (guests_count or not turn.carried)]
            if fresh:
                return any(now - turn.granted_at < HANDOVER_SECONDS for turn in fresh)
            if self._held_for_a_swap(lane):
                return False
            urgent = self._urgent_pending(now)
            return any(turn.lane == lane and not (urgent and self._rank(turn, now) >= BACKGROUND_RANK)
                       and (guests_count or not turn.carried) for turn in self.waiting)

    def status(self) -> dict:
        with self.lock:
            now = self.clock()
            pending = [*self.waiting] + [turn for turn in self.running if not turn.started]
            started = [turn for turn in self.running if turn.started]
            longest = max((now - turn.arrived for turn in pending), default=0.0)
        return {"running": count_by_kind(started), "waiting": count_by_kind(pending),
                "longest_wait_seconds": round(longest, 1), "queue_limit": self.limit}

    def stop_guests(self, lane: str) -> None:
        with self.lock:
            self.guests_start_at = self.clock() + SWAP_QUIET_SECONDS
            stop_newest([turn for turn in self.running if turn.lane == lane], guests=True, most=len(self.running))

    def carried_answers(self) -> list[dict]:
        with self.lock:
            return [turn.carried.describe(state_of(turn), turn.lane) for turn in [*self.running, *self.waiting] if turn.carried]

    def _rank(self, turn: Turn, now: float) -> int:
        if turn.carried:
            return GUEST_RANK
        return max(0, KINDS.index(turn.kind) - int((now - turn.arrived) // self.promote_after))

    def _urgent_pending(self, now: float, below: int = BACKGROUND_RANK) -> bool:
        pending = [*self.waiting] + [turn for turn in self.running if not turn.started] + [turn for turn in self.beside if turn.needs_load]
        return any(self._rank(turn, now) < below for turn in pending)

    def _owner_is_at_work(self) -> bool:
        return any(not turn.carried for turn in [*self.waiting, *self.running]) or any(turn.needs_load for turn in self.beside)

    def _held_up(self, now: float, below: int) -> bool:
        held_up = [*self.waiting] + [turn for turn in [*self.running, *self.beside] if turn.needs_load and not turn.started]
        return any(self._rank(turn, now) < below for turn in held_up)

    def _held_for_a_swap(self, lane: str) -> bool:
        return self.pool.is_awaited(lane) and self.ahead[lane] >= STARTS_AHEAD_OF_A_SWAP

    def _others_that_count(self, turn: Turn) -> int:
        if turn.carried:
            return len(self.waiting) - 1
        if turn.kind == BACKGROUND:
            return sum(not other.carried for other in self.waiting) - 1
        return sum(other.kind != BACKGROUND for other in self.waiting) - 1

    def _pump(self) -> None:
        self._stop_background_in_the_way(*self._grant_free_slots())

    def _ranked(self, now: float) -> list[tuple[int, Turn]]:
        by_rank: list[list[Turn]] = [[] for _ in range(GUEST_RANK + 1)]
        for turn in self.waiting:
            by_rank[self._rank(turn, now)].append(turn)
        if self._urgent_pending(now):
            by_rank[BACKGROUND_RANK].clear()
        if now < self.guests_start_at or self._urgent_pending(now, GUEST_RANK):
            by_rank[GUEST_RANK].clear()
        elif self._owner_is_at_work():
            by_rank[GUEST_RANK] = [turn for turn in by_rank[GUEST_RANK] if not turn.waits_for_rest]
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
        turn.stoppable = turn.may_stop and (rank == GUEST_RANK or self.stop_background and rank == BACKGROUND_RANK)
        if turn.carried:
            turn.carried.waited += now - turn.arrived
        turn.granted_at, turn.waits_for_rest = now, False
        del self.waiting[turn]
        self.running.append(turn)
        turn.granted.set()

    def _stop_background_in_the_way(self, now: float, busy: Counter, slots: dict) -> None:
        if not any(turn.stoppable for turn in self.running):
            return
        by_urgent, by_any = (self._blocked(now, busy, slots, below) for below in (BACKGROUND_RANK, GUEST_RANK))
        urgent_waits, any_waits = (self._held_up(now, below) for below in (BACKGROUND_RANK, GUEST_RANK))
        for lane in {turn.lane for turn in self.running}:
            here = [turn for turn in self.running if turn.lane == lane]
            stopped = sum(turn.stopped for turn in here)
            swaps = self.pool.is_awaited(lane)
            guests = stop_newest(here, True, len(here) if any_waits and swaps else by_any[lane] - stopped)
            stop_newest(here, False, len(here) if urgent_waits and swaps else by_urgent[lane] - stopped - guests)

    def _blocked(self, now: float, busy: Counter, slots: dict, below: int) -> Counter:
        return Counter(turn.lane for turn in self.waiting
                       if self._rank(turn, now) < below and busy[turn.lane] >= slots.get(turn.lane, 0))


def stop_newest(turns: list[Turn], guests: bool, most: int) -> int:
    candidates = [turn for turn in turns if turn.stoppable and not turn.stopped and (turn.carried is not None) == guests]
    chosen = sorted(candidates, key=lambda turn: turn.order, reverse=True)[:max(most, 0)]
    for turn in chosen:
        turn.stop()
    return len(chosen)


def state_of(turn: Turn) -> str:
    if turn.started and not turn.stopped:
        return "running"
    return "stopped" if turn.is_back or turn.stopped else "waiting"


def count_by_kind(turns: list[Turn]) -> dict:
    return {kind: sum(turn.kind == kind for turn in turns) for kind in KINDS}


def readable(connection: socket.socket, timeout: float) -> bool:
    with selectors.DefaultSelector() as selector:
        selector.register(connection, selectors.EVENT_READ)
        return bool(selector.select(timeout))


class ClientWatch:
    def __init__(self, connection: socket.socket, begin_answer):
        self.connection = connection
        self.begin_answer = begin_answer
        self.probed = False
        self.left = False

    def gone(self) -> bool:
        try:
            self.left = self.left or self._stopped_sending() and self._refuses_an_answer()
        except (OSError, ValueError):
            self.left = True
        return self.left

    def _stopped_sending(self) -> bool:
        return readable(self.connection, 0) and not self.connection.recv(1, socket.MSG_PEEK)

    def _refuses_an_answer(self) -> bool:
        if self.probed:
            return self._was_reset()
        self.begin_answer()
        self.probed = True
        deadline = time.monotonic() + RESET_WAIT_SECONDS
        while not self._was_reset():
            if time.monotonic() > deadline:
                return False
            time.sleep(RESET_POLL_SECONDS)
        return True

    def _was_reset(self) -> bool:
        return self.connection.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR) != 0


def shut(connection: socket.socket) -> None:
    with contextlib.suppress(OSError):
        connection.shutdown(socket.SHUT_RDWR)


def open_stoppable(url: str, data: bytes, headers: dict, turn: Turn, timeout: float):
    if turn.carried:
        timeout = min(timeout, max(turn.carried.seconds_left(), POLL_SECONDS))
    parts = urlsplit(url)
    path = f"{parts.path}?{parts.query}" if parts.query else parts.path
    connection = http.client.HTTPConnection(parts.hostname, parts.port, timeout=timeout)
    try:
        connection.connect()
        if turn.carried:
            turn.hang_up = partial(shut, connection.sock)
            if turn.stopped:
                raise Preempted()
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
    except (http.client.HTTPException, OSError) as error:
        connection.close()
        if turn.carried and turn.stopped:
            raise Preempted() from error
        if isinstance(error, http.client.HTTPException):
            raise OSError(str(error)) from error
        raise
    except BaseException:
        connection.close()
        raise
    return response
