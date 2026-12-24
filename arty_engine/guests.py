import io
import json
import logging
import re
import select
import threading
import time
from collections import Counter
from http.server import ThreadingHTTPServer

from .carryon import carried_turn
from .guestdoor import OPEN, GuestDoor, NoKey
from .guestrequest import Unwelcome, clean_request, shown_answer
from .keys import ApiKey, presented_key
from .turns import BACKGROUND, POLL_SECONDS, ClientWatch, Turn

log = logging.getLogger("arty-engine.guests")

GUEST_KEY = ApiKey("guests", "guests")
NO_SUCH_MODEL = "there is no such model here"
SERVER_NAME = "server"
MOST_CONNECTIONS = 32
SPARE_CONNECTIONS = 4
READ_SECONDS = 15
HEADER_SECONDS = 10
BODY_SECONDS = 30
WRITE_SECONDS = 30
WRITE_SECONDS_ONCE_STOPPED = 1
READ_BYTES = 65536
DIGITS = re.compile(r"[0-9]+")
MOST_DIGITS = 12
PLAIN_WORDS = {400: "the model can't take this request; it may be too long", 401: "a valid key is needed", 403: "not allowed",
               404: "there is nothing here", 413: "the request is too large", 429: "too many requests at once; try again later",
               503: "the answer had to wait too long or was cut off; try again later"}
OTHER_WORDS = "the answer could not be made; try again later"


class GuestServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = MOST_CONNECTIONS

    def __init__(self, address, handler, most_per_caller: int):
        self.most_per_caller = most_per_caller
        self.lock = threading.Lock()
        self.connected: Counter[str] = Counter()
        super().__init__(address, handler)

    def takes_a_place(self, caller: str) -> bool:
        with self.lock:
            has_room = self.connected.total() < MOST_CONNECTIONS and self.connected[caller] < self.most_per_caller
            self.connected[caller] += has_room
            self.connected += Counter()
            return has_room

    def gives_its_place_back(self, caller: str) -> None:
        with self.lock:
            self.connected -= Counter([caller])

    def process_request(self, request, client_address):
        if not self.takes_a_place(client_address[0]):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.gives_its_place_back(client_address[0])
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.gives_its_place_back(client_address[0])

    def handle_error(self, request, client_address):
        log.info("a guest's connection from %s broke off", client_address[0])


class GuestReader(io.RawIOBase):
    def __init__(self, connection, seconds: float):
        self.connection = connection
        self.allow(seconds)

    def allow(self, seconds: float) -> None:
        self.deadline = time.monotonic() + seconds

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        left = self.deadline - time.monotonic()
        if left <= 0 or not select.select([self.connection], [], [], min(left, READ_SECONDS))[0]:
            raise TimeoutError("the guest did not send its request in time")
        return self.connection.recv_into(buffer)


class GuestWriter:
    def __init__(self, connection, is_stopped):
        self.connection = connection
        self.is_stopped = is_stopped
        self.closed = False

    def write(self, data) -> int:
        left, began, stopped_at = memoryview(data), time.monotonic(), None
        while left:
            if select.select([], [self.connection], [], POLL_SECONDS)[1]:
                left = left[self.connection.send(left[:READ_BYTES]):]
                began = time.monotonic()
                continue
            now = time.monotonic()
            stopped_at = (stopped_at or now) if self.is_stopped() else None
            if now - began >= WRITE_SECONDS or stopped_at and now - stopped_at >= WRITE_SECONDS_ONCE_STOPPED:
                raise ConnectionResetError("the guest does not read its answer")
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


def make_guest_handler(engine, handler):
    door: GuestDoor = engine.guests

    class GuestHandler(handler):
        timeout = READ_SECONDS
        turn: Turn | None = None
        asked_model = ""

        def version_string(self) -> str:
            return SERVER_NAME

        def setup(self):
            super().setup()
            self.began = time.monotonic()
            self.rfile.close()
            self.reader = GuestReader(self.connection, HEADER_SECONDS)
            self.rfile = io.BufferedReader(self.reader)
            self.wfile = GuestWriter(self.connection, lambda: self.turn is not None and self.turn.stopped)

        def _refusal(self, listen: str = "") -> str:
            return super()._refusal(door.listen)

        def _key_in_use(self, path: str):
            self.key = GUEST_KEY
            try:
                is_let_in = door.admits(presented_key(self.headers))
            except NoKey as error:
                log.warning("refused a guest: %s", error)
                is_let_in = False
            if not is_let_in:
                log.warning("refused a guest from %s: no valid key", self.client_address[0])
                raise Unwelcome(PLAIN_WORDS[401], 401)
            return door.let_in(self.client_address[0])

        def _body(self) -> dict:
            length = self.headers.get("Content-Length") or ""
            if not DIGITS.fullmatch(length):
                raise Unwelcome("Content-Length is needed")
            if len(length) > MOST_DIGITS or int(length) > door.limits["max_body_bytes"]:
                raise Unwelcome(PLAIN_WORDS[413], 413)
            try:
                asked = json.loads(self._read_in_time(int(length)))
            except (ValueError, RecursionError) as error:
                raise Unwelcome("the request must be JSON") from error
            if not isinstance(asked, dict):
                raise Unwelcome("the request must be a JSON object")
            return clean_request(asked, door.limits["max_tokens"])

        def _read_in_time(self, length: int) -> bytes:
            self.reader.allow(BODY_SECONDS)
            try:
                body = self.rfile.read(length)
            except TimeoutError as error:
                raise ConnectionResetError(str(error)) from error
            if len(body) < length:
                raise ConnectionResetError("the guest did not send its whole request")
            return body

        def _open_models(self) -> dict[str, str]:
            installed = {model.name for model in engine.listed_models() if not model.is_embedding}
            named = {listed: engine.resolved_name(listed) for listed in door.models}
            return {listed: name for listed, name in named.items() if name in installed}

        def _model(self, name):
            wanted = engine.resolved_name(name)
            if not isinstance(wanted, str) or wanted not in self._open_models().values():
                raise Unwelcome(NO_SUCH_MODEL, 404)
            self.asked_model = name
            return engine.model(wanted)

        def _turn(self, request: dict, may_stop: bool = True, carries: bool = False) -> Turn:
            gone = ClientWatch(self.connection, self._begin_answer).gone
            self.turn = carried_turn(BACKGROUND, gone, door.limits["max_seconds"] - (time.monotonic() - self.began))
            return self.turn

        def _engine_shaped(self, payload):
            return shown_answer(payload, self.asked_model) if isinstance(payload, dict) else payload

        def _wants_openai_errors(self) -> bool:
            return True

        def _fail(self, status: int, message: str, retry_after: int | None = None) -> None:
            super()._fail(status, PLAIN_WORDS.get(status, OTHER_WORDS), retry_after)

        def _guest_chat(self) -> None:
            try:
                self.v1_chat()
            except Unwelcome as error:
                super()._fail(error.status, str(error))

        def _guest_models(self) -> None:
            self._send_json(200, {"object": "list", "data": [{"id": name, "object": "model", "created": 0, "owned_by": SERVER_NAME}
                                                             for name in self._open_models()]})

        def do_GET(self):
            self._dispatch({"/v1/models": self._guest_models})

        def do_POST(self):
            self._dispatch({"/v1/chat/completions": self._guest_chat})

        def do_DELETE(self):
            self._dispatch({})

        def do_HEAD(self):
            self.close_connection = True
            self.send_response(405)
            self.send_header("Connection", "close")
            self.send_header("Content-Length", "0")
            self.end_headers()

    return GuestHandler


def open_door(engine, address: tuple[str, int], handler) -> GuestServer | None:
    door: GuestDoor = engine.guests
    try:
        door.key()
        server = GuestServer(address, make_guest_handler(engine, handler), door.limits["max_per_caller"] + SPARE_CONNECTIONS)
    except (NoKey, OSError, OverflowError) as error:
        door.close(str(error))
        log.error("the guests' door stays closed: %s", error)
        return None
    door.state = OPEN
    threading.Thread(target=server.serve_forever, name="guests' door", daemon=True).start()
    log.info("guests' door on %s for %s", door.listen, ", ".join(door.models))
    return server


def close_door(engine, server: GuestServer) -> None:
    engine.guests.close("the engine is stopping")
    server.shutdown()
    server.server_close()
