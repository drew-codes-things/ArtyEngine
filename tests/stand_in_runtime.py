import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

RECORD, FAULT = "STAND_IN_RECORD", "STAND_IN_FAULT"
NO_KEY, NEVER_READY, NO_CHAT = "no key", "never ready", "no chat"
DRIPS, DRIPS_WHEN_ASKED_IF_READY, NESTED = "drips", "drips when asked if ready", "nested"
HANGS_AND_IGNORES_THE_END = "hangs and ignores the end"
DRIP_SECONDS = 0.2
CHILD = "child"


def flags(arguments: list[str], switches: tuple = ()) -> dict:
    found, left = {}, list(arguments)
    while left:
        name = left.pop(0)
        found[name] = True if name in switches else left.pop(0)
    return found


def settings_of(path: str) -> dict:
    with open(path) as handle:
        return json.load(handle)


def read_start(arguments: list[str]) -> dict:
    if arguments[1] == "serve":
        given = flags(arguments[2:])
        settings = settings_of(given["--config"])
        assert settings["server"]["port"] == int(given["--port"]) and settings["max-context"] == int(given["--max-context"])
        return {"model": settings["model"], "context": settings["max-context"], "host": given["--host"],
                "port": settings["server"]["port"], "key": given["--api-key"], "settings_file": given["--config"]}
    if arguments[1] == "launch":
        given = flags(arguments[2:], ("--no-tui",))
        assert given["--no-tui"] and given["--access"] == "local" and "--host" not in given
        return {"model": given["--model-path"], "context": given["--context"], "host": "127.0.0.1", "port": int(given["--port"]),
                "key": given["--api-key"], "settings_file": ""}
    given = flags(arguments[2:])
    settings = settings_of(given["--config"])
    return {"model": settings["model"], "context": settings["context"], "host": settings["host"], "port": settings["port"],
            "key": settings["api_key"], "settings_file": given["--config"]}


def start_child() -> int:
    child = subprocess.Popen([sys.executable, __file__, CHILD], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    return int(child.stdout.readline())


def be_a_child() -> None:
    with socket.create_server(("127.0.0.1", 0)) as listening:
        print(listening.getsockname()[1], flush=True)
        time.sleep(120)


def is_listening(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def is_gone(port: int) -> bool:
    ends = time.monotonic() + 10
    while is_listening(port) and time.monotonic() < ends:
        time.sleep(0.1)
    return not is_listening(port)


def kills_take_half_a_second(monkeypatch) -> None:
    killpg = os.killpg

    def kill_what_is_left(group: int) -> None:
        with suppress(ProcessLookupError):
            killpg(group, signal.SIGKILL)

    def kill_late(group: int, number: int) -> None:
        if number == signal.SIGKILL:
            threading.Timer(0.5, kill_what_is_left, (group,)).start()
        else:
            killpg(group, number)
    monkeypatch.setattr(os, "killpg", kill_late)


def handler_for(start: dict, fault: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def answer(self, status: int, payload: dict) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def drip(self) -> None:
            self.send_response(200)
            self.end_headers()
            while True:
                self.wfile.write(b" ")
                time.sleep(DRIP_SECONDS)

        def answer_nested(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"[" * 1_000_000)

        def is_refused(self) -> bool:
            if fault == NO_KEY or self.headers.get("Authorization") == f"Bearer {start['key']}":
                return False
            self.answer(401, {"error": "no key"})
            return True

        def do_GET(self):
            if not self.is_refused():
                if fault == DRIPS_WHEN_ASKED_IF_READY:
                    self.drip()
                is_ready = self.path == "/v1/models" and fault != NEVER_READY
                self.answer(200 if is_ready else 404, {"data": []})

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            if not self.is_refused():
                if fault in (DRIPS, HANGS_AND_IGNORES_THE_END):
                    self.drip()
                if fault == NESTED:
                    self.answer_nested()
                    return
                has_chat = self.path == "/v1/chat/completions" and fault != NO_CHAT
                self.answer(200 if has_chat else 404, {"choices": [{"message": {"role": "assistant", "content": "ok"}}]})
    return Handler


def main(arguments: list[str]) -> None:
    start = read_start(arguments)
    if os.environ.get(FAULT) == HANGS_AND_IGNORES_THE_END:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    with open(os.environ[RECORD], "w") as record:
        json.dump({**start, "arguments": arguments, "pid": os.getpid(), "environment": dict(os.environ),
                   "settings_mode": os.stat(start["settings_file"]).st_mode & 0o777 if start["settings_file"] else None, "child_port": start_child()}, record)
    print(f"started with the key {start['key']}", flush=True)
    ThreadingHTTPServer((start["host"], start["port"]), handler_for(start, os.environ.get(FAULT, ""))).serve_forever()


if __name__ == "__main__":
    be_a_child() if sys.argv[1:] == [CHILD] else main(sys.argv[1:])
