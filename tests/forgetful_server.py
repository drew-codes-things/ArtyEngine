import json
import re
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CHARACTERS_PER_TOKEN = 4
READING_NANOSECONDS_PER_TOKEN = 1_000_000
SHUTDOWN_POLL_SECONDS = 0.01


def remembers_everything(tokens: int, question: str, with_tools: bool) -> bool:
    return False


def answers_at_once(tokens: int) -> float:
    return 0


def found_answer(text: str, question: str) -> str:
    town = question.rstrip("?").split(" at " if "crates" in question else " of ")[-1].split()[0]
    crates = re.search(rf"The harbour at {town} keeps (\d+) crates", text)
    if "crates" in question:
        return crates.group(1) if crates else "UNKNOWN"
    guard = re.search(rf"The night guard of {town} is (\w+ \w+)\.", text)
    key = re.search(rf"{guard.group(1)} carries the key with number (\d+)", text) if guard else None
    return key.group(1) if key else "UNKNOWN"


class ForgetfulServer:
    def __init__(self, forgets: Callable[[int, str, bool], bool] = remembers_everything, waits: Callable[[int], float] = answers_at_once):
        self.forgets = forgets
        self.waits = waits
        self.breaks_at_tokens = None
        self.counts_tokens = True
        self.characters_per_token = CHARACTERS_PER_TOKEN
        self.calls_a_tool = False
        self.trickles = False
        self.cuts_at_tokens = None
        self.share_of_chats_read_before = 0
        self.loads = True
        self.load_waits = 0
        self.loaded: list[str] = []
        self.requests: list[dict] = []
        self.read: list[str] = []
        self.closing = threading.Event()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _start(self, status):
                self.send_response(status)
                self.end_headers()

            def _line(self, payload):
                self.wfile.write(json.dumps(payload).encode() + b"\n")
                self.wfile.flush()

            def do_GET(self):
                self._start(200)
                self._line({"models": [{"name": name} for name in server.loaded]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/generate":
                    server.closing.wait(server.load_waits)
                    self._start(200 if server.loads else 404)
                    self._line({"done": True})
                    return
                server.requests.append(body)
                try:
                    self._answer(body)
                except BrokenPipeError:
                    pass

            def _answer(self, body):
                conversation = "\n".join(message["content"] for message in body["messages"])
                text, _, question = conversation.rpartition("\n")
                tokens = (len(conversation) + len(json.dumps(body.get("tools", "")))) // server.characters_per_token
                if server.breaks_at_tokens and tokens >= server.breaks_at_tokens:
                    self._start(500)
                    return
                if server.cuts_at_tokens and tokens > server.cuts_at_tokens:
                    tokens = server.cuts_at_tokens
                    text = text[-tokens * CHARACTERS_PER_TOKEN:]
                with_tools = bool(body.get("tools"))
                was_read = text in server.read
                read_before = int(tokens * server.share_of_chats_read_before) if with_tools else 0
                cached = len(text) // CHARACTERS_PER_TOKEN if was_read else read_before
                server.read.append(text)
                self._start(200)
                if not was_read:
                    server.closing.wait(server.waits(tokens))
                while server.trickles and not server.closing.wait(0.05):
                    self._line({"message": {"content": "well "}})
                forgotten = server.forgets(tokens, question, with_tools)
                message = {"content": "UNKNOWN" if forgotten else found_answer(text, question)}
                if server.calls_a_tool and with_tools:
                    message = {"content": "", "tool_calls": [{"function": {"name": "recall_conversations", "arguments": {}}}]}
                counts = {"prompt_eval_count": tokens, "prompt_eval_cached_count": cached,
                          "prompt_eval_duration": (tokens - cached) * READING_NANOSECONDS_PER_TOKEN} if server.counts_tokens else {}
                self._line({"message": message})
                self._line({"message": {"content": ""}, "done": True, **counts})

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}"
        threading.Thread(target=self.http.serve_forever, args=(SHUTDOWN_POLL_SECONDS,), daemon=True).start()

    def close(self):
        self.closing.set()
        self.http.shutdown()
        self.http.server_close()
