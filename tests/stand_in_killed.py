import os
import signal
import sys
import threading
from pathlib import Path

from fake_runner import FakeRunnerServer, read_api_key

DEATHS_LEFT, PART_SENT = "STAND_IN_DEATHS_LEFT", "STAND_IN_PART_SENT"
ROUTES = ("/v1/chat/completions", "/completion")
EVENT = 'data: {"choices": [{"index": 0, "finish_reason": null, "delta": {"content": "h"}}]}'
LAST_EVENT = 'data: {"choices": [{"index": 0, "finish_reason": "stop", "delta": {}}]}'
WHOLE = {"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "h"}}]}


def is_killed_now() -> bool:
    left = Path(os.environ[DEATHS_LEFT])
    deaths = int(left.read_text())
    left.write_text(str(max(0, deaths - 1)))
    return deaths > 0


def chunk(text: str) -> bytes:
    return f"{len(text):x}\r\n{text}\r\n".encode()


def killed_in_the_answer(streams: bool):
    def answer(handler) -> None:
        if os.environ.get(PART_SENT):
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream" if streams else "application/json")
            handler.send_header(*(("Transfer-Encoding", "chunked") if streams else ("Content-Length", "1000")))
            handler.end_headers()
            handler.wfile.write(chunk(f"{EVENT}\n\n") if streams else b'{"choices": [')
            handler.wfile.flush()
        os.kill(os.getpid(), signal.SIGKILL)
    return answer


def answer_to(body: dict) -> dict:
    if is_killed_now():
        return {"by_hand": killed_in_the_answer(bool(body.get("stream")))}
    return {"sse": [EVENT, LAST_EVENT, "data: [DONE]"]} if body.get("stream") else {"json": WHOLE}


if __name__ == "__main__":
    port = int(sys.argv[sys.argv.index("--port") + 1])
    FakeRunnerServer(port, dict.fromkeys(ROUTES, answer_to), api_key=read_api_key(sys.argv))
    threading.Event().wait()
