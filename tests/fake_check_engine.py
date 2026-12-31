import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MIB = 1024 * 1024
LAYER_LINE_VERBOSITY = 4
SECOND = 1_000_000_000
LAYERS = json.loads(os.environ["FAKE_ENGINE_LAYERS"])
SLOW_PATH = os.environ.get("FAKE_ENGINE_SLOW", "")
MODEL_MB = int(os.environ.get("FAKE_ENGINE_MODEL_MB", "1000"))
WARNING = os.environ.get("FAKE_ENGINE_WARNING", "")
CARD_SPEED, CPU_SPEED = 100, 10


class Handler(BaseHTTPRequestHandler):
    logs: Path

    def log_message(self, *args):
        pass

    def answer(self, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_load(self, kind: str) -> None:
        with open(self.logs / "model.log", "a") as log:
            if LAYERS[kind] is not None and int(os.environ.get("LL" "AMA_ARG_LOG_VERBOSITY", "3")) >= LAYER_LINE_VERBOSITY:
                log.write(f"load_tensors: offloaded {LAYERS[kind]}/30 layers to GPU\n")
            log.write(f"load_tensors:   CPU_Mapped model buffer size = {LAYERS.get('cpu_mb', 100)}.50 MiB\n")

    def do_GET(self) -> None:
        self.answer({"/api/tags": {"models": [{"name": "short", "size": MODEL_MB * MIB}]}, "/api/ps": {"models": []}}
                    .get(self.path, {"version": "test"}))

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if SLOW_PATH and self.path == SLOW_PATH:
            Path(os.environ["FAKE_ROOT"], "slow-step-reached").touch()
            time.sleep(600)
        on_cpu = (body.get("options") or {}).get("num_gpu") == 0
        kind = "cpu" if on_cpu else "big" if "Big" in body.get("model", "") else "card"
        if self.path == "/api/pull":
            self.answer({"status": "success"})
        elif self.path == "/api/embed":
            self.log_load(kind)
            self.answer({"embeddings": [[0.0] * 768]})
        elif self.path == "/api/tune":
            self.log_load(kind)
            tried = [{"setting": "current settings", "value": {}, "settings": {}, "prompt_tokens_per_second": 900.0,
                      "reply_tokens_per_second": 50.0},
                     {"setting": "batch", "value": {"batch": 2048}, "settings": {"batch": 2048}, "prompt_tokens_per_second": 1500.0,
                      "reply_tokens_per_second": 51.0},
                     {"setting": "cache_type", "value": {}, "settings": {"batch": 2048, "kv_cache_type": "f16"}, "failed": "no"}]
            self.answer({"recorded": True, "winner": {"batch": 2048}, "why": "less time", "tries": tried})
        elif self.path == "/api/generate" and not body.get("prompt"):
            self.answer({"model": "short"})
        elif self.path == "/api/generate":
            self.log_load(kind)
            speed = CPU_SPEED if on_cpu else CARD_SPEED
            self.answer({"prompt_eval_count": 1010, "prompt_eval_cached_count": 10, "prompt_eval_duration": 1000 * SECOND // (10 * speed),
                         "eval_count": 100, "eval_duration": 100 * SECOND // speed})
        else:
            self.log_load(kind)
            has_picture = body["messages"][0].get("images")
            self.answer({"message": {"content": "ROCK 42" if has_picture else "Paris."}, "total_duration": 2 * SECOND})


def main() -> None:
    config = json.loads(Path(sys.argv[1]).read_text())
    Handler.logs = Path(config["state_dir"]) / "logs"
    Handler.logs.mkdir(parents=True)
    host, port = config["listen"].split(":")
    if WARNING:
        print(f"2026-01-01 00:00:00,000 WARNING arty-engine.runner {WARNING}", flush=True)
    print("GPU backend rocm (set in the config), model runner x, 16000 MiB free of 16368 MiB", flush=True)
    ThreadingHTTPServer((host, int(port)), Handler).serve_forever()


if __name__ == "__main__":
    main()
