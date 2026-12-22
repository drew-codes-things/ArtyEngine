import json
import threading
import time
from pathlib import Path

from fake_runner import FakeLauncher


class SlotRuntime:
    def __init__(self, tmp_path: Path):
        self.folder = tmp_path / "state" / "slots" / "qwen3_14b"
        self.slot: list[int] = []
        self.calls: list[str] = []
        self.overrides: dict = {}
        self.launcher = FakeLauncher({
            "/v1/chat/completions": self._named("chat", self.chat), "/apply-template": self._named("render", self.render),
            "/tokenize": self._named("tokenize", self.tokenize), "/completion": self._named("read", self.read),
            "/slots/0?action=save": self._named("save", self.save), "/slots/0?action=restore": self._named("restore", self.restore),
            "/slots/0?action=erase": self._named("erase", self.erase)})

    def launch(self, arguments, **kwargs):
        self.slot = []
        self.calls.append("launch")
        return self.launcher(arguments, **kwargs)

    def _named(self, name, answer):
        def reply(body):
            self.calls.append(name)
            return self.overrides.get(name, answer)(body)
        return reply

    @staticmethod
    def rendered(body: dict) -> str:
        tools = json.dumps(body["tools"]) + "\n" if body.get("tools") else ""
        return tools + "".join(f"<{message['role']}>\n{message['content']}\n" for message in body["messages"]) + "<assistant>\n"

    def render(self, body):
        return {"json": {"prompt": self.rendered(body)}}

    def tokenize(self, body):
        return {"json": {"tokens": [ord(letter) for letter in body["content"]]}}

    def _take(self, tokens: list[int], reuse: bool) -> int:
        reused = 0
        while reuse and reused < min(len(tokens), len(self.slot)) and tokens[reused] == self.slot[reused]:
            reused += 1
        self.slot = tokens
        return reused

    def chat(self, body):
        prompt = [ord(letter) for letter in self.rendered(body)]
        reused = self._take(prompt, reuse=True)
        timings = {"cache_n": reused, "prompt_n": len(prompt) - reused, "predicted_n": 1}
        if body.get("stream"):
            events = [{"choices": [{"delta": {"content": "fine"}}]},
                      {"choices": [{"delta": {}, "finish_reason": "stop"}], "timings": timings}]
            return {"sse": [f"data: {json.dumps(event)}" for event in events] + ["data: [DONE]"]}
        return {"json": {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "fine"}}],
                         "timings": timings}}

    def read(self, body):
        time.sleep(0.05)
        self._take(list(body["prompt"]), reuse=body.get("cache_prompt", True))
        return {"json": {"content": "", "stop": True}}

    def save(self, body):
        data = json.dumps(self.slot).encode()
        (self.folder / body["filename"]).write_bytes(data)
        return {"json": {"id_slot": 0, "filename": body["filename"], "n_saved": len(self.slot), "n_written": len(data)}}

    def restore(self, body):
        self.slot = json.loads((self.folder / body["filename"]).read_bytes())
        return {"json": {"id_slot": 0, "filename": body["filename"], "n_restored": len(self.slot)}}

    def erase(self, body):
        self.slot = []
        return {"json": {"id_slot": 0, "n_erased": 0}}


class Held:
    def __init__(self, answer):
        self.answer = answer
        self.reached = threading.Event()
        self.go_on = threading.Event()

    def __call__(self, body):
        self.reached.set()
        assert self.go_on.wait(30)
        return self.answer(body)
