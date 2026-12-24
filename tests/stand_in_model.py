import json
import re
import threading
import time

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
CALL_OPEN, CALL_CLOSE = "<tool_call>", "</tool_call>"
CALL_RULE = '<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
TOKEN = re.compile(r"\s*</?(?:think|tool_call)>|\s*[^\s<]+|\s*<")
LOST = "<<the text so far is not what was written>>"
WAIT_SECONDS = 20
HEAD = {"id": "chatcmpl-stand-in", "object": "chat.completion.chunk", "created": 1, "model": "stand-in",
        "system_fingerprint": "stand-in"}


def data_line(event: dict) -> str:
    return f"data: {json.dumps(event)}"


def tokens_of(text: str) -> list[str]:
    return TOKEN.findall(text)


class Deltas:
    def __init__(self):
        self.thinks = self.calls = self.is_fresh = False
        self.call, self.index = "", -1

    def of(self, token: str) -> list[dict]:
        tag = token.strip()
        if tag in (THINK_OPEN, THINK_CLOSE, CALL_OPEN, CALL_CLOSE):
            return self._tag(tag)
        if self.calls:
            return self._piece_of_a_call(token)
        text = token.lstrip() if self.is_fresh else token
        self.is_fresh = False
        return [{"reasoning_content" if self.thinks else "content": text}]

    def _tag(self, tag: str) -> list[dict]:
        self.thinks, self.calls, self.is_fresh = tag == THINK_OPEN, tag == CALL_OPEN, True
        if tag == CALL_OPEN:
            self.call, self.index = "", self.index + 1
        return []

    def _piece_of_a_call(self, token: str) -> list[dict]:
        before, self.call = self.call, self.call + token
        named = re.match(r'\s*{"name": "(\w+)", "arguments":', self.call)
        if not named:
            return []
        sent = max(0, len(before) - named.end()) if len(before) >= named.end() else 0
        arguments = self.call[named.end():]
        end = len(arguments) - (len(arguments) - len(arguments.rstrip("}")) > arguments.count("{"))
        piece = {"index": self.index, "function": {"arguments": arguments[sent:end]}}
        if len(before) < named.end():
            piece = {**piece, "id": f"call_{self.index}", "type": "function"}
            piece["function"]["name"] = named.group(1)
        return [{"tool_calls": [piece]}]


class StandInModel:
    def __init__(self, scripts: dict | None = None, token_seconds: float = 0.0, template: str = f"{THINK_OPEN}{THINK_CLOSE}"):
        self.scripts = scripts or {}
        self.token_seconds = token_seconds
        self.template = template
        self.call_rule = CALL_RULE
        self.starts: list[tuple[str, str]] = []
        self.holds: dict[str, list[int]] = {}
        self.reached: dict[str, threading.Event] = {}
        self.released: dict[str, threading.Event] = {}
        self.ending = threading.Event()

    def hold(self, text: str, *tokens: int) -> None:
        self.holds[text] = sorted(tokens)
        self.reached[text], self.released[text] = threading.Event(), threading.Event()

    def written_at(self, text: str) -> None:
        assert self.reached[text].wait(WAIT_SECONDS), f"{text} never got that far"
        self.reached[text].clear()

    def release_all(self) -> None:
        self.ending.set()

    def prompt_of(self, body: dict) -> str:
        said = "".join(f"<|{message['role']}|>{message['content']}" for message in body["messages"])
        return f"{self.call_rule if body.get('tools') else ''}{said}<|assistant|>\n"

    def render(self, body: dict) -> dict:
        return {"json": {"prompt": self.prompt_of(body)}}

    def props(self, body: dict) -> dict:
        return {"json": {"chat_template": self.template}}

    def asked(self, body: dict) -> str:
        return body["messages"][-1]["content"]

    def tokens_from(self, text: str, start: int, limit: int):
        tokens = tokens_of(self.scripts.get(text, f"echo {text}"))
        end = len(tokens) if limit < 0 else min(len(tokens), start + limit)
        for number in range(start, end):
            while self.holds.get(text) and number == self.holds[text][0]:
                self.holds[text].pop(0)
                self.reached[text].set()
                while not self.released[text].wait(0.01) and not self.ending.is_set():
                    yield None
                self.released[text].clear()
            if self.token_seconds:
                time.sleep(self.token_seconds)
            yield tokens[number]
        yield "length" if end < len(tokens) else "stop"

    def events(self, body: dict):
        text, deltas, count = self.asked(body), Deltas(), 0
        self.starts.append((text, ""))
        prompt = len(tokens_of(self.prompt_of(body)))
        limit = body.get("max_tokens", -1)
        yield data_line({**HEAD, "choices": [{"index": 0, "finish_reason": None, "delta": {"role": "assistant", "content": None}}]})
        stream = self.tokens_from(text, 0, limit)
        for token in stream:
            if token is None:
                yield ": still here"
                continue
            if token in ("stop", "length"):
                finish = "tool_calls" if token == "stop" and deltas.index >= 0 else token
                break
            count += 1
            timings = {"prompt_n": prompt, "cache_n": 0, "prompt_ms": 5.0, "predicted_n": count, "predicted_ms": count * 1.0}
            for delta in deltas.of(token):
                yield data_line({**HEAD, "choices": [{"index": 0, "finish_reason": None, "delta": delta}], "timings": timings})
        yield data_line({**HEAD, "choices": [{"index": 0, "finish_reason": finish, "delta": {}}]})
        usage = {"completion_tokens": count, "prompt_tokens": prompt, "total_tokens": count + prompt}
        timings = {"prompt_n": prompt, "cache_n": 0, "prompt_ms": 5.0, "predicted_n": count, "predicted_ms": count * 1.0}
        yield data_line({**HEAD, "choices": [], "usage": usage, "timings": timings})
        yield "data: [DONE]"

    def chat(self, body: dict) -> dict:
        if body.get("stream"):
            return {"live_sse": self.events(body)}
        events = [json.loads(line[6:]) for line in self.events(body) if line.startswith("data: {")]
        message, calls = {"role": "assistant", "content": ""}, {}
        for event in events:
            for choice in event["choices"]:
                message["content"] += choice["delta"].get("content") or ""
                if choice["delta"].get("reasoning_content"):
                    message["reasoning_content"] = message.get("reasoning_content", "") + choice["delta"]["reasoning_content"]
                for piece in choice["delta"].get("tool_calls") or []:
                    if "id" in piece:
                        calls[piece["index"]] = {"id": piece["id"], "type": "function", "function": dict(piece["function"])}
                    else:
                        calls[piece["index"]]["function"]["arguments"] += piece["function"]["arguments"]
        if calls:
            message["tool_calls"] = list(calls.values())
        finish = events[-2]["choices"][0]["finish_reason"]
        return {"json": {**HEAD, "object": "chat.completion", "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                         "usage": events[-1]["usage"], "timings": events[-1]["timings"]}}

    def going_on(self, body: dict):
        prompt, _, written = body["prompt"].rpartition("<|assistant|>\n")
        text = prompt.rpartition("|>")[2]
        self.starts.append((text, written))
        script = self.scripts.get(text, f"echo {text}")
        done = tokens_of(script)[:len(tokens_of(written))]
        count, evaluated = 0, len(tokens_of(body["prompt"]))
        numbers = {"tokens_evaluated": evaluated}
        if "".join(done).rstrip() != written.rstrip():
            yield data_line({"content": LOST, "stop": True, "stop_type": "eos", "tokens_predicted": 1, **numbers})
            return
        for token in self.tokens_from(text, len(done), body.get("n_predict", -1)):
            if token is None:
                yield ": still here"
                continue
            if token in ("stop", "length"):
                timings = {"prompt_n": 1, "cache_n": evaluated - 1, "prompt_ms": 1.0, "predicted_n": count, "predicted_ms": count * 1.0}
                yield data_line({"content": "", "stop": True, "stop_type": "limit" if token == "length" else "eos",
                                 "tokens_predicted": count, "timings": timings, **numbers})
                return
            count += 1
            yield data_line({"content": token, "stop": False, "tokens_predicted": count, **numbers})

    def text(self, body: dict) -> dict:
        return {"live_sse": self.going_on(body)}

    @property
    def replies(self) -> dict:
        return {"/v1/chat/completions": self.chat, "/apply-template": self.render, "/props": self.props, "/completion": self.text}
