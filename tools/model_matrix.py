import argparse
import base64
import json
import math
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arty_engine.capabilities import capability_record, is_speech_model
from arty_engine.config import load_config
from arty_engine.gguf import GgufError
from arty_engine.scrub import scrub
from arty_engine.store import ModelNotFound, ModelStore, TemplateDonors

TIMEOUT_SECONDS = 900
REFUSED = 400
PASSED, FAILED, NOT_CHECKED = "passed", "failed", "not checked"
SHORT_ANSWER, THINKING_ANSWER = 512, 2048
LONGEST_REASON = 300
LONGEST_FACT = 40
LEFT_OPEN = "the model's files do not settle it, or the engine goes without them because capability_records is off"
THINK_TAGS = ("<think", "</think")
PICTURE_SIDE = 64
RED_PIXEL = b"\xff\x00\x00"
COLOUR = "red"
CALCULATE = {"type": "function", "function": {"name": "calculate", "description": "Work out arithmetic exactly.",
             "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}}
RELEVANT, UNRELATED = "Paris is the capital city of France.", "Bananas are rich in potassium."


class CheckFailed(Exception):
    pass


class EngineAnswerError(CheckFailed):
    def __init__(self, status: int, message: str):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


def png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def red_picture() -> str:
    header = struct.pack(">IIBBBBB", PICTURE_SIDE, PICTURE_SIDE, 8, 2, 0, 0, 0)
    rows = (b"\x00" + RED_PIXEL * PICTURE_SIDE) * PICTURE_SIDE
    data = b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", header) + png_chunk(b"IDAT", zlib.compress(rows)) + png_chunk(b"IEND", b"")
    return base64.b64encode(data).decode()


def error_text(error: urllib.error.HTTPError) -> str:
    raw = error.read()
    try:
        detail = json.loads(raw)["error"]
    except (ValueError, KeyError, TypeError):
        return raw.decode(errors="replace")
    return str(detail.get("message") if isinstance(detail, dict) else detail)


class EngineClient:
    def __init__(self, base: str, model: str, timeout: float):
        self.base = base
        self.model = model
        self.timeout = timeout

    def post(self, path: str, body: dict) -> dict:
        request = urllib.request.Request(f"{self.base}{path}", data=json.dumps({"model": self.model, **body}).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                reply = json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise EngineAnswerError(error.code, error_text(error)) from error
        except (OSError, ValueError) as error:
            raise CheckFailed(f"no usable answer: {error}") from error
        if not isinstance(reply, dict):
            raise CheckFailed("the answer is not a JSON object")
        return reply

    def chat(self, content: str, most_tokens: int = SHORT_ANSWER, images: list | None = None, **more) -> dict:
        message = {"role": "user", "content": content, **({"images": images} if images else {})}
        reply = self.post("/api/chat", {"stream": False, "messages": [message],
                                        "options": {"temperature": 0, "num_predict": most_tokens}, **more})
        return reply.get("message") or {}


def require(condition, reason: str) -> None:
    if not condition:
        raise CheckFailed(reason)


def check_text(client: EngineClient) -> None:
    message = client.chat("Say hello in three words.", THINKING_ANSWER)
    require((message.get("content") or "").strip(), "the answer is empty")


def check_tools(client: EngineClient) -> None:
    message = client.chat("Use the calculate tool to work out 12*15.", THINKING_ANSWER, tools=[CALCULATE])
    calls = [call.get("function") or {} for call in message.get("tool_calls") or []]
    require(calls, "it wrote no tool call")
    require(calls[0].get("name") == "calculate", f"it called {calls[0].get('name')!r}, which it was not offered")
    arguments = calls[0].get("arguments")
    require(isinstance(arguments, dict) and arguments.get("expression"), "the tool call has no expression in its arguments")


def check_thinking(client: EngineClient) -> None:
    thinking = client.chat("What is 17 plus 25?", THINKING_ANSWER, think=True)
    require((thinking.get("thinking") or "").strip(), "it was asked to think and sent no thinking")
    require(not any(tag in (thinking.get("content") or "") for tag in THINK_TAGS), "its thinking leaked into the answer")


def check_vision(client: EngineClient) -> None:
    message = client.chat("Which colour fills this picture? Answer with one word.", THINKING_ANSWER, images=[red_picture()])
    require(COLOUR in (message.get("content") or "").lower(), f"it did not see that the picture is {COLOUR}")


def is_vector(value) -> bool:
    return (isinstance(value, list) and bool(value) and all(isinstance(item, (int, float)) and math.isfinite(item) for item in value)
            and any(value))


def check_embedding(client: EngineClient) -> None:
    vectors = client.post("/api/embed", {"input": [RELEVANT, UNRELATED]}).get("embeddings") or []
    require(len(vectors) == 2, f"it answered {len(vectors)} vectors for 2 texts")
    require(all(is_vector(vector) for vector in vectors), "a vector is empty, all zero or not made of numbers")
    require(len(vectors[0]) == len(vectors[1]), "its vectors differ in length")
    require(vectors[0] != vectors[1], "two different texts got the same vector")


def check_reranker(client: EngineClient) -> None:
    reply = client.post("/v1/rerank", {"query": "What is the capital of France?", "documents": [UNRELATED, RELEVANT]})
    scores = {result.get("index"): result.get("relevance_score") for result in reply.get("results") or [] if isinstance(result, dict)}
    require(all(isinstance(scores.get(index), (int, float)) for index in (0, 1)), "it did not score both texts")
    require(scores[1] > scores[0], "it ranked an unrelated text above the answer")


def check_refused(send) -> None:
    try:
        send()
    except EngineAnswerError as error:
        require(error.status == REFUSED, f"refused with the wrong error: {error}")
        return
    raise CheckFailed("the engine passed on a request the model cannot serve")


def check_tools_refused(client: EngineClient) -> None:
    check_refused(lambda: client.chat("What is 12*15?", tools=[CALCULATE]))


def check_pictures_refused(client: EngineClient) -> None:
    check_refused(lambda: client.chat("Which colour is this?", images=[red_picture()]))


def check_chat_refused(client: EngineClient) -> None:
    check_refused(lambda: client.chat("hello"))


def ability_check(able: bool, passed_on: bool, when_able: tuple, when_refused: tuple) -> tuple:
    if able != passed_on:
        return when_able[0], None
    return when_able if able else when_refused


def checks_for(model, record, passed_on: list[str]) -> list[tuple]:
    if record.embedding:
        return [("embedding", check_embedding), ("chat refused", check_chat_refused)]
    if record.reranker:
        return [("reranker", check_reranker), ("chat refused", check_chat_refused)]
    if is_speech_model(model):
        return []
    return [("text", check_text),
            ability_check(record.tools, "tools" in passed_on, ("tools", check_tools), ("tools refused", check_tools_refused)),
            ability_check(record.vision, "vision" in passed_on, ("vision", check_vision), ("pictures refused", check_pictures_refused)),
            *([("thinking", check_thinking if "thinking" in passed_on else None)] if record.thinking else [])]


def result(check: str, outcome: str, why: str = "", seconds: float = 0.0) -> dict:
    return {"check": check, "result": outcome, "why": scrub(why)[:LONGEST_REASON], "seconds": round(seconds, 3)}


def run_check(name: str, check, client: EngineClient) -> dict:
    if check is None:
        return result(name, NOT_CHECKED, LEFT_OPEN)
    started = time.monotonic()
    try:
        check(client)
    except CheckFailed as error:
        return result(name, FAILED, str(error), time.monotonic() - started)
    except (AttributeError, TypeError, ValueError, KeyError) as error:
        return result(name, FAILED, f"the answer has the wrong shape: {error}", time.monotonic() - started)
    return result(name, PASSED, seconds=time.monotonic() - started)


def outcome_of(results: list[dict]) -> str:
    if any(entry["result"] == FAILED for entry in results):
        return FAILED
    return PASSED if any(entry["result"] == PASSED for entry in results) else NOT_CHECKED


def matrix_entry(store: ModelStore, name: str, base: str, timeout: float, donors: TemplateDonors, records_on: bool) -> dict:
    try:
        model = store.get(name)
        record = capability_record(store, model, donors)
    except (ModelNotFound, GgufError, OSError, ValueError, RecursionError) as error:
        return {"model": name, "outcome": FAILED, "checks": [result("read", FAILED, f"its files can't be read: {error}")]}
    if model.runnable:
        client = EngineClient(base, name, timeout)
        passed_on = record.chat_capabilities(model.capabilities) if records_on else model.capabilities
        results = [run_check(check_name, check, client) for check_name, check in checks_for(model, record, passed_on)]
    else:
        results = [result("runnable", FAILED, model.unrunnable_reason)]
    if record.speech:
        results.append(result("speech", NOT_CHECKED, "the engine has no speech route to check it with"))
    return {"model": name, "digest": model.digest, "parameter_size": model.details["parameter_size"],
            "capability_record": record.describe(), "outcome": outcome_of(results), "checks": results}


def printable(value, most: int) -> str:
    return "".join(letter if letter.isprintable() else ascii(letter)[1:-1] for letter in str(value)[:most])[:most]


def summary_line(entry: dict) -> str:
    record = entry.get("capability_record") or {}
    abilities = [name for name in ("vision", "tools", "thinking", "embedding", "reranker", "speech") if record.get(name)]
    facts = [printable(fact, LONGEST_FACT)
             for fact in (record.get("type"), entry.get("parameter_size"), record.get("quantization")) if fact]
    problems = [f"{found['check']} {found['result']}: {printable(found['why'], LONGEST_REASON)}"
                for found in entry["checks"] if found["result"] != PASSED]
    name = printable(entry["model"], LONGEST_REASON)
    return f"{entry['outcome'].upper():<12} {name} [{', '.join([*facts, *abilities])}] {'; '.join(problems)}".rstrip()


def run_matrix(store: ModelStore, names: list[str], base: str, timeout: float = TIMEOUT_SECONDS, show=print,
               records_on: bool = False) -> list[dict]:
    donors = TemplateDonors(store)
    entries = []
    for name in names:
        entries.append(matrix_entry(store, name, base, timeout, donors, records_on))
        show(summary_line(entries[-1]))
    return entries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a short check of everything each installed model can do, against a running "
                                                 "engine, and mark the models that fail (exit 1 when any does)")
    parser.add_argument("output", help="the JSON file the results are written to")
    parser.add_argument("--config", default=None, help="the engine's settings file, which says where the models are")
    parser.add_argument("--engine-url", default="", help="the running engine (default: the listen address in the settings)")
    parser.add_argument("--only", default="", help="models to check, separated by commas (default: all)")
    parser.add_argument("--timeout", type=float, default=TIMEOUT_SECONDS, help="seconds to wait for one answer")
    arguments = parser.parse_args(argv)
    config = load_config(arguments.config)
    store = ModelStore(config.roots)
    names = [name for name in arguments.only.split(",") if name] or store.names()
    if not names:
        print("no installed models, so nothing was checked", file=sys.stderr)
        return 1
    entries = run_matrix(store, names, (arguments.engine_url or f"http://{config.listen}").rstrip("/"), arguments.timeout,
                         records_on=config.capability_records)
    Path(arguments.output).write_text(json.dumps({"models": entries}, indent=1))
    counts = {outcome: sum(entry["outcome"] == outcome for entry in entries) for outcome in (PASSED, FAILED, NOT_CHECKED)}
    print(", ".join(f"{count} {outcome}" for outcome, count in counts.items()))
    return 1 if counts[FAILED] else 0


if __name__ == "__main__":
    sys.exit(main())
