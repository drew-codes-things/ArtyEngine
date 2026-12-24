import json
import os
import signal
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

FOLDER = "STAND_IN_CARD"
CARD, RUNTIME, RUNNING, LAUNCHES = "card.json", "runtime.json", "running", "launches.jsonl"
MODEL_MB = 5000
HELP = """--spec-type none,draft-simple,ngram-simple,ngram-mod
--moe-cache-mib N                       card memory for often used experts
"""
WRITING, WRITING_WITH_GUESSES = 20.0, 30.0


def folder() -> Path:
    return Path(os.environ[FOLDER])


def is_running(pid: str) -> bool:
    try:
        return bool(Path(f"/proc/{pid}/cmdline").read_bytes())
    except OSError:
        return False


def card_now() -> dict:
    card = json.loads((folder() / CARD).read_text())
    users = {path.name: int(path.read_text()) for path in (folder() / RUNNING).iterdir() if is_running(path.name)}
    return {**card, "users": users, "used": card["used"] + sum(users.values())}


def smi(arguments: list[str]) -> None:
    card, question = card_now(), arguments[0]
    if question.startswith("--query-compute-apps"):
        print("\n".join(f"{pid}, {used}" for pid, used in card["users"].items()))
        return
    known = {"memory.total": card["total"], "memory.used": card["used"], "temperature.gpu": card["temperature"], "name": "Stand-in Card",
             "uuid": "GPU-1", "compute_cap": "8.6", "utilization.gpu": 0, "power.draw": 50, "driver_version": "1"}
    print(", ".join(str(known[name]) for name in question.partition("=")[2].split(",")))


def timings(prompt: str, arguments: list[str], written: int) -> dict:
    guesses, tokens = "--spec-type" in arguments, len(prompt) // 4
    writing = WRITING_WITH_GUESSES if guesses or "--moe-cache-mib" in arguments else WRITING
    return {"cache_n": 0, "prompt_n": tokens, "prompt_ms": float(tokens), "predicted_n": written, "predicted_ms": written * 1000 / writing,
            "predicted_per_second": writing, **({"draft_n": 10, "draft_n_accepted": 8} if guesses else {})}


def replies(arguments: list[str]) -> dict:
    from forgetful_server import found_answer

    def chat(body: dict) -> dict:
        behaviour = json.loads((folder() / RUNTIME).read_text())
        time.sleep(behaviour.get("waits", 0))
        if behaviour.get("refuses"):
            return {"status": 500, "error": "out of memory"}
        if behaviour.get("broken"):
            return {"json": {"nothing": "useful"}}
        prompt = "\n".join(message["content"] for message in body["messages"])
        text, _, question = prompt.rpartition("\n")
        is_question = "crates" in question or "night guard" in question
        content, measured = found_answer(text, question) if is_question else "fine", timings(prompt + json.dumps(body.get("tools", "")), arguments, body["max_tokens"])
        if body.get("stream"):
            events = [{"choices": [{"delta": {"content": content}}]}, {"choices": [{"delta": {}, "finish_reason": "stop"}], "timings": measured}]
            return {"sse": [f"data: {json.dumps(event)}" for event in events] + ["data: [DONE]"]}
        return {"json": {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}], "timings": measured}}
    if json.loads((folder() / RUNTIME).read_text()).get("keeps_slots"):
        from fake_slots import SlotRuntime
        slots = SlotRuntime(folder())
        slots.folder = Path(arguments[arguments.index("--slot-save-path") + 1])
        return slots.launcher.replies
    return {"/v1/chat/completions": chat, "/completion": lambda body: {"json": {"content": "", "timings": timings(body["prompt"], arguments, body["n_predict"])}}}


def serve(arguments: list[str]) -> None:
    from fake_runner import FakeRunnerServer, read_api_key
    if json.loads((folder() / RUNTIME).read_text()).get("ignores_stop"):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    with open(folder() / LAUNCHES, "a") as launches:
        launches.write(json.dumps({"pid": os.getpid(), "arguments": arguments, "others": list(card_now()["users"])}) + "\n")
    (folder() / RUNNING / str(os.getpid())).write_text(str(MODEL_MB))
    FakeRunnerServer(int(arguments[arguments.index("--port") + 1]), replies(arguments), api_key=read_api_key(arguments))
    time.sleep(600)


if __name__ == "__main__":
    if sys.argv[1] == "smi":
        smi(sys.argv[2:])
    elif sys.argv[2:] == ["--help"]:
        print(HELP)
    elif sys.argv[2:] == ["--version"]:
        print("version: 7 (stand-in)")
    else:
        serve(sys.argv[2:])
