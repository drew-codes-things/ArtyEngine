import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arty_engine.guesstest import ACCEPTABLE_LOSS, WORTHWHILE_GAIN, worth_of
from arty_engine.guessahead import RESTS_WHILE_THINKING, needs_draft_model
from arty_engine.tuning import SPEC_TYPE, Speeds
from arty_engine.tuning import WORTHWHILE_GAIN as FASTER_SHARE
from throughput import is_amount

CONTEXT, GUESS, PAIR, EXPERTS, PROMPT, SIZES = "context", "guess", "pair", "experts", "prompt", "sizes"
TUNE = "tune"
KINDS = (CONTEXT, GUESS, PAIR, EXPERTS, PROMPT, SIZES)
DONE, FAILED, SKIPPED, STOPPED = "done", "failed", "skipped", "stopped"
REPLY_ROOM_TOKENS = 2048
CONTEXT_STEP = 256
MARGINS = (f"Margins: guessing ahead needs +{WORTHWHILE_GAIN:.0%} in one kind of text in both measurements, no loss over "
           f"{ACCEPTABLE_LOSS:.0%} in another and the same answers; tuning, the expert cache and the saved prompt need "
           f"{1 - FASTER_SHARE:.0%} less time; a context has to be longer than the one in use now.")


ALIKE_FOR_ALL_MODELS = ("context", "engine settings", "runtime build", "input files")


class BrokenAnswer(ValueError):
    pass


def verdict(passes: bool | None, why: str, setting: dict | None = None, note: str = "") -> dict:
    return {"passes": passes, "why": why, "setting": setting if passes else None, "note": note if passes else ""}


def for_model(record: dict, settings: dict) -> dict:
    return {"model_settings": {record["model"]: settings}}


def longest_context(record: dict, records: dict) -> dict:
    answer = record["answer"]
    useful, rows = answer["longest_useful_prompt"], answer["lengths"]
    if not rows:
        raise BrokenAnswer(useful["reason"])
    if answer["error"]:
        raise BrokenAnswer(answer["error"])
    if useful["tokens"] is None:
        return verdict(False, useful["reason"])
    row = next(row for row in reversed(rows) if useful["tokens"] in (row["prompt_tokens"], row["length"]))
    largest = max([useful["tokens"], *filter(is_amount, row["prompt_tokens_by_setting"].values())])
    needed = min(-(-(largest + REPLY_ROOM_TOKENS) // CONTEXT_STEP) * CONTEXT_STEP, answer["num_ctx"])
    now = record["about"]["context_now"]
    return verdict(needed > now, f"useful up to {useful['tokens']} tokens, which takes a context of {needed}; it is {now} now",
                   for_model(record, {"ctx": needed}))


def guessing(record: dict, records: dict) -> dict:
    answer = record["answer"]
    if answer["interrupted"]:
        raise BrokenAnswer(answer["interrupted"])
    by_type = answer["types"]
    why = "; ".join(f"{name}: {found['why']}" for name, found in by_type.items())
    best = max(by_type, key=lambda name: worth_of(by_type[name]))
    draft = {"draft": record["about"]["draft"]} if needs_draft_model(best) else {}
    note = ("it should rest in chats that think, which only a guess-test on the live service switches on"
            if by_type[best].get(RESTS_WHILE_THINKING) else "")
    return verdict(by_type[best]["helps"], why, {"speculative": {record["model"]: {**draft, SPEC_TYPE: best}}}, note)


def speeds_of(answer: dict) -> Speeds:
    prompt, reply = answer["prompt_tokens_per_second"], answer["generate_tokens_per_second"]
    if not all(is_amount(speed) and speed > 0 for speed in (prompt, reply)):
        raise BrokenAnswer("the server did not say how fast it was")
    return Speeds(prompt, reply)


def name_apart(step: str, record: dict) -> str:
    return f"{step} @ {record['session']}"


def compared_step(record: dict, records: dict) -> tuple[dict | None, str]:
    name = record["about"]["compared_with"]
    found = [records[known] for known in (name, name_apart(name, record)) if known in records]
    same = next((other for other in found if other["status"] == DONE and other["session"] == record["session"]), None)
    if same is None:
        return None, "the step without the cache is not done in this session"
    unlike = [name for name, value in record["conditions"].items() if same["conditions"].get(name) != value]
    return (None, f"the step without the cache had another {', another '.join(unlike)}") if unlike else (same, "")


def expert_cache(record: dict, records: dict) -> dict:
    speeds = speeds_of(record["answer"])
    seconds = f"{speeds.request_seconds:.2f} s for a prompt of 1000 tokens with a reply of 250"
    if not record["about"]["settings"]:
        return verdict(None, f"{seconds}, what the sizes are compared with")
    off, problem = compared_step(record, records)
    if off is None:
        return verdict(None, f"{seconds}; nothing to compare with, {problem}")
    before = speeds_of(off["answer"])
    return verdict(speeds.is_clearly_faster_than(before), f"{seconds}, {before.request_seconds:.2f} s without the cache",
                   for_model(record, record["about"]["settings"]))


def tuning_result(record: dict, records: dict) -> dict:
    answer = record["answer"]
    if answer["interrupted"] or not answer["recorded"]:
        raise BrokenAnswer(answer["why"])
    return verdict(bool(answer["winner"]), answer["why"], for_model(record, answer["winner"]))


def saved_prompt(record: dict, records: dict) -> dict:
    answer = record["answer"]
    words = answer["first_word_seconds"]
    if answer["problem"]:
        raise BrokenAnswer(f"nothing to compare: {answer['problem']}")
    if not all(is_amount(seconds) for seconds in (words["read"], words["disk"], answer["restore_seconds"])):
        raise BrokenAnswer("a first word or the restore was not timed")
    from_disk = answer["restore_seconds"] + words["disk"]
    return verdict(from_disk < words["read"] * FASTER_SHARE,
                   f"first word after {words['read']} s when read, {words['memory']} s from memory, {from_disk:.3f} s from disk "
                   f"(restore {answer['restore_seconds']} s, reading {answer['read_seconds']} s)", for_model(record, {"prompt_on_disk": True}))


def size_of_model(record: dict, records: dict) -> dict:
    answer = record["answer"]
    speeds_of(answer["speed"])
    if errors := [error for part in ("chat", "code") for error in answer[part].get("errors", [])]:
        raise BrokenAnswer(f"{len(errors)} request(s) failed, the first with {errors[0]}")
    return verdict(None, "compare the models in the table of the sizes")


JUDGES = {CONTEXT: longest_context, GUESS: guessing, PAIR: guessing, EXPERTS: expert_cache, TUNE: tuning_result, PROMPT: saved_prompt,
          SIZES: size_of_model}


def judged(record: dict, records: dict) -> dict:
    try:
        return JUDGES[record["kind"]](record, records)
    except BrokenAnswer:
        raise
    except (LookupError, TypeError, ValueError, AttributeError, StopIteration, ZeroDivisionError) as error:
        raise BrokenAnswer(f"the answer is not what the step gives ({type(error).__name__}: {error})") from error


def with_verdicts(records: dict) -> dict:
    return {step: {**record, "verdict": judged(record, records)} if record["status"] == DONE else record
            for step, record in records.items()}


def cell(value) -> str:
    return " ".join(str(value).replace("|", "/").split())


def row_of(cells: list) -> str:
    return f"| {' | '.join(map(cell, cells))} |"


def step_row(step: str, record: dict) -> str:
    found = record.get("verdict") or {}
    passes = {True: "yes", False: "no"}.get(found.get("passes"), "-")
    setting = json.dumps(found["setting"]) if found.get("setting") else "-"
    note = f"; {found['note']}" if found.get("note") else ""
    return row_of([step, record["status"], f"{record.get('seconds', 0):.0f} s", passes, setting, f"{found.get('why') or record['why']}{note}"])


def quality(part: dict | None) -> str:
    if not part:
        return "-"
    if "skipped" in part:
        return f"not run: {part['skipped']}"
    if "passed" in part:
        return f"{part['passed']} of {part['cases']}"
    return ", ".join(f"{name} {value}" for name, value in part["summary"].items() if not isinstance(value, (dict, list)))


def size_row(record: dict) -> str:
    speed = record["answer"]["speed"]
    return row_of([record["model"], record["about"]["size_mb"], quality(record["answer"].get("chat")), quality(record["answer"].get("code")),
                   speed["prompt_tokens_per_second"], speed["generate_tokens_per_second"], speed["first_token_long_cold_seconds"],
                   speed["vram_mb"]])


def like_ones(sizes: list[dict]) -> list[list[dict]]:
    groups: dict[str, list] = {}
    for record in sizes:
        shared = {name: record["conditions"].get(name) for name in ALIKE_FOR_ALL_MODELS}
        groups.setdefault(json.dumps(shared, sort_keys=True, default=str), []).append(record)
    return list(groups.values())


def session_part(session: str, records: dict) -> list[str]:
    lines = ["", f"## Session {session}", "", "| Step | Status | Took | Passes the margin | Setting that would follow | Why |",
             "|---|---|---|---|---|---|", *(step_row(step, record) for step, record in records.items())]
    for alike in like_ones([record for record in records.values() if record["kind"] == SIZES and record["status"] == DONE]):
        lines += ["", f"## What each size can do, at a context of {alike[0]['conditions'].get('context')} (session {session})", "",
                  "| Model | File (MiB) | Chat | Code | Reading (tok/s) | Writing (tok/s) | First word (s) | Card (MiB) |",
                  "|---|---|---|---|---|---|---|---|", *map(size_row, alike)]
    return lines


def table(records: dict) -> str:
    lines = ["# Measuring session", "", MARGINS, "", "Nothing here was changed on the live service. The settings are what would follow.",
             "Only rows of one table are compared: the same session, settings, context, runtime build and, for one model, model file."]
    for session in sorted({record["session"] for record in records.values()}, reverse=True):
        lines += session_part(session, {step: record for step, record in records.items() if record["session"] == session})
    return "\n".join(lines) + "\n"
