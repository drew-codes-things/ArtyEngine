import json
import math
import statistics
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arty_engine.guesstest import ACCEPTABLE_LOSS, THINKING, WORTHWHILE_GAIN, worth_of
from arty_engine.guessahead import RESTS_WHILE_THINKING, needs_draft_model
from arty_engine.tuning import REFERENCE_PROMPT_TOKENS, REFERENCE_REPLY_TOKENS, SPEC_TYPE, Speeds
from arty_engine.tuning import WORTHWHILE_GAIN as FASTER_SHARE
from throughput import UNAVAILABLE, is_amount

CONTEXT, GUESS, PAIR, EXPERTS, PROMPT, SIZES = "context", "guess", "pair", "experts", "prompt", "sizes"
TUNE = "tune"
KINDS = (CONTEXT, GUESS, PAIR, EXPERTS, PROMPT, SIZES)
DONE, FAILED, SKIPPED, STOPPED, MEASURING = "done", "failed", "skipped", "stopped", "measuring"
REPLY_ROOM_TOKENS = 2048
CONTEXT_STEP = 256
FEWEST_GUESSED_TOKENS = math.ceil(1 / ACCEPTABLE_LOSS)
MARGINS = (f"Margins: every value is the middle one of the runs, with the lowest and the highest behind it. Something is only called faster "
           f"when it gains over {1 - FASTER_SHARE:.0%} and more than the spread of the runs. Guessing ahead also needs +{WORTHWHILE_GAIN:.0%} in one "
           f"kind of text in both measurements of every run, no loss over {ACCEPTABLE_LOSS:.0%} in another and the same answers; a tuning has to "
           "choose the same settings in every run; a context has to be longer than the one in use now.")
ALIKE_FOR_ALL_MODELS = ("context", "engine settings", "runtime build", "input files")


class BrokenAnswer(ValueError):
    pass


def verdict(passes: bool | None, why: str, setting: dict | None = None, note: str = "") -> dict:
    return {"passes": passes, "why": why, "setting": setting if passes else None, "note": note if passes else ""}


def need_tokens(found, fewest: int, what: str) -> None:
    if not is_amount(found):
        raise BrokenAnswer(f"the server did not say how many tokens {what} had")
    if found < fewest:
        raise BrokenAnswer(f"{what} had {found} tokens and the comparison needs {fewest}")


def for_model(record: dict, settings: dict) -> dict:
    return {"model_settings": {record["model"]: settings}}


@dataclass(frozen=True)
class Spread:
    values: tuple

    @property
    def middle(self) -> float:
        return statistics.median(self.values)

    @property
    def width(self) -> float:
        return max(self.values) - min(self.values)

    def range_as(self, form: Callable) -> str:
        return f"{form(min(self.values))} to {form(max(self.values))}"

    def described(self, form: Callable) -> str:
        return f"{form(self.middle)} ({self.range_as(form)} in {len(self.values)} runs)"


def in_seconds(value: float) -> str:
    return f"{value:.4g} s"


def in_numbers(value: float) -> str:
    return f"{value:.5g}"


def answers_of(record: dict) -> list[dict]:
    return [run["answer"] for run in record["runs"]]


def is_clearly_faster(new: Spread, old: Spread) -> bool:
    return new.middle < old.middle * FASTER_SHARE and old.middle - new.middle > max(new.width, old.width)


def useful_tokens(answer: dict) -> int:
    useful = answer["longest_useful_prompt"]
    if not answer["lengths"]:
        raise BrokenAnswer(useful["reason"])
    if answer["error"]:
        raise BrokenAnswer(answer["error"])
    return useful["tokens"] or 0


def longest_context(record: dict, records: dict) -> dict:
    answers = sorted(answers_of(record), key=useful_tokens)
    found, answer = Spread(tuple(map(useful_tokens, answers))), answers[len(answers) // 2]
    useful = answer["longest_useful_prompt"]
    if useful["tokens"] is None:
        return verdict(False, useful["reason"])
    row = next(row for row in reversed(answer["lengths"]) if useful["tokens"] in (row["prompt_tokens"], row["length"]))
    largest = max([useful["tokens"], *filter(is_amount, row["prompt_tokens_by_setting"].values())])
    needed = min(-(-(largest + REPLY_ROOM_TOKENS) // CONTEXT_STEP) * CONTEXT_STEP, answer["num_ctx"])
    now = record["about"]["context_now"]
    return verdict(needed > now, f"useful up to {useful['tokens']} tokens ({found.range_as(str)} tokens in {len(answers)} runs), "
                                 f"which takes a context of {needed}; it is {now} now", for_model(record, {"ctx": needed}))


def gains_of(found: list[dict]) -> dict[str, Spread]:
    if not all(one.get("kinds") for one in found):
        return {}
    rests = any(one.get(RESTS_WHILE_THINKING) for one in found)
    shared = [kind for kind in found[0]["kinds"] if all(kind in one["kinds"] for one in found) and not (rests and kind == THINKING)]
    return {kind: Spread(tuple(one["kinds"][kind]["gain"] for one in found)) for kind in shared}


def guessing(record: dict, records: dict) -> dict:
    answers = answers_of(record)
    for answer in answers:
        if answer["interrupted"]:
            raise BrokenAnswer(answer["interrupted"])
    by_type = {name: [answer["types"][name] for answer in answers] for name in answers[0]["types"]}
    for name, one in ((name, one) for name, found in by_type.items() for one in found if one.get("kinds") and not one["differs"]):
        for kind in one["kinds"]:
            need_tokens(one["fewest_tokens"][kind], FEWEST_GUESSED_TOKENS, f"the shortest {kind} with {name}")
    middle, passing, reasons = {}, {}, []
    for name, found in by_type.items():
        gains = gains_of(found)
        middle[name] = sorted(found, key=worth_of)[len(found) // 2]
        best = max(gains.values(), key=lambda gain: gain.middle, default=None)
        times = sum(one["helps"] for one in found)
        passing[name] = times == len(found) and any(gain.middle > max(1 - FASTER_SHARE, gain.width) for gain in gains.values())
        spread = f", at best {best.described('{:+.0%}'.format)}" if best else ""
        reasons.append(f"{name}: helped in {times} of {len(found)} runs{spread}; {middle[name]['why']}")
    if limit := answers[0].get("note"):
        reasons.append(limit)
    best = max(by_type, key=lambda name: (passing[name], worth_of(middle[name])))
    draft = {"draft": record["about"]["draft"]} if needs_draft_model(best) else {}
    note = ("it should rest in chats that think, which only a guess-test on the live service switches on"
            if middle[best].get(RESTS_WHILE_THINKING) else "")
    return verdict(passing[best], "; ".join(reasons), {"speculative": {record["model"]: {**draft, SPEC_TYPE: best}}}, note)


def speeds_of(answer: dict) -> Speeds:
    prompt, reply = answer["prompt_tokens_per_second"], answer["generate_tokens_per_second"]
    if not all(is_amount(speed) and speed > 0 for speed in (prompt, reply)):
        raise BrokenAnswer("the server did not say how fast it was")
    need_tokens(answer["prompt_tokens_read"], REFERENCE_PROMPT_TOKENS, "the prompt that was read")
    need_tokens(answer["story_tokens"], REFERENCE_REPLY_TOKENS, "the shortest story")
    return Speeds(prompt, reply)


def request_seconds(record: dict) -> Spread:
    return Spread(tuple(speeds_of(answer).request_seconds for answer in answers_of(record)))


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
    seconds = request_seconds(record)
    said = f"for a prompt of 1000 tokens with a reply of 250: {seconds.described(in_seconds)}"
    if not record["about"]["settings"]:
        return verdict(None, f"{said}, what the sizes are compared with")
    off, problem = compared_step(record, records)
    if off is None:
        return verdict(None, f"{said}; nothing to compare with, {problem}")
    before = request_seconds(off)
    return verdict(is_clearly_faster(seconds, before), f"{said}, without the cache {before.described(in_seconds)}",
                   for_model(record, record["about"]["settings"]))


def tuning_result(record: dict, records: dict) -> dict:
    answers = answers_of(record)
    for answer in answers:
        if answer["interrupted"] or not answer["recorded"]:
            raise BrokenAnswer(answer["why"])
    winners = [answer["winner"] for answer in answers]
    if any(winner != winners[0] for winner in winners):
        return verdict(False, f"the runs chose different settings: {', '.join(map(json.dumps, winners))}")
    if not winners[0]:
        return verdict(False, answers[0]["why"])
    tries = [answer["tries"] for answer in answers]
    before = Spread(tuple(tried[0]["request_seconds"] for tried in tries))
    after = Spread(tuple(next(one["request_seconds"] for one in reversed(tried) if one["settings"] == winners[0] and "request_seconds" in one)
                         for tried in tries))
    return verdict(is_clearly_faster(after, before), f"{after.described(in_seconds)} with these settings, {before.described(in_seconds)} now",
                   for_model(record, winners[0]))


def saved_prompt(record: dict, records: dict) -> dict:
    answers = answers_of(record)
    for answer in answers:
        if answer["problem"]:
            raise BrokenAnswer(f"nothing to compare: {answer['problem']}")
        if not all(is_amount(seconds) for seconds in (*answer["first_word_seconds"].values(), answer["restore_seconds"])):
            raise BrokenAnswer("a first word or the restore was not timed")
        need_tokens(answer["tokens"], REFERENCE_PROMPT_TOKENS, "the saved prompt")
        for name in answer["first_word_seconds"]:
            need_tokens(answer["prompt_tokens"][name], answer["tokens"], f"the {name} prompt")
    read, memory = (Spread(tuple(answer["first_word_seconds"][name] for answer in answers)) for name in ("read", "memory"))
    disk = Spread(tuple(answer["restore_seconds"] + answer["first_word_seconds"]["disk"] for answer in answers))
    restore, reading = (Spread(tuple(answer[name] for answer in answers)).middle for name in ("restore_seconds", "read_seconds"))
    return verdict(is_clearly_faster(disk, read),
                   f"first word after {read.described(in_seconds)} when read, {memory.described(in_seconds)} from memory, "
                   f"{disk.described(in_seconds)} from disk (restore {restore} s, reading {reading} s)", for_model(record, {"prompt_on_disk": True}))


def size_of_model(record: dict, records: dict) -> dict:
    for answer in answers_of(record):
        speeds_of(answer["speed"])
        if not is_amount(answer["speed"]["first_token_long_cold_seconds"]):
            raise BrokenAnswer("the first word was not timed")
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


def temperatures(runs: list[dict]) -> str:
    return ", ".join(f"{run['temperature_c']['start']} to {run['temperature_c']['end']}" for run in runs) or "-"


def step_row(step: str, record: dict) -> str:
    found, runs = record.get("verdict") or {}, record.get("runs", [])
    passes = {True: "yes", False: "no"}.get(found.get("passes"), "-")
    setting = json.dumps(found["setting"]) if found.get("setting") else "-"
    note = f"; {found['note']}" if found.get("note") else ""
    return row_of([step, record["status"], f"{sum(run['seconds'] for run in runs):.0f} s", len(runs), temperatures(runs), passes, setting,
                   f"{found.get('why') or record['why']}{note}"])


def middle_and_range(values: list) -> str:
    if not all(map(is_amount, values)):
        return UNAVAILABLE
    found = Spread(tuple(values))
    return f"{in_numbers(found.middle)} ({found.range_as(in_numbers)})"


def quality(parts: list[dict | None]) -> str:
    if not all(parts):
        return "-"
    if skipped := next((part["skipped"] for part in parts if "skipped" in part), ""):
        return f"not run: {skipped}"
    if "passed" in parts[0]:
        return f"{middle_and_range([part['passed'] for part in parts])} of {parts[0]['cases']}"
    return ", ".join(f"{name} {middle_and_range([part['summary'].get(name) for part in parts])}"
                     for name, value in parts[0]["summary"].items() if is_amount(value))


def size_row(record: dict) -> str:
    answers = answers_of(record)
    speeds = [answer["speed"] for answer in answers]
    return row_of([record["model"], record["about"]["size_mb"], *(quality([answer.get(part) for answer in answers]) for part in ("chat", "code")),
                   *(middle_and_range([speed[name] for speed in speeds]) for name in (
                       "prompt_tokens_per_second", "generate_tokens_per_second", "first_token_long_cold_seconds", "vram_mb"))])


def like_ones(sizes: list[dict]) -> list[list[dict]]:
    groups: dict[str, list] = {}
    for record in sizes:
        shared = {name: record["conditions"].get(name) for name in ALIKE_FOR_ALL_MODELS}
        groups.setdefault(json.dumps(shared, sort_keys=True, default=str), []).append(record)
    return list(groups.values())


def session_part(session: str, records: dict) -> list[str]:
    lines = ["", f"## Session {session}", "", "| Step | Status | Took | Runs | Card at start and end (C) | Passes the margin | Setting that would follow | Why |",
             "|---|---|---|---|---|---|---|---|", *(step_row(step, record) for step, record in records.items())]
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
