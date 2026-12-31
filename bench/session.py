import argparse
import fcntl
import json
import os
import resource
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arty_engine.config import listen_address
from arty_engine.runner import free_port
from session_guard import START_C, Guard, Limits, card_not_released, disk_problem, kill_own_processes, own_environment, read_card
from session_plan import OWN_STORE, REPOSITORY, RUNS, Plan, Step, bench_answer, in_rounds, shortened
from session_report import (CONTEXT, DONE, EXPERTS, FAILED, GUESS, KINDS, MEASURING, PAIR, PROMPT, SKIPPED, STOPPED, TUNE, BrokenAnswer,
                            compared_step, judged, name_apart, table, with_verdicts)

LIVE_CONFIG = "/srv/ai/arty-engine/engine.json"
FIXTURES = REPOSITORY / "tests" / "fixtures"
FREE_SHARE = 0.85
POLL_SECONDS = 0.2
CHECK_SECONDS = 5
READY_SECONDS = 60
ENGINE_STOP_SECONDS = 30
MOST_REASON_CHARACTERS = 300
MOST_FAILURES = 3
MOST_COOLING_SECONDS, COOLING_POLL_SECONDS, COOLING_GUESS_SECONDS = 1800, 1, 60
LONG_SESSION_SECONDS = 8 * 3600
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
ALL_DONE, SOME_FAILED, NOT_STARTED, STOPPED_EARLY, CARD_NOT_FREE = 0, 1, 2, 3, 4
RESULTS, TABLE, LOCK, LOGS, STATE_PREFIX = "results.json", "table.md", "session.lock", "logs", "session-state-"
MADE_FOLDERS = "made-folders.json"
WRITTEN_BY_THE_SESSION = (LOCK, LOGS, *[f"{name}{ending}" for name in (RESULTS, TABLE, MADE_FOLDERS) for ending in ("", ".partial")])
LOCK_MODE = 0o644


class SessionStopped(Exception):
    pass


class StepFailed(Exception):
    pass


class NotReleased(Exception):
    pass


class StopSignal:
    def __init__(self):
        self.why = ""
        self.before = {number: signal.signal(number, self._note) for number in STOP_SIGNALS}

    def _note(self, number, frame) -> None:
        self.why = self.why or f"stopped by hand ({signal.Signals(number).name})"

    def give_back(self) -> None:
        for number, handler in self.before.items():
            signal.signal(number, handler)


def leave_no_core_dump() -> None:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def said_plainly(error: OSError) -> str:
    return f"{error.filename} cannot be written or read ({error.strerror})" if error.filename else str(error)


def last_line(path: Path) -> str:
    lines = path.read_text(errors="replace").strip().splitlines() if path.exists() else []
    return lines[-1][:MOST_REASON_CHARACTERS] if lines else "it said nothing"


def read_records(folder: Path) -> dict:
    try:
        records = json.loads((folder / RESULTS).read_text())["steps"]
        with_verdicts(records)
        return records
    except FileNotFoundError:
        return {}
    except (ValueError, LookupError, TypeError, AttributeError) as error:
        raise ValueError(f"{folder / RESULTS} cannot be read ({error}); move it away or name another --folder") from error


def write_new(path: Path, text: str) -> None:
    partial = path.with_name(f"{path.name}.partial")
    try:
        partial.unlink(missing_ok=True)
        with open(partial, "x") as file:
            file.write(text)
        partial.replace(path)
    except OSError as error:
        raise OSError(error.errno, error.strerror, str(path)) from error


def write_json(path: Path, value: dict) -> None:
    write_new(path, json.dumps(value, indent=2))


def mark_of(folder: Path) -> list[int] | None:
    try:
        found = folder.lstat()
    except FileNotFoundError:
        return None
    return [found.st_dev, found.st_ino]


class StateFolders:
    def __init__(self, folder: Path):
        self.folder = folder
        self.written_down = folder / MADE_FOLDERS

    def _marks(self) -> dict:
        try:
            marks = json.loads(self.written_down.read_text())
        except (OSError, ValueError):
            return {}
        return marks if isinstance(marks, dict) else {}

    def _was_made_here(self, name: str, mark) -> bool:
        is_inside = name.startswith(STATE_PREFIX) and Path(name).name == name
        return is_inside and mark is not None and mark_of(self.folder / name) == mark

    def make(self) -> Path:
        made = Path(tempfile.mkdtemp(prefix=STATE_PREFIX, dir=self.folder))
        try:
            write_json(self.written_down, {**self._marks(), made.name: mark_of(made)})
        except OSError:
            made.rmdir()
            raise
        return made

    def remove(self, name: str) -> None:
        marks = self._marks()
        if self._was_made_here(name, marks.get(name)):
            shutil.rmtree(self.folder / name, ignore_errors=True)
        write_json(self.written_down, {known: mark for known, mark in marks.items() if self._was_made_here(known, mark)})

    def remove_left_behind(self) -> None:
        for name in self._marks():
            self.remove(name)


def was_done(records: dict, step: Step) -> bool:
    known = records.get(step.id, {})
    return known.get("status") == DONE and known.get("asked") == step.asked


def failures_of(records: dict, step: Step) -> int:
    known = records.get(step.id, {})
    return known.get("failures", 0) if known.get("asked") == step.asked else 0


def has_failed_for_good(records: dict, step: Step) -> bool:
    return failures_of(records, step) >= MOST_FAILURES


def unfinished(records: dict, steps: list[Step]) -> set[str]:
    can_run = {step.id for step in steps if not step.skip and not has_failed_for_good(records, step)}
    found = {step.id for step in steps if step.id in can_run and not was_done(records, step)}
    for step in steps:
        beside = step.about.get("compared_with")
        if beside not in can_run or beside == step.id or step.id not in can_run:
            continue
        if step.id in found or compared_step(records[step.id], records)[0] is None:
            found |= {step.id, beside}
    return found


class Session:
    def __init__(self, folder: Path, steps: list[Step], records: dict, limits: Limits, most_step_seconds: float):
        self.folder = folder
        self.states = StateFolders(folder)
        self.steps = steps
        self.limits = limits
        self.most_step_seconds = most_step_seconds
        self.token = secrets.token_hex(16)
        self.name = f"{datetime.now():%Y-%m-%d %H:%M:%S} {self.token[:6]}"
        self.records = records
        self.stop = StopSignal()
        self.next_check = 0.0

    def note(self, step: Step, status: str, why: str = "", **more) -> None:
        failures = failures_of(self.records, step) + (status == FAILED)
        if failures and status != DONE:
            more["failures"] = failures
        known = self.records.get(step.id, {})
        if known.get("status") == DONE and known["session"] != self.name:
            self.records[name_apart(step.id, known)] = known
        self.records[step.id] = {"kind": step.kind, "model": step.model, "status": status, "why": why, "asked": step.asked,
                                 "about": step.about, "conditions": step.conditions, "session": self.name, **more}
        shown = with_verdicts(self.records)
        write_json(self.folder / RESULTS, {"steps": shown})
        write_new(self.folder / TABLE, table(shown))
        reason = shown[step.id].get("verdict", {}).get("why") or why
        print(f"{step.id}: {status}, {reason}", flush=True)

    def run(self) -> int:
        guard = Guard(self.token)
        try:
            self.states.remove_left_behind()
            to_run = unfinished(self.records, self.steps)
            for step in self.steps:
                if step.id in to_run:
                    continue
                if was_done(self.records, step):
                    print(f"{step.id}: done before", flush=True)
                elif has_failed_for_good(self.records, step):
                    print(f"{step.id}: failed {MOST_FAILURES} times and is not tried again: {self.records[step.id]['why']}", flush=True)
                else:
                    self.note(step, SKIPPED, step.skip)
            for step, number in in_rounds([step for step in self.steps if step.id in to_run]):
                if number == 1 or self.records[step.id]["status"] == MEASURING:
                    self._start(step, number)
        except SessionStopped as error:
            print(f"stopped: {error}. The same command goes on from here.", file=sys.stderr)
            return STOPPED_EARLY
        except NotReleased as error:
            print(f"STOPPED, LOOK AT THE CARD: {error}", file=sys.stderr)
            return CARD_NOT_FREE
        except OSError as error:
            print(f"stopped: {said_plainly(error)}. The same command goes on from here once that is solved.", file=sys.stderr)
            return STOPPED_EARLY
        finally:
            guard.dismiss()
            self.stop.give_back()
        return SOME_FAILED if any(self.records[step.id]["status"] == FAILED for step in self.steps) else ALL_DONE

    def _cool_down(self) -> None:
        ends, is_told = time.monotonic() + MOST_COOLING_SECONDS, False
        while (card := read_card(self.limits.backend)) and card.temperature_c is not None and card.temperature_c > self.limits.start_c:
            if why := self.stop.why or self.limits.reason_to_end():
                raise SessionStopped(f"{why} (while the card cooled)")
            if time.monotonic() >= ends:
                raise SessionStopped(f"the card is still at {card.temperature_c} C after {MOST_COOLING_SECONDS / 60:.0f} min, "
                                     f"and a run starts at {self.limits.start_c} C or less (--start-at)")
            if not is_told:
                print(f"waits for the card to cool from {card.temperature_c} C to {self.limits.start_c} C", flush=True)
                is_told = True
            time.sleep(COOLING_POLL_SECONDS)

    def _start(self, step: Step, number: int) -> None:
        self._cool_down()
        why = self.stop.why or self.limits.reason_not_to_start()
        before = read_card(self.limits.backend)
        if why or before is None:
            raise SessionStopped(f"{why or 'the card cannot be read'} (before {step.id})")
        print(f"{step.id}: started {datetime.now():%H:%M}, run {number} of {RUNS}, about {step.seconds / 60:.0f} min", flush=True)
        started, answer, ending = time.monotonic(), None, None
        status, why = (DONE, "") if number == RUNS else (MEASURING, f"{number} of {RUNS} runs done")
        self.at_the_end = None
        try:
            answer = self._measure(step, number)
            judged({"kind": step.kind, "model": step.model, "about": step.about, "runs": [{"answer": answer}], "session": self.name,
                    "conditions": step.conditions}, self.records)
        except SessionStopped as error:
            status, why, ending = STOPPED, str(error), error
        except OSError as error:
            status, why, ending = STOPPED, said_plainly(error), error
        except (StepFailed, BrokenAnswer) as error:
            status, why = FAILED, str(error)
        except Exception as error:
            status, why, ending = FAILED, f"{type(error).__name__}: {error}", error
        left = card_not_released(self.limits.backend, before.used_mb)
        after = read_card(self.limits.backend)
        end = self.at_the_end or after
        run = {"started": f"{datetime.now():%Y-%m-%d %H:%M}", "seconds": round(time.monotonic() - started, 1), "answer": answer,
               "temperature_c": {"start": before.temperature_c, "end": end.temperature_c if end else None},
               "card": {"before": before.describe(), "after": after.describe() if after else None, "released": not left}}
        earlier = self.records[step.id]["runs"] if number > 1 else []
        try:
            self.note(step, status, why, runs=[*earlier, run])
        finally:
            if left:
                raise NotReleased(f"after {step.id} {left}") from ending
        if ending:
            raise ending

    def _measure(self, step: Step, number: int) -> dict:
        name = f"{step.id.replace(':', '_').replace('/', '_')}.{number}"
        state, logs = self.states.make(), self.folder / LOGS
        (state / OWN_STORE).mkdir()
        logs.mkdir(exist_ok=True)
        engine_log, child_log, output = logs / f"{name}.engine.log", logs / f"{name}.log", state / "answer.json"
        listen = f"127.0.0.1:{free_port()}"
        settings = state / "engine.json"
        write_json(settings, {**step.config, "listen": listen, "store": str(state / OWN_STORE), "state_dir": str(state / "engine")})
        children = []
        try:
            engine = self._launch([sys.executable, "-m", "arty_engine", "--config", str(settings)], engine_log, engine_log)
            children.append(engine)
            self._wait_until_ready(engine, f"http://{listen}", engine_log)
            is_bench = step.kind not in (GUESS, PAIR, TUNE)
            child = self._launch(step.command(f"http://{listen}", output), child_log if is_bench else output, child_log)
            children.append(child)
            self._watch(child, engine)
            if child.returncode and not (step.kind == TUNE and output.stat().st_size):
                raise StepFailed(f"it ended with code {child.returncode}: {last_line(child_log)}")
            return bench_part(step, bench_answer(output)) if is_bench else json.loads(output.read_text())
        except (OSError, ValueError, LookupError) as error:
            raise StepFailed(f"no answer that can be read ({type(error).__name__}: {error})") from error
        finally:
            self.at_the_end = read_card(self.limits.backend)
            self._end(children)
            self.states.remove(state.name)

    def _launch(self, command: list[str], output: Path, errors: Path) -> subprocess.Popen:
        for log in {output, errors}:
            log.unlink(missing_ok=True)
        with open(output, "xb") as out, open(errors, "ab" if errors == output else "xb") as err:
            return subprocess.Popen(command, cwd=REPOSITORY, env=own_environment(self.token), stdin=subprocess.DEVNULL, stdout=out,
                                    stderr=err, start_new_session=True, preexec_fn=leave_no_core_dump)

    def _wait_until_ready(self, engine: subprocess.Popen, url: str, log: Path) -> None:
        ends = time.monotonic() + READY_SECONDS
        while time.monotonic() < ends:
            if self.stop.why:
                raise SessionStopped(self.stop.why)
            if engine.poll() is not None:
                raise StepFailed(f"the engine of the session did not start: {last_line(log)}")
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=2):
                    return
            except OSError:
                time.sleep(POLL_SECONDS)
        raise StepFailed(f"the engine of the session did not answer in {READY_SECONDS} s")

    def _watch(self, child: subprocess.Popen, engine: subprocess.Popen) -> None:
        ends = time.monotonic() + self.most_step_seconds
        self.next_check = time.monotonic() + CHECK_SECONDS
        while child.poll() is None:
            if self.stop.why:
                raise SessionStopped(self.stop.why)
            if engine.poll() is not None:
                raise StepFailed(f"the engine of the session ended with code {engine.returncode}")
            if time.monotonic() >= ends:
                raise StepFailed(f"it was not done in {self.most_step_seconds:.0f} s")
            if time.monotonic() >= self.next_check:
                if why := self.limits.reason_to_end():
                    raise SessionStopped(f"{why} (during a step)")
                self.next_check = time.monotonic() + CHECK_SECONDS
            time.sleep(POLL_SECONDS)

    def _end(self, children: list[subprocess.Popen]) -> None:
        engine, *others = children or [None]
        for child in others:
            if child.poll() is None:
                child.kill()
        if engine and engine.poll() is None:
            engine.terminate()
            try:
                engine.wait(ENGINE_STOP_SECONDS)
            except subprocess.TimeoutExpired:
                engine.kill()
        left = kill_own_processes(self.token, tuple(children))
        if left:
            raise NotReleased(f"these processes of the session do not end: {', '.join(map(str, left))}")


def bench_part(step: Step, answer: dict) -> dict:
    if step.kind in (EXPERTS, CONTEXT, PROMPT):
        return answer["speed" if step.kind == EXPERTS else step.kind]
    return answer


def time_of_day(text: str) -> datetime:
    now = datetime.now()
    asked = datetime.strptime(text, "%H:%M").time()
    moment = datetime.combine(now.date(), asked)
    return moment if moment > now else moment + timedelta(days=1)


def names(text: str) -> list[str]:
    return list(dict.fromkeys(name.strip() for name in text.split(",") if name.strip()))


def kinds(text: str) -> list[str]:
    asked = names(text)
    unknown = [name for name in asked if name not in KINDS]
    if unknown or not asked:
        raise argparse.ArgumentTypeError(f"the steps are {', '.join(KINDS)}")
    return [kind for kind in KINDS if kind in asked]


def pairs(text: str) -> dict[str, str]:
    split = [name.split("=") for name in names(text)]
    if any(len(pair) != 2 or not all(pair) for pair in split):
        raise argparse.ArgumentTypeError("a pair is <big model>=<small model>")
    return dict(split)


def whole_numbers(text: str) -> list[int]:
    found = sorted({int(name) for name in names(text)})
    if not found or found[0] < 1:
        raise argparse.ArgumentTypeError("give whole numbers of 1 or more")
    return found


def live_address(listen: str) -> str:
    host, port = listen_address(listen)
    return f"http://{'127.0.0.1' if host in ('', '0.0.0.0', '::') else host}:{port}"


def folder_problem(folder: Path, live) -> str:
    if broken := next((place for place in (folder, *folder.parents) if place.is_symlink() and not place.exists()), None):
        return f"{broken} is a link to {os.readlink(broken)}, which is not there; make that folder or name another --folder"
    if linked := next((folder / name for name in WRITTEN_BY_THE_SESSION if (folder / name).is_symlink()), None):
        return f"{linked} is a link, and the session only writes in its own folder"
    asked, own = folder.resolve(), [Path(place).resolve() for place in (*live.roots, live.state_dir)]
    return f"{folder} belongs to the live service, name another --folder" if any(place in (asked, *asked.parents) for place in own) else ""


def support_problem(folder: Path) -> str:
    return "" if folder.is_dir() else f"there is no folder {folder}; --support names the one with eval_scoring.py and e2e_battery.py"


def seconds_left(steps: list[Step], records: dict) -> float:
    to_run = unfinished(records, steps)
    return sum(RUNS * (step.seconds + COOLING_GUESS_SECONDS) for step in steps if step.id in to_run)


def print_plan(steps: list[Step], records: dict, limits: Limits) -> None:
    to_run = unfinished(records, steps)
    for number, step in enumerate(steps, 1):
        if step.skip:
            print(f"{number:>3}. {step.id}: left out, {step.skip}")
        elif step.id in to_run:
            print(f"{number:>3}. {step.id}: about {max(RUNS * step.seconds / 60, 1):.0f} min")
        elif was_done(records, step):
            print(f"{number:>3}. {step.id}: done before")
        else:
            print(f"{number:>3}. {step.id}: failed {MOST_FAILURES} times and is not tried again")
    total = seconds_left(steps, records)
    print(f"each step runs {RUNS} times, with the steps that are compared in turns, there and back")
    print(f"together about {total / 60:.0f} min, so until about {datetime.now() + timedelta(seconds=total):%H:%M}. "
          "These are guesses from the file sizes and assumed speeds, nothing was measured.")
    print(f"before each run: at least {limits.least_free_mb} MiB free, at most {limits.start_c} C (and {limits.hottest_c} C during it), "
          f"{', '.join(f'{disk.keep_free_mb} MiB free on the disk of {disk.place}' for disk in limits.disks)}, nobody on {limits.live_url}"
          + (f", before {limits.until:%H:%M}" if limits.until else ""))
    if to_run and (problem := disk_problem(limits.disks)):
        print(f"the session would not start a step now: {problem}")


def is_too_long(seconds: float, until: datetime | None) -> bool:
    return seconds > LONG_SESSION_SECONDS or bool(until) and datetime.now() + timedelta(seconds=seconds) > until


def print_way_out(arguments: argparse.Namespace, total: float, records: dict) -> None:
    fewer = shortened(arguments)
    short = seconds_left(Plan(fewer).steps(), records)
    if arguments.short or short >= total:
        print("that is too long: name fewer --models or --steps; what is done is kept, so the rest can run another night")
        return
    print(f"that is too long: --short takes about {short / 60:.0f} min with fewer sizes (expert sizes {', '.join(map(str, fewer.expert_sizes))}; "
          f"context lengths {', '.join(map(str, fewer.context_lengths))}) and as many runs")


def parser() -> argparse.ArgumentParser:
    made = argparse.ArgumentParser(description="Run the measurements that need the card one after another, on an engine of their own. "
                                               "The same command goes on after a stop. It changes no setting of the live service.")
    made.add_argument("--models", type=names, required=True, help="installed models, small to big, such as small:4b,middle:14b,big:35b")
    made.add_argument("--folder", required=True, help="where the results, the logs and the session's own state go")
    made.add_argument("--dry-run", action="store_true", help="list every step with an estimate of its time and start nothing")
    made.add_argument("--short", action="store_true", help="every second of --expert-sizes and --context-lengths, with as many runs")
    made.add_argument("--steps", type=kinds, default=list(KINDS), help=f"which of {','.join(KINDS)} (default: all)")
    made.add_argument("--pairs", type=pairs, default={}, help="<big>=<small> model pairs (default: the smallest installed of the family)")
    made.add_argument("--until", type=time_of_day, help="stop at this time of day, such as 06:30")
    made.add_argument("--hottest", type=int, default=80, help="the warmest the card may be, in C")
    made.add_argument("--start-at", type=int, default=START_C, help="a run waits until the card is this cool, in C")
    made.add_argument("--least-free-mb", type=int, help=f"card memory that must be free before a step (default: {FREE_SHARE:.0%}% of the card)")
    made.add_argument("--num-ctx", type=int, default=24576, help="context size of every step but the longest context")
    made.add_argument("--context-lengths", type=whole_numbers, default=[2000, 4000, 8000, 16000, 32000, 64000, 128000])
    made.add_argument("--context-seconds", type=float, default=1200, help="the most time for the longest context of one model")
    made.add_argument("--expert-sizes", type=whole_numbers, default=[1024, 2048, 4096], help="MiB of card memory for often used experts")
    made.add_argument("--tune-seconds", type=float, default=1200, help="the most time for one tuning")
    made.add_argument("--most-step-seconds", type=float, default=7200, help="a step that takes longer is ended and counts as failed")
    made.add_argument("--live-config", default=LIVE_CONFIG, help="settings file of the live service, which is only read")
    made.add_argument("--support", default="/srv/ai/arty-engine/bench-support")
    made.add_argument("--system-prompt", default="/srv/ai/brain/system-prompt.md")
    made.add_argument("--tools", default=str(FIXTURES / "brain_tools.json"))
    made.add_argument("--edit-tools", default=str(FIXTURES / "cli_edit_tools.json"))
    return made


def main() -> int:
    arguments = parser().parse_args()
    for name in ("live_config", "support", "system_prompt", "tools", "edit_tools", "folder"):
        setattr(arguments, name, os.path.abspath(getattr(arguments, name)))
    if arguments.short:
        arguments = shortened(arguments)
    try:
        plan = Plan(arguments)
        steps = plan.steps()
        live_url = live_address(plan.live.listen)
        if problem := folder_problem(Path(arguments.folder), plan.live) or support_problem(Path(arguments.support)):
            raise ValueError(problem)
        records = read_records(Path(arguments.folder))
    except (OSError, ValueError, LookupError) as error:
        print(f"not started: {error}", file=sys.stderr)
        return NOT_STARTED
    card = read_card(plan.backend.memory_backend)
    if card is None:
        print(f"not started: the card of the backend {plan.backend.name} cannot be read", file=sys.stderr)
        return NOT_STARTED
    least_free = int(card.total_mb * FREE_SHARE) if arguments.least_free_mb is None else arguments.least_free_mb
    folder = Path(arguments.folder)
    limits = Limits(plan.backend.memory_backend, live_url, arguments.hottest, least_free, arguments.until, plan.disks(), arguments.start_at)
    if arguments.dry_run:
        print_plan(steps, records, limits)
        if is_too_long(total := seconds_left(steps, records), arguments.until):
            print_way_out(arguments, total, records)
        return ALL_DONE
    try:
        folder.mkdir(parents=True, exist_ok=True)
        opened = os.open(folder / LOCK, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, LOCK_MODE)
    except OSError as error:
        print(f"not started: {said_plainly(error)}", file=sys.stderr)
        return NOT_STARTED
    with os.fdopen(opened, "r+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print(f"not started: another session works in {folder}", file=sys.stderr)
            return NOT_STARTED
        code = Session(folder, steps, records, limits, arguments.most_step_seconds).run()
    if (folder / TABLE).exists():
        print(f"\n{(folder / TABLE).read_text()}\nresults: {folder / RESULTS}")
    return code


if __name__ == "__main__":
    sys.exit(main())
