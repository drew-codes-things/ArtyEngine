import hashlib
import http.client
import json
import logging
import os
import shutil
import socket
import stat
import threading
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from .autoctx import kv_cache_mb
from .config import load_config
from .gguf import GgufError
from .keys import EVERYBODY
from .scrub import scrub
from .store import ModelNotFound, iso_time
from .translate import RequestError

log = logging.getLogger("arty-engine.promptdisk")

MIB = 1024 * 1024
FILE_PREFIX = "_fixed-"
STATE_SUFFIX, RECORD_SUFFIX, PARTIAL_SUFFIX = ".state", ".json", ".partial"
KEY_CHARS = 32
PRIVATE_FILE_MODE = 0o600
PRIVATE_FOLDER_MODE = 0o700
MOST_FILES = 4
MARK_FIELD = "fixed_prompt"
WHOLE_MESSAGES, FIRST_CHARACTERS, TOOLS = "messages", "characters", "tools"
ANY_CALLER = ""
PROBES = ("A", "B")
SETUP_ROLES = ("system", "developer")
SETUP_FIELDS = (TOOLS, "tool_choice", "parallel_tool_calls", "response_format", "chat_template_kwargs", "reasoning_effort")
SHORTEST_FIXED_TOKENS = 1024
SLOT = 0
TICK_SECONDS = 5.0
SETTINGS_SECONDS = 1.0
QUIET_SECONDS = 60.0
CALL_TIMEOUT_SECONDS = 30
READ_TIMEOUT_SECONDS = 300
SAVE_TIMEOUT_SECONDS = 10
ERASE_TIMEOUT_SECONDS = 2
SHORTEST_RESTORE_LIMIT_SECONDS = 2.0
LONGEST_RESTORE_LIMIT_SECONDS = 10.0


class PromptProblem(Exception):
    pass


class Interrupted(Exception):
    pass


CALL_FAILURES = (PromptProblem, OSError, http.client.HTTPException, ValueError)


def is_fixed_prompt_file(name: str) -> bool:
    return name.startswith(FILE_PREFIX)


def sha256_of(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


def is_count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


@dataclass(frozen=True)
class SavedPrompt:
    model: str
    model_digest: str
    launch: str
    text_sha256: str
    tokens: int
    size: int
    sha256: str
    saved_at: float
    used_at: float
    read_seconds: float
    save_seconds: float
    restored_at: float | None = None
    restore_seconds: float | None = None
    caller: str = ANY_CALLER

    @property
    def key(self) -> str:
        owned = f"|{self.caller}" if self.caller else ""
        return sha256_of(f"{self.launch}|{self.text_sha256}{owned}")[:KEY_CHARS]

    @property
    def restore_limit_seconds(self) -> float:
        return min(LONGEST_RESTORE_LIMIT_SECONDS, max(SHORTEST_RESTORE_LIMIT_SECONDS, self.read_seconds))

    def describe(self) -> dict:
        return {"model": self.model, "tokens": self.tokens, "size_bytes": self.size, "saved_at": iso_of(self.saved_at),
                "read_seconds": self.read_seconds, "save_seconds": self.save_seconds, "restored_at": iso_of(self.restored_at),
                "restore_seconds": self.restore_seconds}


def iso_of(seconds: float | None) -> str | None:
    return None if seconds is None else iso_time(datetime.fromtimestamp(seconds, tz=timezone.utc))


def read_record(path: Path) -> SavedPrompt | None:
    try:
        record = SavedPrompt(**json.loads(path.read_text()))
    except (OSError, ValueError, TypeError, RecursionError):
        return None
    return record if path.name == FILE_PREFIX + record.key + RECORD_SUFFIX else None


def new_private_file(path: Path) -> int:
    path.unlink(missing_ok=True)
    return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, PRIVATE_FILE_MODE)


class PromptFiles:
    def __init__(self, root: Path, folder_name, limit_bytes: int):
        self.root = root
        self.folder_name = folder_name
        self.limit_bytes = limit_bytes
        self.lock = threading.RLock()

    def path(self, record: SavedPrompt, suffix: str = STATE_SUFFIX) -> Path:
        return self.root / self.folder_name(record.model) / f"{FILE_PREFIX}{record.key}{suffix}"

    def _found(self, pattern: str) -> list[Path]:
        return sorted(self.root.glob(pattern)) if self.root.is_dir() else []

    def records(self) -> list[SavedPrompt]:
        with self.lock:
            read = [(path, read_record(path)) for path in self._found(f"*/{FILE_PREFIX}*{RECORD_SUFFIX}")]
            return [record for path, record in read if record and self.path(record, RECORD_SUFFIX) == path]

    def matching(self, model: str, launch: str, caller: str) -> list[SavedPrompt]:
        found = [record for record in self.records() if record.model == model and record.launch == launch
                 and record.caller in (ANY_CALLER, caller)]
        return sorted(found, key=lambda record: record.used_at, reverse=True)

    def write_record(self, record: SavedPrompt) -> None:
        path = self.path(record, RECORD_SUFFIX)
        partial = self.path(record, RECORD_SUFFIX + PARTIAL_SUFFIX)
        with self.lock:
            with os.fdopen(new_private_file(partial), "w") as output:
                json.dump(asdict(record), output)
            os.replace(partial, path)

    def update(self, record: SavedPrompt) -> None:
        with self.lock:
            if not self.path(record).is_file():
                return
            try:
                self.write_record(record)
            except OSError as error:
                log.warning("could not update the record of the saved prompt of %s: %s", record.model, error)

    def publish(self, record: SavedPrompt, partial: Path) -> None:
        with self.lock:
            try:
                os.replace(partial, self.path(record))
                self.write_record(record)
            except OSError:
                self.drop(record)
                raise
            self.keep_within_limits()

    def drop(self, record: SavedPrompt) -> None:
        with self.lock:
            for suffix in (RECORD_SUFFIX, RECORD_SUFFIX + PARTIAL_SUFFIX, STATE_SUFFIX):
                self.path(record, suffix).unlink(missing_ok=True)

    def keep_within_limits(self) -> None:
        kept_bytes = 0
        newest_first = sorted(self.records(), key=lambda record: record.used_at, reverse=True)
        for position, record in enumerate(newest_first):
            kept_bytes += record.size
            if position >= MOST_FILES or kept_bytes > self.limit_bytes:
                kept_bytes -= record.size
                log.info("removed the saved prompt of %s to stay within the limits", record.model)
                self.drop(record)

    def forget(self, model: str) -> None:
        with self.lock:
            for path in self._found(f"{self.folder_name(model)}/{FILE_PREFIX}*"):
                path.unlink(missing_ok=True)

    def start_partial(self, record: SavedPrompt) -> Path:
        partial = self.path(record, STATE_SUFFIX + PARTIAL_SUFFIX)
        partial.parent.chmod(PRIVATE_FOLDER_MODE)
        os.close(new_private_file(partial))
        return partial

    def remove_partials(self) -> None:
        with self.lock:
            for path in self._found(f"*/{FILE_PREFIX}*{PARTIAL_SUFFIX}"):
                path.unlink(missing_ok=True)

    def sweep(self, is_wanted) -> None:
        with self.lock:
            kept = {self.path(record, suffix) for record in self.records() if self._is_whole(record) and is_wanted(record)
                    for suffix in (STATE_SUFFIX, RECORD_SUFFIX)}
            for path in self._found(f"*/{FILE_PREFIX}*"):
                if path not in kept:
                    log.info("removed %s: it is unfinished, unknown or no longer wanted", path.name)
                    path.unlink(missing_ok=True)
            self.keep_within_limits()

    def _is_whole(self, record: SavedPrompt) -> bool:
        try:
            found = self.path(record).lstat()
        except OSError:
            return False
        return stat.S_ISREG(found.st_mode) and found.st_size == record.size

    def check_contents(self, record: SavedPrompt, keep_going) -> None:
        if not self._is_whole(record):
            raise PromptProblem("the saved prompt is missing or has another size")
        if contents_sha256(self.path(record), keep_going) != record.sha256:
            raise PromptProblem("the saved prompt is damaged")


def contents_sha256(path: Path, keep_going=lambda: None) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        while piece := source.read(MIB):
            keep_going()
            digest.update(piece)
    return digest.hexdigest()


class PromptWork:
    def __init__(self, runner):
        self.runner = runner
        self.lock = threading.Lock()
        self.socket = None
        self.cancelled = False
        self.writing = False

    def cancel(self) -> None:
        with self.lock:
            self.cancelled = True
            if self.socket and not self.writing:
                try:
                    self.socket.shutdown(socket.SHUT_RDWR)
                except OSError:
                    log.debug("the call to the runner of %s had already ended", self.runner.name)

    def post(self, path: str, body: dict, timeout: float = CALL_TIMEOUT_SECONDS) -> dict:
        connection = http.client.HTTPConnection("127.0.0.1", self.runner.port, timeout=timeout)
        try:
            connection.connect()
            with self.lock:
                if self.cancelled and not self.writing:
                    raise Interrupted
                self.socket = connection.sock
            connection.request("POST", path, json.dumps(body), self.runner.headers)
            response = connection.getresponse()
            raw = response.read()
        except (OSError, http.client.HTTPException) as error:
            if self.runner.stopping or (self.cancelled and not self.writing):
                raise Interrupted from error
            raise
        finally:
            with self.lock:
                self.socket = None
            connection.close()
        if self.runner.stopping:
            raise Interrupted
        return answer_in(response.status, raw)


def answer_in(status: int, raw: bytes) -> dict:
    if status != http.HTTPStatus.OK:
        raise PromptProblem(f"the runtime answered {status}: {scrub(raw.decode(errors='replace'))[:200]}")
    try:
        answer = json.loads(raw)
    except ValueError as error:
        raise PromptProblem("the runtime answered with something other than JSON") from error
    if not isinstance(answer, dict):
        raise PromptProblem("the runtime answered with something other than an object")
    return answer


@dataclass(frozen=True)
class MarkedPart:
    messages: list
    has_tools: bool = False


@dataclass(frozen=True)
class Setup:
    launch: str
    messages: list
    fields: dict
    caller: str = ANY_CALLER

    @property
    def fixed_fields(self) -> dict:
        return {TOOLS: self.fields[TOOLS]} if self.caller else {}

    @property
    def identity(self) -> tuple[str, str]:
        return self.launch, sha256_of(json.dumps([self.messages, self.fixed_fields, self.caller]))

    def followed_by(self, probe: str) -> list[dict]:
        last = self.messages[-1]
        return [*self.messages[:-1], {**last, "content": last["content"] + probe}, {"role": "user", "content": probe}]


def marked_part(request: dict) -> MarkedPart | None:
    messages = marked_messages(request)
    return MarkedPart(messages, marks_tools(request)) if messages else None


def marks_tools(request: dict) -> bool:
    marked = request[MARK_FIELD].get(TOOLS, False)
    if not isinstance(marked, bool):
        raise RequestError(f"{MARK_FIELD}.{TOOLS} must be true or false")
    if marked and not request.get(TOOLS):
        raise RequestError(f"{MARK_FIELD} covers the tools, and the request has none")
    return marked


def marked_messages(request: dict) -> list[dict] | None:
    mark = request.get(MARK_FIELD)
    if mark is None:
        return None
    if isinstance(mark, dict):
        mark = {name: value for name, value in mark.items() if name != TOOLS}
    kind, count = next(iter(mark.items())) if isinstance(mark, dict) and len(mark) == 1 else ("", 0)
    if kind not in (WHOLE_MESSAGES, FIRST_CHARACTERS) or not is_count(count) or count == 0:
        raise RequestError(f'{MARK_FIELD} must be {{"{WHOLE_MESSAGES}": <count>}} or {{"{FIRST_CHARACTERS}": <count>}}, '
                           f'with a whole number of at least 1, and may add "{TOOLS}": true')
    messages = request.get("messages") or []
    if not isinstance(messages, list):
        raise RequestError("messages must be a list")
    marked = checked_setup(messages, count if kind == WHOLE_MESSAGES else 1)
    if kind == WHOLE_MESSAGES:
        return marked
    content = marked[0]["content"]
    if count > len(content):
        raise RequestError(f"{MARK_FIELD} covers {count} characters, and the first system message has {len(content)}")
    return [{**marked[0], "content": content[:count]}]


def checked_setup(messages: list, count: int) -> list[dict]:
    if count > len(messages):
        raise RequestError(f"{MARK_FIELD} covers {count} messages, and the request has {len(messages)}")
    for index, message in enumerate(messages[:count]):
        role = message.get("role") if isinstance(message, dict) else None
        if role not in SETUP_ROLES:
            raise RequestError(f"{MARK_FIELD} covers message {index} with the role {role!r}; only the {' and '.join(SETUP_ROLES)} "
                               "messages a chat starts with can be fixed setup")
        if not isinstance(message.get("content"), str):
            raise RequestError(f"{MARK_FIELD} covers message {index}, whose content is not a string")
    return [{"role": message["role"], "content": message["content"]} for message in messages[:count]]


def common_start(first: str, second: str) -> str:
    return os.path.commonprefix([first, second])


def common_tokens(first: list, second: list) -> list:
    count = 0
    for one, other in zip(first, second):
        if one != other:
            break
        count += 1
    return first[:count]


class PromptKeeper:
    def __init__(self, pool, root: Path, folder_name):
        self.pool = pool
        self.files = PromptFiles(root, folder_name, pool.config.prompt_disk_mb * MIB)
        self.keep_free_bytes = pool.config.pull_keep_free_mb * MIB
        self.waiting: dict[str, Setup] = {}
        self.failed: set[tuple[str, str]] = set()
        self.settings_file = ""
        self.settings_version = None
        self.latest_config = pool.config
        self.problems: dict[str, str] = {}

    def start(self) -> None:
        for name, step, pause in (("prompt-keeper", self.tick, TICK_SECONDS), ("prompt-settings", self.follow_settings, SETTINGS_SECONDS)):
            threading.Thread(target=self._run_forever, args=(step, pause), name=name, daemon=True).start()

    def _run_forever(self, step, pause_seconds: float) -> None:
        while not self.pool.closing:
            time.sleep(pause_seconds)
            try:
                step()
            except Exception:
                log.exception("keeping the fixed prompt on disk failed")

    def follow_settings(self) -> None:
        if not self.settings_file:
            return
        try:
            found = os.stat(self.settings_file)
            version = (found.st_ino, found.st_mtime_ns, found.st_size)
            if version == self.settings_version:
                return
            self.settings_version = version
            self.latest_config = load_config(self.settings_file)
        except (OSError, ValueError, LookupError, TypeError, RecursionError) as error:
            log.debug("could not read %s to see whether prompts are still kept: %s", self.settings_file, error)
            return
        for model in {record.model for record in self.files.records()} | set(self.waiting):
            if not self.pool.keeps_prompt(model):
                self.forget(model)

    def sweep(self) -> None:
        try:
            self.files.sweep(self._is_wanted)
        except OSError as error:
            log.warning("could not tidy the saved prompts: %s", error)

    def _is_wanted(self, record: SavedPrompt) -> bool:
        if not self.pool.keeps_prompt(record.model) or not self.pool.serves_caller(record.caller, record.model):
            return False
        try:
            return self.pool.store.get(record.model).load_digest == record.model_digest
        except (ModelNotFound, GgufError, OSError, ValueError, RecursionError):
            return False

    def forget(self, model: str) -> None:
        self.waiting.pop(model, None)
        self.problems.pop(model, None)
        try:
            self.files.forget(model)
        except OSError as error:
            log.warning("could not remove the saved prompt of %s: %s", model, error)

    def restore(self, runner, check_wanted) -> bool:
        found = self.files.matching(runner.name, runner.prompt_launch, runner.plan.caller) if runner.prompt_launch else []
        if not found:
            return True
        record = found[0]
        slot_is_touched = False
        started = time.monotonic()
        deadline = started + record.restore_limit_seconds

        def keep_going():
            check_wanted()
            if time.monotonic() > deadline:
                raise TimeoutError("reading the saved prompt took too long")
        try:
            self.files.check_contents(record, keep_going)
            keep_going()
            slot_is_touched = True
            answer = PromptWork(runner).post(f"/slots/{SLOT}?action=restore", {"filename": self.files.path(record).name},
                                             deadline - time.monotonic())
            if answer.get("n_restored") != record.tokens:
                raise PromptProblem(f"the runtime restored {answer.get('n_restored')!r} of {record.tokens} tokens")
        except (*CALL_FAILURES, Interrupted) as error:
            check_wanted()
            self._give_up_on(record, error)
            return not slot_is_touched or self._slot_is_emptied(runner)
        now = time.time()
        seconds = round(time.monotonic() - started, 3)
        self.files.update(replace(record, used_at=now, restored_at=now, restore_seconds=seconds))
        log.info("restored the fixed prompt of %s (%d tokens) in %.2f s", runner.name, record.tokens, seconds)
        return True

    def _give_up_on(self, record: SavedPrompt, error: Exception) -> None:
        self._note_problem(record.model, f"restoring failed, so the prompt is read as usual: {error}")
        try:
            self.files.drop(record)
        except OSError as failure:
            log.warning("could not remove the saved prompt of %s: %s", record.model, failure)

    def _slot_is_emptied(self, runner) -> bool:
        try:
            PromptWork(runner).post(f"/slots/{SLOT}?action=erase", {}, ERASE_TIMEOUT_SECONDS)
        except (*CALL_FAILURES, Interrupted) as failure:
            log.warning("could not empty the slot of %s after a failed restore, so it is loaded again: %s", runner.name, failure)
            return False
        return runner.alive

    def _note_problem(self, model: str, problem: str) -> None:
        log.warning("the fixed prompt of %s: %s", model, problem)
        self.problems[model] = problem

    def note_setup(self, runner, marked: MarkedPart | None, body: dict, caller: str = EVERYBODY) -> None:
        if not marked or not self.pool.wants_prompt(runner):
            return
        setup = Setup(runner.prompt_launch, marked.messages, {name: body[name] for name in SETUP_FIELDS if name in body},
                      caller if marked.has_tools and body.get(TOOLS) else ANY_CALLER)
        if setup.identity not in self.failed:
            self.waiting[runner.name] = setup

    def tick(self) -> None:
        self.files.remove_partials()
        for runner in self.pool.loaded():
            if runner.name in self.waiting:
                self._keep(runner)

    def _keep(self, runner) -> None:
        work = PromptWork(runner)
        if not self.pool.begin_prompt_work(runner, work, QUIET_SECONDS):
            return
        setup = self.waiting.pop(runner.name, None)
        try:
            if setup and setup.launch == runner.prompt_launch:
                self._save_setup(runner, work, setup)
                self.problems.pop(runner.name, None)
        except Interrupted:
            self.waiting.setdefault(runner.name, setup)
        except CALL_FAILURES as error:
            self.failed.add(setup.identity)
            self._note_problem(runner.name, "nothing was saved, and it is not tried again until the marked text, the model or its "
                                            f"settings change: {error}")
        finally:
            self.pool.end_prompt_work(runner, work)

    def _save_setup(self, runner, work: PromptWork, setup: Setup) -> None:
        rendered = [work.post("/apply-template", {**fields, "messages": setup.followed_by(probe)}).get("prompt")
                    for probe, fields in zip(PROBES, (setup.fixed_fields, setup.fields))]
        if not all(isinstance(prompt, str) for prompt in rendered):
            raise PromptProblem("the runtime did not fill in the chat template")
        text = common_start(*rendered)
        if self._is_saved(runner, text, setup.caller):
            return
        tokens = self._tokens_of(work, text, rendered[-1])
        if len(tokens) < SHORTEST_FIXED_TOKENS:
            raise PromptProblem(f"the prompt starts with {len(tokens)} tokens of marked text, and fewer than "
                                f"{SHORTEST_FIXED_TOKENS} are not worth a file")
        self._check_room(runner.plan, len(tokens))
        started = time.monotonic()
        work.post("/completion", {"prompt": tokens, "n_predict": 0, "cache_prompt": False, "id_slot": SLOT, "stream": False},
                  READ_TIMEOUT_SECONDS)
        self._save(runner, work, text, len(tokens), round(time.monotonic() - started, 3), setup.caller)

    def _is_saved(self, runner, text: str, caller: str) -> bool:
        records = self.files.matching(runner.name, runner.prompt_launch, caller)
        same = next((record for record in records if record.text_sha256 == sha256_of(text) and record.caller == caller), None)
        if same and same is not records[0]:
            self.files.update(replace(same, used_at=time.time()))
        return same is not None

    def _tokens_of(self, work: PromptWork, text: str, rendered: str) -> list:
        found = [work.post("/tokenize", {"content": content, "add_special": True, "parse_special": True}).get("tokens")
                 for content in (text, rendered)]
        if not all(isinstance(tokens, list) and all(is_count(token) for token in tokens) for tokens in found):
            raise PromptProblem("the runtime did not say which tokens the prompt has")
        return common_tokens(*found)

    def _check_room(self, plan, tokens: int) -> None:
        cache_type = plan.run.get("kv_cache_type", self.pool.config.kv_cache_type)
        expected = kv_cache_mb(plan.model, tokens, cache_type) * MIB
        if expected > self.files.limit_bytes:
            raise PromptProblem(f"it needs about {expected // MIB} MB and prompt_disk_mb allows {self.files.limit_bytes // MIB}")
        if shutil.disk_usage(plan.slot_dir).free - expected < self.keep_free_bytes:
            raise PromptProblem("the disk is too full (pull_keep_free_mb)")

    def _save(self, runner, work: PromptWork, text: str, tokens: int, read_seconds: float, caller: str) -> None:
        now = time.time()
        record = SavedPrompt(model=runner.name, model_digest=runner.plan.model.load_digest, launch=runner.prompt_launch,
                             text_sha256=sha256_of(text), tokens=tokens, size=0, sha256="", saved_at=now,
                             used_at=now, read_seconds=read_seconds, save_seconds=0.0, caller=caller)
        partial = self.files.start_partial(record)
        try:
            started = time.monotonic()
            self._write_state(runner, work, partial.name, tokens)
            save_seconds = round(time.monotonic() - started, 3)
            size = partial.stat().st_size
            if not 0 < size <= self.files.limit_bytes:
                raise PromptProblem(f"the saved prompt has {size} bytes and prompt_disk_mb allows {self.files.limit_bytes}")
            self._publish(runner, replace(record, size=size, sha256=contents_sha256(partial), save_seconds=save_seconds), partial)
        finally:
            partial.unlink(missing_ok=True)

    def _write_state(self, runner, work: PromptWork, file_name: str, tokens: int) -> None:
        if not self.pool.begin_prompt_write(runner, work):
            raise Interrupted
        try:
            answer = work.post(f"/slots/{SLOT}?action=save", {"filename": file_name}, SAVE_TIMEOUT_SECONDS)
        except (OSError, http.client.HTTPException) as error:
            if not self.pool.answers(runner):
                self.pool.unload_runner(runner, rest=False)
            if isinstance(error, TimeoutError):
                raise PromptProblem(f"writing it took longer than {SAVE_TIMEOUT_SECONDS} s") from error
            raise
        finally:
            self.pool.end_prompt_work(runner, work)
        if answer.get("n_saved") != tokens:
            raise PromptProblem(f"the runtime saved {answer.get('n_saved')!r} tokens where the fixed prompt has {tokens}")

    def _publish(self, runner, record: SavedPrompt, partial: Path) -> None:
        with self.files.lock:
            if not self.pool.wants_prompt(runner):
                raise Interrupted
            self.files.publish(record, partial)
        log.info("saved the fixed prompt of %s: %d tokens, %d MB", record.model, record.tokens, record.size // MIB)

    def describe(self) -> dict:
        records = self.files.records()
        return {"limit_mb": self.files.limit_bytes // MIB, "most_files": MOST_FILES, "size_bytes": sum(record.size for record in records),
                "on_for": sorted(runner.name for runner in self.pool.loaded() if self.pool.wants_prompt(runner)),
                "saved": [record.describe() for record in records], "problems": dict(self.problems)}
