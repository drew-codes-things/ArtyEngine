import hashlib
import http.client
import json
import logging
import math
import os
import re
import secrets
import shutil
import socket
import stat
import threading
import time
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timezone
from itertools import takewhile
from pathlib import Path

from .autoctx import kv_cache_mb
from .gguf import GgufError
from .scrub import scrub
from .store import ModelNotFound, iso_time

log = logging.getLogger("arty-engine.promptdisk")

MIB = 1024 * 1024
FILE_PREFIX = "_fixed-"
STATE_SUFFIX, RECORD_SUFFIX, PARTIAL_SUFFIX = ".state", ".json", ".partial"
KEY_CHARS = 32
PRIVATE_FILE_MODE = 0o600
PRIVATE_FOLDER_MODE = 0o700
MOST_FILES = 4
CHATS_NEEDED = 3
MOST_CHATS = 16
MOST_LAUNCHES = 4
SETUP_ROLES = ("system", "developer")
SETUP_FIELDS = ("tools", "tool_choice", "parallel_tool_calls", "response_format", "chat_template_kwargs", "reasoning_effort")
SHORTEST_MARK_CHARS = 8
SHORTEST_QUOTE_CHARS = 16
QUOTE_CHARS = 80
SHORTEST_FIXED_CHARS = 2000
SHORTEST_FIXED_TOKENS = 1024
NEARLY_ALL = 0.9
SLOT = 0
TICK_SECONDS = 5.0
QUIET_SECONDS = 60.0
RETRY_SECONDS = 600.0
CALL_TIMEOUT_SECONDS = 30
READ_TIMEOUT_SECONDS = 300
SAVE_TIMEOUT_SECONDS = 30
ERASE_TIMEOUT_SECONDS = 2
SHORTEST_RESTORE_LIMIT_SECONDS = 2.0
LONGEST_RESTORE_LIMIT_SECONDS = 10.0
SHA256_TEXT = re.compile(r"[0-9a-f]{64}")


class PromptProblem(Exception):
    pass


class RequestCameFirst(Exception):
    pass


CALL_FAILURES = (PromptProblem, OSError, http.client.HTTPException, ValueError)


def is_fixed_prompt_file(name: str) -> bool:
    return name.startswith(FILE_PREFIX)


def note_timings(payload: dict, timings: dict) -> None:
    if not timings and isinstance(payload.get("timings"), dict):
        timings.update(payload["timings"])


def sha256_of(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


def is_count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def is_seconds(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def is_sha256(value) -> bool:
    return isinstance(value, str) and bool(SHA256_TEXT.fullmatch(value))


def or_none(check):
    return lambda value: value is None or check(value)


@dataclass(frozen=True)
class SavedPrompt:
    model: str
    model_digest: str
    launch: str
    text_sha256: str
    text_chars: int
    tokens: int
    size: int
    sha256: str
    saved_at: float
    used_at: float
    read_seconds: float
    save_seconds: float
    restored_at: float | None = None
    restore_seconds: float | None = None
    reused_tokens: int | None = None

    @property
    def key(self) -> str:
        return sha256_of(f"{self.launch}|{self.text_sha256}")[:KEY_CHARS]

    @property
    def gained_seconds(self) -> float | None:
        if self.restore_seconds is None or self.reused_tokens is None or self.reused_tokens < self.tokens * NEARLY_ALL:
            return None
        return round(self.read_seconds - self.restore_seconds, 3)

    @property
    def restore_limit_seconds(self) -> float:
        return min(LONGEST_RESTORE_LIMIT_SECONDS, max(SHORTEST_RESTORE_LIMIT_SECONDS, self.read_seconds))

    def begins(self, text: str) -> bool:
        return len(text) >= self.text_chars and sha256_of(text[:self.text_chars]) == self.text_sha256

    def describe(self) -> dict:
        return {"model": self.model, "tokens": self.tokens, "size_bytes": self.size, "saved_at": iso_of(self.saved_at),
                "read_seconds": self.read_seconds, "save_seconds": self.save_seconds, "restored_at": iso_of(self.restored_at),
                "restore_seconds": self.restore_seconds, "reused_tokens": self.reused_tokens, "gained_seconds": self.gained_seconds}


FIELD_CHECKS = {
    "model": lambda value: isinstance(value, str), "model_digest": is_sha256, "launch": is_sha256, "text_sha256": is_sha256,
    "text_chars": is_count, "tokens": is_count, "size": is_count, "sha256": is_sha256, "saved_at": is_seconds, "used_at": is_seconds,
    "read_seconds": is_seconds, "save_seconds": is_seconds, "restored_at": or_none(is_seconds),
    "restore_seconds": or_none(is_seconds), "reused_tokens": or_none(is_count),
}


def iso_of(seconds: float | None) -> str | None:
    return None if seconds is None else iso_time(datetime.fromtimestamp(seconds, tz=timezone.utc))


def read_record(path: Path) -> SavedPrompt | None:
    try:
        values = json.loads(path.read_text())
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(values, dict) or set(values) != {item.name for item in fields(SavedPrompt)}:
        return None
    if not all(FIELD_CHECKS[name](value) for name, value in values.items()):
        return None
    record = SavedPrompt(**values)
    return record if path.name == FILE_PREFIX + record.key + RECORD_SUFFIX else None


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

    def matching(self, model: str, launch: str) -> list[SavedPrompt]:
        found = [record for record in self.records() if record.model == model and record.launch == launch]
        return sorted(found, key=lambda record: record.used_at, reverse=True)

    def write_record(self, record: SavedPrompt) -> None:
        path = self.path(record, RECORD_SUFFIX)
        partial = self.path(record, RECORD_SUFFIX + PARTIAL_SUFFIX)
        with self.lock:
            partial.unlink(missing_ok=True)
            descriptor = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, PRIVATE_FILE_MODE)
            with os.fdopen(descriptor, "w") as output:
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
                partial.chmod(PRIVATE_FILE_MODE)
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
                    raise RequestCameFirst
                self.socket = connection.sock
            connection.request("POST", path, json.dumps(body), self.runner.headers)
            response = connection.getresponse()
            raw = response.read()
        except (OSError, http.client.HTTPException) as error:
            if self.cancelled and not self.writing:
                raise RequestCameFirst from error
            raise
        finally:
            with self.lock:
                self.socket = None
            connection.close()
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


@dataclass
class Chat:
    marks: set
    quotes: set
    setup: dict
    rendered: str | None = None
    head: str = ""

    def joined_with(self, earlier: list["Chat"]) -> "Chat":
        same_setup = next((chat for chat in earlier if chat.setup == self.setup), self)
        return Chat(self.marks.union(*(chat.marks for chat in earlier)), self.quotes.union(*(chat.quotes for chat in earlier)),
                    self.setup, same_setup.rendered, same_setup.head)


def message_text(message: dict) -> str:
    content = message.get("content")
    said = content if isinstance(content, str) else json.dumps(content) if content else ""
    calls = json.dumps(message["tool_calls"]) if message.get("tool_calls") else ""
    return (said + calls).strip()


def quotable_texts(message: dict) -> list[str]:
    content = message.get("content")
    if isinstance(content, list):
        return [part["text"].strip() for part in content if isinstance(part, dict) and isinstance(part.get("text"), str)]
    return [content.strip()] if isinstance(content, str) else []


def chat_in(body: dict) -> Chat | None:
    messages = body.get("messages") or []
    setup = list(takewhile(lambda message: message.get("role") in SETUP_ROLES, messages))
    said = messages[len(setup):]
    texts = [(message.get("role"), message_text(message)) for message in said]
    marks = {sha256_of(f"{role}|{text}") for role, text in texts if len(text) >= SHORTEST_MARK_CHARS}
    quotes = {text[:QUOTE_CHARS] for message in said for text in quotable_texts(message) if len(text) >= SHORTEST_QUOTE_CHARS}
    if not marks or not (setup or body.get("tools")):
        return None
    return Chat(marks, quotes, {**{name: body[name] for name in SETUP_FIELDS if name in body}, "messages": setup})


def common_start(first: str, second: str) -> str:
    return os.path.commonprefix([first, second])


def fixed_text(chats: list[Chat]) -> str:
    newest, others = chats[-1], chats[:-1]
    shared = sorted((common_start(newest.head, chat.head) for chat in others), key=len, reverse=True)
    if len(shared) < CHATS_NEEDED - 1:
        return ""
    text = shared[CHATS_NEEDED - 2]
    if len(text) < len(newest.head):
        text = text[:text.rfind("\n") + 1]
    quotes_a_chat = any(quote in text for chat in chats for quote in chat.quotes)
    return "" if quotes_a_chat or len(text) < SHORTEST_FIXED_CHARS else text


def common_tokens(first: list, second: list) -> list:
    count = 0
    for one, other in zip(first, second):
        if one != other:
            break
        count += 1
    return first[:count]


class PromptKeeper:
    def __init__(self, pool, root: Path, folder_name, clock=time.monotonic):
        self.pool = pool
        self.clock = clock
        self.files = PromptFiles(root, folder_name, pool.config.prompt_disk_mb * MIB)
        self.keep_free_bytes = pool.config.pull_keep_free_mb * MIB
        self.lock = threading.Lock()
        self.chats: dict[str, list[Chat]] = {}
        self.unexamined: set[str] = set()
        self.next_try: dict[str, float] = {}
        self.problems: dict[str, str] = {}

    def start(self) -> None:
        threading.Thread(target=self._run_forever, name="prompt-keeper", daemon=True).start()

    def _run_forever(self) -> None:
        while not self.pool.closing:
            time.sleep(TICK_SECONDS)
            try:
                self.tick()
            except Exception:
                log.exception("keeping the fixed prompt on disk failed")

    def sweep(self) -> None:
        try:
            self.files.sweep(self._is_wanted)
        except OSError as error:
            log.warning("could not tidy the saved prompts: %s", error)

    def _is_wanted(self, record: SavedPrompt) -> bool:
        if not self.pool.keeps_prompt(record.model):
            return False
        try:
            return self.pool.store.get(record.model).load_digest == record.model_digest
        except (ModelNotFound, GgufError, OSError, ValueError, RecursionError):
            return False

    def forget(self, model: str) -> None:
        self.problems.pop(model, None)
        try:
            self.files.forget(model)
        except OSError as error:
            log.warning("could not remove the saved prompt of %s: %s", model, error)

    def restore(self, runner, check_wanted) -> None:
        found = self.files.matching(runner.name, runner.prompt_launch) if runner.prompt_launch else []
        if not found:
            return
        record = found[0]
        started = time.monotonic()
        deadline = started + record.restore_limit_seconds

        def keep_going():
            check_wanted()
            if time.monotonic() > deadline:
                raise TimeoutError("reading the saved prompt took too long")
        try:
            self.files.check_contents(record, keep_going)
            keep_going()
            answer = PromptWork(runner).post(f"/slots/{SLOT}?action=restore", {"filename": self.files.path(record).name},
                                             deadline - time.monotonic())
            if answer.get("n_restored") != record.tokens:
                raise PromptProblem(f"the runtime restored {answer.get('n_restored')!r} of {record.tokens} tokens")
        except CALL_FAILURES as error:
            check_wanted()
            self._give_up_on(record, runner, error)
            return
        now = time.time()
        runner.restored_prompt = replace(record, used_at=now, restored_at=now, reused_tokens=None,
                                         restore_seconds=round(time.monotonic() - started, 3))
        self.files.update(runner.restored_prompt)
        log.info("restored the fixed prompt of %s (%d tokens) in %.2f s", runner.name, record.tokens,
                 runner.restored_prompt.restore_seconds)

    def _give_up_on(self, record: SavedPrompt, runner, error: Exception) -> None:
        self._note_problem(runner.name, f"restoring failed, so the prompt is read as usual: {error}")
        try:
            self.files.drop(record)
        except OSError as failure:
            log.warning("could not remove the saved prompt of %s: %s", runner.name, failure)
        if isinstance(error, TimeoutError) or not runner.alive:
            return
        try:
            PromptWork(runner).post(f"/slots/{SLOT}?action=erase", {}, ERASE_TIMEOUT_SECONDS)
        except CALL_FAILURES as failure:
            log.warning("could not empty the slot of %s after a failed restore: %s", runner.name, failure)

    def _note_problem(self, model: str, problem: str) -> None:
        log.warning("the fixed prompt of %s: %s", model, problem)
        self.problems[model] = problem

    def note_chat(self, runner, body: dict, timings: dict) -> None:
        if not runner.prompt_launch:
            return
        try:
            self._note_reuse(runner, timings)
            self._remember_chat(runner.prompt_launch, chat_in(body))
        except Exception:
            log.exception("could not look at a chat of %s to find its fixed prompt", runner.name)

    def _note_reuse(self, runner, timings: dict) -> None:
        with self.lock:
            record, runner.restored_prompt = runner.restored_prompt, None
        if record and is_count(timings.get("cache_n")):
            self.files.update(replace(record, reused_tokens=timings["cache_n"]))

    def _remember_chat(self, launch: str, chat: Chat | None) -> None:
        if chat is None:
            return
        with self.lock:
            known = self.chats.pop(launch, [])
            same = [earlier for earlier in known if earlier.marks & chat.marks]
            others = [earlier for earlier in known if not earlier.marks & chat.marks]
            self.chats[launch] = [*others, chat.joined_with(same)][-MOST_CHATS:]
            self.unexamined.add(launch)
            for oldest in list(self.chats)[:-MOST_LAUNCHES]:
                del self.chats[oldest]
                self.unexamined.discard(oldest)

    def tick(self) -> None:
        for runner in self.pool.loaded():
            if runner.prompt_launch in self.unexamined and self.clock() >= self.next_try.get(runner.name, 0.0):
                self._examine(runner)

    def _examine(self, runner) -> None:
        work = PromptWork(runner)
        if not self.pool.begin_prompt_work(runner, work, QUIET_SECONDS):
            return
        launch = runner.prompt_launch
        with self.lock:
            self.unexamined.discard(launch)
            chats = list(self.chats.get(launch, []))
        try:
            if chats:
                self._save_what_is_fixed(runner, work, chats)
                self.problems.pop(runner.name, None)
        except RequestCameFirst:
            self._look_again(launch)
        except CALL_FAILURES as error:
            self._look_again(launch)
            self.next_try[runner.name] = self.clock() + RETRY_SECONDS
            if runner.alive or isinstance(error, TimeoutError):
                self._note_problem(runner.name, f"nothing was saved: {error}")
        finally:
            self.pool.end_prompt_work(runner, work)

    def _look_again(self, launch: str) -> None:
        with self.lock:
            if launch in self.chats:
                self.unexamined.add(launch)

    def _save_what_is_fixed(self, runner, work: PromptWork, chats: list[Chat]) -> None:
        for chat in chats:
            if chat.rendered is None:
                self._render(work, chat)
        text = fixed_text(chats)
        if self._is_saved(runner, chats[-1].head, text) or not text:
            return
        tokens = self._tokens_of(work, text, chats[-1].rendered)
        if len(tokens) < SHORTEST_FIXED_TOKENS:
            return
        self._check_room(runner.plan, len(tokens))
        started = time.monotonic()
        work.post("/completion", {"prompt": tokens, "n_predict": 0, "cache_prompt": False, "id_slot": SLOT, "stream": False},
                  READ_TIMEOUT_SECONDS)
        self._save(runner, work, text, len(tokens), round(time.monotonic() - started, 3))

    def _render(self, work: PromptWork, chat: Chat) -> None:
        said = [letter + secrets.token_hex(SHORTEST_QUOTE_CHARS) for letter in "AB"]
        try:
            rendered = [work.post("/apply-template", {**chat.setup, "messages": [*chat.setup["messages"],
                                                                                 {"role": "user", "content": text}]}).get("prompt")
                        for text in said]
        except PromptProblem as error:
            log.info("a chat's setup could not be rendered, so it is not compared: %s", error)
            rendered = ["", ""]
        if all(isinstance(text, str) for text in rendered) and all(text in prompt for text, prompt in zip(said, rendered)):
            chat.head = common_start(*rendered)
            chat.rendered = rendered[0]
        else:
            chat.rendered = ""

    def _is_saved(self, runner, head: str, text: str) -> bool:
        records = self.files.matching(runner.name, runner.prompt_launch)
        used = next((record for record in records if record.begins(head) and record.text_chars >= len(text) * NEARLY_ALL), None)
        if used and used is not records[0]:
            self.files.update(replace(used, used_at=time.time()))
        return used is not None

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

    def _save(self, runner, work: PromptWork, text: str, tokens: int, read_seconds: float) -> None:
        now = time.time()
        record = SavedPrompt(model=runner.name, model_digest=runner.plan.model.load_digest, launch=runner.prompt_launch,
                             text_sha256=sha256_of(text), text_chars=len(text), tokens=tokens, size=0, sha256="", saved_at=now,
                             used_at=now, read_seconds=read_seconds, save_seconds=0.0)
        partial = self.files.path(record, STATE_SUFFIX + PARTIAL_SUFFIX)
        try:
            partial.parent.chmod(PRIVATE_FOLDER_MODE)
            partial.unlink(missing_ok=True)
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
            raise RequestCameFirst
        try:
            answer = work.post(f"/slots/{SLOT}?action=save", {"filename": file_name}, SAVE_TIMEOUT_SECONDS)
        except (OSError, http.client.HTTPException):
            self.pool.unload_runner(runner, rest=False)
            raise
        finally:
            self.pool.end_prompt_work(runner, work)
        if answer.get("n_saved") != tokens:
            raise PromptProblem(f"the runtime saved {answer.get('n_saved')!r} tokens where the fixed prompt has {tokens}")

    def _publish(self, runner, record: SavedPrompt, partial: Path) -> None:
        with self.files.lock:
            if not runner.alive:
                raise PromptProblem("the model was unloaded before its prompt was saved")
            self.files.publish(record, partial)
        log.info("saved the fixed prompt of %s: %d tokens, %d MB", record.model, record.tokens, record.size // MIB)

    def describe(self) -> dict:
        records = self.files.records()
        return {"limit_mb": self.files.limit_bytes // MIB, "most_files": MOST_FILES, "size_bytes": sum(record.size for record in records),
                "on_for": sorted(runner.name for runner in self.pool.loaded() if runner.prompt_launch),
                "saved": [record.describe() for record in records], "problems": dict(self.problems)}
