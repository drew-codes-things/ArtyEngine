import argparse
import http.client
import ipaddress
import itertools
import json
import logging
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import os
import uuid
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from dataclasses import dataclass
from functools import cached_property, partial
from pathlib import Path
from socketserver import TCPServer
from urllib.parse import parse_qs, urlsplit

from . import VERSION, advisor, gpu, guesstest, layout, modelcards, recipes, remote, runtimetest, streamcalls, suggest, toolcalls, translate, wsl
from .chunked import ChunkedBody, ChunkedBodyError
from .backend import Backend, resolve_backend
from .callers import VoiceCallers
from .capabilities import CapabilityRecord, capability_record, chat_refusal, embedding_refusal
from .cards import listed_card_status
from .carryon import CARRY_ON_FIELD, Route, WaitNotes, asks_to_carry_on, carried_turn
from .compat import CompatRoutes, RelayError, openai_error, runner_refusal
from .config import CONFIG_ENV, Config, listen_address, load_config
from .extras import ExtraError
from .failures import detail_of_a_cut, failure_in, holds_an_error, keys_in, reports_a_failure
from .guestdoor import GuestDoor, NoKey
from .guests import close_door, open_door
from .gguf import GgufError
from .guessahead import Guess
from .hardware import FittedHardware, read_hardware
from .keys import OWNER, KeyLimitReached, KeyRing, presented_key
from .logs import DEFAULT_LINES, LOG_FORMAT, MOST_LINES, NotForTheApi, RecentLog, RecentLogReader
from .model_settings import LOADS_WITH
from .names import NameBook, NameTaken, cleaned_label, new_local_name
from .naming import DerivedName, derive_model_name, derive_name, names_a_restricted_word
from .processor import cpu_load_choice, read_processor, summary
from .promptdisk import ANY_CALLER, MarkedPart, marked_part
from .pull import HF_HOSTS, HF_NAME_FORM, Puller, PullError, load_short_names
from .runner import UNRESTRICTED, CutAnswer, LoadError, LoadTestRefused, Runner, RunnerGone, RunnerPool, WorkersDown, parse_keep_alive
from .runtime import SERVER, locate_binary
from .scrub import line_to_show, message_to_log
from .store import ModelName, ModelNotFound, ModelStore, NotOwned, TemplateDonors, iso_time, parse_name, roots_in_older_layout
from .tuning import DEFAULT_TOTAL_SECONDS, DEFAULT_TRY_SECONDS, Limits
from .turns import BACKGROUND, INTERIM_ANSWER, VOICE, ClientWatch, Preempted, Turn, TurnQueue, TurnRefused, kind_of, open_stoppable
from .warm import WarmKeeper

log = logging.getLogger("arty-engine")

SETTINGS_ERRORS = (OSError, ValueError, LookupError, TypeError)
UPSTREAM_TIMEOUT_SECONDS = 3600
TRAINER_BUSY_TIMEOUT_SECONDS = 180
TRAINER_DONE_TIMEOUT_SECONDS = 5
MAX_BODY_BYTES = 256 * 1024 * 1024
FAR_FUTURE = "2318-08-18T00:00:00Z"
BLOBS_PREFIX = "/api/blobs/"
NOT_IMPLEMENTED = 501
ATTEMPTS_WHEN_A_RUNNER_DIES = 2
ENGINE_RELEASE_FOLDER = re.compile(r"runtime-[A-Za-z0-9.]+(?:-[A-Za-z0-9.]+)*?-(?:linux|windows)-[A-Za-z0-9.-]+")
EXTERNAL_RUNTIME = "external"
PROXY_HEADERS = ("via", "x-real-ip")
LOCAL_HOSTNAMES = ("localhost", "127.0.0.1", "::1")
SUCCESS = {"status": "success"}
LISTEN_BACKLOG = 1024
PATHS_WITHOUT_A_KEY = ("/", "/health")
MANAGING_PATHS = ("/api/delete", "/api/pull", "/api/create", "/api/copy", "/api/rename", "/api/load-test",
                  "/api/guess-test", "/api/tune", "/api/logs", "/api/extra-runtimes", modelcards.ROUTE)
KEY_NEEDED = "an API key is needed: send a valid one as Authorization: Bearer <key> or x-api-key"
LAST_ANSWERS_SECONDS = 2
MOST_LOG_FOLLOWERS = 8
LOG_POLL_SECONDS = 0.5
QUIET_LOG_SECONDS = 15


class ApiError(Exception):
    def __init__(self, status: int, message: str, retry_after: int | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.retry_after = retry_after


class RunnerUnreachable(ApiError, RunnerGone):
    pass


class ReplyCut(ApiError, CutAnswer):
    pass


class TrainerClient:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def _post(self, path: str, request_id: str, timeout: int) -> dict:
        request = urllib.request.Request(f"{self.base_url}{path}", data=json.dumps({"id": request_id}).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read() or b"{}")

    def busy(self, request_id: str) -> None:
        if not self.base_url:
            return
        try:
            answer = self._post("/busy", request_id, TRAINER_BUSY_TIMEOUT_SECONDS)
        except (urllib.error.URLError, OSError, ValueError) as error:
            log.warning("trainer controller unreachable, going ahead anyway: %s", error)
            return
        if answer.get("waited_seconds", 0) > 1:
            log.info("waited %.1f s for training to hand the GPU back", answer["waited_seconds"])

    def done(self, request_id: str) -> None:
        if not self.base_url:
            return
        try:
            self._post("/done", request_id, TRAINER_DONE_TIMEOUT_SECONDS)
        except (urllib.error.URLError, OSError, ValueError) as error:
            log.warning("couldn't tell the trainer controller a request finished: %s", error)


class EngineServer(ThreadingHTTPServer):
    request_queue_size = LISTEN_BACKLOG


class OpenAnswers:
    def __init__(self):
        self.changed = threading.Condition()
        self.count = 0

    @contextmanager
    def counted(self):
        with self.changed:
            self.count += 1
        try:
            yield
        finally:
            with self.changed:
                self.count -= 1
                self.changed.notify_all()

    def wait_until_sent(self, seconds: float) -> None:
        with self.changed:
            self.changed.wait_for(lambda: self.count == 0, timeout=seconds)


def address_error(address: tuple[str, int]) -> Exception | None:
    server = EngineServer(address, BaseHTTPRequestHandler, bind_and_activate=False)
    try:
        TCPServer.server_bind(server)
    except SETTINGS_ERRORS as error:
        return error
    finally:
        server.server_close()
    return None


class Engine:
    def __init__(self, config: Config, pool: RunnerPool | None = None, store: ModelStore | None = None,
                 backend: Backend | None = None):
        self.config = config
        self.store = store or ModelStore(config.roots)
        self.pool = pool or RunnerPool(config, self.store, backend=backend)
        self.trainer = TrainerClient(config.trainer_url)
        self.keep_free_bytes = config.pull_keep_free_mb * gpu.MIB
        short_names = read_short_names(config.short_names_file)
        self.puller = Puller(config.roots[0], config.pull_rate_bytes, short_names=short_names, store=self.store,
                             keep_free_bytes=self.keep_free_bytes, engine_listen=config.listen)
        self.puller.after_install = self.name_pulled
        self.names = NameBook(Path(config.state_dir), config.alias_targets())
        self.pool.resolve_name = self.resolved_name
        self.pool.prompts.sweep()
        self.turns = TurnQueue(self.pool, config.queue_limit, config.background_wait_seconds, config.stop_background_for_urgent,
                               longest_carried_wait=config.carry_on_wait_seconds)
        self.pool.queued = self.turns.queued
        self.pool.swap_began = self.turns.review
        self.pool.load_needed = self.turns.load_needed
        self.guests = GuestDoor(config.guests)
        self.voice_callers = VoiceCallers(config.voice_callers, config.owner_key_file)
        self.pull_lock = threading.Lock()
        self.listing_lock = threading.Lock()
        self.leak_lock = threading.Lock()
        self.replies_with_leaks: Counter[str] = Counter()
        self.internal_names = {parse_name(name).display for name in config.internal_models}
        self.remotes = remote.Remotes(config.remote_models)
        self.warm = WarmKeeper(self.pool, self.store)
        self.open_answers = OpenAnswers()
        self.recent_log = RecentLog()
        self.keys = KeyRing(config.keys)
        self.log_followers = threading.BoundedSemaphore(MOST_LOG_FOLLOWERS)

    @cached_property
    def hardware(self) -> FittedHardware:
        return read_hardware(self.config, self.pool.backend)

    @contextmanager
    def leak_signs_reported(self, model_name: str, splitter: translate.LeakSplitter | None):
        try:
            yield
        except Preempted:
            raise
        except Exception:
            self.report_leak_signs(model_name, splitter)
            raise
        self.report_leak_signs(model_name, splitter)

    def report_leak_signs(self, model_name: str, splitter: translate.LeakSplitter | None) -> None:
        if splitter is None:
            return
        if splitter.leaks_caught:
            with self.leak_lock:
                self.replies_with_leaks[model_name] += 1
                replies_so_far = self.replies_with_leaks[model_name]
            moved = "; ".join(f"{rule}: {moves} move(s), {characters} characters"
                              for rule, (moves, characters) in splitter.leaks_by_rule().items())
            log.info("leak caught: %s wrote reasoning into its answer with no reasoning from the runner; moved to thinking: %s "
                     "(%d replies of %s with a caught leak since the engine started)", model_name, moved, replies_so_far,
                     model_name)
        report_late_signs(model_name, splitter)

    def refresh_loaded_record(self, name: str) -> None:
        try:
            model = self.store.get(name)
        except (ModelNotFound, GgufError, OSError, ValueError, RecursionError) as error:
            log.warning("pulled %s, but its record could not be read to update the loaded copy: %s", name, error)
            return
        self.pool.refresh_record(model)

    def resolved_name(self, name):
        if not isinstance(name, str) or not name or remote.is_remote_name(name):
            return name
        try:
            display = parse_name(name).display
        except ModelNotFound:
            return name
        return self.names.resolved(display)

    def is_internal(self, display: str) -> bool:
        return display in self.internal_names or any(self.names.resolved(name) == display for name in self.internal_names)

    def listed_models(self) -> list:
        aliases = self.names.aliases()
        return [model for model in self.store.models() if not self.is_internal(model.name) and model.name not in aliases]

    def label_for(self, model) -> str:
        return self.names.label(model.name) or derive_model_name(model, self.config.restricted_words).label

    def is_restricted(self, model) -> bool:
        return self._is_name_restricted(model.name, derive_model_name(model, self.config.restricted_words))

    def is_listed_name_restricted(self, name: str, source: str) -> bool:
        return self._is_name_restricted(name, derive_name({}, source=source, restricted_words=self.config.restricted_words))

    def _is_name_restricted(self, name: str, derived: DerivedName) -> bool:
        chosen = self.names.restricted_choice(name)
        if chosen is not None:
            return chosen
        return names_a_restricted_word(f"{name} {self.names.label(name)}", self.config.restricted_words) or derived.restricted

    def naming_of(self, model) -> dict:
        if remote.is_remote(model):
            return {}
        return {"label": self.label_for(model), **({"restricted": True} if self.is_restricted(model) else {})}

    def list_entry(self, model, donors: TemplateDonors) -> dict:
        return {**model.describe(), **self.naming_of(model), **self.shown_record(model, donors)}

    def loaded_entry(self, runner: Runner, donors: TemplateDonors) -> dict:
        return {**ps_entry(runner), **self.shown_record(runner.plan.model, donors)}

    def loaded_entries(self) -> list[dict]:
        return loaded_list_entries(self.pool.loaded(), partial(self.loaded_entry, donors=TemplateDonors(self.store)))

    def record_of(self, model, donors: TemplateDonors | None = None) -> CapabilityRecord | None:
        if not self.config.capability_records or remote.is_remote(model):
            return None
        return capability_record(self.store, model, donors)

    def shown_record(self, model, donors: TemplateDonors | None = None) -> dict:
        record = self.record_of(model, donors)
        return {"capability_record": record.describe()} if record else {}

    def refuse_unserved_chat(self, model, request: dict) -> list[str] | None:
        record = self.record_of(model)
        if record is None:
            return None
        refusal = chat_refusal(model, record, request)
        if refusal:
            raise translate.RequestError(refusal)
        return record.chat_capabilities(model.capabilities)

    def refuse_unserved_embedding(self, model) -> None:
        record = self.record_of(model)
        refusal = embedding_refusal(model, record) if record else ""
        if refusal:
            raise translate.RequestError(refusal)

    def is_installed(self, name: str) -> bool:
        parsed = parse_name(name)
        return any(parsed.manifest_path(root).is_file() for root in self.store.roots)

    def name_pulled(self, target: ModelName, progress) -> None:
        if target.host not in HF_HOSTS or not target.manifest_path(self.store.own_root).is_file():
            return
        derived = self._derived_name(target)
        new = parse_name(self.names.free_name(derived.short, self.is_installed, self.config.named_models())).display
        self._move_manifest(target.display, new, None)
        progress({"status": f"serving {target.display} as {new} ({derived.label}); {target.display} still answers"})

    def _derived_name(self, target: ModelName):
        try:
            return derive_model_name(self.store.get(target.display), self.config.restricted_words)
        except (ModelNotFound, GgufError, OSError, ValueError, RecursionError) as error:
            log.warning("%s can't be read (%s), so its short name comes from its file and download names only",
                        target.display, error)
        return derive_model_name(UnreadModel(read_json_file(target.manifest_path(self.store.own_root))),
                                 self.config.restricted_words)

    def _move_manifest(self, old: str, new: str, label: str | None) -> None:
        path = self.store.owned_manifest(old)
        moved_to = parse_name(new).manifest_path(self.store.own_root)
        if self.is_installed(new):
            raise NameTaken(f"{new} is already a model here; nothing was overwritten")
        self.pool.unload(old)
        self.pool.prompts.forget(old)
        moved_to.parent.mkdir(parents=True, exist_ok=True)
        os.link(path, moved_to)
        path.unlink()
        self.store.prune_empty_folders(self.store.own_root, path.parent)
        self.names.record_rename(old, new, label)

    def rename(self, name, new_name, label, restricted=None, from_this_machine: bool = True) -> dict:
        if not isinstance(name, str) or not name:
            raise ApiError(400, "model is required: the model to rename")
        if remote.is_remote_name(name):
            raise ApiError(400, f"{name} comes from a remote server and keeps the name it has there")
        if restricted is not None and not isinstance(restricted, bool):
            raise ApiError(400, "restricted must be true or false")
        try:
            label = None if label is None else cleaned_label(label)
        except ValueError as error:
            raise ApiError(400, str(error)) from error
        try:
            current = parse_name(self.resolved_name(name)).display
            self.store.owned_manifest(current)
        except ModelNotFound as error:
            raise ApiError(404, f"model '{name}' not found") from error
        except NotOwned as error:
            raise ApiError(405, str(error)) from error
        wanted = current if new_name in (None, "") else self._new_name(new_name, current, from_this_machine)
        if wanted == current and label is not None:
            self.names.record_label(current, label)
        elif wanted != current:
            try:
                self._move_manifest(current, wanted, label)
            except NameTaken as error:
                raise ApiError(409, str(error)) from error
        if restricted is not None:
            self.names.record_restricted(wanted, restricted)
        model = self.store.get(wanted)
        return {"status": "success", "model": wanted, "label": self.label_for(model), "restricted": self.is_restricted(model),
                "old_names": sorted(old for old, target in self.names.aliases().items() if target == wanted),
                "config_still_names": self.settings_naming(current) if wanted != current else []}

    def _new_name(self, new_name, current: str, from_this_machine: bool) -> str:
        if remote.is_remote_name(new_name):
            raise ApiError(400, f"{new_name} is a remote name; names starting with {remote.REMOTE_PREFIX} belong to remote_models")
        try:
            wanted = new_local_name(new_name).display
        except ValueError as error:
            raise ApiError(400, str(error)) from error
        if wanted in self.names.configured:
            raise ApiError(409, f"{wanted} is an old name in model_aliases in the engine config; take it out there first")
        if self.names.is_alias(wanted) and self.names.resolved(wanted) != current:
            raise ApiError(409, f"{wanted} is an old name of {self.names.resolved(wanted)}; pick another name")
        if not from_this_machine and wanted in self.config.named_models():
            raise ApiError(403, f"{wanted} is named in the engine config, so only a rename run on the engine's own machine "
                                "can take it")
        return wanted

    def settings_naming(self, old: str) -> list[str]:
        settings = {"model_settings": list(self.config.model_settings), "speculative": list(self.config.speculative),
                    "extra_args": list(self.config.extra_args), "internal_models": list(self.config.internal_models),
                    "thinking_leakers": list(self.config.thinking_leakers),
                    "main_model": list(filter(None, [self.config.main_model]))}
        drafts = [f"speculative.{model}.draft: {values.get('draft')}" for model, values in self.config.speculative.items()
                  if isinstance(values, dict) and names_model(values.get("draft"), old)]
        beside = [f"model_settings.{model}.{LOADS_WITH}: {listed}" for model, values in self.config.model_settings.items()
                  for listed in values.get(LOADS_WITH, []) if names_model(listed, old)]
        open_to_guests = [f"guests.models: {listed}" for listed in self.config.guests.get("models", []) if names_model(listed, old)]
        allowed = [f"api_keys.{key.name}.models: {listed}" for key in self.config.keys for listed in key.models
                   if names_model(listed, old)]
        return [f"{setting}: {listed}" for setting, names in settings.items() for listed in names if names_model(listed, old)] \
            + drafts + beside + allowed + open_to_guests

    def is_internal_name(self, name: str) -> bool:
        return self.is_internal(self.resolved_name(name))

    def model(self, name) -> object:
        if not isinstance(name, str) or not name:
            raise ApiError(400, "model is required")
        if remote.is_remote_name(name):
            return self.remotes.model(name)
        try:
            model = self.store.get(self.resolved_name(name))
        except ModelNotFound as error:
            raise ApiError(404, f"model '{name}' not found") from error
        except (GgufError, OSError, ValueError, RecursionError) as error:
            raise ApiError(500, f"couldn't read {name}: {error!s:.300}") from error
        return model

    def runnable_model(self, name):
        model = self.model(name)
        if not model.runnable:
            raise ApiError(501, model.unrunnable_reason)
        return model

    def keep_alive(self, request: dict, model) -> float | None:
        asked = request.get("keep_alive")
        if asked is None or asked == "":
            asked = self.pool.idle_setting(model.name)
        try:
            return parse_keep_alive(asked, self.config.default_keep_alive)
        except ValueError as error:
            raise ApiError(400, str(error)) from error

    def _runner_for(self, model, options: dict, cpu_only: bool, load_options: dict, prefer_loaded: bool, caller: str, holder: str,
                    without_measured: bool):
        borrowed = self.pool.borrow(model.name) if prefer_loaded else None
        if borrowed:
            return borrowed, 0.0
        try:
            return self.pool.acquire(model, options.get("num_ctx"), cpu_only, load_options, caller, holder, without_measured)
        except WorkersDown as error:
            raise ApiError(503, str(error)) from error
        except LoadError as error:
            raise ApiError(500, str(error)) from error

    @staticmethod
    def _answered(work, runner: Runner, load_seconds: float):
        try:
            return work(runner, load_seconds)
        except Exception as error:
            if runner.cancelled:
                raise ApiError(503, f"{runner.name} was unloaded before this answer was done, so the answer was cancelled") from error
            raise

    @contextmanager
    def turn_held(self, turn: Turn | None, name: str):
        if turn is None:
            with self.turns.without_a_slot():
                yield
            return
        try:
            self.turns.enter(turn, name)
        except TurnRefused as error:
            raise ApiError(error.status, str(error), error.retry_after) from error
        try:
            yield
        finally:
            self.turns.leave(turn)

    def with_runner(self, model, options: dict, keep_alive, work, prefer_loaded: bool = False, turn: Turn | None = None,
                    holder: str = UNRESTRICTED, caller: str = ANY_CALLER):
        while True:
            try:
                with self.turn_held(turn, model.name):
                    if turn is not None and turn.waited:
                        model = self.model(model.name)
                    return self._with_admitted_runner(model, options, keep_alive, work, prefer_loaded, turn, holder, caller)
            except Preempted:
                if turn is None or turn.carried is None:
                    raise
                turn.line_up_again()

    def _with_admitted_runner(self, model, options: dict, keep_alive, work, prefer_loaded: bool, turn: Turn | None, holder: str,
                              caller: str):
        cpu_only = options.get("num_gpu") == 0
        load_options = translate.load_settings(options)
        without_measured = False
        request_id = uuid.uuid4().hex
        if not cpu_only:
            self.trainer.busy(request_id)
        try:
            for attempt in range(1, ATTEMPTS_WHEN_A_RUNNER_DIES + 1):
                runner, load_seconds = self._runner_for(model, options, cpu_only, load_options, prefer_loaded, caller, holder,
                                                         without_measured)
                self.pool.note_keep_alive(runner, keep_alive, holder)
                asking_again = False
                try:
                    if turn is not None:
                        self.turns.start(turn)
                    with self.pool.asked_by(runner, holder, turn.ended_early if turn else None):
                        return self._answered(work, runner, load_seconds)
                except RunnerGone:
                    dropped = self.pool.drop_if_dead(runner)
                    if not dropped or attempt == ATTEMPTS_WHEN_A_RUNNER_DIES:
                        if dropped:
                            log.warning("the fresh model runner for %s died too; answering with the error rather than asking "
                                        "a third time", model.name)
                        raise
                    log.warning("asking %s again on a freshly loaded runner, once only: if this request is what crashed the "
                                "runtime, it crashes the fresh runner too and then gets the error", model.name)
                    asking_again, without_measured = True, runner.died_for_a_restricted_key
                finally:
                    if turn is not None and not asking_again:
                        self.turns.leave(turn)
                    self.pool.release(runner, keep_alive)
        finally:
            if not cpu_only:
                self.trainer.done(request_id)


def open_upstream(url: str, body: dict, headers: dict | None, timeout: int, turn: Turn | None):
    data, headers = json.dumps(body).encode(), headers or {"Content-Type": "application/json"}
    if turn is not None and turn.stoppable:
        return open_stoppable(url, data, headers, turn, timeout)
    return urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers, method="POST"), timeout=timeout)


def runner_address(runner: Runner, route: str) -> str:
    if refusal := runner.refusal_of(route):
        raise ApiError(NOT_IMPLEMENTED, refusal)
    return f"{runner.base_url}{route}"


def post_json(url: str, body: dict, timeout: int = UPSTREAM_TIMEOUT_SECONDS, headers: dict | None = None,
              turn: Turn | None = None) -> dict:
    try:
        with open_upstream(url, body, headers, timeout, turn) as response:
            answer = json.loads(response.read())
    except urllib.error.HTTPError as error:
        raise ApiError(*runner_refusal(error, headers)) from error
    except (OSError, http.client.HTTPException) as error:
        raise RunnerUnreachable(500, f"the model runner stopped answering{detail_of_a_cut(error)}") from error
    except ValueError as error:
        raise ReplyCut(500, "the model runner answered with something other than JSON") from error
    if reports_a_failure(answer):
        failure = failure_in(answer, keys_in(headers))
        raise ApiError(failure.status, failure.message)
    return answer


def stream_events(url: str, body: dict, headers: dict | None = None, turn: Turn | None = None):
    try:
        response = open_upstream(url, body, headers, UPSTREAM_TIMEOUT_SECONDS, turn)
    except urllib.error.HTTPError as error:
        raise ApiError(*runner_refusal(error, headers)) from error
    except (urllib.error.URLError, OSError) as error:
        raise RunnerUnreachable(500, f"the model runner stopped answering: {error}") from error
    with response:
        events = remote.EventStream(response)
        try:
            for event in events:
                if holds_an_error(event):
                    failure = failure_in(event, keys_in(headers))
                    raise ReplyCut(failure.status, failure.message)
                if turn is not None and turn.stopped and not events.ended:
                    raise Preempted()
                yield event
        except (OSError, http.client.HTTPException) as error:
            raise stream_cut(events, detail_of_a_cut(error)) from error
        if not events.ended:
            raise stream_cut(events, "")


def stream_cut(events: remote.EventStream, detail: str) -> ApiError:
    if not events.received:
        return RunnerUnreachable(500, f"the model runner closed its answer before sending anything{detail}")
    return ReplyCut(500, f"the model runner's answer stopped before its end{detail}")


@dataclass(frozen=True)
class RunnerChat:
    base_url: str
    headers: dict | None = None
    turn: Turn | None = None
    guess: Guess = Guess()
    route: Route | None = None
    noted: Callable = lambda reply: reply
    events_noted: Callable = lambda events: events

    @property
    def url(self) -> str:
        return f"{self.base_url}/v1/chat/completions"

    def post(self, body: dict) -> dict:
        if self.route:
            return self.noted(self.turn.carried.post(self.route, {**body, **self.guess.fields_for(body)}))
        return self.noted(post_json(self.url, {**body, **self.guess.fields_for(body)}, headers=self.headers, turn=self.turn))

    def stream(self, body: dict):
        if self.route:
            return self.events_noted(self.turn.carried.stream(self.route, {**body, **self.guess.fields_for(body)}))
        return self.events_noted(stream_events(self.url, {**body, **self.guess.fields_for(body)}, self.headers, self.turn))


def runtime_release_name(binary: str) -> str:
    folder = Path(binary).resolve().parent.name
    return folder if ENGINE_RELEASE_FOLDER.fullmatch(folder) else EXTERNAL_RUNTIME


def processor_entry(runner: Runner) -> dict:
    threads = runner.plan.run.get("threads")
    return {**runner.plan.thread_choice.describe(), "threads": threads,
            "prompt_threads": runner.plan.run.get("prompt_threads", threads), "cpu_library": runner.cpu_library or None}


def ps_entry(runner: Runner) -> dict:
    model = runner.plan.model
    measured = runner.vram_mb()
    size = runner.estimate_mb * gpu.MIB
    expires = (datetime.fromtimestamp(runner.expires_wall, tz=timezone.utc) if runner.expires_wall else None)
    return {"name": model.name, "model": model.name, "size": max(size, measured * gpu.MIB), "digest": model.digest, "details": model.details,
            "expires_at": iso_time(expires) if expires else FAR_FUTURE, "size_vram": measured * gpu.MIB if measured else size,
            "context_length": runner.plan.ctx, "context_origin": runner.plan.ctx_origin,
            "context_free_mb": runner.plan.ctx_free_mb, "context_placement": runner.plan.ctx_placement,
            "context_note": runner.plan.ctx_note, "speculative": runner.plan.guessing.draft or runner.plan.guessing.spec_type or "",
            "rpc_workers": [{"label": worker.label, "address": worker.address} for worker in runner.plan.workers],
            "runtime": runner.plan.runtime_name, "runtime_release": runtime_release_name(runner.plan.runtime.runner_binary),
            "processor": processor_entry(runner),
            "load_mode": {"mode": runner.plan.run.get("load_mode"), "why": runner.plan.load_choice.why},
            "slots": runner.slots, "slots_note": runner.plan.slots_note,
            "tuned": runner.plan.tuned.describe(), "split_note": runner.plan.split_note,
            "expert_cache_note": runner.plan.expert_cache_note,
            "load_seconds": round(runner.load_seconds, 3), "guess_ahead": runner.plan.guess.describe()}


def built_one_by_one(items: list, name_of, build, listing: str) -> list[dict]:
    entries = []
    for item in items:
        try:
            entries.append(build(item))
        except Exception as error:
            log.warning("left %s out of the %s: %s", name_of(item), listing, error)
    return entries


def model_list_entries(models: list, entry_of=lambda model: model.describe()) -> list[dict]:
    return built_one_by_one(models, lambda model: model.name, entry_of, "model list")


def loaded_list_entries(runners: list, entry_of=ps_entry) -> list[dict]:
    return built_one_by_one(runners, lambda runner: runner.plan.model.name, entry_of, "loaded model list")


def hostname_of(authority: str) -> str:
    try:
        return (urlsplit(f"//{authority}").hostname or "").lower()
    except ValueError:
        return ""


def origin_hostname(origin: str) -> str:
    try:
        return (urlsplit(origin).hostname or "").lower()
    except ValueError:
        return ""


def is_this_machine(address: str) -> bool:
    try:
        parsed = ipaddress.ip_address(address)
    except ValueError:
        return False
    return (getattr(parsed, "ipv4_mapped", None) or parsed).is_loopback


def came_through_a_proxy(header_names) -> bool:
    return any("forwarded" in name.lower() or name.lower() in PROXY_HEADERS for name in header_names)


def listens_on_loopback(listen: str) -> bool:
    hostname = hostname_of(listen)
    return hostname in LOCAL_HOSTNAMES or hostname.startswith("127.")


def lowered(names: list) -> set[str]:
    return {str(name).lower() for name in names}


def refusal_for(config: Config, host: str | None, origin: str | None, listen: str = "") -> str:
    if origin is not None:
        hostname = origin_hostname(origin)
        if hostname not in LOCAL_HOSTNAMES and hostname not in lowered(config.allowed_origins):
            return f"requests from the web page at {origin} are not allowed (allowed_origins)"
    if host is not None and listens_on_loopback(listen or config.listen):
        hostname = hostname_of(host)
        if hostname not in LOCAL_HOSTNAMES and hostname not in lowered(config.allowed_hosts):
            return f"requests for host {host} are not allowed (allowed_hosts)"
    return ""


def make_handler(engine: Engine):
    class Handler(CompatRoutes, BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = f"arty-engine/{VERSION}"
        engine = None

        def _path_without_query(self) -> str:
            return getattr(self, "path", "").partition("?")[0]

        def log_request(self, code="-", size="-"):
            log.debug("%s %s: %d", self.command, self._path_without_query(), code)

        def log_error(self, format, *args):
            log.debug("a request could not be read or was not finished in time")

        def _send_json(self, status: int, payload: dict, retry_after: int | None = None) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Connection", "close")
            self.send_header("Content-Type", "application/json; charset=utf-8")
            if retry_after is not None:
                self.send_header("Retry-After", str(retry_after))
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _start_stream(self) -> None:
            if self._streaming:
                return
            self.send_response(200)
            self.send_header("Connection", "close")
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self._streaming = True

        def _stream_line(self, payload: dict) -> None:
            if self._is_sent_already():
                return
            data = json.dumps(payload).encode() + b"\n"
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

        def _end_stream(self) -> None:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

        def _turn(self, request: dict, may_stop: bool = True, carries: bool = False) -> Turn:
            kind, carries_on = self._kind_allowed(kind_of(request)), asks_to_carry_on(request)
            if carries_on and not carries:
                raise translate.RequestError(f"{CARRY_ON_FIELD} works for /api/chat, /api/generate and /v1/chat/completions only, "
                                             "not for a raw prompt")
            gone = ClientWatch(self.connection, self._begin_answer).gone
            return carried_turn(kind, gone) if carries_on and kind == BACKGROUND else Turn(kind, gone, may_stop)

        def _begin_answer(self) -> None:
            if self._streaming:
                self._write_chunk(b"\n")
                return
            if self.request_version != "HTTP/1.0":
                self.connection.sendall(INTERIM_ANSWER)
                return
            self.connection.sendall(self.protocol_version.encode())
            self.protocol_version = ""

        def _kind_allowed(self, asked: str) -> str:
            if asked != VOICE or self.key is OWNER or engine.voice_callers.allow(
                    self.client_address[0], came_through_a_proxy(self.headers), self.headers.get("Authorization")):
                return asked
            log.info("%s asked for %s without leave to; its request counts as %s", self.client_address[0], VOICE, BACKGROUND)
            return BACKGROUND

        def _body(self) -> dict:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError as error:
                raise ApiError(400, "Content-Length must be a number") from error
            if length < 0:
                raise ApiError(400, "Content-Length can't be negative")
            if length > MAX_BODY_BYTES:
                raise ApiError(413, "request body too large")
            raw = self.rfile.read(length) if length else b""
            if not raw:
                return {}
            try:
                body = json.loads(raw)
            except RecursionError as error:
                raise ApiError(400, "invalid JSON: nested too deeply") from error
            except ValueError as error:
                raise ApiError(400, f"invalid JSON: {error}") from error
            if not isinstance(body, dict):
                raise ApiError(400, "the request body must be a JSON object")
            return body

        def _dispatch(self, routes: dict) -> None:
            with engine.open_answers.counted():
                self._answer(routes)

        def _refusal(self, listen: str = "") -> str:
            return refusal_for(engine.config, self.headers.get("Host"), self.headers.get("Origin"), listen)

        def _answer(self, routes: dict) -> None:
            self._streaming = False
            self._events = False
            self._pieces_sent = self._pieces_to_skip = 0
            self.close_connection = True
            path = urlsplit(self.path).path.rstrip("/") or "/"
            handler = routes.get(path) or prefix_route(routes, path)
            try:
                refusal = self._refusal()
                if refusal:
                    log.warning("refused %s %s (allowed_hosts, allowed_origins): %s", self.command, path, NotForTheApi(refusal))
                    raise ApiError(403, refusal)
                with self._key_in_use(path):
                    if handler is None:
                        raise ApiError(404, f"no route {self.command} {path}")
                    handler()
            except ApiError as error:
                self._fail(error.status, error.message, error.retry_after)
            except KeyLimitReached as error:
                self._fail(429, str(error))
            except translate.RequestError as error:
                self._fail(400, str(error))
            except TurnRefused as error:
                self._fail(error.status, str(error), error.retry_after)
            except (RelayError, recipes.RecipeError) as error:
                self._fail(error.status, str(error))
            except ModelNotFound as error:
                self._fail(400, str(error))
            except remote.RemoteError as error:
                log.warning("%s %s: %s", self.command, path, message_to_log(error.message))
                self._fail(error.status, error.message)
            except (BrokenPipeError, ConnectionResetError):
                log.info("client went away during %s %s", self.command, path)
            except Preempted as error:
                self._fail(503, str(error))
            except Exception as error:
                log.exception("%s %s failed", self.command, path)
                self._fail(500, f"engine error: {error}")

        def _key_in_use(self, path: str):
            self.key = None
            if not engine.keys.keys or path in PATHS_WITHOUT_A_KEY:
                return nullcontext()
            given = presented_key(self.headers)
            key = OWNER if engine.voice_callers.is_owner(given) else engine.keys.find(given)
            if key is None:
                log.warning("refused %s %s from %s: no valid API key", self.command, path, self.client_address[0])
                raise ApiError(401, KEY_NEEDED)
            if not key.manage and (path in MANAGING_PATHS or path.startswith(BLOBS_PREFIX)):
                raise ApiError(403, f"the key {key.name} may not do {path}; that needs a key with manage")
            self.key = key
            return nullcontext() if key is OWNER else engine.keys.in_use(key)

        def _fail(self, status: int, message: str, retry_after: int | None = None) -> None:
            if self._streaming:
                self._pieces_to_skip = 0
                try:
                    if self._events:
                        self._event(openai_error(status, message))
                    else:
                        self._stream_line({"error": message})
                    self._end_stream()
                except OSError:
                    pass
                return
            try:
                self._send_json(status, openai_error(status, message) if self._wants_openai_errors() else {"error": message},
                                retry_after)
            except (BrokenPipeError, ConnectionResetError):
                log.info("client went away before the %d answer to %s %s", status, self.command, self._path_without_query())

        def do_GET(self):
            self._dispatch({"/": self.root, "/api/tags": self.tags, "/api/ps": self.ps, "/api/version": self.version,
                            "/api/workers": self.workers, "/api/status": self.status, "/api/gpu-layout": self.gpu_layout,
                            "/api/logs": self.logs, "/api/extra-runtimes": self.extra_runtimes, modelcards.ROUTE: self.model_cards,
                            "/v1/models": self.v1_models,
                            "/v1/models/": self.v1_model, "/props": self.props, "/slots": self.slots, "/metrics": self.metrics,
                            "/lora-adapters": self.lora_adapters, "/health": self.health})

        def do_HEAD(self):
            self.close_connection = True
            self.send_response(self._head_status(urlsplit(self.path).path))
            self.send_header("Connection", "close")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _head_status(self, path: str) -> int:
            refusal = self._refusal()
            if refusal:
                log.warning("refused HEAD %s (allowed_hosts, allowed_origins): %s", path, NotForTheApi(refusal))
                return 403
            try:
                with self._key_in_use(path):
                    found = not path.startswith(BLOBS_PREFIX) or recipes.has_blob(engine.store, path[len(BLOBS_PREFIX):])
                    return 200 if found else 404
            except ApiError as error:
                return error.status
            except KeyLimitReached:
                return 429

        def do_POST(self):
            self._dispatch({"/api/chat": self.chat, "/api/generate": self.generate, "/api/show": self.show, "/api/embed": self.embed,
                            "/api/embeddings": self.embeddings, "/api/pull": self.pull, "/api/tags": self.tags, "/api/ps": self.ps,
                            "/api/create": self.create, "/api/copy": self.copy, "/api/push": self.not_in_engine,
                            "/api/formats": self.formats, "/api/suggest": self.suggest,
                            "/api/rename": self.rename, "/api/load-test": self.load_test, "/api/guess-test": self.guess_test,
                            "/api/tune": self.tune, "/api/extra-runtimes": self.change_extra_runtimes,
                            modelcards.ROUTE: self.choose_model_card,
                            BLOBS_PREFIX: self.blob, "/v1/chat/completions": self.v1_chat, "/v1/completions": self.v1_completions,
                            "/v1/embeddings": self.v1_embeddings, "/v1/rerank": self.rerank, "/rerank": self.rerank,
                            "/tokenize": self.tokenize, "/detokenize": self.detokenize, "/apply-template": self.apply_template,
                            "/infill": self.infill, "/slots/": self.slot_action, "/lora-adapters": self.lora_adapters,
                            "/completion": self.native_completion, "/v1/responses": self.v1_responses, "/v1/messages": self.v1_messages,
                            "/v1/messages/count_tokens": self.v1_count_tokens})

        def do_DELETE(self):
            self._dispatch({"/api/delete": self.delete})

        def root(self):
            data = b"Arty engine is running"
            self.send_response(200)
            self.send_header("Connection", "close")
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def version(self):
            self._send_json(200, {"version": VERSION, "carries_on": True})

        def tags(self):
            entry_of = partial(engine.list_entry, donors=TemplateDonors(engine.store))
            self._send_json(200, {"models": model_list_entries(engine.listed_models() + engine.remotes.models(), entry_of)})

        def ps(self):
            self._send_json(200, {"models": engine.loaded_entries()})

        def workers(self):
            self._send_json(200, {"workers": engine.pool.workers_status()})

        def status(self):
            backend, card = engine.pool.backend, engine.pool.memory()
            self._send_json(200, {"version": VERSION, "gpu_backend": backend.name,
                                  "hardware": engine.hardware.describe(backend, card, engine.pool.ram()),
                                  "runtime_release": runtime_release_name(engine.pool.config.runner_binary),
                                  **budget_status(engine), "card": card_status(card),
                                  "cards": [listed_card_status(listed) for listed in engine.pool.cards()],
                                  "processor": {**engine.pool.processor.describe(),
                                                **cpu_load_choice(engine.pool.processor, engine.pool.config.runner_binary).describe()},
                                  "loaded": engine.loaded_entries(), "workers": engine.pool.workers_status(),
                                  "queue": engine.turns.status(), "guests": {"door": engine.guests.describe(), "answers": engine.turns.carried_answers()},
                                  "load_times": engine.pool.records.describe(), "main_model": engine.warm.status(),
                                  "saved_prompts": engine.pool.prompts.describe(), "guess_ahead": engine.pool.guesses.describe(),
                                  "tuning": engine.pool.tuning.describe(), **self._chosen_cards(), **self._cards_asked_for()})

        def gpu_layout(self):
            self._send_json(200, layout.suggest(engine))

        def _chosen_cards(self) -> dict:
            if self.key and not self.key.manage:
                return {}
            return {"model_cards": {name: setting.describe() for name, setting in engine.pool.card_settings().items()}}

        def model_cards(self):
            self._send_json(200, modelcards.listing(engine))

        def choose_model_card(self):
            if not is_this_machine(self.client_address[0]) or came_through_a_proxy(self.headers):
                raise ApiError(403, "the card of a model is only changed by a request from the engine's own machine")
            request = self._body()
            model = engine.model(request.get("model"))
            if remote.is_remote(model):
                raise ApiError(400, f"{model.name} runs on a remote server, so it has no card here")
            try:
                self._send_json(200, modelcards.choose(engine.pool, model, request))
            except modelcards.CardRefused as error:
                raise ApiError(error.status, str(error)) from error

        def _cards_asked_for(self) -> dict:
            if not self._query_switch("gpu"):
                return {}
            return {"gpus": [{"index": index, **card.describe()} for index, card in enumerate(engine.pool.card_metrics())]}

        def _refuse_to_show_logs(self) -> str:
            if self.key:
                return ""
            if not is_this_machine(self.client_address[0]) or came_through_a_proxy(self.headers):
                return "logs can hold private details, so only a request from the engine's own machine that no proxy passed on gets them"
            if hostname_of(self.headers.get("Host") or "") not in LOCAL_HOSTNAMES:
                return "logs can hold private details, so they are only shown under a localhost address"
            return ""

        def logs(self):
            refusal = self._refuse_to_show_logs()
            if refusal:
                raise ApiError(403, refusal)
            name = self._query().get("model")
            count = lines_asked(self._query().get("lines"))
            follow = self._query_switch("follow")
            if name:
                model = engine.model(name)
                if remote.is_remote(model):
                    raise ApiError(400, f"{model.name} runs on a remote server, so there is no log of it here")
                name, reader = model.name, engine.pool.log_reader(model.name)
            else:
                reader = RecentLogReader(engine.recent_log)
            if not follow:
                self._send_json(200, {"model": name, "lines": self._safe_lines(reader.last(count, with_unfinished=True))})
                return
            if not engine.log_followers.acquire(blocking=False):
                raise ApiError(429, f"{MOST_LOG_FOLLOWERS} requests are following logs already; close one first")
            try:
                self._follow_log(reader, count)
            finally:
                engine.log_followers.release()

        def _safe_lines(self, lines: list[str]) -> list[str]:
            keys = engine.pool.runner_keys() if lines else set()
            return [line_to_show(line, keys) for line in lines]

        def _follow_log(self, reader, count: int) -> None:
            lines = reader.last(count, with_unfinished=False)
            self._start_stream()
            quiet_since = time.monotonic()
            while True:
                for line in self._safe_lines(lines):
                    self._stream_line({"line": line})
                if lines:
                    quiet_since = time.monotonic()
                elif time.monotonic() - quiet_since >= QUIET_LOG_SECONDS:
                    self._write_chunk(b"\n")
                    quiet_since = time.monotonic()
                if engine.pool.closing:
                    break
                time.sleep(LOG_POLL_SECONDS)
                lines = reader.fresh()
            self._end_stream()

        def extra_runtimes(self):
            named = parse_qs(urlsplit(self.path).query).get("model")
            self._send_json(200, engine.pool.extras.listing(model=engine.model(named[0]) if named else None,
                                                            read_place_problem=engine.pool.guesses.place_problem))

        def change_extra_runtimes(self):
            if not is_this_machine(self.client_address[0]) or came_through_a_proxy(self.headers):
                raise ApiError(403, "extra runtimes are only changed by a request from the engine's own machine")
            request, extras = self._body(), engine.pool.extras
            if request.get("action") == "measure":
                self._run_test("runtime test", self._compare_runtimes, request)
                return
            changes = {"check": lambda: extras.listing(again=True, model=engine.model(request["model"]) if request.get("model") else None,
                                                       read_place_problem=engine.pool.guesses.place_problem),
                       "install": lambda: extras.install(request.get("id"), request.get("agreed")),
                       "use": lambda: extras.use(request.get("id"), engine.runnable_model(request.get("model"))),
                       "normal": lambda: extras.use_normal(engine.model(request.get("model")), engine.resolved_name)}
            change = changes.get(str(request.get("action")))
            if change is None:
                raise ApiError(400, f"action must be one of {', '.join([*changes, 'measure'])}")
            try:
                self._send_json(200, change())
            except ExtraError as error:
                raise ApiError(error.status, str(error)) from error

        def _compare_runtimes(self, model, request: dict) -> dict:
            try:
                return runtimetest.measure(engine.pool, model, request.get("id"))
            except ExtraError as error:
                raise ApiError(error.status, str(error)) from error

        def show(self):
            request = self._body()
            model = self._model(request.get("model") or request.get("name"))
            if remote.is_remote(model):
                self._send_json(200, model.show())
                return
            params = "\n".join(f"{key:<30} {json.dumps(value) if not isinstance(value, str) else value}"
                               for key, value in model.params.items())
            self._send_json(200, {"license": model.license, "modelfile": f"FROM {model.model_path}\n", "parameters": params,
                                  "template": model.stored_template or model.gguf.chat_template, "system": model.system,
                                  "details": model.details, "model_info": engine.store.gguf_metadata(model),
                                  "capabilities": model.capabilities, "modified_at": iso_time(model.modified_at),
                                  "runnable": model.runnable, **recorded_source(model), **engine.shown_record(model)})

        def formats(self):
            request = self._body()
            try:
                self._send_json(200, advisor.advise(engine, request))
            except advisor.AdviceError as error:
                raise ApiError(error.status, str(error)) from error

        def suggest(self):
            request = self._body()
            try:
                self._send_json(200, suggest.suggest(engine, request))
            except advisor.AdviceError as error:
                raise ApiError(error.status, str(error)) from error

        def delete(self):
            request = self._body()
            name = request.get("model") or request.get("name")
            if not isinstance(name, str) or not name:
                raise ApiError(400, "model is required")
            if remote.is_remote_name(name):
                raise ApiError(405, f"{name} comes from a remote server in remote_models; take it out of the config instead")
            try:
                display = parse_name(name).display
            except ModelNotFound as error:
                raise ApiError(400, str(error)) from error
            if engine.is_internal(display):
                raise ApiError(409, f"{display} is kept for the engine's own use (internal_models); take it out of the config first")
            if engine.names.is_alias(display):
                raise ApiError(409, f"{display} is an old name of {engine.names.resolved(display)} (model_aliases); delete "
                                    f"{engine.names.resolved(display)} itself if that is what you mean")
            if not engine.pull_lock.acquire(blocking=False):
                raise ApiError(409, "a pull is running; delete when it is done")
            try:
                engine.store.owned_manifest(name)
                engine.pool.unload(display)
                removed = engine.store.remove_owned(name)
            except ModelNotFound as error:
                raise ApiError(404, f"model '{name}' not found") from error
            except NotOwned as error:
                raise ApiError(405, str(error)) from error
            finally:
                engine.pull_lock.release()
            engine.pool.prompts.forget(display)
            engine.names.record_delete(display)
            log.info("deleted %s and %d blobs only it used", display, len(removed))
            self.send_response(200)
            self.send_header("Connection", "close")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def not_in_engine(self):
            raise ApiError(501, f"the engine doesn't do {urlsplit(self.path).path}: it has no registry to push to; models come "
                                "from Hugging Face pulls, /api/create and /api/copy")

        def load_test(self):
            self._run_test("load test", lambda model, request: engine.pool.time_load_modes(model))

        def guess_test(self):
            self._run_test("guess test", self._compare_guessing)

        def _compare_guessing(self, model, request: dict) -> dict:
            try:
                types = guesstest.checked_types(request.get("types"))
                times_thinking = guesstest.checked_thinking(request.get("thinking", False))
            except ValueError as error:
                raise ApiError(400, str(error)) from error
            draft = None if request.get("draft") is None else engine.runnable_model(request["draft"])
            if remote.is_remote(draft):
                raise ApiError(400, f"{draft.name} is loaded by a remote server, so it cannot guess for a model here")
            return guesstest.measure(engine.pool, model, types, times_thinking, draft)

        def tune(self):
            self._run_test("tuning", self._tune_model)

        def _tune_model(self, model, request: dict) -> dict:
            try:
                limits = Limits(request.get("try_seconds", DEFAULT_TRY_SECONDS), request.get("total_seconds", DEFAULT_TOTAL_SECONDS))
            except ValueError as error:
                raise ApiError(400, str(error)) from error
            options = translate.merged_options(model.params, None)
            return engine.pool.tune(model, limits, options.get("num_gpu") == 0, translate.load_settings(options),
                                    ClientWatch(self.connection, self._begin_answer).gone)

        def _run_test(self, test: str, run, request: dict | None = None) -> None:
            if not is_this_machine(self.client_address[0]):
                raise ApiError(403, f"a {test} unloads idle models, so only a request from the engine's own machine starts one")
            if came_through_a_proxy(self.headers):
                raise ApiError(403, f"a {test} unloads idle models, so a request passed on by a proxy does not start one")
            request = self._body() if request is None else request
            model = engine.runnable_model(request.get("model"))
            if remote.is_remote(model):
                raise ApiError(400, f"{model.name} is loaded by a remote server, so there is nothing to time here")
            request_id = uuid.uuid4().hex
            engine.trainer.busy(request_id)
            try:
                result = run(model, request)
            except LoadTestRefused as error:
                raise ApiError(409, str(error)) from error
            except LoadError as error:
                raise ApiError(500, str(error)) from error
            finally:
                engine.trainer.done(request_id)
            self._send_json(200, result)

        def create(self):
            request = self._body()
            name = request.get("model") or request.get("name")
            if isinstance(name, str) and (remote.is_remote_name(name) or engine.is_internal_name(self._pull_target(name))):
                raise ApiError(409, f"{name} can't be made here: remote and internal names are kept for the engine")
            self._refuse_old_name(name)
            stream = request.get("stream", True) is not False
            if not engine.pull_lock.acquire(blocking=False):
                raise ApiError(409, "a pull is running; create when it is done")
            lines = []
            try:
                made = recipes.create(engine.store, request, lines.append, engine.keep_free_bytes)
            finally:
                engine.pull_lock.release()
            if stream:
                self._start_stream()
                for line in lines:
                    self._stream_line(line)
                self._stream_line(SUCCESS)
                self._end_stream()
            else:
                self._send_json(200, SUCCESS)
            engine.pool.unload(made, rest=False)
            engine.pool.prompts.forget(made)
            log.info("made %s from %s", made, request.get("from") or "a recipe")

        def copy(self):
            request = self._body()
            destination = request.get("destination")
            if isinstance(destination, str) and (remote.is_remote_name(destination)
                                                 or engine.is_internal_name(self._pull_target(destination))):
                raise ApiError(409, f"{destination} can't be written: remote and internal names are kept for the engine")
            self._refuse_old_name(destination)
            if remote.is_remote_name(request.get("source")):
                raise ApiError(400, "a remote model can't be copied")
            if not engine.pull_lock.acquire(blocking=False):
                raise ApiError(409, "another model is being written; copy when it is done")
            try:
                made = recipes.copy(engine.store, engine.resolved_name(request.get("source")), destination, engine.keep_free_bytes)
            except ModelNotFound as error:
                raise ApiError(404, f"model '{request.get('source')}' not found") from error
            finally:
                engine.pull_lock.release()
            engine.pool.unload(made, rest=False)
            engine.pool.prompts.forget(made)
            self._send_json(200, {"status": "success"})

        def _blob_body(self):
            if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
                return ChunkedBody(self.rfile), None
            try:
                length = int(self.headers.get("Content-Length") or -1)
            except ValueError as error:
                raise ApiError(400, "Content-Length must be a number") from error
            if length < 0:
                raise ApiError(411, "send the blob with a Content-Length or chunked")
            return self.rfile, length

        def blob(self):
            digest = urlsplit(self.path).path[len(BLOBS_PREFIX):]
            source, length = self._blob_body()
            try:
                created = recipes.receive_blob(engine.store, digest, source, length, engine.keep_free_bytes)
            except ChunkedBodyError as error:
                raise ApiError(400, str(error)) from error
            self.send_response(201 if created else 200)
            self.send_header("Connection", "close")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _load_or_unload(self, request: dict, model, keep_alive, generate: bool) -> bool:
            if request.get("messages") or request.get("prompt"):
                return False
            reply = {"response": ""} if generate else {"message": {"role": "assistant", "content": ""}}
            if remote.is_remote(model):
                done_reason = "unload" if keep_alive == 0 else "load"
                self._send_json(200, {"model": model.name, "created_at": translate.now_iso(), **reply, "done_reason": done_reason,
                                      "done": True})
                return True
            if keep_alive == 0:
                self._refuse_without_manage(f"unload {model.name}")
                engine.turns.stop_guests(model.name)
                engine.pool.unload(model.name)
                self._send_json(200, {"model": model.name, "created_at": translate.now_iso(), **reply, "done_reason": "unload", "done": True})
                return True
            started = time.monotonic()
            engine.with_runner(model, translate.merged_options(model.params, request.get("options")), keep_alive,
                               lambda runner, load_seconds: None, holder=self._holder(), caller=self._caller())
            self._send_json(200, {"model": model.name, "created_at": translate.now_iso(), **reply, "done_reason": "load", "done": True,
                                  "load_duration": int((time.monotonic() - started) * 1e9)})
            return True

        def chat(self):
            request = self._body()
            marked = marked_part(request)
            model = self._model(request.get("model"))
            keep_alive = engine.keep_alive(request, model)
            if request.get("_debug_render_only"):
                self._render_only(request, model, keep_alive)
                return
            if not request.get("messages") and self._load_or_unload_checked(request, model, keep_alive, generate=False):
                return
            self._run_chat(request, model, keep_alive, generate=False, marked=marked)

        def _render_only(self, request: dict, model, keep_alive):
            self._check_chat_model(model)
            refuse_remote(model, "a remote server's prompt template isn't known, so it can't be rendered")
            body = translate.render_body(request, model, engine.refuse_unserved_chat(model, request))
            options = translate.merged_options(model.params, request.get("options"))
            rendered = engine.with_runner(model, options, keep_alive, lambda runner, load_seconds: post_json(
                runner_address(runner, "/apply-template"), body, headers=runner.headers), holder=self._holder(), caller=self._caller())
            info = {"rendered_template": rendered.get("prompt", "")}
            images = translate.image_count(request.get("messages"))
            if images:
                info["image_count"] = images
            self._send_json(200, {"model": model.name, "created_at": translate.now_iso(), "message": {"role": "assistant", "content": ""},
                                  "done": True, "_debug_info": info})

        @staticmethod
        def _check_chat_model(model) -> None:
            if not model.runnable:
                raise ApiError(501, model.unrunnable_reason)
            if model.is_embedding:
                raise ApiError(400, f'"{model.name}" does not support chat')

        def _load_or_unload_checked(self, request, model, keep_alive, generate: bool) -> bool:
            if not model.runnable:
                raise ApiError(501, model.unrunnable_reason)
            return self._load_or_unload(request, model, keep_alive, generate)

        def generate(self):
            request = self._body()
            model = self._model(request.get("model"))
            keep_alive = engine.keep_alive(request, model)
            if not request.get("prompt") and self._load_or_unload_checked(request, model, keep_alive, generate=True):
                return
            if request.get("template"):
                raise ApiError(501, "a template override isn't supported: the engine renders with the model's own chat "
                                    "template; send raw: true with a prompt you have rendered yourself instead")
            if request.get("suffix") or request.get("raw"):
                self._run_raw(request, model, keep_alive)
                return
            chat_request = {**request, "messages": translate.generate_messages(request, model)}
            self._run_chat(chat_request, model, keep_alive, generate=True)

        def _run_raw(self, request: dict, model, keep_alive):
            self._check_chat_model(model)
            refuse_remote(model, "raw and fill-in-the-middle prompts need the model itself, which a remote server doesn't share")
            if request.get("images"):
                raise ApiError(501, "raw prompts with images aren't supported: send the images through /api/chat instead")
            engine.refuse_unserved_chat(model, request)
            stream = request.get("stream", True) is not False
            fill_in = bool(request.get("suffix"))
            body = translate.infill_body(request, model, stream) if fill_in else translate.raw_completion_body(request, model, stream)
            options = translate.merged_options(model.params, request.get("options"))
            turn = self._turn(request)
            started = time.monotonic()

            def run(runner: Runner, load_seconds: float):
                url = runner_address(runner, "/infill" if fill_in else "/completion")
                if not stream:
                    self._send_json(200, translate.raw_reply(
                        model.name, post_json(url, body, headers=runner.headers, turn=turn), load_seconds, started))
                    return
                finished = False
                try:
                    events = stream_events(url, body, runner.headers, turn)
                    first = next(events, None)
                    self._start_stream()
                    for event in itertools.chain([first] if first else [], events):
                        for chunk in translate.raw_stream_chunks(model.name, event, load_seconds, started):
                            finished = finished or chunk["done"]
                            self._stream_line(chunk)
                    if not finished:
                        self._stream_line(translate.raw_reply(model.name, {}, load_seconds, started))
                except Preempted:
                    if not self._streaming:
                        self._start_stream()
                    self._stream_line({**translate.raw_reply(model.name, {}, load_seconds, started),
                                       "done_reason": translate.PREEMPTED})
                self._end_stream()

            engine.with_runner(model, options, keep_alive, run, turn=turn, holder=self._holder(), caller=self._caller())

        def _run_chat(self, request: dict, model, keep_alive, generate: bool, marked: MarkedPart | None = None):
            self._check_chat_model(model)
            stream = request.get("stream", True) is not False
            body = translate.chat_body(request, model, stream, engine.refuse_unserved_chat(model, request))
            if remote.is_remote(model):
                body = remote.without_tools_beside_a_format(body)
            options = translate.merged_options(model.params, request.get("options"))
            turn = self._turn(request, carries=True)
            started = time.monotonic()
            shape = translate.generate_reply_from_chat if generate else (lambda reply: reply)
            if turn.carried and stream:
                turn.notes = WaitNotes(partial(self._note_wait, model.name, shape))
            keep_thinking = request.get("think") is not False
            truncate = request.get("truncate", True) is not False

            def answer_within_context(upstream, load_seconds: float, splitter):
                while True:
                    try:
                        return answer(upstream, load_seconds, splitter)
                    except (ApiError, RelayError) as error:
                        shorter = (translate.without_oldest_turn(body["messages"])
                                   if truncate and not self._streaming and translate.is_context_overflow(str(error)) else None)
                        if shorter is None:
                            raise
                        log.info("%s: the chat is longer than the context; dropped its oldest turn (%d messages left)",
                                 model.name, len(shorter))
                        body["messages"] = shorter

            def answer(upstream, load_seconds: float, splitter):
                if not stream:
                    with engine.leak_signs_reported(model.name, splitter):
                        reply = translate.chat_reply(model.name, self._posted_with_calls(upstream, body), load_seconds, started,
                                                     keep_thinking=keep_thinking, splitter=splitter)
                    self._send_json(200, shape(reply))
                    return
                translator = translate.StreamTranslator(model.name, load_seconds, started, keep_thinking=keep_thinking,
                                                        splitter=splitter)
                with engine.leak_signs_reported(model.name, splitter):
                    last_chunks = self._stream_all_but_the_last(translator, self._streamed_with_calls(upstream, body), shape,
                                                                turn.carried is not None)
                for chunk in last_chunks:
                    self._stream_line(shape(chunk))
                self._end_stream()

            if remote.is_remote(model):
                answer(engine.remotes.chat(model), 0.0, None)
                return

            def run(runner: Runner, load_seconds: float):
                route = self._begin_attempt(runner, turn)
                splitter = (translate.LeakSplitter(named_leaker=runner.plan.named_thinking_leaker)
                            if runner.plan.may_leak_thinking else None)
                chat = RunnerChat(runner.base_url, runner.headers, turn, runner.plan.guess, route,
                                  partial(engine.pool.with_noted_speed, runner), partial(engine.pool.events_with_noted_speed, runner))
                answer_within_context(chat, load_seconds, splitter)
                engine.pool.prompts.note_setup(runner, marked, body, self._caller())

            engine.with_runner(model, options, keep_alive, run, turn=turn, holder=self._holder(), caller=self._caller())

        def _posted_with_calls(self, upstream, body: dict) -> dict:
            if isinstance(upstream, remote.RemoteChat):
                return upstream.post(body)
            try:
                return toolcalls.answer_with_calls(upstream.post, body)
            except toolcalls.ToolCallError as error:
                raise ApiError(502, str(error)) from error

        def _streamed_with_calls(self, upstream, body: dict):
            if isinstance(upstream, remote.RemoteChat):
                return upstream.stream(body)
            return streamcalls.guarded_stream(upstream.stream, body, lambda message: ApiError(502, message))

        def _note_wait(self, model_name: str, shape, waits: bool) -> None:
            self._start_stream()
            empty = {"role": "assistant", "content": ""}
            note = shape({"model": model_name, "created_at": translate.now_iso(), "message": empty, "done": False, "paused": waits})
            self._write_chunk(json.dumps(note).encode() + b"\n")

        def _stream_all_but_the_last(self, translator: translate.StreamTranslator, events, shape, carries_on: bool) -> list[dict]:
            try:
                first = next(events, None)
                self._start_stream()
                for event in ([first] if first else []):
                    for chunk in translator.feed(event):
                        self._stream_line(shape(chunk))
                for event in events:
                    for chunk in translator.feed(event):
                        self._stream_line(shape(chunk))
            except Preempted:
                if carries_on:
                    raise
                if not self._streaming:
                    self._start_stream()
                translator.stop_early()
            return translator.finish_chunks()

        def _embed_vectors(self, request: dict, inputs: list[str]):
            model = engine.runnable_model(request.get("model"))
            self._refuse_other_models(model)
            if not model.is_embedding:
                raise ApiError(400, f'"{model.name}" does not support embeddings')
            engine.refuse_unserved_embedding(model)
            keep_alive = engine.keep_alive(request, model)
            result = {}
            turn = self._turn(request, may_stop=False)

            def run(runner: Runner, load_seconds: float):
                result["reply"] = post_json(f"{runner.base_url}/v1/embeddings", {"input": inputs, "model": model.name},
                                            headers=runner.headers)
                result["load"] = load_seconds

            started = time.monotonic()
            engine.with_runner(model, translate.merged_options(model.params, request.get("options")), keep_alive, run, turn=turn,
                               holder=self._holder())
            data = sorted(result["reply"].get("data") or [], key=lambda item: item.get("index", 0))
            return [item["embedding"] for item in data], result["reply"].get("usage") or {}, time.monotonic() - started, model, result["load"]

        def embed(self):
            request = self._body()
            inputs = translate.embed_inputs(request)
            vectors, usage, seconds, model, load_seconds = self._embed_vectors(request, inputs)
            dimensions = translate.embed_dimensions(request)
            if dimensions:
                vectors = [vector[:dimensions] for vector in vectors]
            self._send_json(200, {"model": model.name, "embeddings": vectors, "total_duration": int(seconds * 1e9),
                                  "load_duration": int(load_seconds * 1e9), "prompt_eval_count": int(usage.get("prompt_tokens", 0))})

        def embeddings(self):
            request = self._body()
            prompt = request.get("prompt", "")
            if not isinstance(prompt, str):
                raise ApiError(400, "prompt must be a string")
            vectors, _, _, _, _ = self._embed_vectors(request, [prompt])
            self._send_json(200, {"embedding": vectors[0] if vectors else []})

        def pull(self):
            request = self._body()
            name = request.get("model") or request.get("name")
            if not isinstance(name, str) or not name:
                raise ApiError(400, "model is required")
            if remote.is_remote_name(name):
                raise ApiError(400, f"{name} is a remote model: names starting with {remote.REMOTE_PREFIX} come from remote_models "
                                    "and are never pulled")
            source = request.get("source")
            if source is not None and (not isinstance(source, str) or not source):
                raise ApiError(400, f"source must be a Hugging Face name such as {HF_NAME_FORM}")
            served = engine.resolved_name(name)
            if source is None and served != name and engine.is_installed(served):
                self._answer_installed(name, served, request.get("stream", True) is not False)
                return
            name = served
            if source is not None and engine.is_internal_name(self._pull_target(name)):
                raise ApiError(409, "that name is kept for the engine's own use (internal_models); take it out of the config first")
            stream = request.get("stream", True) is not False
            if not engine.pull_lock.acquire(blocking=False):
                raise ApiError(409, "another pull is running; the engine pulls one model at a time to spare the link")
            try:
                engine.puller.check(name, source)
                if source is not None:
                    log.warning("%s asked to pull %s from %s", self.client_address[0], name, source)
                if stream:
                    self._start_stream()
                progress = self._stream_before_success if stream else lambda update: None
                self._follow_pull(name, engine.puller.pull(name, progress, source))
            except PullError as error:
                raise ApiError(error.status, str(error)) from error
            except ModelNotFound as error:
                raise ApiError(400, str(error)) from error
            finally:
                engine.pull_lock.release()
            if stream:
                self._stream_line(SUCCESS)
                self._end_stream()
            else:
                self._send_json(200, SUCCESS)

        def _stream_before_success(self, update: dict) -> None:
            if update != SUCCESS:
                self._stream_line(update)

        def _answer_installed(self, asked: str, served: str, stream: bool) -> None:
            self._follow_pull(served, False)
            if stream:
                self._start_stream()
                self._stream_line({"status": f"{asked} is installed and served as {served}"})
                self._stream_line({"status": "success"})
                self._end_stream()
            else:
                self._send_json(200, {"status": "success"})

        def _refuse_old_name(self, name) -> None:
            if isinstance(name, str) and not remote.is_remote_name(name) and engine.names.is_alias(self._pull_target(name)):
                raise ApiError(409, f"{name} is an old name of {engine.resolved_name(name)} (model_aliases), so nothing is "
                                    "written under it")

        def rename(self):
            request = self._body()
            if not engine.pull_lock.acquire(blocking=False):
                raise ApiError(409, "a pull is running; rename when it is done")
            try:
                renamed = engine.rename(request.get("model"), request.get("new_name"), request.get("label"), request.get("restricted"),
                                        from_this_machine=is_this_machine(self.client_address[0]))
            finally:
                engine.pull_lock.release()
            log.info("renamed %s to %s", request.get("model"), renamed["model"])
            self._send_json(200, renamed)

        def _pull_target(self, name: str) -> str:
            try:
                return parse_name(name).display
            except ModelNotFound as error:
                raise ApiError(400, str(error)) from error

        def _follow_pull(self, name: str, replaced: bool) -> None:
            display = parse_name(name).display
            if replaced:
                engine.pool.unload(display, rest=False)
                engine.pool.prompts.forget(display)
                return
            if engine.pool.holds(display):
                engine.refresh_loaded_record(display)

    Handler.engine = engine
    return Handler


def prefix_route(routes: dict, path: str):
    prefixes = [prefix for prefix in routes if len(prefix) > 1 and prefix.endswith("/") and path.startswith(prefix)
                and len(path) > len(prefix)]
    return routes[max(prefixes, key=len)] if prefixes else None


def lines_asked(value: str | None) -> int:
    if value is None:
        return DEFAULT_LINES
    if not value.isdecimal() or len(value) > len(str(MOST_LINES)) or int(value) > MOST_LINES:
        raise ApiError(400, f"lines must be a whole number from 0 to {MOST_LINES}")
    return int(value)


def refuse_remote(model, reason: str) -> None:
    if remote.is_remote(model):
        raise ApiError(501, f"{model.name}: {reason}")


def report_late_signs(model_name: str, splitter: translate.LeakSplitter) -> None:
    if splitter.late_tags:
        log.warning("%s wrote %d think tag(s) after its answer had started; they were taken out of the answer, check that "
                    "no reasoning reached it", model_name, splitter.late_tags)
    if splitter.cut_without_tag:
        log.warning("%s stopped at the length limit before any think tag; if it was writing its reasoning into the answer, "
                    "that reasoning was delivered as the answer", model_name)


@dataclass
class UnreadModel:
    manifest: dict
    gguf: None = None


def read_json_file(path: Path) -> dict:
    try:
        found = json.loads(path.read_text())
    except (OSError, ValueError, RecursionError):
        return {}
    return found if isinstance(found, dict) else {}


def names_model(listed, display: str) -> bool:
    try:
        return parse_name(listed).display == display
    except ModelNotFound:
        return False


def recorded_source(model) -> dict:
    source = model.manifest.get("source") if isinstance(model.manifest, dict) else None
    return {"source": source} if isinstance(source, dict) else {}


def card_status(memory: gpu.GpuMemory | None) -> dict | None:
    if memory is None:
        return None
    return {"free_mb": memory.free_mb, "total_mb": memory.total_mb, "source": memory.source}


def describe_memory(memory: gpu.GpuMemory | None) -> str:
    if memory is None:
        return "card memory not readable"
    return f"{memory.free_mb} MiB free of {memory.total_mb} MiB ({memory.source})"


def log_backend(backend: Backend, memory: gpu.GpuMemory | None) -> None:
    log.info("GPU backend %s (%s), model runner %s, %s", backend.name, backend.reason, backend.runner_binary,
             describe_memory(memory))


def read_short_names(path: str) -> dict:
    if not path:
        return {}
    if not Path(path).exists():
        log.warning("%s is not there, so the engine has no short names to pull by (models already installed are not affected)", path)
        return {}
    return load_short_names(Path(path))


def read_settings(path: str | None) -> tuple[Config, dict, NameBook]:
    config = load_config(path)
    return config, read_short_names(config.short_names_file), NameBook(Path(config.state_dir), config.alias_targets())


def reason_of(error: Exception) -> str:
    if not isinstance(error, OSError) or not error.strerror:
        return str(error)
    return f"{error.filename}: {error.strerror}" if error.filename else error.strerror


def refuse_settings(error: Exception) -> int:
    print(f"config is not good: {reason_of(error)}", file=sys.stderr)
    return 1


def check_config(path: str | None) -> int:
    try:
        config, short_names, names = read_settings(path)
        listen_address(config.listen)
    except SETTINGS_ERRORS as error:
        return refuse_settings(error)
    print(f"config is good: {path or 'built-in defaults'}; {len(short_names)} short names to pull by, "
          f"{len(names.aliases())} old names, store {config.store}")
    backend = resolve_backend(config)
    if wsl.reaches_the_card(backend.name):
        print(f"card: {read_hardware(config, backend).advice} ({backend.reason})")
    processor, runner_binary = read_processor(), locate_binary(backend.runner_binary, SERVER)
    print(f"processor: {summary(processor, cpu_load_choice(processor, runner_binary))}")
    report_door(GuestDoor(config.guests))
    return 0


def report_door(door: GuestDoor) -> None:
    if not door.is_wanted:
        return
    try:
        door.key()
        print(f"guests' door: {door.listen} for {', '.join(door.models)}")
    except NoKey as error:
        print(f"guests' door: it would stay closed, {error}")


def serve(config: Config, settings_file: str = "") -> None:
    try:
        address = listen_address(config.listen)
        backend = resolve_backend(config)
        engine = Engine(config, backend=backend)
    except SETTINGS_ERRORS as error:
        raise SystemExit(refuse_settings(error)) from error
    log.addHandler(engine.recent_log)
    engine.pool.prompts.settings_file = settings_file
    signals = engine.pool.stop_signals
    server = guests_server = None
    try:
        signals.listen()
        engine.pool.start_reaper()
        engine.warm.start()
        engine.remotes.start_checks()
        try:
            server = EngineServer(address, make_handler(engine))
        except SETTINGS_ERRORS as error:
            raise SystemExit(f"cannot listen on {config.listen}: {reason_of(error)}") from error
        server.daemon_threads = True
        if engine.guests.is_wanted:
            guests_server = open_door(engine, listen_address(config.guests["listen"]), server.RequestHandlerClass)
        warn_when_no_models(engine.store, config)
        log_backend(backend, engine.pool.memory())
        choice = cpu_load_choice(engine.pool.processor, engine.pool.config.runner_binary)
        log.info("processor: %s", summary(engine.pool.processor, choice))
        log.info("arty-engine %s on %s, models from %s, model runner %s, VRAM budget %s", VERSION, config.listen,
                 ", ".join(str(root) for root in config.roots), backend.runner_binary, budget_words(engine))
        server.serve_forever()
    finally:
        signals.is_stopping = True
        log.info("arty-engine stopping; unloading %d models", len(engine.pool.loaded()))
        if guests_server:
            close_door(engine, guests_server)
        stop(engine, server)


def budget_status(engine: Engine) -> dict:
    asked, kept = engine.config.vram_budget_mb, engine.pool.config.vram_budget_mb
    return {"vram_budget_mb": kept, **({"vram_budget_lowered_from_mb": asked} if kept < asked else {})}


def budget_words(engine: Engine) -> str:
    budget = budget_status(engine)
    asked = budget.get("vram_budget_lowered_from_mb")
    lowered = f" (lowered from {asked} MiB, the system lets its graphics use no more)" if asked else ""
    return f"{budget['vram_budget_mb']} MiB{lowered}"


def stop(engine: Engine, server: ThreadingHTTPServer | None) -> None:
    seconds = engine.config.drain_seconds
    try:
        if seconds and server:
            server.server_close()
            engine.pool.drain(seconds)
    finally:
        engine.pool.shutdown()
    if seconds:
        engine.open_answers.wait_until_sent(LAST_ANSWERS_SECONDS)


def warn_when_no_models(store: ModelStore, config: Config) -> None:
    for root in roots_in_older_layout(config.roots):
        log.warning("%s is in the older layout, so its models are not listed until tools/migrate_store.py converts it "
                    "(README, Stores in the older layout)", root)
    if store.names():
        return
    log.warning("no models found in %s; POST /api/pull gets one (docs/any-program.md); a store in the older layout lists "
                "nothing until tools/migrate_store.py converts it (README, Stores in the older layout)", ", ".join(str(root) for root in config.roots))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="arty-engine", description="ArtyEngine, a local model server",
                                     epilog="Other modes, each with a --help of its own: python3 -m arty_engine worker, runtime, "
                                            "rename, formats, guess-test, tune, gpu-layout, model-cards, key, extras or check")
    parser.add_argument("--config", default=None, help="JSON settings file (default: $ARTY_ENGINE_CONFIG or built-in defaults)")
    parser.add_argument("--listen", default=None, help="host:port to listen on")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--check-config", action="store_true",
                        help="read the settings, short names and saved model names the way a start does, say if they are good, "
                             "and exit (0 good, 1 not) without starting anything")
    arguments = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if arguments.verbose else logging.INFO, format=LOG_FORMAT,
                        stream=sys.stdout)
    if arguments.check_config:
        raise SystemExit(check_config(arguments.config))
    try:
        config = load_config(arguments.config)
    except SETTINGS_ERRORS as error:
        raise SystemExit(refuse_settings(error)) from error
    if arguments.listen:
        config.listen = arguments.listen
    serve(config, arguments.config or os.environ.get(CONFIG_ENV, ""))
