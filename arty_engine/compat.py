import http.client
import itertools
import json
import re
import time
import urllib.error
import urllib.request
from functools import partial
from http import HTTPStatus
from urllib.parse import parse_qs, unquote, urlencode, urlsplit

from . import remote, streamcalls, toolcalls, translate
from .carryon import CARRY_ON_FIELD, Route, WaitNotes
from .keys import caller_of
from .promptdisk import MARK_FIELD, MarkedPart, is_fixed_prompt_file, marked_part
from .runner import CHAT_ROUTE, UNRESTRICTED, CutAnswer, RunnerGone, is_reranker
from .scrub import scrub, scrub_strings
from .store import TemplateDonors
from .turns import PRIORITY_FIELD, Preempted, open_stoppable

OPENAI_PREFIX = "/v1/"
ENGINE_FIELDS = ("keep_alive", "options", PRIORITY_FIELD, CARRY_ON_FIELD)
RUNNER_TIMEOUT_SECONDS = 3600
ANY_SLOT = -1
SLOT_ACTIONS = ("save", "restore", "erase")
SAMPLE_LINE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?(\s.*)$")
DESCRIBED_LINE = re.compile(r"^# (HELP|TYPE) (\S+)(.*)$")
RUNTIME_METRIC_PREFIX = "arty_runtime_"
RUNTIME_METRIC_HELP = {
    "prompt_tokens_total": "Prompt tokens processed, not counting tokens reused from the cache.",
    "prompt_tokens_cached_total": "Prompt tokens reused from the cache.",
    "prompt_seconds_total": "Seconds spent processing prompts.",
    "tokens_predicted_total": "Tokens generated.",
    "tokens_predicted_seconds_total": "Seconds spent generating tokens.",
    "n_decode_total": "Decode calls, not counting speculative or multimodal decoding.",
    "n_tokens_max": "Longest sequence seen so far (prompt and generation).",
    "n_busy_slots_per_decode": "Average number of busy slots per decode call.",
    "prompt_tokens_seconds": "Average prompt speed in tokens per second.",
    "predicted_tokens_seconds": "Average generation speed in tokens per second.",
    "requests_processing": "Requests being answered right now.",
    "requests_deferred": "Requests waiting for a free slot.",
    "spec_decode_num_drafts_total": "Speculative drafts made.",
    "spec_decode_num_draft_tokens_total": "Tokens drafted by speculative decoding.",
    "spec_decode_num_accepted_tokens_total": "Drafted tokens that were accepted.",
    "spec_decode_num_accepted_tokens_per_pos_total": "Accepted drafted tokens per draft position.",
}
GENERIC_METRIC_HELP = "Model runner measurement {name}, one series per loaded model."
ERROR_TYPES = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error", 404: "not_found_error",
               429: "rate_limit_error", 501: "not_supported_error", 503: "unavailable_error"}
OWNER = "arty-engine"
EVENT_STREAM = "text/event-stream"
JSON_ANSWER = "application/json"
PASS_THROUGH_CHUNK_BYTES = 65536
EVENT_DATA_FIELD = b"data:"
EVENT_DATA_SPACE = b" "
ERROR_MEMBER = b"\"error\""
EVENT_LINE_END = b"\n"
END_OF_EVENTS = b"[DONE]"
WAITING_COMMENT = b": waiting\n\n"
GOING_ON_COMMENT = b": going on\n\n"
LONGEST_CHECKED_LINE_BYTES = 8 * 1024 * 1024
FAILED_EVENT_TYPES = ("response.failed", "error")
FAILURE_SIGNS = (ERROR_MEMBER, b"response.failed")
LAST_EVENT_TYPES = ("message_stop", "response.completed", "response.incomplete", "response.failed", "error")
PRIVATE_PROPS = ("build_info", "model_path")
PUBLIC_PROP_TEXTS = ("model_alias", "chat_template", "bos_token", "eos_token")
PUBLIC_PROP_GROUPS = {"default_generation_settings": ("n_ctx",), "modalities": ("vision", "audio")}
PUBLIC_SLOT_FIELDS = ("id", "n_ctx", "is_processing")
PUBLIC_ADAPTER_FIELDS = ("id", "scale")
PUBLIC_METRIC = rf"(?:[A-Za-z_]\w*:)?(?:{'|'.join(RUNTIME_METRIC_HELP)})"
PUBLIC_METRIC_LINE = re.compile(rf"# HELP {PUBLIC_METRIC}(?: .*)?|# TYPE {PUBLIC_METRIC} (?:counter|gauge)|"
                                rf"{PUBLIC_METRIC}(?:\{{position=\"\d+\"\}})? (?:-?\d[\d.e+-]*|-?nan|-?inf)")
LONGEST_SLOT_FILE_NAME = 100
SLOT_FILE_NAME = re.compile(rf"[A-Za-z0-9][A-Za-z0-9._-]{{0,{LONGEST_SLOT_FILE_NAME - 1}}}")
MOST_SLOT_FILES = 64
SWITCH_ON, SWITCH_OFF = ("true", "1"), ("false", "0")


class RelayError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class RelayUnreachable(RelayError, RunnerGone):
    pass


class RelayCut(RelayError, CutAnswer):
    pass


def with_error_scrubbed(text: str) -> str | None:
    try:
        return error_member_scrubbed(json.loads(text))
    except (ValueError, RecursionError):
        return None


def error_member_scrubbed(payload) -> str | None:
    if not isinstance(payload, dict) or "error" not in payload:
        return None
    scrubbed = scrub_strings(payload["error"])
    if scrubbed == payload["error"]:
        return None
    return json.dumps({**payload, "error": scrubbed})


def errors_scrubbed(text: str) -> str:
    scrubbed = with_error_scrubbed(text)
    return text if scrubbed is None else scrubbed


def event_data_start(line: bytes) -> int:
    if not line.startswith(EVENT_DATA_FIELD):
        return 0
    return len(EVENT_DATA_FIELD) + line[len(EVENT_DATA_FIELD):].startswith(EVENT_DATA_SPACE)


def event_line_scrubbed(line: bytes) -> bytes:
    data_start = event_data_start(line)
    if not data_start or ERROR_MEMBER not in line or not line.endswith(EVENT_LINE_END):
        return line
    try:
        text = line[data_start:].decode("utf-8")
    except UnicodeDecodeError:
        return line
    scrubbed = with_error_scrubbed(text)
    if scrubbed is None:
        return line
    ending = line[len(line.rstrip(b"\r\n")):]
    return line[:data_start] + scrubbed.encode() + ending


def holds_complete_json(line: bytes) -> bool:
    try:
        json.loads(line[event_data_start(line):])
    except (ValueError, RecursionError):
        return False
    return True


def unterminated_line_scrubbed(line: bytes) -> bytes:
    scrubbed = event_line_scrubbed(line + EVENT_LINE_END)[:-len(EVENT_LINE_END)]
    if scrubbed != line or holds_complete_json(line):
        return scrubbed
    return scrub(line.decode("utf-8", errors="replace")).encode()


def relay_cut(events, detail: str) -> RelayError:
    if not events.received:
        return RelayUnreachable(500, f"the model runner closed its answer before sending anything{detail}")
    return RelayCut(500, f"the model runner's answer stopped before its end{detail}")


def read_whole_answer(response) -> bytes:
    try:
        return response.read()
    except OSError as error:
        raise RelayUnreachable(500, f"the model runner stopped answering: {error}") from error


def read_runner_line(response) -> tuple[bytes, str]:
    try:
        return response.readline(PASS_THROUGH_CHUNK_BYTES), ""
    except OSError as error:
        return b"", f": {error}"


def ends_the_stream(line: bytes) -> bool:
    if event_data(line) == END_OF_EVENTS:
        return True
    event = event_in(line)
    return remote.is_last_event(event) or event.get("type") in LAST_EVENT_TYPES or bool(event.get("error"))


def event_data(line: bytes) -> bytes:
    text = line.strip()
    return text[len(EVENT_DATA_FIELD):].strip() if text.startswith(EVENT_DATA_FIELD) else b""


def event_in(line: bytes) -> dict:
    try:
        event = json.loads(event_data(line))
    except (ValueError, RecursionError):
        return {}
    return event if isinstance(event, dict) else {}


def reports_a_failure(payload) -> bool:
    return isinstance(payload, dict) and (bool(payload.get("error")) or payload.get("type") in FAILED_EVENT_TYPES)


def json_answer(text: str):
    try:
        return json.loads(text)
    except RecursionError:
        return None
    except ValueError as error:
        raise RelayCut(500, "the model runner answered with something other than JSON") from error


class StreamEndWatcher:
    def __init__(self):
        self.current = bytearray()
        self.oversized = False
        self.ended = False
        self.failed = False
        self.unchecked_line_last = False
        self.at_line_start = True

    @property
    def saw_a_whole_answer(self) -> bool:
        return self.ended and not self.failed

    def feed(self, piece: bytes) -> None:
        self.at_line_start = piece.endswith(EVENT_LINE_END)
        if not self.oversized:
            self.current += piece
            if len(self.current) > LONGEST_CHECKED_LINE_BYTES:
                self.oversized = True
                self.current.clear()
        if self.at_line_start:
            self._close_line()

    def finished(self) -> bool:
        if not self.at_line_start:
            if self.oversized:
                return self.ended
            self._close_line()
        return self.ended or self.unchecked_line_last

    def _close_line(self) -> None:
        if self.oversized:
            self.unchecked_line_last = True
        elif self.current.strip():
            line = bytes(self.current)
            self.ended = self.ended or ends_the_stream(line)
            self.failed = self.failed or any(sign in line for sign in FAILURE_SIGNS) and reports_a_failure(event_in(line))
            self.unchecked_line_last = False
        self.current.clear()
        self.oversized = False


class ErrorLineHolder:
    def __init__(self):
        self.held = bytearray()
        self.holding = False
        self.at_line_start = True

    def forward(self, piece: bytes) -> bytes:
        if self.at_line_start and event_data_start(piece) and ERROR_MEMBER in piece:
            self.holding = True
        self.at_line_start = piece.endswith(EVENT_LINE_END)
        if not self.holding:
            return piece
        self.held += piece
        if self.at_line_start:
            return self._let_go(event_line_scrubbed(bytes(self.held)))
        if len(self.held) > LONGEST_CHECKED_LINE_BYTES:
            return self._let_go(bytes(self.held))
        return b""

    def rest(self) -> bytes:
        if not self.held:
            return b""
        return self._let_go(unterminated_line_scrubbed(bytes(self.held)))

    def _let_go(self, line: bytes) -> bytes:
        self.held.clear()
        self.holding = False
        return line


def error_event(status: int, message: str) -> bytes:
    payload = {"type": "error", **openai_error(status, message)}
    return f"event: error\ndata: {json.dumps(payload)}\n\n".encode()


def cut_stream_event(failure: str) -> bytes:
    return error_event(500, f"the model runner's answer stopped before its end{failure}")


def stopped_completion(model_name: str, path: str) -> dict:
    if path == "/infill":
        return {"content": "", "stop": True, "stop_type": translate.PREEMPTED}
    chat = path == "/v1/chat/completions"
    choice = {"index": 0, "finish_reason": translate.PREEMPTED, **({"delta": {}} if chat else {"text": ""})}
    return {"object": "chat.completion.chunk" if chat else "text_completion", "model": model_name, "choices": [choice]}


def openai_error(status: int, message: str) -> dict:
    return {"error": {"message": message, "type": ERROR_TYPES.get(status, "server_error"), "code": status}}


def runner_message(error: urllib.error.HTTPError) -> str:
    try:
        payload = json.loads(error.read() or b"{}")
    except ValueError:
        return f"model runner error {error.code}"
    detail = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(detail, dict):
        return str(detail.get("message") or detail)
    return str(detail or payload)


def runner_call(runner, path: str, body=None, method: str | None = None, turn=None):
    if refusal := runner.refusal_of(path):
        raise RelayError(HTTPStatus.NOT_IMPLEMENTED, refusal)
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(f"{runner.base_url}{path}", data=data, method=method or ("POST" if data is not None else "GET"),
                                     headers=runner.headers)
    try:
        if turn is not None and turn.stoppable:
            return open_stoppable(request.full_url, data, runner.headers, turn, RUNNER_TIMEOUT_SECONDS)
        return urllib.request.urlopen(request, timeout=RUNNER_TIMEOUT_SECONDS)
    except urllib.error.HTTPError as error:
        raise RelayError(error.code if error.code < 500 or error.code == HTTPStatus.NOT_IMPLEMENTED else 500,
                         scrub(runner_message(error))) from error
    except (urllib.error.URLError, OSError) as error:
        raise RelayUnreachable(500, f"the model runner stopped answering: {error}") from error


def runner_json(runner, path: str, body=None, method: str | None = None, turn=None):
    with runner_call(runner, path, body, method, turn) as response:
        raw = response.read()
    try:
        answer = json.loads(raw)
    except ValueError as error:
        raise RelayCut(500, "the model runner answered with something other than JSON") from error
    if reports_a_failure(answer):
        raise RelayCut(500, failure_told_in(answer))
    return answer


def failure_told_in(payload: dict) -> str:
    detail = payload.get("error")
    return scrub(str(detail.get("message") if isinstance(detail, dict) else detail))


def answered_or_nothing(runner, path: str, body=None) -> dict:
    try:
        answer = runner_json(runner, path, body)
    except RelayError:
        return {}
    return answer if isinstance(answer, dict) else {}


def runner_text(runner, path: str) -> str:
    with runner_call(runner, path) as response:
        return response.read().decode(errors="replace")


def check_slot_file_name(name) -> None:
    if not isinstance(name, str) or not SLOT_FILE_NAME.fullmatch(name) or ".." in name:
        raise RelayError(400, "filename must be a plain file name of letters, digits, dots, dashes and underscores "
                              f"(at most {LONGEST_SLOT_FILE_NAME} characters)")


def check_room_for_slot_file(folder, name: str) -> None:
    if folder is None or (folder / name).exists():
        return
    saved = sum(1 for path in folder.iterdir() if path.is_file() and not is_fixed_prompt_file(path.name)) if folder.is_dir() else 0
    if saved >= MOST_SLOT_FILES:
        raise RelayError(409, f"{saved} slot files are saved already (at most {MOST_SLOT_FILES}); save under one of the names "
                              "already used to overwrite it, or remove old files from the slots folder in the engine's state_dir")


def model_entry(model) -> dict:
    modified = getattr(model, "modified_at", None)
    created = int(modified.timestamp()) if modified else int(time.time())
    return {"id": model.name, "object": "model", "created": created, "owned_by": OWNER}


def with_model_defaults(request: dict, model, prompt_field: str | None = None) -> dict:
    body = {key: value for key, value in request.items() if key not in ENGINE_FIELDS}
    body["model"] = model.name
    for option_name, runner_name in translate.OPTION_FIELDS.items():
        if runner_name not in body and model.params.get(option_name) is not None:
            body[runner_name] = translate.sampling_value(option_name, model.params[option_name])
    predict = model.params.get("num_predict")
    if prompt_field is None and "max_tokens" not in body and "max_completion_tokens" not in body and isinstance(predict, int) \
            and predict > 0:
        body["max_tokens"] = predict
    return body


def chat_messages(messages, model) -> list:
    if not isinstance(messages, list) or not all(isinstance(message, dict) for message in messages):
        raise translate.RequestError("messages must be a list of objects")
    combined = translate.with_recipe_messages(messages, model.messages)
    if model.system and not any(message.get("role") == "system" for message in combined):
        combined = [{"role": "system", "content": model.system}] + combined
    return combined


def runtime_metric_name(name: str) -> str:
    return RUNTIME_METRIC_PREFIX + name.rsplit(":", 1)[-1]


def runtime_metric_help(name: str) -> str:
    suffix = name.rsplit(":", 1)[-1]
    return RUNTIME_METRIC_HELP.get(suffix) or GENERIC_METRIC_HELP.format(name=suffix)


def described_line(kind: str, name: str, rest: str) -> str:
    if kind == "HELP":
        return f"# HELP {runtime_metric_name(name)} {runtime_metric_help(name)}"
    return f"# TYPE {runtime_metric_name(name)}{rest}"


def labelled_samples(text: str, model_name: str, seen: set) -> list[str]:
    label = 'model="' + model_name.replace("\\", "\\\\").replace('"', '\\"') + '"'
    lines = []
    for line in text.splitlines():
        described = DESCRIBED_LINE.match(line)
        if described:
            kind, name, rest = described.groups()
            renamed = described_line(kind, name, rest)
            if renamed not in seen:
                seen.add(renamed)
                lines.append(renamed)
            continue
        matched = SAMPLE_LINE.match(line)
        if not matched:
            continue
        name, labels, rest = matched.groups()
        inner = labels[1:-1] if labels else ""
        lines.append(f"{runtime_metric_name(name)}{{{label}{',' + inner if inner else ''}}}{rest}")
    return lines


def public_metrics(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if PUBLIC_METRIC_LINE.fullmatch(line))


def listed_numbers(item, names: tuple) -> dict:
    return {name: item[name] for name in names if isinstance(item.get(name), (int, float))} if isinstance(item, dict) else {}


def public_props(payload) -> dict:
    if not isinstance(payload, dict):
        return {}
    texts = {name: payload[name] for name in PUBLIC_PROP_TEXTS if isinstance(payload.get(name), str)}
    groups = {name: listed_numbers(payload[name], fields) for name, fields in PUBLIC_PROP_GROUPS.items() if name in payload}
    return {**listed_numbers(payload, ("total_slots",)), **texts, **groups}


def public_slots(payload) -> list[dict]:
    return [listed_numbers(slot, PUBLIC_SLOT_FIELDS) for slot in payload] if isinstance(payload, list) else []


def public_adapters(payload) -> list[dict]:
    return [listed_numbers(adapter, PUBLIC_ADAPTER_FIELDS) for adapter in payload] if isinstance(payload, list) else []


def engine_samples(loaded: int, workers: list[dict]) -> list[str]:
    lines = ["# HELP arty_engine_loaded_models Models loaded right now.", "# TYPE arty_engine_loaded_models gauge",
             f"arty_engine_loaded_models {loaded}"]
    if workers:
        lines += ["# HELP arty_engine_rpc_worker_up 1 when the rpc worker answered its last check.",
                  "# TYPE arty_engine_rpc_worker_up gauge"]
        for worker in workers:
            label = worker["label"].replace("\\", "\\\\").replace('"', '\\"')
            lines.append(f'arty_engine_rpc_worker_up{{worker="{label}",address="{worker["address"]}"}} {1 if worker["up"] else 0}')
    return lines


class CompatRoutes:
    engine = None
    key = None

    def _model(self, name):
        model = self.engine.model(name)
        self._refuse_other_models(model)
        return model

    def _refuse_other_models(self, model) -> None:
        if self.key and self.key.models and not any(self._names(listed, model) for listed in self.key.models):
            raise RelayError(403, f"the key {self.key.name} may not use {model.name}")

    def _lacks_manage(self) -> bool:
        return bool(self.key and not self.key.manage)

    def _refuse_without_manage(self, action: str) -> None:
        if self._lacks_manage():
            raise RelayError(403, f"the key {self.key.name} may not {action}; that needs a key with manage")

    def _holder(self) -> str:
        return self.key.name if self._lacks_manage() else UNRESTRICTED

    def _caller(self) -> str:
        return caller_of(self.key)

    def _names(self, listed: str, model) -> bool:
        return self.engine.resolved_name(listed) == model.name

    def _query(self) -> dict:
        return {key: values[-1] for key, values in parse_qs(urlsplit(self.path).query).items()}

    def _query_switch(self, name: str) -> bool:
        asked = self._query().get(name, SWITCH_OFF[0])
        if asked not in SWITCH_ON + SWITCH_OFF:
            raise RelayError(400, f"{name} must be true or false")
        return asked in SWITCH_ON

    def _wants_openai_errors(self) -> bool:
        return urlsplit(self.path).path.startswith(OPENAI_PREFIX)

    def _send_text(self, status: int, text: str, content_type: str) -> None:
        data = text.encode()
        self.send_response(status)
        self.send_header("Connection", "close")
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _start_events(self) -> None:
        if self._streaming:
            return
        self.send_response(200)
        self.send_header("Connection", "close")
        self.send_header("Content-Type", EVENT_STREAM)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self._streaming = True
        self._events = True

    def _is_sent_already(self) -> bool:
        if self._pieces_to_skip:
            self._pieces_to_skip -= 1
            return True
        self._pieces_sent += 1
        return False

    def _begin_attempt(self, runner, turn) -> Route | None:
        if turn is None or turn.carried is None:
            return None
        self._pieces_to_skip = self._pieces_sent
        turn.carried.begin_attempt()
        return Route(partial(self._runner_events, runner, turn=turn), partial(answered_or_nothing, runner))

    def _comment_on_the_wait(self, waits: bool) -> None:
        self._start_events()
        self._write_chunk(WAITING_COMMENT if waits else GOING_ON_COMMENT)

    def _event(self, payload) -> None:
        if self._is_sent_already():
            return
        text = payload if isinstance(payload, str) else json.dumps(payload)
        data = f"data: {text}\n\n".encode()
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def _relay_events(self, events, rename: str = "", stopped_event: dict | None = None, carries_on: bool = False) -> None:
        try:
            first = next(events, None)
            self._start_events()
            for event in itertools.chain([first] if first is not None else [], events):
                self._event(self._engine_shaped({**event, "model": rename} if rename and "model" in event else event))
        except Preempted:
            if carries_on:
                raise
            if not self._streaming:
                self._start_events()
            self._event(stopped_event)
        self._event("[DONE]")
        self._end_stream()

    def _engine_shaped(self, payload):
        if isinstance(payload, dict) and "system_fingerprint" in payload:
            return {**payload, "system_fingerprint": self.server_version}
        return payload

    def _runner_events(self, runner, path: str, body: dict, turn=None):
        carried = turn is not None and turn.carried is not None
        with runner_call(runner, path, body, turn=turn) as response:
            events = remote.EventStream(response)
            try:
                for event in events:
                    if event.get("error"):
                        raise RelayCut(500, failure_told_in(event))
                    if turn is not None and turn.stopped and not events.ended and not carried:
                        raise Preempted()
                    yield event
            except (OSError, http.client.HTTPException) as error:
                if carried and turn.stopped:
                    raise Preempted() from error
                raise relay_cut(events, f": {error}") from error
            if not events.ended:
                if carried and turn.stopped:
                    raise Preempted()
                raise relay_cut(events, "")

    def _openai_model(self, request: dict):
        model = self._model(request.get("model"))
        if request.get("id_slot") not in (None, ANY_SLOT):
            self._refuse_without_manage(f"choose a slot of {model.name}")
        return model, self.engine.keep_alive(request, model)

    def _with_local(self, model, request: dict, keep_alive, work, turn=None):
        if not model.runnable:
            raise RelayError(501, model.unrunnable_reason)
        options = translate.merged_options(model.params, request.get("options"))
        return self.engine.with_runner(model, options, keep_alive, work, prefer_loaded=request.get("options") is None, turn=turn,
                                       holder=self._holder(), caller=self._caller())

    def _with_loaded(self, model, work):
        runner = self.engine.pool.borrow(model.name)
        if runner is None:
            return self._with_local(model, {}, self.engine.keep_alive({}, model), lambda runner, load_seconds: work(runner))
        try:
            with self.engine.pool.asked_by(runner, self._holder()):
                return work(runner)
        finally:
            self.engine.pool.give_back(runner)

    def _relay(self, model, request: dict, keep_alive, path: str, body: dict, turn=None, marked: MarkedPart | None = None) -> None:
        carries_on = turn is not None and turn.carried is not None
        if carries_on and body.get("stream"):
            turn.notes = WaitNotes(self._comment_on_the_wait)

        def run(runner, load_seconds):
            route = self._begin_attempt(runner, turn)
            sent = {**body, **runner.plan.guess.fields_for(body)} if path == CHAT_ROUTE else body
            if body.get("stream"):
                self._relay_events(self._events_with_calls(runner, path, sent, turn, route),
                                   stopped_event=stopped_completion(model.name, path), carries_on=carries_on)
            else:
                self._send_json(200, self._engine_shaped(self._reply_with_calls(runner, path, sent, turn, route)))
            self.engine.pool.prompts.note_setup(runner, marked, body, self._caller())
        self._with_local(model, request, keep_alive, run, turn)

    def _events_with_calls(self, runner, path: str, body: dict, turn=None, route: Route | None = None):
        if path != "/v1/chat/completions":
            return self._runner_events(runner, path, body, turn)
        stream = partial(turn.carried.stream, route) if route else lambda sent: self._runner_events(runner, path, sent, turn)
        noted = lambda sent: self.engine.pool.events_with_noted_speed(runner, stream(sent))
        return streamcalls.guarded_stream(noted, body, lambda message: RelayError(502, message))

    def _reply_with_calls(self, runner, path: str, body: dict, turn=None, route: Route | None = None):
        if path != "/v1/chat/completions":
            return runner_json(runner, path, body, turn=turn)
        post = partial(turn.carried.post, route) if route else lambda sent: runner_json(runner, path, sent, turn=turn)
        try:
            return toolcalls.answer_with_calls(lambda sent: self.engine.pool.with_noted_speed(runner, post(sent)), body)
        except toolcalls.ToolCallError as error:
            raise RelayError(502, str(error)) from error

    def v1_models(self):
        models = self.engine.listed_models() + self.engine.remotes.models()
        donors = TemplateDonors(self.engine.store)
        self._send_json(200, {"object": "list", "data": [{**model_entry(model), **self.engine.naming_of(model),
                                                         **self.engine.shown_record(model, donors)} for model in models]})

    def v1_model(self):
        name = unquote(urlsplit(self.path).path[len(f"{OPENAI_PREFIX}models/"):])
        self._send_json(200, model_entry(self._model(name)))

    def v1_chat(self):
        request = self._body()
        marked = marked_part(request)
        request.pop(MARK_FIELD, None)
        model, keep_alive = self._openai_model(request)
        if remote.is_remote(model):
            chat = self.engine.remotes.chat(model)
            if request.get("stream"):
                self._relay_events(chat.stream(request), rename=model.name)
            else:
                self._send_json(200, self._engine_shaped({**chat.post(request), "model": model.name}))
            return
        if model.is_embedding:
            raise RelayError(400, f'"{model.name}" does not support chat')
        self.engine.refuse_unserved_chat(model, request)
        body = with_model_defaults(request, model)
        body["messages"] = chat_messages(request.get("messages"), model)
        self._relay(model, request, keep_alive, "/v1/chat/completions", body, self._turn(request, carries=True), marked)

    def v1_completions(self):
        request = self._body()
        model, keep_alive = self._openai_model(request)
        self._refuse_remote(model)
        if model.is_embedding:
            raise RelayError(400, f'"{model.name}" does not support completions')
        self.engine.refuse_unserved_chat(model, request)
        self._relay(model, request, keep_alive, "/v1/completions", with_model_defaults(request, model, "prompt"),
                    self._turn(request))

    def v1_embeddings(self):
        request = self._body()
        model, keep_alive = self._openai_model(request)
        self._refuse_remote(model)
        if not model.is_embedding:
            raise RelayError(400, f'"{model.name}" does not support embeddings')
        self.engine.refuse_unserved_embedding(model)
        body = {key: value for key, value in request.items() if key not in ENGINE_FIELDS}
        self._relay(model, request, keep_alive, "/v1/embeddings", {**body, "model": model.name},
                    self._turn(request, may_stop=False))

    def rerank(self):
        request = self._body()
        model, keep_alive = self._openai_model(request)
        self._refuse_remote(model)
        if not is_reranker(model):
            raise RelayError(400, f'"{model.name}" is not a reranking model')
        body = {key: value for key, value in request.items() if key not in ENGINE_FIELDS}
        self._relay(model, request, keep_alive, "/v1/rerank", {**body, "model": model.name}, self._turn(request, may_stop=False))

    def _refuse_remote(self, model) -> None:
        if remote.is_remote(model):
            raise RelayError(501, f"{model.name}: a remote model only answers chats")

    def _runner_post(self, path: str, writes_text: bool = False, takes_a_slot: bool = False) -> None:
        request = self._body()
        model, keep_alive = self._openai_model(request)
        self._refuse_remote(model)
        if writes_text:
            self.engine.refuse_unserved_chat(model, request)
        body = {key: value for key, value in request.items() if key not in ("model", *ENGINE_FIELDS)}
        self._relay(model, request, keep_alive, path, body, self._turn(request) if takes_a_slot else None)

    def _pass_through(self, path: str, takes_a_slot: bool = True) -> None:
        request = self._body()
        model, keep_alive = self._openai_model(request)
        self._refuse_remote(model)
        self.engine.refuse_unserved_chat(model, request)
        body = {**{key: value for key, value in request.items() if key not in ENGINE_FIELDS}, "model": model.name}

        turn = self._turn(request) if takes_a_slot else None

        def run(runner, load_seconds):
            with runner_call(runner, path, body, turn=turn) as response:
                content_type = response.headers.get("Content-Type") or JSON_ANSWER
                if not content_type.startswith(EVENT_STREAM):
                    text = read_whole_answer(response).decode(errors="replace")
                    is_whole = not content_type.startswith(JSON_ANSWER) or not reports_a_failure(json_answer(text))
                    self._send_text(200, errors_scrubbed(text), content_type)
                else:
                    is_whole = self._pass_events_through(response, turn)
            if not is_whole:
                self.engine.pool.note_cut_answer(runner)
                if turn is not None:
                    turn.was_cut = True
        self._with_local(model, request, keep_alive, run, turn)

    def _pass_events_through(self, response, turn=None) -> bool:
        line, failure = read_runner_line(response)
        if not line:
            raise RelayUnreachable(500, f"the model runner closed its answer before sending anything{failure}")
        self._start_events()
        watcher = StreamEndWatcher()
        holder = ErrorLineHolder()
        stopped = False
        while line:
            watcher.feed(line)
            self._write_chunk(holder.forward(line))
            if turn is not None and turn.stopped and not watcher.ended and not line.strip():
                stopped = True
                break
            line, failure = read_runner_line(response)
        self._write_chunk(holder.rest())
        if stopped:
            self._write_chunk(error_event(503, str(Preempted())))
        elif not watcher.finished():
            self._write_chunk((b"" if watcher.at_line_start else EVENT_LINE_END) + cut_stream_event(failure))
        self._end_stream()
        return watcher.saw_a_whole_answer

    def _write_chunk(self, chunk: bytes) -> None:
        if not chunk:
            return
        self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
        self.wfile.flush()

    def native_completion(self):
        self._pass_through("/completion")

    def v1_responses(self):
        self._pass_through("/v1/responses")

    def v1_messages(self):
        self._pass_through("/v1/messages")

    def v1_count_tokens(self):
        self._pass_through("/v1/messages/count_tokens", takes_a_slot=False)

    def tokenize(self):
        self._runner_post("/tokenize")

    def detokenize(self):
        self._runner_post("/detokenize")

    def apply_template(self):
        request = self._body()
        model, keep_alive = self._openai_model(request)
        self._refuse_remote(model)
        self.engine.refuse_unserved_chat(model, request)
        body = {"messages": chat_messages(request.get("messages") or [], model)}
        if request.get("tools"):
            body["tools"] = request["tools"]
        self._relay(model, request, keep_alive, "/apply-template", body)

    def infill(self):
        self._runner_post("/infill", writes_text=True, takes_a_slot=True)

    def _named_model(self, request: dict | None = None):
        name = (request or {}).get("model") or self._query().get("model")
        if name:
            return self._model(name)
        loaded = self.engine.pool.loaded()
        if len(loaded) == 1:
            self._refuse_other_models(loaded[0].plan.model)
            return loaded[0].plan.model
        raise RelayError(400, "name the model with ?model=<name> (it is needed when not exactly one model is loaded)")

    def _runner_get(self, path: str, public_part, without: tuple = ()) -> None:
        model = self._named_model()
        self._refuse_remote(model)
        result = {}
        self._with_loaded(model, lambda runner: result.update(payload=runner_json(runner, path)))
        payload = result["payload"]
        if isinstance(payload, dict):
            payload = {key: value for key, value in payload.items() if key not in without}
        self._send_json(200, public_part(payload) if self._lacks_manage() else payload)

    def props(self):
        self._runner_get("/props", public_props, without=PRIVATE_PROPS)

    def slots(self):
        self._runner_get("/slots", public_slots)

    def slot_action(self):
        slot = urlsplit(self.path).path.rsplit("/", 1)[1]
        action = self._query().get("action", "")
        if not slot.isdigit() or action not in SLOT_ACTIONS:
            raise RelayError(400, f"use /slots/<number>?action=<{'|'.join(SLOT_ACTIONS)}>")
        request = self._body()
        model = self._named_model(request)
        self._refuse_remote(model)
        self._refuse_without_manage(f"change the slots of {model.name}")
        body = {key: value for key, value in request.items() if key != "model"}
        if action != "erase":
            check_slot_file_name(body.get("filename"))
        result = {}

        def run(runner, load_seconds):
            if action == "save":
                check_room_for_slot_file(runner.plan.slot_dir, body["filename"])
            result.update(payload=runner_json(runner, f"/slots/{slot}?{urlencode({'action': action})}", body))
        self._with_local(model, {}, self.engine.keep_alive({}, model), run)
        self._send_json(200, result["payload"])

    def lora_adapters(self):
        if self.command == "GET":
            self._runner_get("/lora-adapters", public_adapters)
            return
        request = self._body()
        model = self._named_model(request)
        self._refuse_remote(model)
        self._refuse_without_manage(f"change the adapters of {model.name}")
        adapters = request.get("adapters")
        if not isinstance(adapters, list):
            raise RelayError(400, "adapters must be a list of {id, scale} objects")
        result = {}

        def run(runner, load_seconds):
            runner.prompt_launch = ""
            result.update(payload=runner_json(runner, "/lora-adapters", adapters))
        self._with_local(model, {}, self.engine.keep_alive({}, model), run)
        self._send_json(200, result["payload"])

    def metrics(self):
        seen: set = set()
        lines = engine_samples(len(self.engine.pool.loaded()), self.engine.pool.workers_status())
        for runner in self.engine.pool.loaded():
            try:
                with self.engine.pool.asked_by(runner, self._holder()):
                    text = runner_text(runner, "/metrics")
            except RelayError:
                continue
            lines += labelled_samples(public_metrics(text) if self._lacks_manage() else text, runner.name, seen)
        self._send_text(200, "\n".join(lines) + "\n", "text/plain; version=0.0.4")

    def health(self):
        self._send_json(200, {"status": "ok"})
