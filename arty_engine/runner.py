import hashlib
import http.client
import json
import logging
import math
import os
import re
import secrets
import socket
import subprocess
import threading
import time
import urllib.error
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path

from . import cards as chosen_cards
from . import gpu, loadmode, rpc, system, tuning, wsl
from .autoctx import (KV_BYTES_PER_ELEMENT, ORIGIN_AUTO, ORIGIN_DEFAULT, ORIGIN_MODEL, ORIGIN_REQUEST, ORIGIN_SETTING,
                      PLACEMENT_GPU_AND_RAM, UNKNOWN_CACHE_TYPE_BYTES, AutoContext, MemoryReading, SizingInputs, VISION_BUFFER_MB,
                      choose_on_cards, choose_spilled, gpu_usable_mb, kv_cache_mb, kv_shape, largest_count, usable_mb,
                      usable_ram_mb)
from .scrub import LIBRARY_WORD, UPSTREAM_VARIABLES, hide, line_to_log, scrub, start_scrubbed_log
from .backend import Backend, resolve_backend
from .cardchoices import CHOICES_FILE, FROM_FILE, FROM_NOTHING, SET_IN_WORDS, CardChoices, CardSetting, cards_in_words
from .config import (DEFAULT_RUNTIME_NAME, RELEASE_FOLDER_DEPTH, Config, Runtime, SpeculativeSettings, configured_for,
                     depth_below)
from .durations import FOREVER, parse_keep_alive
from .expertcache import ExpertCacheOptions
from .extras import KEY_ENDING, ExtraRuntimes, needed_environment, without_kept_bytecode
from .gguf import GgufError, whole_number
from .guessahead import ON as GUESSING_ON
from .guessahead import (CHANGED_PARTS, NO_ROOM_FOR_BOTH, PLACE_PARTS, Guess, GuessAhead, changed_parts, installed_server)
from .keys import EVERYBODY, OWNER, caller_of
from .loadmode import LoadChoice, LoadRecords
from .logs import LogFileReader
from .model_settings import (ANY_CARD, AUTO_PARALLEL, BY_LAYER, EXPERT_CACHE_MB, FAIL, GPU_CHOICE, GUESS_AHEAD, IDLE_SETTING,
                             INSIDE_LAYERS, LIST_SEPARATOR, LOADS_WITH, NO_SPLIT, PROMPT_ON_DISK, RPC_ALWAYS, RPC_AUTO, RPC_NEVER,
                             RUNTIME_CHOICE, SPLIT_MODE, CardShare, card_shares, expert_cache_refusal, extra_args_refusal,
                             layout_arguments, layout_for, run_arguments, run_settings, sizing_slots, split_layout, split_refusal,
                             whole_split_refusal)
from .processor import (RUNTIME_DEFAULT, Processor, ThreadChoice, loaded_cpu_library, names_a_flag, read_processor,
                        threads_for_load)
from .processgroup import ProcessGroup
from .promptdisk import ANY_CALLER, PromptKeeper, PromptWork
from .runtime import SERVER, binary_in, locate_binary, runs_a_pinned_release
from .splits import Refusal, SplitRefusals, last_part_of, refusal_in
from .stopping import STOP_POLL_SECONDS, StopSignals, end_process
from .store import Model, ModelNotFound, ModelStore, parse_name
from .timedask import ask_within, seconds_left
from .translate import THINKING_SWITCH, now_iso
from .tuning import (BATCH, CACHE_TYPE, EXPERT_CACHE, GUESSING, MEMORY_KEYS, SPEC_TYPE, SPLIT, THREADS, Findings, Limits, Speeds,
                     Stage, TryFailed, TryInterrupted, TunedChoice, TuningRecords)

log = logging.getLogger("arty-engine.runner")

HEALTH_POLL_SECONDS = 0.25
HEALTH_TIMEOUT_SECONDS = 2
STOP_GRACE_SECONDS = 10
GRACE_WHILE_A_REQUEST_WAITS_SECONDS = 1
REAPER_INTERVAL_SECONDS = 1.0
WAIT_FOR_IDLE_SECONDS = 600
WORKER_RECHECK_SECONDS = 5.0
WORKER_WATCH_SECONDS = 15.0
RANK_POOLING = 4
SLOTS_FOLDER = "slots"
GUESS_FILE = "guess_ahead.json"
KEYS_FOLDER = "keys"
HEALTH_ROUTE, MODELS_ROUTE, CHAT_ROUTE = "/health", "/v1/models", "/v1/chat/completions"
ANOTHER_OWN_ADDRESS = "127.0.0.2"
OPEN_PORT_TIMEOUT_SECONDS = 1
KEY_REFUSED = (401, 403)
KEY_BYTES = 32
PRIVATE_FILE_MODE = 0o600
PRIVATE_FOLDER_MODE = 0o700
LOG_DRAIN_SECONDS = 2
DEATH_WAIT_SECONDS = 3.0
DEATH_POLL_SECONDS = 0.1
LOAD_TIMES_FILE = "load_times.json"
TUNING_FILE = "tuning.json"
TUNING_FOLDER = "tuning"
REFUSED_SPLITS_FILE = "refused_splits.json"
MEASURE_POLL_SECONDS = 0.1
FIRST_ANSWER_TIMEOUT_SECONDS = 120
WARM, TEST, HELD = "warm", "test", "held"
LOAD_TEST, GUESS_TEST, TUNING, RUNTIME_TEST = "load test", "guess test", "tuning", "runtime test"
UNRESTRICTED = ""
LOADED, BUSY, NO_ROOM = "loaded", "busy", "no room"
TOOL_TO_JSON = re.compile(r"\btool\s*\|\s*tojson(?:\(((?:[^()]|\([^()]*\))*)\))?")
COMPACT_SEPARATORS = 'separators=(",", ":")'
RUNTIME_VARIABLE_PREFIX = f"{LIBRARY_WORD.upper()}_ARG_"
SPLIT_MODE_FLAGS = ("-sm", "--split-mode")
SPLIT_MODE_VARIABLE = f"{RUNTIME_VARIABLE_PREFIX}SPLIT_MODE"
CARD_VARIABLE_PREFIXES = ("CUDA_", "HIP_", "ROCR_", "HSA_")
DRAFT_DID_NOT_LOAD = "the model did not load with its measured draft model; the engine log has the details"
DIED_FOR_THIS_REQUEST = "the runtime died with its measured draft model during the request this start answers"
RUNTIME_RAM_MB = 2048
LEAST_RUNTIME_RAM_MB = 512
WEIGHTS_PER_RUNTIME_RAM = 8
CACHE_RAM_FLAGS = ("--cache-ram", "-cram")
CHECK_HINT = "python3 -m arty_engine check, run on the engine's machine with its settings file, says what is missing"


class LoadError(RuntimeError):
    pass


class LoadAborted(LoadError):
    pass


class RunnerExited(LoadError):
    pass


class ExpertCacheRefused(RunnerExited):
    pass


class LoadTestRefused(LoadError):
    pass


class NoRoom(LoadError):
    pass


class RunnerGone(Exception):
    pass


class CutAnswer(Exception):
    pass


WITHOUT_ITS_END = (RunnerGone, CutAnswer, OSError, http.client.HTTPException, json.JSONDecodeError)


class WorkersDown(LoadError):
    pass


class WorkersBusy(WorkersDown):
    pass


def _compact_tool_filter(match: re.Match) -> str:
    existing = (match.group(1) or "").strip()
    if "separators" in existing:
        return match.group(0)
    arguments = f"{existing}, {COMPACT_SEPARATORS}" if existing else COMPACT_SEPARATORS
    return f"tool | tojson({arguments})"


def compact_tool_definitions(template: str) -> str:
    return TOOL_TO_JSON.sub(_compact_tool_filter, template)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


UNREADABLE_NOTE = "free memory could not be read, so default_ctx is used"
UNLOAD_NOTE = "default_ctx is used: it fits once an idle model is unloaded, which loading it does"
LAYOUT_NOTE = "the layout is set by hand, so default_ctx is used"
SHAPE_NOTE = "the model's attention shape is not in its file, so default_ctx is used"
SIZED_BY_THE_ENGINE = (ORIGIN_AUTO, ORIGIN_DEFAULT)
UNQUANTIZED_CACHE_TYPES = ("f32", "f16", "bf16")
CACHE_TYPE_FLAGS = {"-ctk": 0, "--cache-type-k": 0, "-ctv": 1, "--cache-type-v": 1}
UNKNOWN_LIMIT_FOR_DEFAULT = 2 ** 31 - 1
ON_THE_CPU = "=CPU"
LAYERS_FLAGS = ("-ngl", "--gpu-layers", "--n-gpu-layers")
FIT_FLAGS = ("-fit", "--fit")
AUTO_LAYERS = ("auto", "-1")
FIT_OFF = ("off", "disabled", "false", "0")
EXPERTS_OFF_THE_CARD_FLAGS = ("-cmoe", "--cpu-moe", "-ncmoe", "--n-cpu-moe")
OVERRIDE_FLAGS = ("-ot", "--override-tensor")
CACHE_OFF_THE_CARD_FLAGS = ("-nkvo", "--no-kv-offload")
THREAD_SETTINGS = ("threads", "prompt_threads")
BY_HAND_SETTINGS = ("gpu_layers", "tensor_split", "tensor_overrides", "cpu_moe", "cpu_moe_layers", "kv_offload")
MOST_AUTO_SLOTS = 4
FEWER_AUTO_SLOTS = (2, 1)
SLOT_FLAGS = ("-np", "--parallel")
OWN_CONTEXT_OR_GUESSING_FLAGS = ("-c", "--ctx-size", "--spec-type", "-md", "--model-draft", "--rpc")
UNREADABLE_SLOTS = "one slot: free memory could not be read"
UNKNOWN_SHAPE_SLOTS = "one slot: the model's attention shape is not in its file"
EMBEDDING_SLOTS = "one slot: the memory an embedding model takes per slot is not estimated"
GUESSING_SLOTS = "one slot: the model guesses ahead (speculative or guess_ahead)"
WORKER_SLOTS = "one slot: the model is spread over workers on other machines"
BY_HAND_SLOTS = "one slot asked of the engine: extra_args set the slots, context or guessing by hand"


def cache_types_in(extra_args: list, default: str) -> list[str]:
    types = [default, default]
    arguments = [str(item) for item in extra_args]
    for position, argument in enumerate(arguments):
        flag, joined, value = argument.partition("=")
        if flag not in CACHE_TYPE_FLAGS:
            continue
        if not joined:
            value = arguments[position + 1] if position + 1 < len(arguments) else default
        types[CACHE_TYPE_FLAGS[flag]] = value
    return types


def flag_value(extra_args: list, flags: tuple) -> str | None:
    arguments = [str(item) for item in extra_args]
    found = None
    for position, argument in enumerate(arguments):
        flag, joined, value = argument.partition("=")
        if flag in flags:
            found = value if joined else (arguments[position + 1] if position + 1 < len(arguments) else "")
    return found


def asks_for_auto_slots(config: Config, plan) -> bool:
    return plan.run.get("parallel", config.parallel) == AUTO_PARALLEL


def slots_of(config: Config, plan) -> int:
    return plan.fitted_slots if asks_for_auto_slots(config, plan) else plan.run.get("parallel", config.parallel)


def total_context(config: Config, plan) -> int:
    return plan.ctx * plan.fitted_slots if asks_for_auto_slots(config, plan) else plan.ctx


def slots_the_runtime_gets(config: Config, plan) -> int:
    by_hand = flag_value(plan.extra_args, SLOT_FLAGS)
    return gate_slots(slots_of(config, plan) if by_hand is None else by_hand)


def has_several_auto_slots(config: Config, plan) -> bool:
    return asks_for_auto_slots(config, plan) and plan.fitted_slots > 1


def fewer_slots(plan) -> list[int]:
    return [count for count in FEWER_AUTO_SLOTS if count < plan.fitted_slots]


def gate_slots(asked) -> int:
    try:
        count = int(asked)
    except ValueError:
        return 1
    return count if count > 0 else MOST_AUTO_SLOTS


def is_on_the_same_cards(settings: dict, others: dict) -> bool:
    return card_shares(settings) == card_shares(others)


def lays_out_by_hand(settings: dict, load_options: dict) -> bool:
    return (any(key in settings for key in BY_HAND_SETTINGS) or settings.get("fit") is False
            or "gpu_layers" in load_options or len(card_shares(settings)) > 1)


@dataclass
class ChosenContext:
    ctx: int
    origin: str
    capped_from: int = 0
    free_mb: int | None = None
    placement: str = ""
    note: str = ""
    held: bool = False


@dataclass
class LaunchPlan:
    model: Model
    ctx: int
    speculative: SpeculativeSettings
    runtime: Runtime
    runtime_name: str = DEFAULT_RUNTIME_NAME
    draft_path: Path | None = None
    template_file: Path | None = None
    cpu_only: bool = False
    may_leak_thinking: bool = False
    named_thinking_leaker: bool = False
    settings: dict = field(default_factory=dict)
    cards_set_by: str = FROM_FILE
    load_options: dict = field(default_factory=dict)
    workers: tuple = ()
    slot_dir: Path | None = None
    extra_args: list = field(default_factory=list)
    capped_from: int = 0
    ctx_origin: str = ORIGIN_DEFAULT
    ctx_free_mb: int | None = None
    ctx_placement: str = ""
    ctx_note: str = ""
    ctx_held: bool = False
    thread_choice: ThreadChoice = ThreadChoice(RUNTIME_DEFAULT)
    load_choice: LoadChoice = LoadChoice(loadmode.RUNTIME_DEFAULT)
    purpose: str = ""
    guess: Guess = Guess()
    fitted_slots: int = 1
    slots_note: str = ""
    tuned: TunedChoice = TunedChoice()
    expert_cache_flag: str = ""
    expert_cache_note: str = ""
    split_note: str = ""
    ready_by: float | None = None
    asker_left: Callable[[], bool] | None = None
    caller: str = ANY_CALLER
    holder: str = UNRESTRICTED
    without_measured: bool = False

    @property
    def key(self) -> tuple:
        return (self.model.load_digest, self.ctx, self.speculative.draft, self.speculative.spec_type, self.cpu_only,
                json.dumps(self.load_options, sort_keys=True), self.runtime_name, self.without_measured, self.card_shares)

    @property
    def is_shaped_by_a_restricted_key(self) -> bool:
        return self.holder != UNRESTRICTED and (bool(self.load_options) or self.ctx_origin == ORIGIN_REQUEST)

    @property
    def uses_named_runtime(self) -> bool:
        return self.runtime_name != DEFAULT_RUNTIME_NAME

    @property
    def card_shares(self) -> tuple[CardShare, ...]:
        return () if self.cpu_only else card_shares(self.settings)

    @property
    def rpc_mode(self) -> str:
        if self.cpu_only or self.uses_named_runtime or self.card_shares:
            return RPC_NEVER
        return self.settings.get("rpc", RPC_AUTO)

    @property
    def run(self) -> dict:
        chosen_mode = {"load_mode": self.load_choice.mode} if self.load_choice.mode else {}
        return {**self.thread_choice.settings, **chosen_mode, **run_settings(self.tuned.settings), **run_settings(self.settings),
                **self.load_options}

    @property
    def expert_cache_mb(self) -> int:
        return 0 if self.cpu_only else self.run.get(EXPERT_CACHE_MB, 0)

    @property
    def guessing(self) -> SpeculativeSettings:
        return replace(self.speculative, draft=self.speculative.draft or self.guess.draft,
                       spec_type=self.tuned.settings.get(SPEC_TYPE, self.speculative.spec_type))

    @property
    def weight_files(self) -> list[Path]:
        return [path for path in (self.model.model_path, self.model.projector_path, self.draft_path) if path]


def without_threads(settings: dict) -> dict:
    return {key: value for key, value in settings.items() if key not in THREAD_SETTINGS}


def without_expert_cache(settings: dict) -> dict:
    return {key: value for key, value in settings.items() if key != EXPERT_CACHE_MB}


def library_folders(plan: LaunchPlan) -> list[str]:
    own_folder = str(Path(plan.runtime.runner_binary).resolve().parent)
    if plan.uses_named_runtime:
        return [own_folder, *plan.runtime.library_path]
    return [*plan.runtime.library_path, own_folder]


def warn_about_unknown_names(names: set[str], store: ModelStore, setting: str) -> None:
    for name in sorted(names - set(store.names())):
        log.warning("%s in %s matches no installed model, so it has no effect until a model of that name "
                    "is installed", name, setting)


def warn_about_context_settings(config: Config, store: ModelStore) -> None:
    for name, settings in config.model_settings.items():
        ctx, max_ctx = settings.get("ctx"), settings.get("max_ctx")
        if ctx and max_ctx and ctx > max_ctx:
            log.warning("model_settings for %s: ctx %d is above max_ctx %d, so it loads at %d", name, ctx, max_ctx, max_ctx)
        if (ctx or max_ctx) and is_embedding_model(store, name):
            log.warning("model_settings for %s: ctx and max_ctx have no effect on an embedding model", name)


def is_embedding_model(store: ModelStore, name: str) -> bool:
    try:
        return store.get(name).is_embedding
    except ModelNotFound:
        return False
    except (GgufError, OSError, ValueError, RecursionError) as error:
        log.warning("model_settings for %s: could not tell whether it is an embedding model (%s)", name, error)
        return False


def may_leak_thinking(model: Model, template_source: Model, leaker_names: set[str]) -> bool:
    if "thinking" not in model.capabilities:
        return False
    return model.name in leaker_names or THINKING_SWITCH not in template_source.gguf.chat_template


@dataclass(frozen=True)
class CardReadings:
    cards: list[gpu.Card]
    by_process: dict[int, dict[str, int]]


@dataclass(frozen=True)
class RamReading:
    room_mb: int | None
    idle_since: dict[int, float] | None

    def taken_until(self, later: "RamReading") -> int | None:
        is_known = None not in (self.room_mb, later.room_mb, self.idle_since)
        return self.room_mb - later.room_mb if is_known and self.idle_since == later.idle_since else None


@dataclass(frozen=True)
class MeasuredRam:
    needed_mb: int
    off_the_card_mb: int


@dataclass
class Runner:
    plan: LaunchPlan
    port: int
    process: subprocess.Popen
    estimate_mb: int
    load_seconds: float = 0.0
    in_flight: int = 0
    last_used: float = field(default_factory=time.monotonic)
    expires_at: float | None = None
    expires_wall: float | None = None
    stopping: bool = False
    asked_to_end: bool = False
    unload_requested: bool = False
    cancel_at: float | None = None
    cancelled: bool = False
    latest_keep_alive: float | None = None
    latest_keep_alive_noted: bool = False
    latest_holder: str = UNRESTRICTED
    asked_by: dict[str, float | None] = field(default_factory=dict)
    held_until: dict[str, float] = field(default_factory=dict)
    process_memory: Callable[[], dict[int, int]] = gpu.memory_by_process
    cards_at_launch: list[gpu.Card] = field(default_factory=list)
    api_key: str = ""
    log_thread: threading.Thread | None = None
    key_file: Path | None = None
    cpu_library: str = ""
    abandoned: bool = False
    rests: bool = True
    prompt_launch: str = ""
    prompt_work: PromptWork | None = None
    slots: int = 1
    is_extra: bool = False
    restricted_requests: int = 0
    was_left_by_a_restricted_key: bool = False
    ram_settings: tuple | None = None

    @property
    def uses_what_was_measured(self) -> bool:
        return self.is_extra or bool(self.plan.guess.draft)

    @property
    def may_be_broken_by_a_restricted_key(self) -> bool:
        return self.restricted_requests > 0 or self.was_left_by_a_restricted_key

    @property
    def died_for_a_restricted_key(self) -> bool:
        return self.may_be_broken_by_a_restricted_key and self.uses_what_was_measured

    def refusal_of(self, route: str) -> str:
        if not self.is_extra or route == CHAT_ROUTE:
            return ""
        return f"{self.name} runs on {self.plan.runtime_name}, which only answers chats; {route} needs the normal runtime"

    @property
    def ready_route(self) -> str:
        return MODELS_ROUTE if self.is_extra else HEALTH_ROUTE

    @property
    def name(self) -> str:
        return self.plan.model.name

    @property
    def headers(self) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def alive(self) -> bool:
        return self.process.poll() is None and not self.stopping

    def vram_mb(self) -> int:
        return self.process_memory().get(self.process.pid, 0)


def is_reranker(model: Model) -> bool:
    return model.is_embedding and whole_number(model.gguf.arch_value("pooling_type")) == RANK_POOLING


def layout_of(plan: LaunchPlan) -> dict:
    asked = {key: plan.load_options[key] for key in ("gpu_layers", "main_gpu") if key in plan.load_options}
    by_hand = {**layout_for(plan.settings, with_workers=bool(plan.workers)),
               **split_layout(plan.card_shares, plan.settings.get(SPLIT_MODE, BY_LAYER)), **asked}
    kept_by_layers = {SPLIT_MODE: BY_LAYER} if plan.split_note else {}
    return {**layout_for(plan.tuned.settings, with_workers=False), **by_hand, **kept_by_layers}


def passed_on_arguments(plan: LaunchPlan) -> list[str]:
    if plan.model.is_embedding:
        return []
    arguments = [str(item) for item in plan.extra_args]
    names_a_split = bool(chosen_cards.last_value(arguments, SPLIT_MODE_FLAGS))
    return [*arguments, SPLIT_MODE_FLAGS[0], BY_LAYER] if plan.split_note and names_a_split else arguments


def split_mode_of(plan: LaunchPlan) -> str:
    if plan.cpu_only:
        return BY_LAYER
    return (chosen_cards.last_value(passed_on_arguments(plan), SPLIT_MODE_FLAGS) or layout_of(plan).get(SPLIT_MODE)
            or os.environ.get(SPLIT_MODE_VARIABLE) or BY_LAYER)


def with_passed_on_layout(plan: LaunchPlan) -> LaunchPlan:
    arguments = passed_on_arguments(plan)
    layers, fit = chosen_cards.last_value(arguments, LAYERS_FLAGS), chosen_cards.last_value(arguments, FIT_FLAGS)
    asked = {}
    if layers:
        asked["gpu_layers"] = "auto" if layers in AUTO_LAYERS else int(layers) if layers.isdigit() else layers
    if fit:
        asked["fit"] = fit not in FIT_OFF
    return replace(plan, settings={**plan.settings, **asked}, load_options={**plan.load_options, **asked})


def keeps_tensors_on_the_cpu(layout: dict) -> bool:
    return any(item.endswith(ON_THE_CPU) for item in layout.get("tensor_overrides", []))


def places_of_overrides(layout: dict, arguments: list[str]) -> set[str]:
    passed_on = [value if joined else following for argument, following in zip(arguments, [*arguments[1:], ""])
                 for flag, joined, value in [argument.partition("=")] if flag in OVERRIDE_FLAGS]
    overrides = [*layout.get("tensor_overrides", []), *(part for override in passed_on for part in override.split(","))]
    return {override.rpartition("=")[2] for override in overrides}


def is_laid_out_on_the_cpu(plan: LaunchPlan) -> bool:
    layout = layout_of(plan)
    layers, listed = layout.get("gpu_layers"), whole_number(plan.model.gguf.arch_value("block_count"))
    keeps_layers = isinstance(layers, int) and (layers == 0 or layers < (listed or 0))
    keeps_experts = bool(plan.model.gguf.expert_bytes) and bool(layout.get("cpu_moe") or layout.get("cpu_moe_layers"))
    return keeps_layers or keeps_experts or keeps_tensors_on_the_cpu(layout) or plan.run.get("kv_offload") is False


def experts_in_ram_mb(plan: LaunchPlan, expert_mb: int) -> int | None:
    layout = layout_of(plan)
    if layout.get("cpu_moe"):
        return expert_mb
    if "cpu_moe_layers" in layout:
        return tuning.expert_layers(plan.model.gguf, expert_mb).in_ram_mb(layout["cpu_moe_layers"])
    return 0 if layout.get("gpu_layers") == tuning.ALL_LAYERS and "tensor_overrides" not in layout else None


def layers_in_ram_mb(plan: LaunchPlan, whole_mb: int, names_of_cards: Callable[[], set[str]]) -> int:
    layout, arguments = layout_of(with_passed_on_layout(plan)), passed_on_arguments(plan)
    places = places_of_overrides(layout, arguments)
    if names_a_flag(arguments, EXPERTS_OFF_THE_CARD_FLAGS) or places and not places <= names_of_cards():
        return whole_mb
    on_card, listed = layout.get("gpu_layers"), whole_number(plan.model.gguf.arch_value("block_count"))
    if not isinstance(on_card, int):
        return 0
    if listed <= 0:
        return whole_mb
    with_the_output_layer = listed + 1
    in_ram = min(max(with_the_output_layer - on_card, 0), listed)
    return math.ceil(whole_mb * in_ram / listed)


def keeps_cache_in_ram(plan: LaunchPlan) -> bool:
    return plan.run.get("kv_offload") is False or names_a_flag(passed_on_arguments(plan), CACHE_OFF_THE_CARD_FLAGS)


def keeps_part_in_ram(plan: LaunchPlan) -> bool:
    return plan.ctx_placement == PLACEMENT_GPU_AND_RAM or is_laid_out_on_the_cpu(plan)


def runtime_fits_layers(plan: LaunchPlan) -> bool:
    layout = layout_of(plan)
    by_hand = any(layout.get(key) for key in ("tensor_split", "tensor_overrides", "cpu_moe", "cpu_moe_layers"))
    return layout.get("fit", True) and layout.get("gpu_layers", "auto") == "auto" and not by_hand


def placement_arguments(plan: LaunchPlan) -> list[str]:
    if plan.cpu_only:
        return ["-ngl", "0", "--device", "none"]
    arguments = []
    if plan.workers:
        arguments += ["--rpc", ",".join(worker.address for worker in plan.workers)]
    if plan.expert_cache_flag and plan.expert_cache_mb:
        arguments += [plan.expert_cache_flag, str(plan.expert_cache_mb)]
    return arguments + layout_arguments(layout_of(plan))


def build_arguments(config: Config, plan: LaunchPlan, port: int, key_file: Path | None = None) -> list[str]:
    model = plan.model
    run = plan.run
    arguments = [plan.runtime.runner_binary, "--model", str(model.model_path), "--host", "127.0.0.1", "--port", str(port),
                 "--no-webui", "--offline", "-c", str(total_context(config, plan)), "-np", str(slots_of(config, plan)), "-a", model.name,
                 "--fit-target", str(config.fit_target_mb), "--no-warmup", "--metrics"]
    if key_file:
        arguments += ["--api-key-file", str(key_file)]
    if plan.slot_dir:
        arguments += ["--slot-save-path", str(plan.slot_dir)]
    arguments += placement_arguments(plan) + run_arguments(run) + plan.thread_choice.binding_arguments
    if model.is_embedding:
        mode = "--rerank" if is_reranker(model) else "--embedding"
        return arguments + [mode, "-b", str(plan.ctx), "-ub", str(plan.ctx)]
    kv_cache_type = run.get("kv_cache_type", config.kv_cache_type)
    arguments += ["--jinja", "--reasoning-format", "deepseek", "-fa", run.get("flash_attn", config.flash_attn),
                  "-ctk", kv_cache_type, "-ctv", kv_cache_type, "-b", str(run.get("batch", config.batch)),
                  "-ub", str(run.get("ubatch", config.ubatch)), "--cache-ram", str(config.cache_ram_mb)]
    if model.projector_path:
        arguments += ["--mmproj", str(model.projector_path)]
    for adapter in model.adapter_paths:
        arguments += ["--lora", str(adapter)]
    if plan.template_file:
        arguments += ["--chat-template-file", str(plan.template_file)]
    arguments += speculative_arguments(config, plan, kv_cache_type)
    return arguments + passed_on_arguments(plan)


def prompt_cache_mb(config: Config, plan: LaunchPlan) -> int:
    if plan.model.is_embedding:
        return 0
    by_hand = flag_value(plan.extra_args, CACHE_RAM_FLAGS) or ""
    most_mb = int(by_hand) if by_hand.lstrip("-").isdigit() else config.cache_ram_mb
    has_no_limit = most_mb < 0
    return Config.cache_ram_mb if has_no_limit else most_mb


def runtime_ram_mb(plan: LaunchPlan) -> int:
    weights_mb = sum(path.stat().st_size for path in plan.weight_files) // gpu.MIB
    return min(RUNTIME_RAM_MB, LEAST_RUNTIME_RAM_MB + weights_mb // WEIGHTS_PER_RUNTIME_RAM)


def launch_fingerprint(config: Config, plan: LaunchPlan, backend_name: str) -> str:
    without_timed_mode = replace(plan, load_choice=LoadChoice(plan.load_choice.why), slot_dir=None)
    arguments = build_arguments(config, without_timed_mode, 0)
    lora_files = [Path(adapter["path"]) for adapter in plan.run.get("lora", [])]
    files = [(str(path), path.stat().st_size, path.stat().st_mtime_ns)
             for path in [*plan.weight_files, *plan.model.adapter_paths, *lora_files]]
    template = plan.template_file.read_text() if plan.template_file else plan.model.gguf.chat_template
    variables = sorted(item for item in os.environ.items() if item[0].startswith(RUNTIME_VARIABLE_PREFIX))
    runtime = loadmode.runtime_identity(plan.runtime_name, plan.runtime.runner_binary)
    facts = [arguments[1:], plan.model.load_digest, files, template, variables, runtime, backend_name]
    return hashlib.sha256(json.dumps(facts).encode()).hexdigest()


def start_settings(config: Config, backend_name: str, plan: LaunchPlan) -> str:
    without_what_varies = replace(plan, ctx=0, thread_choice=ThreadChoice(RUNTIME_DEFAULT), guess=Guess())
    context = [plan.settings.get("ctx"), plan.settings.get("max_ctx"), plan.model.params.get("num_ctx"), config.default_ctx,
               config.auto_sizing]
    variables = sorted(item for item in os.environ.items()
                       if UPSTREAM_VARIABLES.match(item[0]) or item[0].startswith(CARD_VARIABLE_PREFIXES))
    facts = [launch_fingerprint(config, without_what_varies, backend_name), context, variables, library_folders(plan)]
    return hashlib.sha256(json.dumps(facts).encode()).hexdigest()


def ram_settings(config: Config, backend_name: str, plan: LaunchPlan) -> tuple:
    at_any_context_and_threads = replace(
        plan, ctx=0, thread_choice=ThreadChoice(RUNTIME_DEFAULT), settings=without_threads(plan.settings),
        load_options=without_threads(plan.load_options), tuned=replace(plan.tuned, settings=without_threads(plan.tuned.settings)))
    return launch_fingerprint(config, at_any_context_and_threads, backend_name), plan.load_choice.mode, plan.card_shares


def speculative_arguments(config: Config, plan: LaunchPlan, kv_cache_type: str) -> list[str]:
    settings = plan.guessing
    arguments = []
    if plan.draft_path:
        arguments += ["--model-draft", str(plan.draft_path), "-ngld", "all", "--spec-draft-n-max", str(settings.draft_max),
                      "--spec-draft-n-min", str(settings.draft_min), "--spec-draft-p-min", str(settings.draft_p_min),
                      "-ctkd", kv_cache_type, "-ctvd", kv_cache_type]
    if settings.spec_type:
        arguments += ["--spec-type", settings.spec_type]
        if settings.ngram_min:
            arguments += ["--spec-ngram-mod-n-min", str(settings.ngram_min)]
        if settings.ngram_max:
            arguments += ["--spec-ngram-mod-n-max", str(settings.ngram_max)]
    return arguments + list(plan.guess.arguments)


class RunnerPool:
    def __init__(self, config: Config, store: ModelStore, launcher=subprocess.Popen, memory=None, backend: Backend | None = None,
                 prober=rpc.probe, memories=None, ram=None, processor: Processor | None = None, disks=loadmode.disk_of,
                 lock_limit=loadmode.lock_limit_bytes, drop_cache=None, cards=None, card_metrics=None):
        self.backend = backend or resolve_backend(config)
        self.runtime_folder = config.runtime_folder
        self.config = replace(config, runner_binary=locate_binary(self.backend.runner_binary, SERVER),
                              library_path=list(self.backend.library_path))
        self.health = rpc.WorkerHealth(config.workers, prober=prober)
        self.store = store
        self.resolve_name = lambda name: name
        self.leaker_names = {parse_name(name).display for name in config.thinking_leakers}
        warn_about_unknown_names(self.leaker_names, store, "thinking_leakers")
        warn_about_unknown_names({parse_name(name).display for name in config.model_settings}, store, "model_settings")
        warn_about_context_settings(config, store)
        warn_about_unknown_names({parse_name(config.main_model).display} if config.main_model else set(), store, "main_model")
        self.extra_launcher = ProcessGroup if launcher is subprocess.Popen else launcher
        self.launcher = self.extra_launcher if system.current().is_mac else launcher
        self.memory = memory or partial(gpu.card_memory, self.backend.memory_backend)
        self.memories = memories or (partial(self._cards_from, memory) if memory else partial(gpu.card_memories, self.backend.memory_backend))
        self.cards = cards or partial(gpu.listed_cards, self.backend.memory_backend)
        self._keep_the_budget_within_shared_memory()
        self.card_links = partial(gpu.card_links, self.backend.memory_backend)
        self.card_metrics = card_metrics or partial(gpu.card_metrics, self.backend.memory_backend)
        self.ram = ram or gpu.host_memory_available_mb
        self.ram_under_limit = gpu.room_before_the_kernel_kills_mb
        self.measured_ram: dict[tuple, dict[int, MeasuredRam]] = {}
        self.processor = processor or read_processor()
        self.process_memory = partial(gpu.memory_by_process, self.backend.name)
        self.process_memory_by_card = partial(gpu.memory_by_process_and_card, self.backend.name)
        self.runners: dict[str, Runner] = {}
        self.loading: dict[int, Runner] = {}
        self.started: list[Runner] = []
        self.starting = 0
        self.stop_signals = StopSignals()
        self.state = threading.Condition()
        self.load_lock = threading.RLock()
        self.test_lock = threading.Lock()
        self.waiting: Counter[str] = Counter()
        self.awaited: Counter[str] = Counter()
        self.queued = lambda name: False
        self.swap_began = lambda: None
        self.load_needed = lambda: None
        self.crashes: Counter[str] = Counter()
        self.rested: set[str] = set()
        self.retired: Runner | None = None
        self.evictions = 0
        self.closing = False
        self.disks = disks
        self.lock_limit = lock_limit
        self.drop_cache = drop_cache or (loadmode.drop_from_cache if hasattr(os, "posix_fadvise") else None)
        self.state_dir = Path(config.state_dir)
        self.extras = ExtraRuntimes(config)
        self.card_choices = CardChoices(self.state_dir / CHOICES_FILE)
        self.expert_cache = ExpertCacheOptions(self.backend.name)
        self.records = LoadRecords(self.state_dir / LOAD_TIMES_FILE)
        self.tuning = TuningRecords(self.state_dir / TUNING_FILE)
        self.refused_splits = SplitRefusals(self.state_dir / REFUSED_SPLITS_FILE)
        self.card_names = gpu.nvidia_names if self.backend.memory_backend in gpu.NVIDIA_BACKENDS else list
        self.prompts = PromptKeeper(self, self.state_dir / SLOTS_FOLDER, safe_file_name)
        self.guesses = GuessAhead(config, self.backend, self.state_dir / GUESS_FILE,
                                  partial(start_settings, self.config, self.backend.name), self._installed_draft)
        self._remove_stale_key_files()
        self._reaper = threading.Thread(target=self._reap_forever, name="keep-alive-reaper", daemon=True)
        self._watcher = threading.Thread(target=self._watch_workers_forever, name="rpc-worker-watch", daemon=True)

    def _keep_the_budget_within_shared_memory(self) -> None:
        card = self.memory() if self.backend.shares_memory_with_the_processor else None
        if card and card.total_mb < self.config.vram_budget_mb:
            log.info("vram_budget_mb is %d, but the system lets its graphics use %d MiB, so the engine keeps to that",
                     self.config.vram_budget_mb, card.total_mb)
            self.config = replace(self.config, vram_budget_mb=card.total_mb)

    def _off_device_bytes(self, model: Model) -> int:
        return 0 if self.backend.shares_memory_with_the_processor else model.gguf.per_layer_embedding_bytes

    def start_reaper(self) -> None:
        self._reaper.start()
        if self.config.prompt_disk_mb:
            self.prompts.start()
        if self.health.workers:
            self._watcher.start()

    def plan(self, model: Model, ctx: int | None, cpu_only: bool = False, load_options: dict | None = None,
             without_measured: bool = False, card_setting: CardSetting | None = None) -> LaunchPlan:
        cpu_only = cpu_only or self.backend.runs_everything_on_the_cpu
        extra = "" if without_measured else self.extras.chosen_for(model, cpu_only, self.resolve_name)
        if extra:
            plan = self.plan_on(extra, model, ctx, cpu_only, load_options, card_setting)
            if self._is_measured_for(plan):
                return plan
        plan = self.plan_on(self.normal_runtime_of(model), model, ctx, cpu_only, load_options, card_setting)
        return replace(plan, without_measured=without_measured)

    def card_setting(self, name: str) -> CardSetting:
        return self.card_choices.over(self.config.settings_for(name, self.resolve_name), name, self.resolve_name)

    def _card_setting_at_start(self, name: str) -> CardSetting | None:
        with self.state:
            held = self.runners.get(name)
            if held is None or not held.alive:
                return None
            gpu_at_start, set_by = held.plan.settings.get(GPU_CHOICE, ANY_CARD), held.plan.cards_set_by
        return CardSetting({**self.config.settings_for(name, self.resolve_name), GPU_CHOICE: gpu_at_start}, set_by)

    def card_settings(self) -> dict[str, CardSetting]:
        named = {parse_name(self.resolve_name(parse_name(name).display)).display
                 for name in [*self.config.model_settings, *self.card_choices.choices]}
        found = {name: self.card_setting(name) for name in sorted(named)}
        return {name: setting for name, setting in found.items() if setting.set_by != FROM_NOTHING or setting.note}

    def normal_runtime_of(self, model: Model) -> str:
        return self.config.settings_for(model.name, self.resolve_name).get(RUNTIME_CHOICE, DEFAULT_RUNTIME_NAME)

    def measured_place(self, plan: LaunchPlan, extra_stamp: list | None = None) -> dict | None:
        name = self.normal_runtime_of(plan.model)
        found = self.guesses.identity(replace(plan, runtime_name=name, runtime=self._configured_runtime(name)))
        place = self.guesses.place(plan)
        try:
            return {**found, **place, "extra": extra_stamp or self.extras.stamp_of(plan.runtime_name)} if found and place else None
        except OSError as error:
            log.warning("%s is not used for %s: its files cannot be stamped: %s", plan.runtime_name, plan.model.name, error)
            return None

    def _is_measured_for(self, plan: LaunchPlan) -> bool:
        measurement = self.extras.measurement_of(plan.model.name, self.resolve_name)
        if measurement and self._is_running_already(plan):
            return True
        runs_on_the_normal_one = self._is_running_already(replace(plan, runtime_name=self.normal_runtime_of(plan.model)))
        place = self.measured_place(plan) if measurement and not runs_on_the_normal_one else None
        if place is None:
            return False
        parts = {**CHANGED_PARTS, **PLACE_PARTS, "extra": "extra runtime"}
        if not changed_parts(measurement["identity"], place, parts):
            return True
        without_the_request = self.measured_place(replace(plan, load_options={}), place["extra"])
        lasting_parts = {part: words for part, words in parts.items() if part != "context"}
        changed = changed_parts(measurement["identity"], without_the_request, lasting_parts) if without_the_request else []
        if changed:
            self.extras.go_back(plan.model.name, plan.runtime_name, f"the measurement is void because the {' and the '.join(changed)} "
                                "changed", self.resolve_name, until_the_card_is_back=changed == [CHANGED_PARTS["card"]])
        return False

    def _is_running_already(self, plan: LaunchPlan) -> bool:
        with self.state:
            runner = self.runners.get(plan.model.name)
            return bool(runner and runner.alive and runner.plan.key == plan.key)

    def plan_on(self, runtime_name: str, model: Model, ctx: int | None, cpu_only: bool = False,
                load_options: dict | None = None, card_setting: CardSetting | None = None) -> LaunchPlan:
        card_setting = card_setting or self.card_setting(model.name)
        settings = card_setting.settings
        resolve = self.resolve_name
        speculative = SpeculativeSettings() if model.is_embedding or cpu_only else self.config.speculative_for(model.name, resolve)
        sized_by = without_expert_cache(settings) if self.extras.is_extra(runtime_name) else settings
        chosen = self._choose_context(model, ctx, sized_by, speculative, cpu_only, dict(load_options or {}))
        ctx = chosen.ctx
        load_options = dict(load_options or {})
        if card_shares(settings):
            load_options.pop("main_gpu", None)
        if load_options.get("batch", 0) > ctx:
            load_options["batch"] = ctx
        plan = LaunchPlan(model=model, ctx=ctx, speculative=speculative, runtime=self._configured_runtime(runtime_name),
                          runtime_name=runtime_name, cpu_only=cpu_only, settings=settings, load_options=load_options,
                          cards_set_by=card_setting.set_by,
                          slot_dir=self.state_dir / SLOTS_FOLDER / safe_file_name(model.name),
                          extra_args=self.config.extra_args_for(model.name, resolve), capped_from=chosen.capped_from,
                          ctx_origin=chosen.origin, ctx_free_mb=chosen.free_mb, ctx_placement=chosen.placement,
                          ctx_note=chosen.note, ctx_held=chosen.held, caller=self.unnamed_caller)
        if speculative.draft:
            plan.draft_path = self.store.get(resolve(speculative.draft)).model_path
        donor = self.store.template_donor(model)
        plan.template_file = self._launch_template(model, donor)
        leakers = {resolve(name) for name in self.leaker_names}
        plan.may_leak_thinking = may_leak_thinking(model, donor or model, leakers)
        plan.named_thinking_leaker = model.name in leakers
        return plan

    def _installed_draft(self, name: str) -> Model | None:
        try:
            return self.store.get(self.resolve_name(name))
        except (ModelNotFound, GgufError, OSError, ValueError):
            return None

    @staticmethod
    def _cards_from(memory) -> list[gpu.GpuMemory]:
        card = memory()
        return [card] if card else []

    def _choose_context(self, model: Model, asked, settings: dict, speculative: SpeculativeSettings, cpu_only: bool,
                        load_options: dict) -> ChosenContext:
        if model.is_embedding:
            return ChosenContext(model.context_length or self.config.default_ctx,
                                 ORIGIN_MODEL if model.context_length else ORIGIN_DEFAULT)
        asked = int(asked or 0)
        auto = None
        note = ""
        if asked:
            ctx, origin = asked, ORIGIN_REQUEST
        elif settings.get("ctx"):
            ctx, origin = settings["ctx"], ORIGIN_SETTING
        elif model.params.get("num_ctx"):
            ctx, origin = int(model.params["num_ctx"]), ORIGIN_MODEL
        else:
            auto, note = self._auto_context(model, settings, speculative, cpu_only, load_options)
            ctx, origin = (auto.ctx, auto.origin) if auto else (self.config.default_ctx, ORIGIN_DEFAULT)
        capped_from = 0
        if settings.get("max_ctx") and ctx > settings["max_ctx"]:
            capped_from = asked if asked > settings["max_ctx"] else 0
            ctx = settings["max_ctx"]
        if model.context_length:
            ctx = min(ctx, model.context_length)
        if auto:
            return ChosenContext(ctx, origin, capped_from, auto.free_mb, auto.placement, auto.note, auto.held)
        return ChosenContext(ctx, origin, capped_from, note=note)

    def _auto_context(self, model: Model, settings: dict, speculative: SpeculativeSettings, cpu_only: bool,
                      load_options: dict) -> tuple[AutoContext | None, str]:
        if not self.config.auto_sizing:
            return None, ""
        if lays_out_by_hand(settings, load_options):
            return None, LAYOUT_NOTE
        held = self._held_auto_runner(model.name, cpu_only, settings)
        if held:
            return held, ""
        with self._wanted_lock(model.name):
            held = self._held_auto_runner(model.name, cpu_only, settings)
            if held:
                return held, ""
            return self._measured_context(model, settings, speculative, cpu_only)

    @contextmanager
    def _wanted_lock(self, name: str):
        self.load_needed()
        with self.state:
            self.waiting[name] += 1
        try:
            self.load_lock.acquire()
        finally:
            with self.state:
                self.waiting[name] -= 1
        try:
            yield
        finally:
            self.load_lock.release()

    def _held_auto_runner(self, name: str, cpu_only: bool, settings: dict) -> AutoContext | None:
        with self.state:
            held = self.runners.get(name)
            if (held and held.alive and held.plan.ctx_origin in SIZED_BY_THE_ENGINE and held.plan.cpu_only == cpu_only
                    and is_on_the_same_cards(held.plan.settings, settings)):
                return AutoContext(held.plan.ctx, True, held.plan.ctx_placement, held.plan.ctx_free_mb or 0, held.plan.ctx_note,
                                   held.plan.ctx_origin, held=True)
        return None

    def _measured_context(self, model: Model, settings: dict, speculative: SpeculativeSettings,
                          cpu_only: bool) -> tuple[AutoContext | None, str]:
        run = run_settings(settings)
        shapes = self._cache_shapes(model, run, speculative)
        if any(shape.is_unknown for shape in shapes):
            return None, SHAPE_NOTE
        try:
            weights = self._weights_mb(model, speculative)
            reading = self._memory_reading(model.name, settings, cpu_only)
        except (OSError, ValueError, ModelNotFound) as error:
            log.warning("could not read memory to size the context of %s (%s); using default_ctx", model.name, error)
            return None, UNREADABLE_NOTE
        if reading is None:
            return None, UNREADABLE_NOTE
        return self._best_context(model, settings, cpu_only, self._sizing_inputs(model, run, shapes, weights, reading, cpu_only))

    def _cache_shapes(self, model: Model, run: dict, speculative: SpeculativeSettings) -> tuple:
        parallel, ubatch = sizing_slots(run.get("parallel", self.config.parallel)), run.get("ubatch", self.config.ubatch)
        models = [model] + ([self.store.get(self.resolve_name(speculative.draft))] if speculative.draft else [])
        return tuple(kv_shape(found.gguf, parallel, ubatch) for found in models)

    def _sizing_inputs(self, model: Model, run: dict, shapes: tuple, weights: tuple[int, int], reading: MemoryReading,
                       cpu_only: bool) -> SizingInputs:
        cache_type = run.get("kv_cache_type", self.config.kv_cache_type)
        limit = model.context_length or UNKNOWN_LIMIT_FOR_DEFAULT
        weights_mb, off_device_mb = weights
        return SizingInputs(shapes=shapes, cache_type=cache_type, weights_mb=weights_mb, off_device_mb=off_device_mb,
                            expert_mb=int(model.gguf.expert_bytes / gpu.MIB), reading=reading, cpu_only=cpu_only,
                            model_limit=model.context_length, overhead_mb=self.config.load_overhead_mb,
                            ubatch=run.get("ubatch", self.config.ubatch),
                            heads=largest_count(model.gguf.arch_value("attention.head_count")),
                            flash_attention=self._flash_attention_applies(run, cache_type, model.name),
                            good_enough=min(self.config.default_ctx, limit),
                            fixed_mb=(VISION_BUFFER_MB if model.projector_path else 0) + run.get(EXPERT_CACHE_MB, 0))

    def _best_context(self, model: Model, settings: dict, cpu_only: bool, inputs: SizingInputs) -> tuple[AutoContext | None, str]:
        chosen = choose_on_cards(inputs)
        if chosen is None:
            return None, UNREADABLE_NOTE
        if chosen.fits:
            return chosen, ""
        if not cpu_only:
            credited_reading = self._memory_reading(model.name, settings, cpu_only, credit_idle=True)
            if credited_reading is None:
                return None, UNREADABLE_NOTE
            credited = replace(inputs, reading=credited_reading)
            if choose_on_cards(credited).fits:
                return None, UNLOAD_NOTE
            chosen = choose_spilled(credited)
            if chosen is None:
                chosen = choose_on_cards(credited)
                log.warning("%s: %s; using default_ctx %d", model.name, chosen.note, self.config.default_ctx)
                return None, f"{chosen.note}, so default_ctx {self.config.default_ctx} is used and the runtime fits what it can"
            if chosen.fits:
                return chosen, ""
        log.warning("%s: %s; using default_ctx %d", model.name, chosen.note, self.config.default_ctx)
        return None, f"{chosen.note}, so default_ctx {self.config.default_ctx} is used"

    def _weights_mb(self, model: Model, speculative: SpeculativeSettings) -> tuple[int, int]:
        off_device = self._off_device_bytes(model)
        size = model.model_path.stat().st_size - off_device
        if model.projector_path:
            size += model.projector_path.stat().st_size
        if speculative.draft:
            size += self.store.get(self.resolve_name(speculative.draft)).model_path.stat().st_size
        return int(size / gpu.MIB), int(off_device / gpu.MIB)

    def _memory_reading(self, name: str, settings: dict, cpu_only: bool, credit_idle: bool = False,
                        credit_busy: bool = False) -> MemoryReading | None:
        ram = self.ram()
        if cpu_only:
            return MemoryReading(ram_free_mb=ram)
        shares = card_shares(settings)
        cards = chosen_cards.chosen_memories(shares, self.cards()) if shares else self._cards_the_runner_can_use(settings)
        if not cards:
            return None
        with self.state:
            own = self.runners.get(name)
            alive = [runner for runner in self.runners.values() if runner.alive]
        leaving = [runner for runner in alive if runner is own or credit_busy or (credit_idle and runner.in_flight == 0)
                   or not self.may_share(name, runner.name)]
        staying = [runner for runner in alive if runner not in leaving]
        if shares:
            readings = self._read_cards()
            returned = int(sum(runner.estimate_mb if self._is_counted_in_full(runner, readings)
                               else sum(self._mb_on_card(runner, share.id, readings) for share in shares) for runner in leaving))
        else:
            measured = self.process_memory() if leaving else {}
            returned = sum(measured.get(runner.process.pid) or runner.estimate_mb for runner in leaving)
        free = [card.free_mb for card in cards]
        free[0] += returned
        if self.backend.shares_memory_with_the_processor:
            ram = gpu.left_beside_the_card_mb(ram, cards[0].free_mb)
            free[0] = min(free[0], cards[0].total_mb)
        others = sum(runner.estimate_mb for runner in staying)
        return MemoryReading(gpu_free_mb=tuple(sorted(free, reverse=True)), ram_free_mb=ram,
                             gpu_cap_mb=max(0, self.config.vram_budget_mb - others))

    def _reading_for_launch(self, plan: LaunchPlan) -> MemoryReading | None:
        reading = self._memory_reading(plan.model.name, plan.settings, plan.cpu_only)
        shares = plan.card_shares
        if reading is None or len(shares) < 2:
            return reading
        with self.state:
            leaving = [runner for runner in self.runners.values() if runner.name == plan.model.name]
            room = self._room_without(leaving, shares, self._read_cards())
        if room is None:
            return None
        return replace(reading, gpu_free_mb=tuple(int(room * chosen_cards.share_on(shares, {share.id})) for share in shares))

    def free_memory_for(self, name: str, settings: dict, cpu_only: bool) -> MemoryReading | None:
        return self._memory_reading(name, settings, cpu_only, credit_idle=True)

    def _flash_attention_applies(self, run: dict, cache_type: str, name: str) -> bool:
        setting = run.get("flash_attn", self.config.flash_attn)
        extra_args = self.config.extra_args_for(name, self.resolve_name)
        types = cache_types_in(extra_args, cache_type)
        return setting == "on" or (setting == "auto" and not any(kind in UNQUANTIZED_CACHE_TYPES for kind in types))

    def _cards_the_runner_can_use(self, settings: dict) -> list[gpu.GpuMemory] | None:
        nvidia = self.backend.name in gpu.NVIDIA_BACKENDS
        visible = os.environ.get("CUDA_VISIBLE_DEVICES" if nvidia else "HIP_VISIBLE_DEVICES")
        everything = list(self.memories())
        by_uuid = nvidia and gpu.names_cards_by_uuid(visible)
        cards = gpu.cards_by_uuid(everything, gpu.nvidia_uuids(), visible) if by_uuid else gpu.visible_cards(everything, visible)
        if cards is None:
            return None
        if "devices" in settings:
            cards = gpu.named_devices(cards, settings["devices"])
            if cards is None:
                return None
        if settings.get("split_mode") == NO_SPLIT:
            cards = cards[settings.get("main_gpu", 0):][:1]
        if nvidia and not by_uuid:
            return gpu.smallest_cards(everything, cards, gpu.nvidia_names)
        return cards

    def _configured_runtime(self, name: str) -> Runtime:
        if name == DEFAULT_RUNTIME_NAME:
            return Runtime(runner_binary=self.config.runner_binary, library_path=list(self.config.library_path))
        if self.extras.is_extra(name):
            return self.extras.runtime(name)
        return self.config.named_runtime(name, list(self.config.library_path))

    def _installed_runtime(self, plan: LaunchPlan) -> Runtime:
        if self.extras.is_extra(plan.runtime_name):
            return plan.runtime
        configured = Path(plan.runtime.runner_binary)
        binary = configured if configured.is_file() else binary_in(configured, SERVER) if configured.is_dir() else None
        problem = self._runtime_server_problem(binary)
        if problem:
            log.error("%s runs on runtime %s, but %s; looked at %s", plan.model.name, plan.runtime_name, problem, configured)
            raise LoadError(f"{plan.model.name} runs on runtime {plan.runtime_name}, but {problem}; install that runtime or "
                            f"change named_runtimes.{plan.runtime_name} (the engine log names the path it looked at)")
        return replace(plan.runtime, runner_binary=str(binary))

    def _on_installed_runtime(self, plan: LaunchPlan) -> LaunchPlan:
        if plan.uses_named_runtime:
            plan = replace(plan, runtime=self._installed_runtime(plan))
        if not self._uses_expert_cache(plan):
            return plan
        flag, problem = self._expert_cache_option(plan)
        problem = problem or self._expert_cache_obstacle(plan)
        if problem and self.extras.has_gone_back(plan.model.name, self.resolve_name):
            log.warning("%s went back to the normal runtime and loads there without %s %d: %s", plan.model.name, EXPERT_CACHE_MB,
                        plan.expert_cache_mb, problem)
            return replace(plan, settings=without_expert_cache(plan.settings))
        if problem:
            raise LoadError(f"{plan.model.name} cannot be loaded with {EXPERT_CACHE_MB} {plan.expert_cache_mb} in model_settings: "
                            f"{problem}")
        return replace(plan, expert_cache_flag=flag)

    def _uses_expert_cache(self, plan: LaunchPlan) -> bool:
        return bool(plan.expert_cache_mb) and not self.extras.is_extra(plan.runtime_name)

    def _expert_cache_option(self, plan: LaunchPlan) -> tuple[str, str]:
        return self.expert_cache.remembered(plan.runtime)

    def _may_use_expert_cache(self, model: Model, cpu_only: bool) -> bool:
        if cpu_only or self.backend.runs_everything_on_the_cpu:
            return False
        by_hand = EXPERT_CACHE_MB in self.config.settings_for(model.name, self.resolve_name)
        return by_hand or bool(model.gguf.expert_bytes) and self.tuning.has_winner_with(EXPERT_CACHE_MB)

    def _learn_expert_cache_if_used(self, model: Model, cpu_only: bool = False) -> None:
        if self._may_use_expert_cache(model, cpu_only):
            self._learn_expert_cache(model)

    def _learn_expert_cache(self, model: Model) -> None:
        plan = self._plan_on_its_normal_runtime(model)
        try:
            runtime = self._installed_runtime(plan) if plan.uses_named_runtime else plan.runtime
        except LoadError:
            return
        self.expert_cache.option_of(runtime, library_folders(replace(plan, runtime=runtime)))

    def _with_tuned(self, plan: LaunchPlan, choice: TunedChoice) -> LaunchPlan:
        plan = replace(plan, tuned=choice)
        return replace(plan, expert_cache_flag=self._expert_cache_option(plan)[0]) if self._uses_expert_cache(plan) else plan

    def _expert_cache_obstacle(self, plan: LaunchPlan) -> str:
        if not plan.model.gguf.expert_bytes:
            return tuning.NO_EXPERTS
        if self._would_use_workers(plan):
            return ""
        inputs = self._inputs_with(plan, {}, lambda plan: self._memory_reading(plan.model.name, plan.settings, plan.cpu_only,
                                                                               credit_busy=True))
        return "" if inputs is None or self._holds_expert_cache(plan, inputs) else tuning.NO_ROOM_FOR_EXPERTS

    def _holds_expert_cache(self, plan: LaunchPlan, inputs: SizingInputs) -> bool:
        if not plan.expert_cache_mb:
            return True
        in_ram_mb = experts_in_ram_mb(plan, inputs.expert_mb)
        in_ram_mb = inputs.expert_mb if in_ram_mb is None else in_ram_mb
        return tuning.room_on_cards_mb(inputs, total_context(self.config, plan), in_ram_mb) >= 0

    def _runtime_server_problem(self, binary: Path | None) -> str:
        if binary is None:
            return "no runtime server was found"
        real = Path(os.path.realpath(binary))
        if real == Path(os.path.realpath(self.config.runner_binary)):
            return "its runtime server is the default runtime's server"
        if depth_below(real, self.runtime_folder) < RELEASE_FOLDER_DEPTH:
            return "its runtime server is not inside a release folder in the runtime folder"
        if not os.access(binary, os.X_OK):
            return "its runtime server is not executable"
        return ""

    def _check_chosen_cards(self, plan: LaunchPlan, cpu_only: bool = False) -> None:
        shares = () if cpu_only else card_shares(plan.settings)
        problem = chosen_cards.problem_with(shares, self.cards(), self.backend, os.environ) if shares else ""
        if problem:
            raise LoadError(f"{plan.model.name} is set to run on chosen cards ({SET_IN_WORDS[plan.cards_set_by]}), but {problem}")

    def _room_mb(self, shares: tuple[CardShare, ...]) -> int | None:
        if shares:
            return chosen_cards.room_mb(shares, self.cards())
        card = self.memory()
        return card.free_mb if card else None

    def _launch_template(self, model: Model, donor: Model | None) -> Path | None:
        source = donor or model
        template = source.gguf.chat_template
        if self.config.compact_tool_json:
            compact = compact_tool_definitions(template)
            if compact != template:
                return self._template_file(f"{source.digest}-compact-tools", compact)
        return self._template_file(donor.digest, template) if donor else None

    def _template_file(self, name: str, template: str) -> Path:
        folder = self.state_dir / "templates"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}.jinja"
        if not path.exists():
            path.write_text(template)
        return path

    def _cache_mb(self, plan: LaunchPlan, model: Model) -> int:
        if plan.model.is_embedding:
            return 0
        return kv_cache_mb(model, total_context(self.config, plan), plan.run.get("kv_cache_type", self.config.kv_cache_type),
                           slots_of(self.config, plan), plan.run.get("ubatch", self.config.ubatch))

    def _least_on_card_mb(self, plan: LaunchPlan, needed_mb: int) -> int:
        if not runtime_fits_layers(with_passed_on_layout(plan)):
            return needed_mb
        weights = plan.model.model_path.stat().st_size - plan.model.gguf.per_layer_embedding_bytes
        movable_mb = int(weights / gpu.MIB) + self._cache_mb(plan, plan.model)
        return min(needed_mb, needed_mb - movable_mb + self.config.fit_target_mb)

    def full_estimate_mb(self, plan: LaunchPlan) -> int:
        files = plan.model.model_path.stat().st_size - self._off_device_bytes(plan.model)
        if plan.model.projector_path:
            files += plan.model.projector_path.stat().st_size
        if plan.draft_path:
            files += plan.draft_path.stat().st_size
        kv = self._cache_mb(plan, plan.model)
        if plan.draft_path:
            kv += self._cache_mb(plan, self.store.get(self.resolve_name(plan.guessing.draft)))
        expert_cache_mb = plan.expert_cache_mb if self._uses_expert_cache(plan) else 0
        return int(files / gpu.MIB) + kv + expert_cache_mb + self.config.load_overhead_mb

    def estimate_mb(self, plan: LaunchPlan) -> int:
        if plan.cpu_only:
            return 0
        full = self.full_estimate_mb(plan)
        if not plan.workers:
            return full
        on_workers = sum(worker.memory_mb for worker in plan.workers)
        return max(self.config.load_overhead_mb, min(full - on_workers, self.config.vram_budget_mb))

    def acquire(self, model: Model, ctx: int | None, cpu_only: bool = False,
                load_options: dict | None = None, caller: str = ANY_CALLER, holder: str = UNRESTRICTED,
                without_measured: bool = False) -> tuple[Runner, float]:
        def planned(card_setting: CardSetting | None = None) -> LaunchPlan:
            plan = self.plan(model, ctx, cpu_only, load_options, without_measured, card_setting)
            plan.caller, plan.holder = plan.caller or caller, holder
            return plan

        while True:
            runner = self._reuse_on_its_earlier_cards(model.name, planned)
            if runner:
                return runner, 0.0
            plan = planned()
            runner = self._reuse(plan)
            if runner:
                return runner, 0.0
            self._learn_expert_cache_if_used(model, cpu_only)
            with self._wanted_lock(model.name):
                runner = self._reuse(plan) or self._reuse_on_its_earlier_cards(model.name, planned)
                if runner:
                    return runner, 0.0
                is_outdated = plan.settings != self.card_setting(model.name).settings
                if is_outdated or (plan.ctx_held and not self._is_loaded(model.name)):
                    continue
                self._check_chosen_cards(plan, cpu_only)
                plan = self._on_installed_runtime(plan)
                with self._swap_wait() as marked:
                    self._wait_for_chosen_cards(plan, self.estimate_mb(plan), marked)
                retired = self._retire(model.name)
                try:
                    runner = self._load_and_record(plan, self._load)
                except Exception:
                    self._bring_back(retired)
                    raise
                with self.state:
                    runner.held_until = retired.held_until if retired else {}
                    runner.in_flight = 1
                    self.runners[model.name] = runner
                    self.rested.discard(model.name)
                return runner, runner.load_seconds

    def _is_still_held(self, retired: Runner | None) -> bool:
        if not retired or retired.unload_requested or self.closing:
            return False
        return max(retired.held_until.values(), default=0) > time.monotonic()

    def _has_room_beside_the_others(self, plan: LaunchPlan) -> bool:
        needed_mb = self.estimate_mb(plan)
        if not self._is_held_to_its_cards(plan, needed_mb):
            return True
        room = self._room_mb(plan.card_shares)
        return room is None or room >= self._least_on_card_mb(plan, needed_mb)

    def _bring_back(self, retired: Runner | None) -> None:
        if not self._is_still_held(retired):
            return
        log.warning("%s did not load with other settings and is still held, so it is loaded again as it was", retired.name)
        try:
            if not self._has_room_beside_the_others(retired.plan):
                raise LoadError("the room it left on its chosen cards is taken")
            plan = replace(retired.plan, caller=self.unnamed_caller)
            runner = self._load_and_record(plan, partial(self._load_as_planned, purpose=HELD))
        except LoadError as error:
            log.warning("%s did not load again as it was: %s", retired.name, error)
            return
        except Exception:
            log.exception("%s did not load again as it was", retired.name)
            return
        with self.state:
            is_wanted = self._is_still_held(retired) and not runner.abandoned
            if is_wanted:
                runner.held_until = retired.held_until
                held_seconds = max(runner.held_until.values()) - time.monotonic()
                if held_seconds != math.inf:
                    runner.expires_at = time.monotonic() + held_seconds
                    runner.expires_wall = time.time() + held_seconds
                self.runners[runner.name] = runner
        if not is_wanted:
            self._stop(runner)

    def _load_and_record(self, plan: LaunchPlan, load) -> Runner:
        started, evictions = time.monotonic(), self.evictions
        runner = self._load_or_go_back(plan, load)
        swap_seconds = time.monotonic() - started if self.evictions > evictions else None
        self._record_load(runner, swap_seconds)
        return runner

    def _load_or_go_back(self, plan: LaunchPlan, load) -> Runner:
        if not self.extras.is_extra(plan.runtime_name):
            return load(plan)
        self.extras.note_the_card_is_back(plan.model.name, self.resolve_name)
        try:
            runner = load(plan)
            self._check_it_answers(runner)
            return runner
        except (LoadAborted, NoRoom):
            raise
        except (LoadError, OSError) as error:
            self.extras.go_back(plan.model.name, plan.runtime_name, str(error), self.resolve_name)
        name = plan.settings.get(RUNTIME_CHOICE, DEFAULT_RUNTIME_NAME)
        plan = replace(plan, runtime_name=name, runtime=self._configured_runtime(name))
        return load(self._on_installed_runtime(plan))

    def _check_it_answers(self, runner: Runner) -> None:
        body = first_chat(runner)
        ends = time.monotonic() + FIRST_ANSWER_TIMEOUT_SECONDS
        with self.state:
            self.loading[id(runner)] = runner
        try:
            self._ask_while_wanted(runner, lambda: check_it_is_closed_to_others(runner, body, ends))
            answer = json.loads(self._ask_while_wanted(runner, lambda: ask_runner(runner, CHAT_ROUTE, body, seconds_left(ends))))
            if not isinstance(answer, dict) or not answer.get("choices"):
                raise ValueError("its answer holds no reply")
            self._check_abandoned(runner)
        except LoadAborted:
            self._stop(runner)
            raise
        except (OSError, ValueError, RecursionError, http.client.HTTPException) as error:
            self._stop(runner)
            self._check_abandoned(runner)
            raise LoadError(f"it started but did not answer: {scrub(hide(str(error), runner.api_key))}") from error
        finally:
            with self.state:
                self.loading.pop(id(runner), None)

    def _ask_while_wanted(self, runner: Runner, ask):
        outcome = {}

        def keep_the_outcome() -> None:
            try:
                outcome["answer"] = ask()
            except Exception as error:
                outcome["error"] = error

        asking = threading.Thread(target=keep_the_outcome, name="first-answer", daemon=True)
        asking.start()
        while asking.is_alive():
            self._check_abandoned(runner)
            asking.join(MEASURE_POLL_SECONDS)
        if "error" in outcome:
            raise outcome["error"]
        return outcome["answer"]

    def _record_load(self, runner: Runner, swap_seconds: float | None) -> None:
        try:
            used = replace(runner.plan.load_choice, mode=runner.plan.run.get("load_mode", ""))
            self.records.note_load(runner.name, runner.load_seconds, swap_seconds, used)
        except Exception:
            log.exception("could not record the load of %s; it stays loaded", runner.name)

    def main_model(self) -> str:
        configured = self.config.main_model
        return parse_name(self.resolve_name(parse_name(configured).display)).display if configured else ""

    def idle_setting(self, name: str):
        configured = self.config.settings_for(name, self.resolve_name).get(IDLE_SETTING)
        if configured is not None:
            return configured
        return -1 if name == self.main_model() else None

    def keeps_prompt(self, name: str) -> bool:
        return all(config.prompt_disk_mb and config.settings_for(name, self.resolve_name).get(PROMPT_ON_DISK, False)
                   for config in (self.config, self.prompts.latest_config))

    @property
    def unnamed_caller(self) -> str:
        return ANY_CALLER if self.config.keys else EVERYBODY

    def serves_caller(self, caller: str, name: str) -> bool:
        if caller == ANY_CALLER:
            return True
        if not self.config.keys:
            return caller == EVERYBODY
        key = next((key for key in (OWNER, *self.config.keys) if caller_of(key) == caller), None)
        return key is not None and (not key.models or self._lists(key.models, name))

    def _lists(self, listed, name: str) -> bool:
        return any(parse_name(self.resolve_name(parse_name(item).display)).display == name for item in listed)

    def wants_prompt(self, runner: Runner) -> bool:
        return bool(runner.prompt_launch) and runner.alive and not runner.unload_requested and self.keeps_prompt(runner.name)

    def _prompt_launch(self, plan: LaunchPlan) -> str:
        if plan.purpose == TEST or plan.workers or plan.model.is_embedding or not self.keeps_prompt(plan.model.name):
            return ""
        if not runs_a_pinned_release(plan.runtime.runner_binary):
            return ""
        try:
            return launch_fingerprint(self.config, plan, self.backend.name)
        except (OSError, ValueError) as error:
            log.warning("the fixed prompt of %s is not kept on disk: %s", plan.model.name, error)
            return ""

    def begin_prompt_work(self, runner: Runner, work: PromptWork, quiet_seconds: float) -> bool:
        with self.state:
            quiet = time.monotonic() - runner.last_used >= quiet_seconds
            if runner.in_flight or not self.wants_prompt(runner) or not quiet or self.closing:
                return False
            runner.prompt_work = work
            return True

    def begin_prompt_write(self, runner: Runner, work: PromptWork) -> bool:
        with self.state:
            if work.cancelled or runner.in_flight or not self.wants_prompt(runner):
                return False
            work.writing = True
            return True

    def end_prompt_work(self, runner: Runner, work: PromptWork) -> None:
        with self.state:
            work.writing = False
            if runner.prompt_work is work:
                runner.prompt_work = None
            self.state.notify_all()

    def _put_requests_before_prompt_work(self, name: str) -> None:
        while (runner := self.runners.get(name)) and runner.alive and runner.prompt_work:
            runner.prompt_work.cancel()
            if not runner.prompt_work.writing:
                return
            self.state.wait(timeout=1)

    def is_rested(self, name: str) -> bool:
        with self.state:
            return name in self.rested

    def _allows_beside(self, name: str, other: str) -> bool:
        listed = self.config.settings_for(name, self.resolve_name).get(LOADS_WITH)
        return listed is None or self._lists(listed, other)

    def may_share(self, name: str, other: str) -> bool:
        return name == other or (self._allows_beside(name, other) and self._allows_beside(other, name))

    def warm_load(self, model: Model) -> str:
        self._learn_expert_cache_if_used(model)
        if not self.load_lock.acquire(blocking=False):
            return BUSY
        try:
            with self.state:
                if any(runner.in_flight for runner in self.runners.values()):
                    return BUSY
            if self.holds(model.name):
                return LOADED
            if not model.runnable:
                raise LoadError(model.unrunnable_reason)
            plan = self.plan(model, None)
            self._check_chosen_cards(plan)
            plan = self._on_installed_runtime(plan)
            self._retire(model.name)
            if not self._fits_without_unloading(plan):
                return NO_ROOM
            keep_alive = parse_keep_alive(self.idle_setting(model.name), self.config.default_keep_alive)
            runner = self._load_and_record(plan, partial(self._load_as_planned, purpose=WARM))
            with self.state:
                unwanted = self.closing or model.name in self.rested
                if not unwanted:
                    self.runners[model.name] = runner
                    self._settle_expiry(runner, keep_alive)
            if unwanted:
                self._stop(runner)
            return LOADED
        finally:
            self.load_lock.release()

    def _fits_without_unloading(self, plan: LaunchPlan) -> bool:
        if plan.rpc_mode == RPC_ALWAYS and self.health.workers:
            return False
        with self.state:
            if not all(self.may_share(plan.model.name, loaded) for loaded in self.runners):
                return False
        if self._missing_ram(plan):
            return False
        estimate = self.estimate_mb(plan)
        if estimate == 0:
            ram = self.ram()
            return ram is None or self.full_estimate_mb(plan) <= ram
        with self.state:
            loaded_mb = sum(runner.estimate_mb for runner in self.runners.values())
        room = self._room_mb(plan.card_shares)
        return loaded_mb + estimate <= self.config.vram_budget_mb and (room is None or room >= estimate)

    def time_load_modes(self, model: Model) -> dict:
        with self._test_turn(LOAD_TEST, partial(self._learn_expert_cache_if_used, model)):
            return self._time_load_modes(model)

    @contextmanager
    def _test_turn(self, test: str, prepare: Callable[[], None] = lambda: None):
        if not self.test_lock.acquire(blocking=False):
            raise LoadTestRefused("a load test, a guess test, a runtime test or a tuning is already running")
        try:
            prepare()
            if not self.load_lock.acquire(timeout=STOP_GRACE_SECONDS):
                raise LoadTestRefused(f"a model is loading; start the {test} when it is done")
            try:
                yield
            finally:
                self.load_lock.release()
        finally:
            self.test_lock.release()

    def _plan_on_its_normal_runtime(self, model: Model) -> LaunchPlan:
        name = self.normal_runtime_of(model)
        return LaunchPlan(model=model, ctx=0, speculative=SpeculativeSettings(), runtime=self._configured_runtime(name),
                          runtime_name=name)

    def read_runtime_help(self, model: Model) -> None:
        plan = self._plan_on_its_normal_runtime(model)
        self.guesses.learn_lookup(self._installed_runtime(plan) if plan.uses_named_runtime else plan.runtime)

    def prepare_guess_test(self, model: Model) -> None:
        self.read_runtime_help(model)
        self._learn_expert_cache_if_used(model)

    def _prepare_tuning(self, model: Model) -> None:
        if self.config.settings_for(model.name, self.resolve_name).get(GUESS_AHEAD) == GUESSING_ON:
            self.read_runtime_help(model)
        self._learn_expert_cache(model)

    def _time_load_modes(self, model: Model) -> dict:
        plan = self.plan(model, None)
        self._check_chosen_cards(plan)
        plan = self._on_installed_runtime(plan)
        obstacle = loadmode.hand_set_or_unknown(plan.run, plan.extra_args, plan.runtime.runner_binary, self._would_use_workers(plan))
        if obstacle:
            raise LoadTestRefused(f"there is nothing to time for {model.name}: {obstacle}")
        if self.drop_cache is None:
            raise LoadTestRefused("this system cannot drop a file from its cache, so load times would not compare")
        facts = self._load_facts(plan)
        if facts is None:
            raise LoadTestRefused(f"there is nothing to time for {model.name}: {loadmode.UNKNOWN_DISK}")
        self._unload_everything_idle(LOAD_TEST, plan)
        estimate = self.estimate_mb(plan)
        plan = replace(plan, thread_choice=self._thread_choice(plan))
        modes = loadmode.allowed_modes(self._load_facts(plan) or facts)
        seconds, failed, interrupted = {}, {}, ""
        for mode in modes:
            try:
                seconds[mode] = self._time_one_load(replace(plan, load_choice=LoadChoice("a load test", mode)), estimate)
            except LoadAborted as error:
                interrupted = str(error)
                break
            except (LoadError, OSError, ValueError, http.client.HTTPException) as error:
                log.warning("load test of %s with %s failed: %s", model.name, mode, error)
                failed[mode] = str(error)
        recorded = bool(seconds) and not interrupted
        if recorded:
            self.records.note_test(facts.key, seconds)
        return {"model": model.name, "disk": facts.disk.describe(), "seconds": seconds, "failed": failed,
                "interrupted": interrupted, "recorded": recorded,
                "chosen": loadmode.fastest(seconds, modes) if recorded else ""}

    def _would_use_workers(self, plan: LaunchPlan) -> bool:
        return bool(self.health.workers) and plan.rpc_mode != RPC_NEVER and (
            plan.rpc_mode == RPC_ALWAYS or self.full_estimate_mb(plan) > self.config.vram_budget_mb)

    def _unload_everything_idle(self, test: str, plan: LaunchPlan) -> None:
        self._check_room_on_chosen_cards(plan)
        with self.state:
            if any(runner.in_flight or self.queued(runner.name) for runner in self.runners.values()):
                raise LoadTestRefused(f"a model is answering a request; start the {test} when it is done")
            idle = list(self.runners.values())
            for runner in idle:
                runner.stopping = True
            self.runners.clear()
        for runner in idle:
            log.info("unloading %s for a %s", runner.name, test)
            self._stop(runner)

    def _time_one_load(self, plan: LaunchPlan, estimate: int) -> float:
        for path in plan.weight_files:
            self.drop_cache(path)
        log_path = self._log_path(plan.model.name)
        offset = size_of(log_path)
        started = time.monotonic()
        with self._test_runner(plan, estimate) as runner:
            self._ask_while_wanted(runner, partial(ask_for_a_first_answer, runner))
            self._check_abandoned(runner)
            seconds = time.monotonic() - started
        if plan.load_choice.mode == loadmode.LOCKED and loadmode.LOCK_FAILED in text_from(log_path, offset):
            raise LoadError("the runtime could not lock the model in memory")
        return round(seconds, 3)

    def _launch_test(self, plan: LaunchPlan, estimate: int) -> Runner:
        try:
            return self._launch(plan, estimate)
        except RunnerExited:
            without_refused = self._without_what_is_refused(plan)
            if without_refused is plan:
                raise
        return self._launch(without_refused, estimate)

    @contextmanager
    def _test_runner(self, plan: LaunchPlan, estimate: int):
        runner = self._launch_test(replace(self._without_what_is_refused(plan), purpose=TEST), estimate)
        if runner.is_extra:
            self._check_it_answers(runner)
        with self.state:
            self.loading[id(runner)] = runner
        try:
            yield runner
        finally:
            self._stop(runner)
            with self.state:
                self.loading.pop(id(runner), None)
            if runner.log_thread:
                runner.log_thread.join(timeout=LOG_DRAIN_SECONDS)

    def tune(self, model: Model, limits: Limits, cpu_only: bool = False, load_options: dict | None = None,
             asker_left: Callable[[], bool] | None = None) -> dict:
        with self._test_turn(TUNING, partial(self._prepare_tuning, model)):
            return self._tune(model, limits, cpu_only, load_options, asker_left)

    def _tune(self, model: Model, limits: Limits, cpu_only: bool, load_options: dict | None,
              asker_left: Callable[[], bool] | None) -> dict:
        self._unload_everything_idle(TUNING, self._plan_for_tuning(model, cpu_only, load_options))
        plan = self._with_guess_and_slots(self._plan_for_tuning(model, cpu_only, load_options))
        plan = replace(plan, load_choice=self._load_choice(plan), asker_left=asker_left)
        if shortage := self._shortage(plan, {}):
            raise LoadTestRefused(f"{model.name} cannot be tuned: {shortage}")
        ends = time.monotonic() + limits.total_seconds
        found, failed = self._search_settings(plan, limits, ends), []
        for fewer in fewer_slots(plan):
            if found.best or found.interrupted or time.monotonic() >= ends:
                break
            failed += found.tries
            plan = replace(plan, fitted_slots=fewer)
            found = self._search_settings(plan, limits, ends)
        found.tries = failed + found.tries
        return self._tuning_result(plan, self._tuning_key(plan), found, limits)

    def _search_settings(self, plan: LaunchPlan, limits: Limits, ends: float) -> Findings:
        def attempt(settings: dict) -> Speeds:
            return self._try_settings(plan, settings, min(time.monotonic() + limits.try_seconds, ends))

        def obstacle(settings: dict) -> str:
            if time.monotonic() >= ends:
                return tuning.OUT_OF_TIME
            tried = replace(self._without_what_is_refused(plan), tuned=TunedChoice(settings=settings))
            return self.split_refusal(tried) or self._expert_cache_refusal(tried) or self._shortage(plan, settings)

        return tuning.search(self._tuning_stages(plan), attempt, obstacle)

    def _plan_for_tuning(self, model: Model, cpu_only: bool, load_options: dict | None) -> LaunchPlan:
        plan = self.plan(model, None, cpu_only, load_options)
        self._check_chosen_cards(plan, cpu_only)
        plan = self._on_installed_runtime(plan)
        obstacle = self._tuning_obstacle(plan)
        if obstacle:
            raise LoadTestRefused(f"{model.name} cannot be tuned: {obstacle}")
        return plan

    def _tuning_obstacle(self, plan: LaunchPlan) -> str:
        if plan.model.is_embedding:
            return "it is an embedding model, which writes no replies"
        if not runs_a_pinned_release(plan.runtime.runner_binary):
            return "its runtime is not a release this engine pins"
        if self._would_use_workers(plan):
            return "it is spread over rpc workers"
        if total_context(self.config, plan) // slots_the_runtime_gets(self.config, plan) < tuning.SHORTEST_CONTEXT:
            return f"its context is under {tuning.SHORTEST_CONTEXT} tokens per slot, too short for the test prompt"
        if any(shape.is_unknown for shape in self._cache_shapes(plan.model, plan.run, plan.speculative)):
            return "its attention shape is not in its file, so the memory it needs is not known"
        return ""

    def _tuning_stages(self, plan: LaunchPlan) -> list[Stage]:
        by_hand = self._set_by_hand(plan)
        run = plan.run

        def split(settings: dict) -> tuple[list[dict], str]:
            inputs = self._inputs_with(plan, settings)
            if inputs is None:
                return [], tuning.UNREADABLE_MEMORY
            return tuning.split_choices(inputs, total_context(self.config, plan), tuning.expert_layers(plan.model.gguf, inputs.expert_mb))

        def threads(settings: dict) -> tuple[list[dict], str]:
            chosen = self._thread_choice(replace(plan, tuned=TunedChoice(settings=settings)))
            fast = self.processor.performance_cores or len(self.processor.cores)
            return tuning.thread_choices(chosen.threads, self.processor.within_limit(fast))

        def guessing(settings: dict) -> tuple[list[dict], str]:
            if plan.cpu_only or plan.model.projector_path:
                return [], "guessing ahead is only tried for text models that use a card"
            if settled := self._guessing_is_settled(plan):
                return [], settled
            return [{SPEC_TYPE: kind} for kind in tuning.GUESSING_CHOICES], ""

        def expert_cache(settings: dict) -> tuple[list[dict], str]:
            problem = self._expert_cache_option(plan)[1]
            if problem:
                return [], problem
            inputs = self._inputs_with(plan, settings)
            if inputs is None:
                return [], tuning.UNREADABLE_MEMORY
            in_ram_mb = experts_in_ram_mb(replace(plan, tuned=TunedChoice(settings=settings)), inputs.expert_mb)
            experts = tuning.expert_layers(plan.model.gguf, inputs.expert_mb)
            return tuning.expert_cache_choices(inputs, total_context(self.config, plan), experts, in_ram_mb, SPLIT not in by_hand)

        offers = {SPLIT: split,
                  BATCH: lambda settings: (tuning.batch_choices(run.get("batch", self.config.batch),
                                                                run.get("ubatch", self.config.ubatch)), ""),
                  THREADS: threads,
                  CACHE_TYPE: lambda settings: ([{"kv_cache_type": kind} for kind in tuning.CACHE_TYPE_CHOICES], ""),
                  GUESSING: guessing, EXPERT_CACHE: expert_cache}
        return [Stage(name, (lambda settings: ([], tuning.BY_HAND)) if name in by_hand else offer) for name, offer in offers.items()]

    def _set_by_hand(self, plan: LaunchPlan) -> set[str]:
        given = set(plan.settings) | set(plan.load_options)
        given |= {name for name in ("batch", "ubatch", "kv_cache_type") if self.config.is_given(name)}
        if configured_for(self.config.speculative, plan.model.name, self.resolve_name) is not None:
            given.add("speculative")
        if len(plan.card_shares) > 1:
            given.add("tensor_split")
        return tuning.tuned_by_hand(given, plan.extra_args)

    def _guessing_is_settled(self, plan: LaunchPlan) -> str:
        if plan.guess.is_settled:
            return f"guess_ahead decides it: {plan.guess.why}"
        return tuning.SLOTS_BEFORE_GUESSING if has_several_auto_slots(self.config, plan) else ""

    def _inputs_with(self, plan: LaunchPlan, settings: dict, read=None) -> SizingInputs | None:
        try:
            reading = (read or self._reading_for_launch)(plan)
        except (OSError, ValueError) as error:
            log.warning("could not read the memory %s can use (%s)", plan.model.name, error)
            return None
        if reading is None:
            return None
        run = {**replace(plan, tuned=TunedChoice(settings=settings)).run, "parallel": slots_of(self.config, plan)}
        kinds = cache_types_in(plan.extra_args, run.get("kv_cache_type", self.config.kv_cache_type))
        largest = max(kinds, key=lambda kind: KV_BYTES_PER_ELEMENT.get(kind, UNKNOWN_CACHE_TYPE_BYTES))
        return self._sizing_inputs(plan.model, {**run, "kv_cache_type": largest}, self._cache_shapes(plan.model, run, plan.guessing),
                                   self._weights_mb(plan.model, plan.guessing), reading, plan.cpu_only)

    def as_it_would_load(self, plan: LaunchPlan) -> LaunchPlan:
        plan = self._with_guess_and_slots(plan)
        plan = self._with_tuned(plan, self._tuned_choice(plan))
        return replace(plan, thread_choice=self._thread_choice(plan))

    def _shortage(self, plan: LaunchPlan, settings: dict) -> str:
        inputs = self._inputs_with(plan, settings)
        untuned = self._inputs_with(plan, {}) if settings else inputs
        if inputs is None or untuned is None:
            return tuning.UNREADABLE_MEMORY
        in_ram_mb, ctx = 0, total_context(self.config, plan)
        if "cpu_moe_layers" in settings:
            experts = tuning.expert_layers(plan.model.gguf, inputs.expert_mb)
            in_ram_mb = experts.in_ram_mb(settings["cpu_moe_layers"])
            fits = tuning.split_fits(inputs, ctx, experts, settings["cpu_moe_layers"])
        else:
            may_use_ram = is_laid_out_on_the_cpu(plan) or not lays_out_by_hand(plan.settings, plan.load_options)
            fits = tuning.fits_free_memory(inputs, ctx, may_use_ram)
        if not self._holds_expert_cache(replace(plan, tuned=TunedChoice(settings=settings)), inputs):
            return tuning.NO_ROOM_FOR_EXPERTS
        if not fits:
            return tuning.UNREADABLE_RAM if inputs.reading.ram_free_mb is None else tuning.NO_MEMORY
        stays_on_cards = not in_ram_mb and tuning.fits_wholly_on_cards(inputs, ctx)
        if tuning.fits_wholly_on_cards(untuned, ctx) and not stays_on_cards:
            return tuning.LEAVES_THE_CARDS
        if tuning.needs_no_more(inputs, untuned, ctx) or not has_several_auto_slots(self.config, plan):
            return ""
        return "" if (plan.cpu_only or stays_on_cards) and self._holds_its_slots(plan, settings) else tuning.SLOTS_BEFORE_MEMORY

    def _holds_its_slots(self, plan: LaunchPlan, settings: dict) -> bool:
        usable = self._usable_for_slots(plan)
        return usable is not None and self.full_estimate_mb(replace(plan, tuned=TunedChoice(settings=settings))) <= usable

    def _try_settings(self, plan: LaunchPlan, settings: dict, deadline: float) -> Speeds:
        plan = replace(self._with_tuned(plan, TunedChoice("a value being tried", settings)), ready_by=deadline)
        plan = replace(plan, thread_choice=self._thread_choice(plan))
        try:
            with self._test_runner(plan, self.estimate_mb(plan)) as runner:
                return self._measured_speeds(runner, deadline)
        except LoadAborted as error:
            raise TryInterrupted(str(error)) from error
        except (LoadError, OSError, ValueError, http.client.HTTPException) as error:
            log.warning("trying %s for %s failed: %s", settings or tuning.CURRENT, plan.model.name, error)
            raise TryFailed(str(error)) from error

    def _measured_speeds(self, runner: Runner, deadline: float) -> Speeds:
        outcome = {}
        longer_than_allowed = max(deadline - time.monotonic(), 0) + STOP_GRACE_SECONDS

        def measure() -> None:
            try:
                samples = []
                for variant in range(tuning.WARM_UPS + tuning.SAMPLES):
                    answer = ask_runner(runner, "/completion", tuning.benchmark_body(variant), longer_than_allowed)
                    samples.append(tuning.speeds_in(json.loads(answer)))
                outcome["speeds"] = tuning.middle_of(samples[tuning.WARM_UPS:])
            except Exception as error:
                outcome["error"] = error

        measuring = threading.Thread(target=measure, name="tuning-measure", daemon=True)
        measuring.start()
        while measuring.is_alive():
            self._check_abandoned(runner)
            if time.monotonic() >= deadline:
                raise LoadError("it was not measured within the time limit")
            measuring.join(MEASURE_POLL_SECONDS)
        self._check_abandoned(runner)
        if "error" in outcome:
            raise outcome["error"]
        return outcome["speeds"]

    def _tuning_result(self, plan: LaunchPlan, key: str, found: Findings, limits: Limits) -> dict:
        name = plan.model.name
        result = {"model": name, "machine": self._machine(), "context_length": plan.ctx, "tuned_at": now_iso(),
                  "slots": slots_the_runtime_gets(self.config, plan),
                  "limits": {"try_seconds": limits.try_seconds, "total_seconds": limits.total_seconds},
                  "winner": found.settings, "why": found.why, "tries": found.tries, "skipped": found.skipped,
                  "interrupted": found.interrupted, "recorded": False}
        if found.best and not found.interrupted:
            try:
                self.tuning.note_winner(key, {"model": name, "settings": found.settings, "why": found.why,
                                              "context_length": plan.ctx, "slots": result["slots"],
                                              "tuned_at": result["tuned_at"]})
                result["recorded"] = True
            except OSError as error:
                log.warning("could not save the tuning of %s: %s", name, error)
                result["why"] = f"nothing is saved, because {self.tuning.path.name} could not be written; {found.why}"
        report = self.state_dir / TUNING_FOLDER / f"{safe_file_name(name)}.json"
        try:
            tuning.write_json(report, result)
        except OSError as error:
            log.warning("could not write what was tried for %s to %s: %s", name, report, error)
            return {**result, "result_file": None}
        return {**result, "result_file": str(report)}

    def _machine(self) -> dict:
        return {"gpu_backend": self.backend.name, "cards_mb": [card.total_mb for card in self.memories()],
                "card_names": list(self.card_names()), "cores": len(self.processor.cores),
                "performance_cores": self.processor.performance_cores, "cpu_limit": self.processor.cpu_limit}

    def _tuning_key(self, plan: LaunchPlan) -> str:
        files = [(str(path), path.stat().st_size, path.stat().st_mtime_ns) for path in plan.weight_files]
        return json.dumps([self._machine(), files, loadmode.runtime_identity(plan.runtime_name, plan.runtime.runner_binary),
                           plan.cpu_only, plan.guess.arguments, plan.run.get("parallel", self.config.parallel),
                           slots_the_runtime_gets(self.config, plan),
                           [(share.id, share.weight) for share in plan.card_shares]], sort_keys=True)

    def _tuned_choice(self, plan: LaunchPlan) -> TunedChoice:
        try:
            return self._saved_tuning(plan)
        except Exception:
            log.exception("could not use the saved tuning of %s", plan.model.name)
            return TunedChoice(tuning.CHOICE_FAILED)

    def _saved_tuning(self, plan: LaunchPlan) -> TunedChoice:
        if not self.tuning.has_winners or plan.workers or plan.model.is_embedding:
            return TunedChoice()
        winner = self.tuning.winner(self._tuning_key(plan))
        if winner is None or not runs_a_pinned_release(plan.runtime.runner_binary):
            return TunedChoice()
        if "failed" in winner:
            return TunedChoice(tuning.WINNER_FAILED_EARLIER)
        if not winner["settings"]:
            return TunedChoice(tuning.NOTHING_FASTER)
        layers = whole_number(plan.model.gguf.arch_value("block_count"))
        if tuning.is_beyond(winner["settings"], len(self.processor.cores), layers):
            return TunedChoice(tuning.WINNER_OUT_OF_BOUNDS)
        decided_elsewhere = {GUESSING} if self._guessing_is_settled(plan) else set()
        settings = tuning.without_knobs(winner["settings"], self._set_by_hand(plan) | decided_elsewhere)
        if not settings:
            return TunedChoice(tuning.WINNER_SET_BY_HAND)
        if self._left_a_split_that_failed(plan):
            settings = tuning.without_knobs(settings, {SPLIT, EXPERT_CACHE})
            if not settings:
                return TunedChoice(tuning.WINNER_FOR_ANOTHER_SPLIT)
        if refusal := self.split_refusal(replace(plan, tuned=TunedChoice(settings=settings))):
            settings = tuning.without_knobs(settings, {CACHE_TYPE})
            if not settings:
                return TunedChoice(refusal)
        why = tuning.WINNER_USED
        if problem := self._saved_expert_cache_problem(plan, settings):
            log.warning("%s loads without the expert cache of its saved tuning: %s", plan.model.name, problem)
            settings, why = tuning.without_knobs(settings, {EXPERT_CACHE}), f"{tuning.WINNER_WITHOUT_ITS_CACHE}: {problem}"
            if not settings:
                return TunedChoice(f"{tuning.WINNER_ONLY_A_CACHE}: {problem}")
        settings = self._within_free_memory(plan, settings)
        if "threads" in settings and not self._thread_choice(replace(plan, tuned=TunedChoice(settings=settings))).threads:
            settings = tuning.without_knobs(settings, {THREADS})
        return TunedChoice(why if settings else tuning.WINNER_LEFT_OUT, settings)

    def _saved_expert_cache_problem(self, plan: LaunchPlan, settings: dict) -> str:
        if EXPERT_CACHE_MB not in settings:
            return ""
        return self._expert_cache_option(plan)[1] or self._expert_cache_refusal(replace(plan, tuned=TunedChoice(settings=settings)))

    def _within_free_memory(self, plan: LaunchPlan, settings: dict) -> dict:
        if not MEMORY_KEYS & set(settings):
            return settings
        ctx, saved = total_context(self.config, plan), settings
        inputs, untuned = self._inputs_with(plan, settings), self._inputs_with(plan, {})
        if inputs and "cpu_moe_layers" in settings:
            fewest = tuning.fewest_layers_in_ram(inputs, ctx, tuning.expert_layers(plan.model.gguf, inputs.expert_mb))
            settings = {**settings, "cpu_moe_layers": max(settings["cpu_moe_layers"], fewest or 0)}
        elif inputs and untuned and tuning.needs_no_more(inputs, untuned, ctx):
            return settings
        shortage = self._shortage(plan, settings)
        if not shortage:
            return settings
        if EXPERT_CACHE_MB in saved:
            log.warning("%s loads without the expert cache of its saved tuning: %s", plan.model.name, shortage)
            return self._within_free_memory(plan, tuning.without_knobs(saved, {EXPERT_CACHE}))
        log.warning("%s loads without the memory settings of its saved tuning: %s", plan.model.name, shortage)
        return {key: value for key, value in settings.items() if key not in MEMORY_KEYS}

    def _load_facts(self, plan: LaunchPlan) -> loadmode.Facts | None:
        return loadmode.read_facts(plan.weight_files, self.disks, self.ram(), self.lock_limit(),
                                   loadmode.runtime_identity(plan.runtime_name, plan.runtime.runner_binary))

    def _load_choice(self, plan: LaunchPlan) -> LoadChoice:
        try:
            return self._remembered_load_choice(plan)
        except Exception:
            log.exception("could not choose a load mode for %s", plan.model.name)
            return LoadChoice(loadmode.CHOICE_FAILED)

    def _remembered_load_choice(self, plan: LaunchPlan) -> LoadChoice:
        obstacle = loadmode.hand_set_or_unknown(plan.run, plan.extra_args, plan.runtime.runner_binary, bool(plan.workers))
        if obstacle:
            return LoadChoice(obstacle)
        if not self.records.has_tests:
            return LoadChoice(loadmode.NOT_TIMED)
        return loadmode.remembered_choice(self.records, self._load_facts(plan))

    def _load(self, plan: LaunchPlan) -> Runner:
        try:
            workers = self._workers_for(plan)
        except WorkersBusy as error:
            if plan.settings.get("rpc_when_down") == FAIL or not self._fits_here_now(plan):
                raise
            log.warning("%s; loading %s on this machine instead", error, plan.model.name)
            return self._load_as_planned(plan)
        if not workers:
            return self._load_as_planned(plan)
        try:
            return self._load_as_planned(replace(plan, workers=tuple(workers)))
        except WorkersDown as error:
            if plan.settings.get("rpc_when_down") == FAIL:
                raise
            log.warning("%s; loading %s on this machine instead", error, plan.model.name)
        return self._load_as_planned(plan)

    def _load_as_planned(self, plan: LaunchPlan, purpose: str = "") -> Runner:
        if not purpose:
            with self._swap_wait() as marked:
                self._unload_models_it_cannot_share_with(plan.model.name, marked)
            self._make_room(self.estimate_mb(plan), plan)
            self._make_room_in_ram(plan)
        chosen = self._with_guess_and_slots(plan)
        if not chosen.guess.draft:
            return self._load_with_fewer_slots(chosen, purpose)
        try:
            return self._load_with_tuning(chosen, purpose)
        except LoadAborted:
            raise
        except LoadError as error:
            log.warning("%s did not load with its draft model %s (%s); loading it without", plan.model.name, chosen.guess.draft, error)
            failure = str(error)
        runner = self._load_with_fewer_slots(self._with_guess_and_slots(plan, may_use_draft=False), purpose)
        self.guesses.put_off(plan.model.name, f"the model did not load with it: {failure}")
        return runner

    def _load_with_fewer_slots(self, plan: LaunchPlan, purpose: str) -> Runner:
        failed: list[str] = []
        for fewer in fewer_slots(plan):
            try:
                return self._load_with_tuning(plan, purpose)
            except RunnerExited as error:
                log.warning("%s did not load with %d slots (%s); trying %d", plan.model.name, plan.fitted_slots, error, fewer)
            failed.append(str(plan.fitted_slots))
            plan = replace(self._by_layers_after_failing(plan), fitted_slots=fewer,
                           slots_note=f"{fewer} slots of {plan.ctx} tokens loaded; {' and '.join(failed)} did not load")
        return self._load_with_tuning(plan, purpose)

    def _with_guess_and_slots(self, plan: LaunchPlan, may_use_draft: bool = True) -> LaunchPlan:
        if self.extras.is_extra(plan.runtime_name):
            return plan
        plan = self._with_guess(plan, may_use_draft)
        return self._with_fitted_slots(plan) if asks_for_auto_slots(self.config, plan) else plan

    def _with_guess(self, plan: LaunchPlan, may_use_draft: bool) -> LaunchPlan:
        guess = self.guesses.choose(plan, self.resolve_name)
        if not guess.draft:
            return replace(plan, guess=guess)
        with_draft = replace(plan, guess=guess, draft_path=guess.draft_path)
        if plan.without_measured:
            return replace(plan, guess=self.guesses.leave_out(plan, DIED_FOR_THIS_REQUEST))
        if may_use_draft and not plan.workers and self.has_room_for_both(with_draft):
            return with_draft
        return replace(plan, guess=self.guesses.leave_out(plan, NO_ROOM_FOR_BOTH if may_use_draft else DRAFT_DID_NOT_LOAD))

    def has_room_for_both(self, plan: LaunchPlan, read=None) -> bool:
        inputs = self._inputs_with(plan, {}, read)
        return (inputs is not None and not any(shape.is_unknown for shape in inputs.shapes)
                and tuning.fits_wholly_on_cards(inputs, total_context(self.config, plan)))

    @contextmanager
    def asked_by(self, runner: Runner, holder: str, was_cut: Callable[[], bool] | None = None):
        if not runner.uses_what_was_measured:
            yield
            return
        if holder == UNRESTRICTED:
            yield
            if was_cut is not None and not was_cut():
                runner.was_left_by_a_restricted_key = False
            return
        with self.state:
            runner.restricted_requests += 1
        may_have_broken_it = True
        try:
            yield
            may_have_broken_it = was_cut is not None and was_cut()
        except WITHOUT_ITS_END:
            raise
        except Exception:
            may_have_broken_it = (was_cut is not None and was_cut()) or not self.answers(runner)
            raise
        finally:
            with self.state:
                runner.restricted_requests -= 1
                runner.was_left_by_a_restricted_key |= may_have_broken_it

    def note_cut_answer(self, runner: Runner) -> None:
        with self.state:
            runner.was_left_by_a_restricted_key |= runner.restricted_requests > 0

    def note_reply(self, runner: Runner, timings) -> None:
        if runner.restricted_requests:
            return
        try:
            if self.guesses.is_put_off_after(runner.plan, timings):
                with self.state:
                    runner.unload_requested, runner.rests = True, False
        except Exception:
            log.exception("could not judge how fast %s answered with its draft model", runner.name)

    def with_noted_speed(self, runner: Runner, reply):
        if runner.plan.guess.draft and isinstance(reply, dict):
            self.note_reply(runner, reply.get("timings"))
        return reply

    def events_with_noted_speed(self, runner: Runner, events):
        return self._noting(runner, events) if runner.plan.guess.draft else events

    def _noting(self, runner: Runner, events):
        timings = None
        for event in events:
            timings = event.get("timings") or timings
            yield event
        self.note_reply(runner, timings)

    def _put_off_draft_that_died(self, runner: Runner) -> None:
        if runner.plan.guess.draft and not self.closing and not runner.asked_to_end and not runner.may_be_broken_by_a_restricted_key:
            self.guesses.put_off(runner.name, f"the runtime died with {runner.process.returncode} while it was in use")

    def _split_pair(self, plan: LaunchPlan, mode: str) -> tuple[str, str, list[str]] | None:
        if mode not in INSIDE_LAYERS or self.extras.is_extra(plan.runtime_name) or plan.model.is_embedding:
            return None
        installed = installed_server(plan.runtime)
        if installed is None:
            return None
        binary, (size, modified_ns) = installed
        cache_types = cache_types_in(plan.extra_args, plan.run.get("kv_cache_type", self.config.kv_cache_type))
        return f"{binary.resolve()}|{size}|{modified_ns}", mode, cache_types

    def split_refusal(self, plan: LaunchPlan, mode: str = "") -> str:
        pair = self._split_pair(plan, mode or split_mode_of(plan))
        if pair is None:
            return ""
        runtime, mode, cache_types = pair
        if self.refused_splits.holds(runtime, mode, [plan.model.architecture], SPLIT_MODE):
            return whole_split_refusal(mode, plan.model.architecture)
        if self.refused_splits.refuses_extra_args(runtime, mode, plan.model.architecture, plan.extra_args):
            return extra_args_refusal(mode)
        return split_refusal(mode, cache_types) if self._is_refused(plan, pair, CACHE_TYPE) else ""

    def _is_refused(self, plan: LaunchPlan, pair: tuple[str, str, list[str]], part: str) -> bool:
        runtime, mode, cache_types = pair
        details = cache_types if part == CACHE_TYPE else []
        return any(self.refused_splits.holds(runtime, mode, asked, part) for asked in (details, [*details, plan.model.architecture]))

    def _expert_cache_refusal(self, plan: LaunchPlan) -> str:
        pair = self._split_pair(plan, split_mode_of(plan)) if self._uses_expert_cache(plan) else None
        return expert_cache_refusal(pair[1]) if pair and self._is_refused(plan, pair, EXPERT_CACHE) else ""

    def _note_refusal(self, plan: LaunchPlan, pair: tuple[str, str, list[str]], refusal: Refusal) -> None:
        runtime, mode, cache_types = pair
        part = refusal.part
        details = cache_types if part == CACHE_TYPE else []
        if part == SPLIT_MODE or refusal.names_one_kind_of_model:
            details = [*details, plan.model.architecture]
        self.refused_splits.note(runtime, mode, details, part)
        if part == EXPERT_CACHE and plan.extra_args and not self._uses_expert_cache(plan):
            self.refused_splits.note_extra_args(runtime, mode, plan.model.architecture, plan.extra_args)

    def _without_what_is_refused(self, plan: LaunchPlan) -> LaunchPlan:
        return self._without_refused_expert_cache(self._by_layers_if_refused(plan))

    def _without_refused_expert_cache(self, plan: LaunchPlan) -> LaunchPlan:
        refusal = self._refused_expert_cache(plan)
        if refusal:
            log.warning("%s loads without %s %d: %s", plan.model.name, EXPERT_CACHE_MB, plan.expert_cache_mb, refusal)
        return self._leaving_out_expert_cache(plan, refusal)

    def _refused_expert_cache(self, plan: LaunchPlan) -> str:
        return self._expert_cache_refusal(replace(plan, tuned=TunedChoice()))

    def _leaving_out_expert_cache(self, plan: LaunchPlan, refusal: str) -> LaunchPlan:
        if not refusal:
            return plan
        return replace(plan, settings=without_expert_cache(plan.settings), expert_cache_note=f"left out: {refusal}")

    def _by_layers_if_refused(self, plan: LaunchPlan) -> LaunchPlan:
        refusal = self.split_refusal(replace(plan, tuned=TunedChoice()))
        return replace(plan, split_note=f"split by layers: {refusal}") if refusal else plan

    def _by_layers_after_failing(self, plan: LaunchPlan) -> LaunchPlan:
        mode = split_mode_of(plan)
        if mode not in INSIDE_LAYERS or self.extras.is_extra(plan.runtime_name):
            return plan
        by_layers = self._by_layers_if_refused(plan)
        if by_layers.split_note or self._runs_on_one_card(plan):
            return by_layers
        return replace(plan, split_note=f"split by layers: the runtime did not start with {SPLIT_MODE} {mode}")

    def _left_a_split_that_failed(self, plan: LaunchPlan) -> bool:
        return bool(plan.split_note) and not self.split_refusal(replace(plan, split_note="", tuned=TunedChoice()))

    def _runs_on_one_card(self, plan: LaunchPlan) -> bool:
        cards = plan.card_shares or self._cards_the_runner_can_use(plan.settings) or []
        return len(cards) == 1 and not plan.workers

    def _load_with_tuning(self, plan: LaunchPlan, purpose: str) -> Runner:
        plan = self._by_layers_if_refused(plan)
        if plan.split_note:
            log.warning("%s is %s", plan.model.name, plan.split_note)
        try:
            return self._load_without_a_refused_cache(plan, purpose)
        except RunnerExited as error:
            by_layers = self._by_layers_after_failing(plan)
            if by_layers is plan:
                raise
            log.warning("%s did not load (%s); trying it %s", plan.model.name, error, by_layers.split_note)
        return self._load_with_saved_tuning(by_layers, purpose)

    def _load_without_a_refused_cache(self, plan: LaunchPlan, purpose: str) -> Runner:
        try:
            return self._load_with_saved_tuning(self._without_refused_expert_cache(plan), purpose)
        except ExpertCacheRefused as error:
            log.warning("%s did not load (%s); trying the same split without the expert cache", plan.model.name, error)
        return self._load_with_saved_tuning(self._without_refused_expert_cache(plan), purpose)

    def _load_with_saved_tuning(self, plan: LaunchPlan, purpose: str) -> Runner:
        tuned = self._with_tuned(plan, self._tuned_choice(plan))
        if not tuned.tuned.settings:
            return self._launch_as_chosen(tuned, purpose)
        try:
            return self._launch_as_chosen(tuned, purpose)
        except (LoadAborted, ExpertCacheRefused):
            raise
        except LoadError as error:
            log.warning("%s did not load with its saved tuning (%s); loading it without", plan.model.name, error)
            failure = str(error)
        runner = self._launch_as_chosen(replace(plan, tuned=TunedChoice(tuning.WINNER_DID_NOT_LOAD)), purpose)
        self._note_failed_winner(plan, failure)
        return runner

    def _note_failed_winner(self, plan: LaunchPlan, failure: str) -> None:
        if plan.is_shaped_by_a_restricted_key:
            return
        try:
            self.tuning.note_failure(self._tuning_key(plan), failure)
        except Exception:
            log.exception("could not write down that the saved tuning of %s did not load", plan.model.name)

    def _launch_as_chosen(self, plan: LaunchPlan, purpose: str) -> Runner:
        estimate = self.estimate_mb(plan)
        plan = replace(plan, thread_choice=self._thread_choice(plan))
        return self._launch(replace(plan, load_choice=self._load_choice(plan), purpose=purpose), estimate)

    def _with_fitted_slots(self, plan: LaunchPlan) -> LaunchPlan:
        obstacle = self._single_slot_reason(plan)
        if obstacle:
            return replace(plan, fitted_slots=1, slots_note=obstacle)
        try:
            usable = self._usable_for_slots(plan)
            if usable is None:
                return replace(plan, fitted_slots=1, slots_note=UNREADABLE_SLOTS)
            fitting = [count for count in range(2, MOST_AUTO_SLOTS + 1)
                       if self.full_estimate_mb(replace(plan, fitted_slots=count)) <= usable]
        except (OSError, ValueError, ModelNotFound) as error:
            log.warning("could not read memory to choose the slots of %s (%s); using one", plan.model.name, error)
            return replace(plan, fitted_slots=1, slots_note=UNREADABLE_SLOTS)
        count = max(fitting, default=1)
        note = (f"{count} slots of {plan.ctx} tokens fit in the {usable} MiB usable"
                f"{f' (at most {MOST_AUTO_SLOTS})' if count == MOST_AUTO_SLOTS else ''}")
        return replace(plan, fitted_slots=count, slots_note=note)

    def _single_slot_reason(self, plan: LaunchPlan) -> str:
        if plan.model.is_embedding:
            return EMBEDDING_SLOTS
        if plan.speculative.enabled or plan.guess.arguments:
            return GUESSING_SLOTS
        if plan.workers:
            return WORKER_SLOTS
        if flag_value(plan.extra_args, SLOT_FLAGS + OWN_CONTEXT_OR_GUESSING_FLAGS) is not None:
            return BY_HAND_SLOTS
        return UNKNOWN_SHAPE_SLOTS if kv_shape(plan.model.gguf).is_unknown else ""

    def _usable_for_slots(self, plan: LaunchPlan) -> int | None:
        reading = self._reading_for_launch(plan)
        if reading is None:
            return None
        if plan.cpu_only:
            return None if reading.ram_free_mb is None else usable_ram_mb(reading.ram_free_mb)
        return gpu_usable_mb(reading, 0) if reading.gpu_free_mb else None

    def slots_for(self, name: str) -> int:
        runner = self.runners.get(name)
        if runner and runner.alive:
            return runner.slots
        by_hand = flag_value(self.config.extra_args_for(name, self.resolve_name), SLOT_FLAGS)
        configured = self.config.settings_for(name, self.resolve_name).get("parallel", self.config.parallel)
        return gate_slots(sizing_slots(configured) if by_hand is None else by_hand)

    def is_awaited(self, name: str) -> bool:
        return self.awaited[name] > 0

    def _thread_choice(self, plan: LaunchPlan) -> ThreadChoice:
        passed_on = [] if plan.model.is_embedding else plan.extra_args
        set_by_hand = {**run_settings(plan.settings), **plan.load_options}
        choice = threads_for_load(self.processor, set_by_hand, passed_on, plan.runtime.runner_binary,
                                  lambda: self._runs_on_the_processor(plan))
        threads = plan.tuned.settings.get("threads")
        return replace(choice, threads=threads, why=tuning.WINNER_USED) if threads and choice.threads else choice

    def _runs_on_the_processor(self, plan: LaunchPlan) -> bool:
        if plan.cpu_only or keeps_part_in_ram(plan):
            return True
        return not plan.workers and self._cannot_fit_on_the_cards(plan)

    def _cannot_fit_on_the_cards(self, plan: LaunchPlan) -> bool:
        cards = chosen_cards.chosen_memories(plan.card_shares, self.cards()) if plan.card_shares else self.memories()
        if not cards:
            return False
        cache_types = cache_types_in(plan.extra_args, plan.run.get("kv_cache_type", self.config.kv_cache_type))
        estimates = [self.full_estimate_mb(replace(plan, load_options={**plan.load_options, "kv_cache_type": kind}))
                     for kind in cache_types]
        weights_and_cache_mb = sum(estimates) / len(estimates) - self.config.load_overhead_mb
        return weights_and_cache_mb > sum(card.free_mb for card in cards)

    def _workers_for(self, plan: LaunchPlan) -> list[rpc.RpcWorker]:
        mode = plan.rpc_mode
        if mode == RPC_NEVER or not self.health.workers:
            return []
        if mode == RPC_AUTO and self.full_estimate_mb(plan) <= self.config.vram_budget_mb:
            return []
        wanted = self.health.named(plan.settings.get("rpc_workers"))
        self._free_workers_for(plan.model.name, wanted)
        answering = self._reachable_workers(wanted)
        if len(answering) == len(wanted):
            return answering
        silent = ", ".join(f"{worker.label} ({worker.address})" for worker in wanted if worker not in answering)
        reason = f"{plan.model.name} is set to use rpc workers, and {silent} did not answer"
        if plan.settings.get("rpc_when_down") == FAIL:
            raise WorkersDown(f"{reason}; start the worker, or set rpc_when_down to local to load it on this machine")
        log.warning("%s; loading it on this machine instead", reason)
        return []

    def _free_workers_for(self, name: str, wanted: list[rpc.RpcWorker]) -> None:
        addresses = {worker.address for worker in wanted}
        with self.state:
            holders = [runner for runner in self.runners.values() if runner.alive and runner.name != name
                       and addresses & {worker.address for worker in runner.plan.workers}]
            busy = [runner for runner in holders if runner.in_flight]
            if busy:
                held = ", ".join(sorted({worker.label for runner in busy for worker in runner.plan.workers
                                         if worker.address in addresses}))
                raise WorkersBusy(f"rpc worker {held} is serving {', '.join(runner.name for runner in busy)}, which is answering "
                                  f"a request, and a worker serves one model at a time; try {name} again when it is done")
            for runner in holders:
                runner.stopping = True
                del self.runners[runner.name]
                self.evictions += 1
        for runner in holders:
            log.info("unloading %s to free rpc worker %s for %s", runner.name,
                     ", ".join(worker.label for worker in runner.plan.workers), name)
            self._stop(runner)

    def _fits_here_now(self, plan: LaunchPlan) -> bool:
        needed = self.estimate_mb(plan)
        with self.state:
            busy_mb = sum(runner.estimate_mb for runner in self.runners.values() if runner.in_flight)
            idle_mb = sum(runner.estimate_mb for runner in self.runners.values() if not runner.in_flight)
        card = self.memory()
        return busy_mb + needed <= self.config.vram_budget_mb and (card is None or card.free_mb + idle_mb >= needed)

    def drop_if_dead(self, runner: Runner) -> bool:
        deadline = time.monotonic() + DEATH_WAIT_SECONDS
        while runner.process.poll() is None and time.monotonic() < deadline:
            time.sleep(DEATH_POLL_SECONDS)
        if runner.process.poll() is None:
            if not self.extras.is_extra(runner.plan.runtime_name):
                return False
            self._stop(runner)
        self._put_off_draft_that_died(runner)
        if not self.closing and not runner.may_be_broken_by_a_restricted_key:
            self.extras.go_back(runner.name, runner.plan.runtime_name, "it stopped answering during a request", self.resolve_name)
        with self.state:
            runner.stopping = True
            if self.runners.get(runner.name) is runner:
                del self.runners[runner.name]
                self.crashes[runner.name] += 1
        log.warning("the model runner for %s died with %s while answering a request", runner.name, runner.process.returncode)
        return True

    def workers_status(self) -> list[dict]:
        used_by: dict[str, list[str]] = {}
        for runner in self.loaded():
            for worker in runner.plan.workers:
                used_by.setdefault(worker.address, []).append(runner.name)
        return self.health.describe(used_by)

    def _is_loaded(self, name: str) -> bool:
        with self.state:
            runner = self.runners.get(name)
            return bool(runner and runner.alive)

    def _reuse(self, plan: LaunchPlan) -> Runner | None:
        with self.state:
            self._put_requests_before_prompt_work(plan.model.name)
            runner = self.runners.get(plan.model.name)
            if runner and runner.alive and runner.plan.key == plan.key:
                runner.plan.model = plan.model
                runner.in_flight += 1
                runner.expires_at = None
                runner.expires_wall = None
                runner.unload_requested = False
                runner.cancel_at = None
                runner.rests = True
                self.rested.discard(plan.model.name)
                return runner
        return None

    def _reuse_on_its_earlier_cards(self, name: str, planned: Callable[[CardSetting], LaunchPlan]) -> Runner | None:
        at_start = self._card_setting_at_start(name)
        if at_start is None or is_on_the_same_cards(at_start.settings, self.card_setting(name).settings):
            return None
        return self._reuse(planned(at_start))

    def note_keep_alive(self, runner: Runner, keep_alive: float | None, holder: str = UNRESTRICTED) -> None:
        with self.state:
            runner.latest_keep_alive = keep_alive
            runner.latest_holder = holder
            if holder == UNRESTRICTED:
                runner.held_until, runner.asked_by = {}, {}
            runner.asked_by[holder] = keep_alive
            runner.latest_keep_alive_noted = True

    @staticmethod
    def _hold_the_longest(runner: Runner, keep_alive: float | None, holder: str) -> float | None:
        if holder == UNRESTRICTED:
            runner.held_until, runner.asked_by = {}, {UNRESTRICTED: keep_alive}
        runner.held_until.update({name: hold_end(runner, asked) for name, asked in runner.asked_by.items()})
        runner.asked_by = {}
        longest = max(runner.held_until.values())
        if longest == runner.held_until[holder]:
            return keep_alive
        return FOREVER if longest == math.inf else longest - runner.last_used

    def _settle_expiry(self, runner: Runner, keep_alive: float | None) -> bool:
        holder = UNRESTRICTED
        if runner.latest_keep_alive_noted:
            keep_alive, holder = runner.latest_keep_alive, runner.latest_holder
            runner.latest_keep_alive_noted = False
        keep_alive = self._hold_the_longest(runner, keep_alive, holder)
        if keep_alive is FOREVER:
            runner.expires_at = runner.expires_wall = None
        else:
            runner.expires_at = runner.last_used + keep_alive
            runner.expires_wall = time.time() + keep_alive
        return (keep_alive == 0 and not self.queued(runner.name)) or runner.unload_requested

    def release(self, runner: Runner, keep_alive: float | None) -> None:
        stop_now = False
        with self.state:
            runner.in_flight -= 1
            runner.last_used = time.monotonic()
            if runner.in_flight == 0:
                stop_now = self._settle_expiry(runner, keep_alive)
            self.state.notify_all()
        if stop_now:
            self.unload_runner(runner)

    def borrow(self, name: str) -> Runner | None:
        with self.state:
            self._put_requests_before_prompt_work(name)
            runner = self.runners.get(name)
            if not runner or not runner.alive or runner.unload_requested:
                return None
            runner.in_flight += 1
            return runner

    def give_back(self, runner: Runner) -> None:
        with self.state:
            runner.in_flight -= 1
            stop_now = False
            if runner.in_flight == 0 and runner.latest_keep_alive_noted:
                runner.last_used = time.monotonic()
                stop_now = self._settle_expiry(runner, None)
            elif runner.in_flight == 0:
                stop_now = runner.unload_requested
            self.state.notify_all()
        if stop_now:
            self.unload_runner(runner)

    def touch(self, model: Model, keep_alive: float | None) -> bool:
        with self.state:
            runner = self.runners.get(model.name)
            if not runner or not runner.alive:
                return False
            runner.in_flight += 1
        self.note_keep_alive(runner, keep_alive)
        self.release(runner, keep_alive)
        return True

    def holds(self, name: str) -> bool:
        with self.state:
            runner = self.runners.get(name)
            return bool(runner and runner.alive)

    def refresh_record(self, model: Model) -> None:
        with self.state:
            runner = self.runners.get(model.name)
            if runner and runner.plan.model.load_digest == model.load_digest:
                runner.plan.model = model

    def unload(self, name: str, rest: bool = True) -> bool:
        is_main_model = name == self.main_model()
        with self.state:
            if rest:
                self.rested.add(name)
            runner = self.runners.get(name)
            if self.retired and self.retired.name == name:
                self.retired.unload_requested = True
            for loading in self.loading.values():
                if loading.name != name:
                    continue
                if loading.plan.purpose:
                    loading.abandoned = True
                elif is_main_model:
                    loading.unload_requested = True
                    loading.rests = rest
        if not runner:
            return False
        self.unload_runner(runner, rest)
        self._limit_the_wait(runner)
        return True

    def _limit_the_wait(self, runner: Runner) -> None:
        if not self.config.drain_seconds:
            return
        with self.state:
            if runner.in_flight and runner.unload_requested and runner.cancel_at is None:
                runner.cancel_at = time.monotonic() + self.config.drain_seconds

    def _cancel_overdue(self) -> None:
        now = time.monotonic()
        with self.state:
            overdue = [runner for runner in self.runners.values()
                       if runner.in_flight and runner.cancel_at is not None and runner.cancel_at <= now]
            for runner in overdue:
                runner.cancelled = runner.stopping = True
                del self.runners[runner.name]
                if runner.rests:
                    self.rested.add(runner.name)
            self.state.notify_all()
        for runner in overdue:
            log.warning("unloading %s: %d request(s) were still being answered %d s after the unload and are cancelled",
                        runner.name, runner.in_flight, self.config.drain_seconds)
            self._stop(runner)

    def unload_runner(self, runner: Runner, rest: bool = True) -> None:
        with self.state:
            runner.rests = rest and runner.rests
            if runner.in_flight:
                runner.expires_at = time.monotonic()
                runner.expires_wall = time.time()
                runner.unload_requested = True
                return
            runner.stopping = True
            runner.unload_requested = True
            if self.runners.get(runner.name) is runner:
                del self.runners[runner.name]
                if runner.rests:
                    self.rested.add(runner.name)
            self.state.notify_all()
        self._stop(runner)

    def _retire(self, name: str) -> Runner | None:
        with self.state:
            runner = self.runners.get(name)
            if not runner:
                return None
            deadline = time.monotonic() + WAIT_FOR_IDLE_SECONDS
            self.awaited[name] += 1
            try:
                self.swap_began()
                while runner.in_flight and runner.alive and time.monotonic() < deadline:
                    self.state.wait(timeout=1)
            finally:
                self.awaited[name] -= 1
            if runner.in_flight and runner.alive:
                raise LoadError(f"{name} is still answering another request with different settings; try again when it is done")
            if runner.process.poll() is not None and not runner.cancelled:
                self.crashes[name] += 1
            runner.stopping = True
            self.retired = runner
            if self.runners.get(name) is runner:
                del self.runners[name]
        self._stop(runner)
        return runner

    def _read_cards(self) -> CardReadings:
        return CardReadings(self.cards(), self.process_memory_by_card() if self.runners else {})

    def _mb_on_card(self, runner: Runner, card_id: str, readings: CardReadings) -> float:
        if not runner.alive:
            return 0
        by_card = readings.by_process.get(runner.process.pid)
        if by_card:
            return by_card.get(card_id, 0)
        fractions = self._fractions_on_cards(runner)
        return runner.estimate_mb * (1 if fractions is None else fractions.get(card_id, 0))

    def _fractions_on_cards(self, runner: Runner) -> dict[str, float] | None:
        plan = runner.plan
        if plan.card_shares:
            return {share.id: chosen_cards.share_on(plan.card_shares, {share.id}) for share in plan.card_shares}
        set_by_environment = any(name.startswith(RUNTIME_VARIABLE_PREFIX) for name in os.environ)
        if plan.workers or plan.model.projector_path or set_by_environment:
            return None
        arguments = placement_arguments(plan) + passed_on_arguments(plan)
        return chosen_cards.fractions_by_arguments(arguments, runner.cards_at_launch, self.backend, os.environ)

    def _is_counted_in_full(self, runner: Runner, readings: CardReadings) -> bool:
        return runner.process.pid not in readings.by_process and self._fractions_on_cards(runner) is None

    def _room_without(self, leaving: list[Runner], shares: tuple[CardShare, ...], readings: CardReadings) -> int | None:
        returned = {share.id: sum(self._mb_on_card(runner, share.id, readings) for runner in leaving) for share in shares}
        return chosen_cards.room_mb(shares, readings.cards, returned)

    def _room_to_make(self, plan: LaunchPlan, needed_mb: int, readings: CardReadings) -> int:
        most_room = self._room_without(list(self.runners.values()), plan.card_shares, readings)
        if most_room is None or most_room >= needed_mb:
            return needed_mb
        least_mb = self._least_on_card_mb(plan, needed_mb)
        if most_room < least_mb:
            raise NoRoom(f"no room for {plan.model.name} on its chosen cards: it needs ~{needed_mb} MiB, at least {least_mb} MiB "
                         f"of it on them, and even with every loaded model unloaded there is room for only {most_room} MiB "
                         "(other programs may use the rest)")
        unloaded_first = [runner for runner in self.runners.values()
                          if (runner.process.pid in readings.by_process or self._is_counted_in_full(runner, readings))
                          and any(self._mb_on_card(runner, share.id, readings) for share in plan.card_shares)]
        return max(least_mb, self._room_without(unloaded_first, plan.card_shares, readings)) if unloaded_first else least_mb

    @staticmethod
    def _is_held_to_its_cards(plan: LaunchPlan, needed_mb: int) -> bool:
        return bool(plan.card_shares) and needed_mb > 0 and not keeps_part_in_ram(with_passed_on_layout(plan))

    def _check_room_on_chosen_cards(self, plan: LaunchPlan) -> None:
        needed_mb = self.estimate_mb(plan)
        if self._is_held_to_its_cards(plan, needed_mb):
            self._room_to_make(plan, needed_mb, self._read_cards())

    def _busy_in_the_way(self, plan: LaunchPlan, needed_mb: int) -> list[Runner]:
        if not self._is_held_to_its_cards(plan, needed_mb):
            return []
        readings = self._read_cards()
        aim_mb = self._room_to_make(plan, needed_mb, readings)
        everything = list(self.runners.values())
        busy = [runner for runner in everything if self._is_busy_beside(plan, runner)]
        busy_mb = sum(runner.estimate_mb for runner in busy)
        if busy_mb and busy_mb + aim_mb > self.config.vram_budget_mb:
            return busy
        room = self._room_without([runner for runner in everything if runner not in busy], plan.card_shares, readings)
        if room is None or room >= aim_mb:
            return []
        return self._holders_on(self._cards_needed_by(plan.card_shares), busy)

    def _is_busy_beside(self, plan: LaunchPlan, runner: Runner) -> bool:
        return runner.name != plan.model.name and (runner.in_flight > 0 or self.queued(runner.name))

    def _wait_for_chosen_cards(self, plan: LaunchPlan, needed_mb: int, marked: set[str]) -> None:
        deadline = time.monotonic() + WAIT_FOR_IDLE_SECONDS
        with self.state:
            while busy := self._busy_in_the_way(plan, needed_mb):
                if time.monotonic() > deadline:
                    raise NoRoom(f"no room on the GPU for {plan.model.name}: the models in its way are busy")
                self._mark_awaited(busy, marked)
                self.state.wait(timeout=1)

    @contextmanager
    def _swap_wait(self):
        marked: set[str] = set()
        try:
            yield marked
        finally:
            with self.state:
                self.awaited.subtract(marked)

    def _mark_awaited(self, runners: list[Runner], marked: set[str]) -> None:
        newly_awaited = {runner.name for runner in runners} - marked
        marked.update(newly_awaited)
        self.awaited.update(newly_awaited)
        if newly_awaited:
            self.swap_began()

    def _cards_needed_by(self, shares: tuple[CardShare, ...]) -> set[str]:
        if shares:
            return {share.id for share in shares}
        if not any(runner.plan.card_shares for runner in self.runners.values()):
            return set()
        card = gpu.measured_card(self.cards(), self.backend.memory_backend)
        return {card.id} if card and card.id else set()

    def _holders_on(self, wanted: set[str], holders: list[Runner]) -> list[Runner]:
        if not wanted:
            return holders
        readings = self._read_cards()
        return [runner for runner in holders if any(self._mb_on_card(runner, card_id, readings) for card_id in wanted)]

    def _unload_models_it_cannot_share_with(self, name: str, marked: set[str]) -> None:
        deadline = time.monotonic() + WAIT_FOR_IDLE_SECONDS
        while True:
            with self.state:
                unshared = [runner for runner in self.runners.values() if not self.may_share(name, runner.name)]
                if not unshared:
                    return
                idle = next((runner for runner in unshared if runner.in_flight == 0 and not self.queued(runner.name)), None)
                if idle is None:
                    if self.closing:
                        raise LoadAborted("the engine is stopping")
                    if time.monotonic() > deadline:
                        busy = ", ".join(runner.name for runner in unshared)
                        raise NoRoom(f"{name} may not be loaded beside {busy} ({LOADS_WITH}), which is still answering a "
                                     "request; try again when it is done")
                    self._mark_awaited(unshared, marked)
                    self.state.wait(timeout=1)
                    continue
                idle.stopping = True
                del self.runners[idle.name]
                self.evictions += 1
            log.info("unloading %s: it may not be loaded beside %s (%s)", idle.name, name, LOADS_WITH)
            self._stop(idle)

    def _make_room(self, needed_mb: int, plan: LaunchPlan) -> None:
        if needed_mb == 0:
            return
        self._wait_for_runtimes_that_died()
        deadline = time.monotonic() + WAIT_FOR_IDLE_SECONDS
        with self._swap_wait() as marked:
            self._evict_until_it_fits(needed_mb, plan, deadline, marked)

    def _evict_until_it_fits(self, needed_mb: int, plan: LaunchPlan, deadline: float, marked: set[str]) -> None:
        for_name = plan.model.name
        while True:
            with self.state:
                self._wait_for_chosen_cards(plan, needed_mb, marked)
                held = self._is_held_to_its_cards(plan, needed_mb)
                aim_mb = self._room_to_make(plan, needed_mb, self._read_cards()) if held else needed_mb
                ours = sum(runner.estimate_mb for runner in self.runners.values())
                within_budget = ours + aim_mb <= self.config.vram_budget_mb
                room = self._room_mb(plan.card_shares)
                fits_card = room is None or room >= aim_mb
                if within_budget and fits_card:
                    if aim_mb < needed_mb:
                        log.warning("%s needs ~%d MiB but its chosen card has room for only %s MiB; the model runner will fit what "
                                    "it can and keep the rest in RAM", for_name, needed_mb, room)
                    return
                holders = [runner for runner in self.runners.values() if runner.estimate_mb > 0]
                on_card = [] if fits_card else self._holders_on(self._cards_needed_by(plan.card_shares), holders)
                in_the_way = on_card or ([] if within_budget else holders)
                idle = sorted((runner for runner in in_the_way if runner.in_flight == 0 and not self.queued(runner.name)),
                              key=lambda runner: runner.last_used)
                if not in_the_way:
                    if not fits_card:
                        log.warning("%s needs ~%d MiB but only %d MiB is free on the card (used by other programs); "
                                    "the model runner will fit what it can", for_name, needed_mb, room)
                    return
                if not idle:
                    self._mark_awaited(in_the_way, marked)
                    if time.monotonic() > deadline:
                        raise NoRoom(f"no room on the GPU for {for_name}: every loaded model is busy")
                    self.state.wait(timeout=1)
                    continue
                victim = idle[0]
                victim.stopping = True
                del self.runners[victim.name]
                self.evictions += 1
            log.info("unloading %s to make room for %s: it needs ~%d MiB on the card", victim.name, for_name, aim_mb)
            self._stop(victim)

    def _others_loaded(self, plan: LaunchPlan) -> list[Runner]:
        with self.state:
            return [runner for runner in self.runners.values() if runner.alive and runner.name != plan.model.name]

    def _part_in_ram_mb(self, plan: LaunchPlan) -> int:
        if plan.cpu_only:
            return self.full_estimate_mb(plan)
        cards = chosen_cards.chosen_memories(plan.card_shares, self.cards()) if plan.card_shares else self.memories()
        spilled_mb = max(0, self.estimate_mb(plan) - sum(card.free_mb for card in cards)) if cards else 0
        return max(spilled_mb, self._kept_off_the_card_mb(plan))

    def _kept_off_the_card_mb(self, plan: LaunchPlan) -> int:
        whole_mb = self.full_estimate_mb(plan)
        experts_mb = experts_in_ram_mb(plan, int(plan.model.gguf.expert_bytes / gpu.MIB)) or 0
        cache_mb = self._cache_mb(plan, plan.model) if keeps_cache_in_ram(plan) else 0
        return min(whole_mb, layers_in_ram_mb(plan, whole_mb, partial(self._names_of_cards, plan)) + experts_mb + cache_mb)

    def _names_of_cards(self, plan: LaunchPlan) -> set[str]:
        return self.backend.device_names(len(plan.card_shares or self._cards_the_runner_can_use({}) or ()))

    def ram_needed_mb(self, plan: LaunchPlan) -> int:
        launched = self._as_it_would_launch(plan)
        measured = self._measured_ram(launched)
        if measured:
            return measured.needed_mb + max(0, self._part_in_ram_mb(launched) - measured.off_the_card_mb)
        runtime_mb = RUNTIME_RAM_MB if self.extras.is_extra(plan.runtime_name) else runtime_ram_mb(plan)
        return runtime_mb + prompt_cache_mb(self.config, plan) + self._part_in_ram_mb(launched)

    def _as_it_would_launch(self, plan: LaunchPlan) -> LaunchPlan:
        plan = self._by_layers_if_refused(self._with_guess_and_slots(plan))
        plan = self._leaving_out_expert_cache(plan, self._refused_expert_cache(plan))
        plan = self._with_tuned(plan, self._tuned_choice(plan))
        return replace(plan, load_choice=self._load_choice(plan))

    def _ram_settings(self, plan: LaunchPlan) -> tuple | None:
        try:
            return ram_settings(self.config, self.backend.name, plan)
        except (OSError, ValueError) as error:
            log.warning("what %s takes of the machine's memory is not measured: %s", plan.model.name, error)
            return None

    def _measured_ram(self, plan: LaunchPlan) -> MeasuredRam | None:
        settings = self._ram_settings(plan)
        with self.state:
            by_context = self.measured_ram.get(settings, {})
            return by_context.get(min((ctx for ctx in by_context if ctx >= plan.ctx), default=None))

    def _ram_beside(self, runner: Runner | None = None) -> RamReading:
        room_mb = self.ram_under_limit()
        if room_mb is None:
            return RamReading(None, None)
        with self.state:
            others = [other for other in self.started if other is not runner and other.process.poll() is None]
            is_quiet = not any(other.in_flight for other in others)
            return RamReading(room_mb, {id(other): other.last_used for other in others} if is_quiet else None)

    def _note_ram_after_start(self, runner: Runner, before: RamReading, off_the_card_mb: int) -> None:
        if before.room_mb is None or runner.plan.purpose == TEST:
            return
        taken_mb = before.taken_until(self._ram_beside(runner))
        runner.ram_settings = self._ram_settings(runner.plan)
        if taken_mb is None or runner.ram_settings is None:
            return
        needed_mb = max(taken_mb, LEAST_RUNTIME_RAM_MB) + prompt_cache_mb(self.config, runner.plan)
        with self.state:
            self.measured_ram.setdefault(runner.ram_settings, {})[runner.plan.ctx] = MeasuredRam(needed_mb, off_the_card_mb)

    def _note_ram_after_stop(self, runner: Runner, before: RamReading) -> None:
        returned_mb = self._ram_beside(runner).taken_until(before)
        with self.state:
            by_context = self.measured_ram.get(runner.ram_settings, {})
            measured = by_context.get(runner.plan.ctx)
            if returned_mb is not None and measured:
                by_context[runner.plan.ctx] = replace(measured, needed_mb=max(measured.needed_mb, returned_mb))

    def _may_leave_for(self, plan: LaunchPlan, runner: Runner) -> bool:
        is_larger_main_model = runner.name == self.main_model() and runner.plan.model.size > plan.model.size
        return runner.in_flight == 0 and not self.queued(runner.name) and not is_larger_main_model

    def _missing_ram(self, plan: LaunchPlan) -> str:
        room_mb = self.ram_under_limit() if self._others_loaded(plan) else None
        if room_mb is None:
            return ""
        needed_mb, usable = self.ram_needed_mb(plan), usable_mb(room_mb)
        return "" if usable >= needed_mb else (f"it needs ~{needed_mb} MiB of the machine's memory and {usable} MiB is usable under "
                                               "the engine's limit")

    def _make_room_in_ram(self, plan: LaunchPlan) -> None:
        for_name = plan.model.name
        while missing := self._missing_ram(plan):
            with self.state:
                others = self._others_loaded(plan)
                if not others:
                    return
                idle = [runner for runner in others if self._may_leave_for(plan, runner)]
                if not idle:
                    log.warning("%s loads beside %s all the same, because none of them may leave for it now, but %s", for_name,
                                ", ".join(runner.name for runner in others), missing)
                    return
                victim = min(idle, key=lambda runner: runner.last_used)
                victim.stopping = True
                del self.runners[victim.name]
                self.evictions += 1
            log.info("unloading %s to make room for %s: %s", victim.name, for_name, missing)
            self._stop(victim)

    def _log_path(self, name: str) -> Path:
        return self.state_dir / "logs" / f"{safe_file_name(name)}.log"

    def _cards_to_split_over(self, plan: LaunchPlan) -> list[gpu.Card]:
        is_beside_chosen_cards = (self.card_choices.names_a_card()
                                  or any(card_shares(settings) for settings in self.config.model_settings.values()))
        return self.cards() if is_beside_chosen_cards and not plan.card_shares and not plan.cpu_only else []

    def log_reader(self, name: str) -> LogFileReader:
        return LogFileReader(self._log_path(name))

    def runner_keys(self) -> set[str]:
        with self.state:
            return {runner.api_key for runner in [*self.runners.values(), *self.loading.values()] if runner.api_key}

    @contextmanager
    def _starting(self):
        with self.state:
            if self.closing:
                raise LoadAborted("the engine is stopping")
            self.starting += 1
        try:
            yield
        finally:
            with self.state:
                self.starting -= 1
                self.state.notify_all()

    def _wait_for_runtimes_that_died(self) -> None:
        with self.state:
            died = [runner for runner in self.started if runner.process.poll() is not None]
        for runner in died:
            runner.process.wait()

    def _launch(self, plan: LaunchPlan, estimate: int, restores_prompt: bool = True) -> Runner:
        if self.closing:
            raise LoadAborted("the engine is stopping")
        port = free_port()
        if plan.slot_dir:
            plan.slot_dir.mkdir(parents=True, exist_ok=True)
        logs = self.state_dir / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        log_path = self._log_path(plan.model.name)
        log_offset = size_of(log_path)
        split_pair = self._split_pair(plan, split_mode_of(plan))
        environment = wsl.runtime_environment(library_folders(plan), self.backend.name)
        is_extra = self.extras.is_extra(plan.runtime_name)
        if is_extra:
            library_variable = system.current().library_path_variable
            environment = {**needed_environment(environment), library_variable: environment[library_variable],
                           **without_kept_bytecode(self.state_dir.absolute())}
        if plan.cpu_only:
            environment.update(self.backend.cpu_only_environment)
        if plan.card_shares:
            environment[self.backend.card_list_variable] = LIST_SEPARATOR.join(share.id for share in plan.card_shares)
        if plan.capped_from:
            log.info("%s was asked for a context of %d; its max_ctx caps it at %d", plan.model.name, plan.capped_from,
                     plan.settings["max_ctx"])
        started = time.monotonic()
        on_workers = f", with rpc workers {', '.join(worker.label for worker in plan.workers)}" if plan.workers else ""
        api_key = secrets.token_urlsafe(KEY_BYTES)
        private_file = self.extras.private_file(plan, port, api_key) if is_extra else (api_key, KEY_ENDING)
        key_file = self._write_private_file(plan.model.name, *private_file)
        if is_extra:
            arguments = self.extras.arguments(plan, port, api_key, key_file)
        else:
            arguments = build_arguments(self.config, plan, port, key_file)
        log.info("loading %s (ctx %d, ~%d MiB here%s): %s", plan.model.name, plan.ctx, estimate, on_workers,
                 hide(" ".join(arguments[1:]), api_key))
        if plan.cards_set_by != FROM_NOTHING and not plan.cpu_only:
            log.info("%s goes on %s (%s)", plan.model.name, cards_in_words(plan.settings), SET_IN_WORDS[plan.cards_set_by])
        runner = None
        try:
            cards_at_launch = self._cards_to_split_over(plan)
            launcher = self.extra_launcher if is_extra else self.launcher
            if is_extra and (problem := self.extras.start_problem(plan.runtime_name)):
                raise LoadError(f"{plan.runtime_name} cannot be started: {problem}")
            self._wait_for_runtimes_that_died()
            ram_before = self._ram_beside()
            off_the_card_mb = 0 if ram_before.room_mb is None else self._part_in_ram_mb(plan)
            with self._starting():
                try:
                    process = launcher(arguments, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=environment, start_new_session=True)
                except OSError as error:
                    if is_extra:
                        raise
                    log.error("the model runtime %s could not be started: %s", arguments[0], error.strerror)
                    raise LoadError(f"the model runtime could not be started ({error.strerror}); {CHECK_HINT}") from error
                runner = Runner(plan=plan, port=port, process=process, estimate_mb=estimate, process_memory=self.process_memory,
                                api_key=api_key, key_file=key_file, slots=slots_the_runtime_gets(self.config, plan),
                                cards_at_launch=cards_at_launch, is_extra=is_extra)
                with self.state:
                    self.loading[id(runner)] = runner
                    self.started = [*(earlier for earlier in self.started if earlier.process.poll() is None), runner]
            try:
                runner.log_thread = start_scrubbed_log(process, log_path, api_key)
                self._wait_until_ready(runner, log_path)
                self._finish_loading(runner, started, log_path, log_offset)
                self._note_ram_after_start(runner, ram_before, off_the_card_mb)
                runner.prompt_launch = self._prompt_launch(plan)
                slot_is_clean = not restores_prompt or self.prompts.restore(runner, partial(self._check_abandoned, runner))
            except LoadError as error:
                self._stop(runner)
                runtime_log = last_part_of(log_path, log_offset) if split_pair and isinstance(error, RunnerExited) else ""
                refusal = refusal_in(runtime_log, plan.model.architecture)
                if refusal:
                    self._note_refusal(plan, split_pair, refusal)
                if refusal and refusal.part == EXPERT_CACHE and self._uses_expert_cache(plan):
                    raise ExpertCacheRefused(str(error)) from error
                raise
            except Exception as error:
                self._stop(runner)
                log.exception("loading %s failed after its runtime had started", plan.model.name)
                raise LoadError(f"loading {plan.model.name} failed on an unexpected error; the engine log has the details") from error
        finally:
            if runner is not None:
                with self.state:
                    self.loading.pop(id(runner), None)
            key_file.unlink(missing_ok=True)
        return runner if slot_is_clean else self._launch_again_without_prompt(runner, estimate)

    def _launch_again_without_prompt(self, runner: Runner, estimate: int) -> Runner:
        self._stop(runner)
        self._check_abandoned(runner)
        fresh = self._launch(runner.plan, estimate, restores_prompt=False)
        fresh.unload_requested = fresh.unload_requested or runner.unload_requested
        fresh.rests = fresh.rests and runner.rests
        return fresh

    def _finish_loading(self, runner: Runner, started: float, log_path: Path, log_offset: int) -> None:
        plan = runner.plan
        runner.last_used = time.monotonic()
        runner.load_seconds = runner.last_used - started
        runner.cpu_library = loaded_cpu_library(runner.process.pid)
        log.info("loaded %s in %.1fs on port %d", plan.model.name, runner.load_seconds, runner.port)
        if plan.purpose != TEST and plan.load_choice.mode == loadmode.LOCKED and loadmode.LOCK_FAILED in text_from(log_path, log_offset):
            runner.plan = replace(plan, load_choice=LoadChoice(loadmode.LOCK_REFUSED, loadmode.MAPPED))
            self._forget_locking(plan)

    def _forget_locking(self, plan: LaunchPlan) -> None:
        if plan.is_shaped_by_a_restricted_key:
            return
        log.warning("%s could not be locked in memory, so locking it is no longer remembered", plan.model.name)
        facts = self._load_facts(plan)
        if facts:
            self.records.forget_mode(facts.key, loadmode.LOCKED)

    def _check_abandoned(self, runner: Runner) -> None:
        if self.closing:
            raise LoadAborted("the engine is stopping")
        if runner.abandoned:
            raise LoadAborted(f"{runner.name} was unloaded while it was loading")
        if runner.plan.asker_left and runner.plan.asker_left():
            raise LoadAborted(f"the client that asked for the {TUNING} went away")
        if self._keeps_a_request_waiting(runner):
            raise LoadAborted(f"a request needed the engine while {runner.name} was loading")

    def _keeps_a_request_waiting(self, runner: Runner) -> bool:
        purpose = runner.plan.purpose
        if purpose in ("", HELD):
            return False
        with self.state:
            return any(count and (purpose == TEST or name != runner.name) for name, count in self.waiting.items())

    def _remove_stale_key_files(self) -> None:
        folder = self.state_dir / KEYS_FOLDER
        if not folder.is_dir():
            return
        for path in folder.iterdir():
            if path.is_file():
                path.unlink(missing_ok=True)

    def _write_private_file(self, name: str, text: str, ending: str) -> Path:
        folder = self.state_dir / KEYS_FOLDER
        folder.mkdir(parents=True, exist_ok=True)
        folder.chmod(PRIVATE_FOLDER_MODE)
        path = folder / f"{safe_file_name(name)}.{secrets.token_hex(4)}.{ending}"
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, PRIVATE_FILE_MODE)
        with os.fdopen(descriptor, "w") as output:
            output.write(text + "\n")
        return path

    def _attached_addresses(self) -> set[str]:
        with self.state:
            holders = [runner for runner in self.runners.values() if runner.alive] + list(self.loading.values())
            return {worker.address for runner in holders for worker in runner.plan.workers}

    def _reachable_workers(self, workers: list[rpc.RpcWorker]) -> list[rpc.RpcWorker]:
        attached = self._attached_addresses()
        reachable = self.health.check([worker for worker in workers if worker.address not in attached], silence_is_down=True)
        return [worker for worker in workers if worker.address in attached or worker in reachable]

    def _silent_workers(self, runner: Runner) -> list[rpc.RpcWorker]:
        reachable = self.health.check(list(runner.plan.workers))
        return [worker for worker in runner.plan.workers if worker not in reachable]

    def _check_workers_while_loading(self, runner: Runner) -> None:
        silent = self._silent_workers(runner)
        if silent:
            names = ", ".join(f"{worker.label} ({worker.address})" for worker in silent)
            raise WorkersDown(f"rpc worker {names} stopped answering while {runner.name} was loading")

    def _blame_unconfirmed_workers(self, runner: Runner) -> None:
        self._check_workers_while_loading(runner)
        unconfirmed = [worker for worker in runner.plan.workers if not self.health.answered_last(worker)]
        if unconfirmed:
            names = ", ".join(f"{worker.label} ({worker.address})" for worker in unconfirmed)
            raise WorkersDown(f"the model runner for {runner.name} exited while loading, and rpc worker {names} did not answer")

    @staticmethod
    def answers(runner: Runner) -> bool:
        try:
            ask_within(HEALTH_TIMEOUT_SECONDS, runner.port, runner.ready_route, runner.headers)
            return True
        except (OSError, ValueError, http.client.HTTPException):
            return False

    def _wait_until_ready(self, runner: Runner, log_path: Path) -> None:
        load_limit = time.monotonic() + self.config.load_timeout_seconds
        deadline = min(load_limit, runner.plan.ready_by or load_limit)
        next_worker_check = time.monotonic() + WORKER_RECHECK_SECONDS
        may_get_the_key = not runner.is_extra
        while time.monotonic() < deadline:
            self._check_abandoned(runner)
            if runner.process.poll() is not None:
                if runner.log_thread:
                    runner.log_thread.join(timeout=LOG_DRAIN_SECONDS)
                log.error("the model runner for %s exited with %s while loading; its last lines: %s", runner.name,
                          runner.process.returncode, scrub(last_lines(log_path)))
                if runner.plan.workers:
                    self._blame_unconfirmed_workers(runner)
                raise RunnerExited(f"the model runner for {runner.name} exited with {runner.process.returncode} while loading; "
                                   "the engine log has the details")
            if runner.plan.workers and time.monotonic() >= next_worker_check:
                self._check_workers_while_loading(runner)
                next_worker_check = time.monotonic() + WORKER_RECHECK_SECONDS
            may_get_the_key = may_get_the_key or self._ask_while_wanted(runner, partial(refuses_a_made_up_key, runner))
            if may_get_the_key and self.answers(runner):
                return
            time.sleep(HEALTH_POLL_SECONDS)
        if deadline < load_limit:
            raise LoadError(f"{runner.name} did not finish loading within the time limit of the {TUNING}")
        raise LoadError(f"{runner.name} did not finish loading within {self.config.load_timeout_seconds}s")

    def _stop(self, runner: Runner) -> None:
        if runner.process.poll() is not None:
            runner.process.wait()
            return
        with self.state:
            is_asked, runner.asked_to_end = runner.asked_to_end, True
        is_in_the_way = runner.plan.purpose == TEST and self._keeps_a_request_waiting(runner)
        grace_seconds = GRACE_WHILE_A_REQUEST_WAITS_SECONDS if is_in_the_way else STOP_GRACE_SECONDS
        ram_before = self._ram_beside(runner)
        end_process(runner.process, grace_seconds, self.stop_signals, is_asked)
        self._note_ram_after_stop(runner, ram_before)
        log.info("unloaded %s", runner.name)

    def reap_once(self) -> None:
        self._cancel_overdue()
        no_load_is_running = self.load_lock.acquire(blocking=False)
        try:
            self._reap(expire=no_load_is_running)
        finally:
            if no_load_is_running:
                self.load_lock.release()

    def _reap(self, expire: bool) -> None:
        now = time.monotonic()
        with self.state:
            expired = [runner for runner in self.runners.values()
                       if expire and runner.in_flight == 0 and runner.expires_at is not None and runner.expires_at <= now
                       and (runner.unload_requested or not self.queued(runner.name))]
            dead = [runner for runner in self.runners.values() if runner.process.poll() is not None]
            for runner in expired + dead:
                runner.stopping = True
                if self.runners.get(runner.name) is runner:
                    del self.runners[runner.name]
            self.rested.update(runner.name for runner in expired if runner.rests and runner not in dead)
            self.crashes.update(runner.name for runner in dead)
        for runner in dead:
            self._put_off_draft_that_died(runner)
            on_workers = f" (it used rpc worker {', '.join(worker.label for worker in runner.plan.workers)})" if runner.plan.workers else ""
            log.warning("the model runner for %s died with %s%s; the next request loads it again", runner.name,
                        runner.process.returncode, on_workers)
        for runner in expired:
            self._stop(runner)

    def watch_workers_once(self) -> None:
        self._reachable_workers(self.health.workers)

    def _watch_workers_forever(self) -> None:
        while True:
            time.sleep(WORKER_WATCH_SECONDS)
            try:
                self.watch_workers_once()
            except Exception:
                log.exception("rpc worker watch failed")

    def _reap_forever(self) -> None:
        while True:
            time.sleep(REAPER_INTERVAL_SECONDS)
            try:
                self.reap_once()
            except Exception:
                log.exception("keep-alive reaper failed")

    def loaded(self) -> list[Runner]:
        with self.state:
            return [runner for runner in self.runners.values() if runner.alive]

    def drain(self, seconds: float) -> None:
        began = time.monotonic()
        with self.state:
            self.closing = True
            while (any(runner.in_flight and runner.alive for runner in self.runners.values())
                   and not self.stop_signals.is_urgent and (left := began + seconds - time.monotonic()) > 0):
                self.state.wait(min(left, STOP_POLL_SECONDS))
            cut = [runner for runner in self.runners.values() if runner.in_flight and runner.alive]
            for runner in cut:
                runner.cancelled = True
        for runner in cut:
            log.warning("stopping %s: %d request(s) were still being answered after %d s and are cancelled", runner.name,
                        runner.in_flight, time.monotonic() - began)

    def shutdown(self) -> None:
        with self.state:
            self.closing = True
            self.state.wait_for(lambda: not self.starting, timeout=STOP_GRACE_SECONDS)
            runners = {id(runner): runner for runner in [*self.runners.values(), *self.loading.values(), *self.started]}.values()
            self.runners.clear()
            self.loading.clear()
        for runner in runners:
            runner.stopping = True
            self._stop(runner)
            if runner.key_file:
                runner.key_file.unlink(missing_ok=True)


def hold_end(runner: Runner, keep_alive: float | None) -> float:
    return math.inf if keep_alive is FOREVER else runner.last_used + keep_alive


def size_of(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def text_from(path: Path, offset: int) -> str:
    try:
        with open(path, "rb") as handle:
            handle.seek(offset)
            return handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def ask_for_a_first_answer(runner: Runner) -> None:
    model = runner.plan.model
    if is_reranker(model):
        path, body = "/v1/rerank", {"query": "hello", "documents": ["hello"]}
    elif model.is_embedding:
        path, body = "/v1/embeddings", {"input": ["hello"]}
    else:
        path, body = "/completion", {"prompt": "hello", "n_predict": 1}
    ask_runner(runner, path, body, FIRST_ANSWER_TIMEOUT_SECONDS)


def first_chat(runner: Runner) -> dict:
    return {"model": runner.name, "messages": [{"role": "user", "content": "hello"}], "max_tokens": 1}


def refuses_a_made_up_key(runner: Runner) -> bool:
    asker = replace(runner, api_key=secrets.token_urlsafe(KEY_BYTES))
    try:
        ask_runner(asker, CHAT_ROUTE, first_chat(runner), HEALTH_TIMEOUT_SECONDS)
    except urllib.error.HTTPError as error:
        return error.code in KEY_REFUSED
    except (OSError, ValueError, http.client.HTTPException):
        return False
    raise LoadError(f"what answers on the port of {runner.name} takes any key, so it answers without its key")


def check_it_is_closed_to_others(runner: Runner, body: dict, ends: float) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(OPEN_PORT_TIMEOUT_SECONDS)
        if probe.connect_ex((ANOTHER_OWN_ADDRESS, runner.port)) == 0:
            raise ValueError("it can be reached from outside this machine")
    try:
        ask_runner(replace(runner, api_key=""), CHAT_ROUTE, body, seconds_left(ends))
    except urllib.error.HTTPError as error:
        if error.code in KEY_REFUSED:
            return
        raise
    raise ValueError("it answers without its key")


def ask_runner(runner: Runner, path: str, body: dict, timeout: float) -> bytes:
    return ask_within(timeout, runner.port, path, runner.headers, json.dumps(body).encode())


def safe_file_name(name: str) -> str:
    return name.replace("/", "_").replace(":", "_")


def last_lines(path: Path, count: int = 8) -> str:
    return " | ".join(map(line_to_log, LogFileReader(path).last(count, with_unfinished=True))) or "(no log)"
