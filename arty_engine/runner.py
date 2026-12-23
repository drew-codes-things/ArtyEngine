import hashlib
import http.client
import json
import logging
import os
import re
import secrets
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path

from . import cards as chosen_cards
from . import gpu, loadmode, rpc
from .autoctx import (ORIGIN_AUTO, ORIGIN_DEFAULT, ORIGIN_MODEL, ORIGIN_REQUEST, ORIGIN_SETTING, PLACEMENT_GPU_AND_RAM,
                      AutoContext, MemoryReading, SizingInputs, VISION_BUFFER_MB, choose_on_cards, choose_spilled, kv_cache_mb,
                      kv_shape, largest_count)
from .scrub import LIBRARY_WORD, scrub, start_scrubbed_log
from .backend import Backend, resolve_backend
from .config import DEFAULT_RUNTIME_NAME, RELEASE_FOLDER_DEPTH, Config, Runtime, SpeculativeSettings, depth_below
from .durations import FOREVER, parse_keep_alive
from .gguf import GgufError, whole_number
from .loadmode import LoadChoice, LoadRecords
from .model_settings import (FAIL, GPU_CHOICE, IDLE_SETTING, LIST_SEPARATOR, NO_SPLIT, PROMPT_ON_DISK, RPC_ALWAYS, RPC_AUTO, RPC_NEVER,
                             RUNTIME_CHOICE, CardShare, card_shares, layout_arguments, layout_for, run_arguments, run_settings, split_layout)
from .processor import RUNTIME_DEFAULT, Processor, ThreadChoice, loaded_cpu_library, read_processor, threads_for_load
from .promptdisk import PromptKeeper, PromptWork
from .runtime import SERVER, binary_in, locate_binary, runs_a_pinned_release
from .store import Model, ModelNotFound, ModelStore, parse_name
from .translate import THINKING_SWITCH

log = logging.getLogger("arty-engine.runner")

HEALTH_POLL_SECONDS = 0.25
HEALTH_TIMEOUT_SECONDS = 2
STOP_GRACE_SECONDS = 10
REAPER_INTERVAL_SECONDS = 1.0
WAIT_FOR_IDLE_SECONDS = 600
WORKER_RECHECK_SECONDS = 5.0
WORKER_WATCH_SECONDS = 15.0
RANK_POOLING = 4
SLOTS_FOLDER = "slots"
KEYS_FOLDER = "keys"
KEY_BYTES = 32
PRIVATE_FILE_MODE = 0o600
PRIVATE_FOLDER_MODE = 0o700
LOG_DRAIN_SECONDS = 2
DEATH_WAIT_SECONDS = 3.0
DEATH_POLL_SECONDS = 0.1
LOAD_TIMES_FILE = "load_times.json"
FIRST_ANSWER_TIMEOUT_SECONDS = 120
WARM, TEST = "warm", "test"
LOADED, BUSY, NO_ROOM = "loaded", "busy", "no room"
TOOL_TO_JSON = re.compile(r"\btool\s*\|\s*tojson(?:\(((?:[^()]|\([^()]*\))*)\))?")
COMPACT_SEPARATORS = 'separators=(",", ":")'
RUNTIME_VARIABLE_PREFIX = f"{LIBRARY_WORD.upper()}_ARG_"


class LoadError(RuntimeError):
    pass


class LoadAborted(LoadError):
    pass


class LoadTestRefused(LoadError):
    pass


class RunnerGone(Exception):
    pass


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
BY_HAND_SETTINGS = ("gpu_layers", "tensor_split", "tensor_overrides", "cpu_moe", "cpu_moe_layers", "kv_offload")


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

    @property
    def key(self) -> tuple:
        return (self.model.load_digest, self.ctx, self.speculative.draft, self.speculative.spec_type, self.cpu_only,
                json.dumps(self.load_options, sort_keys=True), self.runtime_name)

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
        return {**self.thread_choice.settings, **chosen_mode, **run_settings(self.settings), **self.load_options}

    @property
    def weight_files(self) -> list[Path]:
        return [path for path in (self.model.model_path, self.model.projector_path, self.draft_path) if path]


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
    unload_requested: bool = False
    latest_keep_alive: float | None = None
    latest_keep_alive_noted: bool = False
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
    return {**layout_for(plan.settings, with_workers=bool(plan.workers)), **split_layout(plan.card_shares), **asked}


def passed_on_arguments(plan: LaunchPlan) -> list[str]:
    return [] if plan.model.is_embedding else [str(item) for item in plan.extra_args]


def with_passed_on_layout(plan: LaunchPlan) -> LaunchPlan:
    arguments = passed_on_arguments(plan)
    layers, fit = chosen_cards.last_value(arguments, LAYERS_FLAGS), chosen_cards.last_value(arguments, FIT_FLAGS)
    asked = {}
    if layers:
        asked["gpu_layers"] = "auto" if layers in AUTO_LAYERS else int(layers) if layers.isdigit() else layers
    if fit:
        asked["fit"] = fit not in FIT_OFF
    return replace(plan, settings={**plan.settings, **asked}, load_options={**plan.load_options, **asked})


def is_laid_out_on_the_cpu(plan: LaunchPlan) -> bool:
    layout = layout_of(plan)
    layers, listed = layout.get("gpu_layers"), whole_number(plan.model.gguf.arch_value("block_count"))
    keeps_layers = isinstance(layers, int) and (layers == 0 or layers < (listed or 0))
    keeps_experts = bool(plan.model.gguf.expert_bytes) and bool(layout.get("cpu_moe") or layout.get("cpu_moe_layers"))
    keeps_tensors = any(item.endswith(ON_THE_CPU) for item in layout.get("tensor_overrides", []))
    return keeps_layers or keeps_experts or keeps_tensors or plan.run.get("kv_offload") is False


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
    return arguments + layout_arguments(layout_of(plan))


def build_arguments(config: Config, plan: LaunchPlan, port: int, key_file: Path | None = None) -> list[str]:
    model = plan.model
    run = plan.run
    arguments = [plan.runtime.runner_binary, "--model", str(model.model_path), "--host", "127.0.0.1", "--port", str(port),
                 "--no-webui", "--offline", "-c", str(plan.ctx), "-np", str(run.get("parallel", config.parallel)), "-a", model.name,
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
    return arguments + [str(item) for item in plan.extra_args]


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


def speculative_arguments(config: Config, plan: LaunchPlan, kv_cache_type: str) -> list[str]:
    settings = plan.speculative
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
    return arguments


class RunnerPool:
    def __init__(self, config: Config, store: ModelStore, launcher=subprocess.Popen, memory=None, backend: Backend | None = None,
                 prober=rpc.probe, memories=None, ram=None, processor: Processor | None = None, disks=loadmode.disk_of,
                 lock_limit=loadmode.lock_limit_bytes, drop_cache=None, cards=None):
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
        self.launcher = launcher
        self.memory = memory or partial(gpu.card_memory, self.backend.name)
        self.memories = memories or (partial(self._cards_from, memory) if memory else partial(gpu.card_memories, self.backend.name))
        self.cards = cards or partial(gpu.listed_cards, self.backend.name)
        self.ram = ram or gpu.host_memory_available_mb
        self.processor = processor or read_processor()
        self.process_memory = partial(gpu.memory_by_process, self.backend.name)
        self.process_memory_by_card = partial(gpu.memory_by_process_and_card, self.backend.name)
        self.runners: dict[str, Runner] = {}
        self.loading: dict[int, Runner] = {}
        self.state = threading.Condition()
        self.load_lock = threading.RLock()
        self.test_lock = threading.Lock()
        self.waiting: Counter[str] = Counter()
        self.crashes: Counter[str] = Counter()
        self.rested: set[str] = set()
        self.evictions = 0
        self.closing = False
        self.disks = disks
        self.lock_limit = lock_limit
        self.drop_cache = drop_cache or (loadmode.drop_from_cache if hasattr(os, "posix_fadvise") else None)
        self.state_dir = Path(config.state_dir)
        self.records = LoadRecords(self.state_dir / LOAD_TIMES_FILE)
        self.prompts = PromptKeeper(self, self.state_dir / SLOTS_FOLDER, safe_file_name)
        self._remove_stale_key_files()
        self._reaper = threading.Thread(target=self._reap_forever, name="keep-alive-reaper", daemon=True)
        self._watcher = threading.Thread(target=self._watch_workers_forever, name="rpc-worker-watch", daemon=True)

    def start_reaper(self) -> None:
        self._reaper.start()
        if self.config.prompt_disk_mb:
            self.prompts.start()
        if self.health.workers:
            self._watcher.start()

    def plan(self, model: Model, ctx: int | None, cpu_only: bool = False, load_options: dict | None = None) -> LaunchPlan:
        cpu_only = cpu_only or self.backend.runs_everything_on_the_cpu
        settings = self.config.settings_for(model.name, self.resolve_name)
        resolve = self.resolve_name
        speculative = SpeculativeSettings() if model.is_embedding or cpu_only else self.config.speculative_for(model.name, resolve)
        chosen = self._choose_context(model, ctx, settings, speculative, cpu_only, dict(load_options or {}))
        ctx = chosen.ctx
        load_options = dict(load_options or {})
        if card_shares(settings):
            load_options.pop("main_gpu", None)
        if load_options.get("batch", 0) > ctx:
            load_options["batch"] = ctx
        runtime_name = settings.get(RUNTIME_CHOICE, DEFAULT_RUNTIME_NAME)
        plan = LaunchPlan(model=model, ctx=ctx, speculative=speculative, runtime=self._configured_runtime(runtime_name),
                          runtime_name=runtime_name, cpu_only=cpu_only, settings=settings, load_options=load_options,
                          slot_dir=self.state_dir / SLOTS_FOLDER / safe_file_name(model.name),
                          extra_args=self.config.extra_args_for(model.name, resolve), capped_from=chosen.capped_from,
                          ctx_origin=chosen.origin, ctx_free_mb=chosen.free_mb, ctx_placement=chosen.placement,
                          ctx_note=chosen.note, ctx_held=chosen.held)
        if speculative.draft:
            plan.draft_path = self.store.get(resolve(speculative.draft)).model_path
        donor = self.store.template_donor(model)
        plan.template_file = self._launch_template(model, donor)
        leakers = {resolve(name) for name in self.leaker_names}
        plan.may_leak_thinking = may_leak_thinking(model, donor or model, leakers)
        plan.named_thinking_leaker = model.name in leakers
        return plan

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
        held = self._held_auto_runner(model.name, cpu_only)
        if held:
            return held, ""
        with self._wanted_lock(model.name):
            held = self._held_auto_runner(model.name, cpu_only)
            if held:
                return held, ""
            return self._measured_context(model, settings, speculative, cpu_only)

    @contextmanager
    def _wanted_lock(self, name: str):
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

    def _held_auto_runner(self, name: str, cpu_only: bool) -> AutoContext | None:
        with self.state:
            held = self.runners.get(name)
            if held and held.alive and held.plan.ctx_origin in SIZED_BY_THE_ENGINE and held.plan.cpu_only == cpu_only:
                return AutoContext(held.plan.ctx, True, held.plan.ctx_placement, held.plan.ctx_free_mb or 0, held.plan.ctx_note,
                                   held.plan.ctx_origin, held=True)
        return None

    def _measured_context(self, model: Model, settings: dict, speculative: SpeculativeSettings,
                          cpu_only: bool) -> tuple[AutoContext | None, str]:
        run = run_settings(settings)
        cache_type = run.get("kv_cache_type", self.config.kv_cache_type)
        parallel, ubatch = run.get("parallel", self.config.parallel), run.get("ubatch", self.config.ubatch)
        models = [model] + ([self.store.get(self.resolve_name(speculative.draft))] if speculative.draft else [])
        shapes = tuple(kv_shape(found.gguf, parallel, ubatch) for found in models)
        if any(shape.is_unknown for shape in shapes):
            return None, SHAPE_NOTE
        try:
            weights_mb, off_device_mb = self._weights_mb(model, speculative)
            reading = self._memory_reading(model.name, settings, cpu_only)
        except (OSError, ValueError, ModelNotFound) as error:
            log.warning("could not read memory to size the context of %s (%s); using default_ctx", model.name, error)
            return None, UNREADABLE_NOTE
        if reading is None:
            return None, UNREADABLE_NOTE
        limit = model.context_length or UNKNOWN_LIMIT_FOR_DEFAULT
        inputs = SizingInputs(shapes=shapes, cache_type=cache_type, weights_mb=weights_mb, off_device_mb=off_device_mb,
                              expert_mb=int(model.gguf.expert_bytes / gpu.MIB), reading=reading, cpu_only=cpu_only,
                              model_limit=model.context_length, overhead_mb=self.config.load_overhead_mb, ubatch=ubatch,
                              heads=largest_count(model.gguf.arch_value("attention.head_count")),
                              flash_attention=self._flash_attention_applies(run, cache_type, model.name),
                              good_enough=min(self.config.default_ctx, limit),
                              fixed_mb=VISION_BUFFER_MB if model.projector_path else 0)
        return self._best_context(model, settings, cpu_only, inputs)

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
        off_device = model.gguf.per_layer_embedding_bytes
        size = model.model_path.stat().st_size - off_device
        if model.projector_path:
            size += model.projector_path.stat().st_size
        if speculative.draft:
            size += self.store.get(self.resolve_name(speculative.draft)).model_path.stat().st_size
        return int(size / gpu.MIB), int(off_device / gpu.MIB)

    def _memory_reading(self, name: str, settings: dict, cpu_only: bool, credit_idle: bool = False) -> MemoryReading | None:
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
        leaving = [runner for runner in alive if runner is own or (credit_idle and runner.in_flight == 0)]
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
        others = sum(runner.estimate_mb for runner in staying)
        return MemoryReading(gpu_free_mb=tuple(sorted(free, reverse=True)), ram_free_mb=ram,
                             gpu_cap_mb=max(0, self.config.vram_budget_mb - others))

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
        return self.config.named_runtime(name, list(self.config.library_path))

    def _installed_runtime(self, plan: LaunchPlan) -> Runtime:
        configured = Path(plan.runtime.runner_binary)
        binary = configured if configured.is_file() else binary_in(configured, SERVER) if configured.is_dir() else None
        problem = self._runtime_server_problem(binary)
        if problem:
            log.error("%s runs on runtime %s, but %s; looked at %s", plan.model.name, plan.runtime_name, problem, configured)
            raise LoadError(f"{plan.model.name} runs on runtime {plan.runtime_name}, but {problem}; install that runtime or "
                            f"change named_runtimes.{plan.runtime_name} (the engine log names the path it looked at)")
        return replace(plan.runtime, runner_binary=str(binary))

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
            raise LoadError(f"{plan.model.name} is set to run on chosen cards ({GPU_CHOICE} in model_settings), but {problem}")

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
        return kv_cache_mb(model, plan.ctx, plan.run.get("kv_cache_type", self.config.kv_cache_type),
                           plan.run.get("parallel", self.config.parallel), plan.run.get("ubatch", self.config.ubatch))

    def _least_on_card_mb(self, plan: LaunchPlan, needed_mb: int) -> int:
        if not runtime_fits_layers(with_passed_on_layout(plan)):
            return needed_mb
        weights = plan.model.model_path.stat().st_size - plan.model.gguf.per_layer_embedding_bytes
        movable_mb = int(weights / gpu.MIB) + self._cache_mb(plan, plan.model)
        return min(needed_mb, needed_mb - movable_mb + self.config.fit_target_mb)

    def full_estimate_mb(self, plan: LaunchPlan) -> int:
        files = plan.model.model_path.stat().st_size - plan.model.gguf.per_layer_embedding_bytes
        if plan.model.projector_path:
            files += plan.model.projector_path.stat().st_size
        if plan.draft_path:
            files += plan.draft_path.stat().st_size
        kv = self._cache_mb(plan, plan.model)
        if plan.draft_path:
            kv += self._cache_mb(plan, self.store.get(self.resolve_name(plan.speculative.draft)))
        return int(files / gpu.MIB) + kv + self.config.load_overhead_mb

    def estimate_mb(self, plan: LaunchPlan) -> int:
        if plan.cpu_only:
            return 0
        full = self.full_estimate_mb(plan)
        if not plan.workers:
            return full
        on_workers = sum(worker.memory_mb for worker in plan.workers)
        return max(self.config.load_overhead_mb, min(full - on_workers, self.config.vram_budget_mb))

    def acquire(self, model: Model, ctx: int | None, cpu_only: bool = False,
                load_options: dict | None = None) -> tuple[Runner, float]:
        while True:
            plan = self.plan(model, ctx, cpu_only, load_options)
            runner = self._reuse(plan)
            if runner:
                return runner, 0.0
            with self._wanted_lock(model.name):
                runner = self._reuse(plan)
                if runner:
                    return runner, 0.0
                if plan.ctx_held and not self._is_loaded(model.name):
                    continue
                self._check_chosen_cards(plan, cpu_only)
                if plan.uses_named_runtime:
                    plan.runtime = self._installed_runtime(plan)
                self._wait_for_chosen_cards(plan, self.estimate_mb(plan))
                self._retire(model.name)
                runner = self._load_and_record(plan, self._load)
                with self.state:
                    runner.in_flight = 1
                    self.runners[model.name] = runner
                    self.rested.discard(model.name)
                return runner, runner.load_seconds

    def _load_and_record(self, plan: LaunchPlan, load) -> Runner:
        started, evictions = time.monotonic(), self.evictions
        runner = load(plan)
        swap_seconds = time.monotonic() - started if self.evictions > evictions else None
        self._record_load(runner, swap_seconds)
        return runner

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

    def warm_load(self, model: Model) -> str:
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
            if plan.uses_named_runtime:
                plan.runtime = self._installed_runtime(plan)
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
        estimate = self.estimate_mb(plan)
        if estimate == 0:
            ram = self.ram()
            return ram is None or self.full_estimate_mb(plan) <= ram
        with self.state:
            loaded_mb = sum(runner.estimate_mb for runner in self.runners.values())
        room = self._room_mb(plan.card_shares)
        return loaded_mb + estimate <= self.config.vram_budget_mb and (room is None or room >= estimate)

    def time_load_modes(self, model: Model) -> dict:
        if not self.test_lock.acquire(blocking=False):
            raise LoadTestRefused("a load test is already running")
        try:
            if not self.load_lock.acquire(timeout=STOP_GRACE_SECONDS):
                raise LoadTestRefused("a model is loading; start the load test when it is done")
            try:
                return self._time_load_modes(model)
            finally:
                self.load_lock.release()
        finally:
            self.test_lock.release()

    def _time_load_modes(self, model: Model) -> dict:
        plan = self.plan(model, None)
        self._check_chosen_cards(plan)
        if plan.uses_named_runtime:
            plan.runtime = self._installed_runtime(plan)
        uses_workers = bool(self.health.workers) and plan.rpc_mode != RPC_NEVER and (
            plan.rpc_mode == RPC_ALWAYS or self.full_estimate_mb(plan) > self.config.vram_budget_mb)
        obstacle = loadmode.hand_set_or_unknown(plan.run, plan.extra_args, plan.runtime.runner_binary, uses_workers)
        if obstacle:
            raise LoadTestRefused(f"there is nothing to time for {model.name}: {obstacle}")
        if self.drop_cache is None:
            raise LoadTestRefused("this system cannot drop a file from its cache, so load times would not compare")
        facts = self._load_facts(plan)
        if facts is None:
            raise LoadTestRefused(f"there is nothing to time for {model.name}: {loadmode.UNKNOWN_DISK}")
        estimate = self.estimate_mb(plan)
        self._idle_models_can_make_room(plan, estimate)
        self._unload_everything_idle()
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

    def _unload_everything_idle(self) -> None:
        with self.state:
            if any(runner.in_flight for runner in self.runners.values()):
                raise LoadTestRefused("a model is answering a request; start the load test when it is done")
            idle = list(self.runners.values())
            for runner in idle:
                runner.stopping = True
            self.runners.clear()
        for runner in idle:
            log.info("unloading %s for a load test", runner.name)
            self._stop(runner)

    def _time_one_load(self, plan: LaunchPlan, estimate: int) -> float:
        for path in plan.weight_files:
            self.drop_cache(path)
        log_path = self._log_path(plan.model.name)
        offset = size_of(log_path)
        started = time.monotonic()
        runner = self._launch(replace(plan, purpose=TEST), estimate)
        with self.state:
            self.loading[id(runner)] = runner
        try:
            self._check_abandoned(runner)
            ask_for_a_first_answer(runner)
            self._check_abandoned(runner)
            seconds = time.monotonic() - started
        finally:
            self._stop(runner)
            with self.state:
                self.loading.pop(id(runner), None)
            if runner.log_thread:
                runner.log_thread.join(timeout=LOG_DRAIN_SECONDS)
        if plan.load_choice.mode == loadmode.LOCKED and loadmode.LOCK_FAILED in text_from(log_path, offset):
            raise LoadError("the runtime could not lock the model in memory")
        return round(seconds, 3)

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
        estimate = self.estimate_mb(plan)
        if not purpose:
            self._make_room(estimate, plan)
        plan = replace(plan, thread_choice=self._thread_choice(plan))
        return self._launch(replace(plan, load_choice=self._load_choice(plan), purpose=purpose), estimate)

    def _thread_choice(self, plan: LaunchPlan) -> ThreadChoice:
        passed_on = [] if plan.model.is_embedding else plan.extra_args
        return threads_for_load(self.processor, plan.run, passed_on, plan.runtime.runner_binary,
                                lambda: self._runs_on_the_processor(plan))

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
            return False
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
                runner.rests = True
                self.rested.discard(plan.model.name)
                return runner
        return None

    def note_keep_alive(self, runner: Runner, keep_alive: float | None) -> None:
        with self.state:
            runner.latest_keep_alive = keep_alive
            runner.latest_keep_alive_noted = True

    def _settle_expiry(self, runner: Runner, keep_alive: float | None) -> bool:
        if runner.latest_keep_alive_noted:
            keep_alive = runner.latest_keep_alive
            runner.latest_keep_alive_noted = False
        if keep_alive is FOREVER:
            runner.expires_at = runner.expires_wall = None
        else:
            runner.expires_at = runner.last_used + keep_alive
            runner.expires_wall = time.time() + keep_alive
        return keep_alive == 0 or runner.unload_requested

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
        return True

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

    def _retire(self, name: str) -> None:
        with self.state:
            runner = self.runners.get(name)
            if not runner:
                return
            deadline = time.monotonic() + WAIT_FOR_IDLE_SECONDS
            while runner.in_flight and runner.alive and time.monotonic() < deadline:
                self.state.wait(timeout=1)
            if runner.in_flight and runner.alive:
                raise LoadError(f"{name} is still answering another request with different settings; try again when it is done")
            if runner.process.poll() is not None:
                self.crashes[name] += 1
            runner.stopping = True
            if self.runners.get(name) is runner:
                del self.runners[name]
        self._stop(runner)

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
            raise LoadError(f"no room for {plan.model.name} on its chosen cards: it needs ~{needed_mb} MiB, at least {least_mb} MiB "
                            f"of it on them, and even with every loaded model unloaded there is room for only {most_room} MiB "
                            "(other programs may use the rest)")
        unloaded_first = [runner for runner in self.runners.values()
                          if (runner.process.pid in readings.by_process or self._is_counted_in_full(runner, readings))
                          and any(self._mb_on_card(runner, share.id, readings) for share in plan.card_shares)]
        return max(least_mb, self._room_without(unloaded_first, plan.card_shares, readings)) if unloaded_first else least_mb

    @staticmethod
    def _is_held_to_its_cards(plan: LaunchPlan, needed_mb: int) -> bool:
        return bool(plan.card_shares) and needed_mb > 0 and not keeps_part_in_ram(with_passed_on_layout(plan))

    def _idle_models_can_make_room(self, plan: LaunchPlan, needed_mb: int) -> bool:
        if not self._is_held_to_its_cards(plan, needed_mb):
            return True
        readings = self._read_cards()
        aim_mb = self._room_to_make(plan, needed_mb, readings)
        everything = list(self.runners.values())
        busy_mb = sum(runner.estimate_mb for runner in everything if self._is_busy_beside(plan, runner))
        leaving = [runner for runner in everything if not self._is_busy_beside(plan, runner)]
        room = self._room_without(leaving, plan.card_shares, readings)
        within_budget = busy_mb == 0 or busy_mb + aim_mb <= self.config.vram_budget_mb
        return within_budget and (room is None or room >= aim_mb)

    @staticmethod
    def _is_busy_beside(plan: LaunchPlan, runner: Runner) -> bool:
        return runner.in_flight > 0 and runner.name != plan.model.name

    def _wait_for_chosen_cards(self, plan: LaunchPlan, needed_mb: int) -> None:
        deadline = time.monotonic() + WAIT_FOR_IDLE_SECONDS
        with self.state:
            while not self._idle_models_can_make_room(plan, needed_mb):
                if time.monotonic() > deadline:
                    raise LoadError(f"no room on the GPU for {plan.model.name}: the models in its way are busy")
                self.state.wait(timeout=1)

    def _cards_needed_by(self, shares: tuple[CardShare, ...]) -> set[str]:
        if shares:
            return {share.id for share in shares}
        if not any(runner.plan.card_shares for runner in self.runners.values()):
            return set()
        card = gpu.measured_card(self.cards(), self.backend.name)
        return {card.id} if card and card.id else set()

    def _holders_on(self, wanted: set[str], holders: list[Runner]) -> list[Runner]:
        if not wanted:
            return holders
        readings = self._read_cards()
        return [runner for runner in holders if any(self._mb_on_card(runner, card_id, readings) for card_id in wanted)]

    def _make_room(self, needed_mb: int, plan: LaunchPlan) -> None:
        if needed_mb == 0:
            return
        for_name = plan.model.name
        deadline = time.monotonic() + WAIT_FOR_IDLE_SECONDS
        while True:
            with self.state:
                self._wait_for_chosen_cards(plan, needed_mb)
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
                idle = sorted((runner for runner in in_the_way if runner.in_flight == 0), key=lambda runner: runner.last_used)
                if not in_the_way:
                    if not fits_card:
                        log.warning("%s needs ~%d MiB but only %d MiB is free on the card (used by other programs); "
                                    "the model runner will fit what it can", for_name, needed_mb, room)
                    return
                if not idle:
                    if time.monotonic() > deadline:
                        raise LoadError(f"no room on the GPU for {for_name}: every loaded model is busy")
                    self.state.wait(timeout=1)
                    continue
                victim = idle[0]
                victim.stopping = True
                del self.runners[victim.name]
                self.evictions += 1
            log.info("unloading %s to make room for %s", victim.name, for_name)
            self._stop(victim)

    def _log_path(self, name: str) -> Path:
        return self.state_dir / "logs" / f"{safe_file_name(name)}.log"

    def _cards_to_split_over(self, plan: LaunchPlan) -> list[gpu.Card]:
        is_beside_chosen_cards = any(card_shares(settings) for settings in self.config.model_settings.values())
        return self.cards() if is_beside_chosen_cards and not plan.card_shares and not plan.cpu_only else []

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
        environment = {**os.environ, "LD_LIBRARY_PATH": ":".join(library_folders(plan))}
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
        key_file = self._write_key_file(plan.model.name, api_key)
        arguments = build_arguments(self.config, plan, port, key_file)
        log.info("loading %s (ctx %d, ~%d MiB here%s): %s", plan.model.name, plan.ctx, estimate, on_workers, " ".join(arguments[1:]))
        runner = None
        try:
            cards_at_launch = self._cards_to_split_over(plan)
            process = self.launcher(arguments, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=environment,
                                    start_new_session=True)
            runner = Runner(plan=plan, port=port, process=process, estimate_mb=estimate, process_memory=self.process_memory,
                            api_key=api_key, key_file=key_file, cards_at_launch=cards_at_launch)
            with self.state:
                self.loading[id(runner)] = runner
            try:
                runner.log_thread = start_scrubbed_log(process, log_path)
                self._wait_until_ready(runner, log_path)
                self._finish_loading(runner, started, log_path, log_offset)
                runner.prompt_launch = self._prompt_launch(plan)
                slot_is_clean = not restores_prompt or self.prompts.restore(runner, partial(self._check_abandoned, runner))
            except LoadError:
                self._stop(runner)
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
        log.warning("%s could not be locked in memory, so locking it is no longer remembered", plan.model.name)
        facts = self._load_facts(plan)
        if facts:
            self.records.forget_mode(facts.key, loadmode.LOCKED)

    def _check_abandoned(self, runner: Runner) -> None:
        if self.closing:
            raise LoadAborted("the engine is stopping")
        if runner.abandoned:
            raise LoadAborted(f"{runner.name} was unloaded while it was loading")
        purpose = runner.plan.purpose
        if not purpose:
            return
        with self.state:
            wanted = any(count and (purpose == TEST or name != runner.name) for name, count in self.waiting.items())
        if wanted:
            raise LoadAborted(f"a request needed the engine while {runner.name} was loading")

    def _remove_stale_key_files(self) -> None:
        folder = self.state_dir / KEYS_FOLDER
        if not folder.is_dir():
            return
        for path in folder.iterdir():
            if path.is_file():
                path.unlink(missing_ok=True)

    def _write_key_file(self, name: str, api_key: str) -> Path:
        folder = self.state_dir / KEYS_FOLDER
        folder.mkdir(parents=True, exist_ok=True)
        folder.chmod(PRIVATE_FOLDER_MODE)
        path = folder / f"{safe_file_name(name)}.{secrets.token_hex(4)}.key"
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, PRIVATE_FILE_MODE)
        with os.fdopen(descriptor, "w") as output:
            output.write(api_key + "\n")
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
            request = urllib.request.Request(f"{runner.base_url}/health", headers=runner.headers)
            with urllib.request.urlopen(request, timeout=HEALTH_TIMEOUT_SECONDS) as response:
                return response.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def _wait_until_ready(self, runner: Runner, log_path: Path) -> None:
        deadline = time.monotonic() + self.config.load_timeout_seconds
        next_worker_check = time.monotonic() + WORKER_RECHECK_SECONDS
        while time.monotonic() < deadline:
            self._check_abandoned(runner)
            if runner.process.poll() is not None:
                if runner.log_thread:
                    runner.log_thread.join(timeout=LOG_DRAIN_SECONDS)
                log.error("the model runner for %s exited with %s while loading; its last lines: %s", runner.name,
                          runner.process.returncode, scrub(last_lines(log_path)))
                if runner.plan.workers:
                    self._blame_unconfirmed_workers(runner)
                raise LoadError(f"the model runner for {runner.name} exited with {runner.process.returncode} while loading; "
                                "the engine log has the details")
            if runner.plan.workers and time.monotonic() >= next_worker_check:
                self._check_workers_while_loading(runner)
                next_worker_check = time.monotonic() + WORKER_RECHECK_SECONDS
            if self.answers(runner):
                return
            time.sleep(HEALTH_POLL_SECONDS)
        raise LoadError(f"{runner.name} did not finish loading within {self.config.load_timeout_seconds}s")

    @staticmethod
    def _stop(runner: Runner) -> None:
        if runner.process.poll() is not None:
            return
        runner.process.terminate()
        try:
            runner.process.wait(timeout=STOP_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            runner.process.kill()
            runner.process.wait()
        log.info("unloaded %s", runner.name)

    def reap_once(self) -> None:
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
                       if expire and runner.in_flight == 0 and runner.expires_at is not None and runner.expires_at <= now]
            dead = [runner for runner in self.runners.values() if runner.process.poll() is not None]
            for runner in expired + dead:
                runner.stopping = True
                if self.runners.get(runner.name) is runner:
                    del self.runners[runner.name]
            self.rested.update(runner.name for runner in expired if runner.rests and runner not in dead)
            self.crashes.update(runner.name for runner in dead)
        for runner in dead:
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

    def shutdown(self) -> None:
        with self.state:
            self.closing = True
            runners = list(self.runners.values()) + list(self.loading.values())
            self.runners.clear()
            self.loading.clear()
        for runner in runners:
            runner.stopping = True
            self._stop(runner)
            if runner.key_file:
                runner.key_file.unlink(missing_ok=True)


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
    request = urllib.request.Request(f"{runner.base_url}{path}", data=json.dumps(body).encode(), headers=runner.headers,
                                     method="POST")
    with urllib.request.urlopen(request, timeout=FIRST_ANSWER_TIMEOUT_SECONDS) as response:
        response.read()


def safe_file_name(name: str) -> str:
    return name.replace("/", "_").replace(":", "_")


def last_lines(path: Path, count: int = 8) -> str:
    try:
        return " | ".join(path.read_text(errors="replace").strip().splitlines()[-count:])
    except OSError:
        return "(no log)"
