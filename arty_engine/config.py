import json
import os
import re
from dataclasses import dataclass, field, fields
from pathlib import Path

from . import system
from .aliases import alias_targets
from .callers import named_networks
from .guestdoor import check_guests
from .keys import ApiKey, parse_api_keys
from .model_settings import AUTO_PARALLEL, LOADS_WITH, RPC_ALWAYS, RUNTIME_CHOICE, check_model_settings, whole
from .remote import check_remote_models, is_remote_name
from .rpc import RpcWorker, parse_workers
from .store import parse_name

CONFIG_ENV = "ARTY_ENGINE_CONFIG"
AUTO_BACKEND = "auto"
METAL_BACKEND, CPU_BACKEND = "metal", "cpu"
CARD_BACKENDS = ("cuda", "rocm", "vulkan")
RUNTIME_BACKENDS = (*CARD_BACKENDS, METAL_BACKEND, CPU_BACKEND)
NEEDS_APPLE_SILICON = "metal runs only on a Mac with Apple Silicon"
NOT_ON_A_MAC = "on a Mac models run on Apple Silicon with metal, or on the processor"
RUNTIME_SETTINGS = ("runner_binary", "library_path")
DEFAULT_RUNTIME_NAME = "default"
RELEASE_FOLDER_DEPTH = 2
TEXT_SETTINGS = ("listen", "store", "runner_binary", "state_dir")
FOLDER_LIST_SETTINGS = ("model_roots", "library_path")
HIGHEST_PORT = 65535
EXTRA_RUNTIME_ID = re.compile(r"extra-\d+")


@dataclass
class SpeculativeSettings:
    draft: str = ""
    spec_type: str = ""
    draft_max: int = 16
    draft_min: int = 0
    draft_p_min: float = 0.75
    ngram_min: int = 0
    ngram_max: int = 0

    @property
    def enabled(self) -> bool:
        return bool(self.draft or self.spec_type)


@dataclass(frozen=True)
class Runtime:
    runner_binary: str
    library_path: list


DEFAULT_LISTEN = "127.0.0.1:11438"


class ImpliedContext(int):
    pass


class ImpliedCount(int):
    pass


class ImpliedText(str):
    pass


IMPLIED = (ImpliedContext, ImpliedCount, ImpliedText)


@dataclass
class Config:
    listen: str = DEFAULT_LISTEN
    store: str = "/srv/ai/arty-engine/models"
    model_roots: list = field(default_factory=list)
    runner_binary: str = "/srv/ai/arty-engine/runtime/server"
    library_path: list = field(default_factory=lambda: ["/srv/ai/arty-engine/cuda-12.8/lib"])
    state_dir: str = "/srv/ai/arty-engine/state"
    vram_budget_mb: int = 11500
    load_overhead_mb: int = 700
    default_ctx: int = ImpliedContext(12288)
    auto_ctx: bool | None = None
    kv_cache_type: str = ImpliedText("q8_0")
    flash_attn: str = "auto"
    batch: int = ImpliedCount(1024)
    ubatch: int = ImpliedCount(512)
    parallel: int | str = 1
    queue_limit: int = 256
    background_wait_seconds: int = 600
    stop_background_for_urgent: bool = False
    carry_on_wait_seconds: int = 3600
    guests: dict = field(default_factory=dict)
    voice_callers: list = field(default_factory=list)
    owner_key_file: str = ""
    cache_ram_mb: int = 1024
    fit_target_mb: int = 256
    compact_tool_json: bool = True
    default_keep_alive: str = "5m"
    load_timeout_seconds: int = 600
    trainer_url: str = ""
    pull_rate_bytes: int = 4_000_000
    pull_keep_free_mb: int = 2048
    speculative: dict = field(default_factory=dict)
    internal_models: list = field(default_factory=list)
    thinking_leakers: list = field(default_factory=list)
    extra_args: dict = field(default_factory=dict)
    allowed_hosts: list = field(default_factory=list)
    allowed_origins: list = field(default_factory=list)
    gpu_backend: str = AUTO_BACKEND
    runtimes: dict = field(default_factory=dict)
    remote_models: dict = field(default_factory=dict)
    rpc_workers: list = field(default_factory=list)
    model_settings: dict = field(default_factory=dict)
    runtime_url: str = ""
    named_runtimes: dict = field(default_factory=dict)
    model_aliases: dict = field(default_factory=dict)
    short_names_file: str = ""
    bench_report: str = ""
    restricted_words: list = field(default_factory=list)
    main_model: str = ""
    prompt_disk_mb: int = 2048
    capability_records: bool = False
    vulkan_for_old_cards: bool = False
    drain_seconds: int = 0
    api_keys: dict = field(default_factory=dict)
    extra_runtimes: bool = False
    extra_runtime_paths: dict = field(default_factory=dict)

    def __post_init__(self):
        check_texts(self)
        check_gpu_settings(self.gpu_backend, self.runtimes)
        check_main_model(self.main_model)
        whole(0)(self.prompt_disk_mb, "prompt_disk_mb")
        if not isinstance(self.capability_records, bool):
            raise ValueError("capability_records must be true or false")
        check_queue_settings(self)
        check_door(self)
        whole(0)(self.drain_seconds, "drain_seconds")
        parse_api_keys(self.api_keys)
        check_named_runtimes(self.named_runtimes, self.runtime_folder, self.default_server)
        check_remote_models(self.remote_models)
        alias_targets(self.model_aliases)
        if not isinstance(self.short_names_file, str):
            raise ValueError("short_names_file must be the path of a short names list, or empty for none")
        if not isinstance(self.bench_report, str):
            raise ValueError("bench_report must be the path of a bench result file, or empty for none")
        if not isinstance(self.restricted_words, list) or not all(is_single_word(word) for word in self.restricted_words):
            raise ValueError("restricted_words must be a list of single words (letters, digits and -), most specific first")
        workers = parse_workers(self.rpc_workers)
        check_model_settings(self.model_settings, {name for worker in workers for name in (worker.label, worker.address)})
        check_runtime_choices(self.model_settings, self.named_runtimes)
        if not isinstance(self.runtime_url, str) or (self.runtime_url and not self.runtime_url.startswith(("https://", "http://"))):
            raise ValueError("runtime_url must be empty or an http(s) address of a runtime zip")
        if self.auto_ctx is not None and not isinstance(self.auto_ctx, bool):
            raise ValueError("auto_ctx must be true or false")
        if not isinstance(self.vulkan_for_old_cards, bool):
            raise ValueError("vulkan_for_old_cards must be true or false")
        if not isinstance(self.extra_runtimes, bool):
            raise ValueError("extra_runtimes must be true or false")
        check_extra_runtime_paths(self.extra_runtime_paths)
        if not isinstance(self.thinking_leakers, list) or not all(isinstance(name, str) for name in self.thinking_leakers):
            raise ValueError("thinking_leakers must be a list of model names")

    @property
    def auto_sizing(self) -> bool:
        if self.auto_ctx is None:
            return not self.default_ctx_given
        return self.auto_ctx

    @property
    def default_ctx_given(self) -> bool:
        return self.is_given("default_ctx")

    def is_given(self, setting: str) -> bool:
        return not isinstance(getattr(self, setting), IMPLIED)

    @property
    def runtime_folder(self) -> Path:
        return Path(os.path.realpath(Path(self.runner_binary).parent))

    @property
    def default_server(self) -> Path:
        return Path(os.path.realpath(self.runner_binary))

    @property
    def roots(self) -> list[Path]:
        return [Path(self.store)] + [Path(root) for root in self.model_roots]

    @property
    def workers(self) -> list[RpcWorker]:
        return parse_workers(self.rpc_workers)

    @property
    def keys(self) -> list[ApiKey]:
        return parse_api_keys(self.api_keys)

    def settings_for(self, model_name: str, resolve=None) -> dict:
        return dict(configured_for(self.model_settings, model_name, resolve) or {})

    def extra_args_for(self, model_name: str, resolve=None) -> list:
        return list(configured_for(self.extra_args, model_name, resolve) or [])

    def named_models(self) -> set[str]:
        named = [*self.model_settings, *self.speculative, *self.extra_args, *self.internal_models, *self.thinking_leakers,
                 *self.model_aliases, *self.alias_targets().values(), self.main_model]
        named += [settings.get("draft", "") for settings in self.speculative.values() if isinstance(settings, dict)]
        named += [listed for settings in self.model_settings.values() for listed in settings.get(LOADS_WITH, [])]
        named += [listed for key in self.keys for listed in key.models]
        named += self.guests.get("models", [])
        return {display for display in (display_or_empty(name) for name in named) if display}

    def alias_targets(self) -> dict[str, str]:
        return alias_targets(self.model_aliases)

    def speculative_for(self, model_name: str, resolve=None) -> SpeculativeSettings:
        settings = configured_for(self.speculative, model_name, resolve)
        if not settings:
            return SpeculativeSettings()
        known = {item.name for item in fields(SpeculativeSettings)}
        return SpeculativeSettings(**{key: value for key, value in settings.items() if key in known})

    def runtime_for(self, backend: str) -> Runtime:
        listed = self.runtimes.get(backend)
        if not listed:
            return Runtime(runner_binary=self.runner_binary, library_path=list(self.library_path))
        return Runtime(runner_binary=listed["runner_binary"], library_path=list(listed.get("library_path", [])))

    def named_runtime(self, name: str, backend_libraries: list) -> Runtime:
        listed = self.named_runtimes[name]
        return Runtime(runner_binary=listed["runner_binary"], library_path=list(listed.get("library_path", backend_libraries)))


def display_or_empty(name) -> str:
    try:
        return parse_name(name).display if isinstance(name, str) and name else ""
    except (ValueError, LookupError):
        return ""


def configured_for(mapping: dict, model_name: str, resolve=None):
    wanted = display_or_empty(model_name)
    exact = next((key for key in mapping if display_or_empty(key) == wanted), None)
    if exact is None and resolve is not None:
        exact = next((key for key in mapping if resolve(key) == wanted), None)
    return mapping.get(exact) if exact is not None else None


SINGLE_WORD = re.compile(r"[a-z0-9][a-z0-9-]*", re.I)


def is_single_word(word) -> bool:
    return isinstance(word, str) and bool(SINGLE_WORD.fullmatch(word))


def is_whole_number(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_text(value) -> bool:
    return isinstance(value, (str, os.PathLike))


def check_texts(config) -> None:
    for setting in TEXT_SETTINGS:
        if not is_text(getattr(config, setting)):
            raise ValueError(f"{setting} must be text, such as \"{getattr(Config, setting)}\"")
    for setting in FOLDER_LIST_SETTINGS:
        folders = getattr(config, setting)
        if not isinstance(folders, (list, tuple)) or not all(map(is_text, folders)):
            raise ValueError(f"{setting} must be a list of folders")


def listen_address(listen: str) -> tuple[str, int]:
    host, separator, port = listen.rpartition(":")
    if not separator or not port.isdecimal() or int(port) > HIGHEST_PORT:
        raise ValueError(f"listen is {listen!r}, but it must be an address and a port from 0 to {HIGHEST_PORT}, such as {DEFAULT_LISTEN}")
    return host, int(port)


def check_queue_settings(config) -> None:
    if config.parallel != AUTO_PARALLEL and not is_whole_number(config.parallel):
        raise ValueError(f"parallel must be a whole number or {AUTO_PARALLEL}")
    if not is_whole_number(config.queue_limit) or config.queue_limit < 0:
        raise ValueError("queue_limit must be a whole number of at least 0")
    if not is_whole_number(config.background_wait_seconds) or config.background_wait_seconds < 1:
        raise ValueError("background_wait_seconds must be a whole number of at least 1")
    whole(1)(config.carry_on_wait_seconds, "carry_on_wait_seconds")
    if not isinstance(config.stop_background_for_urgent, bool):
        raise ValueError("stop_background_for_urgent must be true or false")
    named_networks(config.voice_callers)
    if not isinstance(config.owner_key_file, str):
        raise ValueError("owner_key_file must be the path of a file holding the owner's key, or empty for none")


def check_door(config) -> None:
    check_guests(config.guests)
    if not config.guests:
        return
    try:
        address = listen_address(config.guests["listen"])
    except ValueError as error:
        raise ValueError(f"guests: {error}") from error
    if address[1] and address == listen_address(config.listen):
        raise ValueError("guests.listen must differ from listen: the guests' door needs a port of its own")


def check_main_model(name) -> None:
    if not isinstance(name, str) or (name and (is_remote_name(name) or not display_or_empty(name))):
        raise ValueError("main_model must be the name of an installed model, or empty for none")


def gpu_backends_on(own: system.System) -> tuple:
    if own.is_mac:
        return (AUTO_BACKEND, *([METAL_BACKEND] if own.is_apple_silicon else []), CPU_BACKEND)
    return (AUTO_BACKEND, *CARD_BACKENDS, CPU_BACKEND)


def check_gpu_settings(backend, runtimes) -> None:
    usable = gpu_backends_on(system.current())
    if backend not in usable:
        reason = {METAL_BACKEND: f"; {NEEDS_APPLE_SILICON}", **dict.fromkeys(CARD_BACKENDS, f"; {NOT_ON_A_MAC}")}
        why = reason.get(backend, "") if isinstance(backend, str) else ""
        raise ValueError(f"gpu_backend must be one of {', '.join(usable)}, not {backend!r}{why}")
    if not isinstance(runtimes, dict):
        raise ValueError("runtimes must be an object of backend name to runtime settings")
    for name, settings in runtimes.items():
        check_runtime(name, settings)


def check_runtime(name, settings) -> None:
    if name not in RUNTIME_BACKENDS:
        raise ValueError(f"runtimes: {name!r} is not a backend ({', '.join(RUNTIME_BACKENDS)})")
    check_runtime_settings(f"runtimes.{name}", settings)


def check_runtime_settings(label: str, settings) -> None:
    if not isinstance(settings, dict):
        raise ValueError(f"{label} must be an object with runner_binary and library_path")
    unknown = sorted(set(settings) - set(RUNTIME_SETTINGS))
    if unknown:
        raise ValueError(f"{label}: unknown settings {', '.join(unknown)}")
    if not isinstance(settings.get("runner_binary"), str) or not settings["runner_binary"]:
        raise ValueError(f"{label} needs runner_binary, the path of that build's model server or its folder")
    folders = settings.get("library_path", [])
    if not isinstance(folders, list) or not all(isinstance(folder, str) for folder in folders):
        raise ValueError(f"{label}.library_path must be a list of folders")


def check_extra_runtime_paths(paths) -> None:
    if not isinstance(paths, dict) or not all(EXTRA_RUNTIME_ID.fullmatch(name) and isinstance(path, str) and Path(path).is_absolute()
                                              for name, path in paths.items()):
        raise ValueError("extra_runtime_paths must be an object of extra runtime id, such as extra-1, to the absolute path of its program")


def check_named_runtimes(runtimes, runtime_folder: Path, default_server: Path) -> None:
    if not isinstance(runtimes, dict):
        raise ValueError("named_runtimes must be an object of runtime name to runtime settings")
    for name, settings in runtimes.items():
        if not name.strip():
            raise ValueError("named_runtimes: a runtime needs a name")
        if name == DEFAULT_RUNTIME_NAME:
            raise ValueError(f"named_runtimes: {DEFAULT_RUNTIME_NAME} is the name of the runtime models use when they name "
                             "none; give this one another name")
        check_runtime_settings(f"named_runtimes.{name}", settings)
        problem = named_runtime_place_problem(Path(settings["runner_binary"]), runtime_folder, default_server)
        if problem:
            raise ValueError(broken_named_runtime(name, problem))


def depth_below(path: Path, folder: Path) -> int:
    if folder not in path.parents:
        return 0
    return len(path.relative_to(folder).parts)


def named_runtime_place_problem(path: Path, runtime_folder: Path, default_server: Path) -> str:
    if not path.is_absolute():
        return "must be an absolute path"
    real = Path(os.path.realpath(path))
    depth = depth_below(real, runtime_folder)
    if real == default_server:
        return "names the default runtime's server; it must name a release folder or a file inside one"
    if real == runtime_folder or (depth < RELEASE_FOLDER_DEPTH and real.is_file()):
        return f"must name a release folder or a file inside one, in the runtime folder {runtime_folder}"
    if depth == 0:
        return (f"must be inside the runtime folder {runtime_folder} (the folder that holds runner_binary), where runtime "
                "install puts runtimes")
    if real.is_file() and not os.access(real, os.X_OK):
        return "is not executable"
    return ""


def broken_named_runtime(name: str, problem: str) -> str:
    return (f"named_runtimes.{name}.runner_binary {problem}; the engine does not start while this entry is broken: fix its "
            f"runner_binary, or remove named_runtimes.{name} from engine.json together with every \"{RUNTIME_CHOICE}\": "
            f"\"{name}\" in model_settings")


def check_runtime_choices(model_settings: dict, runtimes: dict) -> None:
    for model, settings in model_settings.items():
        settings = settings or {}
        chosen = settings.get(RUNTIME_CHOICE)
        if chosen is None or chosen == DEFAULT_RUNTIME_NAME:
            continue
        if chosen not in runtimes:
            raise ValueError(f"model_settings.{model}.{RUNTIME_CHOICE} names {chosen}, which named_runtimes does not list "
                             f"(use {DEFAULT_RUNTIME_NAME} for the default runtime)")
        if settings.get("rpc") == RPC_ALWAYS:
            raise ValueError(f"model_settings.{model}: rpc always cannot be used with runtime {chosen}, because rpc "
                             "workers run the default runtime")


def load_config(path: str | None = None) -> Config:
    path = path or os.environ.get(CONFIG_ENV, "")
    if not path:
        return Config()
    with open(path) as handle:
        try:
            raw = json.load(handle)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: the settings must be a JSON object")
    known = {item.name for item in fields(Config)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"{path}: unknown settings {', '.join(unknown)}")
    try:
        return Config(**raw)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
