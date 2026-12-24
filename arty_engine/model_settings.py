import math
import re
import sys
from dataclasses import dataclass

from .durations import parse_keep_alive
from .store import ModelNotFound, parse_name

RPC_AUTO, RPC_ALWAYS, RPC_NEVER = "auto", "always", "never"
RPC_MODES = (RPC_AUTO, RPC_ALWAYS, RPC_NEVER)
LOAD_LOCALLY, FAIL = "local", "fail"
WHEN_WORKERS_DOWN = (LOAD_LOCALLY, FAIL)
NO_SPLIT, BY_LAYER, BY_ROW, BY_TENSOR = "none", "layer", "row", "tensor"
SPLIT_MODES = (NO_SPLIT, BY_LAYER, BY_ROW, BY_TENSOR)
INSIDE_LAYERS = (BY_ROW, BY_TENSOR)
SPLIT_MODE = "split_mode"
SWITCH_WORDS = ("on", "off", "auto")
LOAD_MODES = ("auto", "none", "mmap", "mlock", "mmap+mlock", "dio")
ROPE_SCALING = ("none", "linear", "yarn")
GPU_LAYER_WORDS = ("auto", "all")
KV_CACHE_TYPES = ("f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1")
NUMA_MODES = ("distribute", "isolate", "numactl")
WITH_WORKERS = "with_workers"
RUNTIME_CHOICE = "runtime"
IDLE_SETTING = "keep_alive"
PROMPT_ON_DISK = "prompt_on_disk"
GUESS_AHEAD = "guess_ahead"
EXPERT_CACHE_MB = "expert_cache_mb"
LOADS_WITH = "loads_with"
LIST_SEPARATOR = ","
AUTO_PARALLEL = "auto"
GPU_CHOICE, ANY_CARD = "gpu", "auto"
CARD_ID = re.compile(r"GPU-[0-9A-Za-z-]+")
SHARE_KEYS = {"id", "weight"}
SMALLEST_WEIGHT, LARGEST_WEIGHT = 0.001, 1_000_000_000
SET_BY_POSITION = ("devices", "tensor_split", SPLIT_MODE, "main_gpu")


@dataclass(frozen=True)
class CardShare:
    id: str
    weight: float = 1


def whole(lowest: int = 0):
    def check(value, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < lowest:
            raise ValueError(f"{name} must be a whole number of at least {lowest}")
        return value
    return check


def positive_number(value, name: str, most: float = sys.float_info.max) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        raise ValueError(f"{name} must be a number above 0")
    if value > most:
        raise ValueError(f"{name} must be at most {most}")
    return value


def one_of(choices: tuple):
    def check(value, name: str) -> str:
        if value not in choices:
            raise ValueError(f"{name} must be one of {', '.join(choices)}, not {value!r}")
        return value
    return check


def switch(value, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false")
    return value


def plain_texts(value, name: str) -> list[str]:
    if not isinstance(value, list) or not value or not all(isinstance(item, str) and item for item in value):
        raise ValueError(f"{name} must be a list of non-empty strings")
    if any(LIST_SEPARATOR in item or item != item.strip() for item in value):
        raise ValueError(f"{name}: an entry can't hold a comma or start or end with a space")
    return value


def split_shares(value, name: str) -> list:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a list of numbers, one share per device")
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item) or item < 0:
            raise ValueError(f"{name} must hold numbers of 0 or more")
    return value


def tensor_overrides(value, name: str) -> list[str]:
    plain_texts(value, name)
    for item in value:
        pattern, separator, place = item.partition("=")
        if not separator or not pattern or not place or "=" in place:
            raise ValueError(f"{name}: {item!r} must be <tensor name pattern>=<buffer type>, such as blk\\.1[0-9]\\.ffn_.*_exps\\.=CPU")
    return value


def runtime_name(value, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be the name of a runtime listed in named_runtimes")
    return value


def gpu_layers(value, name: str):
    if isinstance(value, str):
        return one_of(GPU_LAYER_WORDS)(value, name)
    return whole(0)(value, name)


def adapters(value, name: str) -> list[dict]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a list of {{\"path\": ..., \"scale\": ...}} objects")
    for adapter in value:
        if not isinstance(adapter, dict) or set(adapter) - {"path", "scale"}:
            raise ValueError(f"{name}: each adapter is an object with path and an optional scale")
        plain_texts([adapter.get("path")], f"{name} path")
        if "scale" in adapter and (isinstance(adapter["scale"], bool) or not isinstance(adapter["scale"], (int, float))
                                   or not math.isfinite(adapter["scale"])):
            raise ValueError(f"{name}: scale must be a number")
    return value


def card_id(value, name: str) -> str:
    if not isinstance(value, str) or not CARD_ID.fullmatch(value):
        raise ValueError(f"{name} must be a card id starting with GPU-, as /api/status lists them, not {value!r}")
    return value


def card_weight(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not SMALLEST_WEIGHT <= value <= LARGEST_WEIGHT:
        raise ValueError(f"{name} must be a number above 0, from {SMALLEST_WEIGHT} to {LARGEST_WEIGHT}")
    return value


def gpu_choice(value, name: str):
    if value == ANY_CARD:
        return value
    if isinstance(value, str):
        return card_id(value, name)
    if not isinstance(value, list) or len(value) < 2 or not all(isinstance(share, dict) and set(share) == SHARE_KEYS
                                                                for share in value):
        raise ValueError(f"{name} must be {ANY_CARD}, one card id, or a list of two or more "
                         "{\"id\": ..., \"weight\": ...} objects")
    for share in value:
        card_id(share["id"], f"{name} id")
        card_weight(share["weight"], f"{name} weight")
    if len({share["id"] for share in value}) != len(value):
        raise ValueError(f"{name} names the same card twice")
    return value


LAYOUT_CHECKS = {
    "gpu_layers": gpu_layers, "devices": plain_texts, "tensor_split": split_shares, "split_mode": one_of(SPLIT_MODES),
    "main_gpu": whole(0), "tensor_overrides": tensor_overrides, "cpu_moe": switch, "cpu_moe_layers": whole(0),
    "fit": switch,
}
def slot_count(value, name: str):
    if value == AUTO_PARALLEL:
        return value
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be {AUTO_PARALLEL} or a whole number of at least 1")
    return value


def sizing_slots(asked) -> int:
    return 1 if asked == AUTO_PARALLEL else asked


RUN_CHECKS = {
    "parallel": slot_count, "kv_cache_type": one_of(KV_CACHE_TYPES), "flash_attn": one_of(SWITCH_WORDS),
    "batch": whole(1), "ubatch": whole(1), "threads": whole(1), "prompt_threads": whole(1), "cache_reuse": whole(0),
    "load_mode": one_of(LOAD_MODES),
    "kv_offload": switch, "numa": one_of(NUMA_MODES), "rope_scaling": one_of(ROPE_SCALING), "rope_scale": positive_number,
    "rope_freq_base": positive_number, "rope_freq_scale": positive_number, "yarn_orig_ctx": whole(0), "lora": adapters,
    EXPERT_CACHE_MB: whole(1),
}
RPC_CHECKS = {"rpc": one_of(RPC_MODES), "rpc_workers": plain_texts, "rpc_when_down": one_of(WHEN_WORKERS_DOWN)}
def idle_time(value, name: str):
    if value == "" or not isinstance(value, (str, int, float)):
        raise ValueError(f"{name} must be a duration like 10m, 30s or -1")
    parse_keep_alive(value, value)
    return value


def model_names(value, name: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list of model names, empty for none")
    for listed in value:
        try:
            parse_name(listed)
        except (ModelNotFound, TypeError, AttributeError) as error:
            raise ValueError(f"{name}: {listed!r} is not a model name") from error
    return value


CHOICE_CHECKS = {RUNTIME_CHOICE: runtime_name, IDLE_SETTING: idle_time, PROMPT_ON_DISK: switch,
                 GUESS_AHEAD: one_of(SWITCH_WORDS), GPU_CHOICE: gpu_choice, LOADS_WITH: model_names}
LARGEST_CONTEXT = 2 ** 31 - 1


def context_size(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= LARGEST_CONTEXT:
        raise ValueError(f"{name} must be a whole number of at least 1 and at most {LARGEST_CONTEXT}")
    return value


CONTEXT_CHECKS = {"ctx": context_size, "max_ctx": context_size}


def check_layout(name: str, layout) -> None:
    if not isinstance(layout, dict):
        raise ValueError(f"{name} must be an object")
    for key, value in layout.items():
        if key not in LAYOUT_CHECKS:
            raise ValueError(f"{name}: unknown setting {key} (layout settings: {', '.join(LAYOUT_CHECKS)})")
        LAYOUT_CHECKS[key](value, f"{name}.{key}")


def check_one_model(model: str, settings, worker_names: set[str]) -> None:
    prefix = f"model_settings.{model}"
    if not isinstance(settings, dict):
        raise ValueError(f"{prefix} must be an object")
    for key, value in settings.items():
        if key == WITH_WORKERS:
            check_layout(f"{prefix}.{WITH_WORKERS}", value)
            continue
        check = LAYOUT_CHECKS.get(key) or RUN_CHECKS.get(key) or RPC_CHECKS.get(key) or CHOICE_CHECKS.get(key) \
                or CONTEXT_CHECKS.get(key)
        if check is None:
            raise ValueError(f"{prefix}: unknown setting {key}")
        check(value, f"{prefix}.{key}")
    unknown_workers = sorted(set(settings.get("rpc_workers", [])) - worker_names)
    if unknown_workers:
        raise ValueError(f"{prefix}.rpc_workers names {', '.join(unknown_workers)}, which rpc_workers does not list")
    if settings.get("rpc") == RPC_ALWAYS and not worker_names:
        raise ValueError(f"{prefix}.rpc is always, but rpc_workers lists no workers")
    check_beside_card_choice(prefix, settings)


def check_beside_card_choice(prefix: str, settings: dict) -> None:
    if not card_shares(settings):
        return
    by_position = set_by_position(settings)
    if by_position:
        raise ValueError(f"{prefix}: {GPU_CHOICE} names the cards itself, so {', '.join(by_position)} cannot be set beside it")
    if settings.get("rpc") == RPC_ALWAYS:
        raise ValueError(f"{prefix}: rpc always cannot be used with {GPU_CHOICE}, which keeps the model on cards of this machine")


def check_model_settings(value, worker_names: set[str]) -> None:
    if not isinstance(value, dict):
        raise ValueError("model_settings must be an object of model name to settings")
    seen: dict[str, str] = {}
    for model, settings in value.items():
        try:
            display = parse_name(model).display
        except ModelNotFound as error:
            raise ValueError(f"model_settings: {error}") from error
        if display in seen:
            raise ValueError(f"model_settings names {seen[display]} and {model}, which are the same model ({display})")
        seen[display] = model
        check_one_model(model, settings, worker_names)


def number_text(value) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def layout_arguments(layout: dict) -> list[str]:
    arguments = []
    if "gpu_layers" in layout:
        arguments += ["-ngl", str(layout["gpu_layers"])]
    if "devices" in layout:
        arguments += ["-dev", LIST_SEPARATOR.join(layout["devices"])]
    if "split_mode" in layout:
        arguments += ["-sm", layout["split_mode"]]
    if "tensor_split" in layout:
        arguments += ["-ts", LIST_SEPARATOR.join(number_text(share) for share in layout["tensor_split"])]
    if "main_gpu" in layout:
        arguments += ["-mg", str(layout["main_gpu"])]
    if "tensor_overrides" in layout:
        arguments += ["-ot", LIST_SEPARATOR.join(layout["tensor_overrides"])]
    if layout.get("cpu_moe"):
        arguments += ["-cmoe"]
    if "cpu_moe_layers" in layout:
        arguments += ["-ncmoe", str(layout["cpu_moe_layers"])]
    if "fit" in layout:
        arguments += ["--fit", "on" if layout["fit"] else "off"]
    return arguments


def run_arguments(settings: dict) -> list[str]:
    arguments = []
    if "threads" in settings:
        arguments += ["-t", str(settings["threads"])]
    if "prompt_threads" in settings:
        arguments += ["-tb", str(settings["prompt_threads"])]
    if "load_mode" in settings:
        arguments += ["-lm", settings["load_mode"]]
    if settings.get("kv_offload") is False:
        arguments += ["-nkvo"]
    if "numa" in settings:
        arguments += ["--numa", settings["numa"]]
    if "cache_reuse" in settings:
        arguments += ["--cache-reuse", str(settings["cache_reuse"])]
    if "rope_scaling" in settings:
        arguments += ["--rope-scaling", settings["rope_scaling"]]
    for key, flag in (("rope_scale", "--rope-scale"), ("rope_freq_base", "--rope-freq-base"),
                      ("rope_freq_scale", "--rope-freq-scale")):
        if key in settings:
            arguments += [flag, number_text(settings[key])]
    if "yarn_orig_ctx" in settings:
        arguments += ["--yarn-orig-ctx", str(settings["yarn_orig_ctx"])]
    if "lora" in settings:
        arguments += ["--lora-scaled", LIST_SEPARATOR.join(f"{adapter['path']}:{number_text(adapter.get('scale', 1))}"
                                                           for adapter in settings["lora"])]
    return arguments


def card_shares(settings: dict) -> tuple[CardShare, ...]:
    choice = settings.get(GPU_CHOICE, ANY_CARD)
    if choice == ANY_CARD:
        return ()
    if isinstance(choice, str):
        return (CardShare(choice),)
    return tuple(CardShare(share["id"], share["weight"]) for share in choice)


def set_by_position(settings: dict) -> list[str]:
    names_the_kind = len(card_shares(settings)) > 1 and settings.get(SPLIT_MODE) != NO_SPLIT
    return [key for key in SET_BY_POSITION if key in settings and not (names_the_kind and key == SPLIT_MODE)]


def split_refusal(mode: str, cache_types: list[str]) -> str:
    return (f"this runtime does not start with {SPLIT_MODE} {mode} and cache type {' and '.join(dict.fromkeys(cache_types))} "
            f"together; set {SPLIT_MODE} to {BY_LAYER}, or another kv_cache_type")


def whole_split_refusal(mode: str, architecture: str) -> str:
    return f"this runtime does not start with {SPLIT_MODE} {mode} for {architecture} models; set {SPLIT_MODE} to {BY_LAYER}"


def extra_args_refusal(mode: str) -> str:
    return (f"this runtime did not start with {SPLIT_MODE} {mode} and the extra_args of this model together; set {SPLIT_MODE} to "
            f"{BY_LAYER}, or take the expert cache out of extra_args")


def expert_cache_refusal(mode: str) -> str:
    return (f"this runtime does not start with {SPLIT_MODE} {mode} and an expert cache together; "
            f"to use {EXPERT_CACHE_MB}, set {SPLIT_MODE} to {BY_LAYER}")


def split_layout(shares: tuple[CardShare, ...], mode: str = BY_LAYER) -> dict:
    return {SPLIT_MODE: mode, "tensor_split": [share.weight for share in shares]} if len(shares) > 1 else {}


def layout_for(settings: dict, with_workers: bool) -> dict:
    layout = {key: value for key, value in settings.items() if key in LAYOUT_CHECKS}
    if with_workers:
        layout.update(settings.get(WITH_WORKERS) or {})
    return layout


def run_settings(settings: dict) -> dict:
    return {key: value for key, value in settings.items() if key in RUN_CHECKS}
