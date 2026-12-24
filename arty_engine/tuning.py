import json
import logging
import math
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .autoctx import SizingInputs, cache_and_buffers_mb, count_of, gpu_usable_mb, usable_mb, whole_weights_mb
from .expertcache import CANNOT, KNOWN_OPTIONS
from .loadmode import WORTHWHILE_GAIN
from .model_settings import EXPERT_CACHE_MB, LAYOUT_CHECKS, RUN_CHECKS, positive_number
from .processor import THREAD_FLAGS, THREADS_VARIABLE, names_a_flag
from .scrub import LIBRARY_WORD

log = logging.getLogger("arty-engine.tuning")

CURRENT, SPLIT, BATCH, THREADS, CACHE_TYPE, GUESSING = ("current settings", "expert_split", "batch", "threads", "cache_type",
                                                        "guessing_ahead")
EXPERT_CACHE = "expert_cache"
SPEC_TYPE = "spec_type"
GUESSING_CHOICES = ("ngram-mod",)
BATCH_CHOICES = ((1024, 256), (1024, 1024), (2048, 2048))
CACHE_TYPE_CHOICES = ("f16",)
FEWEST_THREADS = 2
SHORTEST_CONTEXT = 2048
EXPERT_CACHE_STEP_MB = 64
SENTENCES = 120
FEWEST_PROMPT_TOKENS = 5 * SENTENCES
REPLY_TOKENS = 64
REFERENCE_PROMPT_TOKENS = 1000
REFERENCE_REPLY_TOKENS = 250
DEFAULT_TRY_SECONDS, LONGEST_TRY_SECONDS = 180, 900
DEFAULT_TOTAL_SECONDS, LONGEST_TOTAL_SECONDS = 1200, 7200
KEPT_WINNERS = 200
WARM_UPS, SAMPLES = 1, 3
VARIABLE_PREFIX = f"{LIBRARY_WORD.upper()}_ARG_"

NOT_TUNED = "no tuning is saved for this model on this machine"
CHOICE_FAILED = "reading the saved tuning failed, so it is not used; the engine log has the details"
WINNER_USED = "the fastest settings in the saved tuning of this model on this machine"
NOTHING_FASTER = f"no value tried was at least {round((1 - WORTHWHILE_GAIN) * 100)}% faster than the current settings"
WINNER_OUT_OF_BOUNDS = "the saved tuning names more threads or layers than there are, so it is not used"
WINNER_SET_BY_HAND = "every tuned setting is set by hand or decided by guess_ahead or the slots"
WINNER_FOR_ANOTHER_SPLIT = ("the saved tuning only holds the layout or the expert cache for the split that did not "
                            "start, so it is not used by layers")
WINNER_WITHOUT_ITS_CACHE = f"{WINNER_USED}, without its expert cache"
WINNER_ONLY_A_CACHE = "the saved tuning only holds an expert cache, which is left out"
WINNER_LEFT_OUT = "it does not fit now where the settings without a tuning fit; the engine log has the details"
WINNER_DID_NOT_LOAD = "the saved tuning did not load, so the model runs without it; the engine log has the details"
WINNER_FAILED_EARLIER = "the saved tuning did not load earlier, so it is not used until the model is tuned again"
BY_HAND = "it is set by hand"
UNREADABLE_MEMORY = "the free memory could not be read"
NO_MEMORY = "it needs more memory than is free"
LEAVES_THE_CARDS = "the model fits on the cards without it, and with it a part would run from RAM"
UNREADABLE_RAM = "it does not fit on the cards alone, and the free RAM could not be read"
SLOTS_BEFORE_MEMORY = "the automatic slots leave too little memory for it"
SLOTS_BEFORE_GUESSING = "a model that guesses ahead gets one automatic slot, and this one has room for more"
EARLIER_FAILURE = "an earlier value of this setting failed"
OUT_OF_TIME = "the total time was used up"
NO_EXPERT_CACHE = CANNOT
NO_EXPERTS = "the model has no expert layers"
WHOLE_MODEL_FITS = "the whole model fits on the cards"
NO_ROOM_FOR_EXPERTS = "the cards have too little room for it beside the rest of the model"

SUBJECTS = ("harbour", "miller", "orchard", "lantern", "surveyor", "canal", "weaver")
VERBS = ("measures", "carries", "repairs", "describes", "follows", "stores", "questions", "paints", "counts", "borrows", "opens")
OBJECTS = ("copper ledgers", "winter maps", "wooden bridges", "quiet signals", "glass bottles", "river stones", "old clocks",
           "paper boats", "grain sacks", "iron gates", "silver threads", "clay tiles", "long letters")


class TryFailed(Exception):
    pass


class TryInterrupted(Exception):
    pass


@dataclass(frozen=True)
class Knob:
    settings: frozenset
    flags: frozenset
    variables: tuple = ()

    def is_set_by_hand(self, given: set, extra_args: list) -> bool:
        return (bool(self.settings & given) or names_a_flag(extra_args, self.flags)
                or any(os.environ.get(name) for name in self.variables))


KNOBS = {
    SPLIT: Knob(frozenset({"gpu_layers", "tensor_split", "tensor_overrides", "cpu_moe", "cpu_moe_layers", "kv_offload", "fit"}),
                frozenset({"-ngl", "--gpu-layers", "--n-gpu-layers", "-ts", "--tensor-split", "-ot", "--override-tensor", "-cmoe",
                           "--cpu-moe", "-ncmoe", "--n-cpu-moe", "-nkvo", "--no-kv-offload", "-fit", "--fit"}),
                tuple(f"{VARIABLE_PREFIX}{name}" for name in ("N_GPU_LAYERS", "TENSOR_SPLIT", "OVERRIDE_TENSOR", "CPU_MOE",
                                                              "N_CPU_MOE", "FIT"))),
    BATCH: Knob(frozenset({"batch", "ubatch"}), frozenset({"-b", "--batch-size", "-ub", "--ubatch-size"})),
    THREADS: Knob(frozenset({"threads"}), THREAD_FLAGS, (THREADS_VARIABLE,)),
    CACHE_TYPE: Knob(frozenset({"kv_cache_type"}), frozenset({"-ctk", "--cache-type-k", "-ctv", "--cache-type-v"})),
    GUESSING: Knob(frozenset({"speculative"}),
                   frozenset({"-md", "--model-draft", "--spec-type", "--spec-draft-n-max", "--spec-draft-n-min",
                              "--spec-draft-p-min", "--spec-ngram-mod-n-min", "--spec-ngram-mod-n-max"}),
                   (f"{VARIABLE_PREFIX}SPEC_TYPE",)),
    EXPERT_CACHE: Knob(frozenset({EXPERT_CACHE_MB}), frozenset(KNOWN_OPTIONS)),
}
TUNED_KEYS = {SPLIT: ("gpu_layers", "cpu_moe_layers", "fit"), BATCH: ("batch", "ubatch"), THREADS: ("threads",),
              CACHE_TYPE: ("kv_cache_type",), GUESSING: (SPEC_TYPE,), EXPERT_CACHE: (EXPERT_CACHE_MB,)}
MEMORY_KEYS = frozenset(key for knob in (SPLIT, BATCH, CACHE_TYPE, EXPERT_CACHE) for key in TUNED_KEYS[knob])
VALUE_CHECKS = {key: LAYOUT_CHECKS.get(key) or RUN_CHECKS.get(key) for keys in TUNED_KEYS.values() for key in keys
                if key != SPEC_TYPE}
ALL_LAYERS = "all"
TRIED_VALUES = {"gpu_layers": (ALL_LAYERS,), "fit": (False,), "batch": tuple(size for size, _ in BATCH_CHOICES),
                "ubatch": tuple(step for _, step in BATCH_CHOICES), "kv_cache_type": CACHE_TYPE_CHOICES}


@dataclass(frozen=True)
class TunedChoice:
    why: str = NOT_TUNED
    settings: dict = field(default_factory=dict)

    def describe(self) -> dict:
        return {"settings": self.settings, "why": self.why}


@dataclass(frozen=True)
class Limits:
    try_seconds: float = DEFAULT_TRY_SECONDS
    total_seconds: float = DEFAULT_TOTAL_SECONDS

    def __post_init__(self):
        for name, longest in (("try_seconds", LONGEST_TRY_SECONDS), ("total_seconds", LONGEST_TOTAL_SECONDS)):
            positive_number(getattr(self, name), name, longest)


@dataclass(frozen=True)
class Speeds:
    prompt: float
    reply: float

    @property
    def request_seconds(self) -> float:
        return REFERENCE_PROMPT_TOKENS / self.prompt + REFERENCE_REPLY_TOKENS / self.reply

    def is_clearly_faster_than(self, other: "Speeds") -> bool:
        return self.request_seconds < other.request_seconds * WORTHWHILE_GAIN

    def describe(self) -> dict:
        return {"prompt_tokens_per_second": round(self.prompt, 2), "reply_tokens_per_second": round(self.reply, 2),
                "request_seconds": round(self.request_seconds, 3)}


@dataclass(frozen=True)
class Stage:
    name: str
    offer: Callable[[dict], tuple[list[dict], str]]


@dataclass
class Findings:
    settings: dict = field(default_factory=dict)
    first: Speeds | None = None
    best: Speeds | None = None
    tries: list = field(default_factory=list)
    skipped: list = field(default_factory=list)
    interrupted: str = ""

    def skip(self, name: str, why: str, value: dict | None = None) -> None:
        self.skipped.append({"setting": name, **({"value": value} if value else {}), "why": why})

    @property
    def why(self) -> str:
        if self.interrupted:
            return f"nothing is saved: {self.interrupted}"
        if self.best is None:
            return f"nothing is saved, because the current settings could not be measured: {self.tries[0]['failed']}"
        if not self.settings:
            return NOTHING_FASTER
        saved = round((1 - self.best.request_seconds / self.first.request_seconds) * 100)
        return (f"a prompt of {REFERENCE_PROMPT_TOKENS} tokens with a reply of {REFERENCE_REPLY_TOKENS} takes "
                f"{self.best.request_seconds:.2f} s with these settings and {self.first.request_seconds:.2f} s with the current "
                f"ones, {saved}% less")


def fixed_prompt(variant: int) -> str:
    offset = variant * SENTENCES
    lines = [f"{number}. The {SUBJECTS[number % len(SUBJECTS)]} {VERBS[number % len(VERBS)]} {OBJECTS[number % len(OBJECTS)]}."
             for number in range(offset + 1, offset + SENTENCES + 1)]
    return "\n".join([*lines, "", "Here is a short story, in full sentences, that uses some of the notes above:", ""])


def benchmark_body(variant: int) -> dict:
    return {"prompt": fixed_prompt(variant), "n_predict": REPLY_TOKENS, "temperature": 0, "ignore_eos": True, "cache_prompt": False}


def speeds_in(answer) -> Speeds:
    timings = answer.get("timings") if isinstance(answer, dict) else None
    timings = timings if isinstance(timings, dict) else {}
    try:
        measured = [positive_number(timings.get(key), key) for key in ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms")]
    except ValueError as error:
        raise TryFailed(f"the runtime did not say how fast it was: {error}") from error
    prompt_tokens, prompt_ms, reply_tokens, reply_ms = measured
    if prompt_tokens < FEWEST_PROMPT_TOKENS:
        raise TryFailed(f"the runtime read {prompt_tokens} tokens of a prompt with at least {FEWEST_PROMPT_TOKENS}")
    if reply_tokens < REPLY_TOKENS:
        raise TryFailed(f"the runtime wrote {reply_tokens} of the {REPLY_TOKENS} tokens it was asked for")
    return Speeds(prompt_tokens * 1000 / prompt_ms, reply_tokens * 1000 / reply_ms)


def middle_of(samples: list[Speeds]) -> Speeds:
    return sorted(samples, key=lambda speeds: speeds.request_seconds)[len(samples) // 2]


def search(stages: list[Stage], attempt: Callable[[dict], Speeds], obstacle: Callable[[dict], str]) -> Findings:
    findings = Findings()
    findings.first = findings.best = try_one(findings, CURRENT, {}, {}, attempt)
    for stage in stages:
        if findings.best is None or findings.interrupted:
            break
        choices, why_not = stage.offer(findings.settings)
        if why_not:
            findings.skip(stage.name, why_not)
        try_values(findings, stage.name, choices, attempt, obstacle)
    return findings


def try_values(findings: Findings, name: str, choices: list[dict], attempt, obstacle) -> None:
    given_up = ""
    for choice in choices:
        wanted = {**findings.settings, **choice}
        why_not = given_up or obstacle(wanted)
        if why_not:
            findings.skip(name, why_not, choice)
            continue
        speeds = try_one(findings, name, choice, wanted, attempt)
        if findings.interrupted:
            return
        if speeds is None:
            given_up = EARLIER_FAILURE
        elif speeds.is_clearly_faster_than(findings.best):
            findings.settings, findings.best = wanted, speeds


def try_one(findings: Findings, name: str, value: dict, wanted: dict, attempt) -> Speeds | None:
    entry = {"setting": name, "value": value, "settings": wanted}
    try:
        speeds = attempt(wanted)
    except TryInterrupted as error:
        findings.interrupted = str(error)
        return None
    except TryFailed as error:
        findings.tries.append({**entry, "failed": str(error)})
        return None
    findings.tries.append({**entry, **speeds.describe()})
    return speeds


@dataclass(frozen=True)
class ExpertLayers:
    layers: int
    dense_first: int
    expert_mb: int

    def in_ram_mb(self, first_layers: int) -> int:
        with_experts = max(self.layers - self.dense_first, 1)
        moved = min(max(first_layers - self.dense_first, 0), with_experts)
        return math.ceil(self.expert_mb * moved / with_experts)


def expert_layers(info, expert_mb: int) -> ExpertLayers:
    return ExpertLayers(count_of(info.arch_value("block_count")), count_of(info.arch_value("leading_dense_block_count")), expert_mb)


def needed_mb(inputs: SizingInputs, ctx: int) -> int:
    return whole_weights_mb(inputs) + cache_and_buffers_mb(ctx, inputs)


def cards_usable_mb(inputs: SizingInputs) -> int:
    return gpu_usable_mb(inputs.reading, inputs.overhead_mb, inputs.fixed_mb)


def fits_wholly_on_cards(inputs: SizingInputs, ctx: int) -> bool:
    return not inputs.cpu_only and inputs.weights_mb + cache_and_buffers_mb(ctx, inputs) <= cards_usable_mb(inputs)


def needs_no_more(inputs: SizingInputs, other: SizingInputs, ctx: int) -> bool:
    return needed_mb(inputs, ctx) + inputs.fixed_mb <= needed_mb(other, ctx) + other.fixed_mb


def room_on_cards_mb(inputs: SizingInputs, ctx: int, experts_in_ram_mb: int) -> int:
    return cards_usable_mb(inputs) - (inputs.weights_mb + cache_and_buffers_mb(ctx, inputs) - experts_in_ram_mb)


def fits_free_memory(inputs: SizingInputs, ctx: int, may_use_ram: bool) -> bool:
    ram = free_ram_mb(inputs)
    if inputs.cpu_only:
        return needed_mb(inputs, ctx) + inputs.overhead_mb <= ram
    if fits_wholly_on_cards(inputs, ctx):
        return True
    return may_use_ram and needed_mb(inputs, ctx) <= cards_usable_mb(inputs) + ram


def free_ram_mb(inputs: SizingInputs) -> int:
    return usable_mb(inputs.reading.ram_free_mb or 0)


def split_fits(inputs: SizingInputs, ctx: int, experts: ExpertLayers, first_layers: int) -> bool:
    in_ram = experts.in_ram_mb(first_layers)
    return (in_ram <= free_ram_mb(inputs)
            and inputs.weights_mb + cache_and_buffers_mb(ctx, inputs) - in_ram <= cards_usable_mb(inputs))


def fewest_layers_in_ram(inputs: SizingInputs, ctx: int, experts: ExpertLayers) -> int | None:
    return next((count for count in range(experts.layers + 1) if split_fits(inputs, ctx, experts, count)), None)


def split_settings(first_layers: int) -> dict:
    return {"gpu_layers": ALL_LAYERS, "cpu_moe_layers": first_layers, "fit": False}


def split_choices(inputs: SizingInputs, ctx: int, experts: ExpertLayers) -> tuple[list[dict], str]:
    if inputs.cpu_only:
        return [], "the model runs on the processor, so there is nothing to split"
    if not experts.expert_mb or not experts.layers:
        return [], NO_EXPERTS
    fewest = fewest_layers_in_ram(inputs, ctx, experts)
    if fewest is None:
        return [], NO_MEMORY
    if fewest == 0:
        return [], WHOLE_MODEL_FITS
    counts = {fewest, (fewest + experts.layers + 1) // 2, experts.layers}
    return [split_settings(count) for count in sorted(counts, reverse=True)], ""


def expert_cache_choices(inputs: SizingInputs, ctx: int, experts: ExpertLayers, in_ram_mb: int | None,
                         may_split: bool) -> tuple[list[dict], str]:
    if inputs.cpu_only:
        return [], "the model runs on the processor, so no card holds its experts"
    if not experts.expert_mb or not experts.layers:
        return [], NO_EXPERTS
    if fits_wholly_on_cards(inputs, ctx):
        return [], WHOLE_MODEL_FITS
    layouts = [({}, in_ram_mb)] if in_ram_mb else []
    if may_split and in_ram_mb != experts.expert_mb:
        layouts.append((split_settings(experts.layers), experts.expert_mb))
    sizes = [(layout, min(room_on_cards_mb(inputs, ctx, in_ram), in_ram) // EXPERT_CACHE_STEP_MB * EXPERT_CACHE_STEP_MB)
             for layout, in_ram in layouts]
    choices = [{**layout, EXPERT_CACHE_MB: size} for layout, size in sizes if size > 0]
    return choices, "" if choices else NO_ROOM_FOR_EXPERTS


def batch_choices(batch: int, ubatch: int) -> list[dict]:
    return [{"batch": size, "ubatch": step} for size, step in BATCH_CHOICES if (size, step) != (batch, ubatch)]


def thread_choices(chosen: int, performance_cores: int) -> tuple[list[dict], str]:
    if not chosen:
        return [], "no part of the model is known to run on the processor, or its cores could not be read"
    counts = [count for count in (performance_cores // 2, performance_cores) if count >= FEWEST_THREADS and count != chosen]
    return [{"threads": count} for count in counts], "" if counts else "there is no other thread count to try"


def tuned_by_hand(given: set, extra_args: list) -> set[str]:
    return {name for name, knob in KNOBS.items() if knob.is_set_by_hand(given, extra_args)}


def without_knobs(settings: dict, names: set[str]) -> dict:
    left_out = {key for name in names for key in TUNED_KEYS[name]}
    return {key: value for key, value in settings.items() if key not in left_out}


def is_tuned_value(key, value) -> bool:
    if key == SPEC_TYPE:
        return value in GUESSING_CHOICES
    check = VALUE_CHECKS.get(key)
    try:
        return check is not None and check(value, key) in TRIED_VALUES.get(key, (value,))
    except (ValueError, TypeError):
        return False


def is_beyond(settings: dict, cores: int, layers: int) -> bool:
    return settings.get("threads", 0) > cores or settings.get("cpu_moe_layers", 0) > layers


def is_winner(entry) -> bool:
    if not isinstance(entry, dict) or not isinstance(entry.get("model"), str) or not isinstance(entry.get("why"), str):
        return False
    if not isinstance(entry.get("failed", ""), str):
        return False
    settings = entry.get("settings")
    return isinstance(settings, dict) and all(is_tuned_value(key, value) for key, value in settings.items())


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


class TuningRecords:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.winners = self._read()

    def _read(self) -> dict:
        try:
            saved = json.loads(self.path.read_text())
            if not isinstance(saved, dict) or not isinstance(saved.get("winners"), dict):
                raise ValueError("it holds no winners")
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, RecursionError) as error:
            log.warning("could not read the saved tunings in %s (%s); starting with none", self.path, error)
            return {}
        sound = {key: entry for key, entry in saved["winners"].items() if is_winner(entry)}
        if len(sound) < len(saved["winners"]):
            log.warning("dropped %d saved tunings in %s: they are not valid", len(saved["winners"]) - len(sound), self.path)
        return sound

    @property
    def has_winners(self) -> bool:
        with self.lock:
            return bool(self.winners)

    def has_winner_with(self, setting: str) -> bool:
        with self.lock:
            return any(setting in entry["settings"] for entry in self.winners.values())

    def winner(self, key: str) -> dict | None:
        with self.lock:
            return self.winners.get(key)

    def note_winner(self, key: str, entry: dict) -> None:
        with self.lock:
            kept = [(old, value) for old, value in self.winners.items() if old != key]
            winners = dict([*kept, (key, entry)][-KEPT_WINNERS:])
            write_json(self.path, {"winners": winners})
            self.winners = winners

    def note_failure(self, key: str, why: str) -> None:
        with self.lock:
            if key not in self.winners:
                return
            self.winners = {**self.winners, key: {**self.winners[key], "failed": why}}
            write_json(self.path, {"winners": self.winners})

    def describe(self) -> list[dict]:
        with self.lock:
            return list(self.winners.values())
