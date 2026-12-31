import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arty_engine import tuning
from arty_engine.autoctx import kv_cache_mb
from arty_engine.backend import resolve_backend
from arty_engine.config import DEFAULT_RUNTIME_NAME, Config, Runtime, display_or_empty, load_config
from arty_engine.expertcache import ExpertCacheOptions
from arty_engine.gguf import GgufError
from arty_engine.gpu import MIB
from arty_engine.guessahead import (GUESS_AHEAD, NO_DRAFT_MODEL, GuessTypes, installed_server, needs_draft_model, read_runtime_help,
                                    types_in_help, uses_own_layers)
from arty_engine.guesstest import ALL_RUNS, ANSWER_TOKENS, KIND_PROMPTS
from arty_engine.model_settings import EXPERT_CACHE_MB, IDLE_SETTING, LOADS_WITH, PROMPT_ON_DISK, RPC_CHECKS, RUNTIME_CHOICE
from arty_engine.store import Model, ModelNotFound, ModelStore
from coding_tasks import TASKS
from long_context import CHARACTERS_PER_TOKEN
from session_guard import DiskLimit
from session_report import CONTEXT, EXPERTS, GUESS, PAIR, PROMPT, SIZES, TUNE

RUNS = 3
REPOSITORY = Path(__file__).resolve().parents[1]
BENCH = Path(__file__).resolve().parent / "bench.py"
KEPT_FROM_LIVE = ("runner_binary", "library_path", "gpu_backend", "runtimes", "named_runtimes", "vulkan_for_old_cards", "kv_cache_type",
                  "flash_attn", "batch", "ubatch", "compact_tool_json")
KEEP_FREE = "pull_keep_free_mb"
PROTECTS_THE_MACHINE = (KEEP_FREE, "vram_budget_mb", "load_overhead_mb", "fit_target_mb", "cache_ram_mb", "parallel", "queue_limit",
                        "load_timeout_seconds", "pull_rate_bytes", "prompt_disk_mb")
LEAST_DISK_FREE_MB = 15360
SYSTEM_DISK = Path("/")
SYSTEM_DISK_FREE_MB = 4096
DECIDED_BY_THE_SESSION = frozenset({*RPC_CHECKS, "ctx", GUESS_AHEAD, EXPERT_CACHE_MB, PROMPT_ON_DISK, LOADS_WITH, IDLE_SETTING})
SET_PER_MODEL = ("model_settings", "extra_args", "speculative")
OWN_STORE = "models"
CANNOT_READ = (ModelNotFound, GgufError, OSError, ValueError, RecursionError)
SMALL_MODEL_SHARE = 0.25
DISK_MB_PER_SECOND = 500
START_SECONDS = 20
ON_CARD_SPEEDS, PARTLY_IN_RAM_SPEEDS = (1500, 40), (150, 8)
SPEED_PART_TOKENS = 1000
CHAT_CASES, QUALITY_ANSWER_TOKENS = 30, 200
CONTEXT_QUESTIONS, CONTEXT_REPLY_TOKENS = 18, 10
SAVE_SECONDS = 70
PROMPT_LOADS, PROMPT_READINGS = 5, 4
PROMPT_TOOLS, TOKENS_PER_TOOL = 40, 150
TUNING_TRIES = 12
LONGEST_SHARED_GUESS_SECONDS = 3600


@dataclass(frozen=True)
class Step:
    id: str
    kind: str
    model: str
    seconds: float = 0
    skip: str = ""
    command: Callable[[str, Path], list[str]] | None = None
    config: dict = field(default_factory=dict)
    about: dict = field(default_factory=dict)
    files: tuple = ()
    conditions: dict = field(default_factory=dict)

    @property
    def asked(self) -> str:
        facts = [self.config, self.command("", Path()) if self.command else [], self.about, self.files]
        return hashlib.sha256(json.dumps(facts, sort_keys=True, default=str).encode()).hexdigest()

    @property
    def compared_among(self) -> tuple:
        return (SIZES,) if self.kind == SIZES else (self.id.partition(":")[0], self.model)


def in_rounds(steps: list[Step]) -> Iterator[tuple[Step, int]]:
    for _, found in groupby(steps, key=lambda step: step.compared_among):
        there = list(found)
        for number in range(1, RUNS + 1):
            yield from ((step, number) for step in (there if number % 2 else reversed(there)))


def shortened(arguments: argparse.Namespace) -> argparse.Namespace:
    fewer = {name: getattr(arguments, name)[1::2] or getattr(arguments, name) for name in ("expert_sizes", "context_lengths")}
    return argparse.Namespace(**{**vars(arguments), **fewer})


def bench_answer(output: Path) -> dict:
    report = json.loads(output.read_text())
    return {name.partition(":")[0]: part for name, part in report.items() if isinstance(part, dict)}


def file_facts(path: str) -> list:
    found = Path(path).stat()
    return [str(path), found.st_size, found.st_mtime_ns]


class Plan:
    def __init__(self, arguments: argparse.Namespace):
        self.arguments = arguments
        self.live_file = json.loads(Path(arguments.live_config).read_text())
        self.live: Config = load_config(arguments.live_config)
        self.keep_free_mb = max(self.live.pull_keep_free_mb, LEAST_DISK_FREE_MB)
        self.backend = resolve_backend(self.live)
        self.store = ModelStore(self.live.roots)
        self.expert_options = ExpertCacheOptions(self.backend.name)
        self.helps: dict[str, tuple[GuessTypes, str]] = {}
        self.setup_tokens = (len(Path(arguments.system_prompt).read_text())
                             + len(Path(arguments.tools).read_text())) // CHARACTERS_PER_TOKEN

    def disks(self) -> tuple[DiskLimit, ...]:
        limit = f"{KEEP_FREE} of the live service"
        if self.live.pull_keep_free_mb < LEAST_DISK_FREE_MB:
            limit = f"the session's least, as {limit} is {self.live.pull_keep_free_mb}"
        return (DiskLimit(Path(self.arguments.folder), self.keep_free_mb, f"{limit}, for the session's folder"),
                DiskLimit(Path(self.live.store), self.keep_free_mb, f"{limit}, for the model store"),
                DiskLimit(SYSTEM_DISK, SYSTEM_DISK_FREE_MB, "the session's own limit for the system disk"))

    def steps(self) -> list[Step]:
        makers = {CONTEXT: self.context, GUESS: self.guess, PAIR: self.pair, EXPERTS: self.experts, PROMPT: self.prompt, SIZES: self.sizes}
        models = [display_or_empty(name) or name for name in self.arguments.models]
        return [step for kind in self.arguments.steps for name in models for step in self._made(kind, name, makers[kind])]

    def _made(self, kind: str, name: str, make) -> list[Step]:
        try:
            model = self.store.get(name)
            problem = "an embedding model writes no text" if model.is_embedding else model.unrunnable_reason
            return [Step(f"{kind}:{name}", kind, name, skip=problem)] if problem else make(model)
        except CANNOT_READ as error:
            return [Step(f"{kind}:{name}", kind, name, skip=str(error))]

    def _step(self, model: Model, kind: str, command, seconds: float, about: dict | None = None, settings: dict | None = None,
              label: str = "", draft: Model | None = None, **config) -> Step:
        inputs = [self.arguments.system_prompt, self.arguments.tools, self.arguments.edit_tools]
        models = [model, draft] if draft else [model]
        model_files = [[one.load_digest, file_facts(one.model_path)] for one in models]
        files = {"model file": model_files, "runtime build": self._runtime_facts(model), "input files": [*map(file_facts, inputs)]}
        config = self._config(model, settings or {}, config)
        return Step(f"{EXPERTS if kind == TUNE else kind}:{model.name}{label}", kind, model.name, seconds + START_SECONDS, command=command,
                    config=config, about=about or {}, files=tuple(files.values()),
                    conditions={**files, **self._shared_settings(model, config, settings or {})})

    @staticmethod
    def _shared_settings(model: Model, config: dict, compared: dict) -> dict:
        of_model = {key: value for key, value in config["model_settings"][model.name].items() if key not in compared}
        return {"context": config["default_ctx"], "model settings": [of_model, config["extra_args"][model.name], config.get("speculative")],
                "engine settings": {key: value for key, value in config.items() if key not in SET_PER_MODEL}}

    def _runtime_facts(self, model: Model) -> list:
        runtime = self._runtime(model)[1]
        found = installed_server(runtime)
        return file_facts(found[0].resolve()) if found else [runtime.runner_binary]

    def _config(self, model: Model, settings: dict, changed: dict) -> dict:
        of_model = {key: value for key, value in self.live.settings_for(model.name).items() if key not in DECIDED_BY_THE_SESSION}
        kept = {name: self.live_file[name] for name in (*KEPT_FROM_LIVE, *PROTECTS_THE_MACHINE) if name in self.live_file}
        chosen = {**of_model, "ctx": self.arguments.num_ctx, GUESS_AHEAD: "off", LOADS_WITH: [], **settings}
        return {**kept, KEEP_FREE: self.keep_free_mb, "model_roots": [str(root) for root in self.live.roots], "default_ctx": self.arguments.num_ctx,
                "extra_args": {model.name: self.live.extra_args_for(model.name)},
                "model_settings": {model.name: {key: value for key, value in chosen.items() if value is not None}}, **changed}

    def _runtime(self, model: Model):
        name = self.live.settings_for(model.name).get(RUNTIME_CHOICE, DEFAULT_RUNTIME_NAME)
        libraries = list(self.backend.library_path)
        return name, self.live.runtime_for(self.backend.name) if name == DEFAULT_RUNTIME_NAME else self.live.named_runtime(name, libraries)

    @staticmethod
    def _folders(runtime: Runtime) -> list[str]:
        found = installed_server(runtime)
        return [*([str(found[0].resolve().parent)] if found else []), *runtime.library_path]

    def _guess_types(self, model: Model) -> tuple[GuessTypes, str]:
        runtime = self._runtime(model)[1]
        found = installed_server(runtime)
        if found is None:
            return GuessTypes(), "the runtime is not installed where it is configured"
        binary = found[0].resolve()
        if str(binary) not in self.helps:
            try:
                offered = types_in_help(read_runtime_help(str(binary), self._folders(runtime), self.backend.name))
                self.helps[str(binary)] = offered, "" if offered.names else "the runtime's help lists no type of guessing"
            except (OSError, subprocess.SubprocessError) as error:
                self.helps[str(binary)] = GuessTypes(), f"the runtime's help could not be read: {error}"
        return self.helps[str(binary)]

    def _bench(self, parts: str, *extra: str):
        given = self.arguments
        shared = ["--support", given.support, "--system-prompt", given.system_prompt, "--tools", given.tools, "--edit-tools", given.edit_tools,
                  "--num-ctx", str(given.num_ctx), "--parts", parts, *extra]
        return lambda url, output: [sys.executable, str(BENCH), url, "session", *shared, "--output", str(output)]

    def _engine_command(self, *words: str):
        return lambda url, output: [sys.executable, "-m", "arty_engine", *words, "--json", "--engine", url]

    def _size_mb(self, *models: Model) -> int:
        return sum(model.model_path.stat().st_size for model in models) // MIB

    def _needed_mb(self, *models: Model) -> int:
        kind = self.live.settings_for(models[0].name).get("kv_cache_type", self.live.kv_cache_type)
        return self._size_mb(*models) + self.live.load_overhead_mb + sum(kv_cache_mb(model, self.arguments.num_ctx, kind) for model in models)

    def _load_seconds(self, *models: Model) -> float:
        return self._size_mb(*models) / DISK_MB_PER_SECOND + 2

    def _talk_seconds(self, models: list[Model], read: float, written: float) -> float:
        reading, writing = ON_CARD_SPEEDS if self._needed_mb(*models) <= self.live.vram_budget_mb else PARTLY_IN_RAM_SPEEDS
        return read / reading + written / writing

    def _speed_seconds(self, model: Model) -> float:
        return self._load_seconds(model) + self._talk_seconds([model], 2 * self.setup_tokens, SPEED_PART_TOKENS)

    def _guess_seconds(self, models: list[Model], types: int) -> float:
        answers = 1 + len(KIND_PROMPTS) + (2 if "thinking" in models[0].capabilities else 0)
        return ALL_RUNS * (1 + types) * (self._load_seconds(*models) + self._talk_seconds(models, 0, answers * ANSWER_TOKENS))

    def context(self, model: Model) -> list[Step]:
        given = self.arguments
        lengths = [length for length in given.context_lengths if length <= (model.context_length or length)]
        read = 2 * sum(lengths)
        expected = self._load_seconds(model) + self._talk_seconds([model], read, len(lengths) * CONTEXT_QUESTIONS * CONTEXT_REPLY_TOKENS)
        command = self._bench("context", "--context-from-engine", "--context-models", model.name, "--context-lengths",
                              ",".join(map(str, given.context_lengths)), "--context-seconds", str(given.context_seconds))
        context_now = self.live.settings_for(model.name).get("ctx", self.live.default_ctx)
        return [self._step(model, CONTEXT, command, min(expected, given.context_seconds), {"context_now": context_now}, {"ctx": None},
                           auto_ctx=True)]

    def guess(self, model: Model) -> list[Step]:
        offered, problem = self._guess_types(model)
        types = [name for name in offered.names if not needs_draft_model(name)
                 and (model.gguf.prediction_layers or not uses_own_layers(name))]
        if not types:
            return [Step(f"{GUESS}:{model.name}", GUESS, model.name, skip=problem or f"{NO_DRAFT_MODEL}, see {PAIR}")]
        return self._guess_steps(model, GUESS, types)

    def _guess_steps(self, model: Model, kind: str, types: list[str], draft: Model | None = None) -> list[Step]:
        models = [model, draft] if draft else [model]
        is_long = len(types) > 1 and self._guess_seconds(models, len(types)) > LONGEST_SHARED_GUESS_SECONDS
        about = {"draft": draft.name} if draft else {}
        changed = {"speculative": {model.name: about}} if draft else {}
        return [self._step(model, kind, self._engine_command("guess-test", model.name, "--thinking", *[f"--type={name}" for name in group]),
                           self._guess_seconds(models, len(group)), {**about, "types": group}, {GUESS_AHEAD: "auto"},
                           f":{group[0]}" if is_long else "", draft, **changed)
                for group in ([[name] for name in types] if is_long else [types])]

    def _small_model_for(self, big: Model) -> tuple[Model | None, str]:
        chosen = self.arguments.pairs.get(big.name) or self.arguments.pairs.get(big.name.removesuffix(":latest"))
        if chosen:
            small = self.store.get(chosen)
            same_family = small.architecture == big.architecture
            return (small, "") if same_family else (None, f"{small.name} is of another family ({small.architecture}, not {big.architecture})")
        smaller = [model for model in self.store.models() if model.architecture == big.architecture and not model.is_embedding
                   and self._size_mb(model) <= SMALL_MODEL_SHARE * self._size_mb(big) and model.name != big.name]
        found = min(smaller, key=lambda model: (model.size, model.name), default=None)
        return found, "" if found else "no much smaller model of its family is installed"

    def pair(self, big: Model) -> list[Step]:
        small, problem = self._small_model_for(big)
        offered, unread = self._guess_types(big)
        types = [name for name in offered.names if needs_draft_model(name)]
        if small and not types:
            problem = unread or "the runtime lists no type of guessing with a second model"
        elif small and self._needed_mb(big, small) > self.live.vram_budget_mb:
            problem = (f"the pair with {small.name} does not fit: about {self._needed_mb(big, small)} MiB at a context of "
                       f"{self.arguments.num_ctx}, and vram_budget_mb is {self.live.vram_budget_mb}")
        if problem:
            return [Step(f"{PAIR}:{big.name}", PAIR, big.name, skip=problem)]
        return self._guess_steps(big, PAIR, types, small)

    def experts(self, model: Model) -> list[Step]:
        runtime = self._runtime(model)[1]
        problem = "" if model.gguf.expert_bytes else tuning.NO_EXPERTS
        if not problem and self._needed_mb(model) <= self.live.vram_budget_mb:
            problem = tuning.WHOLE_MODEL_FITS
        problem = problem or self.expert_options.option_of(runtime, self._folders(runtime))[1]
        if problem:
            return [Step(f"{EXPERTS}:{model.name}", EXPERTS, model.name, skip=problem)]
        of_model = self.live.settings_for(model.name)
        layers = tuning.expert_layers(model.gguf, 0).layers
        layout = {} if tuning.KNOBS[tuning.SPLIT].settings & set(of_model) else tuning.split_settings(layers)
        without = f"{EXPERTS}:{model.name}:off"
        steps = [self._expert_step(model, ":off", {}, without)]
        steps += [self._expert_step(model, f":{size}", {**layout, EXPERT_CACHE_MB: size}, without) for size in self.arguments.expert_sizes]
        tries = TUNING_TRIES * (self._load_seconds(model) + self._talk_seconds([model], 4 * 1200, 4 * tuning.REPLY_TOKENS))
        command = self._engine_command("tune", model.name, "--total-seconds", str(self.arguments.tune_seconds))
        return [*steps, self._step(model, TUNE, command, min(tries, self.arguments.tune_seconds), label=":tune")]

    def _expert_step(self, model: Model, label: str, settings: dict, without: str) -> Step:
        return self._step(model, EXPERTS, self._bench("speed", "--speed-models", model.name), self._speed_seconds(model),
                          {"settings": settings, "compared_with": without}, settings, label)

    def prompt(self, model: Model) -> list[Step]:
        if not self.live.prompt_disk_mb:
            return [Step(f"{PROMPT}:{model.name}", PROMPT, model.name, skip="prompt_disk_mb is 0 on the live service")]
        tokens = len(Path(self.arguments.system_prompt).read_text()) // CHARACTERS_PER_TOKEN
        plain = self._prompt_step(model, tokens)
        if "tools" not in model.capabilities:
            return [plain, Step(f"{PROMPT}:{model.name}:tools", PROMPT, model.name, skip="the model takes no tools")]
        return [plain, self._prompt_step(model, tokens + PROMPT_TOOLS * TOKENS_PER_TOOL, ":tools", "--prompt-tools", str(PROMPT_TOOLS))]

    def _prompt_step(self, model: Model, tokens: int, label: str = "", *options: str) -> Step:
        seconds = PROMPT_LOADS * self._load_seconds(model) + SAVE_SECONDS + self._talk_seconds([model], PROMPT_READINGS * tokens, 100)
        return self._step(model, PROMPT, self._bench("prompt", "--prompt-models", model.name, *options), seconds, settings={PROMPT_ON_DISK: True},
                          label=label)

    def sizes(self, model: Model) -> list[Step]:
        answers = CHAT_CASES + 2 * len(TASKS)
        seconds = self._speed_seconds(model) + self._talk_seconds([model], self.setup_tokens, answers * QUALITY_ANSWER_TOKENS)
        command = self._bench("speed,chat,code", "--speed-models", model.name, "--code-models", model.name, "--model", model.name)
        return [self._step(model, SIZES, command, seconds, {"size_mb": self._size_mb(model)})]
