import re
from dataclasses import dataclass, field

from . import gpu
from .advisor import asked_context, bench_rate, bench_report, context_cost, name_parts
from .autoctx import VISION_BUFFER_MB, KvShape, gpu_usable_mb, usable_ram_mb
from .backend import CPU
from .formats import (CARD, FITS, FORMAT_TOKEN, FORMATS, NOTICEABLE_LOSS, PARTLY, PROCESSOR, SAME_LOSS, TOO_BIG, UNKNOWN_FIT,
                      Format, ranked_loss)
from .gguf import whole_number
from .hardware import INTEGRATED
from .naming import (ACTIVE, BILLION, MILLION, ROLE_WORDS, SIZE, WORD, active_size_of, family_in, quant_of, quant_short,
                     repo_name, size_of, text_of)
from .pull import installed_source_of
from .store import parse_name

WEAK_CARD_MB = 4096
LARGE_ENOUGH_SHARE = 0.5
CHECKS_PASS_SHARE = 0.5
EQUAL_QUALITY_SHARE = 0.97
DEFAULT_QUANT = "Q4_K_M"
MOST_BITS_JUDGED = FORMATS["Q8_0"].bits
TYPICAL_SHAPE = KvShape(full_elements=81920, window_elements=0, window_cells=0)
NOT_A_CHAT_MODEL_WORDS = frozenset({"embed", "embedding", "embeddings", "rerank", "reranker"})
UNIT = {"b": BILLION, "m": MILLION}
EXPERTS = re.compile(r"(?<![a-z0-9])(?:\d+x\d+(?:\.\d+)?b|\d+e)(?![a-z0-9])"
                     r"|(?:moe|experts|(?<=b[-_ ])\d+[-_ ]?expert)(?![a-z])", re.I)
OWNER_PREFIX = re.compile(r"([a-z0-9.-]+)_(?=[a-z]{2}[^_]*$)")
FAMILY_OWNER_PREFIX = "meta-"
SAME_SIZE_MARGIN = 0.1
BETWEEN_NUMBERS = re.compile(r"(?<=\d)-(?=\d)")
SPEED_NOTE = "speed is ranked by how much of a model is read for each token, not measured"


@dataclass(frozen=True)
class Room:
    place: str
    usable_mb: int | None
    spill_mb: int = 0
    is_weak: bool = True


@dataclass(frozen=True)
class Identity:
    base_name: str = ""
    named_parameters: int = 0
    active_size: str = ""
    architecture: str = ""


@dataclass(frozen=True)
class Candidate:
    name: str
    parameters: int
    weights_mb: int
    read_mb: int
    beside_mb: int
    context: int
    sparse: bool = False
    kept_on_card_mb: int = 0
    installed: bool = True
    estimated: bool = False
    checks: tuple | None = None
    speed: float | None = None
    naming: dict = field(default_factory=dict)
    loss: float = 0.0
    identity: Identity = Identity()
    size_unknown: bool = False

    @property
    def needed_mb(self) -> int:
        return self.weights_mb + self.beside_mb

    @property
    def expected_quality(self) -> float:
        return self.parameters / (1 + self.loss)

    @property
    def passes_checks(self) -> bool:
        return self.checks is not None and self.checks[0] >= CHECKS_PASS_SHARE * self.checks[1]

    @property
    def fails_checks(self) -> bool:
        return self.checks is not None and not self.passes_checks


def fit_of(candidate: Candidate, room: Room) -> str:
    if candidate.size_unknown:
        return UNKNOWN_FIT
    if candidate.needed_mb <= room.usable_mb:
        return FITS
    keeps_the_rest_on_the_card = candidate.kept_on_card_mb + candidate.beside_mb <= room.usable_mb
    if candidate.sparse and keeps_the_rest_on_the_card and candidate.needed_mb <= room.usable_mb + room.spill_mb:
        return PARTLY
    return TOO_BIG


def refusal(candidate: Candidate, room: Room) -> str:
    if candidate.fails_checks:
        return f"it passed only {candidate.checks[0]} of {candidate.checks[1]} of the bench's code checks"
    if fit_of(candidate, room) == TOO_BIG:
        return f"it needs {candidate.needed_mb} MiB and {room.usable_mb} MiB is usable {room.place}"
    return ""


def sizes_agree(candidate: Candidate, other: Candidate) -> bool:
    named, other_named = candidate.identity.named_parameters, other.identity.named_parameters
    if named and other_named:
        return named == other_named
    smaller, larger = sorted((candidate.parameters, other.parameters))
    return not smaller or larger - smaller <= SAME_SIZE_MARGIN * larger


def is_same_model(candidate: Candidate, other: Candidate) -> bool:
    own, others = candidate.identity, other.identity
    architectures_differ = own.architecture and others.architecture and own.architecture != others.architecture
    named_alike = bool(own.base_name) and (own.base_name, own.active_size) == (others.base_name, others.active_size)
    return named_alike and not architectures_differ and sizes_agree(candidate, other)


def better_quant_of(candidate: Candidate, candidates: list[Candidate], room: Room) -> Candidate | None:
    most_loss = candidate.loss - SAME_LOSS
    if fit_of(candidate, room) == PARTLY:
        most_loss = max(most_loss, NOTICEABLE_LOSS)
    better = [other for other in candidates if is_same_model(candidate, other) and other.loss < most_loss
              and fit_of(other, room) == FITS]
    return min(better, key=lambda other: other.loss, default=None)


def why_a_copy_is_better(better: Candidate, candidate: Candidate, room: Room) -> str:
    if better.loss < candidate.loss:
        return f"{better.name} is the same model with less quantisation loss, and it fits"
    return f"{better.name} is the same model and fits wholly {room.place}"


def best_of_equals(candidates: list[Candidate]) -> dict[float, float]:
    best_equal = {}
    best = float("inf")
    for quality in sorted({candidate.expected_quality for candidate in candidates}, reverse=True):
        if quality < EQUAL_QUALITY_SHARE * best:
            best = quality
        best_equal[quality] = best
    return best_equal


def ranked(candidates: list[Candidate], room: Room) -> list[Candidate]:
    best = max((candidate.expected_quality for candidate in candidates), default=0)
    judged = {passes: best_of_equals([candidate for candidate in candidates if candidate.passes_checks == passes])
              for passes in (True, False)}

    def order(candidate: Candidate) -> tuple:
        large_enough = candidate.expected_quality >= LARGE_ENOUGH_SHARE * best
        proven_on_a_weak_machine = room.is_weak and candidate.passes_checks
        by_quality = (0.0, False) if room.is_weak else (-judged[candidate.passes_checks][candidate.expected_quality],
                                                        fit_of(candidate, room) == PARTLY)
        return (candidate.size_unknown, not (large_enough or proven_on_a_weak_machine), not candidate.passes_checks,
                *by_quality, candidate.read_mb, candidate.weights_mb, not candidate.installed, candidate.name)
    return sorted(candidates, key=order)


def reason_for(candidate: Candidate, room: Room) -> str:
    if candidate.size_unknown:
        return "size unknown: its name marks a mixture of experts without its total size, so whether it fits is unknown"
    parts = [f"it needs {candidate.needed_mb} MiB of the {room.usable_mb} MiB usable {room.place}"]
    if fit_of(candidate, room) == PARTLY:
        parts = [f"its experts can sit in processor memory and the rest fits in the {room.usable_mb} MiB usable {room.place}"]
    if candidate.sparse:
        parts.append(f"it is sparse and reads about {candidate.read_mb} of its {candidate.weights_mb} MiB for each token")
    else:
        parts.append(f"it reads {candidate.read_mb} MiB for each token")
    parts.append(f"it passed {candidate.checks[0]} of {candidate.checks[1]} code checks" if candidate.checks
                 else "no check of it was measured")
    if candidate.estimated:
        parts.append("its size is estimated from its name")
    return "; ".join(parts)


def described(candidate: Candidate, room: Room) -> dict:
    checks = {"passed": candidate.checks[0], "cases": candidate.checks[1]} if candidate.checks else None
    sizes = {"parameters": candidate.parameters, "size_mb": candidate.weights_mb, "read_per_token_mb": candidate.read_mb,
             "memory_needed_mb": candidate.needed_mb}
    return {"model": candidate.name, **candidate.naming, "installed": candidate.installed,
            "pull": None if candidate.installed else candidate.name, "sparse": candidate.sparse,
            **(dict.fromkeys(sizes) if candidate.size_unknown else sizes), "size_unknown": candidate.size_unknown,
            "context_length": candidate.context, "fits": fit_of(candidate, room),
            "estimated": candidate.estimated, "checks": checks, "measured_tokens_per_second": candidate.speed,
            "why": reason_for(candidate, room)}


def answer_for(candidates: list[Candidate], left_out: list[dict], room: Room) -> dict:
    if room.usable_mb is None:
        refused = [{"model": candidate.name, "why": "free memory could not be read"} for candidate in candidates]
        return {"suggested": None, "why": "free memory could not be read, so the engine can't tell what fits", "models": [],
                "left_out": left_out + refused}
    refused = [{"model": candidate.name, "why": refusal(candidate, room)} for candidate in candidates if refusal(candidate, room)]
    fitting = [candidate for candidate in candidates if not refusal(candidate, room)]
    better_quants = [(candidate, better_quant_of(candidate, fitting, room)) for candidate in fitting]
    refused += [{"model": candidate.name, "why": why_a_copy_is_better(better, candidate, room)}
                for candidate, better in better_quants if better]
    entries = [described(candidate, room)
               for candidate in ranked([candidate for candidate, better in better_quants if not better], room)]
    suggested = next((entry for entry in entries if not entry["size_unknown"]), None)
    if suggested is None:
        why = f"no model the engine knows the size of fits in the {room.usable_mb} MiB usable {room.place}"
    else:
        aim = ("the fastest that passes the checks, or else the fastest of the larger ones that fit" if room.is_weak
               else "the best expected quality among the models that fit, those that pass the checks first")
        why = f"{suggested['model']} comes first as {aim}: {suggested['why']}"
    return {"suggested": suggested, "why": why, "models": entries, "left_out": left_out + refused}


def code_checks(engine, report: dict, model_name: str) -> tuple | None:
    for key, result in report.items():
        head, _, name = str(key).partition(":")
        if head != "code" or not isinstance(result, dict) or engine.resolved_name(name) != model_name:
            continue
        passed, cases = result.get("passed"), result.get("cases")
        if type(passed) is int and type(cases) is int and 0 <= passed <= cases and cases > 0:
            return passed, cases
    return None


def typical_cache_mb(engine, context: int) -> int:
    return TYPICAL_SHAPE.megabytes(context, engine.config.kv_cache_type)


def expert_share_read(info) -> float:
    count, used = info.arch_number("expert_count"), info.arch_number("expert_used_count")
    return used / count if 0 < used <= count else 1.0


def parameters_named(size: str) -> int:
    return whole_number(float(size[:-1]) * UNIT[size[-1]]) if size else 0


def without_owner(name: str) -> str:
    found = OWNER_PREFIX.match(name)
    if found:
        prefix = found.group(1)
        describes_the_model = SIZE.search(prefix) or family_in(prefix) or prefix in ROLE_WORDS
        name = name if describes_the_model else name[found.end():]
    return name.removeprefix(FAMILY_OWNER_PREFIX)


def identity_of(name: str, quant: str, architecture: str = "") -> Identity:
    model_name = name.rpartition("/")[2].lower().replace(":", "-").replace(" ", "-")
    model_name = without_owner(FORMAT_TOKEN.sub("", model_name))
    size, active = size_of("", [model_name], 0)
    left_out = {"latest", quant_short(quant)}
    parts = [part for part in name_parts(ACTIVE.sub("", SIZE.sub("", model_name, count=1))) if part not in left_out]
    words = BETWEEN_NUMBERS.sub(".", "-".join(parts)).replace("-", "")
    return Identity(words, parameters_named(size), active_size_of(active, [model_name]), architecture)


def name_in_file(metadata: dict) -> str:
    name, basename = text_of(metadata.get("general.name")), text_of(metadata.get("general.basename"))
    if SIZE.search(name) or not basename:
        return name
    described = [basename, *(text_of(metadata.get(f"general.{key}")) for key in ("size_label", "finetune", "version"))]
    return "-".join(part for part in described if part)


def installed_identity(model, quant: str) -> Identity:
    architecture = model.gguf.architecture.lower()
    name = text_of(installed_source_of(model.manifest)) or name_in_file(model.gguf.metadata)
    says_family_and_size = family_in(model.name) and SIZE.search(model.name)
    if not name and says_family_and_size:
        name = model.name
    return identity_of(name or architecture, quant, architecture)


def loss_in_file(info, quant: str, weights: int) -> float:
    bits = weights * 8 / max(info.parameter_count, 1)
    return ranked_loss(FORMATS.get(quant) or Format(min(bits, MOST_BITS_JUDGED)))


def installed_candidate(engine, model, asked: int | None, report: dict, kind: str) -> Candidate:
    settings = engine.config.settings_for(model.name, engine.resolved_name)
    context, cache_mb, shape_unknown = context_cost(engine, [model], settings, asked)
    beside = typical_cache_mb(engine, context) if shape_unknown else cache_mb
    if model.projector_path:
        beside += model.projector_path.stat().st_size // gpu.MIB + VISION_BUFFER_MB
    weights, experts = model.model_path.stat().st_size, model.gguf.expert_bytes
    read = weights - experts + experts * expert_share_read(model.gguf)
    quant = quant_of([], model.gguf.metadata.get("general.file_type"))
    return Candidate(name=model.name, parameters=model.gguf.parameter_count, weights_mb=weights // gpu.MIB,
                     read_mb=int(read) // gpu.MIB, beside_mb=beside, context=context, sparse=read < weights,
                     kept_on_card_mb=(weights - experts) // gpu.MIB, checks=code_checks(engine, report, model.name),
                     speed=bench_rate(engine, report, model.name, kind), naming=engine.naming_of(model),
                     loss=loss_in_file(model.gguf, quant, weights), identity=installed_identity(model, quant))


def listed_candidate(engine, name: str, source: str, asked: int | None) -> Candidate | None:
    repo, tag = repo_name(source), parse_name(source).tag
    size, active = size_of("", [repo, tag], 0)
    quant = quant_of([tag, repo], None) or DEFAULT_QUANT
    known = FORMATS.get(quant)
    active_billions = active_size_of(active, [repo])
    is_sparse = bool(active_billions) or any(EXPERTS.search(text) for text in (name, repo, tag))
    if known is None or not (size or is_sparse):
        return None
    context = asked or int(engine.config.default_ctx)
    naming = {"restricted": True} if engine.is_listed_name_restricted(name, source) else {}
    if is_sparse and not (size and active_billions):
        return Candidate(name=name, parameters=0, weights_mb=0, read_mb=0, beside_mb=0, context=context, sparse=True,
                         installed=False, naming=naming, loss=ranked_loss(known), identity=identity_of(source, quant),
                         size_unknown=True)
    parameters = parameters_named(size)
    if not parameters:
        return None
    read_parameters = min(parameters, int(float(active_billions) * BILLION)) if active_billions else parameters
    read_mb = int(read_parameters * known.bits / 8) // gpu.MIB
    return Candidate(name=name, parameters=parameters, weights_mb=int(parameters * known.bits / 8) // gpu.MIB, read_mb=read_mb,
                     beside_mb=typical_cache_mb(engine, context), context=context, sparse=read_parameters < parameters,
                     kept_on_card_mb=read_mb, installed=False, estimated=True, naming=naming,
                     loss=ranked_loss(known), identity=identity_of(source, quant))


def installed_candidates(engine, asked: int | None, report: dict, kind: str) -> tuple[list, list]:
    found, left_out = [], []
    for model in engine.listed_models():
        if model.is_embedding:
            continue
        if not model.runnable:
            left_out.append({"model": model.name, "why": model.unrunnable_reason})
            continue
        try:
            found.append(installed_candidate(engine, model, asked, report, kind))
        except OSError as error:
            left_out.append({"model": model.name, "why": f"its file could not be read ({error.strerror})"})
    return found, left_out


def listed_candidates(engine, asked: int | None) -> tuple[list, list]:
    found, left_out = [], []
    for name, short in engine.puller.short_names.items():
        if engine.is_internal_name(name) or engine.is_installed(engine.resolved_name(name)):
            continue
        if NOT_A_CHAT_MODEL_WORDS & {word.lower() for word in WORD.findall(repo_name(short.source))}:
            continue
        candidate = listed_candidate(engine, name, short.source, asked)
        if candidate is None:
            left_out.append({"model": name, "why": "its name does not say how large it is or in which format"})
        else:
            found.append(candidate)
    return found, left_out


def room_on(engine, cpu_only: bool) -> Room:
    pool = engine.pool
    reading = pool.free_memory_for("", {}, cpu_only)
    if cpu_only:
        ram = reading.ram_free_mb
        return Room("in processor memory", None if ram is None else usable_ram_mb(ram))
    overhead = engine.config.load_overhead_mb
    if engine.hardware.kind == INTEGRATED and not pool.backend.shares_memory_with_the_processor:
        ram = pool.ram()
        if ram is None:
            return Room("by the integrated graphics", None)
        set_aside = gpu_usable_mb(reading, 0) if reading else 0
        budget = engine.config.vram_budget_mb if reading is None else reading.gpu_cap_mb
        return Room("by the integrated graphics", max(0, min(set_aside + usable_ram_mb(ram), budget) - overhead))
    if reading is None or not reading.gpu_free_mb:
        return Room("on the card", None)
    usable = gpu_usable_mb(reading, overhead)
    spill = 0 if reading.ram_free_mb is None else usable_ram_mb(reading.ram_free_mb)
    return Room("on the card", usable, spill, is_weak=usable < WEAK_CARD_MB)


def suggest(engine, request: dict) -> dict:
    asked = asked_context(request.get("num_ctx"))
    backend = engine.pool.backend
    cpu_only = request.get("num_gpu") == 0 or backend.name == CPU
    kind = PROCESSOR if cpu_only else CARD
    room = room_on(engine, cpu_only)
    installed, unusable = installed_candidates(engine, asked, bench_report(engine.config.bench_report), kind)
    listed, unsized = listed_candidates(engine, asked)
    answer = answer_for(installed + listed, unusable + unsized, room)
    return {"device": kind, "device_kind": engine.hardware.kind, "backend": backend.name, "advice": engine.hardware.advice,
            "usable_mb": room.usable_mb, "weak_machine": room.is_weak, **answer, "notes": [SPEED_NOTE]}
