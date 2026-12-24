import json
import logging
import re
import sys
from dataclasses import replace
from http import HTTPStatus
from pathlib import Path

from . import gpu, pull, remote, wsl
from .autoctx import VISION_BUFFER_MB, gpu_usable_mb, kv_shape, usable_ram_mb
from .backend import CPU, CUDA, CUDA_BUILD, Machine
from .formats import (CARD, FITS, FORMAT_TOKEN, PROCESSOR, Hardware, Offer, alternatives, described, format_token,
                      recommend)
from .gguf import GgufError
from .model_settings import context_size, run_settings, sizing_slots
from .runtime import runs_a_pinned_release
from .store import MODEL_LAYER, ModelNotFound, parse_name

log = logging.getLogger("arty-engine.advisor")

SPLIT_PART = re.compile(r"-(\d{5})-of-(\d{5})(?=\.gguf$)", re.I)
HELPER_SHARE_OF_WEIGHTS = 0.5
MOST_BITS_PER_WEIGHT = 32.0
REFERENCE_FEWEST_BITS = 4.0
UNMARKED_FILE_BITS = 16.0
MOST_FILE_BYTES = 1024 ** 4
NAME_SEPARATORS = re.compile(r"[-_]+|(?<!\d)\.|\.(?!\d)")
PACKAGING_WORDS = frozenset({"", "gguf", "ud", "imat", "i1"})
FULL_PRECISION_WORD = re.compile(r"(?<![a-z0-9])fp(?:16|32)(?![a-z0-9])")
FIRST_CUDA_WITH_FP4 = (12, 8)
NATIVE_FP4_COMPUTE_MAJOR = 12
MIB = gpu.MIB


class AdviceError(RuntimeError):
    def __init__(self, message: str, status: int = HTTPStatus.BAD_REQUEST):
        super().__init__(message)
        self.status = int(status)


def installed_model(engine, name: str):
    try:
        return engine.store.get(engine.resolved_name(name))
    except (ModelNotFound, GgufError, OSError, ValueError, RecursionError):
        return None


def repo_of(engine, name: str):
    try:
        parsed = parse_name(name)
    except ModelNotFound as error:
        raise AdviceError(str(error)) from error
    if parsed.host in pull.HF_HOSTS:
        return parsed
    short = engine.puller.short_names.get(parsed.display)
    model = installed_model(engine, name)
    recorded = pull.installed_source_of(model.manifest) if model else None
    source = recorded or (short.source if short else None)
    if not source:
        raise AdviceError(f"{parsed.display} has no Hugging Face source the engine knows; name the model as hf.co/<owner>/<repo>",
                          HTTPStatus.NOT_FOUND)
    return parse_name(source)


def repo_key(name) -> tuple[str, str]:
    return name.namespace.lower(), name.model.lower()


def installed_from(engine, repo) -> dict:
    found = {}
    for model in engine.store.models():
        source = pull.installed_source_of(model.manifest)
        try:
            parsed = parse_name(source) if source else None
        except ModelNotFound:
            continue
        if parsed is None or parsed.host not in pull.HF_HOSTS or repo_key(parsed) != repo_key(repo):
            continue
        for layer in model.manifest.get("layers", []):
            if layer.get("mediaType") == MODEL_LAYER and layer.get("from"):
                found[layer["from"]] = model
    return found


def listed_size(entry: dict) -> int | None:
    size = (entry.get("lfs") or {}).get("size") or entry.get("size")
    if isinstance(size, bool) or not isinstance(size, int) or not 0 < size <= MOST_FILE_BYTES:
        return None
    return size


def pulled_by(siblings: list, token: str) -> str:
    try:
        chosen, _ = pull.choose_hf_files(siblings, token)
    except pull.PullError:
        return ""
    return chosen["rfilename"]


def single_offer(siblings: list, entry: dict, repo_name: str) -> Offer:
    file = entry["rfilename"]
    token = format_token(file)
    size = listed_size(entry)
    offer = Offer(file, None if size is None else size // MIB, token)
    if size is None:
        return replace(offer, problem="the file list gives no size for it, or one that can't be right")
    if not token:
        return offer
    if pulled_by(siblings, token) != file:
        return replace(offer, problem="a pull by this format's name takes another file, so it can't be picked")
    return replace(offer, pull=f"{repo_name}:{token}")


def split_offer(stem: str, entries: list) -> Offer:
    parts = sorted(entries, key=lambda entry: entry["rfilename"])
    expected = int(SPLIT_PART.search(parts[0]["rfilename"]).group(2))
    sizes = [listed_size(entry) for entry in parts]
    total = None if None in sizes or len(parts) != expected else sum(sizes) // MIB
    missing = "" if len(parts) == expected else f", and only {len(parts)} of them are listed"
    return Offer(stem, total, format_token(stem), parts=expected,
                 problem=f"split into {expected} files{missing}, which the engine can't pull yet")


def seeming_split_mb(entries: list) -> int:
    expected = int(SPLIT_PART.search(entries[0]["rfilename"]).group(2))
    sizes = [size for size in map(listed_size, entries) if size is not None]
    return sum(sizes) * expected // len(sizes) // MIB if sizes else 0


def offers_in(siblings: list, repo_name: str) -> tuple[list, int]:
    ggufs = [entry for entry in siblings if entry.get("rfilename", "").lower().endswith(".gguf")]
    projectors = [entry for entry in ggufs if "mmproj" in entry["rfilename"].lower()]
    models = [entry for entry in ggufs if entry not in projectors]
    split = {}
    offers = []
    for entry in models:
        if SPLIT_PART.search(entry["rfilename"]):
            split.setdefault(SPLIT_PART.sub("", entry["rfilename"]), []).append(entry)
        else:
            offers.append(single_offer(siblings, entry, repo_name))
    offers += [split_offer(stem, entries) for stem, entries in split.items()]
    split_mb = {stem: seeming_split_mb(entries) for stem, entries in split.items()}
    return marked_helpers(offers, split_mb, repo_name), projector_mb(siblings, projectors)


def weights_of(offer: Offer, fewest_bits: float = 0.0) -> float:
    return offer.size_mb / max(offer.known.bits if offer.known else MOST_BITS_PER_WEIGHT, fewest_bits)


def name_parts(name: str) -> list[str]:
    without_format = FORMAT_TOKEN.sub("", name.rsplit("/", 1)[-1].lower().removesuffix(".gguf"))
    return [part for part in NAME_SEPARATORS.split(FULL_PRECISION_WORD.sub("", without_format)) if part not in PACKAGING_WORDS]


def name_words(name: str) -> frozenset:
    return frozenset(name_parts(name))


def seeming_weights(offer: Offer, split_mb: dict) -> float:
    digits = re.search(r"\d+", offer.token)
    named_bits = float(digits.group()) if digits else UNMARKED_FILE_BITS
    bits = offer.known.bits if offer.known else min(named_bits, UNMARKED_FILE_BITS)
    return split_mb.get(offer.file, offer.size_mb or 0) / max(bits, REFERENCE_FEWEST_BITS)


def unjudged_main(offers: list, split_mb: dict, some_names_are_plain: bool) -> Offer | None:
    def weights(offer):
        return seeming_weights(offer, split_mb)

    plain = [offer for offer in offers if not (some_names_are_plain and pull.HELPER_NAME.search(offer.file))]
    most_judged = max((weights(offer) for offer in plain if offer.known and offer.size_mb is not None), default=0)
    unjudged = [offer for offer in plain if offer.known is None or offer.size_mb is None]
    heavy = [offer for offer in unjudged if most_judged < HELPER_SHARE_OF_WEIGHTS * weights(offer)]
    without_size = [offer for offer in unjudged if offer.known and not weights(offer)]
    return max(heavy, key=weights, default=next(iter(without_size), None))


def is_named_like_the_model(offer: Offer, main: Offer, repo_name: str) -> bool:
    own, others, wanted = name_words(offer.file), name_words(main.file), name_words(repo_name)
    return own <= others or (wanted <= own and not wanted <= others)


def doubt_reason(offer: Offer, main: Offer | None, repo_name: str) -> str:
    if main is None or offer.problem or offer.known is None or is_named_like_the_model(offer, main, repo_name):
        return ""
    lack = "has a format the engine does not know" if main.known is None else "misses a part or a size"
    return (f"{main.file} looks like the model and {lack}, and this file is not named like it, so the engine can't tell "
            "whether this is a helper file")


def heaviest_by_name(offers: list) -> dict:
    heaviest = {}
    for offer in offers:
        if offer.size_mb is not None:
            words = name_words(offer.file)
            floored, true = heaviest.get(words, (0, 0))
            heaviest[words] = max(floored, weights_of(offer, REFERENCE_FEWEST_BITS)), max(true, weights_of(offer))
    return heaviest


def most_weights_beside(offer: Offer, heaviest: dict) -> float:
    own = name_words(offer.file)
    return max((floored if own <= words or words <= own else true for words, (floored, true) in heaviest.items()), default=0)


def helper_reason(offer: Offer, most_weights: float, some_names_are_plain: bool) -> str:
    if offer.known and offer.size_mb is not None and weights_of(offer) < HELPER_SHARE_OF_WEIGHTS * most_weights:
        return (f"it holds about {weights_of(offer) / most_weights:.0%} as many weights as the largest model file listed, so it "
                "looks like a helper file (such as a draft model) or another model")
    if some_names_are_plain and pull.HELPER_NAME.search(offer.file):
        return "its name marks it as a helper file (such as a draft model), so the engine can't be sure it is the model"
    return ""


def marked_helpers(offers: list, split_mb: dict, repo_name: str) -> list:
    some_names_are_plain = any(not pull.HELPER_NAME.search(offer.file) for offer in offers)
    main = unjudged_main(offers, split_mb, some_names_are_plain)
    heaviest = heaviest_by_name(offers)
    marked = []
    for offer in offers:
        reason = (helper_reason(offer, most_weights_beside(offer, heaviest), some_names_are_plain)
                  or doubt_reason(offer, main, repo_name))
        marked.append(replace(offer, problem=reason, helper=True) if reason else offer)
    return marked


def projector_mb(siblings: list, projectors: list) -> int:
    if not projectors:
        return 0
    for preference in pull.PROJECTOR_PREFERENCE:
        for entry in projectors:
            if pull.names_quant(entry["rfilename"], preference):
                return (listed_size(entry) or 0) // MIB
    return 0


def card_has_native_fp4(engine) -> tuple[bool, str]:
    backend = engine.pool.backend
    if backend.name != CUDA:
        return False, "the runtime uses FP4 instructions only on NVIDIA cards with the CUDA runtime"
    capabilities = gpu.nvidia_compute_capabilities()
    if not capabilities:
        return False, "the card's generation could not be read"
    if any(major != NATIVE_FP4_COMPUTE_MAJOR for major, _ in capabilities):
        listed = ", ".join(sorted({f"{major}.{minor}" for major, minor in capabilities}))
        return False, f"not every card here has FP4 instructions the runtime uses (compute capability {listed})"
    built = CUDA_BUILD.search(Path(backend.runner_binary).resolve().parent.name)
    if not built or not runs_a_pinned_release(backend.runner_binary):
        return False, "the runtime build in use is not one known to carry FP4 instructions"
    if (int(built.group(1)), int(built.group(2))) < FIRST_CUDA_WITH_FP4:
        return False, f"the runtime build is for CUDA {built.group(1)}.{built.group(2)}, which can't use FP4 instructions"
    return True, ""


def card_label(engine) -> str:
    backend = engine.pool.backend.name
    if backend == CUDA:
        names = gpu.nvidia_names()
        found = gpu.nvidia_compute_capabilities()
        listed = ", ".join(f"{name} (compute capability {major}.{minor})" for name, (major, minor) in zip(names, found))
        return listed or ", ".join(names) or "a graphics card whose name could not be read"
    if gpu.reads_through_wsl(backend):
        listed = ", ".join(f"{card.name}, {card.target}" for card in wsl.cards())
        return f"an {wsl.LABEL} on the {backend} runtime{f' ({listed})' if listed else ''}"
    targets = ", ".join(Machine().gfx_targets())
    return f"a graphics card on the {backend} runtime{f' ({targets})' if targets else ''}"


def features_of(processor) -> frozenset:
    return frozenset(name for name, present in processor.instruction_sets if present)


def hardware_of(engine, name: str, settings: dict, cpu_only: bool, beside_mb: int) -> Hardware:
    pool = engine.pool
    cpu_only = cpu_only or pool.backend.name == CPU
    reading = pool.free_memory_for(name, settings, cpu_only)
    ram = None if reading is None or reading.ram_free_mb is None else usable_ram_mb(reading.ram_free_mb)
    if cpu_only:
        features = features_of(pool.processor)
        listed = ", ".join(sorted(features)) or "instructions not read"
        return Hardware(PROCESSOR, pool.backend.name, features=features, usable_mb=ram,
                        needed_beside_weights_mb=beside_mb, description=f"the processor ({listed})")
    native, reason = card_has_native_fp4(engine)
    readable = reading is not None and bool(reading.gpu_free_mb)
    cards = len(reading.gpu_free_mb) if readable else 1
    usable = gpu_usable_mb(reading, 0) if readable else None
    return Hardware(CARD, pool.backend.name, native_fp4=native, no_fp4_reason=reason, features=features_of(pool.processor),
                    usable_mb=usable, spill_mb=ram,
                    needed_beside_weights_mb=beside_mb + engine.config.load_overhead_mb * cards, description=card_label(engine))


def context_cost(engine, models: list, settings: dict, asked: int | None) -> tuple[int, int, str]:
    ctx = asked or settings.get("ctx") or int(engine.config.default_ctx)
    ctx = min(ctx, settings.get("max_ctx") or ctx)
    model = next((found for found in models if not kv_shape(found.gguf).is_unknown), None)
    if model is None:
        return ctx, 0, ("the memory the context takes is not counted: no file of this model is installed, so its shape "
                        "is not known")
    if model.context_length:
        ctx = min(ctx, model.context_length)
    run = run_settings(settings)
    shape = kv_shape(model.gguf, sizing_slots(run.get("parallel", engine.config.parallel)), run.get("ubatch", engine.config.ubatch))
    return ctx, shape.megabytes(ctx, run.get("kv_cache_type", engine.config.kv_cache_type)), ""


def bench_report(path: str) -> dict:
    if not path:
        return {}
    try:
        found = json.loads(Path(path).read_text())
    except (OSError, ValueError, RecursionError) as error:
        log.warning("the bench report %s could not be read (%s), so no speed is shown as measured", path, error)
        return {}
    return found if isinstance(found, dict) else {}


def rate_of(value) -> float | None:
    if isinstance(value, dict):
        value = value.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= sys.float_info.max:
        return None
    return float(value)


def bench_rate(engine, report: dict, model_name: str, kind: str) -> float | None:
    section = "speed" if kind == CARD else "cpu"
    for key, result in report.items():
        head, _, name = str(key).partition(":")
        if head != section or not isinstance(result, dict) or engine.resolved_name(name) != model_name:
            continue
        if kind == CARD:
            return rate_of(result.get("generate_tokens_per_second"))
        rates = [rate_of(run.get("generate_tokens_per_second")) for run in result.get("results") or []
                 if isinstance(run, dict) and run.get("asked_threads") == "engine's choice"]
        return next((rate for rate in rates if rate), None)
    return None


def with_measurements(engine, offers: list, installed: dict, kind: str) -> list:
    report = bench_report(engine.config.bench_report)
    measured = []
    for offer in offers:
        model = installed.get(offer.file)
        rate = bench_rate(engine, report, model.name, kind) if model and report else None
        if rate:
            context = report.get("num_ctx")
            at = f" at context {context}" if isinstance(context, int) else ""
            offer = replace(offer, measured=f"measured by the engine's bench: {rate:g} tokens per second generating{at}")
        measured.append(offer)
    return measured


def asked_context(value) -> int | None:
    if value is None:
        return None
    try:
        return context_size(value, "num_ctx")
    except ValueError as error:
        raise AdviceError(str(error)) from error


def listed_files(engine, repo) -> list:
    if not engine.listing_lock.acquire(blocking=False):
        raise AdviceError("another file list is being read; ask again when it is done", HTTPStatus.CONFLICT)
    try:
        return pull.hf_siblings(pull.get_json(pull.HF_API.format(repo=f"{repo.namespace}/{repo.model}"), pull.HF_SOURCE))
    except pull.PullError as error:
        raise AdviceError(str(error), error.status) from error
    finally:
        engine.listing_lock.release()


def advise(engine, request: dict) -> dict:
    name = request.get("model") or request.get("name")
    if not isinstance(name, str) or not name:
        raise AdviceError("model is required: hf.co/<owner>/<repo>, a short name or an installed model")
    if remote.is_remote_name(name):
        raise AdviceError(f"{name} comes from a remote server, which picks its own files")
    asked = asked_context(request.get("num_ctx"))
    cpu_only = request.get("num_gpu") == 0
    repo = repo_of(engine, name)
    repo_name = f"hf.co/{repo.namespace}/{repo.model}"
    offers, projector = offers_in(listed_files(engine, repo), repo_name)
    if not offers:
        raise AdviceError(f"{repo_name} lists no GGUF model file", HTTPStatus.NOT_FOUND)
    installed = installed_from(engine, repo)
    named = installed_model(engine, name)
    settings_name = named.name if named else name
    settings = engine.config.settings_for(settings_name, engine.resolved_name)
    helpers = {offer.file for offer in offers if offer.helper}
    models = ([named] if named else []) + [model for file, model in installed.items() if file not in helpers]
    ctx, cache_mb, context_note = context_cost(engine, models, settings, asked)
    beside = cache_mb + (projector + VISION_BUFFER_MB if projector else 0)
    hardware = hardware_of(engine, settings_name, settings, cpu_only, beside)
    offers = with_measurements(engine, offers, installed, hardware.kind)
    chosen, why = recommend(offers, hardware)
    smaller, better = alternatives(offers, chosen, hardware)
    notes = [context_note] if context_note else []
    if chosen is not None and hardware.kind == CARD and hardware.usable_mb is not None:
        if described(chosen, hardware)["fits"] != FITS:
            notes.append("a file that fits only partly on the card runs far slower than one that fits wholly")
    def entry(offer):
        return None if offer is None else described(offer, hardware)

    return {"model": repo_name, "device": hardware.kind, "machine": hardware.description, "context_length": ctx,
            "context_memory_mb": cache_mb if not context_note else None, "recommended": entry(chosen), "why": why,
            "smaller": entry(smaller), "better": entry(better), "files": [entry(offer) for offer in offers], "notes": notes}
