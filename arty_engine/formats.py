import re
from dataclasses import dataclass

from .processor import AMX, AVX2, AVX512, DOTPROD

CARD, PROCESSOR = "card", "processor"
FITS, PARTLY, TOO_BIG, UNKNOWN_FIT = "fits", "partly", "too big", "unknown"
NATIVE_FP4_FORMATS = frozenset({"MXFP4", "NVFP4"})
NO_CUDA_KERNEL_FORMATS = frozenset({"TQ1_0", "TQ2_0"})
CUDA_KERNEL_BACKENDS = ("cuda", "rocm")
REFERENCE_PARAMETERS = 8.03e9
GIB_BYTES = 1024 ** 3
SAME_LOSS = 0.01
VERY_SMALL_LOSS = 0.06
SMALL_LOSS = 0.2
NOTICEABLE_LOSS = 0.7
FEWEST_USABLE_BITS = 2.0
ENOUGH_BITS = 3.5
SQUEEZED_TO_TWO_BITS = ("IQ2_XXS", "IQ2_XS", "IQ2_S")
UNMEASURED_RANK = "ranked first by bits per weight (the runtime publishes no quality figure for its format)"
FORMAT_TOKEN = re.compile(r"(?<![a-z0-9])(?:p?i?t?q\d+(?:_[a-z0-9]+)*|bf16|f16|f32|f8_e4m3|mxfp4(?:_moe)?|nvfp4)(?![a-z0-9])", re.I)


def bits_of(gib_at_8b: float) -> float:
    return gib_at_8b * GIB_BYTES * 8 / REFERENCE_PARAMETERS


@dataclass(frozen=True)
class Format:
    bits: float
    loss: float | None = None
    measured_on: str = "Llama-3-8B"
    fast_on: frozenset = frozenset()


def row(bits: float, loss: float | None = None, *fast_on: str, measured_on: str = "Llama-3-8B") -> Format:
    return Format(bits, loss, measured_on, frozenset(fast_on))


FORMATS = {
    "F32": row(32.0, 0.0, measured_on=""),
    "F16": row(16.0, 0.0020, measured_on="Mistral-7B"),
    "BF16": row(16.0, -0.0050, measured_on="Mistral-7B"),
    "Q8_0": row(bits_of(7.96), 0.0026, AMX, DOTPROD),
    "Q6_K": row(bits_of(6.14), 0.0217, AMX, DOTPROD),
    "Q5_K_M": row(bits_of(5.33), 0.0569, AMX, DOTPROD),
    "Q5_K_S": row(bits_of(5.21), 0.1049, AMX, DOTPROD),
    "Q5_1": row(bits_of(5.65), 0.1062),
    "Q5_0": row(bits_of(5.21), 0.1316),
    "Q4_K_M": row(bits_of(4.58), 0.1754, AVX2, AMX, DOTPROD),
    "Q4_K_S": row(bits_of(4.37), 0.2689, AVX2, AMX, DOTPROD),
    "Q4_1": row(bits_of(4.78), 0.4511, AMX),
    "Q4_0": row(bits_of(4.34), 0.4685, AVX2, AMX, DOTPROD),
    "Q3_K_L": row(bits_of(4.03), 0.5562),
    "Q3_K_M": row(bits_of(3.74), 0.6569),
    "Q3_K_S": row(bits_of(3.41), 1.6321),
    "Q2_K_S": row(bits_of(2.96), 3.1836, AVX512),
    "Q2_K": row(bits_of(2.96), 3.5199, AVX512),
    "IQ4_NL": row(4.50, None, AVX2, DOTPROD),
    "IQ4_XS": row(4.25, None, AMX),
    "IQ3_M": row(3.66),
    "IQ3_S": row(3.44),
    "IQ3_XS": row(3.3),
    "IQ3_XXS": row(3.06),
    "IQ2_M": row(2.7),
    "IQ2_S": row(2.5),
    "IQ2_XS": row(2.31),
    "IQ2_XXS": row(2.06),
    "IQ1_M": row(1.75),
    "IQ1_S": row(1.56),
    "Q2_0": row(2.25),
    "Q1_0": row(1.125, None, DOTPROD),
    "TQ2_0": row(2.06),
    "TQ1_0": row(1.69),
    "MXFP4": row(4.25, None, AVX2, DOTPROD),
    "NVFP4": row(4.5),
}
SAME_FORMAT = {"MXFP4_MOE": "MXFP4"}


@dataclass(frozen=True)
class Offer:
    file: str
    size_mb: int | None
    token: str = ""
    parts: int = 1
    pull: str = ""
    problem: str = ""
    measured: str = ""
    helper: bool = False

    @property
    def name(self) -> str:
        upper = self.token.upper()
        return SAME_FORMAT.get(upper, upper)

    @property
    def known(self) -> Format | None:
        return FORMATS.get(self.name)


@dataclass(frozen=True)
class Hardware:
    kind: str
    backend: str = ""
    native_fp4: bool = False
    no_fp4_reason: str = ""
    features: frozenset = frozenset()
    usable_mb: int | None = None
    spill_mb: int | None = None
    needed_beside_weights_mb: int = 0
    description: str = ""

    @property
    def place(self) -> str:
        return "on the card" if self.kind == CARD else "in processor memory"


def format_token(file_name: str) -> str:
    found = FORMAT_TOKEN.findall(file_name.rsplit("/", 1)[-1])
    return found[-1] if found else ""


def ranked_loss(known: Format) -> float:
    if known.loss is not None:
        return known.loss
    measured = [entry for entry in FORMATS.values() if entry.loss is not None]
    no_bigger = [entry for entry in measured if entry.bits <= known.bits]
    if not no_bigger:
        fewest = min(entry.bits for entry in measured)
        return max(entry.loss for entry in measured if entry.bits == fewest) * fewest / known.bits
    below = min(no_bigger, key=lambda entry: entry.loss)
    above = min((entry for entry in measured if entry.bits > known.bits and entry.loss < below.loss), key=lambda entry: entry.bits)
    return below.loss + (above.loss - below.loss) * (known.bits - below.bits) / (above.bits - below.bits)


def quality_words(known: Format | None) -> str:
    if known is None:
        return "unknown: the engine does not know this format"
    if known.loss is None:
        return f"not measured: the runtime publishes no quality figure for this format (about {known.bits:.2f} bits per weight)"
    if not known.measured_on:
        return "none: these are the full weights"
    words = ("practically none" if known.loss <= SAME_LOSS else "very small" if known.loss <= VERY_SMALL_LOSS
             else "small" if known.loss <= SMALL_LOSS else "noticeable" if known.loss <= NOTICEABLE_LOSS else "large")
    return (f"{words} (the runtime's quantisation tool lists {known.loss:+.4f} perplexity on {known.measured_on}, "
            "where 0 is the unquantised model)")


def refusal(offer: Offer, hardware: Hardware) -> str:
    if offer.problem:
        return offer.problem
    if offer.known is None:
        return "the engine does not know this format, so it is never recommended"
    if hardware.kind == CARD and offer.name in NO_CUDA_KERNEL_FORMATS and hardware.backend in CUDA_KERNEL_BACKENDS:
        return "the runtime has no card kernel for this ternary format, so it would run on the processor"
    return ""


def fit(offer: Offer, hardware: Hardware) -> str:
    if hardware.usable_mb is None or offer.size_mb is None:
        return UNKNOWN_FIT
    needed = offer.size_mb + hardware.needed_beside_weights_mb
    if needed <= hardware.usable_mb:
        return FITS
    if hardware.spill_mb is not None and needed <= hardware.usable_mb + hardware.spill_mb:
        return PARTLY
    return TOO_BIG


def is_fast(offer: Offer, hardware: Hardware) -> bool:
    return bool(offer.known and offer.known.fast_on & hardware.features)


def speed_words(offer: Offer, hardware: Hardware) -> str:
    if offer.measured:
        return offer.measured
    if offer.known is None:
        return "unknown"
    if hardware.kind == CARD:
        if refusal(offer, hardware) and not offer.problem:
            return "expected slow: the card has no fast path for this format"
        if fit(offer, hardware) == PARTLY:
            return "expected much slower than a file that fits: part of it runs on the processor"
        if offer.name in NATIVE_FP4_FORMATS and hardware.native_fp4:
            return "expected: uses the card's FP4 instructions"
        missed = f", without the FP4 speed-up: {hardware.no_fp4_reason}" if offer.name in NATIVE_FP4_FORMATS else ""
        return f"expected: the runtime has a card kernel for this format{missed}"
    if not hardware.features:
        return "unknown: the processor's instructions could not be read"
    if is_fast(offer, hardware):
        used = ", ".join(sorted(offer.known.fast_on & hardware.features))
        return f"expected fast: the runtime has a reordered or matrix kernel for this format with {used}"
    return "expected slower than a format with a reordered or matrix kernel for this processor"


def preferred(offers: list, hardware: Hardware) -> list:
    if hardware.kind != PROCESSOR:
        return offers
    fast = [offer for offer in offers if is_fast(offer, hardware) and ranked_loss(offer.known) <= NOTICEABLE_LOSS]
    return fast or offers


def smallest_of_the_best(offers: list) -> Offer:
    best = min(ranked_loss(offer.known) for offer in offers)
    close = [offer for offer in offers if ranked_loss(offer.known) <= best + SAME_LOSS]
    return min(close, key=lambda offer: (offer.size_mb, ranked_loss(offer.known)))


def smallest_acceptable(offers: list) -> Offer:
    acceptable = [offer for offer in offers if ranked_loss(offer.known) <= SMALL_LOSS]
    if acceptable:
        return min(acceptable, key=lambda offer: offer.size_mb)
    return smallest_of_the_best(offers)


def loses_much(offer: Offer) -> bool:
    return offer.known.loss is not None and offer.known.loss > NOTICEABLE_LOSS


def loses_little_enough(offer: Offer) -> bool:
    return offer.known.loss is not None and offer.known.loss <= NOTICEABLE_LOSS


def has_too_few_bits(offer: Offer) -> bool:
    return offer.known.bits < FEWEST_USABLE_BITS or offer.name in SQUEEZED_TO_TWO_BITS


def better_than(chosen: Offer, partly: list) -> list:
    if has_too_few_bits(chosen):
        return [offer for offer in partly if offer.known.bits >= ENOUGH_BITS]
    return [offer for offer in partly if loses_little_enough(offer)] if loses_much(chosen) else []


def warning_words(chosen: Offer) -> str:
    if has_too_few_bits(chosen):
        return (f"; warning: {chosen.name} keeps only about {chosen.known.bits:.2f} bits per weight, so its answers will be much "
                "worse than the full model's")
    return "; warning: this file loses a large amount of quality" if loses_much(chosen) else ""


def recommend(offers: list, hardware: Hardware) -> tuple[Offer | None, str]:
    chosen, why = pick(offers, hardware)
    return chosen, why if chosen is None else why + warning_words(chosen)


def pick(offers: list, hardware: Hardware) -> tuple[Offer | None, str]:
    allowed = [offer for offer in offers if not refusal(offer, hardware)]
    if not allowed:
        return None, "none of the files can be recommended; each one says why"
    by_fit = {state: [offer for offer in allowed if fit(offer, hardware) == state] for state in (FITS, PARTLY, UNKNOWN_FIT)}
    if by_fit[FITS]:
        chosen = smallest_of_the_best(preferred(by_fit[FITS], hardware))
        better_partly = better_than(chosen, by_fit[PARTLY])
        if better_partly:
            lack = "keeps too few bits per weight for good answers" if has_too_few_bits(chosen) else "loses a large amount of quality"
            return smallest_acceptable(better_partly), (
                f"{chosen.name}, which fits wholly in the {hardware.usable_mb} MiB usable on the card, {lack}; this better one "
                "fits with part of it in processor memory")
        rank = "the best quality" if chosen.known.loss is not None else UNMEASURED_RANK
        return chosen, (f"{rank} among the files that fit in the {hardware.usable_mb} MiB usable {hardware.place}"
                        f"{speed_reason(chosen, hardware)}")
    if by_fit[PARTLY]:
        chosen = smallest_acceptable(preferred(by_fit[PARTLY], hardware))
        return chosen, (f"no file fits wholly in the {hardware.usable_mb} MiB usable on the card; this one fits with part "
                        "of it in processor memory")
    if by_fit[UNKNOWN_FIT]:
        chosen = smallest_acceptable(preferred(by_fit[UNKNOWN_FIT], hardware))
        rank = ("the smallest file with a small quality loss, or the best there is" if chosen.known.loss is not None
                else UNMEASURED_RANK)
        return chosen, f"free memory could not be read, so whether it fits is unknown; this is {rank}{speed_reason(chosen, hardware)}"
    smallest = min(allowed, key=lambda offer: offer.size_mb)
    return None, (f"no file fits: the smallest one that could be recommended needs "
                  f"{smallest.size_mb + hardware.needed_beside_weights_mb} MiB and {hardware.usable_mb + (hardware.spill_mb or 0)} "
                  "MiB is usable")


def speed_reason(chosen: Offer, hardware: Hardware) -> str:
    if hardware.kind == PROCESSOR and is_fast(chosen, hardware):
        return ", among the formats this processor's instructions are expected to handle fast"
    return ""


def alternatives(offers: list, chosen: Offer | None, hardware: Hardware) -> tuple[Offer | None, Offer | None]:
    if chosen is None:
        return None, None
    others = [offer for offer in offers if offer is not chosen and not refusal(offer, hardware) and offer.size_mb is not None]
    loadable = [offer for offer in others if fit(offer, hardware) != TOO_BIG]
    smaller = [offer for offer in loadable if offer.size_mb < chosen.size_mb]
    better = [offer for offer in loadable if ranked_loss(offer.known) < ranked_loss(chosen.known) - SAME_LOSS]
    return (min(smaller, key=lambda offer: (ranked_loss(offer.known), -offer.size_mb), default=None),
            min(better, key=lambda offer: offer.size_mb, default=None))


def described(offer: Offer, hardware: Hardware) -> dict:
    reason = refusal(offer, hardware)
    return {"file": offer.file, "format": offer.name or None, "size_mb": offer.size_mb, "parts": offer.parts,
            "pull": offer.pull or None, "fits": fit(offer, hardware), "quality_cost": quality_words(offer.known),
            "speed": speed_words(offer, hardware), "recommendable": not reason, "not_recommended_because": reason or None}
