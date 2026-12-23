import re
from dataclasses import dataclass
from pathlib import PurePosixPath

from .store import FILE_TYPE_NAMES, MODEL_LAYER

FAMILY = re.compile(r"([a-z]{3,})([-_ ]?)(\d{1,2}(?:\.\d{1,2})?)(?![\d.]*\d*[bm](?![a-z]))(?!\d)(?:[-_ ]?(vl)(?![a-z]))?", re.I)
WORD_START = re.compile(r"(?:^|(?<=[-_ ]))[a-z]", re.I)
SIZE = re.compile(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)([bm])(?:-a(\d+(?:\.\d+)?)b)?(?![a-z0-9])", re.I)
ACTIVE = re.compile(r"(?<![a-z0-9])a(\d+(?:\.\d+)?)b(?![a-z0-9])", re.I)
QUANT = re.compile(r"(?<![a-z0-9])(iq\d+_[a-z]+|i?q\d+(?:_[a-z0-9]+)*|tq\d+_\d+|bf16|f16|f32|mxfp4|nvfp4)(?![a-z0-9])", re.I)
WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?", re.I)
PLAIN_WORDS = {"gguf", "instruct", "it", "chat", "model", "ud", "mtp", "ternary", "base", "qat", "hf", "meta", "text", "imatrix",
               "imat", "of", "pt", "vl", "latest", "mmproj"}
ROLE_WORDS = {"embed": "embed", "embedding": "embed", "embeddings": "embed", "reranker": "reranker", "rerank": "reranker",
              "coder": "coder", "vision": "vision", "thinking": "thinking"}
SLUG_WORDS = 4
SHORTEST_NAME_WORD = 3
MOST_EXTRA_WORDS = 3
MOST_WORD_CHARS = 24
MOST_NAME_CHARS = 64
FALLBACK_NAME = "model"
BILLION = 1_000_000_000
MILLION = 1_000_000
REPO_PART = re.compile(r"^[^/]+/[^/]+/([^:]+)")
OWNER_PART = re.compile(r"^[^/]+/([^/]+)/")
NOT_LETTER_OR_DIGIT = re.compile(r"[^a-z0-9]")


@dataclass(frozen=True)
class DerivedName:
    short: str
    label: str
    restricted: bool = False


@dataclass(frozen=True)
class Family:
    word: str
    version: str
    vision: bool
    spaced: bool

    @property
    def short(self) -> str:
        return f"{self.word}{self.version}" + ("-vl" if self.vision else "")

    @property
    def label(self) -> str:
        return f"{self.word.capitalize()}{' ' if self.spaced else ''}{self.version}" + ("-VL" if self.vision else "")


def text_of(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def repo_name(source: str) -> str:
    match = REPO_PART.match(source)
    return match.group(1) if match else ""


def owner_key(source: str) -> str:
    match = OWNER_PART.match(source)
    return NOT_LETTER_OR_DIGIT.sub("", match.group(1).lower()) if match else ""


def file_stem(file_name: str) -> str:
    name = PurePosixPath(file_name).name
    return name[:-len(".gguf")] if name.lower().endswith(".gguf") else name


def family_in(candidate: str) -> re.Match | None:
    starts = (start.start() for start in WORD_START.finditer(candidate))
    return next((match for match in (FAMILY.match(candidate, start) for start in starts) if match), None)


def family_of(candidates: list[str]) -> Family | None:
    found = [match for match in (family_in(candidate) for candidate in candidates if candidate) if match]
    dotted = next((match for match in found if "." in match.group(3)), None)
    chosen = dotted or (found[0] if found else None)
    if not chosen:
        return None
    return Family(chosen.group(1).lower(), chosen.group(3), bool(chosen.group(4)), bool(chosen.group(2)))


def number_text(value: float) -> str:
    return f"{value:.1f}".rstrip("0").rstrip(".") if value < 10 else f"{value:.0f}"


def size_of(size_label: str, candidates: list[str], parameter_count: int) -> tuple[str, str]:
    for text in [size_label, *candidates]:
        match = SIZE.search(text) if text else None
        if match:
            return f"{match.group(1)}{match.group(2)}".lower(), (match.group(3) or "")
    if parameter_count >= BILLION:
        return f"{number_text(parameter_count / BILLION)}b", ""
    if parameter_count >= MILLION:
        return f"{number_text(parameter_count / MILLION)}m", ""
    return "", ""


def active_size_of(size_active: str, candidates: list[str]) -> str:
    if size_active:
        return size_active
    match = next((found for found in (ACTIVE.search(text) for text in candidates if text) if found), None)
    return match.group(1) if match else ""


def quant_of(candidates: list[str], file_type) -> str:
    for text in candidates:
        match = QUANT.search(text) if text else None
        if match:
            return match.group(1).upper()
    named = FILE_TYPE_NAMES.get(file_type) if isinstance(file_type, int) and not isinstance(file_type, bool) else None
    return named or ""


def without_plain_zero(quant: str) -> str:
    return quant[:-len("_0")] if re.fullmatch(r"T?Q\d+_0", quant) else quant


def quant_short(quant: str) -> str:
    return without_plain_zero(quant).replace("_", "").lower()


def quant_label(quant: str) -> str:
    return without_plain_zero(quant)


def without_known_parts(text: str, family: Family | None) -> str:
    text = ACTIVE.sub(" ", SIZE.sub(" ", QUANT.sub(" ", text)))
    if family:
        text = FAMILY.sub(lambda match: " " if match.group(1).lower() == family.word else match.group(0), text)
    return text


def is_plain_word(word: str, family: Family | None, architecture: str) -> bool:
    is_number = word.replace(".", "").isdigit()
    is_family = bool(family) and (word == family.word or word == family.short)
    return is_number or is_family or word in PLAIN_WORDS or word == architecture


@dataclass
class ExtraWords:
    roles: list[str]
    restricted: list[str]
    unknown: list[str]

    @property
    def kept(self) -> list[str]:
        unmarked = [word for word in self.unknown if not any(marker in word for marker in self.restricted)]
        return (self.restricted + unmarked)[:MOST_EXTRA_WORDS]


def names_a_restricted_word(text: str, restricted_words) -> bool:
    words_seen = {word.lower() for word in WORD.findall(text)}
    return any(word.lower() in words_seen for word in restricted_words)


def extra_words(candidates: list[str], source: str, family: Family | None, architecture: str, name_words: list[str],
                restricted_words) -> ExtraWords:
    words_seen = {word.lower() for word in WORD.findall(" ".join([*candidates, source]))}
    restricted = [word.lower() for word in restricted_words if word.lower() in words_seen]
    uploader = owner_key(source)
    roles, unknown = [], []
    for candidate in candidates:
        for word in (found.lower() for found in WORD.findall(without_known_parts(candidate, family))):
            is_uploader = bool(uploader) and NOT_LETTER_OR_DIGIT.sub("", word) == uploader
            if is_plain_word(word, family, architecture) or word in name_words or is_uploader:
                continue
            role = ROLE_WORDS.get(word)
            listed = roles if role else unknown
            if (role or word) not in listed and word not in restricted:
                listed.append(role or word)
    return ExtraWords(roles, restricted, unknown)


def is_name_word(word: str, left_out: set[str]) -> bool:
    lowered = word.lower()
    too_short = word.isalpha() and len(word) < SHORTEST_NAME_WORD
    is_number = word.replace(".", "").isdigit()
    return lowered not in left_out and not too_short and not is_number and not QUANT.fullmatch(word) and not SIZE.fullmatch(word)


def fallback_words(candidates: list[str], size: str, quant: str) -> list[str]:
    left_out = PLAIN_WORDS | {size, quant.lower()}
    for candidate in candidates:
        words = [word.lower()[:MOST_WORD_CHARS] for word in WORD.findall(candidate) if is_name_word(word, left_out)]
        if words:
            return words[:SLUG_WORDS]
    return [FALLBACK_NAME]


def short_and_label(parts: list[tuple[str, str]], extras: list[str], quant: str) -> tuple[str, str]:
    while True:
        named = parts + [(word, word.capitalize()) for word in extras] + ([(quant_short(quant), quant_label(quant))] if quant else [])
        short = "-".join(short for short, _ in named).lower()
        if len(short) <= MOST_NAME_CHARS or not extras:
            return short[:MOST_NAME_CHARS].rstrip("-."), " ".join(label for _, label in named)
        extras = extras[:-1]


def derive_name(metadata: dict, parameter_count: int = 0, file_name: str = "", source: str = "",
                restricted_words=()) -> DerivedName:
    repo = repo_name(source)
    stem = file_stem(file_name)
    name, basename = text_of(metadata.get("general.name")), text_of(metadata.get("general.basename"))
    base_model = text_of(metadata.get("general.base_model.0.name"))
    finetune = text_of(metadata.get("general.finetune"))
    architecture = text_of(metadata.get("general.architecture")).lower()
    family = family_of([base_model, basename, name, repo, stem])
    size, size_active = size_of(text_of(metadata.get("general.size_label")), [name, basename, base_model, repo, stem],
                                parameter_count)
    is_moe = bool(metadata.get(f"{architecture}.expert_count"))
    active = active_size_of(size_active, [name, basename, repo, stem]) if is_moe else ""
    quant = quant_of([stem, source.rpartition(":")[2] if ":" in source else ""], metadata.get("general.file_type"))
    name_words = [] if family else fallback_words([repo, stem, name, basename], size, quant)
    parts = [(family.short, family.label)] if family else [("-".join(name_words), " ".join(w.capitalize() for w in name_words))]
    if size:
        parts.append((size, size.upper()))
    if is_moe:
        parts += [("moe", "MoE")] + ([(f"a{active}b", f"A{active}B")] if active else [])
    extras = extra_words([name, finetune, basename, repo, stem], source, family, architecture, name_words, restricted_words)
    parts += [(role, role.capitalize()) for role in extras.roles]
    short, label = short_and_label(parts, extras.kept, quant)
    return DerivedName(short, label, bool(extras.restricted or extras.unknown))


def derive_model_name(model, restricted_words=()) -> DerivedName:
    manifest = model.manifest if isinstance(model.manifest, dict) else {}
    model_layer = next((layer for layer in manifest.get("layers", []) if layer.get("mediaType") == MODEL_LAYER), {})
    source = manifest.get("source") if isinstance(manifest.get("source"), dict) else {}
    return derive_name(model.gguf.metadata if model.gguf else {}, model.gguf.parameter_count if model.gguf else 0,
                       text_of(model_layer.get("from")), text_of(source.get("name")), restricted_words)
