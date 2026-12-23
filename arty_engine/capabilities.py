from dataclasses import asdict, dataclass

from .gguf import GgufInfo
from .runner import is_reranker
from .store import Model, ModelStore, quantization_name

DENSE, MIXTURE_OF_EXPERTS = "dense", "mixture-of-experts"
SPEECH_ARCHITECTURES = frozenset({"wavtokenizer-dec", "cohere_asr_v2", "qwen3tts", "pockettts", "moshi", "zonos3", "kokoro", "dia"})
VISION_ENCODER_KEY = "clip.has_vision_encoder"
SOUND_KEYS = ("clip.has_audio_encoder", "clip.has_gen_audio_encoder")
TOOL_TEMPLATE_KEY = "tokenizer.chat_template.tool_use"
GUESSED_FILE_TYPE = 1024
LATER_FILE_TYPES = {39: "NVFP4", 40: "Q1_0", 42: "F8_E4M3", 143: "PTQ1_0"}


@dataclass(frozen=True)
class CapabilityRecord:
    type: str
    vision: bool
    tools: bool
    thinking: bool
    embedding: bool
    reranker: bool
    speech: bool
    context_length: int | None
    quantization: str | None
    chat_template: bool

    def describe(self) -> dict:
        return asdict(self)


def capability_record(store: ModelStore, model: Model) -> CapabilityRecord:
    facts = model.gguf
    template, tool_template = usable_templates(store, model)
    reranker = is_reranker(model)
    writes_text = not model.is_embedding and not is_speech_model(model)
    projector = store.projector_info(model) if writes_text else None
    return CapabilityRecord(
        type=MIXTURE_OF_EXPERTS if facts.arch_number("expert_count") > 0 or facts.expert_bytes else DENSE,
        vision=writes_text and (facts.has_inline_vision or reads_pictures(projector)),
        tools=writes_text and ("tools" in template or bool(tool_template)),
        thinking=writes_text and "think" in template,
        embedding=model.is_embedding and not reranker,
        reranker=reranker,
        speech=is_speech_model(model) or handles_sound(projector),
        context_length=model.context_length or None,
        quantization=quantization_of(facts) or None,
        chat_template=bool(template),
    )


def usable_templates(store: ModelStore, model: Model) -> tuple[str, str]:
    donor = store.template_donor(model)
    if donor:
        return donor.gguf.chat_template, ""
    tool_template = model.gguf.metadata.get(TOOL_TEMPLATE_KEY)
    return model.gguf.chat_template, tool_template if isinstance(tool_template, str) else ""


def is_speech_model(model: Model) -> bool:
    return model.architecture in SPEECH_ARCHITECTURES


def handles_sound(projector: GgufInfo | None) -> bool:
    return projector is not None and any(projector.metadata.get(key) is True for key in SOUND_KEYS)


def reads_pictures(projector: GgufInfo | None) -> bool:
    if projector is None:
        return False
    stated = projector.metadata.get(VISION_ENCODER_KEY)
    return stated if isinstance(stated, bool) else not handles_sound(projector)


def quantization_of(facts: GgufInfo) -> str:
    file_type = facts.metadata.get("general.file_type")
    if isinstance(file_type, int) and not isinstance(file_type, bool):
        file_type &= ~GUESSED_FILE_TYPE
        return LATER_FILE_TYPES.get(file_type) or quantization_name(file_type)
    return quantization_name(file_type)
