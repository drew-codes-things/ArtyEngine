from dataclasses import asdict, dataclass

from .gguf import GgufInfo
from .runner import is_reranker
from .store import Model, ModelStore, TemplateDonors, quantization_name
from .toolcalls import NO_CALLS_CHOICE

DENSE, MIXTURE_OF_EXPERTS = "dense", "mixture-of-experts"
SPEECH_ARCHITECTURES = frozenset({"wavtokenizer-dec", "cohere_asr_v2", "qwen3tts", "pockettts", "moshi", "zonos3", "kokoro", "dia"})
VISION_ENCODER_KEY = "clip.has_vision_encoder"
SOUND_KEYS = ("clip.has_audio_encoder", "clip.has_gen_audio_encoder")
TOOL_TEMPLATE_KEY = "tokenizer.chat_template.tool_use"
GUESSED_FILE_TYPE = 1024
LATER_FILE_TYPES = {39: "NVFP4", 40: "Q1_0", 42: "F8_E4M3", 143: "PTQ1_0"}
IMAGES, AUDIO, IMAGES_OR_AUDIO = "images", "audio", "images or audio"
IMAGE_PARTS = ("image_url", "input_image", "image")
AUDIO_PARTS = ("input_audio", "audio_url", "audio")
FIELDS_WITH_PARTS = ("messages", "input", "prompt")
CHAT_ABILITIES = ("vision", "tools", "thinking")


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
    prediction_layers: int = 0
    unsettled: frozenset[str] = frozenset()

    def describe(self) -> dict:
        return {name: value for name, value in asdict(self).items() if name != "unsettled"}

    def rules_out(self, ability: str) -> bool:
        return not getattr(self, ability) and ability not in self.unsettled

    def chat_capabilities(self, listed: list[str]) -> list[str]:
        return ["completion", *(name for name in CHAT_ABILITIES
                                if getattr(self, name) or (name in self.unsettled and name in listed))]


def capability_record(store: ModelStore, model: Model, donors: TemplateDonors | None = None) -> CapabilityRecord:
    facts = model.gguf
    template, tool_template = usable_templates(model, (donors or TemplateDonors(store)).donor_for(model))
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
        prediction_layers=facts.prediction_layers,
        unsettled=unsettled_abilities(model, template, projector),
    )


def unsettled_abilities(model: Model, template: str, projector: GgufInfo | None) -> frozenset[str]:
    by_template = () if template else ("tools", "thinking")
    by_projector = ("vision", "speech") if model.projector_path and not states_what_it_handles(projector) else ()
    return frozenset((*by_template, *by_projector))


def states_what_it_handles(projector: GgufInfo | None) -> bool:
    return projector is not None and any(isinstance(projector.metadata.get(key), bool) for key in (VISION_ENCODER_KEY, *SOUND_KEYS))


def usable_templates(model: Model, donor: Model | None) -> tuple[str, str]:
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


def media_in(request: dict) -> set[str]:
    found = set()
    pending = [request.get(field) for field in FIELDS_WITH_PARTS]
    while pending:
        item = pending.pop()
        if isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, dict):
            if item.get("images") or item.get("type") in IMAGE_PARTS:
                found.add(IMAGES)
            if item.get("type") in AUDIO_PARTS:
                found.add(AUDIO)
            if item.get("multimodal_data"):
                found.add(IMAGES_OR_AUDIO)
            pending += [item.get("content"), item.get("output")]
    return found


def may_call_tools(request: dict) -> bool:
    choice = request.get("tool_choice")
    kind = choice.get("type") if isinstance(choice, dict) else choice
    return bool(request.get("tools")) and kind != NO_CALLS_CHOICE


def chat_refusal(model: Model, record: CapabilityRecord, request: dict) -> str:
    if record.embedding or record.reranker:
        return f'"{model.name}" does not support chat: it is {"a reranking" if record.reranker else "an embedding"} model'
    if is_speech_model(model):
        return f'"{model.name}" does not support chat: it is a speech model ({model.architecture})'
    if may_call_tools(request) and record.rules_out("tools"):
        return f"{model.name} does not support tools: its model file has no chat template that takes tools"
    media = media_in(request)
    if IMAGES in media and record.rules_out("vision"):
        return f"{model.name} does not support images: it has no part that reads pictures"
    if AUDIO in media and record.rules_out("speech"):
        return f"{model.name} does not support audio: it has no part that handles sound"
    if IMAGES_OR_AUDIO in media and record.rules_out("vision") and record.rules_out("speech"):
        return f"{model.name} does not support images or audio: it has no part that reads either"
    return ""


def embedding_refusal(model: Model, record: CapabilityRecord) -> str:
    return f'"{model.name}" does not support embeddings: it is a reranking model' if record.reranker else ""
