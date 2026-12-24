from pathlib import Path

from engine_harness import RunningEngine
from fake_store import EMBED, QWEN3, QWEN3_TEMPLATE, add_model

TENSORS = {"blk.0.w": (10, 10)}
PLAIN_TEMPLATE = "{%- for message in messages %}{{- message.content }}{%- endfor %}"
TOOL_TEMPLATE = PLAIN_TEMPLATE + "{%- if tools %}{{- tools | tojson }}{%- endif %}"
PLAIN = {"general.architecture": "llama", "llama.context_length": 8192, "general.file_type": 7,
         "tokenizer.chat_template": PLAIN_TEMPLATE}
EXPERTS = {"general.architecture": "qwen3moe", "qwen3moe.context_length": 32768, "qwen3moe.expert_count": 64,
           "general.file_type": 14, "tokenizer.chat_template": TOOL_TEMPLATE}
RERANKER = {"general.architecture": "qwen3", "qwen3.context_length": 40960, "qwen3.pooling_type": 4, "general.file_type": 18,
            "tokenizer.chat_template": QWEN3_TEMPLATE}
SPEECH = {"general.architecture": "kokoro", "general.file_type": 1}
PICTURE_PROJECTOR = {"general.architecture": "clip", "clip.has_vision_encoder": True}
SOUND_PROJECTOR = {"general.architecture": "clip", "clip.has_audio_encoder": True}
PICTURE_AND_SOUND_PROJECTOR = {**PICTURE_PROJECTOR, **SOUND_PROJECTOR}

NOTHING = {"type": "dense", "vision": False, "tools": False, "thinking": False, "embedding": False, "reranker": False,
           "speech": False, "context_length": 8192, "quantization": "Q8_0", "chat_template": True, "prediction_layers": 0}
EXPECTED_RECORDS = {
    "plain:1": NOTHING,
    "bare:1": {**NOTHING, "chat_template": False},
    "experts:1": {**NOTHING, "type": "mixture-of-experts", "tools": True, "context_length": 32768, "quantization": "Q4_K_S"},
    "thinker:1": {**NOTHING, "tools": True, "thinking": True, "context_length": 40960, "quantization": "Q4_K_M"},
    "sees:1": {**NOTHING, "vision": True},
    "hears:1": {**NOTHING, "speech": True},
    "sees-and-hears:1": {**NOTHING, "vision": True, "speech": True},
    "embedder:1": {**NOTHING, "embedding": True, "context_length": 2048, "quantization": "F16", "chat_template": False},
    "reranker:1": {**NOTHING, "reranker": True, "context_length": 40960, "quantization": "Q6_K"},
    "speaker:1": {**NOTHING, "speech": True, "context_length": None, "quantization": "F16", "chat_template": False},
}


def add_every_type(root: Path) -> Path:
    add_model(root, "plain", "1", PLAIN, TENSORS)
    add_model(root, "bare", "1", {**PLAIN, "tokenizer.chat_template": ""}, TENSORS)
    add_model(root, "experts", "1", EXPERTS, TENSORS)
    add_model(root, "thinker", "1", QWEN3, TENSORS)
    add_model(root, "sees", "1", PLAIN, TENSORS, projector=PICTURE_PROJECTOR)
    add_model(root, "hears", "1", PLAIN, TENSORS, projector=SOUND_PROJECTOR)
    add_model(root, "sees-and-hears", "1", PLAIN, TENSORS, projector=PICTURE_AND_SOUND_PROJECTOR)
    add_model(root, "embedder", "1", EMBED, TENSORS)
    add_model(root, "reranker", "1", RERANKER, TENSORS)
    add_model(root, "speaker", "1", SPEECH, TENSORS)
    return root


def engine_with_every_type(folder: Path, replies: dict, **settings) -> RunningEngine:
    add_every_type(folder / "own")
    return RunningEngine(folder, replies, vram_budget_mb=100000, gpu_backend="cuda", **settings)
