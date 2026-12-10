from dataclasses import dataclass

from . import gpu
from .gguf import GgufInfo, whole_number

KV_BYTES_PER_ELEMENT = {"f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 1.0625, "q5_0": 0.6875, "q5_1": 0.75,
                        "q4_0": 0.5625, "q4_1": 0.625, "iq4_nl": 0.5625}
UNKNOWN_CACHE_TYPE_BYTES = 2.0
CONTEXT_STEP = 256
CONTEXT_FLOOR = 2048
UNKNOWN_MODEL_LIMIT = 1_048_576
MARGIN_FRACTION = 0.10
MARGIN_FLOOR_MB = 512
RAM_SHARE = 0.5
SLIDING_WINDOW_PATTERN_BY_ARCHITECTURE = {"gemma2": 2, "gemma3": 6, "gemma3n": 5, "gpt-oss": 2, "cohere2": 4}
ORIGIN_REQUEST = "request"
ORIGIN_SETTING = "setting"
ORIGIN_MODEL = "model"
ORIGIN_AUTO = "auto"
ORIGIN_DEFAULT = "default"
PLACEMENT_GPU = "gpu"
PLACEMENT_GPU_AND_RAM = "gpu+ram"
PLACEMENT_RAM = "ram"
VISION_BUFFER_MB = 512


def largest_count(value) -> int:
    if isinstance(value, list):
        return max((count_of(item) for item in value), default=0)
    return count_of(value)


def count_of(value) -> int:
    return max(0, whole_number(value))


def arch_count(info: GgufInfo, suffix: str) -> int:
    return count_of(info.arch_value(suffix))


def per_layer_numbers(value, layers: int) -> list[int] | None:
    if isinstance(value, list) and len(value) == layers:
        return [count_of(item) for item in value]
    return None


def sliding_window_layers(info: GgufInfo, layers: int) -> list[bool]:
    none = [False] * layers
    if not arch_count(info, "attention.sliding_window"):
        return none
    pattern = info.arch_value("attention.sliding_window_pattern")
    if isinstance(pattern, list):
        return list(pattern) if len(pattern) == layers and all(isinstance(flag, bool) for flag in pattern) else none
    every = count_of(pattern) or SLIDING_WINDOW_PATTERN_BY_ARCHITECTURE.get(info.architecture, 0)
    if every < 2:
        return none
    return [(index + 1) % every != 0 for index in range(layers)]


def attention_layers(info: GgufInfo, layers: int, kv_heads: list[int]) -> list[bool]:
    interval = arch_count(info, "full_attention_interval")
    if interval > 0:
        return [(index + 1) % interval == 0 and kv_heads[index] > 0 for index in range(layers)]
    return [heads > 0 for heads in kv_heads]


def pad_to_step(tokens: int) -> int:
    return -(-tokens // CONTEXT_STEP) * CONTEXT_STEP


@dataclass(frozen=True)
class KvShape:
    full_elements: int
    window_elements: int
    window_cells: int

    @property
    def is_unknown(self) -> bool:
        return self.full_elements + self.window_elements == 0

    def megabytes(self, ctx: int, cache_type: str) -> int:
        window_tokens = min(ctx, self.window_cells)
        elements = self.full_elements * ctx + self.window_elements * window_tokens
        return int(elements * KV_BYTES_PER_ELEMENT.get(cache_type, UNKNOWN_CACHE_TYPE_BYTES) / gpu.MIB)


def kv_shape(info: GgufInfo, parallel: int = 1, ubatch: int = 0) -> KvShape:
    layers = arch_count(info, "block_count")
    heads = largest_count(info.arch_value("attention.head_count"))
    widest_kv = largest_count(info.arch_value("attention.head_count_kv")) or heads
    kv_heads = per_layer_numbers(info.arch_value("attention.head_count_kv"), layers) or [widest_kv] * layers
    embedding = arch_count(info, "embedding_length")
    head_dim = embedding // heads if heads else 0
    key_length = arch_count(info, "attention.key_length") or head_dim
    value_length = arch_count(info, "attention.value_length") or head_dim
    attends = attention_layers(info, layers, kv_heads)
    windowed = sliding_window_layers(info, layers)
    full = window = 0
    for index in range(layers):
        if not attends[index]:
            continue
        elements = kv_heads[index] * (key_length + value_length)
        if windowed[index]:
            window += elements
        else:
            full += elements
    per_stream = pad_to_step(arch_count(info, "attention.sliding_window") + max(ubatch, 0)) if window else 0
    return KvShape(full_elements=full, window_elements=window, window_cells=per_stream * max(parallel, 1))


def kv_cache_mb(model, ctx: int, cache_type: str, parallel: int = 1, ubatch: int = 0) -> int:
    return kv_shape(model.gguf, parallel, ubatch).megabytes(ctx, cache_type)


@dataclass(frozen=True)
class MemoryReading:
    gpu_free_mb: tuple[int, ...] = ()
    ram_free_mb: int | None = None
    gpu_cap_mb: int | None = None


@dataclass(frozen=True)
class SizingInputs:
    shapes: tuple[KvShape, ...]
    cache_type: str
    weights_mb: int
    off_device_mb: int
    expert_mb: int
    reading: MemoryReading
    cpu_only: bool
    model_limit: int
    overhead_mb: int
    ubatch: int
    heads: int
    flash_attention: bool
    good_enough: int
    fixed_mb: int = 0


@dataclass(frozen=True)
class AutoContext:
    ctx: int
    fits: bool
    placement: str
    free_mb: int
    note: str = ""
    origin: str = ORIGIN_AUTO
    held: bool = False


def safety_margin_mb(free_mb: int) -> int:
    return max(int(free_mb * MARGIN_FRACTION), MARGIN_FLOOR_MB)


def usable_mb(free_mb: int) -> int:
    return max(0, free_mb - safety_margin_mb(free_mb))


def usable_ram_mb(free_mb: int) -> int:
    return max(0, min(int(free_mb * RAM_SHARE), usable_mb(free_mb)))


def round_down_to_step(tokens: int) -> int:
    return tokens // CONTEXT_STEP * CONTEXT_STEP


def compute_mask_mb(ctx: int, inputs: SizingInputs) -> int:
    per_token_bytes = 2 if inputs.flash_attention else 4 * max(inputs.heads, 1)
    return int(ctx * max(inputs.ubatch, 1) * per_token_bytes / gpu.MIB)


def cache_and_buffers_mb(ctx: int, inputs: SizingInputs) -> int:
    cache = sum(shape.megabytes(ctx, inputs.cache_type) for shape in inputs.shapes)
    return cache + compute_mask_mb(ctx, inputs)


def largest_fitting_context(fits, limit: int) -> int:
    low, high = 0, round_down_to_step(limit) // CONTEXT_STEP
    while low < high:
        middle = (low + high + 1) // 2
        if fits(middle * CONTEXT_STEP):
            low = middle
        else:
            high = middle - 1
    return low * CONTEXT_STEP


def gpu_usable_mb(reading: MemoryReading, overhead_mb: int, fixed_mb: int = 0) -> int:
    total = sum(usable_mb(free) for free in reading.gpu_free_mb)
    if reading.gpu_cap_mb is not None:
        total = min(total, reading.gpu_cap_mb)
    return max(0, total - overhead_mb * len(reading.gpu_free_mb) - fixed_mb)


def whole_weights_mb(inputs: SizingInputs) -> int:
    return inputs.weights_mb + inputs.off_device_mb


def fits_on_cards(inputs: SizingInputs, gpu_pool: int):
    return lambda ctx: inputs.weights_mb + cache_and_buffers_mb(ctx, inputs) <= gpu_pool


def fits_spilled(inputs: SizingInputs, gpu_pool: int, ram_usable: int):
    dense_weights = whole_weights_mb(inputs) - inputs.expert_mb

    def fits(ctx: int) -> bool:
        needed = cache_and_buffers_mb(ctx, inputs)
        pooled = whole_weights_mb(inputs) + needed <= gpu_pool + ram_usable
        cache_on_cards = dense_weights + needed <= gpu_pool if inputs.expert_mb else True
        return pooled and cache_on_cards
    return fits


def too_small_note(inputs: SizingInputs, placement: str, pool_mb: int) -> str:
    return (f"the weights ({whole_weights_mb(inputs)} MiB) with a {inputs.good_enough} token context do not fit in the "
            f"{pool_mb} MiB usable on {placement} after the safety margin")


def choose_on_cards(inputs: SizingInputs) -> AutoContext | None:
    reading = inputs.reading
    if inputs.cpu_only:
        return choose_on_ram(inputs, inputs.model_limit or UNKNOWN_MODEL_LIMIT, ram_usable_mb(reading))
    if not reading.gpu_free_mb:
        return None
    limit = inputs.model_limit or UNKNOWN_MODEL_LIMIT
    ctx = largest_fitting_context(fits_on_cards(inputs, gpu_usable_mb(reading, inputs.overhead_mb, inputs.fixed_mb)), limit)
    note = "" if ctx >= inputs.good_enough else too_small_note(inputs, PLACEMENT_GPU, gpu_usable_mb(reading, inputs.overhead_mb, inputs.fixed_mb))
    return AutoContext(ctx, ctx >= inputs.good_enough, PLACEMENT_GPU, sum(reading.gpu_free_mb), note)


def choose_spilled(inputs: SizingInputs) -> AutoContext | None:
    if not inputs.expert_mb:
        return None
    reading = inputs.reading
    ram_usable = ram_usable_mb(reading)
    if not reading.gpu_free_mb or ram_usable is None:
        return None
    gpu_pool = gpu_usable_mb(reading, inputs.overhead_mb, inputs.fixed_mb)
    ctx = largest_fitting_context(fits_spilled(inputs, gpu_pool, ram_usable), inputs.model_limit or UNKNOWN_MODEL_LIMIT)
    note = "" if ctx >= inputs.good_enough else too_small_note(inputs, PLACEMENT_GPU_AND_RAM, gpu_pool + ram_usable)
    return AutoContext(ctx, ctx >= inputs.good_enough, PLACEMENT_GPU_AND_RAM, sum(reading.gpu_free_mb) + reading.ram_free_mb, note)


def ram_usable_mb(reading: MemoryReading) -> int | None:
    return usable_ram_mb(reading.ram_free_mb) if reading.ram_free_mb is not None else None


def choose_on_ram(inputs: SizingInputs, limit: int, ram_usable: int | None) -> AutoContext | None:
    if ram_usable is None:
        return None
    free = inputs.reading.ram_free_mb
    ctx = largest_fitting_context(lambda ctx: whole_weights_mb(inputs) + cache_and_buffers_mb(ctx, inputs) <= ram_usable, limit)
    if ctx >= inputs.good_enough:
        return AutoContext(ctx, True, PLACEMENT_RAM, free)
    return AutoContext(ctx, False, PLACEMENT_RAM, free, too_small_note(inputs, PLACEMENT_RAM, ram_usable))
