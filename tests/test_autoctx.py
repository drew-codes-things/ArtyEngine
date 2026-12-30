import json
import os
import threading
from pathlib import Path

import pytest

from arty_engine import gpu, server
from arty_engine.autoctx import MARGIN_FLOOR_MB, KvShape, kv_cache_mb, kv_shape, safety_margin_mb
from arty_engine.config import Config, load_config
from arty_engine.gguf import read_gguf
from arty_engine.gpu import GpuMemory
from arty_engine.runner import FOREVER, RunnerPool, cache_types_in
from arty_engine.store import ModelStore
from fake_runner import FakeLauncher
from fake_store import QWEN3, add_model
from gguf_writer import write_gguf

MIB = gpu.MIB
OVERHEAD_MB = 100
BIG_BUDGET_MB = 10_000_000
PLAIN_TENSORS = {"blk.0.w": (10, 10)}

SWA = {"general.architecture": "gemma3", "gemma3.context_length": 131072, "gemma3.block_count": 36,
       "gemma3.attention.head_count": 16, "gemma3.attention.head_count_kv": 8, "gemma3.embedding_length": 4096,
       "gemma3.attention.key_length": 128, "gemma3.attention.value_length": 128, "gemma3.attention.sliding_window": 1024}
HYBRID = {"general.architecture": "qwen3next", "qwen3next.context_length": 262144, "qwen3next.block_count": 48,
          "qwen3next.attention.head_count": 16, "qwen3next.attention.head_count_kv": 2, "qwen3next.embedding_length": 2048,
          "qwen3next.attention.key_length": 256, "qwen3next.attention.value_length": 256, "qwen3next.full_attention_interval": 4}
MOE = {**QWEN3, "general.architecture": "qwen3moe", "qwen3moe.context_length": 262144, "qwen3moe.block_count": 40,
       "qwen3moe.attention.head_count": 40, "qwen3moe.attention.head_count_kv": 8, "qwen3moe.embedding_length": 5120,
       "qwen3moe.attention.key_length": 128, "qwen3moe.attention.value_length": 128, "qwen3moe.expert_count": 128,
       "qwen3moe.expert_used_count": 8}
PLE = {"general.architecture": "gemma3n", "gemma3n.context_length": 32768, "gemma3n.block_count": 30,
       "gemma3n.attention.head_count": 8, "gemma3n.attention.head_count_kv": 2, "gemma3n.embedding_length": 2048,
       "gemma3n.attention.key_length": 256, "gemma3n.attention.value_length": 256}


DRAFT = {"general.architecture": "qwen3", "qwen3.context_length": 40960, "qwen3.block_count": 28,
         "qwen3.attention.head_count": 16, "qwen3.attention.head_count_kv": 4, "qwen3.embedding_length": 2048,
         "qwen3.attention.key_length": 128, "qwen3.attention.value_length": 128}
DEFAULT_CTX = 12288
DEPLOY_CONFIG = Path(__file__).resolve().parents[1] / "deploy" / "engine.json"


def card(free_mb, total_mb=12288):
    return GpuMemory(total_mb=total_mb, used_mb=total_mb - free_mb)


def sparse_model(root, name, metadata, weights_mb, params=None):
    add_model(root, name, "latest", metadata, PLAIN_TENSORS, params=params)
    return weights_mb


def an_auto_pool(tmp_path, metadata, weights_mb, cards, ram_mb=64000, params=None, model_settings=None, budget=BIG_BUDGET_MB,
                 overhead_mb=OVERHEAD_MB, draft_mb=0, projector_mb=0, **config_fields):
    speculative = {"auto:latest": {"draft": "draft:latest"}} if draft_mb else {}
    config_fields.setdefault("flash_attn", "off")
    config = Config(store=str(tmp_path / "own"), model_roots=[str(tmp_path / "other")], state_dir=str(tmp_path / "state"),
                    runner_binary="/opt/runtime/server", vram_budget_mb=budget, load_overhead_mb=overhead_mb,
                    model_settings=model_settings or {}, speculative=speculative, **config_fields)
    add_model(tmp_path / "other", "auto", "latest", metadata, PLAIN_TENSORS, params=params,
              projector={"general.architecture": "clip"} if projector_mb else None)
    if draft_mb:
        add_model(tmp_path / "other", "draft", "latest", DRAFT, PLAIN_TENSORS)
    store = ModelStore(config.roots)
    model = store.get("auto:latest")
    os.truncate(model.model_path, weights_mb * MIB)
    if projector_mb:
        os.truncate(model.projector_path, projector_mb * MIB)
    if draft_mb:
        os.truncate(store.get("draft:latest").model_path, draft_mb * MIB)
    pool = RunnerPool(config, store, launcher=FakeLauncher(), memories=lambda: list(cards), ram=lambda: ram_mb)
    return pool, model


def test_the_safety_margin_is_a_tenth_of_free_memory_and_never_under_the_floor():
    assert safety_margin_mb(12000) == 1200
    assert safety_margin_mb(3000) == MARGIN_FLOOR_MB == 512


def test_a_dense_model_gets_the_largest_context_that_fits_after_weights_margin_and_buffers(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=8192, cards=[card(12000)])
    plan = pool.plan(model, None)
    assert (plan.ctx, plan.ctx_origin, plan.ctx_placement, plan.ctx_free_mb) == (15360, "auto", "gpu", 12000)


def test_flash_attention_on_gets_the_small_buffer_and_off_the_large_one(tmp_path):
    on, on_model = an_auto_pool(tmp_path / "on", QWEN3, weights_mb=8192, cards=[card(12000)], flash_attn="on")
    assert on.plan(on_model, None).ctx == 29696
    off, off_model = an_auto_pool(tmp_path / "off", QWEN3, weights_mb=8192, cards=[card(12000)])
    assert off.plan(off_model, None).ctx == 15360


def test_flash_attention_auto_is_on_for_a_quantized_cache_and_off_for_f16(tmp_path):
    quantized, quantized_model = an_auto_pool(tmp_path / "q", QWEN3, weights_mb=8192, cards=[card(12000)], flash_attn="auto")
    assert quantized.plan(quantized_model, None).ctx == 29696
    plain, plain_model = an_auto_pool(tmp_path / "f", QWEN3, weights_mb=6000, cards=[card(12000)], flash_attn="auto",
                                      kv_cache_type="f16")
    assert plain.plan(plain_model, None).ctx == 19968


def test_a_roomy_card_stops_at_the_model_s_own_context_length(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=1024, cards=[card(24000, 24576)])
    assert (pool.plan(model, None).ctx, pool.plan(model, None).ctx_origin) == (40960, "auto")


def test_sliding_window_layers_only_keep_the_window(tmp_path):
    pool, model = an_auto_pool(tmp_path, SWA, weights_mb=9000, cards=[card(12000)])
    dense_pool, dense_model = an_auto_pool(tmp_path / "dense", {**SWA, "gemma3.attention.sliding_window": 0}, weights_mb=9000,
                                           cards=[card(12000)])
    assert (pool.plan(model, None).ctx, dense_pool.plan(dense_model, None).ctx) == (36608, 15872)


LAYERS = 60


@pytest.mark.parametrize("architecture, every, full_layers", [("gemma2", 2, 30), ("gemma3", 6, 10), ("gemma3n", 5, 12),
                                                               ("gpt-oss", 2, 30), ("cohere2", 4, 15)])
def test_each_known_architecture_keeps_every_nth_layer_at_full_length(tmp_path, architecture, every, full_layers):
    metadata = {"general.architecture": architecture, f"{architecture}.block_count": 12, f"{architecture}.attention.head_count": 8,
                f"{architecture}.attention.head_count_kv": 2, f"{architecture}.embedding_length": 2048,
                f"{architecture}.attention.key_length": 128, f"{architecture}.attention.value_length": 128,
                f"{architecture}.attention.sliding_window": 128, f"{architecture}.context_length": 65536}
    metadata[f"{architecture}.block_count"] = LAYERS
    pool, model = an_auto_pool(tmp_path, metadata, weights_mb=1024, cards=[card(12000)])
    shape = kv_shape(model.gguf, parallel=1, ubatch=512)
    assert shape.full_elements == full_layers * 2 * 256
    assert shape.window_elements == (LAYERS - full_layers) * 2 * 256


def test_sliding_window_cells_are_padded_and_kept_for_each_parallel_slot(tmp_path):
    pool, model = an_auto_pool(tmp_path, {**SWA, "gemma3.attention.sliding_window": 128}, weights_mb=1024, cards=[card(12000)])
    assert kv_shape(model.gguf, parallel=1, ubatch=512).window_cells == 768
    assert kv_shape(model.gguf, parallel=4, ubatch=512).window_cells == 4 * 768
    assert kv_shape(model.gguf, parallel=1, ubatch=0).window_cells == 256


def test_a_short_context_is_all_window_cells(tmp_path):
    pool, model = an_auto_pool(tmp_path, SWA, weights_mb=1024, cards=[card(12000)])
    shape = kv_shape(model.gguf, parallel=1, ubatch=512)
    assert shape == KvShape(full_elements=6 * 8 * 256, window_elements=30 * 8 * 256, window_cells=1536)
    assert shape.megabytes(1000, "f16") == int((6 * 8 * 256 + 30 * 8 * 256) * 1000 * 2.0 / MIB) == 140
    assert shape.megabytes(100000, "q8_0") == 1340


def test_a_hybrid_model_only_pays_for_its_attention_layers(tmp_path):
    pool, model = an_auto_pool(tmp_path, HYBRID, weights_mb=8192, cards=[card(12000)])
    assert kv_shape(model.gguf) == KvShape(full_elements=12 * 2 * 512, window_elements=0, window_cells=0)
    plan = pool.plan(model, None)
    assert (plan.ctx_origin, plan.ctx_placement, plan.ctx) == ("auto", "gpu", 57344)


def test_per_layer_kv_head_counts_drop_layers_with_no_attention(tmp_path):
    metadata = {**HYBRID, "qwen3next.full_attention_interval": 0, "qwen3next.block_count": 6,
                "qwen3next.attention.head_count_kv": [0, 0, 4, 0, 0, 4]}
    pool, model = an_auto_pool(tmp_path, metadata, weights_mb=1024, cards=[card(12000)])
    assert kv_shape(model.gguf).full_elements == 2 * 4 * 512


def test_a_mixture_of_experts_model_pays_for_experts_in_weights_not_in_the_cache(tmp_path):
    dense_pool, dense_model = an_auto_pool(tmp_path / "dense", QWEN3, weights_mb=8192, cards=[card(12000)])
    moe_pool, moe_model = an_auto_pool(tmp_path / "moe", MOE, weights_mb=8192, cards=[card(12000)])
    assert kv_cache_mb(moe_model, 20000, "q8_0") == kv_cache_mb(dense_model, 20000, "q8_0") == 1660
    assert moe_pool.plan(moe_model, None).ctx == dense_pool.plan(dense_model, None).ctx == 15360


def test_a_big_mixture_of_experts_model_keeps_all_of_its_cache_on_the_cards(tmp_path):
    metadata = {**MOE, "qwen3moe.block_count": 48, "qwen3moe.attention.head_count_kv": 4, "qwen3moe.context_length": 262144}
    pool, model = an_auto_pool(tmp_path, metadata, weights_mb=20000, cards=[card(12000)], ram_mb=64000, overhead_mb=700)
    model.gguf.expert_bytes = 18000 * MIB
    plan = pool.plan(model, None)
    assert (plan.ctx, plan.ctx_placement, plan.ctx_free_mb) == (63232, "gpu+ram", 12000 + 64000)


def test_a_dense_model_is_never_grown_into_ram_at_the_cost_of_layers_on_the_cards(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=20000, cards=[card(12000)], ram_mb=64000)
    plan = pool.plan(model, None)
    assert (plan.ctx, plan.ctx_origin, plan.ctx_placement) == (DEFAULT_CTX, "default", "")
    assert "do not fit" in plan.ctx_note and "the runtime fits what it can" in plan.ctx_note


def test_a_model_the_card_nearly_holds_keeps_the_default_instead_of_a_tiny_window_or_a_spill(tmp_path):
    for ram in (0, 64000):
        pool, model = an_auto_pool(tmp_path / str(ram), QWEN3, weights_mb=10240, cards=[card(12000)], ram_mb=ram)
        plan = pool.plan(model, None)
        assert (plan.ctx, plan.ctx_origin) == (DEFAULT_CTX, "default")


def test_when_nothing_fits_the_old_default_is_used_and_the_note_says_why(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=30000, cards=[card(12000)], ram_mb=8000)
    plan = pool.plan(model, None)
    assert (plan.ctx, plan.ctx_origin, plan.ctx_free_mb) == (DEFAULT_CTX, "default", None)
    assert "do not fit" in plan.ctx_note and "30000" in plan.ctx_note and "default_ctx 12288" in plan.ctx_note


def test_per_layer_embeddings_kept_on_disk_do_not_count_against_the_cards(tmp_path):
    pool, model = an_auto_pool(tmp_path, PLE, weights_mb=11000, cards=[card(12000)], ram_mb=0)
    on_disk, on_disk_model = an_auto_pool(tmp_path / "ple", PLE, weights_mb=11000, cards=[card(12000)], ram_mb=0)
    on_disk_model.gguf.per_layer_embedding_bytes = 5000 * MIB
    assert (pool.plan(model, None).ctx_origin, pool.plan(model, None).ctx) == ("default", DEFAULT_CTX)
    kept = on_disk.plan(on_disk_model, None)
    assert (kept.ctx_origin, kept.ctx_placement, kept.ctx) == ("auto", "gpu", 32768)


def test_the_estimate_leaves_out_per_layer_embeddings_too(tmp_path):
    pool, model = an_auto_pool(tmp_path, PLE, weights_mb=6000, cards=[card(12000)])
    plain = pool.estimate_mb(pool.plan(model, 4096))
    model.gguf.per_layer_embedding_bytes = 1000 * MIB
    assert pool.estimate_mb(pool.plan(model, 4096)) == plain - 1000


def test_the_reader_finds_the_size_of_the_per_layer_embedding_and_expert_tensors(tmp_path):
    tensors = {"token_embd.weight": (4, 4), "per_layer_token_embd.weight": (8, 8), "blk.0.ffn_up_exps.weight": (2, 2),
               "blk.0.w": (2, 2)}
    sizes = {"token_embd.weight": 640, "per_layer_token_embd.weight": 4096, "blk.0.ffn_up_exps.weight": 1024, "blk.0.w": 128}
    path = write_gguf(tmp_path / "ple.gguf", {"general.architecture": "gemma3n"}, tensors, tensor_bytes=sizes)
    info = read_gguf(path)
    assert (info.per_layer_embedding_bytes, info.expert_bytes) == (4096, 1024)
    last = write_gguf(tmp_path / "last.gguf", {"general.architecture": "gemma3n"},
                      {"a.w": (2, 2), "per_layer_token_embd.weight": (8, 8)}, tensor_bytes={"a.w": 64, "per_layer_token_embd.weight": 2048})
    assert read_gguf(last).per_layer_embedding_bytes == 2048
    plain = write_gguf(tmp_path / "plain.gguf", {"general.architecture": "qwen3"}, {"a.w": (2, 2)}, tensor_bytes={"a.w": 64})
    assert (read_gguf(plain).per_layer_embedding_bytes, read_gguf(plain).expert_bytes) == (0, 0)


def test_a_cpu_only_load_is_sized_from_half_of_free_ram_not_vram(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=6000, cards=[card(12000)], ram_mb=20000)
    plan = pool.plan(model, None, cpu_only=True)
    assert (plan.ctx, plan.ctx_placement, plan.ctx_free_mb, plan.ctx_origin) == (24576, "ram", 20000, "auto")


def test_two_cards_pool_their_usable_memory_with_a_buffer_each(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=14000, cards=[card(12000), card(8000, 8192)])
    plan = pool.plan(model, None)
    assert (plan.ctx, plan.ctx_placement, plan.ctx_free_mb) == (23552, "gpu", 20000)


def test_a_card_hidden_by_the_visible_devices_variable_is_not_counted(tmp_path, monkeypatch):
    both, both_model = an_auto_pool(tmp_path / "both", QWEN3, weights_mb=9000, cards=[card(12000), card(8000, 8192)])
    assert (both.plan(both_model, None).ctx, both.plan(both_model, None).ctx_origin) == (40960, "auto")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    pool, model = an_auto_pool(tmp_path / "one", QWEN3, weights_mb=9000, cards=[card(12000), card(8000, 8192)])
    plan = pool.plan(model, None)
    assert (plan.ctx, plan.ctx_origin) == (DEFAULT_CTX, "default")


def test_the_visible_devices_variable_that_cannot_be_read_means_the_default(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-5f1c")
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=4000, cards=[card(12000)])
    plan = pool.plan(model, None)
    assert (plan.ctx, plan.ctx_origin) == (DEFAULT_CTX, "default") and "could not be read" in plan.ctx_note


def test_no_split_uses_only_the_main_card(tmp_path):
    settings = {"auto:latest": {"split_mode": "none", "main_gpu": 1}}
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=5000, cards=[card(12000), card(8000, 8192)], model_settings=settings)
    plan = pool.plan(model, None)
    assert (plan.ctx, plan.ctx_free_mb) == (12800, 20000 - 12000)


def test_named_devices_pick_their_cards(tmp_path):
    settings = {"auto:latest": {"devices": ["CUDA1"]}}
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=5000, cards=[card(12000), card(8000, 8192)], model_settings=settings)
    assert pool.plan(model, None).ctx == 12800
    bad, bad_model = an_auto_pool(tmp_path / "bad", QWEN3, weights_mb=5000, cards=[card(12000)],
                                  model_settings={"auto:latest": {"devices": ["CUDA7"]}})
    assert bad.plan(bad_model, None).ctx_origin == "default"


def test_the_visible_cards_and_device_names_helpers():
    cards = [card(1), card(2), card(3)]
    assert gpu.visible_cards(cards, None) == cards
    assert gpu.visible_cards(cards, "") == [] and gpu.visible_cards(cards, "-1") == []
    assert gpu.visible_cards(cards, "2,0") == [cards[2], cards[0]]
    assert gpu.visible_cards(cards, "7") == [] and gpu.visible_cards(cards, "GPU-1") is None
    assert gpu.visible_cards(cards, "5,0") == [] and gpu.visible_cards(cards, "0,5,1") == [cards[0]]
    assert gpu.named_devices(cards, ["CUDA1", "Vulkan2"]) == [cards[1], cards[2]]
    assert gpu.named_devices(cards, ["CUDA_Host"]) is None and gpu.named_devices(cards, ["CUDA3"]) is None


def test_a_flash_attention_off_load_keeps_room_for_the_attention_buffer(tmp_path):
    settings = {"auto:latest": {"flash_attn": "off"}}
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=8192, cards=[card(12000)], model_settings=settings)
    assert pool.plan(model, None).ctx == 15360


def test_a_context_setting_beats_auto(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=8192, cards=[card(12000)], model_settings={"auto:latest": {"ctx": 8192}})
    plan = pool.plan(model, None)
    assert (plan.ctx, plan.ctx_origin, plan.ctx_free_mb) == (8192, "setting", None)


def test_a_request_beats_a_setting_and_auto(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=8192, cards=[card(12000)], model_settings={"auto:latest": {"ctx": 8192}})
    plan = pool.plan(model, 4096)
    assert (plan.ctx, plan.ctx_origin) == (4096, "request")


def test_the_model_s_own_parameter_beats_auto(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=8192, cards=[card(12000)], params={"num_ctx": 6144})
    plan = pool.plan(model, None)
    assert (plan.ctx, plan.ctx_origin) == (6144, "model")


def test_a_max_ctx_setting_still_caps_the_auto_size(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=8192, cards=[card(12000)], model_settings={"auto:latest": {"max_ctx": 8192}})
    plan = pool.plan(model, None)
    assert (plan.ctx, plan.ctx_origin) == (8192, "auto")


def test_a_default_ctx_the_config_names_is_never_replaced_by_auto(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=1024, cards=[card(24000, 24576)], default_ctx=24576)
    plan = pool.plan(model, None)
    assert (plan.ctx, plan.ctx_origin, plan.ctx_note) == (24576, "default", "")
    explicit_twelve, other = an_auto_pool(tmp_path / "twelve", QWEN3, weights_mb=1024, cards=[card(24000, 24576)], default_ctx=12288)
    assert (explicit_twelve.plan(other, None).ctx, explicit_twelve.plan(other, None).ctx_origin) == (12288, "default")


def test_the_shipped_deploy_config_keeps_its_context(tmp_path):
    raw = json.loads(DEPLOY_CONFIG.read_text())
    raw.update({"store": str(tmp_path / "own"), "model_roots": [str(tmp_path / "other")], "state_dir": str(tmp_path / "state"),
                "short_names_file": ""})
    path = tmp_path / "engine.json"
    path.write_text(json.dumps(raw))
    config = load_config(str(path))
    assert config.auto_ctx is None and config.auto_sizing is False and config.default_ctx == 24576 and config.default_ctx_given
    add_model(tmp_path / "other", "auto", "latest", QWEN3, PLAIN_TENSORS)
    store = ModelStore(config.roots)
    pool = RunnerPool(config, store, launcher=FakeLauncher(), memories=lambda: [card(24000, 24576)], ram=lambda: 64000)
    plan = pool.plan(store.get("auto:latest"), None)
    assert (plan.ctx, plan.ctx_origin) == (24576, "default")


def test_an_implied_default_ctx_survives_the_pool_copying_the_config(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=8192, cards=[card(12000)])
    assert pool.config.default_ctx_given is False and pool.plan(model, None).ctx_origin == "auto"


@pytest.mark.parametrize("setting", [{"gpu_layers": 20}, {"gpu_layers": "all"}, {"fit": False}, {"cpu_moe": True},
                                     {"cpu_moe_layers": 12}, {"tensor_split": [3, 1]}, {"kv_offload": False},
                                     {"tensor_overrides": ["blk\\.1[0-9]\\.ffn_.*_exps\\.=CPU"]}])
def test_a_layout_set_by_hand_is_never_auto_sized(tmp_path, setting):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=8192, cards=[card(12000)], model_settings={"auto:latest": setting})
    plan = pool.plan(model, None)
    assert (plan.ctx, plan.ctx_origin) == (DEFAULT_CTX, "default") and "set by hand" in plan.ctx_note


def test_a_request_that_sets_the_gpu_layers_is_not_auto_sized(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=8192, cards=[card(12000)])
    plan = pool.plan(model, None, load_options={"gpu_layers": 10})
    assert (plan.ctx, plan.ctx_origin) == (DEFAULT_CTX, "default")


def test_unreadable_gpu_memory_falls_back_to_default_ctx_and_says_so(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=8192, cards=[])
    plan = pool.plan(model, None)
    assert (plan.ctx, plan.ctx_origin, plan.ctx_free_mb) == (pool.config.default_ctx, "default", None)
    assert "could not be read" in plan.ctx_note


def test_unreadable_ram_falls_back_when_ram_is_needed(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=8192, cards=[card(12000)], ram_mb=None)
    assert pool.plan(model, None, cpu_only=True).ctx_origin == "default"
    spilling, big = an_auto_pool(tmp_path / "big", QWEN3, weights_mb=20000, cards=[card(12000)], ram_mb=None)
    assert spilling.plan(big, None).ctx_origin == "default"
    fits, small = an_auto_pool(tmp_path / "small", QWEN3, weights_mb=8192, cards=[card(12000)], ram_mb=None)
    assert fits.plan(small, None).ctx_origin == "auto"


def test_a_model_whose_attention_shape_is_unknown_gets_the_default_not_the_biggest_window(tmp_path):
    metadata = {"general.architecture": "mystery", "mystery.context_length": 1048576}
    pool, model = an_auto_pool(tmp_path, metadata, weights_mb=1024, cards=[card(24000, 24576)])
    plan = pool.plan(model, None)
    assert (plan.ctx, plan.ctx_origin) == (DEFAULT_CTX, "default") and "attention shape" in plan.ctx_note


def test_negative_counts_in_a_model_file_cost_nothing_and_never_go_negative(tmp_path):
    metadata = {**SWA, "gemma3.attention.sliding_window": -100000.0, "gemma3.attention.head_count_kv": -8.0}
    pool, model = an_auto_pool(tmp_path, metadata, weights_mb=1024, cards=[card(12000)])
    shape = kv_shape(model.gguf, parallel=1, ubatch=512)
    assert shape.window_cells == 0 and shape.full_elements >= 0 and shape.megabytes(40960, "q8_0") >= 0
    assert kv_cache_mb(model, 40960, "q8_0") >= 0


def test_auto_off_says_nothing_about_unreadable_memory(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=8192, cards=[card(12000)], auto_ctx=False)
    plan = pool.plan(model, None)
    assert (plan.ctx, plan.ctx_origin, plan.ctx_note) == (DEFAULT_CTX, "default", "")


def test_the_card_budget_cap_leaves_room_for_the_overhead(tmp_path):
    metadata = {**QWEN3, "qwen3.context_length": 1_000_000}
    pool, model = an_auto_pool(tmp_path, metadata, weights_mb=6000, cards=[card(24000, 24576)], budget=11500, overhead_mb=700)
    plan = pool.plan(model, None)
    assert plan.ctx == 29696
    assert pool.estimate_mb(plan) <= 11500


def test_a_gpu_sized_runner_is_not_reused_for_a_cpu_only_request(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=6000, cards=[card(12000)], ram_mb=20000)
    gpu_runner, _ = pool.acquire(model, None)
    pool.release(gpu_runner, FOREVER)
    assert gpu_runner.plan.ctx == 28928
    plan = pool.plan(model, None, cpu_only=True)
    assert (plan.ctx, plan.ctx_placement) == (24576, "ram")
    pool.shutdown()


def test_an_idle_model_is_not_counted_as_free_memory(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=1000, cards=[card(4000)], ram_mb=0)
    assert pool.plan(model, None).ctx == 14592
    add_model(tmp_path / "other", "idle", "latest", QWEN3, PLAIN_TENSORS)
    idle = pool.store.get("idle:latest")
    os.truncate(idle.model_path, 1000 * MIB)
    held, _ = pool.acquire(idle, 4096)
    pool.release(held, FOREVER)
    assert held.estimate_mb > 1000
    assert pool.plan(model, None).ctx == 14592
    pool.memories = lambda: [card(4000 - held.estimate_mb)]
    smaller = pool.plan(model, None)
    assert (smaller.ctx, smaller.ctx_origin) == (DEFAULT_CTX, "default")
    pool.shutdown()


def test_a_model_that_only_fits_once_an_idle_one_leaves_gets_the_default_and_the_idle_one_goes(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=8192, cards=[card(12000)], ram_mb=0, budget=11500)
    add_model(tmp_path / "other", "idle", "latest", {**QWEN3, "general.name": "idle"}, PLAIN_TENSORS)
    idle = pool.store.get("idle:latest")
    os.truncate(idle.model_path, 5000 * MIB)
    held, _ = pool.acquire(idle, 4096)
    pool.release(held, FOREVER)
    pool.memories = lambda: [card(12000 - held.estimate_mb)]
    pool.memory = lambda: card(12000 - held.estimate_mb)
    plan = pool.plan(model, None)
    assert (plan.ctx, plan.ctx_origin) == (DEFAULT_CTX, "default") and "idle model is unloaded" in plan.ctx_note
    runner, _ = pool.acquire(model, None)
    assert not pool.holds("idle:latest") and runner.plan.ctx == DEFAULT_CTX
    pool.release(runner, FOREVER)
    pool.shutdown()


def test_the_loaded_models_come_off_the_budget_cap(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=1000, cards=[card(24000, 24576)], budget=4000, overhead_mb=100, ram_mb=0)
    alone = pool.plan(model, None).ctx
    add_model(tmp_path / "other", "busy", "latest", QWEN3, PLAIN_TENSORS)
    busy = pool.store.get("busy:latest")
    os.truncate(busy.model_path, 1000 * MIB)
    held, _ = pool.acquire(busy, 4096)
    shared = pool.plan(model, None).ctx
    assert shared < alone and pool.estimate_mb(pool.plan(model, None)) + held.estimate_mb <= 4000
    pool.release(held, FOREVER)
    pool.shutdown()


def test_the_draft_model_s_cache_is_counted_with_the_target_s(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=6000, cards=[card(12000)], draft_mb=1024)
    plan = pool.plan(model, None)
    assert plan.ctx == 19200


def test_the_estimate_adds_the_draft_model_s_cache(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=8192, cards=[card(12000)], draft_mb=1024)
    plan = pool.plan(model, 8192)
    plain, plain_model = an_auto_pool(tmp_path / "plain", QWEN3, weights_mb=8192, cards=[card(12000)])
    assert pool.estimate_mb(plan) - plain.estimate_mb(plain.plan(plain_model, 8192)) == 1024 + 238


def test_a_second_client_gets_the_runner_the_first_loaded_instead_of_a_new_size(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=8192, cards=[card(12000)])
    first, _ = pool.acquire(model, None)
    pool.release(first, FOREVER)
    pool.memories = lambda: [card(1500)]
    second, load_seconds = pool.acquire(model, None)
    pool.release(second, FOREVER)
    assert second is first and load_seconds == 0.0 and len(pool.launcher.launched) == 1
    assert pool.plan(model, None).ctx == first.plan.ctx == 15360
    pool.shutdown()


def test_a_load_in_progress_holds_back_any_other_sizing(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=8192, cards=[card(12000)])
    release = threading.Event()
    started = threading.Event()
    original = pool._launch

    def slow_launch(plan, estimate):
        started.set()
        release.wait(10)
        return original(plan, estimate)
    pool._launch = slow_launch
    loader = threading.Thread(target=lambda: pool.release(*(lambda r: (r[0], FOREVER))(pool.acquire(model, None))))
    loader.start()
    assert started.wait(10)
    seen = {}
    waiter = threading.Thread(target=lambda: seen.update(plan=pool.plan(model, None)))
    waiter.start()
    waiter.join(0.5)
    assert waiter.is_alive()
    pool.memories = lambda: [card(1500)]
    release.set()
    loader.join(10)
    waiter.join(10)
    assert seen["plan"].ctx == 15360 and seen["plan"].ctx_origin == "auto" and len(pool.launcher.launched) == 1
    pool.shutdown()


def test_a_model_loaded_at_the_default_keeps_it_and_is_not_reloaded_when_memory_comes_back(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=8192, cards=[card(2000)], ram_mb=0)
    runner, _ = pool.acquire(model, None)
    pool.release(runner, FOREVER)
    assert (runner.plan.ctx, runner.plan.ctx_origin) == (DEFAULT_CTX, "default")
    pool.memories = lambda: [card(12000 - runner.estimate_mb)]
    again, load_seconds = pool.acquire(model, None)
    pool.release(again, FOREVER)
    assert again is runner and load_seconds == 0.0 and len(pool.launcher.launched) == 1
    pool.shutdown()


def test_a_model_loaded_at_the_default_after_an_idle_one_left_is_not_reloaded_on_its_next_request(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=8192, cards=[card(12000)], ram_mb=0, budget=11500)
    add_model(tmp_path / "other", "idle", "latest", {**QWEN3, "general.name": "idle"}, PLAIN_TENSORS)
    idle = pool.store.get("idle:latest")
    os.truncate(idle.model_path, 5000 * MIB)
    held, _ = pool.acquire(idle, 4096)
    pool.release(held, FOREVER)
    pool.memories = lambda: [card(12000 - held.estimate_mb)]
    pool.memory = lambda: card(12000 - held.estimate_mb)
    first, _ = pool.acquire(model, None)
    pool.release(first, FOREVER)
    pool.memories = lambda: [card(12000 - first.estimate_mb)]
    second, load_seconds = pool.acquire(model, None)
    pool.release(second, FOREVER)
    assert second is first and load_seconds == 0.0 and len(pool.launcher.launched) == 2
    pool.shutdown()


def test_a_loaded_model_does_not_wait_behind_another_model_s_load(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=8192, cards=[card(2000)], ram_mb=0)
    runner, _ = pool.acquire(model, None)
    pool.release(runner, FOREVER)
    seen = {}
    pool.load_lock.acquire()
    waiter = threading.Thread(target=lambda: seen.update(plan=pool.plan(model, None)))
    waiter.start()
    waiter.join(2)
    finished = not waiter.is_alive()
    pool.load_lock.release()
    waiter.join(10)
    assert finished and seen["plan"].ctx == runner.plan.ctx
    pool.shutdown()


def test_no_memory_probe_runs_while_the_pool_state_lock_is_held(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=8192, cards=[card(12000)])
    first, _ = pool.acquire(model, 4096)
    pool.release(first, FOREVER)
    held_during_probe = []

    def probe():
        free = pool.state.acquire(blocking=False)
        held_during_probe.append(not free)
        if free:
            pool.state.release()
        return {}
    pool.process_memory = probe
    pool.plan(model, None)
    assert held_during_probe == [False]
    pool.shutdown()


def test_the_measured_memory_of_the_runner_being_replaced_is_what_comes_back(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=8192, cards=[card(12000)])
    first, _ = pool.acquire(model, 4096)
    pool.release(first, FOREVER)
    pool.process_memory = lambda: {first.process.pid: 1000}
    assert pool.plan(model, None).ctx == 20992
    pool.process_memory = lambda: {}
    assert pool.plan(model, None).ctx > 20992
    pool.shutdown()


def test_an_explicit_auto_ctx_true_stays_on_with_default_ctx_as_its_floor(tmp_path):
    roomy, roomy_model = an_auto_pool(tmp_path / "roomy", QWEN3, weights_mb=1000, cards=[card(24000, 24576)], default_ctx=24576,
                                      auto_ctx=True)
    plan = roomy.plan(roomy_model, None)
    assert (plan.ctx, plan.ctx_origin) == (40960, "auto")
    tight, tight_model = an_auto_pool(tmp_path / "tight", QWEN3, weights_mb=8192, cards=[card(12000)], default_ctx=24576, auto_ctx=True)
    plan = tight.plan(tight_model, None)
    assert (plan.ctx, plan.ctx_origin) == (24576, "default")
    off, off_model = an_auto_pool(tmp_path / "off", QWEN3, weights_mb=1000, cards=[card(24000, 24576)], default_ctx=24576, auto_ctx=False)
    assert off.plan(off_model, None).ctx_origin == "default"


def test_a_projector_counts_as_weights_and_its_buffer_is_set_aside(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=6000, cards=[card(12000)], projector_mb=2000)
    plan = pool.plan(model, None)
    assert plan.ctx == 13568
    plain, plain_model = an_auto_pool(tmp_path / "plain", QWEN3, weights_mb=8000, cards=[card(12000)])
    assert plain.plan(plain_model, None).ctx == 16640


def test_the_launch_environment_is_the_engine_s_own_with_only_the_library_path_added(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    for auto in (True, False):
        pool, model = an_auto_pool(tmp_path / str(auto), QWEN3, weights_mb=1000, cards=[card(12000)], auto_ctx=auto)
        runner, _ = pool.acquire(model, None)
        environment = pool.launcher.environments[0]
        assert "CUDA_DEVICE_ORDER" not in environment
        assert set(environment) - set(os.environ) <= {"LD_LIBRARY_PATH"}
        assert {key: value for key, value in environment.items() if key != "LD_LIBRARY_PATH"} == \
            {key: value for key, value in os.environ.items() if key != "LD_LIBRARY_PATH"}
        pool.release(runner, FOREVER)
        pool.shutdown()


def two_unequal_cards():
    return [card(12000), card(8000, 8192)]


def test_a_subset_of_unequal_cards_is_sized_from_the_smallest_ones_because_the_cuda_order_is_unknown(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=5000, cards=two_unequal_cards())
    plan = pool.plan(model, None)
    assert (plan.ctx, plan.ctx_free_mb) == (12800, 8000)


def test_all_cards_and_equal_cards_need_no_guess_about_the_order(tmp_path, monkeypatch):
    pool, model = an_auto_pool(tmp_path / "all", QWEN3, weights_mb=5000, cards=two_unequal_cards())
    assert pool.plan(model, None).ctx == 40960
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setattr(gpu, "nvidia_names", lambda: ["RTX 3060", "RTX 3060"])
    alike, alike_model = an_auto_pool(tmp_path / "alike", QWEN3, weights_mb=5000, cards=[card(2000), card(11000)])
    assert alike.plan(alike_model, None).ctx_free_mb == 11000


def test_equal_sized_cards_of_different_models_are_sized_from_the_smallest_free_memory(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    for names in (["RTX 3060", "RTX 4070"], [], ["RTX 3060"]):
        monkeypatch.setattr(gpu, "nvidia_names", lambda names=names: names)
        pool, model = an_auto_pool(tmp_path / str(len(names)) / (names[-1] if names else "x"), QWEN3, weights_mb=5000,
                                   cards=[card(2000), card(11000)])
        assert pool.plan(model, None).ctx_free_mb == 2000 or pool.plan(model, None).ctx_origin == "default"


def test_a_card_listed_twice_or_a_lowercase_uuid_prefix_means_the_default(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "nvidia_uuids", lambda: ["GPU-ab12cd", "GPU-ef34"])
    for visible in ("GPU-ab12,GPU-ab12", "GPU-ab12,GPU-ab12cd", "gpu-ab12", "GPU-ab12, 0", "0,0"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
        pool, model = an_auto_pool(tmp_path / visible.replace(",", "_").replace(" ", ""), QWEN3, weights_mb=5000,
                                   cards=[card(6000), card(6000)])
        assert pool.plan(model, None).ctx_origin == "default", visible


def test_two_identical_cards_named_by_different_uuids_are_both_counted():
    cards = [card(9000), card(9000)]
    assert gpu.cards_by_uuid(cards, ["GPU-a1", "GPU-b2"], "GPU-a,GPU-b") == cards
    assert gpu.cards_by_uuid(cards, ["GPU-a1", "GPU-b2"], "GPU-a,GPU-a") is None


def test_an_invalid_index_ends_the_visible_list_so_a_mistyped_variable_leaves_no_cards_and_the_default(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,0")
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=1000, cards=[card(12000)])
    plan = pool.plan(model, None)
    assert (plan.ctx, plan.ctx_origin) == (DEFAULT_CTX, "default") and plan.ctx_note


def test_the_gpu_prefix_must_be_upper_case_and_the_last_cache_type_flag_wins():
    assert gpu.names_cards_by_uuid("GPU-ab12") and not gpu.names_cards_by_uuid("gpu-ab12")
    assert cache_types_in(["-ctv", "f16", "-ctv", "q8_0"], "q8_0") == ["q8_0", "q8_0"]
    assert cache_types_in(["-ctv", "q8_0", "-ctv", "f16"], "q8_0") == ["q8_0", "f16"]


def test_a_uuid_list_one_shorter_than_the_cards_is_not_matched(monkeypatch):
    cards = [card(2000), card(11000)]
    assert gpu.cards_by_uuid(cards, ["GPU-aaaa"], "GPU-aaaa") is None
    assert gpu.cards_by_uuid(cards, ["GPU-aaaa", "GPU-bbbb"], "GPU-aaaa") == [cards[0]]


def test_cards_named_by_uuid_in_the_visible_devices_variable_are_matched_exactly(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "nvidia_uuids", lambda: ["GPU-aaaa1111", "GPU-bbbb2222"])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaaa")
    pool, model = an_auto_pool(tmp_path / "first", QWEN3, weights_mb=5000, cards=two_unequal_cards())
    assert pool.plan(model, None).ctx_free_mb == 12000
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-bbbb2222")
    other, other_model = an_auto_pool(tmp_path / "second", QWEN3, weights_mb=5000, cards=two_unequal_cards())
    assert other.plan(other_model, None).ctx_free_mb == 8000


def test_a_uuid_that_matches_no_card_or_several_means_the_default(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "nvidia_uuids", lambda: ["GPU-aaaa1111", "GPU-aaaa2222"])
    for visible in ("GPU-cccc", "GPU-aaaa"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
        pool, model = an_auto_pool(tmp_path / visible, QWEN3, weights_mb=5000, cards=two_unequal_cards())
        plan = pool.plan(model, None)
        assert (plan.ctx, plan.ctx_origin) == (DEFAULT_CTX, "default")
    monkeypatch.setattr(gpu, "nvidia_uuids", lambda: [])
    pool, model = an_auto_pool(tmp_path / "none", QWEN3, weights_mb=5000, cards=two_unequal_cards())
    assert pool.plan(model, None).ctx_origin == "default"


def test_the_uuid_listing_reads_one_id_per_card(monkeypatch):
    monkeypatch.setattr(gpu, "_output", lambda command: "GPU-aaaa\nGPU-bbbb\n" if "--query-gpu=uuid" in command else None)
    assert gpu.nvidia_uuids() == ["GPU-aaaa", "GPU-bbbb"]


def test_cache_types_set_in_extra_args_decide_whether_flash_attention_is_assumed(tmp_path):
    cases = [([], 40960), (["-ctv", "f16"], 28928), (["--cache-type-k", "bf16"], 28928), (["-ctk=f32"], 28928),
             (["--cache-type-v=f16"], 28928), (["-ctk", "q4_0", "-ctv", "q8_0"], 40960), (["-ctv"], 40960)]
    for index, (extra, expected) in enumerate(cases):
        pool, model = an_auto_pool(tmp_path / str(index), QWEN3, weights_mb=6000, cards=[card(12000)], flash_attn="auto",
                                   extra_args={"auto:latest": extra} if extra else {})
        assert pool.plan(model, None).ctx == expected, extra


def test_a_failing_second_memory_read_falls_back_to_the_default_without_an_error(tmp_path):
    cards = [card(4000)]
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=9000, cards=cards)
    reads = []

    def flaky():
        reads.append(1)
        return list(cards) if len(reads) == 1 else []
    pool.memories = flaky
    plan = pool.plan(model, None)
    assert (plan.ctx, plan.ctx_origin) == (DEFAULT_CTX, "default")
    assert plan.ctx_note == "free memory could not be read, so default_ctx is used"


def test_a_size_taken_from_a_runner_that_was_evicted_meanwhile_is_measured_again(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=8192, cards=[card(12000)])
    first, _ = pool.acquire(model, None)
    pool.release(first, FOREVER)
    original_reuse = pool._reuse
    evicted = []

    def evict_once(plan):
        if not evicted:
            evicted.append(1)
            pool._retire(model.name)
            pool.memories = lambda: [card(5000)]
        return original_reuse(plan)
    pool._reuse = evict_once
    second, _ = pool.acquire(model, None)
    assert second.plan.ctx < first.plan.ctx and not second.plan.ctx_held
    pool.shutdown()


def test_two_models_load_one_after_the_other_with_auto_on(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=3000, cards=[card(12000)], budget=11500)
    add_model(tmp_path / "other", "second", "latest", QWEN3, PLAIN_TENSORS)
    second = pool.store.get("second:latest")
    os.truncate(second.model_path, 3000 * MIB)
    first_runner, _ = pool.acquire(model, None)
    pool.release(first_runner, FOREVER)
    second_runner, _ = pool.acquire(second, None)
    pool.release(second_runner, FOREVER)
    assert len(pool.launcher.launched) == 2
    assert pool.estimate_mb(first_runner.plan) <= 11500 and pool.estimate_mb(second_runner.plan) <= 11500
    pool.shutdown()


def test_the_loaded_model_list_reports_where_the_context_came_from(tmp_path):
    pool, model = an_auto_pool(tmp_path, QWEN3, weights_mb=8192, cards=[card(12000)])
    runner, _ = pool.acquire(model, None)
    entry = server.ps_entry(runner)
    assert entry["context_length"] == 15360 and entry["context_origin"] == "auto"
    assert entry["context_free_mb"] == 12000 and entry["context_placement"] == "gpu" and entry["context_note"] == ""
    pool.release(runner, FOREVER)
    asked, _ = pool.acquire(model, 4096)
    assert server.ps_entry(asked)["context_origin"] == "request"
    assert server.ps_entry(asked)["context_free_mb"] is None
    pool.shutdown()


def test_auto_can_be_switched_off(tmp_path):
    config = Config(store=str(tmp_path / "own"), auto_ctx=False)
    assert config.auto_ctx is False
    with pytest.raises(ValueError, match="auto_ctx"):
        Config(store=str(tmp_path / "own"), auto_ctx="yes")


def test_every_card_is_read_not_just_the_largest(monkeypatch):
    monkeypatch.setattr(gpu, "_output", lambda command: "12288, 700\n8192, 100\n")
    assert [card.free_mb for card in gpu.card_memories("cuda")] == [11588, 8092]
    assert gpu.card_memory("cuda").free_mb == 11588
    assert gpu.card_memories("cpu") == []


def meminfo_with(tmp_path, kib=32768000):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal: 65536000 kB\nMemFree: 1000 kB\nMemAvailable: {kib} kB\n")
    return meminfo


def test_free_ram_comes_from_the_available_line(tmp_path):
    nothing = tmp_path / "no-cgroup"
    assert gpu.host_memory_available_mb(meminfo_with(tmp_path), nothing, tmp_path / "no-listing") == 32000
    (tmp_path / "meminfo").write_text("MemTotal: 1 kB\n")
    assert gpu.host_memory_available_mb(tmp_path / "meminfo", nothing, tmp_path / "no-listing") is None
    assert gpu.host_memory_available_mb(tmp_path / "missing", nothing, tmp_path / "no-listing") is None


def write_level(folder, limit_mb, usage_mb, v1=False):
    folder.mkdir(parents=True, exist_ok=True)
    limit_name, usage_name = ("memory.limit_in_bytes", "memory.usage_in_bytes") if v1 else ("memory.max", "memory.current")
    (folder / limit_name).write_text(("max" if limit_mb is None else str(limit_mb * MIB)) + "\n")
    (folder / usage_name).write_text(str(usage_mb * MIB) + "\n")


def test_the_service_s_own_version_two_cgroup_limit_caps_the_ram_figure(tmp_path):
    root = tmp_path / "cgroup"
    write_level(root, None, 9000)
    write_level(root / "system.slice", None, 8000)
    write_level(root / "system.slice" / "arty-engine.service", 5 * 1024, 1024)
    listing = tmp_path / "listing"
    listing.write_text("0::/system.slice/arty-engine.service\n")
    assert gpu.cgroup_room_mb(root, listing) == 4 * 1024
    assert gpu.host_memory_available_mb(meminfo_with(tmp_path), root, listing) == 4 * 1024


def test_the_smallest_limit_on_the_way_up_wins(tmp_path):
    root = tmp_path / "cgroup"
    write_level(root / "machine.slice", 6 * 1024, 5 * 1024)
    write_level(root / "machine.slice" / "container", 20 * 1024, 1024)
    listing = tmp_path / "listing"
    listing.write_text("0::/machine.slice/container\n")
    assert gpu.cgroup_room_mb(root, listing) == 1024


@pytest.mark.parametrize("v1, own, folder", [(False, "0::/engine", "engine"), (True, "4:memory:/engine", "memory/engine")])
def test_files_the_kernel_keeps_in_memory_count_as_room_only_when_asked(tmp_path, v1, own, folder):
    root = tmp_path / "cgroup"
    write_level(root / folder, 6500, 6400, v1=v1)
    prefix = "total_" if v1 else ""
    own_numbers = "active_file 1\ninactive_file 1\n" if v1 else ""
    (root / folder / "memory.stat").write_text(f"anon 5\n{own_numbers}{prefix}active_file {1000 * MIB}\n{prefix}inactive_file {2000 * MIB}\n")
    listing = tmp_path / "listing"
    listing.write_text(f"{own}\n")
    assert gpu.cgroup_room_mb(root, listing) == 100
    assert gpu.cgroup_room_mb(root, listing, file_cache_is_room=True) == 3100


def test_a_limit_without_numbers_of_the_kept_files_counts_everything_as_used(tmp_path):
    root = tmp_path / "cgroup"
    write_level(root, 6500, 6400)
    assert gpu.cgroup_room_mb(root, tmp_path / "no-listing", file_cache_is_room=True) == 100
    assert gpu.cgroup_room_mb(tmp_path / "empty", tmp_path / "no-listing", file_cache_is_room=True) is None


def test_a_version_one_memory_controller_limit_caps_the_ram_figure(tmp_path):
    root = tmp_path / "cgroup"
    write_level(root / "memory" / "system.slice" / "arty-engine.service", 4 * 1024, 1024, v1=True)
    listing = tmp_path / "listing"
    listing.write_text("12:cpu,cpuacct:/system.slice\n4:memory:/system.slice/arty-engine.service\n")
    assert gpu.cgroup_room_mb(root, listing) == 3 * 1024
    (root / "memory" / "system.slice" / "arty-engine.service" / "memory.limit_in_bytes").write_text("9223372036854771712\n")
    assert gpu.cgroup_room_mb(root, listing) is None


def test_a_container_that_sees_only_its_own_root_is_read_at_the_root(tmp_path):
    root = tmp_path / "cgroup"
    write_level(root, 2 * 1024, 512)
    listing = tmp_path / "listing"
    listing.write_text("0::/../../machine.slice/payload\n")
    assert gpu.cgroup_room_mb(root, listing) == 1536
    assert gpu.cgroup_room_mb(root, tmp_path / "unreadable") == 1536
    assert gpu.cgroup_room_mb(tmp_path / "empty", tmp_path / "unreadable") is None


def test_a_default_left_out_of_the_config_is_told_from_the_same_value_written_in_it(tmp_path):
    path = tmp_path / "engine.json"
    path.write_text(json.dumps({"batch": 1024, "kv_cache_type": "q8_0"}))
    config = load_config(str(path))
    assert [config.is_given(name) for name in ("batch", "kv_cache_type", "ubatch")] == [True, True, False]
    assert (config.batch, config.kv_cache_type, config.ubatch) == (Config().batch, Config().kv_cache_type, Config().ubatch)
