import json
import logging
import os
import threading

import pytest

from arty_engine import backend as backends
from arty_engine import gpu, mac, server
from arty_engine.autoctx import MemoryReading
from arty_engine.backend import Backend, resolve_backend
from arty_engine.config import Config, load_config
from arty_engine.gpu import GpuMemory
from arty_engine.hardware import read_hardware
from arty_engine.runner import FOREVER, RunnerPool
from arty_engine.server import Engine, EngineServer, make_handler
from arty_engine.store import ModelStore
from arty_engine.suggest import room_on
from arty_engine.system import LINUX, MAC, WINDOWS, System
from engine_harness import http_json
from fake_mac import apple_silicon, intel_mac, run_on
from fake_runner import FakeLauncher
from fake_store import QWEN3, add_model
from test_autoctx import MIB, MOE, PLAIN_TENSORS
from test_tuning import eight_cores

METAL = Backend("metal", "a test", "/opt/runtime/server", ())
LIMIT_OF_16_GB = 10922


@pytest.mark.parametrize(("limit", "expected"), [
    ("0\n", LIMIT_OF_16_GB), (None, LIMIT_OF_16_GB), ("nonsense", LIMIT_OF_16_GB), ("12288\n", 12288), ("99999\n", 16384),
    ("9" * 5000, LIMIT_OF_16_GB), ("\u0661\u0662\u0662\u0668\u0668", LIMIT_OF_16_GB), ("\u00b2", LIMIT_OF_16_GB)],
    ids=["left to macOS", "not there", "no number", "set by the owner", "more than is fitted", "endless", "other digits", "no digit"])
def test_the_card_of_a_mac_gets_the_part_of_the_memory_the_system_allows(monkeypatch, limit, expected):
    run_on(monkeypatch, apple_silicon(free_mb=16000, limit=limit))
    memory = gpu.card_memory("metal")
    assert (memory.total_mb, memory.free_mb) == (expected, min(expected, 16000 - mac.KEPT_FOR_THE_SYSTEM_MB))


def test_a_card_whose_memory_cannot_be_read_is_unknown(monkeypatch):
    run_on(monkeypatch, System(MAC, "arm64", lambda command: None))
    assert gpu.card_memory("metal") is None and gpu.card_memories("metal") == [] and gpu.card_metrics("metal") == []
    listed, = gpu.listed_cards("metal")
    assert listed.name == "Apple graphics" and listed.memory is None


def test_what_other_programs_use_is_missing_on_the_card_too(monkeypatch):
    run_on(monkeypatch, apple_silicon(free_mb=6000))
    expected = GpuMemory(LIMIT_OF_16_GB, LIMIT_OF_16_GB - 3952, "vm_stat and sysctl")
    assert gpu.card_memory("metal") == expected and gpu.card_memories("metal") == [expected]
    listed, = gpu.listed_cards("metal")
    assert (listed.id, listed.name, listed.memory) == ("", "Apple M2", expected)
    metrics, = gpu.card_metrics("metal")
    assert metrics.describe()["name"] == "Apple M2" and metrics.describe()["free_mb"] == 3952
    run_on(monkeypatch, apple_silicon(free_mb=1000))
    assert gpu.card_memory("metal").free_mb == 0


@pytest.mark.parametrize(("own", "name", "words"), [(apple_silicon(), "metal", "Apple Silicon"), (intel_mac(), "cpu", "Intel processor")])
def test_auto_takes_metal_on_apple_silicon_and_the_processor_on_intel(monkeypatch, own, name, words):
    run_on(monkeypatch, own)
    backend = resolve_backend(Config(), backends.Machine())
    assert backend.name == name and backend.reason.startswith("auto: ") and words in backend.reason
    assert resolve_backend(Config(gpu_backend="cpu"), backends.Machine()).name == "cpu"


def test_metal_has_a_runtime_of_its_own_and_hides_nothing_from_a_load_on_the_processor(monkeypatch):
    run_on(monkeypatch, apple_silicon())
    config = Config(gpu_backend="metal", runtimes={"metal": {"runner_binary": "/opt/metal/server"}})
    backend = resolve_backend(config, backends.Machine())
    assert (backend.name, backend.reason, backend.runner_binary) == ("metal", "set in the config", "/opt/metal/server")
    assert backend.cpu_only_environment == {} and backend.shares_memory_with_the_processor


@pytest.mark.parametrize(("own", "name", "words"), [
    (System(LINUX, "x86_64"), "metal", "one of auto, cuda, rocm, vulkan, cpu, not 'metal'; metal runs only on a Mac with Apple Silicon"),
    (System(WINDOWS, "AMD64"), "metal", "metal runs only on a Mac with Apple Silicon"),
    (intel_mac(), "metal", "one of auto, cpu, not 'metal'; metal runs only on a Mac with Apple Silicon"),
    (apple_silicon(), "cuda", "one of auto, metal, cpu, not 'cuda'; on a Mac models run on Apple Silicon with metal, or on the processor"),
    (intel_mac(), "vulkan", "on a Mac models run on"), (apple_silicon(), ["metal"], "one of auto, metal, cpu"),
], ids=["Linux", "Windows", "metal on Intel", "cuda on a Mac", "vulkan on a Mac", "a list"])
def test_a_backend_the_system_cannot_have_is_refused_in_plain_words(monkeypatch, tmp_path, own, name, words):
    run_on(monkeypatch, own)
    file = tmp_path / "engine.json"
    file.write_text(json.dumps({"gpu_backend": name}))
    with pytest.raises(ValueError) as refused:
        load_config(str(file))
    assert words in str(refused.value)


def mac_pool(tmp_path, monkeypatch, own: System, metadata=QWEN3, weights_mb: int = 4000, **settings) -> RunnerPool:
    run_on(monkeypatch, own)
    config = Config(**{"store": str(tmp_path / "own"), "state_dir": str(tmp_path / "state"), "runner_binary": "/opt/runtime/server",
                       "vram_budget_mb": 100000, "load_overhead_mb": 100, "library_path": [], **settings})
    for name in ("auto", "other"):
        add_model(tmp_path / "own", name, "latest", metadata, PLAIN_TENSORS)
    store = ModelStore(config.roots)
    for name in ("auto", "other"):
        os.truncate(store.get(name).model_path, weights_mb * MIB)
    return RunnerPool(config, store, launcher=FakeLauncher(), backend=METAL, processor=eight_cores())


def test_the_budget_never_passes_what_the_card_of_a_mac_may_use(tmp_path, monkeypatch):
    assert mac_pool(tmp_path / "large", monkeypatch, apple_silicon()).config.vram_budget_mb == LIMIT_OF_16_GB
    assert mac_pool(tmp_path / "small", monkeypatch, apple_silicon(), vram_budget_mb=6000).config.vram_budget_mb == 6000
    unreadable = System(MAC, "arm64", lambda command: None)
    assert mac_pool(tmp_path / "unknown", monkeypatch, unreadable).config.vram_budget_mb == 100000


@pytest.mark.parametrize(("asked", "expected"), [
    (100000, {"vram_budget_mb": LIMIT_OF_16_GB, "vram_budget_lowered_from_mb": 100000}), (6000, {"vram_budget_mb": 6000})])
def test_the_status_shows_the_budget_that_counts_and_the_one_it_was_lowered_from(tmp_path, monkeypatch, asked, expected):
    pool = mac_pool(tmp_path, monkeypatch, apple_silicon(), vram_budget_mb=asked)
    config = Config(store=str(tmp_path / "own"), state_dir=str(tmp_path / "state"), vram_budget_mb=asked)
    http = EngineServer(("127.0.0.1", 0), make_handler(Engine(config, pool=pool, store=pool.store)))
    threading.Thread(target=http.serve_forever, daemon=True).start()
    try:
        status = http_json(f"http://127.0.0.1:{http.server_address[1]}/api/status")
    finally:
        http.shutdown()
        http.server_close()
        pool.shutdown()
    assert {name: status[name] for name in status if name.startswith("vram_budget")} == expected


@pytest.mark.parametrize(("asked", "words"), [
    (100000, "VRAM budget 10922 MiB (lowered from 100000 MiB, the system lets its graphics use no more)"), (6000, "VRAM budget 6000 MiB")])
def test_the_log_shows_the_budget_that_counts_and_the_one_it_was_lowered_from(tmp_path, monkeypatch, caplog, asked, words):
    class Stopped(Exception):
        pass

    def stop(_server):
        raise Stopped()
    run_on(monkeypatch, apple_silicon())
    monkeypatch.setattr(EngineServer, "serve_forever", stop)
    with caplog.at_level(logging.INFO), pytest.raises(Stopped):
        server.serve(Config(listen="127.0.0.1:0", store=str(tmp_path / "own"), state_dir=str(tmp_path / "state"), vram_budget_mb=asked))
    started, = [message for message in caplog.messages if ", models from " in message]
    assert started.endswith(f", {words}")


def test_two_models_that_do_not_fit_together_are_not_both_kept(tmp_path, monkeypatch):
    pool = mac_pool(tmp_path, monkeypatch, apple_silicon(free_mb=15000), weights_mb=6000, default_ctx=2048, auto_ctx=False)
    for name in ("auto", "other"):
        runner, _ = pool.acquire(pool.store.get(name), None)
        pool.release(runner, FOREVER)
    assert [runner.name for runner in pool.loaded()] == ["other:latest"]
    pool.shutdown()


@pytest.mark.parametrize(("own", "expected"), [
    (apple_silicon(free_mb=12000), MemoryReading((9952,), 0, LIMIT_OF_16_GB)),
    (apple_silicon(free_mb=15000), MemoryReading((LIMIT_OF_16_GB,), 2030, LIMIT_OF_16_GB)),
], ids=["the memory is the limit", "the share of the card is the limit"])
def test_memory_the_card_can_use_is_not_offered_again_as_ram(tmp_path, monkeypatch, own, expected):
    pool = mac_pool(tmp_path, monkeypatch, own)
    assert pool.free_memory_for("auto:latest", {}, False) == expected
    assert pool.free_memory_for("auto:latest", {}, True).ram_free_mb == gpu.host_memory_available_mb()


def test_a_model_that_is_reloaded_never_makes_the_card_larger_than_its_share(tmp_path, monkeypatch):
    pool = mac_pool(tmp_path, monkeypatch, apple_silicon(free_mb=15000), default_ctx=2048, auto_ctx=False)
    runner, _ = pool.acquire(pool.store.get("auto"), None)
    pool.release(runner, FOREVER)
    assert pool.free_memory_for("auto:latest", {}, False).gpu_free_mb == (LIMIT_OF_16_GB,)
    pool.shutdown()


def test_experts_do_not_go_into_ram_the_card_already_counted(tmp_path, monkeypatch):
    sparse = {**MOE, "general.architecture": "qwen3moe"}
    pool = mac_pool(tmp_path, monkeypatch, apple_silicon(free_mb=12000), sparse, weights_mb=11000)
    plan = pool.plan(pool.store.get("auto"), None)
    assert (plan.ctx_origin, plan.ctx) == ("default", 12288)


def test_the_part_of_a_model_that_stays_off_a_card_counts_where_memory_is_shared(tmp_path, monkeypatch):
    pool = mac_pool(tmp_path, monkeypatch, apple_silicon(), auto_ctx=False)
    model = pool.store.get("auto")
    whole = pool.estimate_mb(pool.plan(model, 2048))
    model.gguf.per_layer_embedding_bytes = 1000 * MIB
    assert pool.estimate_mb(pool.plan(model, 2048)) == whole
    pool.backend = Backend("cuda", "a test", "/opt/runtime/server", ())
    assert pool.estimate_mb(pool.plan(model, 2048)) == whole - 1000


def test_the_status_and_the_suggestions_count_the_shared_memory_once(tmp_path, monkeypatch):
    pool = mac_pool(tmp_path, monkeypatch, apple_silicon(free_mb=12000))
    engine = Engine(pool.config, pool=pool, store=pool.store)
    engine.hardware = read_hardware(pool.config, METAL)
    shown = engine.hardware.describe(METAL, pool.memory(), pool.ram())
    assert shown["ram"] == {"total_mb": 16384, "available_mb": 12000} and shown["vram"] == {"total_mb": LIMIT_OF_16_GB, "free_mb": 9952}
    assert shown["device"] == {"name": "Apple M2", "vendor": "Apple", "kind": "integrated"}
    assert shown["advice"] == "models run on the integrated graphics with metal, which share the computer's memory"
    room = room_on(engine, False)
    assert (room.usable_mb, room.spill_mb) == (9952 - 995 - 100, 0)


def test_an_intel_mac_shows_no_device_in_use(monkeypatch):
    run_on(monkeypatch, intel_mac())
    shown = read_hardware(Config(), resolve_backend(Config(), backends.Machine())).describe(Backend("cpu", "", "", ()), None, 1)
    assert (shown["device"], shown["devices"], shown["advice"]) == (None, [], "models run on the processor")


def test_a_model_on_a_mac_starts_on_its_share_of_the_card(tmp_path, monkeypatch):
    pool = mac_pool(tmp_path, monkeypatch, apple_silicon())
    runner, _ = pool.acquire(pool.store.get("auto"), None)
    pool.release(runner, FOREVER)
    launched, = pool.launcher.launched
    assert "DYLD_LIBRARY_PATH" in pool.launcher.environments[0] and "-ngl" not in launched.arguments
    pool.shutdown()
