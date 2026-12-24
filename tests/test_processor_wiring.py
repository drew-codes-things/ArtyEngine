import json
import math
from dataclasses import replace

import pytest

from arty_engine import processor, server, stopping
from arty_engine import runner as runner_module
from arty_engine.autoctx import PLACEMENT_GPU_AND_RAM
from arty_engine.backend import Backend
from arty_engine.config import Config
from arty_engine.gpu import GpuMemory
from arty_engine.processor import (LINUX, NOT_ON_THE_PROCESSOR, OTHER_RUNTIME, SET_BY_HAND, UNREADABLE, Core, Processor,
                                   choose_threads)
from arty_engine.rpc import RpcWorker
from arty_engine.runner import FOREVER, RunnerPool
from arty_engine.store import ModelStore
from engine_harness import RunningEngine, http_json
from fake_runner import FakeLauncher
from fake_store import QWEN3, add_model, build_store

RELEASE_FOLDER = "runtime-b12110-linux-x64"
MODEL = "qwen3:14b"
EMBEDDER = "nomic-embed-text:latest"


def hybrid():
    cores = tuple(Core((2 * core, 2 * core + 1)) for core in range(6)) + tuple(Core((12 + core,), fast=False) for core in range(8))
    return Processor(LINUX, cores, 20, 1)


def make_pool(tmp_path, found=None, folder=RELEASE_FOLDER, cards=((12288, 0),), backend=None, **settings):
    config = Config(store=str(tmp_path / "own"), model_roots=[str(tmp_path / "other")], state_dir=str(tmp_path / "state"),
                    runner_binary=str(tmp_path / folder / "arty-runtime-server"), load_overhead_mb=100, auto_ctx=False, **settings)
    build_store(tmp_path / "other")
    memories = [GpuMemory(total_mb=total, used_mb=used) for total, used in cards]
    launcher = FakeLauncher()
    pool = RunnerPool(config, ModelStore(config.roots), launcher=launcher, memory=lambda: memories[0], memories=lambda: memories,
                      processor=found or hybrid(), backend=backend)
    return pool, launcher


def loaded_arguments(pool, launcher, model=MODEL, cpu_only=True, load_options=None):
    runner, _ = pool.acquire(pool.store.get(model), 1024, cpu_only, load_options)
    pool.release(runner, FOREVER)
    pool.shutdown()
    return launcher.launched[-1].arguments, runner.plan.thread_choice


def thread_arguments(arguments):
    return {flag: arguments[arguments.index(flag) + 1] for flag in ("-t", "-tb", "-C", "-Cb") if flag in arguments}


CHOSEN = {"-t": "5", "-tb": "14", "-C": "fff", "-Cb": "fffff"}


def test_a_processor_load_gets_the_chosen_threads(tmp_path):
    arguments, _ = loaded_arguments(*make_pool(tmp_path))
    assert thread_arguments(arguments) == CHOSEN


def test_a_machine_without_a_card_gets_them_for_every_request(tmp_path):
    binary = str(tmp_path / RELEASE_FOLDER / "arty-runtime-server")
    pool, launcher = make_pool(tmp_path, backend=Backend("cpu", "test", binary, ()))
    arguments, _ = loaded_arguments(pool, launcher, cpu_only=False)
    assert thread_arguments(arguments) == CHOSEN


def test_a_model_that_fits_on_the_card_is_left_alone(tmp_path):
    arguments, choice = loaded_arguments(*make_pool(tmp_path), cpu_only=False)
    assert thread_arguments(arguments) == {} and choice.why == NOT_ON_THE_PROCESSOR


def test_a_model_larger_than_every_card_together_runs_partly_on_the_processor(tmp_path):
    full = ((12288, 12287),)
    arguments, _ = loaded_arguments(*make_pool(tmp_path / "one", cards=full), cpu_only=False)
    assert thread_arguments(arguments) == CHOSEN
    arguments, _ = loaded_arguments(*make_pool(tmp_path / "two", cards=(*full, (12288, 0))), cpu_only=False)
    assert thread_arguments(arguments) == {}


@pytest.mark.parametrize("settings, tuned", [
    ({"gpu_layers": 30}, True), ({"gpu_layers": 0}, True), ({"gpu_layers": "all"}, False), ({"gpu_layers": 99}, False),
    ({"tensor_overrides": ["blk\\.1\\.=CPU"]}, True), ({"tensor_overrides": ["blk\\.1\\.=CUDA0"]}, False),
    ({"kv_offload": False}, True), ({"kv_offload": True}, False), ({"cpu_moe": True}, False),
])
def test_a_layout_set_by_hand_says_whether_the_processor_works(tmp_path, settings, tuned):
    arguments, _ = loaded_arguments(*make_pool(tmp_path, model_settings={MODEL: settings}), cpu_only=False)
    assert thread_arguments(arguments) == (CHOSEN if tuned else {})


def test_experts_kept_off_the_card_run_on_the_processor(tmp_path):
    add_model(tmp_path / "other", "experts", "latest", QWEN3, {"blk.0.ffn_down_exps.weight": (8, 8), "blk.0.w": (8, 8)})
    pool, launcher = make_pool(tmp_path, model_settings={"experts": {"cpu_moe": True}})
    model = pool.store.get("experts")
    model.gguf.expert_bytes = 256
    plan = pool.plan(model, 1024)
    assert pool._thread_choice(plan).settings == {"threads": 5, "prompt_threads": 14}


def test_a_request_for_some_layers_counts(tmp_path):
    arguments, _ = loaded_arguments(*make_pool(tmp_path), cpu_only=False, load_options={"gpu_layers": 12})
    assert thread_arguments(arguments) == CHOSEN


@pytest.mark.parametrize("settings, load_options, expected", [
    ({"model_settings": {MODEL: {"threads": 3}}}, None, {"-t": "3"}),
    ({"model_settings": {MODEL: {"threads": 3, "prompt_threads": 9}}}, None, {"-t": "3", "-tb": "9"}),
    ({}, {"threads": 2}, {"-t": "2"}),
    ({"extra_args": {MODEL: ["--threads", "4"]}}, None, {}),
    ({"extra_args": {MODEL: ["--cpu-mask=3"]}}, None, {}),
])
def test_threads_set_by_hand_always_win(tmp_path, settings, load_options, expected):
    arguments, choice = loaded_arguments(*make_pool(tmp_path, **settings), load_options=load_options)
    assert thread_arguments(arguments) == expected and choice.why == SET_BY_HAND


def test_threads_set_in_the_environment_win(tmp_path, monkeypatch):
    monkeypatch.setenv(processor.THREADS_VARIABLE, "4")
    assert thread_arguments(loaded_arguments(*make_pool(tmp_path))[0]) == {}


def test_prompt_threads_alone_replace_only_the_prompt_choice(tmp_path):
    arguments, _ = loaded_arguments(*make_pool(tmp_path, model_settings={MODEL: {"prompt_threads": 9}}))
    assert thread_arguments(arguments) == {**CHOSEN, "-tb": "9"}


@pytest.mark.parametrize("settings", [{"model_settings": {MODEL: {"numa": "distribute"}}},
                                      {"extra_args": {MODEL: ["--numa", "isolate"]}}])
def test_a_numa_setting_places_the_threads_itself(tmp_path, settings):
    assert thread_arguments(loaded_arguments(*make_pool(tmp_path, **settings))[0]) == {"-t": "5", "-tb": "14"}


def test_a_runtime_from_elsewhere_gets_no_new_arguments(tmp_path):
    arguments, choice = loaded_arguments(*make_pool(tmp_path, folder="build"))
    assert thread_arguments(arguments) == {} and choice.why == OTHER_RUNTIME


def test_an_unreadable_processor_changes_no_load(tmp_path):
    arguments, choice = loaded_arguments(*make_pool(tmp_path, found=Processor(LINUX)))
    assert thread_arguments(arguments) == {} and choice.why == UNREADABLE


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "4"])
def test_prompt_threads_are_checked_like_threads(value):
    with pytest.raises(ValueError, match="prompt_threads must be a whole number of at least 1"):
        Config(model_settings={MODEL: {"prompt_threads": value}})


def test_the_state_routes_show_the_processor_the_choice_and_why(tmp_path):
    binary = tmp_path / RELEASE_FOLDER / "arty-runtime-server"
    running = RunningEngine(tmp_path, {}, runner_binary=str(binary), default_keep_alive="-1")
    running.engine.pool.processor = hybrid()
    try:
        http_json(f"{running.url}/api/generate", {"model": MODEL, "options": {"num_gpu": 0}})
        shown = http_json(f"{running.url}/api/status")
        assert shown["processor"] == {
            "cores": 14, "logical_cpus": 20, "performance_cores": 6, "efficiency_cores": 8, "sockets": 1, "cpu_limit": None,
            "instruction_sets": {"avx2": None, "avx512": None, "amx": None}, "threads": 5, "prompt_threads": 14,
            "bound_to_performance_cores": True, "why": choose_threads(hybrid()).why}
        entry = http_json(f"{running.url}/api/ps")["models"][0]["processor"]
        assert (entry["threads"], entry["prompt_threads"], entry["bound_to_performance_cores"]) == (5, 14, True)
        assert "6 usable performance cores, one left free" in entry["why"] and entry["cpu_library"] is None
        assert shown["loaded"][0]["processor"] == entry
    finally:
        running.close()


def test_ps_shows_the_threads_a_request_asked_for(tmp_path):
    running = RunningEngine(tmp_path, {}, runner_binary=str(tmp_path / RELEASE_FOLDER / "server"), default_keep_alive="-1")
    try:
        http_json(f"{running.url}/api/generate", {"model": MODEL, "options": {"num_gpu": 0, "num_thread": 1}})
        entry = http_json(f"{running.url}/api/ps")["models"][0]["processor"]
        assert (entry["threads"], entry["prompt_threads"], entry["why"]) == (1, 1, SET_BY_HAND)
    finally:
        running.close()


@pytest.mark.parametrize("extra_args", [["-ctk", "q4_0", "-ctv", "q4_0"], ["--cache-type-k=q4_0", "--cache-type-v", "q4_0"]])
def test_cache_types_given_as_arguments_decide_whether_the_model_fits(tmp_path, extra_args):
    room = ((12288, 12288 - 65),)
    arguments, _ = loaded_arguments(*make_pool(tmp_path / "default", cards=room), cpu_only=False)
    assert thread_arguments(arguments) == CHOSEN
    arguments, _ = loaded_arguments(*make_pool(tmp_path / "smaller", cards=room, extra_args={MODEL: extra_args}), cpu_only=False)
    assert thread_arguments(arguments) == {}


def test_a_larger_cache_given_as_arguments_no_longer_fits(tmp_path):
    room = ((12288, 12288 - 200),)
    arguments, _ = loaded_arguments(*make_pool(tmp_path / "default", cards=room), cpu_only=False)
    assert thread_arguments(arguments) == {}
    arguments, _ = loaded_arguments(*make_pool(tmp_path / "larger", cards=room, extra_args={MODEL: ["-ctk", "f32", "-ctv", "f32"]}),
                                    cpu_only=False)
    assert thread_arguments(arguments) == CHOSEN


def status_of(tmp_path, folder):
    running = RunningEngine(tmp_path, {}, runner_binary=str(tmp_path / folder / "arty-runtime-server"))
    running.engine.pool.processor = hybrid()
    try:
        return http_json(f"{running.url}/api/status")["processor"]
    finally:
        running.close()


@pytest.mark.parametrize("folder, variable, why", [("build", "", OTHER_RUNTIME), (RELEASE_FOLDER, "4", SET_BY_HAND)])
def test_the_status_promises_no_threads_the_runtime_never_gets(tmp_path, monkeypatch, folder, variable, why):
    monkeypatch.setenv(processor.THREADS_VARIABLE, variable)
    shown = status_of(tmp_path, folder)
    assert (shown["threads"], shown["prompt_threads"], shown["bound_to_performance_cores"], shown["why"]) == (None, None, False, why)
    assert shown["cores"] == 14


@pytest.mark.parametrize("folder, expected", [
    (RELEASE_FOLDER, "models on the processor generate with 5 threads and read prompts with 14 ("),
    ("build", f"models on the processor: {OTHER_RUNTIME}"),
])
def test_the_start_log_says_what_models_on_the_processor_get(tmp_path, monkeypatch, caplog, folder, expected):
    class ServesNothing:
        def __init__(self, *arguments):
            pass

        def serve_forever(self):
            pass

    monkeypatch.setattr(server, "EngineServer", ServesNothing)
    monkeypatch.setattr(stopping.signal, "signal", lambda *arguments: None)
    monkeypatch.setattr(runner_module, "read_processor", hybrid)
    config = Config(listen="127.0.0.1:0", store=str(build_store(tmp_path / "own")), state_dir=str(tmp_path / "state"),
                    runner_binary=str(tmp_path / folder / "arty-runtime-server"), gpu_backend="cpu")
    with caplog.at_level("INFO"):
        server.serve(config)
    lines = [record.getMessage() for record in caplog.records if record.getMessage().startswith("processor: ")]
    assert len(lines) == 1 and expected in lines[0]


def test_the_overhead_of_loading_is_not_counted_as_weights(tmp_path):
    pool, _ = make_pool(tmp_path)
    plan = pool.plan(pool.store.get(MODEL), 1024)
    needed = pool.full_estimate_mb(plan) - pool.config.load_overhead_mb
    pool.memories = lambda: [GpuMemory(total_mb=needed, used_mb=0)]
    assert not pool._runs_on_the_processor(plan)
    pool.memories = lambda: [GpuMemory(total_mb=needed - 1, used_mb=0)]
    assert pool._runs_on_the_processor(plan)


def test_as_many_layers_as_the_model_has_leave_none_on_the_processor(tmp_path):
    arguments, _ = loaded_arguments(*make_pool(tmp_path, model_settings={MODEL: {"gpu_layers": QWEN3["qwen3.block_count"]}}),
                                    cpu_only=False)
    assert thread_arguments(arguments) == {}


def test_a_context_the_engine_spilled_into_ram_runs_on_the_processor(tmp_path):
    pool, _ = make_pool(tmp_path)
    plan = pool.plan(pool.store.get(MODEL), 1024)
    assert not pool._runs_on_the_processor(plan)
    plan.ctx_placement = PLACEMENT_GPU_AND_RAM
    assert pool._runs_on_the_processor(plan)


def test_cards_that_cannot_be_read_or_workers_that_add_room_are_not_called_too_small(tmp_path):
    pool, _ = make_pool(tmp_path, cards=((12288, 12287),))
    plan = pool.plan(pool.store.get(MODEL), 1024)
    assert pool._runs_on_the_processor(plan)
    plan.workers = (RpcWorker("10.0.0.2:50052", "far", 8000),)
    assert not pool._runs_on_the_processor(plan)
    plan.workers = ()
    pool.memories = lambda: []
    assert not pool._runs_on_the_processor(plan)


def test_numa_in_the_environment_places_the_threads_itself(tmp_path, monkeypatch):
    monkeypatch.setenv(processor.NUMA_VARIABLE, "distribute")
    assert thread_arguments(loaded_arguments(*make_pool(tmp_path))[0]) == {"-t": "5", "-tb": "14"}


@pytest.mark.parametrize("extra_args", [["--threads", "4"], ["--cpu-mask=3"], ["--numa", "isolate"]])
def test_an_embedding_model_reports_the_threads_it_really_gets(tmp_path, extra_args):
    arguments, choice = loaded_arguments(*make_pool(tmp_path, extra_args={EMBEDDER: extra_args}), model=EMBEDDER)
    assert thread_arguments(arguments) == CHOSEN
    assert (choice.threads, choice.prompt_threads, choice.why) == (5, 14, choose_threads(hybrid()).why)
    assert not set(extra_args) & set(arguments)


def estimate_with_cache(pool, plan, cache_type):
    typed = replace(plan, load_options={"kv_cache_type": cache_type})
    return pool.full_estimate_mb(typed) - pool.config.load_overhead_mb


def runs_on_the_processor_with_room(pool, plan, free_mb):
    pool.memories = lambda: [GpuMemory(total_mb=free_mb, used_mb=0)]
    return pool._runs_on_the_processor(plan)


@pytest.mark.parametrize("key_type, value_type", [("f32", "q4_0"), ("q4_0", "f32")])
def test_the_fit_counts_both_the_key_and_the_value_cache_type(tmp_path, key_type, value_type):
    pool, _ = make_pool(tmp_path, extra_args={MODEL: ["-ctk", key_type, "-ctv", value_type]})
    plan = pool.plan(pool.store.get(MODEL), 1024)
    needed = math.ceil((estimate_with_cache(pool, plan, key_type) + estimate_with_cache(pool, plan, value_type)) / 2)
    assert not runs_on_the_processor_with_room(pool, plan, needed)
    assert runs_on_the_processor_with_room(pool, plan, needed - 1)


@pytest.mark.parametrize("settings", [{"kv_cache_type": "f32"}, {"model_settings": {MODEL: {"kv_cache_type": "f32"}}}],
                         ids=["engine-wide", "for-the-model"])
def test_the_fit_uses_the_configured_cache_type(tmp_path, settings):
    pool, _ = make_pool(tmp_path, **settings)
    plan = pool.plan(pool.store.get(MODEL), 1024)
    needed = estimate_with_cache(pool, plan, "f32")
    assert not runs_on_the_processor_with_room(pool, plan, needed)
    assert runs_on_the_processor_with_room(pool, plan, needed - 1)


def test_the_fit_keeps_the_load_options_of_the_request(tmp_path):
    pool, _ = make_pool(tmp_path)
    plan = pool.plan(pool.store.get(MODEL), 1024, load_options={"parallel": 7})
    estimate, estimated = pool.full_estimate_mb, []

    def recorded(seen):
        estimated.append(seen.run.get("parallel"))
        return estimate(seen)

    pool.full_estimate_mb = recorded
    pool._runs_on_the_processor(plan)
    assert estimated and set(estimated) == {7}


@pytest.mark.parametrize("folder, expected", [
    (RELEASE_FOLDER, "models on the processor generate with 5 threads and read prompts with 14 ("),
    ("build", f"models on the processor: {OTHER_RUNTIME}"),
])
def test_check_config_says_what_models_on_the_processor_get(tmp_path, monkeypatch, capsys, folder, expected):
    runtime = tmp_path / folder
    runtime.mkdir()
    (runtime / "arty-runtime-server").write_text("")
    path = tmp_path / "engine.json"
    path.write_text(json.dumps({"runner_binary": str(runtime), "gpu_backend": "cpu", "store": str(tmp_path / "own"),
                                "state_dir": str(tmp_path / "state")}))
    monkeypatch.delenv(processor.THREADS_VARIABLE, raising=False)
    monkeypatch.setattr(server, "read_processor", hybrid)
    assert server.check_config(str(path)) == 0
    assert expected in capsys.readouterr().out
