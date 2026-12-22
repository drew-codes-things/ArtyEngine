import pytest

from arty_engine import processor
from arty_engine.backend import Backend
from arty_engine.config import Config
from arty_engine.gpu import GpuMemory
from arty_engine.processor import (LINUX, NOT_ON_THE_PROCESSOR, OTHER_RUNTIME, SET_BY_HAND, UNREADABLE, Core, Processor,
                                   choose_threads)
from arty_engine.runner import FOREVER, RunnerPool
from arty_engine.store import ModelStore
from engine_harness import RunningEngine, http_json
from fake_runner import FakeLauncher
from fake_store import QWEN3, add_model, build_store

RELEASE_FOLDER = "runtime-b12110-linux-x64"
MODEL = "qwen3:14b"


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
