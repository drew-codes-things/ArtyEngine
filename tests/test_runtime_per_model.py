import os
import urllib.error

import pytest

from arty_engine.config import Config
from arty_engine.gpu import GpuMemory
from arty_engine.runner import FOREVER, LoadError, RunnerPool
from arty_engine.server import runtime_release_name
from arty_engine.store import ModelStore
from engine_harness import RunningEngine, http_json
from fake_runner import FakeLauncher
from fake_store import build_store

SECOND_RELEASE_FOLDER = "runtime-b12232-ptq-linux-cuda-12.8-x64"
CHAT_REPLY = {"/v1/chat/completions": lambda body: {"json": {"choices": [{"finish_reason": "stop", "message": {
    "role": "assistant", "content": "ok"}}]}}}
EXECUTABLE_MODE = 0o755
PLAIN_MODE = 0o644


def runtime_folder(tmp_path):
    folder = tmp_path / "runtime"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def default_server(tmp_path):
    server = runtime_folder(tmp_path) / "server"
    server.write_text("#!/bin/sh\n")
    server.chmod(EXECUTABLE_MODE)
    return server


def second_runtime(tmp_path, name: str = SECOND_RELEASE_FOLDER):
    folder = runtime_folder(tmp_path) / name
    folder.mkdir(parents=True)
    server = folder / "arty-runtime-server"
    server.write_text("#!/bin/sh\n")
    server.chmod(EXECUTABLE_MODE)
    return folder


def config_for(tmp_path, **settings):
    return Config(store=str(tmp_path / "own"), model_roots=[str(tmp_path / "other")], state_dir=str(tmp_path / "state"),
                  runner_binary=str(runtime_folder(tmp_path) / "server"), library_path=["/opt/cuda/lib"],
                  load_overhead_mb=100, **settings)


def make_pool(tmp_path, **settings):
    config = config_for(tmp_path, **settings)
    build_store(tmp_path / "other")
    launcher = FakeLauncher()
    pool = RunnerPool(config, ModelStore(config.roots), launcher=launcher,
                      memory=lambda: GpuMemory(total_mb=12288, used_mb=0))
    return pool, launcher


def on_second_runtime(runner_binary, **runtime):
    return {"named_runtimes": {"ptq": {"runner_binary": str(runner_binary), **runtime}},
            "model_settings": {"qwen3:14b": {"runtime": "ptq"}}}


def load(pool, name):
    runner, _ = pool.acquire(pool.store.get(name), 4096)
    pool.release(runner, FOREVER)
    return runner


def test_a_model_named_to_a_second_runtime_launches_that_runtime_with_its_own_folder_first(tmp_path):
    folder = second_runtime(tmp_path)
    pool, launcher = make_pool(tmp_path, **on_second_runtime(folder))
    load(pool, "qwen3:14b")
    assert launcher.launched[0].arguments[0] == str(folder / "arty-runtime-server")
    assert launcher.environments[0]["LD_LIBRARY_PATH"].split(":") == [str(folder), "/opt/cuda/lib"]
    pool.shutdown()


def test_models_that_name_no_runtime_keep_the_default_one(tmp_path):
    folder = second_runtime(tmp_path)
    pool, launcher = make_pool(tmp_path, **on_second_runtime(folder))
    load(pool, "looker:9b")
    assert launcher.launched[0].arguments[0] == str(tmp_path / "runtime" / "server")
    assert launcher.environments[0]["LD_LIBRARY_PATH"].split(":") == ["/opt/cuda/lib", str(tmp_path / "runtime")]
    pool.shutdown()


def test_a_model_may_name_the_default_runtime(tmp_path):
    pool, launcher = make_pool(tmp_path, model_settings={"qwen3:14b": {"runtime": "default"}})
    runner = load(pool, "qwen3:14b")
    assert runner.plan.runtime_name == "default" and launcher.launched[0].arguments[0] == str(tmp_path / "runtime" / "server")
    pool.shutdown()


def test_a_second_runtime_may_name_its_own_libraries(tmp_path):
    folder = second_runtime(tmp_path)
    pool, launcher = make_pool(tmp_path, **on_second_runtime(folder, library_path=["/opt/cuda-13/lib"]))
    load(pool, "qwen3:14b")
    assert launcher.environments[0]["LD_LIBRARY_PATH"].split(":") == [str(folder), "/opt/cuda-13/lib"]
    pool.shutdown()


def test_a_second_runtime_that_is_not_installed_refuses_even_beside_the_default_server(tmp_path):
    default_server(tmp_path)
    pool, launcher = make_pool(tmp_path, **on_second_runtime(tmp_path / "runtime" / SECOND_RELEASE_FOLDER))
    with pytest.raises(LoadError, match="runs on runtime ptq, but no runtime server was found") as refused:
        pool.acquire(pool.store.get("qwen3:14b"), 4096)
    assert launcher.launched == [] and pool.loaded() == []
    assert str(tmp_path) not in str(refused.value)


def test_a_misspelt_server_inside_the_second_runtime_refuses_instead_of_using_the_default(tmp_path):
    default_server(tmp_path)
    folder = second_runtime(tmp_path)
    pool, launcher = make_pool(tmp_path, **on_second_runtime(folder / "arty-runtime-servr"))
    with pytest.raises(LoadError, match="no runtime server was found"):
        pool.acquire(pool.store.get("qwen3:14b"), 4096)
    assert launcher.launched == []


def test_a_second_runtime_that_is_missing_does_not_unload_what_is_loaded(tmp_path):
    default_server(tmp_path)
    pool, launcher = make_pool(tmp_path, **on_second_runtime(tmp_path / "runtime" / SECOND_RELEASE_FOLDER))
    load(pool, "looker:9b")
    with pytest.raises(LoadError):
        pool.acquire(pool.store.get("qwen3:14b"), 4096)
    assert [runner.name for runner in pool.loaded()] == ["looker:9b"] and len(launcher.launched) == 1
    pool.shutdown()


def test_a_second_runtime_server_that_stops_being_executable_refuses_the_load(tmp_path):
    folder = second_runtime(tmp_path)
    pool, launcher = make_pool(tmp_path, **on_second_runtime(folder))
    (folder / "arty-runtime-server").chmod(PLAIN_MODE)
    with pytest.raises(LoadError, match="its runtime server is not executable"):
        pool.acquire(pool.store.get("qwen3:14b"), 4096)
    assert launcher.launched == []


def test_a_loaded_model_keeps_answering_while_its_runtime_folder_is_briefly_gone(tmp_path):
    folder = second_runtime(tmp_path)
    pool, launcher = make_pool(tmp_path, **on_second_runtime(folder))
    first = load(pool, "qwen3:14b")
    folder.rename(folder.with_name(folder.name + ".old"))
    again = load(pool, "qwen3:14b")
    assert again is first and len(launcher.launched) == 1
    pool.shutdown()


def test_a_model_on_a_second_runtime_never_uses_rpc_workers(tmp_path):
    folder = second_runtime(tmp_path)
    pool, _ = make_pool(tmp_path, **on_second_runtime(folder))
    assert pool.plan(pool.store.get("qwen3:14b"), 4096).rpc_mode == "never"
    assert pool.plan(pool.store.get("looker:9b"), 4096).rpc_mode == "auto"


def test_the_plan_and_the_runner_carry_the_runtime_s_name(tmp_path):
    folder = second_runtime(tmp_path)
    pool, _ = make_pool(tmp_path, **on_second_runtime(folder))
    assert load(pool, "qwen3:14b").plan.runtime_name == "ptq"
    assert load(pool, "looker:9b").plan.runtime_name == "default"
    pool.shutdown()


def test_a_model_setting_naming_an_unlisted_runtime_stops_the_engine():
    with pytest.raises(ValueError, match="model_settings.qwen3:14b.runtime names ptq, which named_runtimes does not list"):
        Config(model_settings={"qwen3:14b": {"runtime": "ptq"}})


def test_rpc_always_on_a_second_runtime_stops_the_engine(tmp_path):
    folder = second_runtime(tmp_path)
    settings = on_second_runtime(folder)
    settings["model_settings"]["qwen3:14b"]["rpc"] = "always"
    with pytest.raises(ValueError, match="rpc always cannot be used with runtime ptq"):
        config_for(tmp_path, rpc_workers=[{"address": "127.0.0.1:50052", "label": "pc", "memory_mb": 1000}], **settings)


@pytest.mark.parametrize("runtimes, message", [
    ({"ptq": {}}, "named_runtimes.ptq needs runner_binary"),
    ({"ptq": {"runner_binary": "/x", "gpu": "cuda"}}, "named_runtimes.ptq: unknown settings gpu"),
    ({"ptq": {"runner_binary": "/x", "library_path": "/lib"}}, "named_runtimes.ptq.library_path must be a list"),
    ({"default": {"runner_binary": "/x"}}, "named_runtimes: default is the name of the runtime models use"),
    ({"": {"runner_binary": "/x"}}, "named_runtimes: a runtime needs a name"),
    (["ptq"], "named_runtimes must be an object"),
])
def test_named_runtime_settings_are_checked(runtimes, message):
    with pytest.raises(ValueError, match=message):
        Config(named_runtimes=runtimes)


def test_a_second_runtime_path_must_be_absolute(tmp_path):
    with pytest.raises(ValueError, match="named_runtimes.ptq.runner_binary must be an absolute path"):
        config_for(tmp_path, named_runtimes={"ptq": {"runner_binary": "server"}})


@pytest.mark.parametrize("place", ["outside", "climbing", "linked"])
def test_a_second_runtime_must_sit_inside_the_runtime_folder(tmp_path, place):
    outside = tmp_path / "elsewhere" / SECOND_RELEASE_FOLDER
    outside.mkdir(parents=True)
    paths = {"outside": outside, "climbing": runtime_folder(tmp_path) / ".." / "elsewhere" / SECOND_RELEASE_FOLDER,
             "linked": runtime_folder(tmp_path) / "linked"}
    if place == "linked":
        paths["linked"].symlink_to(outside)
    with pytest.raises(ValueError, match="must be inside the runtime folder"):
        config_for(tmp_path, named_runtimes={"ptq": {"runner_binary": str(paths[place])}})


def test_a_second_runtime_server_that_is_not_executable_stops_the_engine(tmp_path):
    server = second_runtime(tmp_path) / "arty-runtime-server"
    server.chmod(PLAIN_MODE)
    with pytest.raises(ValueError, match="named_runtimes.ptq.runner_binary is not executable"):
        config_for(tmp_path, named_runtimes={"ptq": {"runner_binary": str(server)}})


def test_a_second_runtime_not_installed_yet_is_accepted_at_start(tmp_path):
    config = config_for(tmp_path, **on_second_runtime(tmp_path / "runtime" / SECOND_RELEASE_FOLDER))
    assert list(config.named_runtimes) == ["ptq"]


def test_the_runtime_setting_must_be_a_name():
    with pytest.raises(ValueError, match="model_settings.qwen3:14b.runtime must be the name of a runtime"):
        Config(named_runtimes={"ptq": {"runner_binary": "/srv/ai/arty-engine/runtime/x"}},
               model_settings={"qwen3:14b": {"runtime": 3}})


def test_the_runtime_setting_adds_no_runtime_argument(tmp_path):
    folder = second_runtime(tmp_path)
    pool, launcher = make_pool(tmp_path, **on_second_runtime(folder))
    load(pool, "qwen3:14b")
    assert "ptq" not in launcher.launched[0].arguments[1:] and "runtime" not in launcher.launched[0].arguments[1:]
    pool.shutdown()


def test_ps_and_status_name_the_runtime_each_loaded_model_runs_on(tmp_path):
    folder = second_runtime(tmp_path)
    running = RunningEngine(tmp_path, CHAT_REPLY, default_keep_alive="-1", runner_binary=str(tmp_path / "runtime" / "server"),
                            **on_second_runtime(folder))
    try:
        for name in ("qwen3:14b", "looker:9b"):
            http_json(f"{running.url}/api/generate", {"model": name})
        loaded = {model["name"]: model for model in http_json(f"{running.url}/api/ps")["models"]}
        assert loaded["qwen3:14b"]["runtime"] == "ptq" and loaded["qwen3:14b"]["runtime_release"] == SECOND_RELEASE_FOLDER
        assert loaded["looker:9b"]["runtime"] == "default" and loaded["looker:9b"]["runtime_release"] == "external"
        status = http_json(f"{running.url}/api/status")
        assert {model["name"]: model["runtime"] for model in status["loaded"]} == {"qwen3:14b": "ptq", "looker:9b": "default"}
        assert str(tmp_path) not in str(http_json(f"{running.url}/api/ps"))
    finally:
        running.close()


def test_the_error_for_a_missing_second_runtime_names_no_path(tmp_path):
    default_server(tmp_path)
    running = RunningEngine(tmp_path, CHAT_REPLY, runner_binary=str(tmp_path / "runtime" / "server"),
                            **on_second_runtime(tmp_path / "runtime" / SECOND_RELEASE_FOLDER))
    try:
        with pytest.raises(urllib.error.HTTPError) as refused:
            http_json(f"{running.url}/api/generate", {"model": "qwen3:14b"})
        body = refused.value.read().decode()
        assert refused.value.code == 500 and "runtime ptq" in body
        assert str(tmp_path) not in body and f"{os.sep}runtime{os.sep}" not in body
    finally:
        running.close()


def test_a_release_name_with_a_suffix_is_still_the_engine_s_own_folder():
    assert runtime_release_name(f"/srv/runtime/{SECOND_RELEASE_FOLDER}/arty-runtime-server") == SECOND_RELEASE_FOLDER
    assert runtime_release_name("/srv/runtime/runtime-b12110-linux-cuda-12.8-x64/arty-runtime-server") == \
        "runtime-b12110-linux-cuda-12.8-x64"


def test_a_second_runtime_that_is_the_runtime_folder_itself_stops_the_engine(tmp_path):
    default_server(tmp_path)
    with pytest.raises(ValueError, match="must name a release folder or a file inside one"):
        config_for(tmp_path, named_runtimes={"ptq": {"runner_binary": str(tmp_path / "runtime")}})


def test_a_second_runtime_that_names_the_default_server_stops_the_engine(tmp_path):
    server = default_server(tmp_path)
    with pytest.raises(ValueError, match="names the default runtime's server"):
        config_for(tmp_path, named_runtimes={"ptq": {"runner_binary": str(server)}})


def test_a_second_runtime_that_names_a_loose_file_in_the_runtime_folder_stops_the_engine(tmp_path):
    loose = runtime_folder(tmp_path) / "other-server"
    loose.write_text("#!/bin/sh\n")
    loose.chmod(EXECUTABLE_MODE)
    with pytest.raises(ValueError, match="must name a release folder or a file inside one"):
        config_for(tmp_path, named_runtimes={"ptq": {"runner_binary": str(loose)}})


@pytest.mark.parametrize("target, message", [("../server", "its runtime server is the default runtime's server"),
                                             ("../loose-server", "its runtime server is not inside a release folder")])
def test_a_release_folder_whose_server_leads_out_of_it_refuses_the_load(tmp_path, target, message):
    default_server(tmp_path)
    loose = runtime_folder(tmp_path) / "loose-server"
    loose.write_text("#!/bin/sh\n")
    loose.chmod(EXECUTABLE_MODE)
    folder = tmp_path / "runtime" / SECOND_RELEASE_FOLDER
    pool, launcher = make_pool(tmp_path, **on_second_runtime(folder))
    folder.mkdir()
    (folder / "arty-runtime-server").symlink_to(target)
    with pytest.raises(LoadError, match=message):
        pool.acquire(pool.store.get("qwen3:14b"), 4096)
    assert launcher.launched == []


@pytest.mark.parametrize("place", ["relative", "outside", "default", "not executable"])
def test_a_broken_second_runtime_entry_says_which_entry_and_how_to_take_it_out(tmp_path, place):
    server = default_server(tmp_path)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    plain = second_runtime(tmp_path) / "arty-runtime-server"
    plain.chmod(PLAIN_MODE)
    paths = {"relative": "server", "outside": str(outside), "default": str(server), "not executable": str(plain)}
    with pytest.raises(ValueError) as refused:
        config_for(tmp_path, **on_second_runtime(paths[place]))
    message = str(refused.value)
    assert message.startswith("named_runtimes.ptq.runner_binary ")
    assert "the engine does not start while this entry is broken" in message
    assert "remove named_runtimes.ptq from engine.json together with every \"runtime\": \"ptq\" in model_settings" in message
