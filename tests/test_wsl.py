import json
import time
from pathlib import Path

import pytest

from arty_engine import advisor, backend as backends, gpu, guessahead, hardware, server, suggest, worker, wsl
from arty_engine.backend import Machine, resolve_backend
from arty_engine.config import Config
from arty_engine.durations import FOREVER
from arty_engine.gpu import GpuMemory
from arty_engine.hardware import read_hardware
from arty_engine.runner import RunnerPool
from arty_engine.store import ModelStore
from fake_machines import (BIG_CARD, INTEGRATED_CARD, ROCM_RUNTIMES, VULKAN_RUNTIMES, WSL_LIBRARIES, amd_smi_usage, engine_on,
                           on_wsl, printing, rocminfo_listing, tool)
from fake_runner import FakeLauncher
from fake_store import build_store

OWN_FOLDERS = ["/opt/rocm-libs/lib", "/opt/rocm-build"]
BIG_CARD_MB, BIG_CARD_SMI_MB = 24560, 24464
UNIQUE_ID = "GPU-ab12cd34ef56ab12"


@pytest.fixture(autouse=True)
def no_card_is_remembered():
    wsl.fitted_cards.cache_clear()
    yield
    wsl.fitted_cards.cache_clear()


def resolved(root, **settings):
    return resolve_backend(Config(**{"runtimes": {**ROCM_RUNTIMES, **VULKAN_RUNTIMES}, **settings}), Machine(root=root))


def pool_on(tmp_path, backend):
    config = Config(store=str(tmp_path / "own"), model_roots=[str(tmp_path / "other")], state_dir=str(tmp_path / "state"))
    build_store(tmp_path / "other")
    store, launcher = ModelStore(config.roots), FakeLauncher()
    return RunnerPool(config, store, launcher=launcher, backend=backend), store, launcher


def launched_environment(tmp_path, backend, cpu_only=False) -> dict:
    pool, store, launcher = pool_on(tmp_path, backend)
    runner, _ = pool.acquire(store.get("nomic-embed-text"), None, cpu_only=cpu_only)
    pool.release(runner, FOREVER)
    pool.shutdown()
    return launcher.environments[0]


def folders_in(environment: dict) -> list[str]:
    return environment["LD_LIBRARY_PATH"].split(":")


def test_an_amd_card_behind_dxg_means_rocm(tmp_path, monkeypatch):
    backend = resolved(on_wsl(tmp_path, monkeypatch, BIG_CARD))
    assert backend.name == "rocm" and backend.runner_binary == "/opt/rocm-build/server"
    assert "AMD card through WSL" in backend.reason and "gfx1100" in backend.reason and "/dev/dxg" in backend.reason


@pytest.mark.parametrize("runtimes, name", [({}, "cpu"), (ROCM_RUNTIMES, "cpu"), (VULKAN_RUNTIMES, "cpu")])
def test_wsl_with_only_another_vendor_s_card_changes_nothing(tmp_path, monkeypatch, runtimes, name):
    root = on_wsl(tmp_path, monkeypatch)
    backend = resolved(root, runtimes=runtimes)
    assert (backend.name, backend.reason) == (name, "auto: no NVIDIA card and no render node found")
    fitted = read_hardware(Config(runtimes=runtimes), backend, Machine(root=root))
    assert fitted.devices == () and fitted.advice == "models run on the processor"
    assert folders_in(launched_environment(tmp_path, backend)) == ["/srv/ai/arty-engine/cuda-12.8/lib", "/srv/ai/arty-engine/runtime"]


def test_a_cuda_runtime_inside_wsl_is_launched_as_before_and_asks_no_amd_tool(tmp_path, monkeypatch):
    root = on_wsl(tmp_path, monkeypatch)
    monkeypatch.setattr(wsl, "output_of", lambda command: pytest.fail(f"asked {command}"))
    backend = resolved(root, gpu_backend="cuda")
    environment = launched_environment(tmp_path, backend)
    assert folders_in(environment) == ["/srv/ai/arty-engine/cuda-12.8/lib", "/srv/ai/arty-engine/runtime"]


def test_a_machine_with_kfd_never_takes_the_wsl_way(tmp_path, monkeypatch):
    root = on_wsl(tmp_path, monkeypatch, BIG_CARD)
    (root / "dev" / "kfd").write_text("")
    assert not wsl.is_wsl() and Machine(root=root).wsl_cards() == []
    environment = launched_environment(tmp_path, resolved(root, gpu_backend="rocm"))
    assert folders_in(environment) == OWN_FOLDERS and "ROCR_VISIBLE_DEVICES" not in environment


def test_the_big_card_is_picked_beside_an_integrated_one_with_more_shared_memory(tmp_path, monkeypatch):
    usage = amd_smi_usage((32768, 100), (BIG_CARD_SMI_MB, 700))
    root = on_wsl(tmp_path, monkeypatch, INTEGRATED_CARD, BIG_CARD, smi=usage)
    backend = resolved(root)
    assert "gfx1100" in backend.reason and "gfx1036" not in backend.reason
    assert gpu.card_memory("rocm") == GpuMemory(BIG_CARD_SMI_MB, 700, "amd-smi")
    assert gpu.card_memories("rocm") == [GpuMemory(BIG_CARD_SMI_MB, 700, "amd-smi")]
    assert [card.name for card in gpu.listed_cards("rocm")] == ["AMD Radeon RX 7900 XTX (AMD card through WSL)"]
    assert launched_environment(tmp_path, backend)["ROCR_VISIBLE_DEVICES"] == "1"


def test_a_target_known_as_integrated_is_left_out_when_the_listing_does_not_say_so(tmp_path, monkeypatch):
    root = on_wsl(tmp_path, monkeypatch, {**INTEGRATED_CARD, "properties": ""}, BIG_CARD)
    assert [card.target for card in Machine(root=root).wsl_cards()] == ["gfx1100"]


def test_one_card_needs_no_choice_and_a_choice_of_the_owner_is_kept(tmp_path, monkeypatch):
    backend = resolved(on_wsl(tmp_path, monkeypatch, BIG_CARD))
    assert "ROCR_VISIBLE_DEVICES" not in launched_environment(tmp_path, backend)
    on_wsl(tmp_path, monkeypatch, INTEGRATED_CARD, BIG_CARD)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    assert "ROCR_VISIBLE_DEVICES" not in wsl.runtime_environment(OWN_FOLDERS, "rocm")


def test_a_cpu_only_load_still_hides_every_card(tmp_path, monkeypatch):
    backend = resolved(on_wsl(tmp_path, monkeypatch, INTEGRATED_CARD, BIG_CARD))
    assert launched_environment(tmp_path, backend, cpu_only=True)["ROCR_VISIBLE_DEVICES"] == ""


def test_the_machine_s_own_library_folders_stay_first_when_a_model_starts(tmp_path, monkeypatch):
    backend = resolved(on_wsl(tmp_path, monkeypatch, BIG_CARD))
    monkeypatch.setenv("PYTHONPATH", "/opt/rocm-wsl/python")
    environment = launched_environment(tmp_path, backend)
    assert folders_in(environment) == [*WSL_LIBRARIES.split(":"), *OWN_FOLDERS]
    assert environment["PYTHONPATH"] == "/opt/rocm-wsl/python" and environment["HSA_ENABLE_DXG_DETECTION"] == "1"


def test_a_backend_set_by_hand_keeps_the_order_even_when_rocminfo_shows_nothing(tmp_path, monkeypatch):
    backend = resolved(on_wsl(tmp_path, monkeypatch), gpu_backend="rocm")
    assert folders_in(launched_environment(tmp_path, backend)) == [*WSL_LIBRARIES.split(":"), *OWN_FOLDERS]


def test_an_empty_library_variable_adds_no_empty_folder(tmp_path, monkeypatch):
    backend = resolved(on_wsl(tmp_path, monkeypatch, BIG_CARD, libraries=""))
    assert folders_in(launched_environment(tmp_path, backend)) == OWN_FOLDERS
    monkeypatch.delenv("LD_LIBRARY_PATH")
    assert folders_in(wsl.runtime_environment(OWN_FOLDERS, "rocm")) == OWN_FOLDERS


def test_the_runtime_s_help_is_read_with_the_same_order(tmp_path, monkeypatch):
    backend = resolved(on_wsl(tmp_path, monkeypatch, BIG_CARD))
    tool(tmp_path, "server", 'echo "$LD_LIBRARY_PATH"')
    guesses = guessahead.GuessAhead(Config(), backend, tmp_path / "guesses.json", lambda plan: "")
    assert guesses.read_help(str(tmp_path / "server"), OWN_FOLDERS).strip() == ":".join([WSL_LIBRARIES, *OWN_FOLDERS])


def test_a_worker_keeps_the_order_and_shows_only_the_big_card(tmp_path, monkeypatch):
    on_wsl(tmp_path, monkeypatch, INTEGRATED_CARD, BIG_CARD)
    config = worker.WorkerConfig(library_path=["/opt/rocm-libs/lib"])
    environment = worker.worker_environment("/opt/rocm-build/worker", config)
    assert folders_in(environment) == [*WSL_LIBRARIES.split(":"), *OWN_FOLDERS] and environment["ROCR_VISIBLE_DEVICES"] == "1"
    monkeypatch.setattr(wsl, "ROOT", tmp_path)
    assert folders_in(worker.worker_environment("/opt/rocm-build/worker", config)) == [*OWN_FOLDERS, *WSL_LIBRARIES.split(":")]


def test_a_missing_rocminfo_is_no_proof_of_an_amd_card(tmp_path, monkeypatch):
    backend = resolved(on_wsl(tmp_path, monkeypatch, smi=amd_smi_usage((BIG_CARD_SMI_MB, 0))))
    assert backend.name == "cpu"


def test_a_hanging_rocminfo_is_given_up_once_and_not_asked_again(tmp_path, monkeypatch):
    root = on_wsl(tmp_path, monkeypatch)
    tool(tmp_path / "wsl-tools", "rocminfo", f"echo asked >> {tmp_path}/asked\nsleep 30 &\nsleep 30")
    monkeypatch.setattr(wsl, "TOOL_TIMEOUT_SECONDS", 0.5)
    started = time.monotonic()
    assert resolved(root).name == "cpu" and Machine(root=root).wsl_cards() == [] and gpu.card_memory("rocm") is None
    assert time.monotonic() - started < 10 and (tmp_path / "asked").read_text() == "asked\n"


def is_running(pid: int) -> bool:
    try:
        return (Path("/proc") / str(pid) / "stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return False


def test_a_hanging_rocminfo_leaves_none_of_its_own_programs_behind(tmp_path, monkeypatch):
    root = on_wsl(tmp_path, monkeypatch)
    tool(tmp_path / "wsl-tools", "rocminfo", f"sleep 30 &\necho $! > {tmp_path}/helper\nwait")
    monkeypatch.setattr(wsl, "TOOL_TIMEOUT_SECONDS", 1)
    assert Machine(root=root).wsl_cards() == []
    helper = int((tmp_path / "helper").read_text())
    deadline = time.monotonic() + 5
    while is_running(helper) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not is_running(helper)


@pytest.mark.parametrize("variable", ["ROCM_PATH", ""], ids=["the image's folder", "the usual folder"])
def test_rocminfo_outside_the_path_is_found_in_the_rocm_folder(tmp_path, monkeypatch, variable):
    root, rocm = on_wsl(tmp_path, monkeypatch), tmp_path / "rocm"
    tool(rocm / "bin", "rocminfo", printing(rocminfo_listing(BIG_CARD)))
    monkeypatch.delenv("ROCM_PATH", raising=False)
    if variable:
        monkeypatch.setenv(variable, str(rocm))
    else:
        assert wsl.USUAL_ROCM_FOLDER == "/opt/rocm"
        monkeypatch.setattr(wsl, "USUAL_ROCM_FOLDER", str(rocm))
    assert [card.target for card in Machine(root=root).wsl_cards()] == ["gfx1100"]


def test_a_failing_rocminfo_shows_no_card(tmp_path, monkeypatch):
    root = on_wsl(tmp_path, monkeypatch, BIG_CARD)
    tool(tmp_path / "wsl-tools", "rocminfo", "echo '  Name: gfx1100'; exit 1")
    assert Machine(root=root).wsl_cards() == []


def test_a_target_the_rocm_build_has_no_code_for_is_named_and_not_used(tmp_path, monkeypatch):
    backend = resolved(on_wsl(tmp_path, monkeypatch, {**BIG_CARD, "target": "gfx803"}))
    assert backend.name == "cpu" and "gfx803, which is not one the ROCm build carries" in backend.reason


def test_without_a_rocm_runtime_the_reason_and_the_advice_name_what_is_missing(tmp_path, monkeypatch):
    root = on_wsl(tmp_path, monkeypatch, BIG_CARD)
    backend = resolved(root, runtimes={})
    assert backend.name == "cpu" and "AMD card through WSL found" in backend.reason and "no runtimes.rocm" in backend.reason
    advice = read_hardware(Config(), backend, Machine(root=root)).advice
    assert "AMD card through WSL" in advice and "runtimes.rocm" in advice and "vulkan" not in advice


def test_a_broken_amd_smi_leaves_the_total_from_rocminfo_and_says_so(tmp_path, monkeypatch):
    on_wsl(tmp_path, monkeypatch, INTEGRATED_CARD, BIG_CARD)
    memory = gpu.card_memory("rocm")
    assert (memory.total_mb, memory.used_mb) == (BIG_CARD_MB, 0) and memory.source == gpu.WSL_TOTAL_ONLY


def test_an_amd_smi_that_shows_only_the_integrated_card_is_not_believed(tmp_path, monkeypatch):
    on_wsl(tmp_path, monkeypatch, INTEGRATED_CARD, BIG_CARD, smi=amd_smi_usage((512, 100)))
    assert gpu.card_memory("rocm").source == gpu.WSL_TOTAL_ONLY


def test_two_equal_cards_get_a_reading_each(tmp_path, monkeypatch):
    on_wsl(tmp_path, monkeypatch, {**BIG_CARD, "uuid": UNIQUE_ID}, BIG_CARD,
           smi=amd_smi_usage((BIG_CARD_SMI_MB, 10), (BIG_CARD_SMI_MB, 20)))
    assert [card.used_mb for card in gpu.card_memories("rocm")] == [10, 20]
    assert [card.id for card in gpu.listed_cards("rocm")] == [UNIQUE_ID, ""] and wsl.card_choice() == {}


def test_amd_smi_runs_with_the_machine_s_whole_environment(tmp_path, monkeypatch):
    on_wsl(tmp_path, monkeypatch, BIG_CARD)
    monkeypatch.setenv("PYTHONPATH", "/opt/rocm-wsl/python")
    tool(tmp_path / "wsl-tools", "amd-smi", f'[ "$PYTHONPATH:$LD_LIBRARY_PATH" = "/opt/rocm-wsl/python:{WSL_LIBRARIES}" ] || exit 1\n'
                                            f"echo '{amd_smi_usage((BIG_CARD_SMI_MB, 5))}'")
    assert gpu.card_memory("rocm") == GpuMemory(BIG_CARD_SMI_MB, 5, "amd-smi")


def test_the_status_the_suggestion_and_the_file_advice_say_amd_card_through_wsl(tmp_path, monkeypatch):
    root = on_wsl(tmp_path, monkeypatch, INTEGRATED_CARD, BIG_CARD, smi=amd_smi_usage((BIG_CARD_SMI_MB, 700)))
    engine = engine_on(tmp_path, monkeypatch, root, cards=[(BIG_CARD_SMI_MB, 23000)], runtimes=ROCM_RUNTIMES)
    try:
        shown = engine.hardware.describe(engine.pool.backend, engine.pool.memory(), engine.pool.ram())
        assert shown["device"] == {"name": "AMD Radeon RX 7900 XTX (AMD card through WSL)", "vendor": "AMD", "kind": "discrete"}
        assert shown["advice"] == "models run on the AMD card through WSL with rocm" and shown["devices"] == [shown["device"]]
        assert suggest.suggest(engine, {})["advice"] == shown["advice"]
        assert advisor.card_label(engine) == "an AMD card through WSL on the rocm runtime (AMD Radeon RX 7900 XTX, gfx1100)"
    finally:
        engine.pool.shutdown()


def test_the_config_check_names_the_card(tmp_path, monkeypatch, capsys):
    root = on_wsl(tmp_path, monkeypatch, BIG_CARD)
    monkeypatch.setattr(server, "resolve_backend", lambda config: resolve_backend(config, Machine(root=root)))
    monkeypatch.setattr(hardware, "Machine", lambda: Machine(root=root))
    file = tmp_path / "engine.json"
    file.write_text(json.dumps({"runtimes": ROCM_RUNTIMES, "store": str(tmp_path / "own"), "state_dir": str(tmp_path / "state")}))
    assert server.check_config(str(file)) == 0
    assert "card: models run on the AMD card through WSL with rocm (auto: AMD card through WSL found" in capsys.readouterr().out


def test_every_integrated_target_the_build_carries_is_known_or_a_card():
    assert {"gfx1036", "gfx1103", "gfx1150", "gfx1151"} <= wsl.INTEGRATED_TARGETS & backends.ROCM_BUILD_TARGETS
    assert not wsl.INTEGRATED_TARGETS & {"gfx1030", "gfx1031", "gfx1032", "gfx1034", "gfx1100", "gfx1101", "gfx1102", "gfx1200", "gfx1201"}
