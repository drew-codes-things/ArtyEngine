import pytest

from bench import bench
from test_promptdisk import MODEL, ON, SETUP, no_quiet_time
from test_promptdisk_api import running

__all__ = ["no_quiet_time"]

pytestmark = pytest.mark.time_limit(60)


@pytest.fixture
def served(tmp_path, monkeypatch):
    monkeypatch.setattr("arty_engine.promptdisk.TICK_SECONDS", 0.2)
    monkeypatch.setattr(bench, "VRAM_SETTLE_SECONDS", 1)
    engine, runtime = running(tmp_path, model_settings={MODEL: ON})
    engine.engine.pool.launcher = runtime.launch
    engine.engine.pool.start_reaper()
    yield engine, runtime
    engine.close()


def measured(engine, setup=SETUP):
    return bench.prompt_eval(engine.url, MODEL, setup, 8192, save_wait=10)


def test_the_setup_is_timed_when_read_from_memory_and_from_disk(served):
    engine, runtime = served
    found = measured(engine)
    assert found["problem"] == "" and found["tokens"] > 1024 and found["size_bytes"] > 0
    assert found["read_seconds"] >= 0.05 and found["restore_seconds"] < found["read_seconds"]
    assert all(seconds >= 0 for seconds in found["first_word_seconds"].values())
    assert runtime.calls.count("restore") == bench.SPEED_REPEATS


def test_a_setup_that_is_too_short_to_save_says_so(served):
    found = measured(served[0], "Be brief.")
    assert "fewer than 1024" in found["problem"] and found["first_word_seconds"]["disk"] == "unavailable"


def test_a_state_that_is_not_taken_back_is_no_measurement(served):
    engine, runtime = served
    runtime.overrides["restore"] = lambda body: {"json": {"n_restored": 1}}
    found = measured(engine)
    assert "restoring failed" in found["problem"] and found["restore_seconds"] == "unavailable"
