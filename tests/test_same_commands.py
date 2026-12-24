import json
from pathlib import Path

import pytest

from arty_engine import expertcache
from arty_engine.config import Config
from arty_engine.gpu import GpuMemory
from arty_engine.runner import FOREVER, RunnerPool
from arty_engine.store import ModelStore
from every_model_type import EXPECTED_RECORDS, add_every_type
from fake_runner import FakeLauncher
from test_tuning import PINNED, ROOMY_RAM_MB, eight_cores, without_changing_parts

COMMANDS = json.loads((Path(__file__).parent / "fixtures" / "launch_commands.json").read_text())

pytestmark = pytest.mark.time_limit(120)


def launch_command(folder: Path, name: str, cpu_only: bool) -> list[str]:
    config = Config(store=str(folder / "own"), state_dir=str(folder / "state"), vram_budget_mb=100000, load_overhead_mb=10,
                    runner_binary=str(folder / PINNED / "arty-runtime-server"))
    launcher, memory = FakeLauncher(), GpuMemory(total_mb=12288, used_mb=0)
    pool = RunnerPool(config, ModelStore(config.roots), launcher=launcher, memory=lambda: memory, memories=lambda: [memory],
                      ram=lambda: ROOMY_RAM_MB, processor=eight_cores())
    runner, _ = pool.acquire(pool.store.get(name), None, cpu_only=cpu_only)
    pool.release(runner, FOREVER)
    pool.shutdown()
    return [item.replace(str(folder), "") for item in without_changing_parts(launcher.launched[0].arguments)]


@pytest.mark.parametrize("cpu_only", [False, True], ids=["card", "processor"])
@pytest.mark.parametrize("name", EXPECTED_RECORDS)
def test_without_the_setting_every_kind_of_model_starts_with_the_command_it_had_before(tmp_path, monkeypatch, name, cpu_only):
    asked = []
    monkeypatch.setattr(expertcache, "ask_runtime", lambda *arguments: asked.append(arguments))
    command = launch_command(add_every_type(tmp_path / "own").parent, name, cpu_only)
    assert command == COMMANDS[name]["processor" if cpu_only else "card"] and asked == []
