import plistlib
import subprocess
from pathlib import Path

from fake_machines import printing, tool

REPO = Path(__file__).resolve().parents[1]


def test_the_agent_of_launchd_starts_the_engine_and_never_as_root(tmp_path):
    page = (REPO / "docs" / "macos.md").read_text()
    command = next(line for line in page.splitlines() if line.startswith("sed ") and "arty-engine.plist" in line)
    tool(tmp_path / "bin", "python3", printing("Python 3.13.1"))
    (tmp_path / "Library" / "LaunchAgents").mkdir(parents=True)
    script = command.replace("~", str(tmp_path))
    subprocess.run(["bash", "-c", script], cwd=REPO, check=True, timeout=30,
                   env={"HOME": str(tmp_path), "PATH": f"{tmp_path}/bin:/usr/bin:/bin"})
    agent = plistlib.loads((tmp_path / "Library" / "LaunchAgents" / "arty-engine.plist").read_bytes())
    assert agent["ProgramArguments"] == [f"{tmp_path}/bin/python3", "-m", "arty_engine"] and agent["RunAtLoad"] is True
    assert agent["EnvironmentVariables"] == {"ARTY_ENGINE_CONFIG": f"{tmp_path}/arty-engine/engine.json"}
    assert agent["WorkingDirectory"] == f"{tmp_path}/arty-engine/src" and agent["KeepAlive"] == {"SuccessfulExit": False}
    assert agent["StandardOutPath"] == agent["StandardErrorPath"] == f"{tmp_path}/Library/Logs/arty-engine.log"
    assert agent["ExitTimeOut"] == 90 and "waits 90 seconds" in page
    assert "UserName" not in agent and "sudo" not in page
