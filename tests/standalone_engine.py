import hashlib
import json
import os
import site
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

from arty_engine.runner import free_port
from fake_store import EMBED, QWEN3
from gguf_writer import write_gguf

REPO = Path(__file__).resolve().parents[1]
TESTS = REPO / "tests"
WAIT_SECONDS = 20
KEPT_VARIABLES = ("PATH", "PYTHONPATH", "LANG", "SYSTEMROOT")
STAND_IN = f"""#!{sys.executable}
import sys
import time
if sys.argv[1:] == ["--version"]:
    print("loading libraries")
    print("version: 7 (stand-in)")
    sys.exit()
sys.path[:0] = [{str(TESTS)!r}, {str(REPO)!r}]
from fake_runner import FakeRunnerServer, read_api_key
from test_compat import REPLIES
port = int(sys.argv[sys.argv.index("--port") + 1])
FakeRunnerServer(port, REPLIES, api_key=read_api_key(sys.argv))
time.sleep(120)
"""


class StandaloneEngine:
    def __init__(self, folder: Path):
        self.folder = folder
        self.home = folder / "home"
        self.home.mkdir()
        self.settings_file = folder / "engine.json"
        self.address = f"127.0.0.1:{free_port()}"
        self.url = f"http://{self.address}"
        self.runtime_folder = folder / "runtime"
        self.log = folder / "engine.log"
        self.process = None
        self.write_settings()

    def write_settings(self, **changed) -> None:
        settings = {"listen": self.address, "store": str(self.folder / "models"), "state_dir": str(self.folder / "state"),
                    "runner_binary": str(self.runtime_folder / "server"), "library_path": [], "gpu_backend": "cpu"}
        self.settings_file.write_text(json.dumps({**settings, **changed}))

    @property
    def environment(self) -> dict:
        kept = {name: os.environ[name] for name in KEPT_VARIABLES if name in os.environ}
        return {**kept, "HOME": str(self.home), "TMPDIR": str(self.home), "PYTHONUSERBASE": site.getuserbase(),
                "PYTHONDONTWRITEBYTECODE": "1"}

    def run(self, *arguments: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-m", "arty_engine", *arguments], cwd=REPO, env=self.environment,
                              capture_output=True, text=True, timeout=WAIT_SECONDS)

    def check(self) -> subprocess.CompletedProcess:
        return self.run("check", "--config", str(self.settings_file))

    def install_stand_in(self) -> subprocess.CompletedProcess:
        archive = self.folder / "stand-in.zip"
        with zipfile.ZipFile(archive, "w") as bundle:
            bundle.writestr("arty-runtime-server", STAND_IN)
        return self.run("runtime", "install", "--platform", "linux-x64", "--dir", str(self.runtime_folder), "--url",
                        archive.as_uri(), "--sha256", hashlib.sha256(archive.read_bytes()).hexdigest())

    def start(self) -> None:
        with open(self.log, "w") as log:
            self.process = subprocess.Popen([sys.executable, "-m", "arty_engine", "--config", str(self.settings_file)], cwd=REPO,
                                            env=self.environment, stdout=log, stderr=subprocess.STDOUT)
        ends = time.monotonic() + WAIT_SECONDS
        while not self.answers():
            assert self.process.poll() is None and time.monotonic() < ends, self.log.read_text()
            time.sleep(0.05)

    def answers(self) -> bool:
        try:
            return bool(urllib.request.urlopen(f"{self.url}/health", timeout=WAIT_SECONDS).read())
        except OSError:
            return False

    def add_models(self) -> None:
        for name, metadata in (("chatty", QWEN3), ("finder", EMBED)):
            file = self.folder / f"{name}.gguf"
            write_gguf(file, metadata, {"blk.0.w": (10, 10)})
            digest = f"sha256:{hashlib.sha256(file.read_bytes()).hexdigest()}"
            self.post(f"/api/blobs/{digest}", file.read_bytes())
            self.post("/api/create", json.dumps({"model": name, "files": {file.name: digest}}).encode())

    def post(self, path: str, data: bytes, key: str = "") -> str:
        request = urllib.request.Request(f"{self.url}{path}", data=data, headers={"Content-Type": "application/json"})
        if key:
            request.add_header("Authorization", f"Bearer {key}")
        with urllib.request.urlopen(request, timeout=WAIT_SECONDS) as answer:
            return answer.read().decode()

    def ask(self, path: str, body: dict, key: str = "") -> str:
        return self.post(path, json.dumps(body).encode(), key)

    def stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            self.process.wait(WAIT_SECONDS)
