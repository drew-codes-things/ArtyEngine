import argparse
import ctypes.util
import errno
import http.client
import os
import shlex
from dataclasses import dataclass
from pathlib import Path

from .backend import CPU, CUDA, ROCM, VULKAN, Backend, resolve_backend
from .config import CONFIG_ENV, DEFAULT_LISTEN, Config, listen_address
from .runtime import SERVER, locate_binary
from .server import SETTINGS_ERRORS, address_error, read_settings, reason_of
from .store import ModelStore, roots_in_older_layout

OK, MISSING, NOTE = "ok", "missing", "note"
BUILD_FOR = {CPU: "linux-x64", CUDA: "linux-cuda-12.8-x64", ROCM: "linux-rocm-10.0-x64", VULKAN: "linux-vulkan-x64"}
CUDA_LIBRARY = "cudart"
PROBE_TIMEOUT_SECONDS = 2
LOOPBACK = "127.0.0.1"
SERVER_NAME = "arty-engine/"


@dataclass(frozen=True)
class Finding:
    state: str
    about: str
    text: str


def without_local_models(config: Config) -> str:
    return NOTE if config.remote_models else MISSING


def runtime_finding(config: Config, backend: Backend) -> Finding:
    configured = Path(backend.runner_binary)
    binary = Path(locate_binary(backend.runner_binary, SERVER))
    if not binary.is_file():
        folder = configured if configured.is_dir() else configured.parent
        return Finding(without_local_models(config), "runtime",
                       f"no model runtime at {configured}; install it with python3 -m arty_engine runtime install "
                       f"--platform {BUILD_FOR[backend.name]} --dir {shlex.quote(str(folder))}, or set runner_binary to one you have")
    if not os.access(binary, os.X_OK):
        return Finding(MISSING, "runtime", f"{binary} may not be run by this account; chmod a+x makes it a program")
    return Finding(OK, "runtime", f"{binary}, for {backend.name} ({backend.reason})")


def cuda_library_findings(backend: Backend) -> list[Finding]:
    binary = Path(locate_binary(backend.runner_binary, SERVER))
    if backend.name != CUDA or not binary.is_file():
        return []
    folders = [binary.resolve().parent, *map(Path, backend.library_path)]
    if any(has_cuda_library(folder) for folder in folders) or ctypes.util.find_library(CUDA_LIBRARY):
        return []
    return [Finding(NOTE, "library_path", f"lib{CUDA_LIBRARY} was not found on this system or in library_path; the CUDA runtime needs it")]


def has_cuda_library(folder: Path) -> bool:
    return any(folder.glob(f"lib{CUDA_LIBRARY}.so*"))


def model_finding(config: Config) -> Finding:
    names = [model.name for model in ModelStore(config.roots).models()]
    if names:
        return Finding(OK, "model", f"{len(names)} in the store, such as {names[0]}")
    older = roots_in_older_layout(config.roots)
    if older:
        return Finding(MISSING, "model", f"{older[0]} is in the older layout; tools/migrate_store.py converts it")
    pull = f"curl -s http://{config.listen}/api/pull -d '{{\"model\": \"hf.co/<owner>/<repo>:<quant>\"}}'"
    return Finding(without_local_models(config), "model", f"none in {config.store}; with the engine running, get one with {pull}")


def folder_findings(config: Config) -> list[Finding]:
    return [Finding(MISSING, setting, f"this account cannot write to {folder}; run the check as the account the engine runs as, "
                                      f"or set {setting} to a folder of your own")
            for setting in ("store", "state_dir") if not is_writable(folder := nearest_folder(Path(getattr(config, setting))))]


def nearest_folder(path: Path) -> Path:
    return next(folder for folder in (path.absolute(), *path.absolute().parents) if folder.exists())


def is_writable(folder: Path) -> bool:
    return folder.is_dir() and os.access(folder, os.W_OK | os.X_OK)


def engine_finding(config: Config) -> Finding:
    try:
        host, port = listen_address(config.listen)
    except ValueError as error:
        return Finding(MISSING, "engine", str(error))
    refusal = address_error((host, port))
    if refusal and getattr(refusal, "errno", None) != errno.EADDRINUSE:
        return Finding(MISSING, "engine", f"cannot listen on {config.listen}: {reason_of(refusal)}; set listen to an address of this "
                                          f"machine and a port this account may use, such as {DEFAULT_LISTEN}")
    connection = http.client.HTTPConnection(host or LOOPBACK, port, timeout=PROBE_TIMEOUT_SECONDS)
    try:
        connection.connect()
    except OSError:
        if refusal:
            return other_program(config)
        return Finding(NOTE, "engine", f"not running at {config.listen}; start it with python3 -m arty_engine and the same --config")
    try:
        connection.request("GET", "/api/version")
        is_engine = (connection.getresponse().getheader("Server") or "").startswith(SERVER_NAME)
    except (OSError, http.client.HTTPException):
        is_engine = False
    finally:
        connection.close()
    if is_engine:
        return Finding(OK, "engine", f"running at http://{config.listen}")
    return other_program(config)


def other_program(config: Config) -> Finding:
    return Finding(MISSING, "engine", f"another program has {config.listen}; stop it or set listen to a free address")


def findings(path: str | None) -> list[Finding]:
    try:
        config, _, _ = read_settings(path)
    except SETTINGS_ERRORS as error:
        return [Finding(MISSING, "settings", str(error))]
    backend = resolve_backend(config)
    source = path or os.environ.get(CONFIG_ENV) or "the built-in defaults"
    return [Finding(OK, "settings", source), runtime_finding(config, backend), *cuda_library_findings(backend),
            *folder_findings(config), model_finding(config), engine_finding(config)]


def verdict(missing: int) -> str:
    if not missing:
        return "ready"
    return f"not ready: {missing} {'thing is' if missing == 1 else 'things are'} missing"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="arty-engine check", description="Say in plain words what the engine still needs before "
                                                                          "it can answer; starts, downloads and changes nothing")
    parser.add_argument("--config", default=None, help="engine.json (default: $ARTY_ENGINE_CONFIG or built-in defaults)")
    found = findings(parser.parse_args(argv).config)
    for finding in found:
        print(f"{finding.state:<8}{finding.about}: {finding.text}")
    missing = sum(finding.state == MISSING for finding in found)
    print(verdict(missing))
    return 1 if missing else 0
