import argparse
import ctypes.util
import errno
import http.client
import os
import re
import shlex
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

from .backend import CPU, CUDA, ROCM, VULKAN, Backend, resolve_backend
from .config import CONFIG_ENV, DEFAULT_LISTEN, Config, listen_address
from .processgroup import ProcessGroup
from .runtime import SERVER, locate_binary
from .scrub import scrub
from .server import SETTINGS_ERRORS, address_error, read_settings, reason_of
from .store import ModelStore, roots_in_older_layout
from .wsl import runtime_environment

OK, MISSING, NOTE = "ok", "missing", "note"
BUILD_FOR = {CPU: "linux-x64", CUDA: "linux-cuda-12.8-x64", ROCM: "linux-rocm-10.0-x64", VULKAN: "linux-vulkan-x64"}
CUDA_LIBRARY = "cudart"
PROBE_TIMEOUT_SECONDS = 2
VERSION_QUESTION = "--version"
VERSION_TIMEOUT_SECONDS = 10
LAST_WORDS_SECONDS = 1
VERSION_LINE = re.compile(r"\bversion\b.*\d", re.IGNORECASE)
MOST_QUOTED_CHARS = 200
MOST_READ_BYTES = 65_536
MOST_SEARCHED_CHARS = 1000
ACCOUNT_HINT = "correct the settings file, or run the check as the account the engine runs as"
LOOPBACK = "127.0.0.1"
SERVER_NAME = "arty-engine/"


@dataclass(frozen=True)
class Finding:
    state: str
    about: str
    text: str


def without_local_models(config: Config) -> str:
    return NOTE if config.remote_models else MISSING


def install_command(backend: Backend) -> str:
    configured = Path(backend.runner_binary)
    folder = configured if configured.is_dir() else configured.parent
    return f"python3 -m arty_engine runtime install --platform {BUILD_FOR[backend.name]} --dir {shlex.quote(str(folder))}"


def quoted_line(line: str) -> str:
    return "".join(character if character.isprintable() else " " for character in scrub(line)).strip()[:MOST_QUOTED_CHARS]


def start_reading(process: ProcessGroup, answer: bytearray) -> threading.Thread:
    own_end = os.dup(process.stdout.fileno())

    def read() -> None:
        try:
            while len(answer) < MOST_READ_BYTES and (piece := os.read(own_end, MOST_READ_BYTES - len(answer))):
                answer.extend(piece)
        finally:
            os.close(own_end)
        if len(answer) == MOST_READ_BYTES:
            process.kill()

    reader = threading.Thread(target=read, name="version-answer", daemon=True)
    reader.start()
    return reader


def read_answer(process: ProcessGroup) -> tuple[bytes, bool]:
    answer, is_late = bytearray(), False
    reader = start_reading(process, answer)
    try:
        process.wait(VERSION_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        is_late = True
        process.kill()
        process.wait()
    reader.join(LAST_WORDS_SECONDS)
    return bytes(answer), is_late


def ask_version(binary: Path, backend: Backend) -> tuple[str, str]:
    folders = [*backend.library_path, str(binary.resolve().parent)]
    try:
        with ProcessGroup([str(binary), VERSION_QUESTION], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          env=runtime_environment(folders, backend.name), start_new_session=True) as process:
            output, is_late = read_answer(process)
    except OSError as error:
        return "", error.strerror or str(error)
    if len(output) == MOST_READ_BYTES:
        return "", f"it wrote {MOST_READ_BYTES} bytes and more, which no runtime does"
    if is_late:
        return "", f"there was no answer within {VERSION_TIMEOUT_SECONDS} seconds"
    lines = [line for line in output.decode(errors="replace").splitlines() if line.strip()]
    version = next((line for line in lines if VERSION_LINE.search(line[:MOST_SEARCHED_CHARS])), "")
    if version and process.returncode == 0:
        return quoted_line(version), ""
    said = f"said: {quoted_line(lines[-1])}" if lines else "said nothing"
    return "", f"it ended with code {process.returncode} and {said}" if process.returncode else f"it {said}"


def runtime_finding(config: Config, backend: Backend) -> Finding:
    configured = Path(backend.runner_binary)
    binary = Path(locate_binary(backend.runner_binary, SERVER))
    if not binary.is_file():
        return Finding(without_local_models(config), "runtime",
                       f"no model runtime at {configured}; install it with {install_command(backend)}, "
                       f"or set runner_binary to one you have")
    if not os.access(binary, os.X_OK):
        return Finding(MISSING, "runtime", f"{binary} may not be run by this account; chmod a+x makes it a program")
    version, problem = ask_version(binary, backend)
    if problem:
        return Finding(MISSING, "runtime", f"{binary} does not work as a model runtime, asked for its version: {problem}; add the folder "
                                           "of a library it misses to library_path, or install it again with "
                                           f"{install_command(backend)} --replace")
    if backend.name != CPU and is_processor_build(binary):
        return Finding(NOTE, "runtime", f"{binary} is the {BUILD_FOR[CPU]} build, for the processor only, so models do not use the card "
                                        f"({backend.name}, {backend.reason}); {install_command(backend)} gets the build for it; "
                                        f"it answers {version}")
    return Finding(OK, "runtime", f"{binary}, for {backend.name} ({backend.reason}); it answers {version}")


def is_processor_build(binary: Path) -> bool:
    return binary.resolve().parent.name.endswith(f"-{BUILD_FOR[CPU]}")


def cuda_library_findings(backend: Backend) -> list[Finding]:
    binary = Path(locate_binary(backend.runner_binary, SERVER))
    if backend.name != CUDA or not binary.is_file() or is_processor_build(binary):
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
    return next(folder for folder in (path.absolute(), *path.absolute().parents) if os.path.exists(folder))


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


def look(about: str, find, *subjects) -> list[Finding]:
    try:
        found = find(*subjects)
    except SETTINGS_ERRORS as error:
        return [Finding(MISSING, about, f"{reason_of(error)}; {ACCOUNT_HINT}")]
    return found if isinstance(found, list) else [found]


def findings(path: str | None) -> list[Finding]:
    try:
        config, _, _ = read_settings(path)
    except SETTINGS_ERRORS as error:
        return [Finding(MISSING, "settings", f"{reason_of(error)}; {ACCOUNT_HINT}")]
    backend = resolve_backend(config)
    source = path or os.environ.get(CONFIG_ENV) or "the built-in defaults"
    return [Finding(OK, "settings", source), *look("runtime", runtime_finding, config, backend),
            *look("library_path", cuda_library_findings, backend), *look("folders", folder_findings, config),
            *look("model", model_finding, config), *look("engine", engine_finding, config)]


def verdict(missing: int) -> str:
    if not missing:
        return "ready"
    return f"not ready: {missing} {'thing is' if missing == 1 else 'things are'} missing"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="arty-engine check", description="Say in plain words what the engine still needs before "
                                                                          "it can answer; starts no model, downloads and changes nothing")
    parser.add_argument("--config", default=None, help="engine.json (default: $ARTY_ENGINE_CONFIG or built-in defaults)")
    found = findings(parser.parse_args(argv).config)
    for finding in found:
        print(f"{finding.state:<8}{finding.about}: {finding.text}")
    missing = sum(finding.state == MISSING for finding in found)
    print(verdict(missing))
    return 1 if missing else 0
