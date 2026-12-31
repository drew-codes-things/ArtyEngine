import argparse
import ctypes.util
import errno
import http.client
import os
import re
import shlex
from dataclasses import dataclass
from pathlib import Path

from . import system
from .backend import CPU, CUDA, ROCM, VULKAN, Backend, resolve_backend
from .config import CONFIG_ENV, DEFAULT_LISTEN, Config, listen_address
from .mac import QUARANTINE, is_quarantined
from .runtime import MAC_METAL, MAC_PROCESSOR, SERVER, ReleaseInfo, lacks_mac_runtime, locate_binary, no_mac_runtime
from .runtimequestion import ask_runtime
from .scrub import scrub
from .server import SETTINGS_ERRORS, address_error, read_settings, reason_of
from .store import ModelStore, roots_in_older_layout

OK, MISSING, NOTE = "ok", "missing", "note"
BUILD_FOR = {CPU: "linux-x64", CUDA: "linux-cuda-12.8-x64", ROCM: "linux-rocm-10.0-x64", VULKAN: "linux-vulkan-x64"}
CUDA_LIBRARY = "cudart"
PROBE_TIMEOUT_SECONDS = 2
VERSION_QUESTION = "--version"
INSTALL_COMMANDS = {"Debian and Ubuntu": "sudo apt install", "Fedora": "sudo dnf install", "Arch": "sudo pacman -S", "Alpine": "apk add"}
PACKAGES = {"libgomp.so.1": ("libgomp1", "libgomp", "gcc-libs", "libgomp"),
            "libvulkan.so.1": ("libvulkan1", "vulkan-loader", "vulkan-icd-loader", "vulkan-loader")}
LIBRARY_NAME = r"(lib[\w.+-]{1,100})"
MISSED_LIBRARY = re.compile(rf"{LIBRARY_NAME}: cannot open shared object file|Error loading shared library {LIBRARY_NAME}:"
                           rf"|Library not loaded: (?:\S*/)?{LIBRARY_NAME}")
VERSION_TIMEOUT_SECONDS = 10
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


def build_for(backend_name: str) -> str:
    own = system.current()
    if own.is_mac:
        return MAC_METAL if own.is_apple_silicon else MAC_PROCESSOR
    return BUILD_FOR[backend_name]


def way_to_get_a_runtime(backend: Backend) -> str:
    platform = build_for(backend.name)
    return no_mac_runtime(platform) if lacks_mac_runtime(platform, ReleaseInfo.read()) else f"install it with {install_command(backend)}"


def install_command(backend: Backend) -> str:
    configured = Path(backend.runner_binary)
    folder = configured if configured.is_dir() else configured.parent
    return f"python3 -m arty_engine runtime install --platform {build_for(backend.name)} --dir {shlex.quote(str(folder))}"


def quoted_line(line: str) -> str:
    return "".join(character if character.isprintable() else " " for character in scrub(line)).strip()


def ask_version(binary: Path, backend: Backend) -> tuple[str, str]:
    folders = [*backend.library_path, str(binary.resolve().parent)]
    answer = ask_runtime(binary, VERSION_QUESTION, folders, backend.name, VERSION_TIMEOUT_SECONDS, MOST_READ_BYTES)
    if answer.problem:
        return "", answer.problem
    lines = [line for line in answer.text.splitlines() if line.strip()]
    version = next((line for line in lines if VERSION_LINE.search(line[:MOST_SEARCHED_CHARS])), "")
    if version and answer.code == 0:
        return quoted_line(version)[:MOST_QUOTED_CHARS], ""
    telling = next((line for line in lines if missed_library(line)), lines[-1] if lines else "")
    said = f"said: {quoted_line(telling)}" if telling else "said nothing"
    return "", f"it ended with code {answer.code} and {said}" if answer.code else f"it {said}"


def missed_library(text: str) -> str:
    found = MISSED_LIBRARY.search(text)
    return next(filter(None, found.groups())) if found else ""


def runtime_repair(problem: str, backend: Backend) -> str:
    library = missed_library(problem)
    if library in PACKAGES:
        commands = [f"on {system} with {command} {package}"
                    for (system, command), package in zip(INSTALL_COMMANDS.items(), PACKAGES[library])]
        return f"install {library} on this system, {', '.join(commands)}"
    add_folder = f"add the folder of {library or 'a library it misses'} to library_path"
    if lacks_mac_runtime(build_for(backend.name), ReleaseInfo.read()):
        return f"{add_folder}, or build and install it again (docs/macos.md)"
    return f"{add_folder}, or install it again with {install_command(backend)} --replace"


def runtime_finding(config: Config, backend: Backend) -> Finding:
    configured = Path(backend.runner_binary)
    binary = Path(locate_binary(backend.runner_binary, SERVER))
    if not binary.is_file():
        return Finding(without_local_models(config), "runtime",
                       f"no model runtime at {configured}; {way_to_get_a_runtime(backend)}, "
                       f"or set runner_binary to one you have")
    if not os.access(binary, os.X_OK):
        return Finding(MISSING, "runtime", f"{binary} may not be run by this account; chmod a+x makes it a program")
    if is_quarantined(binary.resolve()):
        folder = shlex.quote(str(binary.resolve().parent))
        return Finding(MISSING, "runtime", f"macOS stops {binary}, because it is marked as a download; if you trust where it came from, "
                                           f"take the mark off its folder with xattr -dr {QUARANTINE} {folder}")
    version, problem = ask_version(binary, backend)
    if problem:
        return Finding(MISSING, "runtime", f"{binary} does not work as a model runtime, asked for its version: "
                                           f"{problem[:MOST_QUOTED_CHARS]}; "
                                           f"{runtime_repair(problem, backend)}")
    if backend.name != CPU and is_processor_build(binary):
        return Finding(NOTE, "runtime", f"{binary} is the {processor_build()} build, for the processor only, so models do not use the card "
                                        f"({backend.name}, {backend.reason}); {way_to_the_build(backend)}; "
                                        f"it answers {version}")
    return Finding(OK, "runtime", f"{binary}, for {backend.name} ({backend.reason}); it answers {version}")


def way_to_the_build(backend: Backend) -> str:
    platform = build_for(backend.name)
    if lacks_mac_runtime(platform, ReleaseInfo.read()):
        return no_mac_runtime(platform)
    return f"{install_command(backend)} gets the build for it"


def processor_build() -> str:
    return MAC_PROCESSOR if system.current().is_mac else BUILD_FOR[CPU]


def is_processor_build(binary: Path) -> bool:
    return binary.resolve().parent.name.endswith(f"-{processor_build()}")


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
