import platform
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass

LINUX, WINDOWS, MAC = "linux", "windows", "macos"
SYSTEMS = {"linux": LINUX, "win32": WINDOWS, "darwin": MAC}
ARM = "arm64"
PROGRAM_TIMEOUT_SECONDS = 10
HAS_AN_ARM_PROCESSOR = ("/usr/sbin/sysctl", "-n", "hw.optional.arm64")
LIBRARY_PATH_VARIABLES = {MAC: "DYLD_LIBRARY_PATH"}
USUAL_LIBRARY_PATH_VARIABLE = "LD_LIBRARY_PATH"


def output_of(command: tuple) -> str | None:
    try:
        return subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=PROGRAM_TIMEOUT_SECONDS,
                              check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None


@dataclass(frozen=True)
class System:
    name: str
    machine: str = ""
    ask: Callable[[tuple], str | None] = output_of

    @property
    def is_mac(self) -> bool:
        return self.name == MAC

    @property
    def is_apple_silicon(self) -> bool:
        return self.is_mac and (self.machine == ARM or (self.ask(HAS_AN_ARM_PROCESSOR) or "").strip() == "1")

    @property
    def library_path_variable(self) -> str:
        return LIBRARY_PATH_VARIABLES.get(self.name, USUAL_LIBRARY_PATH_VARIABLE)


def current() -> System:
    return System(SYSTEMS.get(sys.platform, ""), platform.machine())
