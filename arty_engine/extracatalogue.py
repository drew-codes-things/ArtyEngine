import json
import re
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .processor import SYSTEMS

CATALOGUE_FILE = Path(__file__).with_name("extra_runtimes.json")
SYSTEM, PROCESSOR, CARD, DRIVER, C_LIBRARY = "system", "processor", "card", "driver", "c_library"
VIDEO_MEMORY, MEMORY, MEMORY_TOGETHER, DISK = "video_memory", "memory", "memory_together", "disk"
WINDOWS_VERSION = "windows_version"
KINDS = (SYSTEM, PROCESSOR, CARD, VIDEO_MEMORY, DRIVER, MEMORY, MEMORY_TOGETHER, DISK, C_LIBRARY, WINDOWS_VERSION)
GGUF = "gguf"
NEEDS_PINNING = "needs pinning"
ID = re.compile(r"extra-\d+")
VERSION = re.compile(r"[0-9A-Za-z][0-9A-Za-z.+-]*")
SHA256 = re.compile(r"[0-9a-f]{64}")
ARCHIVES = (".zip", ".tar.gz")


@dataclass(frozen=True)
class Package:
    platform: str
    url: str
    size_bytes: int | str
    sha256: str = ""
    lacks: str = ""
    afterwards: str = ""

    @property
    def is_pinned(self) -> bool:
        return isinstance(self.size_bytes, int) and self.sha256 not in ("", NEEDS_PINNING) and self.url != NEEDS_PINNING


@dataclass(frozen=True)
class Launch:
    binaries: dict
    arguments: tuple
    script: str = ""
    settings: dict | None = None

    @property
    def binary(self) -> str:
        return self.binaries.get(SYSTEMS.get(sys.platform, ""), "")


@dataclass(frozen=True)
class ExtraRuntime:
    id: str
    display_name: str
    licence: str
    licence_notice: str
    official_project: str
    version: str
    summary: str
    requirements: tuple
    packages: tuple = ()
    not_stated: tuple = ()
    launch: Launch | None = None
    reads: tuple = (GGUF,)
    by_hand: str = ""

    def package_for(self, platform: str) -> Package | None:
        return next((package for package in self.packages if package.platform == platform), None)

    def is_pinned(self, package: Package | None) -> bool:
        return bool(package and self.version and package.is_pinned)

    def is_installable(self, package: Package | None) -> bool:
        return self.is_pinned(package) and not package.lacks


def is_inside(address, project: str) -> bool:
    return isinstance(address, str) and address.startswith(f"{project}/") and ".." not in address and "%" not in address


def check_requirement(label: str, requirement: dict, project: str) -> None:
    if requirement.get("kind") not in KINDS:
        raise ValueError(f"{label}: {requirement.get('kind')!r} is not a kind of requirement ({', '.join(KINDS)})")
    if not is_inside(requirement.get("source"), project):
        raise ValueError(f"{label}: the source of {requirement['kind']} must be a page of the official project")
    try:
        date.fromisoformat(requirement.get("read_on"))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label}: {requirement['kind']} must say on which day its source was read") from error


def check_package(label: str, package: Package, project: str) -> None:
    if package.url != NEEDS_PINNING and not is_inside(package.url, f"{project}/releases/download"):
        raise ValueError(f"{label}: a package must be a release file of the official project")
    if package.url != NEEDS_PINNING and not package.url.endswith(ARCHIVES):
        raise ValueError(f"{label}: a package must be one of {', '.join(ARCHIVES)}")
    if package.sha256 not in ("", NEEDS_PINNING) and not SHA256.fullmatch(package.sha256):
        raise ValueError(f"{label}: the checksum must be a SHA-256 in small letters")
    if package.size_bytes != NEEDS_PINNING and (not isinstance(package.size_bytes, int) or package.size_bytes <= 0):
        raise ValueError(f"{label}: a package must say how big it is")


def read_entry(values: dict) -> ExtraRuntime:
    launch = values.get("launch")
    entry = ExtraRuntime(**{**values, "requirements": tuple(values["requirements"]),
                            "packages": tuple(Package(**package) for package in values.get("packages", [])),
                            "not_stated": tuple(values.get("not_stated", [])),
                            "reads": tuple(values.get("reads", [GGUF])),
                            "launch": Launch(**{**launch, "arguments": tuple(launch["arguments"])}) if launch else None})
    if not ID.fullmatch(entry.id):
        raise ValueError(f"{entry.id!r} is not an id such as extra-1")
    if entry.version and (not VERSION.fullmatch(entry.version) or ".." in entry.version):
        raise ValueError(f"{entry.id}: {entry.version!r} is not a version")
    if not entry.official_project.startswith("https://") or not entry.licence:
        raise ValueError(f"{entry.id} must name its official project and its licence")
    for requirement in entry.requirements:
        check_requirement(entry.id, requirement, entry.official_project)
    for package in entry.packages:
        check_package(entry.id, package, entry.official_project)
    return entry


def read_catalogue(path: Path = CATALOGUE_FILE) -> dict[str, ExtraRuntime]:
    entries = [read_entry(values) for values in json.loads(path.read_text(encoding="utf-8"))["runtimes"]]
    catalogue = {entry.id: entry for entry in entries}
    if len(catalogue) < len(entries):
        raise ValueError("two extra runtimes share an id")
    return catalogue
