import shutil
import tarfile
import zipfile
from pathlib import Path

from .extracatalogue import ExtraRuntime, Package
from .extrapath import WRITABLE_BY_OTHERS
from .runtime import EXECUTABLE_BITS, PARTIAL_SUFFIX, RuntimeInstallError, download, make_closed_folder, open_url, swap_in, unpack

MB = 1024 * 1024


class SizedResponse:
    def __init__(self, response, size_bytes: int):
        self.response = response
        self.left = size_bytes

    def __enter__(self):
        self.response.__enter__()
        return self

    def __exit__(self, *problem):
        return self.response.__exit__(*problem)

    def read(self, count: int) -> bytes:
        chunk = self.response.read(count)
        self.left -= len(chunk)
        if self.left < 0:
            raise OSError("it is bigger than the size this engine lists for it")
        return chunk


def folder_of(entry: ExtraRuntime, folder: Path) -> Path:
    return folder / f"{entry.id}-{entry.version}"


def size_in_words(package: Package | None) -> str:
    return f"{package.size_bytes / MB:.0f} MB" if package else "of a size its project does not list for this machine"


def terms(entry: ExtraRuntime, package: Package | None) -> str:
    return (f"{entry.display_name} {entry.version} is a download {'of ' if package else ''}{size_in_words(package)} from "
            f"{entry.official_project}, under the {entry.licence} licence")


def unpack_tar(archive: Path, folder: Path) -> None:
    if not hasattr(tarfile, "data_filter"):
        raise RuntimeInstallError("this Python cannot unpack a tar archive safely; update Python")
    folder.mkdir(parents=True)
    with tarfile.open(archive, "r:gz") as bundle:
        bundle.extractall(folder, filter="data")


def make_server_startable(entry: ExtraRuntime, folder: Path) -> None:
    if entry.launch is None:
        return
    server = folder / entry.launch.binary
    if not server.is_file():
        raise RuntimeInstallError(f"the download of {entry.id} holds no {entry.launch.binary}; nothing was installed")
    server.chmod(server.stat().st_mode | EXECUTABLE_BITS)


def close_to_others(path: Path) -> None:
    if not path.is_symlink():
        path.chmod(path.stat().st_mode & ~WRITABLE_BY_OTHERS)


def install(entry: ExtraRuntime, package: Package | None, folder: Path, opener=open_url) -> Path:
    if not entry.is_pinned(package):
        raise RuntimeInstallError(f"{entry.id} has no pinned version and checksum for this machine; nothing was downloaded")
    target = folder_of(entry, folder)
    archive, staging = (folder / f"{target.name}{ending}{PARTIAL_SUFFIX}" for ending in (".download", ""))
    make_closed_folder(folder)
    try:
        found = download(package.url, archive, lambda url: SizedResponse(opener(url), package.size_bytes))
        if found != package.sha256:
            raise RuntimeInstallError(f"{package.url} has SHA-256 {found}, expected {package.sha256}; nothing was installed")
        shutil.rmtree(staging, ignore_errors=True)
        (unpack if package.url.endswith(".zip") else unpack_tar)(archive, staging)
        make_server_startable(entry, staging)
        for path in (folder, staging, *staging.rglob("*")):
            close_to_others(path)
        swap_in(staging, target)
    except (OSError, tarfile.TarError, zipfile.BadZipFile, EOFError) as error:
        raise RuntimeInstallError(f"installing {entry.id} failed: {error}; nothing was installed") from error
    finally:
        archive.unlink(missing_ok=True)
        shutil.rmtree(staging, ignore_errors=True)
    return target
