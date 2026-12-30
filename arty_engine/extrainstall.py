import hashlib
import shutil
import stat
import tarfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from .extracatalogue import ExtraRuntime, Package
from .extrafacts import free_disk_mb
from .extrapath import WRITABLE_BY_OTHERS
from .runtime import (CHUNK_BYTES, EXECUTABLE_BITS, PARTIAL_SUFFIX, RuntimeInstallError, download, make_closed_folder, open_url,
                      safe_member, swap_in, unpack)

MB = 1024 * 1024
MOST_UNPACKED_MB = 16 * 1024
ZIP_MODE_SHIFT = 16
PLAIN_KINDS = (0, stat.S_IFREG, stat.S_IFDIR)
ARCHIVE_ROOT = PurePosixPath(".")
ENCRYPTED = 0x1
NUL = "\0"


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


def tar_members(archive: BinaryIO):
    with tarfile.open(fileobj=archive, mode="r:gz") as bundle:
        for member in bundle:
            yield member.name, member.size, member.isreg() or member.isdir()


def zip_members(archive: BinaryIO):
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            if member.flag_bits & ENCRYPTED:
                raise RuntimeInstallError(f"the download holds {member.filename!r}, an encrypted file; nothing was installed")
            name = member.orig_filename if NUL in member.orig_filename else member.filename
            yield name, member.file_size, stat.S_IFMT(member.external_attr >> ZIP_MODE_SHIFT) in PLAIN_KINDS


def check_members(members, folder: Path) -> None:
    room_mb = free_disk_mb(folder)
    unpacked_bytes = 0
    for name, size_bytes, is_plain in members:
        if NUL in name:
            raise RuntimeInstallError(f"the download holds an unsafe path {name!r}; nothing was installed")
        if PurePosixPath(name) != ARCHIVE_ROOT:
            safe_member(name)
        if not is_plain:
            raise RuntimeInstallError(f"the download holds {name!r}, a link or a device file; nothing was installed")
        unpacked_bytes += size_bytes
        if unpacked_bytes > MOST_UNPACKED_MB * MB:
            raise RuntimeInstallError(f"the download unpacks to more than {MOST_UNPACKED_MB} MB; nothing was installed")
        if room_mb is not None and unpacked_bytes > room_mb * MB:
            raise RuntimeInstallError("the unpacked download does not fit on the disk; nothing was installed")


def digest_of(archive: BinaryIO) -> str:
    digest = hashlib.sha256()
    while chunk := archive.read(CHUNK_BYTES):
        digest.update(chunk)
    return digest.hexdigest()


def unpack_zip(archive: BinaryIO, folder: Path) -> None:
    check_members(zip_members(archive), folder)
    unpack(archive, folder)


def unpack_tar(archive: BinaryIO, folder: Path) -> None:
    if not hasattr(tarfile, "data_filter"):
        raise RuntimeInstallError("this Python cannot unpack a tar archive safely; update Python")
    check_members(tar_members(archive), folder)
    folder.mkdir(parents=True)
    archive.seek(0)
    with tarfile.open(fileobj=archive, mode="r:gz") as bundle:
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
        download(package.url, archive, lambda url: SizedResponse(opener(url), package.size_bytes))
        with open(archive, "rb") as opened:
            found = digest_of(opened)
            if found != package.sha256:
                raise RuntimeInstallError(f"{package.url} has SHA-256 {found}, expected {package.sha256}; the download was deleted "
                                          "and nothing was installed")
            opened.seek(0)
            shutil.rmtree(staging, ignore_errors=True)
            (unpack_zip if package.url.endswith(".zip") else unpack_tar)(opened, staging)
        make_server_startable(entry, staging)
        for path in (folder, staging, *staging.rglob("*")):
            close_to_others(path)
        swap_in(staging, target)
    except RuntimeInstallError:
        raise
    except Exception as error:
        raise RuntimeInstallError(f"installing {entry.id} failed: {error}; nothing was installed") from error
    finally:
        archive.unlink(missing_ok=True)
        shutil.rmtree(staging, ignore_errors=True)
    return target
