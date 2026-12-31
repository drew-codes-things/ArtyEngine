import argparse
import hashlib
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arty_engine import VERSION
from arty_engine.runtime import (MAC_METAL, MAC_PLATFORMS, MAC_PROCESSOR, SERVER_BINARY, WINDOWS_SUFFIX, WORKER_BINARY, ReleaseInfo,
                                 RuntimeInstallError, asset_name, lacks_mac_runtime)

REPOSITORY = Path(__file__).resolve().parents[1]
NOTICES = REPOSITORY / "THIRD_PARTY_NOTICES"
REQUIRED_COPYRIGHT = "Copyright (c) 2023-2026 The ggml authors"
LICENSE_NAMES = ("LICENSE", "LICENSE.txt", "LICENSE.md")
SERVER_ENDING = "-server"
WORKER_ENDING = "rpc-server"
FIXED_TIME = (1980, 1, 1, 0, 0, 0)
EXECUTABLE_MODE = 0o755
PLAIN_MODE = 0o644
CHUNK_BYTES = 1024 * 1024
REQUEST_TIMEOUT_SECONDS = 120
CHECKSUMS = "SHA256SUMS"
ELF_MAGIC = b"\x7fELF"
UPSTREAM_LIBRARY_PREFIX = "lib" + "ll" + "ama"
ENGINE_LIBRARY_PREFIX = "libarty-runtime"
BACKEND_MODULE = re.compile(r"^libggml-(?!base\.)[A-Za-z0-9_-]+\.so$")
PATCHELF_TIMEOUT_SECONDS = 60
PE_MAGIC = b"MZ"
UPSTREAM_WINDOWS_PREFIX = "ll" + "ama"
ENGINE_WINDOWS_PREFIX = "arty-runtime"
WINDOWS_BACKEND_MODULE = re.compile(r"^ggml-(?!base\.)[A-Za-z0-9_-]+\.dll$", re.IGNORECASE)
OPENMP_LIBRARY = re.compile(r"^libomp[0-9]*\.(dll|so(\..*)?)$", re.IGNORECASE)
OPENMP_LICENCE_PATTERN = "LICENSE-*OpenMP*"
NOTICES_MIT_TEXT = re.compile(r"^MIT License\n.*?^SOFTWARE\.\n", re.MULTILINE | re.DOTALL)
ARCHIVE_ROOT_ENTRIES = (".", "./")
EXTRA_LICENCE_PREFIX = "LICENSE-"
MACH_O_HEADER = struct.Struct("<IiiIIIII")
MACH_O_COMMAND = struct.Struct("<II")
MACH_O_MAGIC = 0xFEEDFACF
MACH_O_PROCESSORS = {MAC_METAL: 0x0100000C, MAC_PROCESSOR: 0x01000007}
LIBRARY_COMMANDS = {"plain": 0xC, "lazy": 0x20, "weak": 0x80000018, "passed on": 0x8000001F, "upward": 0x80000023}
SIGNATURE_COMMAND = 0x1D
LONGEST_MACH_O_COMMANDS = 1024 * 1024
MAC_SYSTEM_FOLDERS = ("/usr/lib/", "/System/Library/")
PE_TOOL_HINT = "install it with: pip install lief"


class PackagingError(RuntimeError):
    pass


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url: str, target: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": f"arty-engine-packager/{VERSION}"})
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response, open(target, "wb") as output:
            shutil.copyfileobj(response, output, CHUNK_BYTES)
    except (urllib.error.URLError, OSError) as error:
        raise PackagingError(f"couldn't download {url}: {error}") from error


def is_safe(name: str) -> bool:
    member = PurePosixPath(name.replace("\\", "/"))
    return not member.is_absolute() and ".." not in member.parts and bool(member.parts) and ":" not in member.parts[0]


def is_root_folder(member: tarfile.TarInfo) -> bool:
    return member.isdir() and member.name in ARCHIVE_ROOT_ENTRIES


def extract(archive: Path, folder: Path) -> None:
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as bundle:
            unsafe = [name for name in bundle.namelist() if not is_safe(name)]
            if unsafe:
                raise PackagingError(f"{archive.name} holds unsafe paths such as {unsafe[0]!r}")
            bundle.extractall(folder)
        return
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive) as bundle:
            unsafe = [member.name for member in bundle.getmembers() if not is_root_folder(member) and not is_safe(member.name)]
            if unsafe:
                raise PackagingError(f"{archive.name} holds unsafe paths such as {unsafe[0]!r}")
            bundle.extractall(folder, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
        return
    raise PackagingError(f"{archive.name} is neither a zip nor a tar archive")


def stem(path: Path) -> str:
    return path.name.removesuffix(WINDOWS_SUFFIX)


def one_binary(folder: Path, chosen: str, matches, role: str) -> Path:
    if chosen:
        found = [path for path in folder.rglob(chosen) if path.is_file()]
    else:
        found = [path for path in folder.rglob("*") if path.is_file() and matches(stem(path))]
    if len(found) != 1:
        names = ", ".join(sorted(path.name for path in found)) or "none"
        raise PackagingError(f"expected one {role} binary in the archive, found {names}; name it with --{role}-binary")
    return found[0]


def is_server_name(name: str) -> bool:
    return name.endswith(SERVER_ENDING) and "rpc" not in name


def is_worker_name(name: str) -> bool:
    return name.endswith(WORKER_ENDING)


def license_file(folder: Path) -> Path | None:
    for name in LICENSE_NAMES:
        found = sorted(folder.rglob(name))
        if found:
            return found[0]
    return None


def required_license_file(folder: Path) -> Path:
    found = license_file(folder)
    if found is None:
        raise PackagingError("the archive has no LICENSE file; the runtime's MIT notice must ship with it")
    return found


def licence_from_notices(staging: Path) -> Path:
    found = NOTICES_MIT_TEXT.search(NOTICES.read_text())
    if not found:
        raise PackagingError("the archive has no LICENSE file and THIRD_PARTY_NOTICES holds no MIT License text to ship instead")
    target = staging / "LICENSE"
    target.write_text(found.group(0))
    return target


def openmp_licences(folder: Path, files: list[tuple[Path, str, int]]) -> list[tuple[Path, str, int]]:
    if not any(OPENMP_LIBRARY.match(name) for _, name, _ in files):
        return []
    found = sorted(path for path in folder.rglob(OPENMP_LICENCE_PATTERN) if path.is_file())
    if not found:
        raise PackagingError("the build ships the OpenMP runtime without its licence (a LICENSE-*OpenMP* file)")
    return [(path, path.name, PLAIN_MODE) for path in found]


def is_elf(path: Path) -> bool:
    with open(path, "rb") as handle:
        return handle.read(len(ELF_MAGIC)) == ELF_MAGIC


def shipped_name(name: str) -> str:
    if name.startswith(UPSTREAM_LIBRARY_PREFIX):
        return ENGINE_LIBRARY_PREFIX + name[len(UPSTREAM_LIBRARY_PREFIX):]
    return name


def run_patchelf(patchelf: str, *arguments: str) -> str:
    try:
        finished = subprocess.run([patchelf, *arguments], capture_output=True, text=True, timeout=PATCHELF_TIMEOUT_SECONDS)
    except OSError as error:
        raise PackagingError(f"couldn't run {patchelf}: {error}") from error
    if finished.returncode != 0:
        raise PackagingError(f"patchelf {' '.join(arguments)} failed: {finished.stderr.strip()}")
    return finished.stdout


def needed_names(patchelf: str, path: Path) -> list[str]:
    return [line.strip() for line in run_patchelf(patchelf, "--print-needed", str(path)).splitlines() if line.strip()]


def backend_modules(folder: Path) -> list[Path]:
    return sorted(path for path in folder.iterdir() if path.is_file() and BACKEND_MODULE.match(path.name))


def linked_libraries(patchelf: str, folder: Path, roots: list[Path]) -> dict[str, Path]:
    shipped: dict[str, Path] = {}
    waiting = list(roots)
    while waiting:
        for name in needed_names(patchelf, waiting.pop()):
            candidate = folder / name
            if name in shipped or not candidate.is_file():
                continue
            shipped[name] = candidate.resolve()
            waiting.append(shipped[name])
    return shipped


def renamed_copy(patchelf: str, source: Path, staging: Path, name: str, renames: dict[str, str]) -> Path:
    target = staging / name
    shutil.copyfile(source, target)
    arguments = ["--set-soname", name] if name in renames.values() else []
    for needed in needed_names(patchelf, target):
        if needed in renames:
            arguments += ["--replace-needed", needed, renames[needed]]
    if arguments:
        run_patchelf(patchelf, *arguments, str(target))
    return target


def linux_files(patchelf: str, server: Path, worker: Path, staging: Path) -> list[tuple[Path, str, int]]:
    for binary in (server, worker):
        if not is_elf(binary):
            raise PackagingError(f"{binary.name} is not a Linux (ELF) binary")
    modules = backend_modules(server.parent)
    linked = linked_libraries(patchelf, server.parent, [server, worker, *modules])
    for module in modules:
        linked.setdefault(module.name, module)
    renames = {name: shipped_name(name) for name in linked if shipped_name(name) != name}
    files = [(renamed_copy(patchelf, server, staging, SERVER_BINARY, renames), SERVER_BINARY, EXECUTABLE_MODE),
             (renamed_copy(patchelf, worker, staging, WORKER_BINARY, renames), WORKER_BINARY, EXECUTABLE_MODE)]
    for name, source in sorted(linked.items()):
        shipped = renames.get(name, name)
        files.append((renamed_copy(patchelf, source, staging, shipped, renames), shipped, EXECUTABLE_MODE))
    return files


def load_pe_tool():
    try:
        import lief
    except ImportError as error:
        raise PackagingError(f"lief is needed to give the Windows libraries their ArtyEngine names; {PE_TOOL_HINT}") from error
    return lief


def is_pe(path: Path) -> bool:
    with open(path, "rb") as handle:
        return handle.read(len(PE_MAGIC)) == PE_MAGIC


def windows_shipped_name(name: str) -> str:
    if name.lower().startswith(UPSTREAM_WINDOWS_PREFIX):
        return ENGINE_WINDOWS_PREFIX + name[len(UPSTREAM_WINDOWS_PREFIX):]
    return name


def parsed_pe(pe_tool, path: Path):
    binary = pe_tool.PE.parse(str(path))
    if binary is None:
        raise PackagingError(f"{path.name} is not a Windows (PE) binary lief can read")
    return binary


def pe_imports(pe_tool, path: Path) -> list[str]:
    binary = parsed_pe(pe_tool, path)
    return [entry.name for entry in binary.imports] + [entry.name for entry in binary.delay_imports]


def imported_libraries(pe_tool, folder: Path, roots: list[Path]) -> dict[str, Path]:
    present = {path.name.lower(): path for path in folder.iterdir() if path.is_file()}
    shipped: dict[str, Path] = {}
    waiting = list(roots)
    while waiting:
        for name in pe_imports(pe_tool, waiting.pop()):
            candidate = present.get(name.lower())
            if candidate is None or candidate.name in shipped:
                continue
            shipped[candidate.name] = candidate
            waiting.append(candidate)
    return shipped


def rename_pe_entries(binary, renames: dict[str, str], own_name: str) -> bool:
    lowered = {old.lower(): new for old, new in renames.items()}
    changed = False
    for entry in [*binary.imports, *binary.delay_imports]:
        new_name = lowered.get(entry.name.lower())
        if new_name:
            entry.name = new_name
            changed = True
    if own_name in renames.values() and binary.has_exports:
        binary.get_export().name = own_name
        changed = True
    return changed


def renamed_pe(pe_tool, source: Path, staging: Path, name: str, renames: dict[str, str]) -> Path:
    target = staging / name
    binary = parsed_pe(pe_tool, source)
    if not rename_pe_entries(binary, renames, name):
        shutil.copyfile(source, target)
        return target
    config = pe_tool.PE.Builder.config_t()
    config.imports = True
    config.exports = binary.has_exports
    binary.write(str(target), config)
    left = {old.lower() for old in renames} & {imported.lower() for imported in pe_imports(pe_tool, target)}
    if left:
        raise PackagingError(f"{name} still imports {', '.join(sorted(left))} after renaming")
    return target


def windows_files(pe_tool, server: Path, worker: Path, staging: Path) -> list[tuple[Path, str, int]]:
    for binary in (server, worker):
        if not is_pe(binary):
            raise PackagingError(f"{binary.name} is not a Windows (PE) binary")
    folder = server.parent
    modules = sorted(path for path in folder.iterdir() if path.is_file() and WINDOWS_BACKEND_MODULE.match(path.name))
    linked = imported_libraries(pe_tool, folder, [server, worker, *modules])
    for module in modules:
        linked.setdefault(module.name, module)
    renames = {name: windows_shipped_name(name) for name in linked if windows_shipped_name(name) != name}
    files = [(renamed_pe(pe_tool, server, staging, SERVER_BINARY + WINDOWS_SUFFIX, renames), SERVER_BINARY + WINDOWS_SUFFIX,
              EXECUTABLE_MODE),
             (renamed_pe(pe_tool, worker, staging, WORKER_BINARY + WINDOWS_SUFFIX, renames), WORKER_BINARY + WINDOWS_SUFFIX,
              EXECUTABLE_MODE)]
    for name, source in sorted(linked.items()):
        shipped = renames.get(name, name)
        files.append((renamed_pe(pe_tool, source, staging, shipped, renames), shipped, EXECUTABLE_MODE))
    return files


def mach_o_commands(path: Path, platform: str) -> list[tuple[int, bytes]]:
    with open(path, "rb") as handle:
        header, rest = handle.read(MACH_O_HEADER.size), handle.read(LONGEST_MACH_O_COMMANDS)
    fields = MACH_O_HEADER.unpack(header) if len(header) == MACH_O_HEADER.size else (0,) * 8
    if fields[0] != MACH_O_MAGIC or fields[1] != MACH_O_PROCESSORS[platform]:
        raise PackagingError(f"{path.name} is not a macOS (Mach-O) binary for {platform}")
    commands, offset = [], 0
    for _ in range(fields[4]):
        if offset + MACH_O_COMMAND.size > len(rest):
            raise PackagingError(f"{path.name} has a cut off list of load commands")
        kind, size = MACH_O_COMMAND.unpack_from(rest, offset)
        if size < MACH_O_COMMAND.size:
            raise PackagingError(f"{path.name} has a load command of {size} bytes")
        commands.append((kind, rest[offset:offset + size]))
        offset += size
    return commands


def mach_o_library(path: Path, command: bytes) -> str:
    name_offset = int.from_bytes(command[MACH_O_COMMAND.size:][:4], "little")
    name = command[name_offset:].split(b"\0")[0] if name_offset else b""
    if not name:
        raise PackagingError(f"{path.name} has a load command for a library without its name")
    return name.decode(errors="replace")


def check_mac_binary(path: Path, platform: str) -> None:
    commands = mach_o_commands(path, platform)
    libraries = [mach_o_library(path, command) for kind, command in commands if kind in LIBRARY_COMMANDS.values()]
    foreign = [library for library in libraries if not library.startswith(MAC_SYSTEM_FOLDERS)]
    if foreign:
        raise PackagingError(f"{path.name} loads {', '.join(foreign)}, which other Macs do not have; build it with "
                             "tools/build-runtime-macos.sh, which puts everything in the binary")
    if platform == MAC_METAL and not any(kind == SIGNATURE_COMMAND for kind, _ in commands):
        raise PackagingError(f"{path.name} is not signed, and Apple Silicon starts no unsigned program; codesign -s - {path.name} "
                             "signs it for this use")


def mac_files(server: Path, worker: Path, platform: str) -> list[tuple[Path, str, int]]:
    for binary in (server, worker):
        check_mac_binary(binary, platform)
    return [(server, SERVER_BINARY, EXECUTABLE_MODE), (worker, WORKER_BINARY, EXECUTABLE_MODE)]


def add_file(bundle: zipfile.ZipFile, source: Path, name: str, mode: int) -> None:
    entry = zipfile.ZipInfo(name, date_time=FIXED_TIME)
    entry.external_attr = (0o100000 | mode) << 16
    entry.compress_type = zipfile.ZIP_DEFLATED
    with open(source, "rb") as handle, bundle.open(entry, "w") as output:
        shutil.copyfileobj(handle, output, CHUNK_BYTES)


def extra_licence_entries(paths) -> list[tuple[Path, str, int]]:
    entries = []
    for path in paths:
        if not path.name.startswith(EXTRA_LICENCE_PREFIX) or path.name == EXTRA_LICENCE_PREFIX:
            raise PackagingError(f"{path.name}: an extra licence file's name must start with {EXTRA_LICENCE_PREFIX} and "
                                 "say what it covers")
        if not path.is_file():
            raise PackagingError(f"the extra licence file {path} is not there")
        entries.append((path, path.name, PLAIN_MODE))
    return entries


def check_unique_names(entries: list[tuple[Path, str, int]]) -> None:
    seen = set()
    for _, name, _ in entries:
        if name in seen:
            raise PackagingError(f"two licence files would both ship as {name}; give each one its own name")
        seen.add(name)


def check_licence(licence: Path, notices: Path) -> None:
    licence_text = licence.read_text(errors="replace")
    if REQUIRED_COPYRIGHT not in licence_text or REQUIRED_COPYRIGHT not in notices.read_text():
        raise PackagingError(f"the runtime licence and the notices file must both carry {REQUIRED_COPYRIGHT!r}")


def chosen_notices(info: ReleaseInfo, given: Path | None, extras: list[tuple[Path, str, int]]) -> Path:
    if given is None and not info.default:
        raise PackagingError(f"{info.release} is not the default release, so it needs --notices: a notices file that "
                             "describes its build")
    notices = given or NOTICES
    if not notices.is_file():
        raise PackagingError(f"the notices file {notices} is not there")
    text = notices.read_text(errors="replace")
    if not info.default and info.release not in text:
        raise PackagingError(f"the notices file must name the release it describes, {info.release}")
    unnamed = [name for _, name, _ in extras if name not in text]
    if unnamed:
        raise PackagingError(f"the notices file must say what {', '.join(unnamed)} covers")
    return notices


def write_bundle(target: Path, files: list[tuple[Path, str, int]], licence: Path,
                 more_licences: list[tuple[Path, str, int]] = (), notices: Path = NOTICES) -> None:
    with zipfile.ZipFile(target, "w") as bundle:
        for source, name, mode in [*files, *more_licences]:
            add_file(bundle, source, name, mode)
        add_file(bundle, licence, "LICENSE", PLAIN_MODE)
        add_file(bundle, notices, "THIRD_PARTY_NOTICES", PLAIN_MODE)


def record_checksum(out: Path, asset: str, digest: str) -> None:
    listing = out / CHECKSUMS
    lines = [line for line in (listing.read_text().splitlines() if listing.exists() else []) if not line.endswith(f"  {asset}")]
    listing.write_text("\n".join(sorted([*lines, f"{digest}  {asset}"])) + "\n")


def package(platform: str, source: Path, sha256: str, out: Path, server_name: str = "", worker_name: str = "",
            patchelf: str = "", release: str = "", extra_licences=(), notices_file: Path | None = None) -> Path:
    try:
        info = ReleaseInfo.read(release=release)
    except RuntimeInstallError as error:
        raise PackagingError(str(error)) from error
    extras = extra_licence_entries(extra_licences)
    check_unique_names(extras)
    if platform not in info.platforms and not lacks_mac_runtime(platform, info):
        raise PackagingError(f"unknown platform {platform!r}; one of {', '.join(info.platforms)}")
    notices = chosen_notices(info, notices_file, extras)
    found = sha256_of(source)
    if found != sha256.lower():
        raise PackagingError(f"{source.name} has SHA-256 {found}, expected {sha256.lower()}; nothing was packaged")
    out = out if info.default else out / info.release
    out.mkdir(parents=True, exist_ok=True)
    target = out / asset_name(platform)
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        unpacked = Path(scratch) / "unpacked"
        extract(source, unpacked)
        server = one_binary(unpacked, server_name, is_server_name, "server")
        worker = one_binary(unpacked, worker_name, is_worker_name, "worker")
        staging = Path(scratch) / "staging"
        staging.mkdir()
        if server.name.endswith(WINDOWS_SUFFIX):
            licence = license_file(unpacked) or licence_from_notices(staging)
            check_licence(licence, notices)
            files = windows_files(load_pe_tool(), server, worker, staging)
        elif platform in MAC_PLATFORMS:
            licence = required_license_file(unpacked)
            check_licence(licence, notices)
            files = mac_files(server, worker, platform)
        else:
            licence = required_license_file(unpacked)
            check_licence(licence, notices)
            files = linux_files(patchelf or find_patchelf(), server, worker, staging)
        partial = target.with_name(target.name + ".partial")
        more_licences = [*openmp_licences(unpacked, files), *extras]
        check_unique_names(more_licences)
        write_bundle(partial, files, licence, more_licences, notices)
        partial.replace(target)
    record_checksum(out, target.name, sha256_of(target))
    return target


def find_patchelf() -> str:
    found = shutil.which("patchelf")
    if not found:
        raise PackagingError("patchelf is needed to give the Linux libraries their ArtyEngine names; install it "
                             "(apt install patchelf) or pass --patchelf")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description="Repackage an official runtime build as an ArtyEngine runtime release asset")
    parser.add_argument("--platform", required=True, help="the asset's platform name, such as linux-cuda-12.8-x64")
    parser.add_argument("--source-url", default="", help="the official build archive to download")
    parser.add_argument("--source-file", type=Path, default=None, help="or an archive already downloaded")
    parser.add_argument("--sha256", required=True, help="the official archive's published SHA-256")
    parser.add_argument("--out", type=Path, required=True, help="folder for the asset and SHA256SUMS")
    parser.add_argument("--server-binary", default="", help="the server binary's name in the archive, when it can't be told")
    parser.add_argument("--worker-binary", default="", help="the rpc worker binary's name in the archive, when it can't be told")
    parser.add_argument("--patchelf", default="", help="the patchelf program to use (default: the one on PATH)")
    parser.add_argument("--release", default="", help="the runtime release the asset is for (default: the default release)")
    parser.add_argument("--extra-licence", type=Path, action="append", default=[],
                        help="a licence file (named LICENSE-...) the build's code needs, shipped beside LICENSE; once per file")
    parser.add_argument("--notices", type=Path, default=None,
                        help="the notices file to ship as THIRD_PARTY_NOTICES (needed for a release other than the default one)")
    arguments = parser.parse_args()
    if bool(arguments.source_url) == bool(arguments.source_file):
        parser.error("give exactly one of --source-url and --source-file")
    try:
        source = arguments.source_file
        if arguments.source_url:
            arguments.out.mkdir(parents=True, exist_ok=True)
            source = arguments.out / f".{arguments.platform}.source.partial"
            fetch(arguments.source_url, source)
        target = package(arguments.platform, source, arguments.sha256, arguments.out, arguments.server_binary,
                         arguments.worker_binary, arguments.patchelf, arguments.release, arguments.extra_licence,
                         arguments.notices)
    except (PackagingError, OSError, zipfile.BadZipFile, tarfile.TarError) as error:
        print(f"not packaged: {error}", file=sys.stderr)
        return 1
    finally:
        if arguments.source_url:
            (arguments.out / f".{arguments.platform}.source.partial").unlink(missing_ok=True)
    print(f"{target}  sha256 {sha256_of(target)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
