import hashlib
import os
import re
import stat
from collections.abc import Iterable, Iterator
from pathlib import Path

from .extrapath import base_python_of, interpreter_of, is_link, linked_folder_problem

CODE_ENDING = re.compile(r"(?:^pyvenv\.cfg|\.(?:so(?:\.\d+)*|dll|dylib|pyd|pyc?|pth|zip|exe|"
                         r"cubin|ptx|hsaco|co|kdb|metallib|spv))$", re.IGNORECASE)
UNUSED_FOLDER = "__pycache__"
PROGRAM_FOLDER = "bin"
LIBRARY_FOLDERS = ("lib", "lib64", "_internal")
SYSTEM_FOLDERS = {Path("/"), Path("/usr"), Path("/usr/local")}


def programs_behind(started: Iterable[Path]) -> set[Path]:
    left, seen = list(started), set()
    while left:
        program = left.pop()
        if program not in seen:
            seen.add(program)
            left += interpreter_of(program) + base_python_of(program)
    return seen


def fail(error: OSError) -> None:
    raise error


def is_code(path: Path) -> bool:
    return bool(CODE_ENDING.search(path.name)) or (os.name != "nt" and os.access(path, os.X_OK))


def code_in(files: Iterable[Path]) -> Iterator[Path]:
    return (path for path in files if path.is_file() and is_code(path))


def code_under(folder: Path, seen: set[Path] | None = None) -> Iterator[Path]:
    seen = set() if seen is None else seen
    if is_link(folder):
        yield folder
        if problem := linked_folder_problem(folder):
            raise OSError(problem)
    for place, folders, names in os.walk(folder, onerror=fail):
        real = Path(place).resolve()
        if real in seen or real in SYSTEM_FOLDERS:
            folders.clear()
            continue
        seen.add(real)
        yield from code_in(Path(place, name) for name in names)
        folders[:] = sorted(name for name in folders if name != UNUSED_FOLDER)
        for link in filter(is_link, [Path(place, name) for name in folders]):
            yield from code_under(link, seen)


def code_around(program: Path) -> Iterator[Path]:
    for place in dict.fromkeys((program, program.resolve())):
        yield from code_beside(place)


def code_beside(program: Path) -> Iterator[Path]:
    folder = program.parent
    root = folder.parent if folder.name == PROGRAM_FOLDER else folder
    if root in SYSTEM_FOLDERS:
        return
    yield from code_in(folder.iterdir())
    seen: set[Path] = set()
    for library_folder in filter(Path.is_dir, (root / name for name in LIBRARY_FOLDERS)):
        yield from code_under(library_folder, seen)


def state_of(path: Path) -> str:
    found = path.stat()
    if stat.S_ISDIR(found.st_mode):
        return str(path.resolve())
    return f"{found.st_size}\0{found.st_mtime_ns}\0{found.st_ctime_ns}"


def stamp_of_files(files: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(set(files)):
        digest.update(f"{path}\0{state_of(path)}\n".encode(errors="surrogatepass"))
    return digest.hexdigest()
