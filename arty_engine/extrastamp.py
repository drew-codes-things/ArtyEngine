import hashlib
import os
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

from .extrapath import base_python_of, interpreter_of

CODE_ENDING = re.compile(r"(?:^pyvenv\.cfg|\.(?:so(?:\.\d+)*|dll|dylib|pyd|pyc?|pth|zip|exe|"
                         r"cubin|ptx|hsaco|co|kdb|metallib|spv))$", re.IGNORECASE)
REWRITTEN_FOLDER = "__pycache__"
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


def code_under(folder: Path) -> Iterator[Path]:
    for place, folders, names in os.walk(folder, onerror=fail):
        folders[:] = [name for name in folders if name != REWRITTEN_FOLDER]
        yield from code_in(Path(place, name) for name in names)


def code_around(program: Path) -> Iterator[Path]:
    for place in dict.fromkeys((program, program.resolve())):
        yield from code_beside(place)


def code_beside(program: Path) -> Iterator[Path]:
    folder = program.parent
    root = folder.parent if folder.name == PROGRAM_FOLDER else folder
    if root in SYSTEM_FOLDERS:
        return
    yield from code_in(folder.iterdir())
    for library_folder in filter(Path.is_dir, (root / name for name in LIBRARY_FOLDERS)):
        yield from code_under(library_folder)


def stamp_of_files(files: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(set(files)):
        found = path.stat()
        digest.update(f"{path}\0{found.st_size}\0{found.st_mtime_ns}\n".encode(errors="surrogatepass"))
    return digest.hexdigest()
