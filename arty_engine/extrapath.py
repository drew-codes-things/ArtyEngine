import ctypes
import os
import re
import shutil
import stat
from pathlib import Path

ROOT_USER = 0
WRITABLE_BY_OTHERS = stat.S_IWGRP | stat.S_IWOTH
FILE_OBJECT, OWNER_AND_ACCESS, SDDL_REVISION = 1, 0x1 | 0x4, 1
TOKEN_QUERY, TOKEN_USER = 0x8, 1
TOKEN_USER_BYTES = 256
WRITE_RIGHTS = 0x500D0156
REPLACE_RIGHTS = 0x500D0040
READ_ONLY_CODES = {"FR", "FX", "GR", "GX", "RC"}
ADD_ONLY_CODES = {"CC", "DC", "LC", "SW", "RP", "WP", "LO", "CR"}
TRUSTED_INSTALLER = "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464"
WINDOWS_ITSELF = {"SY", "BA", TRUSTED_INSTALLER}
OWNER_RIGHTS = "OW"
SDDL_OWNER = re.compile(r"O:(.+?)(?=[GDS]:|$)")
SDDL_ACCESS = re.compile(r"D:([A-Z_]*)((?:\([^()]*\))*)")
ALLOWS, INHERITED_ONLY = "A", "IO"
ACCESS_FIELDS = 6
MOST_LINKS = 40
SCRIPT_MARK = b"#!"
LONGEST_FIRST_LINE = 4096
FINDS_PROGRAMS = "env"
ENVIRONMENT_FILE, BASE_FOLDER = "pyvenv.cfg", "home"


def can_write(rights: str) -> bool:
    if rights.lower().startswith("0x"):
        return bool(int(rights, 16) & WRITE_RIGHTS)
    return not codes_in(rights) <= READ_ONLY_CODES


def can_replace(rights: str) -> bool:
    if rights.lower().startswith("0x"):
        return bool(int(rights, 16) & REPLACE_RIGHTS)
    return not codes_in(rights) <= READ_ONLY_CODES | ADD_ONLY_CODES


def codes_in(rights: str) -> set[str]:
    return {rights[start:start + 2] for start in range(0, len(rights), 2)}


def allows_others(entry: str, trusted: set[str], is_too_much=can_write) -> bool:
    fields = entry.split(";")
    if len(fields) != ACCESS_FIELDS:
        return True
    kind, flags, rights, _, _, who = fields
    if INHERITED_ONLY in re.findall("..", flags) or kind.startswith("D"):
        return False
    return kind != ALLOWS or (who not in trusted and is_too_much(rights))


def windows_access(sddl: str, user: str, is_too_much=can_write) -> tuple[bool, bool]:
    owner, access = SDDL_OWNER.match(sddl), SDDL_ACCESS.search(sddl)
    if not owner or not access:
        return False, True
    trusted = {user, OWNER_RIGHTS, *WINDOWS_ITSELF}
    has_no_list = "NO_ACCESS_CONTROL" in access[1]
    is_complete = access.end() == len(sddl) or sddl.startswith("S:", access.end())
    others = has_no_list or not is_complete or any(allows_others(entry, trusted, is_too_much)
                                                   for entry in access[2].strip("()").split(")(") if entry)
    return owner[1] == user, others or owner[1] not in trusted


def windows_user() -> str:
    advapi, kernel = ctypes.WinDLL("advapi32", use_last_error=True), ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    token, text, needed = ctypes.c_void_p(), ctypes.c_wchar_p(), ctypes.c_uint32()
    found = ctypes.create_string_buffer(TOKEN_USER_BYTES)
    if not advapi.OpenProcessToken(ctypes.c_void_p(kernel.GetCurrentProcess()), TOKEN_QUERY, ctypes.byref(token)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not advapi.GetTokenInformation(token, TOKEN_USER, found, len(found), ctypes.byref(needed)):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.CloseHandle(token)
    if not advapi.ConvertSidToStringSidW(ctypes.c_void_p.from_buffer(found), ctypes.byref(text)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return text.value
    finally:
        kernel.LocalFree(text)


def windows_sddl(path: Path) -> str:
    advapi, kernel = ctypes.WinDLL("advapi32", use_last_error=True), ctypes.WinDLL("kernel32")
    descriptor, text = ctypes.c_void_p(), ctypes.c_wchar_p()
    problem = advapi.GetNamedSecurityInfoW(str(path), FILE_OBJECT, OWNER_AND_ACCESS, None, None, None, None, ctypes.byref(descriptor))
    if problem:
        raise ctypes.WinError(problem)
    try:
        if not advapi.ConvertSecurityDescriptorToStringSecurityDescriptorW(descriptor, SDDL_REVISION, OWNER_AND_ACCESS,
                                                                           ctypes.byref(text), None):
            raise ctypes.WinError(ctypes.get_last_error())
        return text.value
    finally:
        kernel.LocalFree(text)
        kernel.LocalFree(descriptor)


def ownership(path: Path) -> tuple[bool, bool]:
    if os.name == "nt":
        return windows_access(windows_sddl(path), windows_user())
    status, user = path.stat(), os.getuid()
    return status.st_uid == user, status.st_uid not in (ROOT_USER, user) or bool(status.st_mode & WRITABLE_BY_OTHERS)


def others_can_replace_in(folder: Path) -> bool:
    if os.name == "nt":
        return windows_access(windows_sddl(folder), windows_user(), can_replace)[1]
    status = folder.stat()
    is_trusted = status.st_uid in (ROOT_USER, os.getuid())
    return not is_trusted or bool(status.st_mode & WRITABLE_BY_OTHERS and not status.st_mode & stat.S_ISVTX)


def is_link(path: Path) -> bool:
    return path.is_symlink() or bool(getattr(os.path, "isjunction", lambda _: False)(path))


def is_link_of_others(link: Path) -> bool:
    return os.name != "nt" and link.lstat().st_uid not in (ROOT_USER, os.getuid())


def followed(path: Path) -> tuple[Path, list[Path], list[Path]]:
    current, left, folders, links = Path(path.anchor), list(path.parts[1:]), [], []
    while left:
        name = left.pop(0)
        if name == os.pardir:
            current = current.parent
            continue
        folders.append(current)
        step = current / name
        if not is_link(step):
            current = step
            continue
        links.append(step)
        if len(links) > MOST_LINKS:
            raise OSError("it goes through too many links")
        target = Path(os.readlink(step))
        left[:0] = target.parts[1:] if target.is_absolute() else target.parts
        current = Path(target.anchor) if target.is_absolute() else current
    return current, list(dict.fromkeys(folders)), links


def folder_problem(folder: Path) -> str:
    return f"others can write to its folder {folder}" if ownership(folder)[1] else ""


def way_problem(path: Path) -> str:
    real, folders, links = followed(path)
    for folder in dict.fromkeys((path.parent, real.parent)):
        if problem := folder_problem(folder):
            return problem
    for link in links:
        if is_link_of_others(link):
            return f"the link {link} on the way to it belongs to someone else"
    for folder in folders:
        if others_can_replace_in(folder):
            return f"others can replace what is in {folder}, a folder on the way to it"
    return ""


def interpreter_of(path: Path) -> list[Path]:
    with open(path, "rb") as program:
        first = program.readline(LONGEST_FIRST_LINE)
    words = os.fsdecode(first.removeprefix(SCRIPT_MARK)).split() if first.startswith(SCRIPT_MARK) else []
    if not words:
        return []
    named = next((word for word in words[1:] if not word.startswith("-") and "=" not in word), "")
    found = shutil.which(named) if Path(words[0]).name == FINDS_PROGRAMS and named else None
    return [Path(words[0]), *([Path(found).absolute()] if found else [])]


def base_python_of(path: Path) -> list[Path]:
    settings = path.parent.parent / ENVIRONMENT_FILE
    if not settings.is_file():
        return []
    if problem := file_problem(settings):
        raise OSError(problem)
    lines = (line.partition("=") for line in settings.read_text(encoding="utf-8", errors="replace").splitlines())
    homes = [Path(value.strip()) for name, _, value in lines if name.strip().lower() == BASE_FOLDER]
    return [home / path.name for home in homes if (home / path.name).is_file()]


def file_problem(path: Path, must_be_own: bool = False) -> str:
    if not path.is_absolute():
        return f"{path} is not an absolute path"
    real = path.resolve()
    if not real.is_file():
        return f"{path} is not a file"
    is_own, others_can_write = ownership(real)
    if must_be_own and not is_own:
        return f"{path} does not belong to the user the engine runs as"
    return f"others can write to {path}" if others_can_write else way_problem(path)


def program_problem(path: Path, must_be_own: bool = True) -> str:
    left, seen = [path], set()
    try:
        while left:
            program = left.pop()
            if program in seen:
                continue
            if problem := file_problem(program, must_be_own and program == path):
                return problem
            seen.add(program)
            left += interpreter_of(program) + base_python_of(program)
    except OSError as error:
        return f"{path} could not be checked: {error}"
    return ""
