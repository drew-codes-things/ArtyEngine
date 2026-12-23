import ctypes
import os
import re
import stat
from pathlib import Path

ROOT_USER = 0
WRITABLE_BY_OTHERS = stat.S_IWGRP | stat.S_IWOTH
FILE_OBJECT, OWNER_AND_ACCESS, SDDL_REVISION = 1, 0x1 | 0x4, 1
TOKEN_QUERY, TOKEN_USER = 0x8, 1
TOKEN_USER_BYTES = 256
WRITE_RIGHTS = 0x500D0156
READ_ONLY_CODES = {"FR", "FX", "GR", "GX", "RC"}
TRUSTED_INSTALLER = "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464"
WINDOWS_ITSELF = {"SY", "BA", TRUSTED_INSTALLER}
OWNER_RIGHTS = "OW"
SDDL_OWNER = re.compile(r"O:(.+?)(?=[GDS]:|$)")
SDDL_ACCESS = re.compile(r"D:([A-Z_]*)((?:\([^()]*\))*)")
ALLOWS, INHERITED_ONLY = "A", "IO"
ACCESS_FIELDS = 6


def can_write(rights: str) -> bool:
    if rights.lower().startswith("0x"):
        return bool(int(rights, 16) & WRITE_RIGHTS)
    return not {rights[start:start + 2] for start in range(0, len(rights), 2)} <= READ_ONLY_CODES


def allows_others(entry: str, trusted: set[str]) -> bool:
    fields = entry.split(";")
    if len(fields) != ACCESS_FIELDS:
        return True
    kind, flags, rights, _, _, who = fields
    if INHERITED_ONLY in re.findall("..", flags) or kind.startswith("D"):
        return False
    return kind != ALLOWS or (who not in trusted and can_write(rights))


def windows_access(sddl: str, user: str) -> tuple[bool, bool]:
    owner, access = SDDL_OWNER.match(sddl), SDDL_ACCESS.search(sddl)
    if not owner or not access:
        return False, True
    trusted = {user, OWNER_RIGHTS, *WINDOWS_ITSELF}
    has_no_list = "NO_ACCESS_CONTROL" in access[1]
    is_complete = access.end() == len(sddl) or sddl.startswith("S:", access.end())
    others = has_no_list or not is_complete or any(allows_others(entry, trusted) for entry in access[2].strip("()").split(")(") if entry)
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


def folder_problem(folder: Path) -> str:
    return f"others can write to its folder {folder}" if ownership(folder)[1] else ""


def program_problem(path: Path) -> str:
    try:
        real = path.resolve()
        if not real.is_file():
            return f"{path} is not a file"
        is_own, others_can_write = ownership(real)
        if not is_own:
            return f"{path} does not belong to the user the engine runs as"
        return f"others can write to {path}" if others_can_write else folder_problem(path.parent) or folder_problem(real.parent)
    except OSError as error:
        return f"{path} could not be checked: {error}"
