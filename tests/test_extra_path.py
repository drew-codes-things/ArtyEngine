import os
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from arty_engine import extrapath
from extra_helpers import list_accounts

ME = "S-1-5-21-1-2-3-1001"
ONLY_MINE = f"O:{ME}G:SYD:PAI(A;;FA;;;SY)(A;;FA;;;BA)(A;ID;FA;;;{ME})"


@pytest.fixture(autouse=True)
def new_files_are_closed_to_others():
    before = os.umask(0o022)
    yield
    os.umask(before)


@pytest.mark.parametrize("ownership, message", [
    ((True, False), ""), ((False, False), "does not belong to the user"), ((True, True), "others can write to"),
])
def test_a_program_of_someone_else_or_open_to_others_is_refused(tmp_path, monkeypatch, ownership, message):
    (tmp_path / "program").write_text("")
    monkeypatch.setattr(extrapath, "ownership", lambda path: ownership if path.name == "program" else (False, False))
    problem = extrapath.program_problem(tmp_path / "program")
    assert message in problem and bool(problem) == bool(message)


def test_a_folder_others_can_write_to_is_refused_too(tmp_path, monkeypatch):
    (tmp_path / "program").write_text("")
    monkeypatch.setattr(extrapath, "ownership", lambda path: (True, path.name != "program"))
    assert "others can write to its folder" in extrapath.program_problem(tmp_path / "program")


ON_LINUX = pytest.mark.skipif(os.name == "nt", reason="uses the permission bits of Linux and macOS")
WINDOWS_DRIVE = f"O:{extrapath.TRUSTED_INSTALLER}G:SYD:PAI(A;;LC;;;AU)(A;OICIIO;SDGXGWGR;;;AU)(A;OICI;FA;;;SY)(A;OICI;0x1200a9;;;BU)"


SHARED = "; it is shared, so move the program to a folder of your own"


def program_in(folder: Path, name: str = "program", text: str = "") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(text)
    (folder / name).chmod(0o755)
    return folder / name


@ON_LINUX
@pytest.mark.parametrize("opened", ["one", "one/two", "one/two/three"])
@pytest.mark.parametrize("mode", [0o777, 0o775])
def test_every_folder_up_to_the_root_is_checked(tmp_path, monkeypatch, opened, mode):
    list_accounts(monkeypatch, tmp_path, members=["someone"])
    path = program_in(tmp_path / "one" / "two" / "three")
    assert extrapath.program_problem(path) == ""
    (tmp_path / opened).chmod(mode)
    assert str(tmp_path / opened) in extrapath.program_problem(path)


@ON_LINUX
def test_a_folder_where_others_may_only_add_is_fine_above_the_program_but_not_beside_it(tmp_path):
    path = program_in(tmp_path / "one" / "two")
    (tmp_path / "one").chmod(0o1777)
    assert extrapath.program_problem(path) == ""
    (tmp_path / "one" / "two").chmod(0o1777)
    problem = extrapath.program_problem(path)
    assert "others can write to its folder" in problem and problem.endswith(SHARED) and "chmod" not in problem


@ON_LINUX
@pytest.mark.parametrize("opened", ["target", "target/folder", "between", "links"])
def test_every_folder_a_link_leads_through_is_checked(tmp_path, opened):
    real = program_in(tmp_path / "target" / "folder", "real")
    for folder in ("between", "links"):
        (tmp_path / folder).mkdir()
    (tmp_path / "between" / "second").symlink_to(real)
    (tmp_path / "links" / "first").symlink_to(Path("..") / "between" / "second")
    assert extrapath.program_problem(tmp_path / "links" / "first") == ""
    (tmp_path / opened).chmod(0o777)
    assert str(tmp_path / opened) in extrapath.program_problem(tmp_path / "links" / "first")


@ON_LINUX
@pytest.mark.parametrize("opened", ["one's own", "one's own/two", "one's own/two/program"])
def test_a_refusal_names_the_folder_and_the_command_that_puts_it_right(tmp_path, opened):
    path = program_in(tmp_path / "one's own" / "two")
    (tmp_path / opened).chmod(0o777)
    problem = extrapath.program_problem(path)
    assert str(tmp_path / opened) in problem.partition(";")[0]
    subprocess.run(problem.partition("to put it right: ")[2], shell=True, check=True)
    assert extrapath.program_problem(path) == ""


def give_to_someone_else(monkeypatch, path: Path, owner: int | None = None) -> None:
    owner = os.getuid() + 1 if owner is None else owner

    def changed(read):
        def status_of(asked, **options):
            found = read(asked, **options)
            return os.stat_result((*found[:4], owner, *found[5:])) if asked == path else found
        return status_of
    monkeypatch.setattr(Path, "stat", changed(Path.stat))
    monkeypatch.setattr(Path, "lstat", changed(Path.lstat))


@ON_LINUX
@pytest.mark.parametrize("given", ["one", "one/two", "one/two/program"])
def test_a_folder_or_program_of_someone_else_is_refused(tmp_path, monkeypatch, given):
    path = program_in(tmp_path / "one" / "two")
    assert extrapath.program_problem(path, must_be_own=False) == ""
    give_to_someone_else(monkeypatch, tmp_path / given)
    problem = extrapath.program_problem(path, must_be_own=False)
    assert str(tmp_path / given) in problem and problem.endswith("; it belongs to someone else, so move the program to a folder of your own")


@ON_LINUX
@pytest.mark.parametrize("owner, otherwise", [(1000, ""), (1001, "so move the program to a folder of your own"), (extrapath.ROOT_USER, SHARED)])
def test_a_command_is_only_shown_for_a_folder_of_one_s_own(tmp_path, monkeypatch, owner, otherwise):
    tmp_path.chmod(0o777)
    monkeypatch.setattr(extrapath.os, "getuid", lambda: 1000)
    give_to_someone_else(monkeypatch, tmp_path, owner)
    advice = extrapath.remedy(tmp_path)
    assert advice == f"; to put it right: chmod go-w {tmp_path}" if not otherwise else advice.endswith(otherwise)
    assert "sudo" not in advice and "chown" not in advice


@ON_LINUX
def test_a_link_of_someone_else_is_refused(tmp_path, monkeypatch):
    (tmp_path / "link").symlink_to(program_in(tmp_path, "real"))
    assert extrapath.program_problem(tmp_path / "link") == ""
    give_to_someone_else(monkeypatch, tmp_path / "link")
    assert f"the link {tmp_path / 'link'} on the way to it belongs to someone else" in extrapath.program_problem(tmp_path / "link")


def test_a_relative_path_is_refused(tmp_path, monkeypatch):
    program_in(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert extrapath.program_problem(Path("program")) == "program is not an absolute path"


@ON_LINUX
def test_a_way_may_go_through_only_so_many_links(tmp_path):
    before = program_in(tmp_path)
    for number in range(extrapath.MOST_LINKS + 1):
        (tmp_path / str(number)).symlink_to(before)
        before = tmp_path / str(number)
    assert extrapath.followed(tmp_path / str(extrapath.MOST_LINKS - 1))[0] == tmp_path / "program"
    with pytest.raises(OSError, match="too many links"):
        extrapath.followed(before)


@ON_LINUX
def test_a_link_to_a_folder_leads_to_the_folders_above_its_target(tmp_path):
    program_in(tmp_path / "open" / "hidden" / "bin")
    (tmp_path / "bin").symlink_to(tmp_path / "open" / "hidden" / "bin")
    (tmp_path / "open").chmod(0o777)
    assert str(tmp_path / "open") in extrapath.program_problem(tmp_path / "bin" / "program")


@ON_LINUX
def test_the_file_a_link_leads_to_is_checked_and_a_link_of_someone_else_is_refused(tmp_path, monkeypatch):
    real = program_in(tmp_path, "real")
    (tmp_path / "link").symlink_to(real)
    monkeypatch.setattr(extrapath, "is_link_of_others", lambda link: link.name == "link")
    assert "belongs to someone else" in extrapath.program_problem(tmp_path / "link")
    real.chmod(0o777)
    assert "others can write to" in extrapath.program_problem(tmp_path / "link")


@ON_LINUX
def test_links_in_a_circle_are_refused(tmp_path, monkeypatch):
    (tmp_path / "one").symlink_to(tmp_path / "two")
    (tmp_path / "two").symlink_to(tmp_path / "one")
    assert extrapath.program_problem(tmp_path / "one")
    targets = iter([os.readlink(tmp_path / "one"), os.readlink(tmp_path / "two")] * extrapath.MOST_LINKS)
    monkeypatch.setattr(extrapath.os, "readlink", lambda link: next(targets))
    with pytest.raises(OSError, match="too many links"):
        extrapath.followed(tmp_path / "one")


@ON_LINUX
@pytest.mark.parametrize("through_env", [False, True], ids=["named", "found by env"])
def test_the_interpreter_of_a_script_is_checked(tmp_path, monkeypatch, through_env):
    interpreter = program_in(tmp_path / "python", "own-python")
    monkeypatch.setenv("PATH", str(interpreter.parent))
    path = program_in(tmp_path / "bin", text="#!/usr/bin/env -S own-python -I\n" if through_env else f"#!{interpreter}\n")
    assert extrapath.program_problem(path) == ""
    interpreter.chmod(0o777)
    assert extrapath.program_problem(path) == f"others can write to {interpreter}; to put it right: chmod go-w {interpreter}"


@ON_LINUX
@pytest.mark.parametrize("opened", ["base/python", "base", "venv/pyvenv.cfg"])
def test_the_python_an_environment_was_made_from_is_checked(tmp_path, opened):
    base, path = program_in(tmp_path / "base", "python"), program_in(tmp_path / "venv" / "bin", "python")
    (tmp_path / "venv" / "pyvenv.cfg").write_text(f"home = {base.parent}\nversion = 3.13\n")
    assert extrapath.program_problem(path) == ""
    (tmp_path / opened).chmod(0o777)
    assert str(tmp_path / opened) in extrapath.program_problem(path)


@pytest.mark.parametrize("access, found", [
    ("", False), ("(A;;0x100006;;;AU)", False), ("(A;;DCLCRPWP;;;AU)", False), ("(A;;0x1301bf;;;AU)", True), ("(A;;DT;;;AU)", True),
    ("(A;;FA;;;WD)", True), ("(A;;0x40;;;AU)", True), ("(A;;SD;;;AU)", True), ("(A;;WD;;;AU)", True),
])
def test_above_a_windows_program_others_may_add_but_not_replace(access, found):
    assert extrapath.windows_access(WINDOWS_DRIVE + access, ME, extrapath.can_replace)[1] is found


@pytest.mark.parametrize("sddl, found", [
    (ONLY_MINE, (True, False)),
    (ONLY_MINE + "(A;;0x1200a9;;;BU)(A;;FRFX;;;WD)", (True, False)),
    (ONLY_MINE + "(A;ID;0x1301bf;;;AU)", (True, True)),
    (ONLY_MINE + "(A;;FW;;;WD)", (True, True)),
    (ONLY_MINE + "(A;OICIIO;FA;;;WD)", (True, False)),
    (ONLY_MINE + "(D;;FW;;;WD)", (True, False)),
    (ONLY_MINE + '(XA;;FA;;;WD;(@User.x == "1"))', (True, True)),
    (f"O:{ME}G:SYD:NO_ACCESS_CONTROL", (True, True)),
    (ONLY_MINE.replace(f"O:{ME}", "O:BA"), (False, False)),
    (ONLY_MINE.replace(f"O:{ME}", "O:S-1-5-21-1-2-3-1002"), (False, True)),
    ("", (False, True)),
])
def test_who_may_write_is_read_from_a_windows_access_list(sddl, found):
    assert extrapath.windows_access(sddl, ME) == found


@pytest.mark.skipif(os.name != "nt", reason="reads the access list of a Windows file")
def test_a_real_windows_file_is_read(tmp_path):
    path = tmp_path / "program"
    path.write_text("")
    user = extrapath.windows_user()
    subprocess.run(["icacls", str(path), "/inheritance:r", "/grant", f"*{user}:F"], check=True, capture_output=True)
    assert extrapath.windows_access(extrapath.windows_sddl(path), user)[1] is False
    subprocess.run(["icacls", str(path), "/grant", "*S-1-1-0:M"], check=True, capture_output=True)
    assert extrapath.windows_access(extrapath.windows_sddl(path), user)[1] is True


@pytest.mark.skipif(os.name == "nt", reason="uses the permission bits of Linux and macOS")
@pytest.mark.parametrize("mode, others_can_write", [(0o755, False), (0o775, True), (0o757, True)])
def test_the_permission_bits_decide_elsewhere(tmp_path, monkeypatch, mode, others_can_write):
    list_accounts(monkeypatch, tmp_path, members=["someone"])
    path = tmp_path / "program"
    path.write_text("")
    path.chmod(mode)
    assert extrapath.ownership(path) == (True, others_can_write)


NOBODY = 0xFFFFFFFF
LETS_USER_65534_WRITE = struct.pack("<I", 2) + b"".join(struct.pack("<HHI", *entry) for entry in (
    (0x01, 7, NOBODY), (0x02, 7, 65534), (0x04, 5, NOBODY), (0x10, 7, NOBODY), (0x20, 5, NOBODY)))


@pytest.mark.parametrize("accounts, found", [
    ({}, True), ({"members": ["me"]}, True), ({"group_name": "staff", "group_id": 1000}, True), ({"group_name": "staff"}, False),
    ({"members": ["someone"]}, False), ({"others": ["someone"]}, False), ({"sources": "passwd: files\n"}, False),
    ({"sources": "passwd: files sss\ngroup: files\n"}, False), ({"sources": "passwd: files\ngroup: files ldap\n"}, False),
    ({"sources": "passwd: files\ngroup: files\ninitgroups: files sss\n"}, False),
    ({"sources": "passwd: files\ngroup: files\ninitgroups: files systemd\n"}, True),
    ({"sources": "passwd: files\ngroup: files [SUCCESS=merge] systemd\n"}, True),
    ({"sources": "passwd: files\ngroup: files [SUCCESS=merge] sss\n"}, False),
    ({"sources": "passwd: files\ngroup: files [NOTFOUND=return] systemd\n"}, False),
    ({"sources": "passwd: files\ngroup: [SUCCESS=merge]\n"}, False),
    ({"sources": "passwd: files # sss\ngroup: files # ldap\n"}, True), ({"sources": "passwd: files\ngroup:\n"}, False),
])
def test_a_private_group_has_the_owner_s_name_or_id_and_surely_nobody_else(tmp_path, monkeypatch, accounts, found):
    accounts = {"user_id": 1000, "group_id": 5000, **accounts}
    list_accounts(monkeypatch, tmp_path, **accounts)
    assert extrapath.is_private_group(accounts["group_id"], 1000) is found
    assert not extrapath.is_private_group(accounts["group_id"], 1001) and not extrapath.is_private_group(7000, 1000)
    (tmp_path / "sources").unlink()
    assert not extrapath.is_private_group(accounts["group_id"], 1000)


def test_an_owner_or_a_group_that_is_not_listed_has_no_private_group(tmp_path, monkeypatch):
    list_accounts(monkeypatch, tmp_path, user_id=1000, group_id=5000)
    assert not extrapath.is_private_group(1000, 1000)
    monkeypatch.setattr(extrapath.grp, "getgrall", lambda: [SimpleNamespace(gr_name="gone", gr_gid=1001, gr_mem=[])])
    assert not extrapath.is_private_group(1001, 1001)


@pytest.mark.parametrize("found, has_none", [
    ([], True), (["user.note"], True), (["system.posix_acl_access"], False), (["system.nfs4_acl"], False), (OSError("not readable"), False),
])
def test_an_access_list_that_is_set_or_cannot_be_read_counts(tmp_path, monkeypatch, found, has_none):
    def listed(path):
        if isinstance(found, OSError):
            raise found
        return found
    monkeypatch.setattr(extrapath.os, "listxattr", listed, raising=False)
    assert extrapath.has_no_access_list(tmp_path) is has_none


@pytest.mark.skipif(sys.platform != "linux", reason="sets an access list of Linux")
@pytest.mark.parametrize("opened", ["one", "one/two", "one/two/program"])
def test_the_owner_s_private_group_may_write_but_not_everyone_or_a_user_on_an_access_list(tmp_path, monkeypatch, opened):
    list_accounts(monkeypatch, tmp_path)
    path = program_in(tmp_path / "one" / "two")
    (tmp_path / opened).chmod(0o775)
    assert extrapath.program_problem(path) == ""
    (tmp_path / opened).chmod(0o777)
    assert str(tmp_path / opened) in extrapath.program_problem(path)
    (tmp_path / opened).chmod(0o755)
    os.setxattr(tmp_path / opened, "system.posix_acl_access", LETS_USER_65534_WRITE)
    assert str(tmp_path / opened) in extrapath.program_problem(path)


@ON_LINUX
@pytest.mark.parametrize("tests", ["test_extra_path.py::test_every_folder_up_to_the_root_is_checked",
                                   "test_extra_path.py::test_the_owner_s_private_group_may_write_but_not_everyone_or_a_user_on_an_access_list",
                                   "test_extra_starts.py::test_the_script_of_an_installed_runtime_is_checked"])
def test_the_tests_pass_in_a_temporary_folder_that_others_may_write_to(tmp_path, tests):
    shared = tmp_path / "shared"
    shared.mkdir()
    os.chown(shared, -1, max(os.getgroups(), default=os.getgid()))
    shared.chmod(0o2777)
    finished = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(Path(__file__).with_name(tests))],
                              env={**os.environ, "TMPDIR": str(shared)}, umask=0, capture_output=True, text=True, timeout=120)
    assert finished.returncode == 0, finished.stdout
