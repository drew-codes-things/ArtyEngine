import os
import subprocess

import pytest

from arty_engine import extrapath

ME = "S-1-5-21-1-2-3-1001"
ONLY_MINE = f"O:{ME}G:SYD:PAI(A;;FA;;;SY)(A;;FA;;;BA)(A;ID;FA;;;{ME})"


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
def test_the_permission_bits_decide_elsewhere(tmp_path, mode, others_can_write):
    path = tmp_path / "program"
    path.write_text("")
    path.chmod(mode)
    assert extrapath.ownership(path) == (True, others_can_write)
