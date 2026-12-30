import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from arty_engine import VERSION
from test_no_runtime_names import REPOSITORY

SHIPPED = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES", "README.md", "pyproject.toml")
FOLDERS = ("arty_engine", "tools")
ARCHIVE = f"arty-engine-{VERSION}.tar.gz"
TAG = f"v{VERSION}"
WITHOUT_SETTINGS = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "PYTHONDONTWRITEBYTECODE": "1"}
SOMEBODY = ("-c", "user.name=somebody", "-c", "user.email=somebody@example.invalid")


def git(folder: Path, *arguments: str) -> str:
    return subprocess.run(["git", *SOMEBODY, *arguments], cwd=folder, env=WITHOUT_SETTINGS, capture_output=True, text=True,
                          check=True).stdout


def commit(folder: Path) -> None:
    git(folder, "add", "-A")
    git(folder, "commit", "-q", "-m", "a change")


@pytest.fixture
def repository(tmp_path):
    folder = tmp_path / "repository"
    folder.mkdir()
    for name in SHIPPED:
        shutil.copy(REPOSITORY / name, folder / name)
    for name in FOLDERS:
        shutil.copytree(REPOSITORY / name, folder / name, ignore=shutil.ignore_patterns("__pycache__"))
    git(folder, "init", "-q")
    commit(folder)
    return folder


def package(repository: Path, out: Path, settings: dict | None = None):
    return subprocess.run([sys.executable, str(repository / "tools" / "package_engine.py"), "--out", str(out)],
                          env={**WITHOUT_SETTINGS, **(settings or {})}, capture_output=True, text=True, timeout=60)


def replace_in(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))


def assert_refused(finished, out: Path, reason: str) -> None:
    assert finished.returncode == 1 and reason in finished.stderr
    assert not out.exists()


def test_a_release_holds_the_committed_files_and_runs(repository, tmp_path):
    out = tmp_path / "out"
    (repository / "a note of my own").write_text("not committed")
    finished = package(repository, out)
    assert finished.returncode == 0, finished.stderr
    assert sorted(path.name for path in out.iterdir()) == ["SHA256SUMS", ARCHIVE]
    digest = hashlib.sha256((out / ARCHIVE).read_bytes()).hexdigest()
    assert (out / "SHA256SUMS").read_text() == f"{digest}  {ARCHIVE}\n" and digest in finished.stdout
    with tarfile.open(out / ARCHIVE) as bundle:
        bundle.extractall(tmp_path / "unpacked", filter="data")
    top = tmp_path / "unpacked" / f"arty-engine-{VERSION}"
    unpacked = {str(path.relative_to(top)) for path in top.rglob("*") if path.is_file()}
    assert unpacked == set(git(repository, "ls-files").splitlines()) and set(SHIPPED) <= unpacked
    assert (top / "LICENSE").read_bytes() == (REPOSITORY / "LICENSE").read_bytes()
    assert os.access(top / "tools" / "amd-check.sh", os.X_OK)
    asked = subprocess.run([sys.executable, "-m", "arty_engine", "--help"], cwd=top, env=WITHOUT_SETTINGS, capture_output=True, timeout=60)
    assert asked.returncode == 0


def test_the_same_commit_gives_the_same_bytes_and_no_tag(repository, tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    git(repository, "config", "tar.umask", "0077")
    assert package(repository, first).returncode == 0
    git(repository, "config", "--unset", "tar.umask")
    assert package(repository, second).returncode == 0 and package(repository, second).returncode == 0
    assert (first / ARCHIVE).read_bytes() == (second / ARCHIVE).read_bytes()
    assert (first / "SHA256SUMS").read_text() == (second / "SHA256SUMS").read_text()
    assert git(repository, "tag") == ""


def of_the_repository(repository: Path, home: Path) -> dict:
    git(repository, "config", "core.autocrlf", "true")
    git(repository, "config", "core.eol", "crlf")
    return {}


def of_the_attributes_of_the_repository(repository: Path, home: Path) -> dict:
    (repository / ".git" / "info" / "attributes").write_text("NOTICE export-ignore\n*.sh text eol=crlf\n")
    return {}


def of_the_user(repository: Path, home: Path) -> dict:
    (home / ".gitconfig").write_text("[core]\n\tautocrlf = true\n\teol = crlf\n\tattributesFile = ~/mine\n[tar]\n\tumask = 0077\n")
    (home / "mine").write_text("NOTICE export-ignore\n*.sh text eol=crlf\n")
    return {"HOME": str(home), "GIT_CONFIG_GLOBAL": str(home / ".gitconfig")}


def of_the_default_attributes_of_the_user(repository: Path, home: Path) -> dict:
    (home / "git").mkdir()
    (home / "git" / "attributes").write_text("NOTICE export-ignore\n*.sh text eol=crlf\n")
    return {"XDG_CONFIG_HOME": str(home)}


def of_the_attributes_of_the_machine(repository: Path, home: Path) -> dict:
    (home / "attributes").write_text("NOTICE export-ignore\n*.sh text eol=crlf\n")
    stand_in = home / "git"
    stand_in.write_text(f'#!/bin/sh\n[ "$GIT_ATTR_NOSYSTEM" = 1 ] || set -- -c "core.attributesFile={home}/attributes" "$@"\n'
                        f'exec {shutil.which("git")} "$@"\n')
    stand_in.chmod(0o755)
    return {"PATH": f"{home}{os.pathsep}{os.environ['PATH']}"}


def of_the_environment(repository: Path, home: Path) -> dict:
    return {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "core.autocrlf", "GIT_CONFIG_VALUE_0": "true"}


def of_a_replaced_file(repository: Path, home: Path) -> dict:
    git(repository, "replace", *git(repository, "rev-parse", "HEAD:NOTICE", "HEAD:LICENSE").split())
    return {}


@pytest.mark.parametrize("settings", [of_the_repository, of_the_attributes_of_the_repository, of_the_user,
                                      of_the_default_attributes_of_the_user, of_the_attributes_of_the_machine,
                                      of_the_environment, of_a_replaced_file])
def test_the_git_settings_of_the_user_change_no_byte(repository, tmp_path, settings):
    plain, set_up, home = tmp_path / "plain", tmp_path / "set up", tmp_path / "home"
    home.mkdir()
    assert package(repository, plain).returncode == 0
    finished = package(repository, set_up, settings(repository, home))
    assert finished.returncode == 0, finished.stderr
    assert (set_up / ARCHIVE).read_bytes() == (plain / ARCHIVE).read_bytes()


def test_a_change_that_is_not_committed_is_refused(repository, tmp_path):
    (repository / "NOTICE").write_text("changed")
    assert_refused(package(repository, tmp_path / "out"), tmp_path / "out", "NOTICE")


@pytest.mark.parametrize("name, said", [("pyproject.toml", f'version = "{VERSION}"'), ("README.md", f"**Version.** {VERSION},")])
def test_a_version_told_in_two_ways_is_refused(repository, tmp_path, name, said):
    replace_in(repository / name, said, said.replace(VERSION, "9.9.9"))
    commit(repository)
    assert_refused(package(repository, tmp_path / "out"), tmp_path / "out", f"{name} says 9.9.9")


def test_a_missing_version_is_refused(repository, tmp_path):
    replace_in(repository / "README.md", "**Version.**", "**Edition.**")
    commit(repository)
    assert_refused(package(repository, tmp_path / "out"), tmp_path / "out", "README.md says no version")


def test_a_tag_on_another_commit_is_refused(repository, tmp_path):
    git(repository, "tag", "-a", TAG, "-m", "a release")
    assert package(repository, tmp_path / "tagged").returncode == 0
    (repository / "later").write_text("later")
    commit(repository)
    assert_refused(package(repository, tmp_path / "out"), tmp_path / "out", TAG)


def test_a_copy_without_its_own_repository_is_refused(repository, tmp_path):
    inner = repository / "inner"
    shutil.copytree(repository, inner, ignore=shutil.ignore_patterns(".git", "inner"))
    assert_refused(package(inner, tmp_path / "out"), tmp_path / "out", "not a git repository of its own")
    shutil.rmtree(repository / ".git")
    assert_refused(package(repository, tmp_path / "out"), tmp_path / "out", "git")


def test_the_package_the_readme_and_the_engine_tell_one_version():
    assert f'\nversion = "{VERSION}"\n' in (REPOSITORY / "pyproject.toml").read_text()
    assert f"**Version.** {VERSION}, as `GET /api/version` reports it." in (REPOSITORY / "README.md").read_text()
    assert ARCHIVE in (REPOSITORY / "docs" / "install.md").read_text()
