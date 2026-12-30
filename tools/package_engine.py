import argparse
import gzip
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from arty_engine import VERSION
from package_runtime import REPOSITORY, PackagingError, record_checksum, sha256_of

VERSION_SAID_IN = {"pyproject.toml": re.compile(r'^version = "([^"]+)"$', re.MULTILINE),
                   "README.md": re.compile(r"^\*\*Version\.\*\* ([0-9][0-9A-Za-z.+-]*),", re.MULTILINE)}
NAME = f"arty-engine-{VERSION}"
TAG = f"v{VERSION}"
FIXED_UMASK = "tar.umask=0022"


def git(*arguments: str, environment: dict | None = None) -> bytes:
    finished = subprocess.run(["git", *arguments], cwd=REPOSITORY, env=environment, capture_output=True)
    if finished.returncode != 0:
        raise PackagingError(f"git {' '.join(arguments)} failed: {finished.stderr.decode(errors='replace').strip()}")
    return finished.stdout


def check_repository() -> None:
    if Path(git("rev-parse", "--show-toplevel").decode().strip()).resolve() != REPOSITORY:
        raise PackagingError(f"{REPOSITORY} is not a git repository of its own")


def check_versions() -> None:
    for name, pattern in VERSION_SAID_IN.items():
        said = pattern.search((REPOSITORY / name).read_text())
        if said is None or said.group(1) != VERSION:
            raise PackagingError(f"{name} says {said.group(1) if said else 'no version'}, but the engine is {VERSION}")


def check_all_is_committed() -> None:
    changed = git("status", "--porcelain", "--untracked-files=no").decode().rstrip()
    if changed:
        raise PackagingError(f"these changes are not committed:\n{changed}")


def check_tag(commit: str) -> None:
    if not git("tag", "--list", TAG).strip():
        return
    tagged = git("rev-parse", f"refs/tags/{TAG}^{{commit}}").decode().strip()
    if tagged != commit:
        raise PackagingError(f"the tag {TAG} is on {tagged}, not on the current commit {commit}")


def without_git_settings(folder: str) -> dict:
    kept = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    return {**kept, "HOME": folder, "XDG_CONFIG_HOME": folder, "GIT_CONFIG_NOSYSTEM": "1", "GIT_ATTR_NOSYSTEM": "1", "GIT_DIR": folder}


def archive_of(commit: str) -> bytes:
    objects = REPOSITORY / os.fsdecode(git("rev-parse", "--git-path", "objects")).rstrip("\n")
    with tempfile.TemporaryDirectory() as folder:
        clean = without_git_settings(folder)
        git("init", "--quiet", "--bare", "--template=", environment=clean)
        return git("-c", FIXED_UMASK, "archive", "--format=tar", f"--prefix={NAME}/", commit,
                   environment={**clean, "GIT_OBJECT_DIRECTORY": str(objects)})


def package(out: Path) -> tuple[Path, str]:
    check_repository()
    check_all_is_committed()
    check_versions()
    commit = git("rev-parse", "HEAD").decode().strip()
    check_tag(commit)
    archive = archive_of(commit)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{NAME}.tar.gz"
    partial = target.with_name(target.name + ".partial")
    partial.write_bytes(gzip.compress(archive, mtime=0))
    partial.replace(target)
    record_checksum(out, target.name, sha256_of(target))
    return target, commit


def main() -> int:
    parser = argparse.ArgumentParser(description="Make the release files of the engine's own code from the current commit. "
                                                 "Nothing is tagged or published.")
    parser.add_argument("--out", type=Path, required=True, help="folder for the archive and SHA256SUMS")
    arguments = parser.parse_args()
    try:
        target, commit = package(arguments.out)
    except (PackagingError, OSError) as error:
        print(f"not packaged: {error}", file=sys.stderr)
        return 1
    print(f"{target}  sha256 {sha256_of(target)}")
    print(f"made from {commit}, for the tag {TAG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
