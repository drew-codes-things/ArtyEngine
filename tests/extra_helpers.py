import hashlib
import io
import json
import os
import tarfile
import zipfile
from types import SimpleNamespace

import pytest

from arty_engine import extrapath
from arty_engine.extracatalogue import read_entry
from arty_engine.extrafacts import CardFacts, MachineFacts
from arty_engine.runner import RunnerPool

PROJECT = "https://example.org/some/engine"
SERVER = "bin/extra-server"
EVERYWHERE = {"linux": SERVER, "windows": SERVER, "macos": SERVER}
LAUNCH = {"binaries": EVERYWHERE,
          "arguments": ["serve", "--model", "{model}", "--port", "{port}", "--api-key-file", "{key_file}"]}
READ = {"source": f"{PROJECT}/README.md", "read_on": "2026-12-23"}
NEW_CARD = CardFacts("New Card", "NVIDIA", 16303, "12.0")
OLDER_CARD = CardFacts("Older Card", "NVIDIA", 12282, "8.6")


@pytest.fixture(autouse=True)
def every_pick_counts_as_measured(monkeypatch):
    monkeypatch.setattr(RunnerPool, "_is_measured_for", lambda pool, plan: True)


def machine(**changes) -> MachineFacts:
    facts = {"system": "linux", "architecture": "x86_64", "instructions": {"avx2": True}, "cards": (NEW_CARD,), "driver": "590.10",
             "memory_mb": 31900, "disk_free_mb": 200_000, "c_library": "2.41", "read_at": 1.0}
    return MachineFacts(**{**facts, **changes})


def needs(kind: str, **values) -> dict:
    return {"kind": kind, **values, **READ}


def zipped(files: dict) -> bytes:
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as bundle:
        for name, content in files.items():
            bundle.writestr(name, content)
    return data.getvalue()


def tarred(files: dict, mode: int = 0o644) -> bytes:
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as bundle:
        for name, content in files.items():
            member = tarfile.TarInfo(name)
            member.size, member.mode = len(content), mode
            bundle.addfile(member, io.BytesIO(content))
    return data.getvalue()


def package_of(data: bytes, ending: str = ".zip", **changes) -> dict:
    return {"platform": "linux-x86_64", "url": f"{PROJECT}/releases/download/v1.0/extra{ending}", "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), **changes}


def entry_of(number: int = 1, requirements=(), packages=(), launch=None, **changes):
    values = {"id": f"extra-{number}", "display_name": f"Example {number}", "licence": "MIT", "licence_notice": "an example",
              "official_project": PROJECT, "version": "1.0", "summary": "an example", "requirements": list(requirements),
              "packages": list(packages), "launch": launch, **changes}
    return read_entry(json.loads(json.dumps(values)))


def list_accounts(monkeypatch, tmp_path, user_id=None, group_id=None, group_name: str = "me", members=(), others=(),
                  sources: str = "passwd: files systemd\ngroup: files\n") -> None:
    user_id, group_id = user_id or os.getuid(), group_id or os.getgid()
    users = [SimpleNamespace(pw_name="me", pw_uid=user_id, pw_gid=group_id),
             *(SimpleNamespace(pw_name=name, pw_uid=user_id + 1, pw_gid=group_id) for name in others)]
    groups = [SimpleNamespace(gr_name=group_name, gr_gid=group_id, gr_mem=list(members))]
    (tmp_path / "sources").write_text(sources)
    monkeypatch.setattr(extrapath, "ACCOUNT_SOURCES", tmp_path / "sources")
    monkeypatch.setattr(extrapath, "pwd", SimpleNamespace(getpwall=lambda: users))
    monkeypatch.setattr(extrapath, "grp", SimpleNamespace(getgrall=lambda: groups))


class Served:
    def __init__(self, data: bytes):
        self.data = data
        self.asked: list[str] = []

    def __call__(self, url: str):
        self.asked.append(url)
        return io.BytesIO(self.data)
