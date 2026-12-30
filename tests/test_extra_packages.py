import hashlib
import io
import stat
import tarfile
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from arty_engine import extrainstall
from arty_engine.extracatalogue import NEEDS_PINNING, read_catalogue
from arty_engine.runtime import open_url
from extra_helpers import SERVER, package_of, tarred, zipped
from test_extras import ARCHIVE, FILES, extras_on, folders_need_no_sync, installable, new_files_are_closed_to_others, refused

__all__ = ["folders_need_no_sync", "new_files_are_closed_to_others"]

PINNED = ["extra-1", "extra-2", "extra-3"]
TAR_KINDS = {"soft link": tarfile.SYMTYPE, "hard link": tarfile.LNKTYPE, "character device": tarfile.CHRTYPE,
             "block device": tarfile.BLKTYPE, "pipe": tarfile.FIFOTYPE}


class DownloadServer:
    def __init__(self, data: bytes):
        asked = self.asked = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                asked.append(self.path)
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.http.serve_forever, args=(0.02,), daemon=True).start()

    def open(self, url: str):
        return open_url(f"http://127.0.0.1:{self.http.server_port}/{url.rpartition('/')[2]}")

    def close(self) -> None:
        self.http.shutdown()
        self.http.server_close()


@pytest.fixture
def download_server():
    servers = []

    def start(data: bytes) -> DownloadServer:
        servers.append(DownloadServer(data))
        return servers[-1]
    yield start
    for server in servers:
        server.close()


def extras_from(tmp_path, server, data: bytes, ending: str = ".zip", **pin):
    return extras_on(tmp_path, installable(packages=[package_of(data, ending, **pin)]), served=server.open)


def tar_with(kind: bytes, name: str = "bin/odd") -> bytes:
    data = io.BytesIO(tarred(FILES))
    files = tarfile.open(fileobj=data, mode="r:gz")
    changed = io.BytesIO()
    with files, tarfile.open(fileobj=changed, mode="w:gz") as bundle:
        for member in files:
            bundle.addfile(member, files.extractfile(member))
        odd = tarfile.TarInfo(name)
        odd.type, odd.linkname = kind, SERVER
        bundle.addfile(odd)
    return changed.getvalue()


def zip_with(kind: int) -> bytes:
    data = io.BytesIO(ARCHIVE)
    with zipfile.ZipFile(data, "a") as bundle:
        odd = zipfile.ZipInfo("bin/odd")
        odd.external_attr = (kind | 0o777) << 16
        bundle.writestr(odd, SERVER)
    return data.getvalue()


def encrypted_zip() -> bytes:
    data = io.BytesIO(ARCHIVE)
    with zipfile.ZipFile(data, "a") as bundle:
        bundle.infolist()[-1].flag_bits |= 1
        bundle.writestr("last", b"")
    return data.getvalue()


def compressed_zip_with_a_damaged_body() -> bytes:
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr(SERVER, b"#!/bin/sh\n" * 50)
    start = len(SERVER) + zipfile.sizeFileHeader
    return data.getvalue()[:start] + b"\xff" * 8 + data.getvalue()[start + 8:]


def damaged(data: bytes) -> bytes:
    at = data.index(b"#!/bin/sh")
    return data[:at] + b"??" + data[at + 2:]


def refusal_of(tmp_path, server, data: bytes, ending: str) -> str:
    extras = extras_from(tmp_path, server(data), data, ending)
    error = refused(lambda: extras.install("extra-1", True))
    assert error.status == 502 and list(extras.folder.iterdir()) == [] and not extras.listing()["runtimes"][0]["installed"]
    return str(error)


def test_a_pinned_download_is_fetched_once_checked_and_unpacked(tmp_path, download_server):
    server = download_server(ARCHIVE)
    extras = extras_from(tmp_path, server, ARCHIVE)
    assert extras.install("extra-1", True)["installed"] and server.asked == ["/extra.zip"]
    assert extras.listing()["runtimes"][0]["installed"]


def test_a_wrong_checksum_deletes_the_download_before_it_is_unpacked_and_says_so(tmp_path, download_server, monkeypatch):
    unpacked = []
    for name in ("unpack_zip", "unpack_tar", "unpack"):
        monkeypatch.setattr(extrainstall, name, lambda *paths: unpacked.append(paths))
    server = download_server(ARCHIVE)
    extras = extras_from(tmp_path, server, ARCHIVE, sha256=hashlib.sha256(b"another file").hexdigest())
    error = refused(lambda: extras.install("extra-1", True))
    assert "expected" in str(error) and "the download was deleted" in str(error) and server.asked == ["/extra.zip"]
    assert unpacked == [] and list(extras.folder.iterdir()) == []


@pytest.mark.parametrize("kind", TAR_KINDS)
def test_a_tar_with_a_link_or_a_device_is_refused(tmp_path, download_server, kind):
    assert "a link or a device file" in refusal_of(tmp_path, download_server, tar_with(TAR_KINDS[kind]), ".tar.gz")


@pytest.mark.parametrize("kind", [stat.S_IFLNK, stat.S_IFCHR, stat.S_IFBLK, stat.S_IFIFO])
def test_a_zip_with_a_link_or_a_device_is_refused(tmp_path, download_server, kind):
    assert "a link or a device file" in refusal_of(tmp_path, download_server, zip_with(kind), ".zip")


@pytest.mark.parametrize("name", ["../out", "/out", "bin/../../out", "C:/out"])
@pytest.mark.parametrize("ending, build", [(".zip", zipped), (".tar.gz", tarred)])
def test_a_path_that_leaves_the_folder_is_refused(tmp_path, download_server, name, ending, build):
    assert "unsafe path" in refusal_of(tmp_path, download_server, build({**FILES, name: b"x"}), ending)
    assert not (tmp_path / "runtime" / "out").exists()


@pytest.mark.parametrize("ending, build", [(".zip", lambda files: zipped({**files, "bin/odd?name": b"x"}).replace(b"odd?name", b"odd\0name")),
                                           (".tar.gz", lambda files: tarred({**files, "bin/odd\0näme": b"x"}))])
def test_a_name_with_a_nul_is_refused(tmp_path, download_server, ending, build):
    assert "unsafe path 'bin/odd\\x00n" in refusal_of(tmp_path, download_server, build(FILES), ending)


def test_an_encrypted_zip_is_refused(tmp_path, download_server):
    assert "an encrypted file" in refusal_of(tmp_path, download_server, encrypted_zip(), ".zip")


@pytest.mark.parametrize("ending, data", [(".zip", damaged(ARCHIVE)), (".zip", compressed_zip_with_a_damaged_body()), (".zip", ARCHIVE[:-30]), (".tar.gz", tarred(FILES)[:40]),
                                          (".tar.gz", tarred(FILES)[:12] + b"\xff" * 60)])
def test_a_damaged_archive_is_refused(tmp_path, download_server, ending, data):
    assert "installing extra-1 failed" in refusal_of(tmp_path, download_server, data, ending)


@pytest.mark.parametrize("ending, build", [(".zip", zipped), (".tar.gz", tarred)])
@pytest.mark.parametrize("swapped_before", ["digest_of", "check_members", "unpack"])
def test_a_file_put_in_place_of_the_checked_archive_is_never_unpacked(tmp_path, download_server, monkeypatch, ending, build, swapped_before):
    data, other = build(FILES), build({**FILES, SERVER: b"#!/bin/other\n"})
    extras = extras_from(tmp_path, download_server(data), data, ending)

    def swap() -> None:
        archive, = extras.folder.glob("*.download*")
        replacement = tmp_path / "other"
        replacement.write_bytes(other)
        replacement.replace(archive)
    if swapped_before == "unpack":
        check = extrainstall.check_members
        monkeypatch.setattr(extrainstall, "check_members", lambda *given: (check(*given), swap()))
    else:
        found = getattr(extrainstall, swapped_before)
        monkeypatch.setattr(extrainstall, swapped_before, lambda *given: (swap(), found(*given))[1])
    assert extras.install("extra-1", True)["installed"]
    assert (extrainstall.folder_of(extras.catalogue["extra-1"], extras.folder) / SERVER).read_bytes() == FILES[SERVER]


@pytest.mark.parametrize("ending, build", [(".zip", zipped), (".tar.gz", tarred)])
def test_a_download_that_unpacks_to_too_much_is_refused_before_it_is_unpacked(tmp_path, download_server, monkeypatch, ending, build):
    monkeypatch.setattr(extrainstall, "MOST_UNPACKED_MB", 1)
    data = build({**FILES, "one": bytes(600_000), "two": bytes(600_000)})
    assert "more than 1 MB" in refusal_of(tmp_path, download_server, data, ending)


def test_a_download_that_does_not_fit_on_the_disk_once_unpacked_is_refused(tmp_path, download_server, monkeypatch):
    monkeypatch.setattr(extrainstall, "free_disk_mb", lambda folder: 1)
    data = zipped({**FILES, "big": bytes(1_200_000)})
    assert "does not fit on the disk" in refusal_of(tmp_path, download_server, data, ".zip")


def test_a_tar_that_lists_its_own_folder_is_fine(tmp_path, download_server):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as bundle:
        root = tarfile.TarInfo(".")
        root.type, root.mode = tarfile.DIRTYPE, 0o755
        bundle.addfile(root)
        member = tarfile.TarInfo(f"./{SERVER}")
        member.size = len(FILES[SERVER])
        bundle.addfile(member, io.BytesIO(FILES[SERVER]))
    extras = extras_from(tmp_path, download_server(data.getvalue()), data.getvalue(), ".tar.gz")
    assert extras.install("extra-1", True)["installed"]


@pytest.mark.parametrize("changes, message", [({"sha256": ""}, "needs pinning"), ({"sha256": NEEDS_PINNING}, "needs pinning"),
                                              ({"lacks": "half of it is missing"}, "half of it is missing")])
def test_a_download_without_a_pin_or_without_a_part_cannot_be_picked_and_says_why(tmp_path, download_server, changes, message):
    server = download_server(ARCHIVE)
    extras = extras_from(tmp_path, server, ARCHIVE, **changes)
    shown = extras.listing()
    assert not shown["runtimes"][0]["can_be_installed"] and message in shown["runtimes"][0]["install_note"]
    assert shown["best_pick"]["id"] is None and message in str(refused(lambda: extras.install("extra-1", True))) and server.asked == []


def test_what_is_left_to_do_after_an_install_is_shown_beside_it(tmp_path, download_server):
    extras = extras_from(tmp_path, download_server(ARCHIVE), ARCHIVE, afterwards="run its setup")
    assert extras.listing()["runtimes"][0]["can_be_installed"] and extras.listing()["runtimes"][0]["install_note"] == "run its setup"


def test_every_shipped_download_is_pinned_to_the_listed_version():
    catalogue = read_catalogue()
    assert [entry.id for entry in catalogue.values() if entry.packages] == PINNED
    for entry in catalogue.values():
        assert all(entry.is_pinned(package) and f"/v{entry.version}/" in package.url for package in entry.packages)
        assert len({package.sha256 for package in entry.packages}) == len(entry.packages)
