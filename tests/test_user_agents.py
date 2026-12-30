import re
import sys
import urllib.error
import urllib.request

import pytest

from arty_engine import VERSION, pull, runtime
from test_no_runtime_names import REPOSITORY, read_text_or_empty, tracked_files

sys.path.insert(0, str(REPOSITORY / "tools"))
import package_runtime

WRITTEN_VERSION = re.compile(r"arty-engine[a-z-]*/v?\d")
ADDRESS = "http://example.invalid/file"


@pytest.fixture
def asked(monkeypatch):
    requests = []

    def refuse(request, *arguments, **settings):
        requests.append(request)
        raise urllib.error.URLError("no network in a test")
    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    return requests


def test_every_download_names_the_version_of_the_engine(asked, tmp_path):
    for name, download in {"arty-engine": lambda: pull._open(ADDRESS),
                           "arty-engine-runtime": lambda: runtime.open_url(ADDRESS),
                           "arty-engine-packager": lambda: package_runtime.fetch(ADDRESS, tmp_path / "file")}.items():
        with pytest.raises(Exception, match="no network in a test"):
            download()
        assert asked[-1].get_header("User-agent") == f"{name}/{VERSION}"


def test_no_version_is_written_by_hand_behind_the_name_of_the_engine():
    assert WRITTEN_VERSION.search("arty-engine-runtime" + "/0.1")
    assert [str(path) for path in tracked_files() if WRITTEN_VERSION.search(read_text_or_empty(path))] == []
