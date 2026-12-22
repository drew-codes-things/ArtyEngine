import hashlib
import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from arty_engine import cli, pull
from arty_engine.names import NAMES_FILE
from engine_harness import RunningEngine, error_of, http_json
from gguf_writer import write_gguf

REPLIES = {"/v1/chat/completions": lambda body: {"json": {"choices": [{"finish_reason": "stop", "message": {"content": "hi"}}]}}}
CHAT = {"stream": False, "messages": [{"role": "user", "content": "hi"}]}
TEMPLATE = "{%- if tools %}tools{%- endif %}"
DENSE = {"general.architecture": "qwen35", "general.name": "Qwen3.8-27B", "general.basename": "Qwen3.8-27B",
         "general.size_label": "27B", "general.file_type": 10, "tokenizer.chat_template": TEMPLATE}
MOE = {"general.architecture": "qwen35moe", "general.name": "Qwen3.6-35B-A3B", "general.size_label": "35B-A3B",
       "general.file_type": 30, "qwen35moe.expert_count": 256, "qwen35moe.expert_used_count": 8, "tokenizer.chat_template": TEMPLATE}
UNFILTERED = {**MOE, "general.name": "Qwen3.6-35B-A3B-Unfiltered-Maker-Aggressive", "general.basename": "KL0.0764"}
WORDS = ["outlaw", "unfiltered"]
DENSE_SOURCE = "hf.co/Someone/Qwen3.8-27B-GGUF:UD-Q2_K_XL"
DENSE_FILE = "Qwen3.8-27B-UD-Q2_K_XL.gguf"
DENSE_NAME = "qwen3.8-27b-q2kxl:latest"


@pytest.fixture
def hf_repos(tmp_path, monkeypatch):
    repos = {}

    def publish(repo: str, file_name: str, metadata: dict):
        made = tmp_path / "made" / repo.replace("/", "_")
        made.mkdir(parents=True, exist_ok=True)
        data = write_gguf(made / file_name, metadata, {"w": (4, 4)}).read_bytes()
        repos[repo] = {"file": file_name, "data": data, "sha": hashlib.sha256(data).hexdigest()}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path.startswith("/api/models/"):
                repo = repos[self.path[len("/api/models/"):].split("?")[0]]
                body = json.dumps({"sha": "a" * 40, "siblings": [{"rfilename": repo["file"],
                                                                   "lfs": {"sha256": repo["sha"], "size": len(repo["data"])}}]})
                payload = body.encode()
            else:
                owner, name = self.path.strip("/").split("/")[:2]
                payload = repos[f"{owner}/{name}"]["data"]
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setattr(pull, "HF_API", base + "/api/models/{repo}?blobs=true")
    monkeypatch.setattr(pull, "HF_FILE", base + "/{repo}/resolve/{revision}/{file}")
    yield publish
    server.shutdown()


@pytest.fixture
def engine(tmp_path):
    running = RunningEngine(tmp_path, REPLIES, restricted_words=WORDS)
    yield running
    running.close()


def pulled(engine, name: str, **extra) -> list[dict]:
    body = json.dumps({"model": name, "stream": True, **extra}).encode()
    with urllib.request.urlopen(urllib.request.Request(f"{engine.url}/api/pull", data=body, method="POST"), timeout=30) as answer:
        return [json.loads(line) for line in answer.read().decode().splitlines() if line.strip()]


def listing(engine) -> dict[str, str]:
    return {model["name"]: model.get("label", "") for model in http_json(f"{engine.url}/api/tags")["models"]}


def test_a_pulled_model_is_served_under_its_derived_short_name(engine, hf_repos, tmp_path):
    hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
    updates = pulled(engine, DENSE_SOURCE)
    assert updates[-1] == {"status": "success"}
    assert any(DENSE_NAME in update["status"] and "Qwen3.8 27B Q2_K_XL" in update["status"] for update in updates)
    found = listing(engine)
    assert found.get(DENSE_NAME) == "Qwen3.8 27B Q2_K_XL" and not [name for name in found if name.startswith("hf.co/")]
    assert http_json(f"{engine.url}/api/chat", {"model": DENSE_SOURCE, **CHAT})["model"] == DENSE_NAME
    assert not (tmp_path / "own" / "catalog" / "hf.co").exists()
    manifest = json.loads((tmp_path / "own" / "catalog" / "local" / "library" / "qwen3.8-27b-q2kxl" / "latest.json").read_text())
    assert manifest["source"]["name"] == DENSE_SOURCE
    saved = json.loads((tmp_path / "state" / NAMES_FILE).read_text())
    assert saved["aliases"] == {DENSE_SOURCE: DENSE_NAME}


def test_moe_and_variant_models_get_their_markers(engine, hf_repos):
    hf_repos("Someone/Qwen3.6-35B-A3B-GGUF", "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf", MOE)
    hf_repos("Someone/Qwen3.6-35B-A3B-Maker", "Qwen3.6-35B-A3B-Unfiltered-Maker-Aggressive-IQ4_XS.gguf", UNFILTERED)
    pulled(engine, "hf.co/Someone/Qwen3.6-35B-A3B-GGUF:UD-IQ4_XS")
    pulled(engine, "hf.co/Someone/Qwen3.6-35B-A3B-Maker:IQ4_XS")
    found = listing(engine)
    assert found["qwen3.6-35b-moe-a3b-iq4xs:latest"] == "Qwen3.6 35B MoE A3B IQ4_XS"
    assert found["qwen3.6-35b-moe-a3b-unfiltered-maker-aggressive-iq4xs:latest"] == \
        "Qwen3.6 35B MoE A3B Unfiltered Maker Aggressive IQ4_XS"


def test_an_unknown_family_with_odd_metadata_still_gets_a_usable_name(engine, hf_repos):
    hf_repos("Someone/Mystery-Weights-GGUF", "mystery-Q4_K_M.gguf", {"general.architecture": "qwen3", "general.name": 5,
                                                                     "general.size_label": ["x"], "tokenizer.chat_template": TEMPLATE})
    pulled(engine, "hf.co/Someone/Mystery-Weights-GGUF:Q4_K_M")
    named = [name for name in listing(engine) if name.startswith("mystery-weights")]
    assert len(named) == 1 and named[0].endswith("-q4km:latest")
    assert http_json(f"{engine.url}/api/chat", {"model": named[0], **CHAT})["done"] is True


def test_a_taken_name_gets_a_number_and_nothing_is_overwritten(engine, hf_repos):
    hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
    hf_repos("Other/Qwen3.8-27B-GGUF", DENSE_FILE, {**DENSE, "general.description": "another build"})
    pulled(engine, DENSE_SOURCE)
    first = http_json(f"{engine.url}/api/show", {"model": DENSE_NAME})["source"]
    pulled(engine, "hf.co/Other/Qwen3.8-27B-GGUF:UD-Q2_K_XL")
    assert http_json(f"{engine.url}/api/show", {"model": DENSE_NAME})["source"] == first
    assert "qwen3.8-27b-q2kxl-2:latest" in listing(engine)
    assert http_json(f"{engine.url}/api/chat", {"model": "hf.co/Other/Qwen3.8-27B-GGUF:UD-Q2_K_XL", **CHAT})["model"] == \
        "qwen3.8-27b-q2kxl-2:latest"


def test_pulling_the_download_name_again_downloads_nothing(engine, hf_repos):
    hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
    pulled(engine, DENSE_SOURCE)
    again = pulled(engine, DENSE_SOURCE)
    assert again[-1] == {"status": "success"} and not any("pulling" in update["status"] for update in again)
    assert [name for name in listing(engine) if name.startswith("qwen3.8")] == [DENSE_NAME]


def test_a_short_name_given_with_a_source_keeps_that_name(engine, hf_repos):
    hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
    pulled(engine, "my-main", source=DENSE_SOURCE)
    assert "my-main:latest" in listing(engine) and DENSE_NAME not in listing(engine)


def test_a_model_can_be_renamed_by_hand_and_every_old_name_still_answers(engine, hf_repos):
    hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
    pulled(engine, DENSE_SOURCE)
    answer = http_json(f"{engine.url}/api/rename", {"model": DENSE_NAME, "new_name": "main-27b", "label": "Main 27B"})
    assert answer["model"] == "main-27b:latest" and answer["label"] == "Main 27B"
    assert answer["old_names"] == [DENSE_SOURCE, DENSE_NAME]
    found = listing(engine)
    assert found["main-27b:latest"] == "Main 27B" and DENSE_NAME not in found and DENSE_SOURCE not in found
    for old in (DENSE_SOURCE, DENSE_NAME):
        assert http_json(f"{engine.url}/api/chat", {"model": old, **CHAT})["model"] == "main-27b:latest"


def test_a_label_alone_can_be_set_and_cleared(engine, hf_repos):
    hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
    pulled(engine, DENSE_SOURCE)
    http_json(f"{engine.url}/api/rename", {"model": DENSE_SOURCE, "label": "Everyday"})
    assert listing(engine)[DENSE_NAME] == "Everyday"
    http_json(f"{engine.url}/api/rename", {"model": DENSE_NAME, "label": ""})
    assert listing(engine)[DENSE_NAME] == "Qwen3.8 27B Q2_K_XL"


def test_a_rename_never_takes_a_name_in_use(engine, hf_repos):
    hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
    pulled(engine, DENSE_SOURCE)
    status, body = error_of(lambda: http_json(f"{engine.url}/api/rename", {"model": DENSE_NAME, "new_name": "qwen3:14b"}))
    assert status == 409 and "nothing was overwritten" in body["error"]
    status, body = error_of(lambda: http_json(f"{engine.url}/api/rename", {"model": DENSE_NAME, "new_name": "hf.co/someone/y:z"}))
    assert status == 400
    status, body = error_of(lambda: http_json(f"{engine.url}/api/rename", {"model": "nope:1", "new_name": "x"}))
    assert status == 404


def test_a_model_read_in_place_is_not_renamed(engine):
    status, body = error_of(lambda: http_json(f"{engine.url}/api/rename", {"model": "qwen3:14b", "new_name": "qwen3-14b-q4"}))
    assert status == 405 and "model_roots" in body["error"]


def test_a_rename_reports_config_settings_that_still_name_the_old_name(tmp_path, hf_repos):
    running = RunningEngine(tmp_path, REPLIES, extra_args={"my-main:latest": ["--x"]})
    try:
        hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
        pulled(running, "my-main", source=DENSE_SOURCE)
        answer = http_json(f"{running.url}/api/rename", {"model": "my-main", "new_name": "main-27b"})
        assert answer["config_still_names"] == ["extra_args: my-main:latest"]
    finally:
        running.close()


def test_names_and_labels_survive_a_restart(tmp_path, hf_repos):
    hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
    first = RunningEngine(tmp_path, REPLIES)
    try:
        pulled(first, DENSE_SOURCE)
        http_json(f"{first.url}/api/rename", {"model": DENSE_NAME, "label": "Everyday"})
    finally:
        first.close()
    second = RunningEngine(tmp_path, REPLIES)
    try:
        assert listing(second)[DENSE_NAME] == "Everyday"
        assert http_json(f"{second.url}/api/chat", {"model": DENSE_SOURCE, **CHAT})["model"] == DENSE_NAME
    finally:
        second.close()


def test_the_rename_command_talks_to_the_running_engine(engine, hf_repos, capsys):
    hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
    pulled(engine, DENSE_SOURCE)
    assert cli.run(["rename", DENSE_SOURCE, "main-27b", "--label", "Main", "--engine", engine.url]) == 0
    assert "main-27b:latest (Main)" in capsys.readouterr().out
    assert cli.run(["rename", "main-27b", "qwen3:14b", "--engine", engine.url]) == 1
    assert "nothing was overwritten" in capsys.readouterr().err


def entries(engine, path: str = "/api/tags") -> dict[str, dict]:
    if path == "/v1/models":
        return {model["id"]: model for model in http_json(f"{engine.url}{path}")["data"]}
    return {model["name"]: model for model in http_json(f"{engine.url}{path}")["models"]}


def test_the_engine_starts_without_its_short_names_file_and_says_so_once(tmp_path, caplog):
    caplog.set_level("WARNING")
    running = RunningEngine(tmp_path, REPLIES, short_names_file=str(tmp_path / "missing.json"))
    try:
        assert "qwen3:14b" in listing(running)
        warned = [record for record in caplog.records if "missing.json" in record.getMessage()]
        assert len(warned) == 1 and "no short names" in warned[0].getMessage()
    finally:
        running.close()


def test_the_config_check_passes_a_good_config_and_names_what_it_read(tmp_path, capsys):
    from arty_engine import server
    config = tmp_path / "engine.json"
    config.write_text(json.dumps({"store": str(tmp_path / "own"), "state_dir": str(tmp_path / "state"),
                                  "short_names_file": str(tmp_path / "missing.json")}))
    with pytest.raises(SystemExit) as stopped:
        server.main(["--config", str(config), "--check-config"])
    printed = capsys.readouterr().out
    assert stopped.value.code == 0 and "config is good" in printed and "processor: " in printed


@pytest.mark.parametrize("broken", ["unknown_key", "short_names", "names_book"])
def test_the_config_check_fails_before_any_restart(tmp_path, capsys, broken):
    from arty_engine import server
    settings = {"store": str(tmp_path / "own"), "state_dir": str(tmp_path / "state")}
    if broken == "unknown_key":
        settings["no_such_setting"] = 1
    if broken == "short_names":
        (tmp_path / "short.json").write_text("{not json")
        settings["short_names_file"] = str(tmp_path / "short.json")
    if broken == "names_book":
        (tmp_path / "state").mkdir()
        (tmp_path / "state" / NAMES_FILE).write_text("[]")
    config = tmp_path / "engine.json"
    config.write_text(json.dumps(settings))
    with pytest.raises(SystemExit) as stopped:
        server.main(["--config", str(config), "--check-config"])
    assert stopped.value.code == 1 and "config is not good" in capsys.readouterr().err


def test_a_pulled_model_with_a_word_outside_its_family_is_listed_restricted(tmp_path, hf_repos):
    running = RunningEngine(tmp_path, REPLIES)
    try:
        hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
        hf_repos("Someone/Qwen3.8-27B-Ara-GGUF", "Qwen3.8-27B-Ara-UD-Q2_K_XL.gguf", DENSE)
        pulled(running, DENSE_SOURCE)
        pulled(running, "hf.co/Someone/Qwen3.8-27B-Ara-GGUF:UD-Q2_K_XL")
        for path in ("/api/tags", "/v1/models"):
            found = entries(running, path)
            assert found["qwen3.8-27b-ara-q2kxl:latest"]["restricted"] is True
            assert "restricted" not in found[DENSE_NAME] and "restricted" not in found["qwen3:14b"]
    finally:
        running.close()


def test_a_configured_word_in_a_name_restricts_and_the_owner_can_clear_it(engine, hf_repos):
    hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
    pulled(engine, DENSE_SOURCE)
    http_json(f"{engine.url}/api/rename", {"model": DENSE_NAME, "new_name": "qwen3.8-27b-outlaw"})
    assert entries(engine)["qwen3.8-27b-outlaw:latest"]["restricted"] is True
    answer = http_json(f"{engine.url}/api/rename", {"model": "qwen3.8-27b-outlaw", "restricted": False})
    assert answer["restricted"] is False and "restricted" not in entries(engine)["qwen3.8-27b-outlaw:latest"]
    http_json(f"{engine.url}/api/rename", {"model": "qwen3.8-27b-outlaw", "restricted": True})
    assert entries(engine)["qwen3.8-27b-outlaw:latest"]["restricted"] is True
    status, body = error_of(lambda: http_json(f"{engine.url}/api/rename", {"model": "qwen3.8-27b-outlaw", "restricted": "no"}))
    assert status == 400 and "restricted" in body["error"]


def test_a_deleted_model_can_be_pulled_again_by_its_download_name_under_a_fresh_name(engine, hf_repos):
    hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
    pulled(engine, DENSE_SOURCE)
    http_json(f"{engine.url}/api/rename", {"model": DENSE_NAME, "label": "Everyday"})
    urllib.request.urlopen(urllib.request.Request(f"{engine.url}/api/delete", data=json.dumps({"model": DENSE_NAME}).encode(),
                                                  method="DELETE"), timeout=30).read()
    status, _ = error_of(lambda: http_json(f"{engine.url}/api/show", {"model": DENSE_SOURCE}))
    assert status == 404
    again = pulled(engine, DENSE_SOURCE)
    assert again[-1] == {"status": "success"}
    found = listing(engine)
    assert DENSE_NAME not in found and found["qwen3.8-27b-q2kxl-2:latest"] == "Qwen3.8 27B Q2_K_XL"
    assert http_json(f"{engine.url}/api/chat", {"model": DENSE_SOURCE, **CHAT})["model"] == "qwen3.8-27b-q2kxl-2:latest"
    status, _ = error_of(lambda: http_json(f"{engine.url}/api/chat", {"model": DENSE_NAME, **CHAT}))
    assert status == 404


def test_another_build_never_takes_a_deleted_models_name(engine, hf_repos):
    hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
    hf_repos("Other/Qwen3.8-27B-GGUF", DENSE_FILE, {**DENSE, "general.description": "another build"})
    pulled(engine, DENSE_SOURCE)
    urllib.request.urlopen(urllib.request.Request(f"{engine.url}/api/delete", data=json.dumps({"model": DENSE_NAME}).encode(),
                                                  method="DELETE"), timeout=30).read()
    pulled(engine, "hf.co/Other/Qwen3.8-27B-GGUF:UD-Q2_K_XL")
    assert "qwen3.8-27b-q2kxl-2:latest" in listing(engine) and DENSE_NAME not in listing(engine)
    status, _ = error_of(lambda: http_json(f"{engine.url}/api/chat", {"model": DENSE_SOURCE, **CHAT}))
    assert status == 404


def test_a_pull_never_takes_a_name_the_engine_config_names(tmp_path, hf_repos):
    running = RunningEngine(tmp_path, REPLIES, extra_args={DENSE_NAME: ["--x"]}, internal_models=["qwen3.8-27b-q2kxl-2"])
    try:
        hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
        pulled(running, DENSE_SOURCE)
        assert "qwen3.8-27b-q2kxl-3:latest" in listing(running)
    finally:
        running.close()


def test_settings_keyed_by_the_download_name_still_apply_after_the_rename(tmp_path, hf_repos):
    hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
    hf_repos("Someone/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf", {**DENSE, "general.name": "Qwen3 0.6B", "general.basename": "Qwen3",
                                                                 "general.size_label": "0.6B", "general.file_type": 7})
    draft_source = "hf.co/Someone/Qwen3-0.6B-GGUF:Q8_0"
    running = RunningEngine(tmp_path, REPLIES, extra_args={DENSE_SOURCE: ["--marker-arg"]},
                            model_settings={DENSE_SOURCE: {"parallel": 3}},
                            speculative={DENSE_SOURCE: {"draft": draft_source}}, thinking_leakers=[DENSE_SOURCE])
    try:
        pulled(running, draft_source)
        pulled(running, DENSE_SOURCE)
        assert http_json(f"{running.url}/api/chat", {"model": DENSE_NAME, **CHAT})["model"] == DENSE_NAME
        arguments = running.launcher.launched[-1].arguments
        assert "--marker-arg" in arguments and arguments[arguments.index("-np") + 1] == "3"
        assert "--model-draft" in arguments
        plan = running.engine.pool.plan(running.engine.store.get(DENSE_NAME), None)
        assert plan.named_thinking_leaker
    finally:
        running.close()


def test_a_rename_reports_a_model_named_as_another_models_draft(tmp_path, hf_repos):
    hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
    running = RunningEngine(tmp_path, REPLIES, speculative={"qwen3:14b": {"draft": "my-draft:latest"}})
    try:
        pulled(running, "my-draft", source=DENSE_SOURCE)
        answer = http_json(f"{running.url}/api/rename", {"model": "my-draft", "new_name": "main-27b"})
        assert answer["config_still_names"] == ["speculative.qwen3:14b.draft: my-draft:latest"]
    finally:
        running.close()


def test_pulling_a_model_installed_under_its_download_name_neither_renames_nor_unloads_it(tmp_path, hf_repos):
    hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
    first = RunningEngine(tmp_path, REPLIES)
    try:
        pulled(first, DENSE_SOURCE)
    finally:
        first.close()
    catalog = tmp_path / "own" / "catalog"
    old_place = catalog / "hf.co" / "Someone" / "Qwen3.8-27B-GGUF" / "UD-Q2_K_XL.json"
    old_place.parent.mkdir(parents=True)
    (catalog / "local" / "library" / "qwen3.8-27b-q2kxl" / "latest.json").rename(old_place)
    (tmp_path / "state" / NAMES_FILE).unlink()
    second = RunningEngine(tmp_path, REPLIES, extra_args={DENSE_SOURCE: ["--marker-arg"]})
    try:
        http_json(f"{second.url}/api/chat", {"model": DENSE_SOURCE, **CHAT})
        again = pulled(second, DENSE_SOURCE)
        assert again[-1] == {"status": "success"} and DENSE_SOURCE in listing(second) and DENSE_NAME not in listing(second)
        assert [model["name"] for model in http_json(f"{second.url}/api/ps")["models"]] == [DENSE_SOURCE]
        assert len(second.launcher.launched) == 1
    finally:
        second.close()


def test_a_rename_refuses_remote_names(tmp_path, hf_repos):
    running = RunningEngine(tmp_path, REPLIES)
    try:
        hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
        pulled(running, DENSE_SOURCE)
        status, body = error_of(lambda: http_json(f"{running.url}/api/rename", {"model": DENSE_NAME, "new_name": "remote/peer"}))
        assert status == 400 and "remote" in body["error"]
        assert DENSE_NAME in listing(running)
    finally:
        running.close()


def test_labels_are_checked_and_a_bare_call_keeps_the_label(engine, hf_repos):
    hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
    pulled(engine, DENSE_SOURCE)
    http_json(f"{engine.url}/api/rename", {"model": DENSE_NAME, "label": "Every\nday\x00 <b>"})
    assert listing(engine)[DENSE_NAME] == "Every day <b>"
    http_json(f"{engine.url}/api/rename", {"model": DENSE_NAME})
    http_json(f"{engine.url}/api/rename", {"model": DENSE_NAME, "new_name": DENSE_NAME})
    assert listing(engine)[DENSE_NAME] == "Every day <b>"
    status, body = error_of(lambda: http_json(f"{engine.url}/api/rename", {"model": DENSE_NAME, "label": "x" * 201}))
    assert status == 400 and "200" in body["error"]


def test_another_spelling_of_a_download_name_reaches_the_same_model(engine, hf_repos):
    hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
    pulled(engine, DENSE_SOURCE)
    for spelling in ("huggingface.co/Someone/Qwen3.8-27B-GGUF:UD-Q2_K_XL", "hf.co/someone/qwen3.8-27b-gguf:ud-q2_k_xl"):
        assert http_json(f"{engine.url}/api/chat", {"model": spelling, **CHAT})["model"] == DENSE_NAME
    again = pulled(engine, "huggingface.co/Someone/Qwen3.8-27B-GGUF:UD-Q2_K_XL")
    assert again[-1] == {"status": "success"} and [name for name in listing(engine) if name.startswith("qwen3.8")] == [DENSE_NAME]


def test_internal_guards_follow_old_names(tmp_path, hf_repos):
    running = RunningEngine(tmp_path, REPLIES, internal_models=[DENSE_SOURCE])
    try:
        hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
        pulled(running, DENSE_SOURCE)
        status, _ = error_of(lambda: http_json(f"{running.url}/api/copy", {"source": "qwen3:14b", "destination": DENSE_NAME}))
        assert status == 409
        status, _ = error_of(lambda: pulled(running, DENSE_NAME, source="hf.co/Someone/Qwen3.8-27B-GGUF:UD-Q2_K_XL"))
        assert status == 409
    finally:
        running.close()


def test_the_rename_command_sets_and_clears_restricted(engine, hf_repos, capsys):
    hf_repos("Someone/Qwen3.8-27B-Ara-GGUF", "Qwen3.8-27B-Ara-UD-Q2_K_XL.gguf", DENSE)
    pulled(engine, "hf.co/Someone/Qwen3.8-27B-Ara-GGUF:UD-Q2_K_XL")
    assert cli.run(["rename", "qwen3.8-27b-ara-q2kxl", "--not-restricted", "--engine", engine.url]) == 0
    assert "not restricted" in capsys.readouterr().out
    assert "restricted" not in entries(engine)["qwen3.8-27b-ara-q2kxl:latest"]
    assert cli.run(["rename", "qwen3.8-27b-ara-q2kxl", "--restricted", "--engine", engine.url]) == 0
    assert "restricted for ordinary accounts" in capsys.readouterr().out


@pytest.mark.parametrize("configured", [{"internal_models": ["small-draft:latest"]},
                                        {"model_settings": {"small-draft:latest": {"rpc": "never"}}}])
def test_a_rename_from_another_machine_cannot_take_a_name_the_config_names(tmp_path, hf_repos, monkeypatch, configured):
    from arty_engine import server
    running = RunningEngine(tmp_path, REPLIES, **configured)
    try:
        hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
        pulled(running, "my-draft", source=DENSE_SOURCE)
        monkeypatch.setattr(server, "is_this_machine", lambda address: False)
        code, body = error_of(lambda: http_json(f"{running.url}/api/rename", {"model": "my-draft", "new_name": "small-draft"}))
        assert code == 403 and "engine config" in body["error"]
        assert http_json(f"{running.url}/api/rename", {"model": "my-draft", "new_name": "plain-draft"})["model"] == "plain-draft:latest"
    finally:
        running.close()


def test_a_rename_can_take_a_name_the_config_keeps_hidden(tmp_path, hf_repos):
    running = RunningEngine(tmp_path, REPLIES, internal_models=["small-draft:latest"])
    try:
        hf_repos("Someone/Qwen3.8-27B-GGUF", DENSE_FILE, DENSE)
        pulled(running, "my-draft", source=DENSE_SOURCE)
        answer = http_json(f"{running.url}/api/rename", {"model": "my-draft", "new_name": "small-draft"})
        assert answer["model"] == "small-draft:latest"
        listed = [model["name"] for model in http_json(f"{running.url}/api/tags")["models"]]
        assert "small-draft:latest" not in listed and "my-draft:latest" not in listed
        assert http_json(f"{running.url}/v1/models/my-draft")["id"] == "small-draft:latest"
    finally:
        running.close()
