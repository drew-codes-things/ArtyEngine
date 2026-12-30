import json
import logging
import os
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from arty_engine import extras as extras_module
from arty_engine import extrascommand, runner, store, wsl
from arty_engine.config import Config
from arty_engine.extrainstall import folder_of, install
from arty_engine.extras import CHOICES_FILE, ExtraError, ExtraRuntimes
from arty_engine.gpu import GpuMemory
from arty_engine.runner import FOREVER, LoadAborted, LoadError, RunnerPool
from arty_engine.runtime import RuntimeInstallError
from arty_engine.store import ModelStore
from engine_harness import RunningEngine, error_of, http_json
from extra_helpers import (LAUNCH, SERVER, Served, entry_of, every_pick_counts_as_measured, list_accounts, machine, needs, package_of,
                           tarred, zipped)
from fake_runner import FakeLauncher
from fake_store import build_store

BIG_NEED = needs("memory", minimum_gb=64)
SMALL_NEED = needs("memory", minimum_gb=8)
FILES = {SERVER: b"#!/bin/sh\n", "LICENSE": b"MIT"}
ARCHIVE = zipped(FILES)
ANSWER = {"json": {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}}
CHAT = {"/v1/chat/completions": lambda body: ANSWER}
MODEL, OTHER = "qwen3:14b", "looker:9b"

__all__ = ["every_pick_counts_as_measured"]


@pytest.fixture(autouse=True)
def new_files_are_closed_to_others():
    before = os.umask(0o022)
    yield
    os.umask(before)


@pytest.fixture(autouse=True)
def folders_need_no_sync(monkeypatch):
    monkeypatch.setattr(store, "sync_folder", lambda folder: None)


def installable(number: int = 1, data: bytes = ARCHIVE, launch=LAUNCH, **changes):
    return entry_of(number, **{"requirements": [SMALL_NEED], "packages": [package_of(data)], "launch": launch, **changes})


def settings(tmp_path, **changes) -> dict:
    return {"runner_binary": str(tmp_path / "runtime" / "server"), "state_dir": str(tmp_path / "state"), "extra_runtimes": True, **changes}


def extras_on(tmp_path, *entries, facts=None, served=None, marks=lambda: (1,), reader=None, **changes) -> ExtraRuntimes:
    found = facts or machine()
    return ExtraRuntimes(Config(**settings(tmp_path, **changes)), {entry.id: entry for entry in entries or [installable()]},
                         reader or (lambda folder: found), marks, served or Served(ARCHIVE))


def refused(call) -> ExtraError:
    with pytest.raises(ExtraError) as error:
        call()
    return error.value


def test_a_runtime_this_machine_cannot_run_is_greyed_out_with_the_reason(tmp_path):
    extras = extras_on(tmp_path, installable(1, requirements=[BIG_NEED]), installable(2))
    listing = extras.listing()
    first, second = listing["runtimes"]
    assert first["greyed_out"] and not first["can_be_installed"] and first["why_not"] == "needs 64 GB of memory, you have 31 GB"
    assert not second["greyed_out"] and second["why_not"] == "" and listing["best_pick"]["id"] == "extra-2"
    assert first["requirements"][0]["status"] == "not met" and first["requirements"][0]["source"] and first["licence"] == "MIT"
    error = refused(lambda: extras.install("extra-1", True))
    assert error.status == 409 and "needs 64 GB of memory, you have 31 GB" in str(error) and extras.opener.asked == []


def test_everything_is_off_until_the_owner_switches_it_on(tmp_path):
    assert Config().extra_runtimes is False
    extras = extras_on(tmp_path, extra_runtimes=False)
    assert extras.listing()["switched_on"] is False and "extra_runtimes" in extras.listing()["switch_note"]
    assert refused(lambda: extras.install("extra-1", True)).status == 403 and extras.opener.asked == []


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_the_switch_must_be_true_or_false(value):
    with pytest.raises(ValueError, match="extra_runtimes"):
        Config(extra_runtimes=value)


@pytest.mark.parametrize("agreed", [False, None, "yes", 1])
def test_size_and_licence_are_said_before_anything_is_downloaded(tmp_path, agreed):
    package = package_of(ARCHIVE, size_bytes=300 * 1024 * 1024)
    extras = extras_on(tmp_path, installable(packages=[package]))
    question = refused(lambda: extras.install("extra-1", agreed))
    assert question.status == 428 and "300 MB" in str(question) and "MIT licence" in str(question)
    assert extras.opener.asked == [] and not extras.folder.exists()


@pytest.mark.parametrize("ending, build", [(".zip", zipped), (".tar.gz", tarred)])
def test_an_agreed_install_is_checked_and_unpacked(tmp_path, ending, build):
    data = build(FILES)
    entry = installable(packages=[package_of(data, ending)])
    extras = extras_on(tmp_path, entry, served=Served(data))
    assert extras.install("extra-1", True) == {"id": "extra-1", "version": "1.0", "installed": True}
    folder = folder_of(entry, extras.folder)
    assert (folder / SERVER).read_bytes() == FILES[SERVER] and [path.name for path in extras.folder.iterdir()] == ["extra-1-1.0"]
    assert extras.listing()["runtimes"][0]["installed"] and "already" in str(refused(lambda: extras.install("extra-1", True)))


@pytest.mark.parametrize("changes", [{"packages": []}, {"packages": [package_of(ARCHIVE, sha256="")]}, {"version": ""}])
def test_an_entry_without_a_version_and_a_checksum_is_shown_but_never_installed(tmp_path, changes):
    extras = extras_on(tmp_path, installable(**changes))
    shown = extras.listing()
    assert shown["runtimes"][0]["can_run"] and not shown["runtimes"][0]["can_be_installed"] and shown["runtimes"][0]["install_note"]
    assert shown["best_pick"]["id"] is None
    assert refused(lambda: extras.install("extra-1", True)).status == 409 and extras.opener.asked == []


@pytest.mark.parametrize("served, changes, message", [
    (zipped({SERVER: b"changed"}), {"size_bytes": 10_000}, "SHA-256"),
    (ARCHIVE + b"more", {}, "bigger than the size"),
])
def test_a_download_that_is_not_the_pinned_one_leaves_nothing(tmp_path, served, changes, message):
    extras = extras_on(tmp_path, installable(packages=[package_of(ARCHIVE, **changes)]), served=Served(served))
    error = refused(lambda: extras.install("extra-1", True))
    assert error.status == 502 and message in str(error) and list(extras.folder.iterdir()) == []


@pytest.mark.parametrize("ending, data", [
    (".zip", zipped({"../out": b"x"})), (".tar.gz", tarred({"../out": b"x"})), (".zip", b"no archive"), (".tar.gz", b"no archive"),
    (".zip", zipped({"other": b"x"})),
])
def test_a_bad_archive_leaves_nothing(tmp_path, ending, data):
    extras = extras_on(tmp_path, installable(packages=[package_of(data, ending)]), served=Served(data))
    assert refused(lambda: extras.install("extra-1", True)).status == 502
    assert list(extras.folder.iterdir()) == [] and not (tmp_path / "runtime" / "out").exists()


def test_the_hardware_is_read_once_then_when_it_changes_and_on_check_again(tmp_path):
    reads, marks = [], [(1,)]
    extras = extras_on(tmp_path, marks=lambda: marks[-1], reader=lambda folder: reads.append(folder) or machine())
    extras.listing()
    extras.listing()
    assert len(reads) == 1
    marks.append((2,))
    extras.listing()
    assert len(reads) == 2
    extras.listing(again=True)
    assert len(reads) == 3


def test_the_best_pick_prefers_a_runtime_the_engine_can_start(tmp_path):
    extras = extras_on(tmp_path, installable(1, launch=None), installable(2))
    assert extras.listing()["best_pick"]["id"] == "extra-2"
    alone = extras_on(tmp_path, installable(1, launch=None)).listing()["best_pick"]
    assert alone["id"] == "extra-1" and "does not know how to start it" in alone["why"]


def pool_with(tmp_path, entry=None, install=True, launcher=None, **changes):
    build_store(tmp_path / "other")
    config = Config(store=str(tmp_path / "own"), model_roots=[str(tmp_path / "other")], load_overhead_mb=100,
                    **settings(tmp_path, **changes))
    models = ModelStore(config.roots)
    launcher = launcher or FakeLauncher(CHAT)
    pool = RunnerPool(config, models, launcher=launcher, memory=lambda: GpuMemory(total_mb=12288, used_mb=0))
    pool.extras = extras_on(tmp_path, entry or installable())
    if install:
        pool.extras.install("extra-1", True)
    return pool, launcher


def load(pool, name=MODEL):
    loaded, _ = pool.acquire(pool.store.get(name), 4096)
    pool.release(loaded, FOREVER)
    return loaded


def went_back(pool) -> dict:
    return pool.extras.listing()["runtimes"][0]["went_back"]


def is_extra_launch(arguments) -> bool:
    return arguments[0].endswith("extra-server")


def test_a_model_runs_on_the_extra_runtime_only_after_it_was_picked(tmp_path):
    pool, launcher = pool_with(tmp_path)
    assert load(pool).plan.runtime_name == "default"
    pool.extras.use("extra-1", pool.store.get(MODEL))
    chosen = load(pool)
    process = launcher.launched[-1]
    assert chosen.plan.runtime_name == "extra-1" and process.arguments[1:3] == ["serve", "--model"] and "-np" not in process.arguments
    assert process.arguments[3] == str(chosen.plan.model.model_path) and process.server.requests[0]["body"]["max_tokens"] == 1
    assert load(pool) is chosen and load(pool, OTHER).plan.runtime_name == "default"
    pool.extras.use_normal(pool.store.get(MODEL), pool.resolve_name)
    assert load(pool).plan.runtime_name == "default"
    pool.shutdown()


@pytest.mark.parametrize("launcher", [
    FakeLauncher(CHAT, fail_when=is_extra_launch),
    FakeLauncher({"/v1/chat/completions": {"error": "broken", "status": 500}}),
    FakeLauncher({"/v1/chat/completions": {"json": {"choices": []}}}),
], ids=["does not start", "does not answer", "answers nothing"])
def test_a_runtime_that_fails_goes_back_to_the_normal_one_and_says_so_once(tmp_path, caplog, launcher):
    launcher.launched.clear()
    pool, _ = pool_with(tmp_path, launcher=launcher)
    pool.extras.use("extra-1", pool.store.get(MODEL))
    with caplog.at_level(logging.WARNING, "arty-engine.extras"):
        assert load(pool).plan.runtime_name == "default"
        pool.unload(MODEL)
        assert load(pool).plan.runtime_name == "default"
    assert len([record for record in caplog.records if "went back to the normal runtime" in record.message]) == 1
    assert [is_extra_launch(process.arguments) for process in launcher.launched] == [True, False, False]
    assert launcher.launched[0].returncode is not None and MODEL in went_back(pool)
    assert ExtraRuntimes(Config(**settings(tmp_path)), pool.extras.catalogue).choices[MODEL]["went_back"]
    pool.shutdown()


def test_going_back_uses_the_runtime_the_model_settings_name(tmp_path):
    release = tmp_path / "runtime" / "runtime-b1-linux-x64"
    release.mkdir(parents=True)
    (release / "arty-runtime-server").write_text("#!/bin/sh\n")
    (release / "arty-runtime-server").chmod(0o755)
    pool, launcher = pool_with(tmp_path, launcher=FakeLauncher(CHAT, fail_when=is_extra_launch),
                               named_runtimes={"second": {"runner_binary": str(release)}}, model_settings={MODEL: {"runtime": "second"}})
    pool.extras.use("extra-1", pool.store.get(MODEL))
    assert load(pool).plan.runtime_name == "second" and launcher.launched[-1].arguments[0] == str(release / "arty-runtime-server")
    pool.shutdown()


def test_a_load_that_was_called_off_does_not_blame_the_runtime(tmp_path, monkeypatch):
    pool, _ = pool_with(tmp_path)
    pool.extras.use("extra-1", pool.store.get(MODEL))

    def close_while_asking(*_):
        pool.closing = True
        raise OSError("closed")
    monkeypatch.setattr(runner, "ask_runner", close_while_asking)
    with pytest.raises(LoadAborted):
        load(pool)
    assert went_back(pool) == {} and pool.loading == {}
    pool.shutdown()


def test_a_card_without_room_does_not_blame_the_runtime(tmp_path, monkeypatch):
    pool, launcher = pool_with(tmp_path)
    pool.extras.use("extra-1", pool.store.get(MODEL))
    busy, _ = pool.acquire(pool.store.get(OTHER), 4096)
    monkeypatch.setattr(runner, "WAIT_FOR_IDLE_SECONDS", 0)
    pool.config.vram_budget_mb = 1
    with pytest.raises(LoadError, match="no room on the GPU"):
        load(pool)
    assert went_back(pool) == {} and len(launcher.launched) == 1
    pool.shutdown()


def test_a_busy_model_it_may_not_be_loaded_beside_does_not_blame_the_runtime(tmp_path, monkeypatch):
    pool, launcher = pool_with(tmp_path, model_settings={MODEL: {"loads_with": []}})
    pool.extras.use("extra-1", pool.store.get(MODEL))
    pool.acquire(pool.store.get(OTHER), 4096)
    monkeypatch.setattr(runner, "WAIT_FOR_IDLE_SECONDS", 0)
    with pytest.raises(LoadError, match="may not be loaded beside"):
        load(pool)
    assert went_back(pool) == {} and len(launcher.launched) == 1
    pool.shutdown()


def test_a_file_the_system_cannot_run_goes_back_too(tmp_path):
    def cannot_run(arguments):
        if is_extra_launch(arguments):
            raise OSError("exec format error")
        return False
    pool, _ = pool_with(tmp_path, launcher=FakeLauncher(CHAT, fail_when=cannot_run))
    pool.extras.use("extra-1", pool.store.get(MODEL))
    assert load(pool).plan.runtime_name == "default" and "exec format error" in went_back(pool)[MODEL]
    pool.shutdown()


def test_a_normal_load_that_fails_is_not_tried_twice(tmp_path):
    pool, launcher = pool_with(tmp_path, launcher=FakeLauncher(fail=True))
    with pytest.raises(LoadError):
        load(pool)
    assert len(launcher.launched) == 1


@pytest.mark.skipif(os.name == "nt", reason="uses the permission bits of Linux and macOS")
@pytest.mark.parametrize("umask", [0, 0o002, 0o022, 0o077])
def test_an_installed_program_is_closed_to_others_and_checked_like_an_own_one(tmp_path, monkeypatch, umask):
    os.umask(umask)
    list_accounts(monkeypatch, tmp_path, members=["someone"])
    extras = extras_on(tmp_path)
    extras.install("extra-1", True)
    entry = extras.catalogue["extra-1"]
    assert extras.problem_with(entry) == ""
    assert {path.stat().st_mode & 0o777 for path in (extras.folder, extras.folder.parent)} == {0o755 & ~umask}
    extras.server_of(entry).chmod(0o777)
    assert "others can write to" in extras.problem_with(entry)


def test_removed_files_send_the_model_back(tmp_path):
    pool, _ = pool_with(tmp_path)
    pool.extras.use("extra-1", pool.store.get(MODEL))
    (folder_of(pool.extras.catalogue["extra-1"], pool.extras.folder) / SERVER).unlink()
    assert load(pool).plan.runtime_name == "default" and went_back(pool) == {MODEL: "its files are missing"}
    pool.shutdown()


def test_switching_it_off_sends_every_model_back_without_forgetting_the_choice(tmp_path):
    pool, _ = pool_with(tmp_path)
    pool.extras.use("extra-1", pool.store.get(MODEL))
    pool.extras.is_on = False
    assert load(pool).plan.runtime_name == "default" and pool.extras.choices[MODEL]["runtime"] == "extra-1"
    pool.shutdown()


@pytest.mark.parametrize("prepare, message", [
    (lambda pool: None, "not installed"),
    (lambda pool: pool.extras.catalogue.update({"extra-1": installable(launch=None)}), "does not know how to start"),
    (lambda pool: pool.extras.catalogue.update({"extra-1": installable(requirements=[BIG_NEED])}), "needs 64 GB"),
    (lambda pool: setattr(pool.extras, "taken_names", {"extra-1"}), "named_runtimes"),
])
def test_a_runtime_that_cannot_work_cannot_be_picked(tmp_path, prepare, message):
    pool, _ = pool_with(tmp_path, install=False)
    prepare(pool)
    assert message in str(refused(lambda: pool.extras.use("extra-1", pool.store.get(MODEL)))) and pool.extras.choices == {}


def test_only_plain_chat_models_can_be_picked_for(tmp_path):
    pool, _ = pool_with(tmp_path)
    with_images = replace(pool.store.get(MODEL), projector_path=tmp_path / "projector")
    assert "normal runtime" in str(refused(lambda: pool.extras.use("extra-1", with_images)))
    assert "normal runtime" in str(refused(lambda: pool.extras.use("extra-1", SimpleNamespace(name="remote/other"))))


@pytest.mark.parametrize("text", ["{", "[]", '{"models": []}', '{"models": {"qwen3:14b": {"runtime": 1}}}'])
def test_a_broken_choices_file_leaves_every_model_on_the_normal_runtime(tmp_path, text):
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / CHOICES_FILE).write_text(text)
    assert extras_on(tmp_path).choices == {}


@pytest.fixture
def engine(tmp_path):
    running = RunningEngine(tmp_path, CHAT, **{key: value for key, value in settings(tmp_path).items() if key != "state_dir"})
    running.engine.pool.extras = extras_on(tmp_path)
    yield running
    running.close()


def change(engine, **body):
    return http_json(f"{engine.url}/api/extra-runtimes", body)


def test_the_list_the_question_and_the_choice_go_through_the_api(engine):
    listing = http_json(f"{engine.url}/api/extra-runtimes")
    assert listing["runtimes"][0]["id"] == "extra-1" and listing["best_pick"]["id"] == "extra-1"
    assert change(engine, action="check") == listing
    status, asked = error_of(lambda: change(engine, action="install", id="extra-1"))
    assert status == 428 and "MIT" in asked["error"]
    assert change(engine, action="install", id="extra-1", agreed=True)["installed"]
    assert change(engine, action="use", id="extra-1", model=MODEL)["runtime"] == "extra-1"
    chat = {"model": MODEL, "stream": False, "messages": [{"role": "user", "content": "hi"}]}
    assert http_json(f"{engine.url}/api/chat", chat)["message"]["content"] == "ok"
    assert http_json(f"{engine.url}/api/ps")["models"][0]["runtime"] == "extra-1"
    assert change(engine, action="normal", model=MODEL)["runtime"] == "normal"
    assert error_of(lambda: change(engine, action="remove"))[0] == 400
    assert error_of(lambda: change(engine, action="install", id="extra-9", agreed=True))[0] == 404


def test_another_machine_may_look_but_not_change_anything(engine, monkeypatch):
    monkeypatch.setattr("arty_engine.server.is_this_machine", lambda address: False)
    for action in ("check", "install", "use", "normal"):
        assert error_of(lambda: change(engine, action=action, id="extra-1", model=MODEL, agreed=True))[0] == 403
    assert http_json(f"{engine.url}/api/extra-runtimes")["runtimes"][0]["installed"] is False


def test_only_this_machine_may_change_anything(engine, monkeypatch):
    monkeypatch.setattr("arty_engine.server.came_through_a_proxy", lambda headers: True)
    assert error_of(lambda: change(engine, action="install", id="extra-1", agreed=True))[0] == 403
    assert http_json(f"{engine.url}/api/extra-runtimes")["runtimes"][0]["installed"] is False


@pytest.mark.parametrize("dies", [True, False], ids=["dies", "hangs up"])
def test_a_runtime_that_stops_answering_during_a_chat_is_replaced_and_the_chat_is_answered(engine, monkeypatch, dies):
    monkeypatch.setattr(runner, "DEATH_WAIT_SECONDS", 0)
    change(engine, action="install", id="extra-1", agreed=True)
    change(engine, action="use", id="extra-1", model=MODEL)
    asked = []

    def reply(body):
        asked.append(body)
        process = engine.launcher.launched[-1]
        if len(asked) != 2:
            return ANSWER
        if dies:
            process.returncode = 1
        raise ConnectionAbortedError
    engine.launcher.replies["/v1/chat/completions"] = reply
    chat = {"model": MODEL, "stream": False, "messages": [{"role": "user", "content": "hi"}]}
    assert http_json(f"{engine.url}/api/chat", chat)["message"]["content"] == "ok"
    assert [is_extra_launch(process.arguments) for process in engine.launcher.launched] == [True, False]
    assert "stopped answering" in went_back(engine.engine.pool)[MODEL]


@pytest.mark.parametrize("route, body", [
    ("/api/generate", {"prompt": "x", "raw": True, "stream": False}), ("/api/generate", {"prompt": "x", "raw": True}),
    ("/api/generate", {"prompt": "x", "suffix": "y", "stream": False}),
    ("/api/chat", {"messages": [{"role": "user", "content": "x"}], "_debug_render_only": True}),
    ("/v1/completions", {"prompt": "x"}), ("/completion", {"prompt": "x"}), ("/infill", {"input_prefix": "x"}),
    ("/tokenize", {"content": "x"}), ("/v1/responses", {"input": "x"}),
])
def test_a_request_that_is_no_chat_is_refused_on_an_extra_runtime_and_not_sent_to_it(engine, route, body):
    change(engine, action="install", id="extra-1", agreed=True)
    change(engine, action="use", id="extra-1", model=MODEL)
    status, answer = error_of(lambda: http_json(f"{engine.url}{route}", {"model": MODEL, **body}))
    assert status == 501 and "only answers chats" in json.dumps(answer)
    assert {request["path"] for request in engine.launcher.launched[-1].server.requests} == {"/v1/chat/completions"}
    assert went_back(engine.engine.pool) == {}


def config_file(tmp_path, **changes):
    path = tmp_path / "engine.json"
    path.write_text(json.dumps(settings(tmp_path, **changes)))
    return str(path)


def test_the_command_lists_and_asks_before_it_installs(tmp_path, monkeypatch, capsys):
    served = Served(ARCHIVE)
    monkeypatch.setattr(extrascommand, "ExtraRuntimes", lambda config: ExtraRuntimes(
        config, {"extra-1": installable(), "extra-2": installable(2, requirements=[BIG_NEED])}, lambda folder: machine(), tuple, served))
    command = ["--config", config_file(tmp_path)]
    assert extrascommand.main(command) == 0
    shown = capsys.readouterr().out
    assert "cannot be picked: needs 64 GB of memory, you have 31 GB" in shown and "best pick: extra-1" in shown
    monkeypatch.setattr("builtins.input", lambda question: "")
    assert extrascommand.main([*command, "install", "extra-1"]) == 1 and served.asked == []
    printed = capsys.readouterr()
    assert "under the MIT licence" in printed.out and "nothing was downloaded" in printed.err
    monkeypatch.setattr("builtins.input", lambda question: "y")
    assert extrascommand.main([*command, "install", "extra-1"]) == 0 and len(served.asked) == 1


def test_the_command_picks_a_runtime_through_the_running_engine(engine, tmp_path, capsys):
    change(engine, action="install", id="extra-1", agreed=True)
    command = ["--config", config_file(tmp_path), "--engine", engine.url]
    assert extrascommand.main([*command, "use", "extra-1", MODEL]) == 0
    assert engine.engine.pool.extras.choices[MODEL]["runtime"] == "extra-1"
    assert extrascommand.main([*command, "normal", MODEL]) == 0 and engine.engine.pool.extras.choices == {}
    assert extrascommand.main([*command, "use", "extra-9", MODEL]) == 1 and "extra-9" in capsys.readouterr().err


def test_the_installer_itself_refuses_a_package_without_a_checksum(tmp_path):
    entry, served = installable(packages=[package_of(ARCHIVE, sha256="")]), Served(ARCHIVE)
    with pytest.raises(RuntimeInstallError, match="no pinned version and checksum"):
        install(entry, entry.packages[0], tmp_path / "extra", served)
    assert served.asked == []


def test_a_failure_is_noted_once_and_only_for_the_runtime_that_failed(tmp_path, caplog):
    pool, _ = pool_with(tmp_path)
    pool.extras.use("extra-1", pool.store.get(MODEL))
    pool.extras.go_back(MODEL, "extra-2", "an older load failed", pool.resolve_name)
    assert went_back(pool) == {}
    pool.extras.go_back(MODEL, "extra-1", "first", pool.resolve_name)
    pool.extras.go_back(MODEL, "extra-1", "second", pool.resolve_name)
    assert went_back(pool) == {MODEL: "first"} and caplog.text.count("went back to the normal runtime") == 1


def test_a_runtime_stopped_with_the_engine_is_not_blamed(tmp_path):
    pool, _ = pool_with(tmp_path)
    pool.extras.use("extra-1", pool.store.get(MODEL))
    running = load(pool)
    pool.shutdown()
    assert pool.drop_if_dead(running) and went_back(pool) == {}


def test_only_one_runtime_is_installed_at_a_time(tmp_path):
    first_is_downloading, may_finish = threading.Event(), threading.Event()
    served = Served(ARCHIVE)

    def slow(url):
        first_is_downloading.set()
        assert may_finish.wait(30)
        return served(url)
    extras = extras_on(tmp_path, installable(1), installable(2), served=slow)
    first = threading.Thread(target=extras.install, args=("extra-1", True))
    first.start()
    assert first_is_downloading.wait(30)
    second = []
    trying = threading.Thread(target=lambda: second.append(refused(lambda: extras.install("extra-2", True))))
    trying.start()
    trying.join(5)
    may_finish.set()
    first.join(30)
    trying.join(30)
    assert second and second[0].status == 409 and "another extra runtime is being installed" in str(second[0])
    assert len(served.asked) == 1 and extras.is_installed(extras.catalogue["extra-1"])
    assert extras.install("extra-2", True)["installed"]


def test_a_disk_without_room_for_the_download_refuses_before_it_starts(tmp_path, monkeypatch):
    extras = extras_on(tmp_path)
    monkeypatch.setattr(extras_module, "free_disk_mb", lambda folder: 0)
    assert refused(lambda: extras.install("extra-1", True)).status == 507 and extras.opener.asked == []


def test_an_extra_runtime_hears_every_card_choice_of_the_owner():
    chosen = dict.fromkeys(wsl.CARD_CHOICE_VARIABLES, "1")
    assert extras_module.needed_environment({**chosen, "SECRET": "x"}) == chosen
