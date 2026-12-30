import json
import logging
import threading

import pytest

from arty_engine import advisor, cardchoices, cli, server, store
from arty_engine.autoctx import usable_mb
from arty_engine.cardchoices import CHOICES_FILE, CardChoices
from arty_engine.config import Config
from arty_engine.gpu import Card, GpuMemory
from arty_engine.layout import need_of
from arty_engine.remote import RemoteModel
from arty_engine.runner import FOREVER, LoadError
from engine_harness import RunningEngine, error_of, http_json
from test_api_keys import KEYS, MANAGER, PLAIN, ask
from test_card_choice import BIG, CARD_VARIABLES, SMALL, a_card, load, make_pool, split, two_cards
from test_draft_pair import compare as compare_pair
from test_draft_pair import load as load_with_pair
from test_draft_pair import pair_pool, uses_the_pair
from test_extras import new_files_are_closed_to_others
from test_formats_advice import LISTING, REPO
from test_guessahead import MODEL, fake_runtimes_that_stop_at_once
from test_runtime_test import EXTRA, RUNTIME, TwoRuntimes, clock, pool_with, went_back
from test_runtime_test import compare as compare_runtimes
from test_runtime_test import load as load_on_a_runtime

__all__ = ["clock", "fake_runtimes_that_stop_at_once", "new_files_are_closed_to_others"]

CHAT = "qwen3:14b"
FIRST = "first:latest"
ROUTE = "/api/model-cards"
SAYS_HI = {"/v1/chat/completions": {"json": {"choices": [{"finish_reason": "stop", "message": {"content": "hi"}}]}}}
OVER_ANY_CONTEXT = 10 ** 6


@pytest.fixture(autouse=True)
def a_plain_machine(monkeypatch):
    monkeypatch.setattr(store, "sync_folder", lambda folder: None)
    for name in CARD_VARIABLES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def engine_for(tmp_path):
    started = []

    def start(cards=two_cards, replies=None, **settings):
        running = RunningEngine(tmp_path, replies or {}, **settings)
        started.append(running)
        running.engine.pool.cards = cards
        return running
    yield start
    for running in started:
        running.close()


def listed(running, model=CHAT) -> dict:
    return next(entry for entry in http_json(running.url + ROUTE)["models"] if entry["model"] == model)


def choose(running, gpu, model=CHAT) -> dict:
    return http_json(running.url + ROUTE, {"model": model, "gpu": gpu})


def refusal(running, body) -> tuple[int, str]:
    status, answer = error_of(lambda: http_json(running.url + ROUTE, body))
    return status, answer["error"]


def chat(running, options) -> None:
    http_json(f"{running.url}/api/chat", {"model": CHAT, "messages": [{"role": "user", "content": "hi"}], "stream": False,
                                          "options": options})


def choose_in(pool, gpu, name=FIRST):
    pool.card_choices.choose(name, gpu, pool.resolve_name)


def total_for(room_mb: int) -> int:
    return next(total for total in range(1, 100_000) if usable_mb(total) == room_mb)


def small_card():
    return [a_card(SMALL, "Small Card", 12288)]


def a_card_without_an_id():
    return [a_card(BIG, "Big Card", 24576), a_card("", "Nameless Card", 12288)]


def test_two_cards_are_listed_with_each_model_its_choice_its_fit_and_the_suggestion(engine_for):
    running = engine_for(model_settings={CHAT: {"gpu": SMALL}})
    answer, layout = http_json(running.url + ROUTE), http_json(f"{running.url}/api/gpu-layout")
    assert answer["cards"] == [
        {"id": BIG, "name": "Big Card", "free_mb": 24576, "total_mb": 24576, "room_mb": usable_mb(24576)},
        {"id": SMALL, "name": "Small Card", "free_mb": 12000, "total_mb": 12288, "room_mb": usable_mb(12288)}]
    assert {entry["model"] for entry in answer["models"]} == {model.name for model in running.engine.listed_models()}
    entry, suggested = listed(running), next(entry for entry in layout["models"] if entry["model"] == CHAT)
    assert (entry["gpu"], entry["set_by"], entry["in_file"], entry["fits"]) == (SMALL, "file", SMALL, True)
    assert entry["suggested"] == {key: suggested[key] for key in ("gpu", "split_mode", "why")}
    assert listed(running, "nomic-embed-text:latest")["set_by"] == "nothing" and running.launcher.launched == []


@pytest.mark.parametrize("cards, ids", [(list, []), (small_card, [SMALL]), (a_card_without_an_id, [BIG, None])])
def test_fewer_than_two_cards_with_an_id_are_listed_without_a_suggestion(engine_for, cards, ids):
    answer = http_json(engine_for(cards).url + ROUTE)
    assert [card["id"] for card in answer["cards"]] == ids and "fewer than two cards" in answer["note"]
    assert answer["models"] and all(entry["suggested"] is None and entry["gpu"] == "auto" for entry in answer["models"])


@pytest.mark.parametrize("gpu, small_mb, fits", [(SMALL, 0, True), (SMALL, -1, False), (BIG, -1, True), (split(1, 1), -1, True)])
def test_a_model_fits_when_its_card_holds_all_it_needs(engine_for, monkeypatch, gpu, small_mb, fits):
    running = engine_for(model_settings={CHAT: {"gpu": gpu}})
    needed = listed(running)["needed_mb"]
    monkeypatch.setattr("arty_engine.layout.usable_mb", lambda total: total)
    running.engine.pool.cards = lambda: [a_card(BIG, "Big Card", 10 * needed), a_card(SMALL, "Small Card", needed + small_mb)]
    entry = listed(running)
    assert entry["fits"] is fits and f"needs {needed + (100 if isinstance(gpu, list) else 0)} MiB" in entry["fits_why"]


@pytest.mark.parametrize("memories, fits", [([], None), ([GpuMemory(12288, 0)], True), ([GpuMemory(600, 0)], False)])
def test_a_model_on_auto_is_judged_by_every_card_the_runtime_can_use(engine_for, memories, fits):
    running = engine_for()
    running.engine.pool.memories = lambda: memories
    assert listed(running)["fits"] is fits


@pytest.mark.parametrize("short_mb, fits", [(0, True), (1, False)])
def test_a_model_on_auto_needs_the_room_kept_free_on_every_card(engine_for, short_mb, fits):
    running = engine_for()
    needed, kept_free = listed(running)["needed_mb"], running.config.load_overhead_mb
    totals = [GpuMemory(total_for(room_mb), 0) for room_mb in (needed, kept_free - short_mb)]
    running.engine.pool.memories = lambda: totals
    entry = listed(running)
    assert entry["fits"] is fits and f"needs {needed + kept_free} MiB" in entry["fits_why"]


def test_a_card_without_readable_memory_leaves_the_fit_unknown(engine_for):
    running = engine_for(lambda: [Card(SMALL, "Small Card", None)], model_settings={CHAT: {"gpu": SMALL}})
    assert (listed(running)["fits"], http_json(running.url + ROUTE)["cards"][0]["room_mb"]) == (None, None)


@pytest.mark.parametrize("in_file, gpu", [({}, SMALL), ({"gpu": SMALL}, BIG), ({"gpu": SMALL}, "auto"), ({"gpu": "auto"}, split())])
def test_a_choice_of_an_app_wins_over_the_file_and_every_list_says_so(engine_for, in_file, gpu):
    running = engine_for(model_settings={CHAT: in_file})
    answer = choose(running, gpu)
    assert (answer["gpu"], answer["set_by"]) == (gpu, "app") and "next load" in answer["when"]
    entry = listed(running)
    assert (entry["gpu"], entry["set_by"], entry["in_file"]) == (gpu, "app", in_file.get("gpu"))
    assert http_json(f"{running.url}/api/status")["model_cards"] == {CHAT: {"gpu": gpu, "set_by": "app", "note": ""}}
    placed = next(entry for entry in http_json(f"{running.url}/api/gpu-layout")["models"] if entry["model"] == CHAT)
    assert (placed["now"], placed["now_set_by"]) == (gpu, "app")
    assert running.engine.config.model_settings == {CHAT: in_file}


@pytest.mark.parametrize("in_file, set_by", [({}, "nothing"), ({"gpu": SMALL}, "file")])
def test_a_model_goes_back_to_the_setting_of_the_file(engine_for, in_file, set_by):
    running = engine_for(model_settings={CHAT: in_file})
    choose(running, BIG)
    answer = choose(running, "file")
    assert (answer["gpu"], answer["set_by"]) == (in_file.get("gpu", "auto"), set_by)
    assert http_json(f"{running.url}/api/status")["model_cards"].get(CHAT, {}).get("set_by", "nothing") == set_by


@pytest.mark.parametrize("gpu", ["0", 0, None, [], [{"id": BIG, "weight": 1}], split(1, 0), split(1, float("nan")),
                                 [{"id": BIG, "weight": 1}, {"id": BIG, "weight": 2}]])
def test_a_wrong_choice_gets_the_sentence_the_file_would_get_and_changes_nothing(engine_for, tmp_path, gpu):
    running = engine_for()
    with pytest.raises(ValueError) as in_file:
        Config(model_settings={CHAT: {"gpu": gpu}})
    assert refusal(running, {"model": CHAT, "gpu": gpu}) == (400, str(in_file.value))
    assert listed(running)["set_by"] == "nothing" and not (tmp_path / "state" / CHOICES_FILE).exists()


def test_a_choice_that_cannot_stand_beside_the_file_s_settings_is_refused(engine_for):
    running = engine_for(model_settings={CHAT: {"main_gpu": 0}})
    status, words = refusal(running, {"model": CHAT, "gpu": SMALL})
    assert status == 400 and "main_gpu cannot be set beside it" in words
    assert choose(running, "auto")["set_by"] == "app"


@pytest.mark.parametrize("cards, present", [(list, "none"), (small_card, "Small Card"), (a_card_without_an_id, "none")])
def test_a_card_that_is_not_there_is_refused_with_the_cards_there_are(engine_for, cards, present):
    wanted = SMALL if cards is a_card_without_an_id else BIG
    status, words = refusal(engine_for(cards), {"model": CHAT, "gpu": wanted})
    present = "Big Card" if cards is a_card_without_an_id else present
    assert status == 409 and f"finds no card {wanted}; cards it can use: {present}" in words


@pytest.mark.parametrize("body, status, words", [
    ({"gpu": SMALL}, 400, "model is required"), ({"model": CHAT}, 400, "gpu is required"),
    ({"model": "missing:1b", "gpu": SMALL}, 404, "not found")])
def test_a_request_that_names_too_little_says_what_is_missing(engine_for, body, status, words):
    answered, sentence = refusal(engine_for(), body)
    assert answered == status and words in sentence


def test_a_choice_outlives_the_engine_and_follows_a_renamed_model(tmp_path):
    pool, _ = make_pool(tmp_path, {})
    choose_in(pool, SMALL)
    pool.shutdown()
    pool, launcher = make_pool(tmp_path, {})
    load(pool, "first")
    assert launcher.environments[0]["CUDA_VISIBLE_DEVICES"] == SMALL
    pool.resolve_name = lambda name: "second:latest" if name == FIRST else name
    assert pool.card_setting("second:latest").gpu == SMALL
    choose_in(pool, BIG, "second:latest")
    assert json.loads((tmp_path / "state" / CHOICES_FILE).read_text()) == {"models": {"second:latest": BIG}}
    pool.shutdown()


@pytest.mark.parametrize("saved", ["", "{", "[]", '{"models": []}', "\udcff", "[" * 100_000])
def test_a_damaged_file_leaves_the_settings_of_the_file_and_can_be_written_again(tmp_path, caplog, saved):
    path = tmp_path / CHOICES_FILE
    path.write_bytes(saved.encode(errors="surrogateescape"))
    choices = CardChoices(path)
    assert choices.over({"gpu": SMALL}, FIRST, str).set_by == "file" and "could not read the cards" in caplog.text
    choices.choose(FIRST, BIG, str)
    assert CardChoices(path).over({"gpu": SMALL}, FIRST, str).gpu == BIG and list(tmp_path.iterdir()) == [path]


def test_only_the_broken_entries_of_the_file_are_left_out(tmp_path):
    path = tmp_path / CHOICES_FILE
    path.write_text(json.dumps({"models": {FIRST: SMALL, "second:latest": "0", "": SMALL, "third:latest": None}}))
    assert CardChoices(path).choices == {FIRST: SMALL}


@pytest.mark.parametrize("saved", [{"first": SMALL}, {"first": SMALL, FIRST: BIG}, {FIRST: BIG, "first": SMALL}])
def test_a_later_choice_counts_over_one_written_by_hand_under_the_short_name(tmp_path, saved):
    path = tmp_path / CHOICES_FILE
    path.write_text(json.dumps({"models": saved}))
    choices = CardChoices(path)
    assert choices.over({}, FIRST, str).gpu == saved.get(FIRST, SMALL)
    choices.choose(FIRST, "auto", str)
    assert choices.over({}, FIRST, str).gpu == "auto" and json.loads(path.read_text()) == {"models": {FIRST: "auto"}}
    choices.forget(FIRST, str)
    assert CardChoices(path).choices == {}


def test_two_choices_at_once_are_both_kept(tmp_path, monkeypatch):
    choices, write = CardChoices(tmp_path / CHOICES_FILE), cardchoices.write_json
    first_is_writing, second_is_done = threading.Event(), threading.Event()

    def slowly(path, value):
        if not first_is_writing.is_set():
            first_is_writing.set()
            second_is_done.wait(0.5)
        write(path, value)

    def choose_second():
        choices.choose("second:latest", BIG, str)
        second_is_done.set()
    monkeypatch.setattr(cardchoices, "write_json", slowly)
    second = threading.Thread(target=choose_second)
    first = threading.Thread(target=choices.choose, args=(FIRST, SMALL, str))
    first.start()
    assert first_is_writing.wait(20)
    second.start()
    first.join(20)
    second.join(20)
    assert choices.choices == CardChoices(choices.path).choices == {FIRST: SMALL, "second:latest": BIG}


def test_a_choice_that_cannot_be_written_down_is_refused_and_does_not_count(engine_for, monkeypatch):
    running = engine_for()
    choose(running, BIG)

    def full_disk(path, value):
        raise OSError("no space left on device")
    monkeypatch.setattr(cardchoices, "write_json", full_disk)
    status, words = refusal(running, {"model": CHAT, "gpu": SMALL})
    assert status == 500 and "no space left" in words and listed(running)["gpu"] == BIG


def test_a_choice_the_file_now_rules_out_is_left_out_and_said_once(tmp_path, caplog):
    pool, launcher = make_pool(tmp_path, {})
    choose_in(pool, SMALL)
    pool.shutdown()
    pool, launcher = make_pool(tmp_path, {"first": {"main_gpu": 0}})
    load(pool, "first")
    setting = pool.card_settings()[FIRST]
    assert (setting.gpu, setting.set_by) == ("auto", "nothing") and "main_gpu cannot be set beside it" in setting.note
    assert "CUDA_VISIBLE_DEVICES" not in launcher.environments[0] and caplog.text.count("chosen in an app is not used") == 1
    pool.shutdown()


@pytest.mark.parametrize("before, after", [({}, SMALL), ({"gpu": BIG}, SMALL), ({}, split()), ({"gpu": split()}, SMALL), ({"gpu": BIG}, "auto")])
def test_a_loaded_model_stays_where_it_is_until_its_next_load(tmp_path, caplog, before, after):
    pool, launcher = make_pool(tmp_path, {"first": before})
    runner = load(pool, "first", None)
    with caplog.at_level(logging.INFO):
        choose_in(pool, after)
        assert load(pool, "first", None) is runner and len(launcher.launched) == 1
        pool.unload(FIRST)
        assert load(pool, "first", None) is not runner
    seen = {"auto": None, SMALL: SMALL}.get(after if isinstance(after, str) else "", f"{BIG},{SMALL}")
    assert launcher.environments[1].get("CUDA_VISIBLE_DEVICES") == seen
    assert f"goes on {'any card' if seen is None else seen.replace(',', ' and ')} (chosen in an app)" in caplog.text
    pool.shutdown()


@pytest.mark.parametrize("options", [{}, {"main_gpu": 0}, {"num_batch": OVER_ANY_CONTEXT}, {"num_ctx": 4096, "main_gpu": 0}])
@pytest.mark.parametrize("before, after", [("auto", SMALL), (SMALL, "auto"), (SMALL, BIG), ("auto", split()), (split(), "auto"),
                                           (split(), SMALL), (SMALL, split()), (split(), split(1, 1))])
def test_the_same_chat_after_a_choice_never_throws_the_loaded_model_out(engine_for, before, after, options):
    running = engine_for(replies=SAYS_HI, model_settings={CHAT: {"gpu": before}}, default_keep_alive="-1")
    chat(running, options)
    assert choose(running, after)["waits_for_next_load"]
    chat(running, options)
    chat(running, options)
    assert len(running.launcher.launched) == 1
    running.engine.pool.unload(CHAT)
    chat(running, options)
    chat(running, options)
    seen = {"auto": None}.get(after, after) if isinstance(after, str) else f"{BIG},{SMALL}"
    assert [environment.get("CUDA_VISIBLE_DEVICES") for environment in running.launcher.environments[1:]] == [seen]


def test_a_batch_over_the_context_never_throws_the_loaded_model_out_when_the_new_card_is_tight(engine_for):
    running = engine_for(lambda: [a_card(BIG, "Big Card", 24576), a_card(SMALL, "Small Card", 4000)], SAYS_HI,
                         model_settings={CHAT: {"gpu": BIG}}, default_keep_alive="-1")
    chat(running, {"num_batch": OVER_ANY_CONTEXT})
    choose(running, SMALL)
    chat(running, {"num_batch": OVER_ANY_CONTEXT})
    assert len(running.launcher.launched) == 1
    running.engine.pool.unload(CHAT)
    chat(running, {"num_batch": OVER_ANY_CONTEXT})
    batches = [process.arguments[process.arguments.index("-b") + 1] for process in running.launcher.launched]
    assert int(batches[1]) < int(batches[0])


def test_a_chat_that_needs_another_start_loads_once_on_the_new_card(engine_for):
    running = engine_for(replies=SAYS_HI, default_keep_alive="-1")
    chat(running, {})
    choose(running, SMALL)
    chat(running, {"main_gpu": 0})
    chat(running, {"main_gpu": 0})
    assert [environment.get("CUDA_VISIBLE_DEVICES") for environment in running.launcher.environments] == [None, SMALL]


def test_a_model_another_request_loaded_before_the_choice_is_kept_by_one_that_waited(tmp_path):
    pool, launcher = make_pool(tmp_path, {})
    choose_in(pool, SMALL)
    learn, earlier = pool._learn_expert_cache_if_used, []

    def loaded_meanwhile(*arguments):
        if not earlier:
            earlier.append(None)
            pool.card_choices.forget(FIRST, pool.resolve_name)
            earlier.append(load(pool, "first", None))
            choose_in(pool, SMALL)
        return learn(*arguments)
    pool._learn_expert_cache_if_used = loaded_meanwhile
    assert load(pool, "first", None) is earlier[1] and len(launcher.launched) == 1
    pool.shutdown()


def test_a_model_loaded_with_other_options_on_its_new_card_is_sized_for_that_card(tmp_path):
    pool, _ = make_pool(tmp_path, {"first": {"gpu": BIG}})
    assert load(pool, "first", None).plan.ctx_free_mb == 24576
    choose_in(pool, SMALL)
    assert load(pool, "first", None, load_options={"batch": 256}).plan.ctx_free_mb == 12000
    pool.shutdown()


def test_the_log_names_no_card_for_a_model_nobody_put_on_one(tmp_path, caplog):
    pool, _ = make_pool(tmp_path, {"second": {"gpu": SMALL}})
    with caplog.at_level(logging.INFO):
        load(pool, "first")
        load(pool, "second", cpu_only=True)
        assert "goes on" not in caplog.text
        load(pool, "second")
    assert f"second:latest goes on {SMALL} (gpu in model_settings)" in caplog.text
    pool.shutdown()


def test_an_answer_under_way_is_finished_where_it_is(engine_for):
    started, may_finish, answers = threading.Event(), threading.Event(), []

    def slow(body):
        started.set()
        may_finish.wait(20)
        return {"json": {"choices": [{"finish_reason": "stop", "message": {"content": "hi"}}]}}
    running = engine_for(replies={"/v1/chat/completions": slow}, default_keep_alive="-1")
    chat = {"model": CHAT, "messages": [{"role": "user", "content": "hi"}], "stream": False}
    asking = threading.Thread(target=lambda: answers.append(http_json(f"{running.url}/api/chat", chat)))
    asking.start()
    try:
        assert started.wait(20)
        answer = choose(running, SMALL)
        assert answer["waits_for_next_load"] and "stays where it is" in answer["when"] and listed(running)["waits_for_next_load"]
    finally:
        may_finish.set()
        asking.join(20)
    assert answers[0]["message"]["content"] == "hi" and len(running.launcher.launched) == 1
    assert choose(running, "file")["waits_for_next_load"] is False


def test_a_choice_made_while_a_load_waits_its_turn_counts_for_that_load(tmp_path):
    pool, launcher = make_pool(tmp_path, {})
    learn = pool._learn_expert_cache_if_used

    def chosen_meanwhile(*arguments):
        choose_in(pool, SMALL)
        return learn(*arguments)
    pool._learn_expert_cache_if_used = chosen_meanwhile
    load(pool, "first")
    assert launcher.environments[0]["CUDA_VISIBLE_DEVICES"] == SMALL
    pool.shutdown()


def test_a_chosen_card_that_is_gone_is_a_clear_error_and_another_can_be_chosen(engine_for):
    running = engine_for()
    choose(running, BIG)
    running.engine.pool.cards = small_card
    pool = running.engine.pool
    with pytest.raises(LoadError, match=rf"\(chosen in an app\), but the engine finds no card {BIG}; cards it can use: Small Card"):
        pool.acquire(pool.store.get(CHAT), None)
    entry = listed(running)
    assert entry["gpu"] == BIG and entry["fits"] is False and f"no card {BIG}" in entry["fits_why"]
    choose(running, SMALL)
    runner, _ = pool.acquire(pool.store.get(CHAT), None)
    pool.release(runner, FOREVER)
    assert running.launcher.environments[-1]["CUDA_VISIBLE_DEVICES"] == SMALL


def test_an_auto_model_beside_a_model_an_app_put_on_a_card_notes_the_cards_at_its_launch(tmp_path):
    pool, _ = make_pool(tmp_path, {})
    choose_in(pool, SMALL)
    assert load(pool, "second").cards_at_launch == two_cards()
    pool.shutdown()


@pytest.mark.parametrize("body", [None, {"model": CHAT, "gpu": SMALL}])
def test_a_key_without_manage_learns_and_changes_nothing(engine_for, body):
    running = engine_for(api_keys=KEYS)
    status, answer = ask(running, ROUTE, PLAIN, body)
    assert status == 403 and "needs a key with manage" in answer["error"] and "GPU-" not in json.dumps(answer)
    assert ask(running, ROUTE, "", body)[0] == 401 and running.engine.pool.card_choices.choices == {}
    assert "model_cards" not in ask(running, "/api/status", PLAIN)[1]
    assert ask(running, ROUTE, MANAGER, body)[0] == 200 and "model_cards" in ask(running, "/api/status", MANAGER)[1]


@pytest.mark.parametrize("elsewhere", [{"X-Forwarded-For": "192.0.2.7"}, {}])
def test_a_card_is_only_chosen_from_the_engine_s_own_machine(engine_for, monkeypatch, elsewhere):
    running = engine_for(api_keys=KEYS)
    if not elsewhere:
        monkeypatch.setattr(server, "is_this_machine", lambda address: False)
    headers = {"Authorization": f"Bearer {MANAGER}", **elsewhere}
    status, answer = ask(running, ROUTE, body={"model": CHAT, "gpu": SMALL}, headers=headers)
    assert status == 403 and "own machine" in answer["error"] and running.engine.pool.card_choices.choices == {}


def test_a_model_on_a_remote_server_gets_no_card(engine_for):
    running = engine_for()
    running.engine.remotes.model = lambda name: RemoteModel(name=name, remote="far", upstream="small", capabilities=[])
    status, words = refusal(running, {"model": "remote/far/small", "gpu": SMALL})
    assert status == 400 and "remote server" in words and running.engine.pool.card_choices.choices == {}


def test_the_advice_counts_the_card_an_app_chose(engine_for, monkeypatch):
    running = engine_for(lambda: [a_card(BIG, "Big Card", 24576), a_card(SMALL, "Small Card", 9000)])
    monkeypatch.setattr(advisor, "repo_of", lambda engine, name: advisor.parse_name(f"hf.co/{REPO}"))
    monkeypatch.setattr(advisor, "listed_files", lambda engine, repo: LISTING)

    def recommended() -> str:
        return http_json(f"{running.url}/api/formats", {"model": CHAT, "num_ctx": 2048})["recommended"]["format"]
    choose(running, BIG)
    assert recommended() == "Q8_0"
    choose(running, SMALL)
    assert recommended() == "Q4_K_M"


@pytest.mark.usefixtures("fake_runtimes_that_stop_at_once")
def test_another_card_makes_a_measured_pair_void(tmp_path):
    pool, _ = pair_pool(tmp_path)
    pool.cards = two_cards
    compare_pair(pool)
    assert uses_the_pair(load_with_pair(pool))
    choose_in(pool, SMALL, MODEL)
    runner = load_with_pair(pool)
    assert not uses_the_pair(runner) and "void because the card" in runner.plan.guess.why
    pool.card_choices.forget(MODEL, pool.resolve_name)
    assert uses_the_pair(load_with_pair(pool))


@pytest.mark.usefixtures("fake_runtimes_that_stop_at_once", "new_files_are_closed_to_others")
def test_another_card_sends_a_model_back_from_its_extra_runtime(tmp_path, clock):
    pool = pool_with(tmp_path, TwoRuntimes(clock))
    pool.cards = two_cards
    compare_runtimes(pool)
    assert load_on_a_runtime(pool) == RUNTIME
    choose_in(pool, SMALL, MODEL)
    assert load_on_a_runtime(pool) == "default" and "void because the card" in went_back(pool)[MODEL]


@pytest.mark.usefixtures("fake_runtimes_that_stop_at_once", "new_files_are_closed_to_others")
def test_listing_the_cards_after_a_choice_leaves_what_was_measured(tmp_path, clock):
    pool = pool_with(tmp_path, TwoRuntimes(clock))
    pool.cards = two_cards
    compare_runtimes(pool)
    choose_in(pool, SMALL, MODEL)
    assert need_of(pool, pool.store.get(MODEL)).now == SMALL
    pool.card_choices.forget(MODEL, pool.resolve_name)
    assert load_on_a_runtime(pool) == RUNTIME


@pytest.mark.usefixtures("fake_runtimes_that_stop_at_once", "new_files_are_closed_to_others")
def test_a_model_set_back_to_its_card_uses_its_extra_runtime_again(tmp_path, clock):
    pool = pool_with(tmp_path, TwoRuntimes(clock))
    pool.cards = two_cards
    compare_runtimes(pool)
    choose_in(pool, SMALL, MODEL)
    assert [load_on_a_runtime(pool), load_on_a_runtime(pool)] == ["default", "default"] and MODEL in went_back(pool)
    pool = pool_with(tmp_path, TwoRuntimes(clock))
    pool.cards = two_cards
    assert load_on_a_runtime(pool) == "default"
    pool.card_choices.forget(MODEL, pool.resolve_name)
    assert load_on_a_runtime(pool) == RUNTIME and went_back(pool) == {}


@pytest.mark.usefixtures("fake_runtimes_that_stop_at_once", "new_files_are_closed_to_others")
def test_an_extra_runtime_that_fails_after_the_card_is_back_is_not_tried_again(tmp_path, clock):
    launcher = TwoRuntimes(clock)
    pool = pool_with(tmp_path, launcher)
    pool.cards = two_cards
    compare_runtimes(pool)
    choose_in(pool, SMALL, MODEL)
    load_on_a_runtime(pool)
    pool.card_choices.forget(MODEL, pool.resolve_name)
    launcher.failing = (EXTRA,)
    launcher.kinds.clear()
    assert [load_on_a_runtime(pool), load_on_a_runtime(pool)] == ["default", "default"]
    assert launcher.kinds.count(EXTRA) == 1 and "void" not in went_back(pool)[MODEL]


@pytest.mark.usefixtures("fake_runtimes_that_stop_at_once", "new_files_are_closed_to_others")
def test_a_changed_driver_keeps_a_measurement_void_when_the_card_is_back(tmp_path, clock):
    pool = pool_with(tmp_path, TwoRuntimes(clock))
    pool.cards = two_cards
    compare_runtimes(pool)
    choose_in(pool, SMALL, MODEL)
    load_on_a_runtime(pool)
    pool.guesses.read_driver = lambda backend: "600.1"
    pool.card_choices.forget(MODEL, pool.resolve_name)
    assert load_on_a_runtime(pool) == "default" and "driver changed" in went_back(pool)[MODEL]


@pytest.mark.usefixtures("fake_runtimes_that_stop_at_once", "new_files_are_closed_to_others")
def test_a_model_loaded_on_its_extra_runtime_stays_there_after_a_choice(tmp_path, clock):
    pool = pool_with(tmp_path, TwoRuntimes(clock))
    pool.cards = two_cards
    compare_runtimes(pool)
    loaded, _ = pool.acquire(pool.store.get(MODEL), None)
    pool.release(loaded, FOREVER)
    choose_in(pool, SMALL, MODEL)
    pool.plan(pool.store.get(MODEL), None)
    again, _ = pool.acquire(pool.store.get(MODEL), None)
    pool.release(again, FOREVER)
    assert again is loaded and loaded.plan.runtime_name == RUNTIME


def test_the_command_lists_and_sets_cards(engine_for, capsys):
    running = engine_for(model_settings={CHAT: {"gpu": BIG}})
    command = ["model-cards", "--engine", running.url]
    assert cli.run([*command, "set", CHAT, SMALL]) == 0
    assert f"{CHAT}: {SMALL} (set by: app); this counts from the next load" in capsys.readouterr().out
    assert cli.run(command) == 0
    printed = capsys.readouterr().out
    assert f"{CHAT}: Small Card {SMALL} (set by: app); fits" in printed and "suggested: " in printed
    assert cli.run([*command, "set", CHAT, "file"]) == 0 and f"{BIG} (set by: file)" in capsys.readouterr().out
    assert cli.run([*command, "--json"]) == 0 and json.loads(capsys.readouterr().out) == http_json(running.url + ROUTE)
    assert cli.run([*command, "set", CHAT, "0"]) == 1 and "card id starting with GPU-" in capsys.readouterr().err


def test_the_command_says_so_without_an_engine_or_a_card(engine_for, capsys):
    assert cli.run(["model-cards", "--engine", "http://127.0.0.1:9"]) == 1 and "couldn't reach" in capsys.readouterr().err
    assert cli.run(["model-cards", "--engine", engine_for(list).url]) == 0
    printed = capsys.readouterr().out
    assert "no card was found" in printed and "no card is suggested: fewer than two" in printed
