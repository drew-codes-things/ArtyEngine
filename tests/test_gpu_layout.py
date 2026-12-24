import copy
import json

import pytest

from arty_engine import cli, store
from arty_engine.autoctx import usable_mb
from arty_engine.cards import suggested_split_mode
from arty_engine.gpu import Card, CardLink, GpuMemory
from arty_engine.layout import Need, placements
from arty_engine.runner import RunnerPool
from arty_engine.config import Config
from engine_harness import RunningEngine, http_json

BIG, SMALL = "GPU-aaaa-1111", "GPU-bbbb-2222"
OVERHEAD_MB = 100
ROOM = {BIG: 20000, SMALL: 10000}
CARD_VARIABLES = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")


@pytest.fixture(autouse=True)
def a_plain_machine(monkeypatch):
    monkeypatch.setattr(store, "sync_folder", lambda folder: None)
    for name in CARD_VARIABLES:
        monkeypatch.delenv(name, raising=False)


def two_cards(big_mb=24576, small_mb=12288):
    return [Card(BIG, "Big Card", GpuMemory(big_mb, 0)), Card(SMALL, "Small Card", GpuMemory(small_mb, 0))]


def chosen(*needs, room=ROOM):
    return {placed.need.model: placed.gpu for placed in placements(list(needs), room, OVERHEAD_MB)}


@pytest.fixture
def engine_for(tmp_path):
    started = []

    def start(cards, **settings):
        running = RunningEngine(tmp_path / f"engine{len(started)}", {}, **settings)
        started.append(running)
        running.engine.pool.cards = cards
        return running
    yield start
    for running in started:
        running.close()


def suggestion(running):
    return http_json(f"{running.url}/api/gpu-layout")


def by_model(answer):
    return {entry["model"]: entry for entry in answer["models"]}


def test_each_model_goes_to_the_smallest_room_that_holds_it():
    assert chosen(Need("large", 15000), Need("middle", 9000), Need("tiny", 900)) == {"large": BIG, "middle": SMALL, "tiny": SMALL}


def test_a_model_exactly_as_large_as_a_card_s_room_fits_and_one_more_does_not():
    assert chosen(Need("exact", 10000)) == {"exact": SMALL}
    assert chosen(Need("over", 10001)) == {"over": BIG}


def test_the_main_model_and_configured_models_claim_their_card_before_larger_ones():
    placed = placements([Need("large", 19000), Need("configured", 9500, is_configured=True), Need("main", 9000, is_main=True)],
                        ROOM, OVERHEAD_MB)
    assert [(item.need.model, item.gpu) for item in placed] == [("main", SMALL), ("configured", BIG), ("large", BIG)]
    assert "takes turns" in placed[2].why and "takes turns" not in placed[1].why


def test_models_that_take_turns_are_spread_over_the_cards():
    room = {BIG: 10000, SMALL: 10000}
    assert set(chosen(*(Need(name, 9000) for name in "abcd"), room=room).values()) == {BIG, SMALL}
    assert list(chosen(*(Need(name, 9000) for name in "abcd"), room=room).values()).count(BIG) == 2


def test_a_model_too_large_for_one_card_is_split_by_the_room_of_each():
    assert chosen(Need("huge", 29900)) == {"huge": [{"id": BIG, "weight": 20000}, {"id": SMALL, "weight": 10000}]}
    assert chosen(Need("too huge", 29901)) == {"too huge": "auto"}


def test_a_split_uses_no_more_cards_than_it_needs():
    room = {**ROOM, "GPU-cccc-3333": 9000}
    assert [share["id"] for share in chosen(Need("huge", 25000), room=room)["huge"]] == [BIG, SMALL]


def test_a_split_takes_its_share_of_the_room_left_on_each_card():
    needs = [Need("main", 29900, is_main=True), Need("small", 9000)]
    placed = placements(needs, ROOM, OVERHEAD_MB)
    assert [share["id"] for share in placed[0].gpu] == [BIG, SMALL]
    assert "takes turns" in placed[1].why


def test_a_model_with_an_obstacle_stays_on_auto_and_says_why():
    placed, = placements([Need("model", obstacle="a reason")], ROOM, OVERHEAD_MB)
    assert (placed.gpu, placed.why) == ("auto", "a reason")


def test_the_engine_suggests_settings_its_own_config_accepts_and_loads_nothing(engine_for):
    running = engine_for(two_cards)
    answer = suggestion(running)
    assert [card["id"] for card in answer["cards"]] == [BIG, SMALL] and answer["note"] == ""
    entry = by_model(answer)["qwen3:14b"]
    pool = running.engine.pool
    model = pool.store.get("qwen3:14b")
    assert entry["needed_mb"] == pool.full_estimate_mb(pool.plan(model, pool.config.default_ctx))
    assert (entry["context_length"], entry["now"], entry["gpu"]) == (pool.config.default_ctx, "auto", SMALL)
    assert answer["suggested_vram_budget_mb"] == usable_mb(24576) + usable_mb(12288)
    Config(model_settings=answer["model_settings"])
    assert answer["model_settings"]["qwen3:14b"] == {"gpu": SMALL} and running.launcher.launched == []


def test_the_suggestion_does_not_depend_on_what_fills_the_cards_now(engine_for):
    running = engine_for(two_cards)
    empty = suggestion(running)
    running.engine.pool.cards = lambda: [Card(card.id, card.name, GpuMemory(card.memory.total_mb, card.memory.total_mb))
                                         for card in two_cards()]
    full = suggestion(running)
    assert full["model_settings"] == empty["model_settings"] != {}
    assert full["suggested_vram_budget_mb"] == empty["suggested_vram_budget_mb"]


def test_the_suggestion_leaves_the_running_config_as_it_was(engine_for):
    running = engine_for(two_cards, model_settings={"qwen3:14b": {"parallel": 1}})
    before = copy.deepcopy(running.engine.pool.config), copy.deepcopy(running.engine.config)
    assert suggestion(running)["model_settings"]["qwen3:14b"] == {"gpu": SMALL}
    assert (running.engine.pool.config, running.engine.config) == before


def test_a_suggested_split_loads_without_unloading_on_the_cards_it_was_made_for(engine_for):
    running = engine_for(two_cards, vram_budget_mb=100_000)
    needed = by_model(suggestion(running))["qwen3:14b"]["needed_mb"]
    cards = two_cards(needed * 3 // 4 + 512, needed // 2 + 512)
    running.engine.pool.cards = lambda: cards
    choice = suggestion(running)["model_settings"]["qwen3:14b"]["gpu"]
    assert [share["id"] for share in choice] == [BIG, SMALL]
    pool = running.engine.pool
    pool.config.model_settings = {"qwen3:14b": {"gpu": choice}}
    pool.config.auto_ctx = False
    assert pool.warm_load(pool.store.get("qwen3:14b")) == "loaded"


def test_models_laid_out_another_way_are_left_alone(engine_for):
    settings = {"qwen3:14b": {"main_gpu": 1}, "untemplated": {"gpu_layers": 3}, "looker:9b": {"rpc": "always"}}
    answer = suggestion(engine_for(two_cards, model_settings=settings, rpc_workers=["192.0.2.16:50052"]))
    models = by_model(answer)
    assert "main_gpu in model_settings" in models["qwen3:14b"]["why"]
    assert "on the processor" in models["untemplated:latest"]["why"]
    assert "rpc workers" in models["looker:9b"]["why"]
    assert not {"qwen3:14b", "untemplated:latest", "looker:9b"} & set(answer["model_settings"])


def test_a_model_whose_need_cannot_be_read_does_not_stop_the_others(engine_for, monkeypatch):
    running = engine_for(two_cards)
    estimate = RunnerPool.full_estimate_mb

    def broken_for_one(pool, plan):
        if plan.model.name == "qwen3:14b":
            raise OSError("gone")
        return estimate(pool, plan)
    monkeypatch.setattr(RunnerPool, "full_estimate_mb", broken_for_one)
    models = by_model(suggestion(running))
    assert "could not be worked out" in models["qwen3:14b"]["why"] and models["untemplated:latest"]["gpu"] == SMALL


@pytest.mark.parametrize("cards, settings, words", [
    (lambda: two_cards()[:1], {}, "fewer than two cards"),
    (list, {}, "fewer than two cards"),
    (lambda: [two_cards()[0], Card(SMALL, "Unreadable", None)], {}, "fewer than two cards"),
    (two_cards, {"gpu_backend": "vulkan"}, "vulkan backend cannot keep"),
])
def test_without_two_usable_cards_nothing_is_suggested(engine_for, cards, settings, words):
    answer = suggestion(engine_for(cards, **settings))
    assert words in answer["note"] and answer["model_settings"] == {} and answer["models"] == []


def test_the_command_prints_the_cards_and_the_settings_to_add(engine_for, capsys):
    running = engine_for(two_cards)
    assert cli.run(["gpu-layout", "--engine", running.url]) == 0
    printed = capsys.readouterr().out
    assert f"{BIG}  Big Card, 24576 MiB free of 24576 MiB" in printed
    assert json.loads(printed[printed.index("{"):])["model_settings"]["qwen3:14b"] == {"gpu": SMALL}
    assert cli.run(["gpu-layout", "--json", "--engine", running.url]) == 0
    assert json.loads(capsys.readouterr().out) == suggestion(running)


def test_the_command_says_why_there_is_nothing_to_suggest(engine_for, capsys):
    running = engine_for(lambda: two_cards()[:1])
    assert cli.run(["gpu-layout", "--engine", running.url]) == 0
    assert "no layout is suggested: fewer than two cards" in capsys.readouterr().out


def test_the_command_fails_clearly_when_no_engine_answers(capsys):
    assert cli.run(["gpu-layout", "--engine", "http://127.0.0.1:9"]) == 1
    assert "couldn't reach the engine" in capsys.readouterr().err


FAST, SLOW = CardLink(4, 16), CardLink(4, 4)
SHORT_CONTEXT, LONG_CONTEXT = 32768, 32769


def twins(total_mb=24576):
    return [Card(card_id, "Twin Card", GpuMemory(total_mb, 0)) for card_id in (BIG, SMALL)]


@pytest.mark.parametrize("cards, links, context, refusal, expected, words", [
    (twins(), {BIG: FAST, SMALL: FAST}, SHORT_CONTEXT, "", "tensor", "PCIe 4 x16"),
    (twins(), {BIG: FAST, SMALL: CardLink(3, 16)}, SHORT_CONTEXT, "", "tensor", "PCIe 3 x16"),
    (twins(), {BIG: FAST, SMALL: CardLink(3, 8)}, SHORT_CONTEXT, "", "layer", "slow (PCIe 3 x8)"),
    (twins(), {BIG: FAST, SMALL: SLOW}, SHORT_CONTEXT, "", "layer", "slow (PCIe 4 x4)"),
    (twins(), {BIG: FAST}, SHORT_CONTEXT, "", "layer", "unknown"),
    (two_cards(), {BIG: FAST, SMALL: FAST}, SHORT_CONTEXT, "", "layer", "not alike"),
    (twins(), {BIG: FAST, SMALL: FAST}, LONG_CONTEXT, "", "layer", "very long prompts"),
    (twins(), {BIG: FAST, SMALL: FAST}, SHORT_CONTEXT, "a refusal", "layer", "a refusal"),
])
def test_the_kind_of_split_follows_the_cards_their_links_and_the_context(cards, links, context, refusal, expected, words):
    mode, why = suggested_split_mode(cards, links, context, refusal)
    assert mode == expected and words in why


def split_over_twins(engine_for, links):
    running = engine_for(two_cards, vram_budget_mb=100_000)
    needed = by_model(suggestion(running))["qwen3:14b"]["needed_mb"]
    running.engine.pool.cards = lambda: twins(needed * 3 // 4 + 512)
    running.engine.pool.card_links = lambda: links
    return running


def test_a_split_inside_each_layer_is_suggested_in_one_line_with_settings_that_load(engine_for, capsys):
    running = split_over_twins(engine_for, {BIG: FAST, SMALL: FAST})
    pool = running.engine.pool
    settings = suggestion(running)["model_settings"]["qwen3:14b"]
    assert settings["split_mode"] == "tensor" and len(settings["gpu"]) == 2
    assert cli.run(["gpu-layout", "--engine", running.url]) == 0
    line, = [line for line in capsys.readouterr().out.splitlines() if line.startswith("  qwen3:14b")]
    assert "split over" in line and "inside each layer because the cards are alike" in line
    assert "not tried on two real cards" in line
    Config(model_settings={"qwen3:14b": settings})
    pool.config.model_settings, pool.config.auto_ctx = {"qwen3:14b": settings}, False
    assert suggestion(running)["model_settings"]["qwen3:14b"] == settings
    assert pool.warm_load(pool.store.get("qwen3:14b")) == "loaded"
    arguments = running.launcher.launched[0].arguments
    assert arguments[arguments.index("-sm") + 1] == "tensor" and "-ts" in arguments


def test_an_unknown_link_keeps_the_split_by_layers_and_says_so(engine_for):
    answer = suggestion(split_over_twins(engine_for, {}))
    entry = by_model(answer)["qwen3:14b"]
    assert entry["split_mode"] == "layer" and "by layers because the speed of a card's link is unknown" in entry["why"]
    assert set(answer["model_settings"]["qwen3:14b"]) == {"gpu"}


def test_a_split_this_runtime_refused_is_not_suggested(engine_for, tmp_path):
    running = split_over_twins(engine_for, {BIG: FAST, SMALL: FAST})
    pool = running.engine.pool
    server = tmp_path / "arty-runtime-server"
    server.write_text("runtime")
    pool.config.runner_binary = str(server)
    plan = pool.plan(pool.store.get("qwen3:14b"), 4096)
    pool.refused_splits.note(*pool._split_pair(plan, "tensor"))
    entry = by_model(suggestion(running))["qwen3:14b"]
    assert entry["split_mode"] == "layer" and "cache type q8_0" in entry["why"]


def test_one_card_never_has_its_link_read(engine_for):
    running = engine_for(lambda: two_cards()[:1])
    running.engine.pool.card_links = lambda: pytest.fail("the links were read")
    assert suggestion(running)["models"] == []
