import pytest

from arty_engine import store
from arty_engine.backend import Backend
from arty_engine.cards import fractions_by_arguments
from arty_engine.config import Config
from arty_engine.gpu import Card, GpuMemory
from arty_engine.runner import FOREVER, NO_ROOM, RUNTIME_VARIABLE_PREFIX, LoadError, RunnerPool
from arty_engine.store import ModelStore
from engine_harness import RunningEngine, error_of, http_json
from fake_runner import FakeLauncher
from fake_store import QWEN3, add_model

BIG, SMALL = "GPU-aaaa-1111", "GPU-bbbb-2222"
OVERHEAD_MB = 1000
CTX = 4096
WIDE_CTX = 40960
SHORT_OF_THE_LEAST_MB = 100
CARD_VARIABLES = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")


@pytest.fixture(autouse=True)
def folders_that_need_no_sync(monkeypatch):
    monkeypatch.setattr(store, "sync_folder", lambda folder: None)


@pytest.fixture(autouse=True)
def no_card_variables(monkeypatch):
    for name in CARD_VARIABLES:
        monkeypatch.delenv(name, raising=False)


def a_card(card_id, name, total_mb, used_mb=0):
    return Card(card_id, name, GpuMemory(total_mb=total_mb, used_mb=used_mb))


def two_cards():
    return [a_card(BIG, "Big Card", 24576), a_card(SMALL, "Small Card", 12288, 288)]


def split(first=3, second=1):
    return [{"id": BIG, "weight": first}, {"id": SMALL, "weight": second}]


def make_pool(tmp_path, settings, cards=two_cards, backend="cuda", budget=100_000, **config_fields):
    config = Config(store=str(tmp_path / "own"), state_dir=str(tmp_path / "state"), runner_binary="/opt/runtime/server",
                    vram_budget_mb=budget, load_overhead_mb=OVERHEAD_MB, model_settings=settings, **config_fields)
    for name in ("first", "second", "third"):
        add_model(tmp_path / "own", name, "latest", QWEN3, {"blk.0.w": (10, 10)})
    models = ModelStore(config.roots)
    launcher = FakeLauncher()
    pool = RunnerPool(config, models, launcher=launcher, memory=lambda: GpuMemory(24576, 0), ram=lambda: 64000, cards=cards,
                      backend=Backend(backend, "test", "/opt/runtime/server", ()))
    pool.process_memory = pool.process_memory_by_card = dict
    return pool, launcher


def load(pool, name, ctx=CTX, **options):
    runner, _ = pool.acquire(pool.store.get(name), ctx, **options)
    pool.release(runner, FOREVER)
    return runner


def loaded(pool):
    return sorted(runner.name for runner in pool.loaded())


def cards_filled_by(launcher, totals, each_mb):
    def read():
        used = dict.fromkeys(totals, 0)
        for process, environment in zip(launcher.launched, launcher.environments):
            if process.poll() is None:
                used[environment["CUDA_VISIBLE_DEVICES"]] += each_mb
        return [a_card(card_id, "Card", total, used[card_id]) for card_id, total in totals.items()]
    return read


def pool_with_small_card_holding(tmp_path, monkeypatch, settings, small_mb_beside_models, budget=100_000):
    monkeypatch.setattr("arty_engine.runner.WAIT_FOR_IDLE_SECONDS", 0.2)
    pool, launcher = make_pool(tmp_path, settings, budget=budget)
    each = pool.estimate_mb(pool.plan(pool.store.get("first"), CTX))
    pool.cards = cards_filled_by(launcher, {BIG: 10 * each, SMALL: small_mb_beside_models(each)}, each)
    return pool, launcher, each


def filled_by_another_program(pool, taken_mb):
    read = pool.cards
    pool.cards = lambda: [a_card(card.id, card.name, card.memory.total_mb,
                                 card.memory.used_mb + (taken_mb if card.id == SMALL else 0)) for card in read()]


ALL_ON_SMALL = {name: {"gpu": SMALL} for name in ("first", "second", "third")}


def test_the_status_api_lists_every_card_with_its_id_name_and_memory(tmp_path):
    running = RunningEngine(tmp_path, {})
    running.engine.pool.cards = lambda: [*two_cards(), Card("", "Unreadable Card", None)]
    try:
        assert http_json(f"{running.url}/api/status")["cards"] == [
            {"id": BIG, "name": "Big Card", "free_mb": 24576, "total_mb": 24576},
            {"id": SMALL, "name": "Small Card", "free_mb": 12000, "total_mb": 12288},
            {"id": None, "name": "Unreadable Card", "free_mb": None, "total_mb": None}]
    finally:
        running.close()


@pytest.mark.parametrize("settings", [{}, {"gpu": "auto"}])
def test_a_model_left_on_auto_launches_as_before_and_never_reads_the_card_list(tmp_path, settings):
    def unread():
        raise AssertionError("the card list was read")
    pool, launcher = make_pool(tmp_path, {"first": settings}, cards=unread)
    runner = load(pool, "first")
    assert not {"-sm", "-ts", "-mg", "-dev"} & set(launcher.launched[0].arguments)
    assert "CUDA_VISIBLE_DEVICES" not in launcher.environments[0]
    assert runner.plan.card_shares == ()
    pool.shutdown()


@pytest.mark.parametrize("backend, variable", [("cuda", "CUDA_VISIBLE_DEVICES"), ("rocm", "ROCR_VISIBLE_DEVICES")])
def test_a_model_set_to_one_card_sees_only_that_card(tmp_path, backend, variable):
    pool, launcher = make_pool(tmp_path, {"first": {"gpu": SMALL}}, backend=backend)
    load(pool, "first")
    assert launcher.environments[0][variable] == SMALL
    assert not {"-sm", "-ts", "-mg", "-dev"} & set(launcher.launched[0].arguments)
    pool.shutdown()


def test_a_split_names_the_cards_in_order_with_their_weights(tmp_path):
    choice = [{"id": SMALL, "weight": 1}, {"id": BIG, "weight": 2.5}]
    pool, launcher = make_pool(tmp_path, {"first": {"gpu": choice}})
    load(pool, "first")
    arguments = launcher.launched[0].arguments
    assert launcher.environments[0]["CUDA_VISIBLE_DEVICES"] == f"{SMALL},{BIG}"
    assert arguments[arguments.index("-ts") + 1] == "1,2.5" and arguments[arguments.index("-sm") + 1] == "layer"
    pool.shutdown()


def test_a_request_for_the_cpu_hides_every_card_and_needs_none(tmp_path):
    pool, launcher = make_pool(tmp_path, {"first": {"gpu": split()}}, cards=list)
    load(pool, "first", cpu_only=True)
    assert launcher.environments[0]["CUDA_VISIBLE_DEVICES"] == "" and "-ts" not in launcher.launched[0].arguments
    pool.shutdown()


def test_a_request_s_main_gpu_does_not_move_a_model_off_its_card(tmp_path):
    pool, launcher = make_pool(tmp_path, {"first": {"gpu": SMALL}})
    first = load(pool, "first", load_options={"main_gpu": 1})
    assert load(pool, "first") is first and "-mg" not in launcher.launched[0].arguments
    load(pool, "second", load_options={"main_gpu": 1})
    assert "-mg" in launcher.launched[1].arguments
    pool.shutdown()


@pytest.mark.parametrize("choice, missing", [("GPU-gone", "GPU-gone"), ([{"id": BIG, "weight": 1}, {"id": "GPU-gone", "weight": 1}],
                                                                         "GPU-gone")])
def test_a_missing_card_stops_the_load_and_the_error_lists_the_cards_there_are(tmp_path, choice, missing):
    pool, launcher = make_pool(tmp_path, {"first": {"gpu": choice}})
    with pytest.raises(LoadError) as raised:
        load(pool, "first")
    message = str(raised.value)
    assert "first:latest is set to run on chosen cards" in message and f"no card {missing};" in message
    assert f"Big Card ({BIG})" in message and f"Small Card ({SMALL})" in message
    with pytest.raises(LoadError, match="finds no card"):
        pool.warm_load(pool.store.get("first"))
    with pytest.raises(LoadError, match="finds no card"):
        pool.time_load_modes(pool.store.get("first"))
    assert launcher.launched == []


@pytest.mark.parametrize("backend, variables, words", [
    ("vulkan", {}, "vulkan backend cannot keep"),
    ("cpu", {}, "cpu backend cannot keep"),
    ("cuda", {"CUDA_VISIBLE_DEVICES": "1"}, "CUDA_VISIBLE_DEVICES is set"),
    ("cuda", {"CUDA_VISIBLE_DEVICES": ""}, "CUDA_VISIBLE_DEVICES is set"),
    ("cuda", {"CUDA_VISIBLE_DEVICES": BIG}, f"no card {SMALL}; cards it can use: Big Card"),
    ("rocm", {"HIP_VISIBLE_DEVICES": "0"}, "HIP_VISIBLE_DEVICES is set"),
])
def test_a_card_the_engine_cannot_hold_a_model_to_is_a_clear_error(tmp_path, monkeypatch, backend, variables, words):
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    pool, launcher = make_pool(tmp_path, {"first": {"gpu": SMALL}}, backend=backend)
    with pytest.raises(LoadError) as raised:
        load(pool, "first")
    assert words in str(raised.value) and launcher.launched == []


def test_a_card_the_engine_s_own_id_list_allows_can_be_chosen(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", f"{SMALL},{BIG}")
    pool, launcher = make_pool(tmp_path, {"first": {"gpu": BIG}})
    load(pool, "first")
    assert launcher.environments[0]["CUDA_VISIBLE_DEVICES"] == BIG
    pool.shutdown()


def test_the_api_answers_a_request_for_a_model_on_a_missing_card_with_the_reason(tmp_path):
    running = RunningEngine(tmp_path, {}, model_settings={"qwen3:14b": {"gpu": "GPU-gone"}})
    running.engine.pool.cards = two_cards
    try:
        status, body = error_of(lambda: http_json(f"{running.url}/api/generate", {"model": "qwen3:14b"}))
        assert status == 500 and "finds no card GPU-gone" in body["error"]
    finally:
        running.close()


def test_models_on_different_cards_stay_loaded_together_and_one_card_is_freed_for_its_own_model(tmp_path):
    settings = {"first": {"gpu": BIG}, "second": {"gpu": SMALL}, "third": {"gpu": SMALL}}
    pool, launcher = make_pool(tmp_path, settings)
    each = pool.estimate_mb(pool.plan(pool.store.get("first"), CTX))
    pool.cards = cards_filled_by(launcher, {BIG: each + 10, SMALL: each + 10}, each)
    load(pool, "first")
    load(pool, "second")
    assert loaded(pool) == ["first:latest", "second:latest"]
    load(pool, "third")
    assert loaded(pool) == ["first:latest", "third:latest"]
    assert pool.warm_load(pool.store.get("second")) == NO_ROOM
    pool.shutdown()


def test_nothing_is_unloaded_when_another_program_fills_the_chosen_card(tmp_path, monkeypatch):
    pool, launcher, each = pool_with_small_card_holding(tmp_path, monkeypatch, ALL_ON_SMALL, lambda each: 3 * each)
    second = load(pool, "second")
    filled_by_another_program(pool, 2 * each + 88)
    with pytest.raises(LoadError, match=f"no room for first:latest on its chosen cards.*only {each - 88} MiB"):
        load(pool, "first")
    assert second.alive and loaded(pool) == ["second:latest"] and len(launcher.launched) == 1
    pool.shutdown()


def test_a_chosen_card_filled_by_another_program_alone_fails_the_load(tmp_path, monkeypatch):
    pool, launcher, each = pool_with_small_card_holding(tmp_path, monkeypatch, ALL_ON_SMALL, lambda each: each)
    filled_by_another_program(pool, SHORT_OF_THE_LEAST_MB)
    with pytest.raises(LoadError, match="no room for first:latest on its chosen cards"):
        load(pool, "first")
    assert launcher.launched == []
    pool.shutdown()


def least_on_card_mb(pool):
    return OVERHEAD_MB + pool.config.fit_target_mb


def measured_where_launched(launcher, each_mb):
    return lambda: {process.pid: {environment["CUDA_VISIBLE_DEVICES"]: each_mb}
                    for process, environment in zip(launcher.launched, launcher.environments) if process.poll() is None}


@pytest.mark.parametrize("short_mb", [0, 1])
def test_a_model_larger_than_its_card_loads_when_the_least_it_needs_there_fits(tmp_path, monkeypatch, short_mb):
    pool, launcher, _ = pool_with_small_card_holding(tmp_path, monkeypatch, ALL_ON_SMALL, lambda each: 0)
    room = least_on_card_mb(pool) - short_mb
    pool.cards = lambda: [a_card(SMALL, "Small", room)]
    if short_mb:
        with pytest.raises(LoadError, match=f"no room for first:latest.*at least {room + 1} MiB.*only {room} MiB"):
            load(pool, "first", ctx=WIDE_CTX)
        assert launcher.launched == []
    else:
        load(pool, "first", ctx=WIDE_CTX)
        assert launcher.environments[0]["CUDA_VISIBLE_DEVICES"] == SMALL and "-ngl" not in launcher.launched[0].arguments
    pool.shutdown()


def test_a_model_larger_than_its_card_gets_the_room_of_the_idle_models_there_and_no_others(tmp_path, monkeypatch):
    settings = {**ALL_ON_SMALL, "third": {"gpu": BIG}}
    pool, launcher, each = pool_with_small_card_holding(tmp_path, monkeypatch, settings, lambda each: 2 * each)
    pool.process_memory_by_card = measured_where_launched(launcher, each)
    load(pool, "second")
    load(pool, "third")
    pool.config.vram_budget_mb = 4 * each
    load(pool, "first", ctx=WIDE_CTX)
    assert loaded(pool) == ["first:latest", "third:latest"]
    pool.shutdown()


def test_a_model_larger_than_its_card_waits_for_the_busy_model_there(tmp_path, monkeypatch):
    pool, launcher, each = pool_with_small_card_holding(tmp_path, monkeypatch, ALL_ON_SMALL, lambda each: 3 * each)
    pool.process_memory_by_card = measured_where_launched(launcher, each)
    third = load(pool, "third")
    busy, _ = pool.acquire(pool.store.get("second"), CTX)
    with pytest.raises(LoadError, match="busy"):
        load(pool, "first", ctx=WIDE_CTX)
    assert third.alive and busy.alive and len(launcher.launched) == 2
    pool.shutdown()


def pool_with_two_models_of_which_only_the_second_is_measured(tmp_path, monkeypatch):
    pool, launcher, each = pool_with_small_card_holding(tmp_path, monkeypatch, ALL_ON_SMALL, lambda each: 0)
    pool.cards = lambda: [a_card(SMALL, "Small", 2 * each,
                                 each * sum(process.poll() is None for process in launcher.launched[:2]))]
    second, third = pool.acquire(pool.store.get("second"), CTX)[0], load(pool, "third")
    pool.process_memory_by_card = lambda: {second.process.pid: {SMALL: each}}
    return pool, second, third


def test_a_model_larger_than_its_card_leaves_an_unmeasured_model_there_beside_a_measured_one(tmp_path, monkeypatch):
    pool, measured, unmeasured = pool_with_two_models_of_which_only_the_second_is_measured(tmp_path, monkeypatch)
    pool.release(measured, FOREVER)
    unmeasured.last_used = measured.last_used + 1
    monkeypatch.setattr(pool.config, "load_overhead_mb", 100)
    monkeypatch.setattr(pool, "_cache_mb", lambda plan, model: 100_000)
    load(pool, "first")
    assert not measured.alive and unmeasured.alive and loaded(pool) == ["first:latest", "third:latest"]
    pool.shutdown()


def test_an_idle_model_stays_when_only_the_busy_one_could_free_the_least_a_larger_model_needs(tmp_path, monkeypatch):
    pool, busy, idle = pool_with_two_models_of_which_only_the_second_is_measured(tmp_path, monkeypatch)
    monkeypatch.setattr(pool.config, "load_overhead_mb", busy.estimate_mb + 1 - pool.config.fit_target_mb)
    monkeypatch.setattr(pool, "_cache_mb", lambda plan, model: 100_000)
    with pytest.raises(LoadError, match="busy"):
        load(pool, "first")
    assert idle.alive and busy.alive
    pool.shutdown()


def test_a_larger_model_needs_only_its_least_from_the_budget_beside_a_busy_one(tmp_path, monkeypatch):
    settings = {"first": {"gpu": SMALL}, "second": {"gpu": BIG}}
    pool, _, each = pool_with_small_card_holding(tmp_path, monkeypatch, settings, lambda each: 0)
    pool.cards = lambda: [a_card(BIG, "Big", 10 * each), a_card(SMALL, "Small", least_on_card_mb(pool))]
    busy, _ = pool.acquire(pool.store.get("second"), CTX)
    pool.config.vram_budget_mb = busy.estimate_mb + least_on_card_mb(pool)
    load(pool, "first", ctx=WIDE_CTX)
    assert busy.alive and loaded(pool) == ["first:latest", "second:latest"]
    pool.shutdown()


@pytest.mark.parametrize("fixed", [{"gpu": split(1, 1)}, {"gpu": SMALL, "gpu_layers": "all"}, {"gpu": SMALL, "gpu_layers": 40},
                                   {"gpu": SMALL, "cpu_moe": True}, {"gpu": SMALL, "tensor_overrides": ["blk=CUDA0"]},
                                   {"gpu": SMALL, "fit": False}])
def test_a_layout_the_runtime_cannot_change_needs_all_its_room(tmp_path, fixed):
    pool, launcher = make_pool(tmp_path, {"first": fixed})
    needed = pool.estimate_mb(pool.plan(pool.store.get("first"), WIDE_CTX))
    each_card = needed // 2 if len(fixed["gpu"]) == 2 else needed
    pool.cards = lambda: [a_card(BIG, "Big", each_card - 10), a_card(SMALL, "Small", each_card - 10)]
    with pytest.raises(LoadError, match=f"at least {needed} MiB"):
        load(pool, "first", ctx=WIDE_CTX)
    assert launcher.launched == []


@pytest.mark.parametrize("extra_args", [["-ngl", 99], ["--gpu-layers", "all"], ["--n-gpu-layers", "99"], ["--fit", "off"], ["-fit", "0"],
                                        ["-ngl", "auto", "-ngl=99"]])
def test_layers_fixed_in_the_extra_arguments_need_all_their_room_and_unload_nothing_in_vain(tmp_path, extra_args):
    pool, launcher = make_pool(tmp_path, ALL_ON_SMALL, extra_args={"first": extra_args})
    needed = pool.estimate_mb(pool.plan(pool.store.get("first"), WIDE_CTX))
    idle = load(pool, "second")
    pool.cards = lambda: [a_card(SMALL, "Small", needed - 1, idle.estimate_mb)]
    with pytest.raises(LoadError, match=f"at least {needed} MiB"):
        load(pool, "first", ctx=WIDE_CTX)
    assert idle.alive and len(launcher.launched) == 1
    pool.shutdown()


@pytest.mark.parametrize("settings, extra_args", [({}, ["-ngl", "0"]), ({}, ["-ngl", "auto"]), ({}, ["-ngl", "-1"]), ({}, ["--fit", "on"]),
                                                  ({"gpu_layers": "all"}, ["-ngl", "auto"]), ({"fit": False}, ["--fit", "on"])])
def test_layers_the_extra_arguments_leave_to_ram_or_to_the_runtime_still_load(tmp_path, settings, extra_args):
    pool, _ = make_pool(tmp_path, {"first": {"gpu": SMALL, **settings}}, extra_args={"first": extra_args})
    pool.cards = lambda: [a_card(SMALL, "Small", least_on_card_mb(pool))]
    load(pool, "first", ctx=WIDE_CTX)
    assert loaded(pool) == ["first:latest"]
    pool.shutdown()


def test_gpu_layers_left_on_auto_still_lets_the_runtime_fit_the_model(tmp_path):
    pool, _ = make_pool(tmp_path, {"first": {"gpu": SMALL, "gpu_layers": "auto"}})
    pool.cards = lambda: [a_card(SMALL, "Small", least_on_card_mb(pool))]
    load(pool, "first", ctx=WIDE_CTX)
    assert loaded(pool) == ["first:latest"]
    pool.shutdown()


@pytest.mark.parametrize("companion", ["draft", "projector"])
def test_what_the_runtime_cannot_move_to_ram_counts_in_the_least_a_card_needs(tmp_path, companion):
    pool, _ = make_pool(tmp_path, {})
    plan = pool.plan(pool.store.get("first"), WIDE_CTX)
    alone = pool._least_on_card_mb(plan, pool.full_estimate_mb(plan))
    extra = tmp_path / companion
    extra.write_bytes(bytes(3 * 1024 * 1024))
    if companion == "draft":
        plan.draft_path, plan.speculative.draft = extra, "second"
    else:
        plan.model.projector_path = extra
    added = pool.full_estimate_mb(plan) - pool.full_estimate_mb(pool.plan(pool.store.get("third"), WIDE_CTX))
    assert added >= 3 and pool._least_on_card_mb(plan, pool.full_estimate_mb(plan)) == alone + added


def test_an_idle_model_stays_when_a_busy_one_holds_the_room_that_is_missing(tmp_path, monkeypatch):
    pool, launcher, each = pool_with_small_card_holding(tmp_path, monkeypatch, ALL_ON_SMALL, lambda each: 3 * each)
    third = load(pool, "third")
    busy, _ = pool.acquire(pool.store.get("second"), CTX)
    filled_by_another_program(pool, each + 1)
    with pytest.raises(LoadError, match="busy"):
        load(pool, "first")
    assert third.alive and busy.alive and len(launcher.launched) == 2
    pool.release(busy, FOREVER)
    load(pool, "first")
    assert loaded(pool) == ["first:latest"]
    pool.shutdown()


def test_an_idle_model_stays_when_a_busy_one_holds_the_budget_that_is_missing(tmp_path, monkeypatch):
    settings = {"first": {"gpu": SMALL}, "second": {"gpu": BIG}, "third": {"gpu": BIG}}
    pool, launcher, each = pool_with_small_card_holding(tmp_path, monkeypatch, settings, lambda each: 3 * each)
    third = load(pool, "third")
    busy, _ = pool.acquire(pool.store.get("second"), CTX)
    pool.config.vram_budget_mb = 2 * each - 1
    with pytest.raises(LoadError, match="busy"):
        load(pool, "first")
    assert third.alive and busy.alive and len(launcher.launched) == 2
    pool.shutdown()


def test_a_model_keeps_its_old_copy_when_its_card_has_no_room_for_the_new_one(tmp_path, monkeypatch):
    pool, launcher, each = pool_with_small_card_holding(tmp_path, monkeypatch, ALL_ON_SMALL, lambda each: 2 * each)
    old = load(pool, "first")
    filled_by_another_program(pool, each + SHORT_OF_THE_LEAST_MB)
    with pytest.raises(LoadError, match="no room for first:latest on its chosen cards"):
        load(pool, "first", ctx=2 * CTX)
    assert old.alive and loaded(pool) == ["first:latest"] and len(launcher.launched) == 1
    pool.shutdown()


def test_unloading_never_counts_as_more_room_than_the_card_has(tmp_path):
    pool, launcher = make_pool(tmp_path, ALL_ON_SMALL)
    second = load(pool, "second")
    total = least_on_card_mb(pool) - 1
    pool.cards = lambda: [a_card(SMALL, "Small", total, 100)]
    with pytest.raises(LoadError, match=f"no room for first:latest on its chosen cards.*only {total} MiB"):
        load(pool, "first")
    assert second.alive and len(launcher.launched) == 1
    pool.shutdown()


def test_a_model_whose_runtime_died_is_not_counted_as_room_to_free(tmp_path):
    pool, launcher = make_pool(tmp_path, ALL_ON_SMALL)
    dead = load(pool, "second")
    dead.process.terminate()
    pool.cards = lambda: [a_card(SMALL, "Small", 12000, 11000)]
    with pytest.raises(LoadError, match="no room for first:latest on its chosen cards.*only 1000 MiB"):
        load(pool, "first")
    assert pool.evictions == 0 and len(launcher.launched) == 1
    pool.shutdown()


def test_a_model_s_own_busy_copy_is_not_one_of_the_models_in_its_way(tmp_path, monkeypatch):
    pool, launcher, each = pool_with_small_card_holding(tmp_path, monkeypatch, ALL_ON_SMALL, lambda each: each)
    own, _ = pool.acquire(pool.store.get("first"), CTX)
    with pytest.raises(LoadError, match="still answering another request with different settings"):
        load(pool, "first", ctx=CTX // 2)
    assert own.alive and len(launcher.launched) == 1
    pool.shutdown()


def test_a_model_over_the_budget_still_loads_on_its_card_when_nothing_is_busy(tmp_path, monkeypatch):
    pool, _, each = pool_with_small_card_holding(tmp_path, monkeypatch, ALL_ON_SMALL, lambda each: each)
    pool.config.vram_budget_mb = each - 1
    load(pool, "first")
    assert loaded(pool) == ["first:latest"]
    pool.shutdown()


def test_the_card_is_checked_again_once_the_old_copy_is_gone(tmp_path, monkeypatch):
    pool, launcher, each = pool_with_small_card_holding(tmp_path, monkeypatch, ALL_ON_SMALL, lambda each: 4 * each)
    old, idle = load(pool, "first"), load(pool, "third")
    busy, _ = pool.acquire(pool.store.get("second"), CTX)
    read = pool.cards
    pool.cards = lambda: [a_card(card.id, card.name, card.memory.total_mb,
                                 card.memory.used_mb + (0 if old.alive else 2 * each)) for card in read()]
    with pytest.raises(LoadError, match="models in its way are busy"):
        load(pool, "first", ctx=2 * CTX)
    assert not old.alive and idle.alive and busy.alive and len(launcher.launched) == 3
    pool.shutdown()


def test_a_model_keeps_its_old_copy_when_its_card_is_gone(tmp_path):
    pool, launcher = make_pool(tmp_path, {"first": {"gpu": SMALL}})
    old = load(pool, "first")
    pool.cards = lambda: two_cards()[:1]
    with pytest.raises(LoadError, match="finds no card"):
        load(pool, "first", ctx=CTX // 2)
    assert old.alive and loaded(pool) == ["first:latest"] and len(launcher.launched) == 1
    pool.shutdown()


def test_a_load_test_unloads_nothing_when_the_chosen_card_is_full(tmp_path, monkeypatch):
    pool, launcher, each = pool_with_small_card_holding(tmp_path, monkeypatch, ALL_ON_SMALL, lambda each: 2 * each)
    second = load(pool, "second")
    filled_by_another_program(pool, each + SHORT_OF_THE_LEAST_MB)
    monkeypatch.setattr("arty_engine.runner.loadmode.hand_set_or_unknown", lambda *facts: "")
    monkeypatch.setattr(pool, "_load_facts", lambda plan: object())
    pool.drop_cache = lambda path: None
    with pytest.raises(LoadError, match="no room for first:latest on its chosen cards"):
        pool.time_load_modes(pool.store.get("first"))
    assert second.alive and len(launcher.launched) == 1
    pool.shutdown()


def test_a_model_set_to_keep_layers_in_ram_still_loads_on_a_card_smaller_than_it(tmp_path, monkeypatch):
    settings = {"first": {"gpu": SMALL, "gpu_layers": 0}}
    pool, launcher, _ = pool_with_small_card_holding(tmp_path, monkeypatch, settings, lambda each: each // 2)
    load(pool, "first")
    assert loaded(pool) == ["first:latest"]
    pool.shutdown()


@pytest.mark.parametrize("on_big, on_small, fails", [(1, 0, True), (0, 1, False)])
def test_an_auto_model_is_unloaded_only_when_it_was_measured_on_the_chosen_card(tmp_path, monkeypatch, on_big, on_small, fails):
    pool, launcher, each = pool_with_small_card_holding(tmp_path, monkeypatch, {"first": {"gpu": SMALL}}, lambda each: each)
    pool.cards = lambda: [a_card(BIG, "Big", 10 * each), a_card(SMALL, "Small", each, each if auto_is_up() else 0)]
    auto_is_up = lambda: bool(launcher.launched) and launcher.launched[0].poll() is None
    auto = load(pool, "second")
    pool.process_memory_by_card = lambda: {auto.process.pid: {BIG: on_big * each, SMALL: on_small * each}}
    if fails:
        with pytest.raises(LoadError, match="no room for first:latest on its chosen cards"):
            load(pool, "first")
    else:
        load(pool, "first")
    assert loaded(pool) == (["second:latest"] if fails else ["first:latest"])
    pool.shutdown()


def alike_cards(small_free_mb, total_mb=24000):
    return lambda: [a_card(BIG, "Twin", total_mb), a_card(SMALL, "Twin", total_mb, total_mb - small_free_mb)]


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
def test_an_unmeasured_model_stays_when_its_share_of_the_card_would_not_make_the_load_fit(tmp_path, backend):
    pool, _ = make_pool(tmp_path, {"first": {"gpu": SMALL}}, backend=backend)
    auto = load(pool, "second")
    pool.cards = alike_cards(least_on_card_mb(pool))
    load(pool, "first", ctx=WIDE_CTX)
    assert auto.alive and loaded(pool) == ["first:latest", "second:latest"]
    pool.shutdown()


@pytest.mark.parametrize("settings, extra_args", [({"devices": ["CUDA0"]}, []), ({"split_mode": "none", "main_gpu": 0}, []),
                                                  ({"tensor_split": [1, 0]}, []), ({}, ["-dev", "CUDA0"])])
def test_an_unmeasured_model_launched_on_another_card_is_never_unloaded_for_this_one(tmp_path, settings, extra_args):
    pool, launcher = make_pool(tmp_path, {"first": {"gpu": SMALL}, "second": settings}, cards=alike_cards(24000),
                               extra_args={"second": extra_args})
    elsewhere = load(pool, "second")
    pool.cards = alike_cards(least_on_card_mb(pool) - 1)
    with pytest.raises(LoadError, match="no room for first:latest on its chosen cards"):
        load(pool, "first")
    assert elsewhere.alive and len(launcher.launched) == 1
    pool.shutdown()


def test_an_unmeasured_model_is_unloaded_when_its_share_of_the_card_makes_the_load_fit(tmp_path):
    pool, _ = make_pool(tmp_path, {"first": {"gpu": SMALL}}, cards=alike_cards(24000))
    auto = load(pool, "second")
    pool.cards = lambda: alike_cards(auto.estimate_mb // (2 if auto.alive else 1))()
    load(pool, "first")
    assert not auto.alive and loaded(pool) == ["first:latest"]
    pool.shutdown()


@pytest.mark.parametrize("room_beside, stays", [(0, True), (-1, False)])
def test_an_unmeasured_model_on_the_card_is_unloaded_for_a_larger_one_only_for_the_least_it_needs(tmp_path, room_beside, stays):
    pool, _ = make_pool(tmp_path, ALL_ON_SMALL)
    second = load(pool, "second")
    free = least_on_card_mb(pool) + room_beside
    pool.cards = lambda: [a_card(SMALL, "Small", 3000, 3000 - free if second.alive else 0)]
    load(pool, "first", ctx=WIDE_CTX)
    assert second.alive is stays
    pool.shutdown()


TWINS = [a_card("GPU-a", "Twin", 24000), a_card("GPU-b", "Twin", 24000)]
UNLIKE = [a_card("GPU-a", "Big", 24000), a_card("GPU-b", "Small", 8000)]
ONE_BUSY = [a_card("GPU-a", "Twin", 24000), a_card("GPU-b", "Twin", 24000, 16000)]


@pytest.mark.parametrize("cards, backend, limit, arguments, fractions", [
    (UNLIKE, "cuda", None, [], {"GPU-a": 0.75, "GPU-b": 0.25}),
    (UNLIKE, "cuda", None, ["-dev", "CUDA0"], None),
    (UNLIKE, "cuda", None, ["-ts", "1,1"], None),
    (UNLIKE, "cuda", None, ["-sm", "none"], None),
    (UNLIKE, "rocm", None, ["-dev", "ROCm1"], {"GPU-b": 1}),
    (UNLIKE, "cuda", "GPU-b,GPU-a", ["-dev", "CUDA0"], {"GPU-b": 1}),
    (UNLIKE, "cuda", "GPU-b", [], {"GPU-b": 1}),
    (TWINS, "cuda", None, ["--device", "CUDA1", "-dev", "CUDA0"], {"GPU-a": 1}),
    (TWINS, "cuda", None, ["-dev", "none"], {}),
    (TWINS, "cuda", None, ["-dev=CUDA0"], {"GPU-a": 1}),
    (TWINS, "cuda", None, ["-sm", "none"], {"GPU-a": 1}),
    (TWINS, "cuda", None, ["--split-mode", "none", "--main-gpu", "1"], {"GPU-b": 1}),
    (TWINS, "cuda", None, ["-mg", "1"], {"GPU-a": 0.5, "GPU-b": 0.5}),
    (TWINS, "cuda", None, ["-ts", "3,1,4"], {"GPU-a": 0.75, "GPU-b": 0.25}),
    (TWINS, "cuda", None, ["-ts", "3/1"], {"GPU-a": 0.75, "GPU-b": 0.25}),
    (TWINS, "cuda", None, ["-ts", "3,1,"], {"GPU-a": 0.75, "GPU-b": 0.25}),
    (TWINS, "cuda", None, ["-ts", "3;1"], None),
    (TWINS, "cuda", None, ["-ts", ","], None),
    (TWINS, "cuda", None, ["-ts", "3,-1"], None),
    (TWINS, "cuda", None, ["-ts", "nan,inf"], None),
    (TWINS, "cuda", None, ["-ts", "1e308,1e308"], None),
    (TWINS, "cuda", None, ["--tensor-split", "0,1"], {"GPU-b": 1}),
    (TWINS, "cuda", None, ["-ts", "0,0"], {"GPU-a": 0.5, "GPU-b": 0.5}),
    ([*TWINS, Card("", "No Id", GpuMemory(48000, 0))], "rocm", None, [], {"GPU-a": 0.25, "GPU-b": 0.25}),
    (ONE_BUSY, "rocm", None, [], {"GPU-a": 0.75, "GPU-b": 0.25}),
    (ONE_BUSY, "rocm", None, ["-ts", "1,1"], {"GPU-a": 0.5, "GPU-b": 0.5}),
    ([a_card("GPU-a", "Full", 24000, 24000)], "rocm", None, [], None),
    ([TWINS[0], Card("GPU-b", "Unreadable", None)], "rocm", None, [], None),
    (TWINS, "cuda", None, ["-dev", "CUDA7"], None),
    (TWINS, "cuda", None, ["-dev", "CUDA0,CUDA0"], None),
    (TWINS, "cuda", None, ["-sm", "none", "-mg", "first"], None),
    (TWINS, "cuda", None, ["-sm", "row"], None),
    (TWINS, "cuda", None, ["-ot", "blk=CUDA1"], None),
    ([], "cuda", None, [], None),
])
def test_a_launch_uses_the_cards_its_arguments_name(cards, backend, limit, arguments, fractions):
    described = Backend(backend, "test", "/opt/runtime/server", ())
    environment = {described.card_list_variable: limit} if limit else {}
    assert fractions_by_arguments(arguments, cards, described, environment) == fractions


def test_only_an_auto_model_s_share_of_the_chosen_card_is_credited(tmp_path):
    pool, _ = make_pool(tmp_path, {"first": {"gpu": SMALL}}, cards=alike_cards(24000))
    auto = load(pool, "second")
    pool.cards = alike_cards(5000)
    assert pool.free_memory_for("first:latest", {"gpu": SMALL}, False).gpu_free_mb == (5000 + auto.estimate_mb // 2,)
    pool.shutdown()


BUSY_CARD_FREE_MB = 2000
AUTO_MB, PINNED_MB = 20000, 17000


def pool_with_an_auto_model_beside_a_busy_card(tmp_path, monkeypatch, pinned, extra_args=(), forgets_the_launch=False):
    pool, launcher = make_pool(tmp_path, {"first": {"gpu": BIG, **pinned}}, backend="rocm", extra_args={"second": list(extra_args)})
    monkeypatch.setattr(pool, "_cache_mb", lambda plan, model: {"first:latest": PINNED_MB, "second:latest": AUTO_MB}[plan.model.name]
                        - OVERHEAD_MB)

    def cards():
        up = [process.poll() is None for process in launcher.launched] + [False, False]
        on_big, on_small = 18500 * up[0] + PINNED_MB * up[1], 1500 * up[0]
        return [a_card(BIG, "Twin", 24000, on_big), a_card(SMALL, "Twin", 24000, 24000 - BUSY_CARD_FREE_MB + on_small)]

    pool.cards = cards
    auto = load(pool, "second")
    if forgets_the_launch:
        auto.cards_at_launch = []
    return pool, auto


@pytest.mark.parametrize("forgets_the_launch", [False, True])
@pytest.mark.parametrize("pinned", [{"gpu_layers": "all"}, {}])
def test_an_unmeasured_model_split_beside_a_busy_card_makes_way(tmp_path, monkeypatch, pinned, forgets_the_launch):
    pool, auto = pool_with_an_auto_model_beside_a_busy_card(tmp_path, monkeypatch, pinned, forgets_the_launch=forgets_the_launch)
    load(pool, "first")
    assert not auto.alive and loaded(pool) == ["first:latest"]
    pool.shutdown()


@pytest.mark.parametrize("split_text", ["3/1", "3,1,", "3;1"])
def test_a_split_written_another_way_never_breaks_the_load_of_another_model(tmp_path, monkeypatch, split_text):
    pool, auto = pool_with_an_auto_model_beside_a_busy_card(tmp_path, monkeypatch, {"gpu_layers": "all"}, ["-ts", split_text])
    load(pool, "first")
    assert not auto.alive and loaded(pool) == ["first:latest"]
    pool.shutdown()


def test_an_unmeasured_model_split_no_one_knows_makes_way_before_a_model_larger_than_the_card(tmp_path, monkeypatch):
    pool, auto = pool_with_an_auto_model_beside_a_busy_card(tmp_path, monkeypatch, {}, forgets_the_launch=True)
    monkeypatch.setattr(pool, "_cache_mb", lambda plan, model: 30000)
    load(pool, "first")
    assert not auto.alive and loaded(pool) == ["first:latest"]
    pool.shutdown()


@pytest.mark.parametrize("hides_the_split", ["workers", "projector", "environment"])
def test_a_split_that_can_not_be_told_counts_in_full(tmp_path, monkeypatch, hides_the_split):
    pool, _ = make_pool(tmp_path, {"first": {"gpu": SMALL}}, cards=alike_cards(24000))
    auto = load(pool, "second")
    pool.cards = alike_cards(5000)
    if hides_the_split == "workers":
        auto.plan.workers = (object(),)
    elif hides_the_split == "projector":
        auto.plan.model.projector_path = tmp_path / "projector"
    else:
        monkeypatch.setenv(f"{RUNTIME_VARIABLE_PREFIX}TENSOR_SPLIT", "1,0")
    assert pool.free_memory_for("first:latest", {"gpu": SMALL}, False).gpu_free_mb == (5000 + auto.estimate_mb,)
    assert pool.free_memory_for("first:latest", {"gpu": split()}, False).gpu_free_mb == (24000 + auto.estimate_mb, 5000)
    auto.plan.workers = ()
    pool.shutdown()


def test_an_auto_model_short_of_room_leaves_a_model_on_another_card_alone(tmp_path):
    settings = {"second": {"gpu": SMALL}, "third": {"gpu": BIG}}
    pool, launcher = make_pool(tmp_path, settings)
    on_small, on_big = load(pool, "second"), load(pool, "third")
    pool.memory = lambda: GpuMemory(24576, 0 if on_big.process.poll() is not None else 24576)
    load(pool, "first")
    assert on_small.alive and loaded(pool) == ["first:latest", "second:latest"]
    pool.shutdown()


def test_a_model_on_another_card_stays_when_freeing_the_chosen_card_also_frees_the_budget(tmp_path, monkeypatch):
    settings = {"first": {"gpu": SMALL}, "second": {"gpu": BIG}, "third": {"gpu": SMALL}}
    pool, launcher, each = pool_with_small_card_holding(tmp_path, monkeypatch, settings, lambda each: each)
    elsewhere = load(pool, "second")
    load(pool, "third")
    pool.config.vram_budget_mb = 2 * each
    load(pool, "first")
    assert elsewhere.alive and loaded(pool) == ["first:latest", "second:latest"]
    pool.shutdown()


@pytest.mark.parametrize("small_free_mb, runs_on_the_processor", [(1, True), (12000, False)])
def test_the_processor_check_counts_only_the_chosen_card(tmp_path, small_free_mb, runs_on_the_processor):
    pool, _ = make_pool(tmp_path, {"first": {"gpu": SMALL}})
    pool.cards = lambda: [a_card(BIG, "Big", 24576), a_card(SMALL, "Small", small_free_mb)]
    assert pool._runs_on_the_processor(pool.plan(pool.store.get("first"), CTX)) is runs_on_the_processor
    pool.shutdown()


def test_the_budget_still_counts_the_models_on_every_card(tmp_path):
    pool, _ = make_pool(tmp_path, {"first": {"gpu": BIG}, "second": {"gpu": SMALL}}, budget=2000)
    load(pool, "first")
    load(pool, "second")
    assert loaded(pool) == ["second:latest"]
    pool.shutdown()


def test_a_split_needs_each_card_to_hold_its_share(tmp_path):
    pool, _ = make_pool(tmp_path, {"first": {"gpu": split(3, 1)}})
    needed = pool.estimate_mb(pool.plan(pool.store.get("first"), None))
    small_share, big_share = needed // 4 + 1, needed * 3 // 4 + 1
    model = pool.store.get("first")
    pool.cards = lambda: [a_card(BIG, "Big", big_share), a_card(SMALL, "Small", small_share - 20)]
    assert pool.warm_load(model) == NO_ROOM
    pool.cards = lambda: [a_card(BIG, "Big", big_share), a_card(SMALL, "Small", small_share)]
    assert pool.warm_load(model) == "loaded"
    pool.shutdown()


def test_the_automatic_context_is_sized_from_the_chosen_card(tmp_path):
    pool, _ = make_pool(tmp_path, {"first": {"gpu": SMALL}, "second": {"gpu": split()}}, cards=two_cards)
    chosen = pool.plan(pool.store.get("first"), None)
    assert (chosen.ctx_origin, chosen.ctx_free_mb) == ("auto", 12000)
    by_hand = pool.plan(pool.store.get("second"), None)
    assert by_hand.ctx_origin == "default" and "set by hand" in by_hand.ctx_note


def test_only_models_on_the_same_card_are_credited_when_they_are_idle(tmp_path):
    settings = {"first": {"gpu": BIG}, "second": {"gpu": split(1, 1)}, "third": {"gpu": SMALL}}
    pool, _ = make_pool(tmp_path, settings)
    load(pool, "first")
    alone = pool.free_memory_for("third:latest", settings["third"], False)
    halved = load(pool, "second")
    beside = pool.free_memory_for("third:latest", settings["third"], False)
    assert alone.gpu_free_mb == (12000,) and beside.gpu_free_mb == (int(12000 + halved.estimate_mb / 2),)
    pool.shutdown()


def test_a_chosen_card_keeps_a_model_off_the_workers(tmp_path):
    pool, _ = make_pool(tmp_path, {"first": {"gpu": SMALL}, "second": {}}, rpc_workers=["192.0.2.16:50052"])
    assert pool.plan(pool.store.get("first"), CTX).rpc_mode == "never"
    assert pool.plan(pool.store.get("second"), CTX).rpc_mode == "auto"


@pytest.mark.parametrize("settings, words", [
    ({"gpu": "0"}, "card id starting with GPU-"),
    ({"gpu": f"{BIG},{SMALL}"}, "card id starting with GPU-"),
    ({"gpu": 0}, "two or more"),
    ({"gpu": None}, "two or more"),
    ({"gpu": []}, "two or more"),
    ({"gpu": [{"id": BIG, "weight": 1}]}, "two or more"),
    ({"gpu": [BIG, SMALL]}, "two or more"),
    ({"gpu": [{"id": BIG}, {"id": SMALL}]}, "two or more"),
    ({"gpu": split(1, 0)}, "above 0"),
    ({"gpu": split(1, "2")}, "above 0"),
    ({"gpu": split(1e308, 1e308)}, "above 0"),
    ({"gpu": split(1, 10 ** 400)}, "above 0"),
    ({"gpu": split(1, 5e-324)}, "above 0"),
    ({"gpu": split(1, float("inf"))}, "above 0"),
    ({"gpu": split(1, float("nan"))}, "above 0"),
    ({"gpu": split(1, True)}, "above 0"),
    ({"gpu": [{"id": 1, "weight": 1}, {"id": SMALL, "weight": 1}]}, "card id starting with GPU-"),
    ({"gpu": [{"id": BIG, "weight": 1}, {"id": BIG, "weight": 2}]}, "same card twice"),
    ({"gpu": SMALL, "main_gpu": 0, "devices": ["CUDA0"]}, "devices, main_gpu cannot be set beside it"),
    ({"gpu": SMALL, "rpc": "always"}, "rpc always cannot be used"),
])
def test_a_wrong_choice_is_refused_when_the_config_is_read(settings, words):
    with pytest.raises(ValueError, match=words):
        Config(model_settings={"first": settings}, rpc_workers=["192.0.2.16:50052"])


def test_the_widest_weights_a_config_accepts_still_load(tmp_path):
    pool, _ = make_pool(tmp_path, {"first": {"gpu": split(1_000_000_000, 0.001)}})
    load(pool, "first")
    assert loaded(pool) == ["first:latest"]
    pool.shutdown()


def test_auto_may_stand_beside_a_layout_by_position():
    Config(model_settings={"first": {"gpu": "auto", "devices": ["CUDA0"], "main_gpu": 0}})
