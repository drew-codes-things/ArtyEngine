import json
import math
import os
import socket
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from arty_engine import server, tuning
from arty_engine.autoctx import MARGIN_FLOOR_MB, KvShape, MemoryReading, SizingInputs
from arty_engine.config import Config
from arty_engine.gpu import MIB, GpuMemory
from arty_engine.processor import LINUX, Core, Processor
from arty_engine.runner import FOREVER, LoadError, LoadTestRefused, RunnerPool
from arty_engine.store import ModelStore
from arty_engine.tuning import Limits, Speeds, TuningRecords
from engine_harness import RunningEngine, error_of, http_json
from fake_runner import FakeLauncher
from fake_store import add_model, build_store

PINNED = "runtime-b12110-linux-cuda-12.8-x64"
MODEL = "mix:latest"
OTHER = "qwen3:14b"
LAYERS = 8
WEIGHTS_MB = 100
CONTEXT = 4096
CARD_THAT_HOLDS_IT = 900
CARD_THAT_HOLDS_HALF = 612
ROOMY_RAM_MB = 8000
WAIT_SECONDS = 20
MIX = {"general.architecture": "mix", "mix.context_length": CONTEXT, "mix.block_count": LAYERS, "mix.attention.head_count": 4,
       "mix.attention.head_count_kv": 2, "mix.embedding_length": 256, "mix.attention.key_length": 32,
       "mix.attention.value_length": 32, "general.file_type": 15}
EXPERTS_LAST = {"blk.0.w": (10, 10), "blk.0.ffn_up_exps.weight": (10, 10)}
ONLY_DENSE = {"blk.0.w": (10, 10)}

pytestmark = pytest.mark.time_limit(120)


def value_of(arguments, flag):
    return arguments[arguments.index(flag) + 1] if flag in arguments else None


def same_speed(arguments):
    return 100.0, 10.0


class TimedRuntime(FakeLauncher):
    def __init__(self, speeds=same_speed, fails=None, hangs=None, loading_when=None, counts=lambda arguments: (1000, 64)):
        super().__init__({}, loading_when=loading_when)
        self.speeds, self.counts = speeds, counts
        self.fails = fails or (lambda arguments: False)
        self.hangs = hangs or (lambda arguments: False)
        self.asked = []
        self.let_go = threading.Event()

    def __call__(self, arguments, **kwargs):
        def answer(body):
            self.asked.append(body)
            if self.hangs(arguments):
                self.let_go.wait(WAIT_SECONDS)
            prompt, reply = self.speeds(arguments)
            read, written = self.counts(arguments)
            return {"json": {"content": "a story", "timings": {
                "prompt_n": read, "prompt_ms": read * 1000 / prompt, "predicted_n": written, "predicted_ms": written * 1000 / reply}}}

        self.replies = {"/completion": answer}
        self.fail_when = self.fails
        return super().__call__(arguments, **kwargs)

    @property
    def commands(self):
        return [process.arguments for process in self.launched]


def eight_cores(count=8):
    return Processor(LINUX, tuple(Core((number,)) for number in range(count)), count, 1)


def make_pool(tmp_path, launcher=None, tensors=EXPERTS_LAST, free_mb=CARD_THAT_HOLDS_IT, ram_mb=ROOMY_RAM_MB, folder=PINNED,
              processor=None, metadata=MIX, projector=None, **settings):
    settings = {"vram_budget_mb": 100000, "load_overhead_mb": 10, "auto_ctx": False, "load_timeout_seconds": WAIT_SECONDS, **settings}
    config = Config(store=str(tmp_path / "own"), model_roots=[str(tmp_path / "other")], state_dir=str(tmp_path / "state"),
                    runner_binary=str(tmp_path / folder / "arty-runtime-server"), **settings)
    if not (tmp_path / "other").exists():
        build_store(tmp_path / "other")
        add_model(tmp_path / "other", "mix", "latest", metadata, tensors, projector=projector)
        os.truncate(ModelStore(config.roots).get(MODEL).model_path, WEIGHTS_MB * MIB)
    store = ModelStore(config.roots)
    launcher = launcher or TimedRuntime()
    memories = [GpuMemory(total_mb=12288, used_mb=12288 - free_mb)]
    pool = RunnerPool(config, store, launcher=launcher, memory=lambda: memories[0], memories=lambda: list(memories),
                      ram=lambda: ram_mb, processor=processor or eight_cores())
    pool.card_names = lambda: ["Made Up 12G"]
    return pool, launcher


def tuned(pool, **request):
    return pool.tune(pool.store.get(MODEL), Limits(), **request)


def load_once(pool, name=MODEL, **request):
    runner, _ = pool.acquire(pool.store.get(name), None, **request)
    pool.release(runner, FOREVER)
    return runner


def without_changing_parts(arguments):
    changing = ("--port", "--api-key-file")
    return [item for number, item in enumerate(arguments) if item not in changing and arguments[number - 1] not in changing]


def reads_fast_with_big_batches(arguments):
    return 100.0 * int(value_of(arguments, "-ub")) / 512, 10.0


def why_skipped(result, setting):
    return [entry["why"] for entry in result["skipped"] if entry["setting"] == setting]


def tried_values(result, setting):
    return [entry["value"] for entry in result["tries"] if entry["setting"] == setting]


def test_a_launch_without_a_saved_tuning_is_the_same_as_before(tmp_path):
    pool, launcher = make_pool(tmp_path)
    runner = load_once(pool)
    command = launcher.commands[0]
    assert [value_of(command, flag) for flag in ("-b", "-ub", "-ctk", "-ngl", "-ncmoe", "--fit", "-t", "--spec-type")] == [
        "1024", "512", "q8_0", None, None, None, None, None]
    assert runner.plan.tuned.describe() == {"settings": {}, "why": tuning.NOT_TUNED}
    assert len(launcher.launched) == 1 and not (tmp_path / "state" / "tuning.json").exists()
    pool.shutdown()


def test_the_fastest_batch_is_saved_and_used_by_the_next_launch(tmp_path):
    pool, launcher = make_pool(tmp_path, TimedRuntime(reads_fast_with_big_batches))
    result = tuned(pool)
    assert result["winner"] == {"batch": 2048, "ubatch": 2048} and result["recorded"]
    assert all(process.returncode == -15 for process in launcher.launched) and pool.loaded() == []
    runner = load_once(pool)
    assert [value_of(launcher.commands[-1], flag) for flag in ("-b", "-ub")] == ["2048", "2048"]
    assert runner.plan.tuned.why == tuning.WINNER_USED
    pool.shutdown()


@pytest.mark.parametrize("counts, said", [((1000, 1), "wrote 1 of the 64 tokens"), ((1, 64), "read 1 tokens of a prompt with at least 600")])
def test_a_try_over_too_few_tokens_does_not_win(tmp_path, counts, said):
    counted = lambda arguments: counts if value_of(arguments, "-ub") == "2048" else (1000, 64)
    pool, launcher = make_pool(tmp_path, TimedRuntime(reads_fast_with_big_batches, counts=counted))
    result = tuned(pool)
    failed = [entry["failed"] for entry in result["tries"] if "failed" in entry]
    assert result["winner"] == {"batch": 1024, "ubatch": 1024} and len(failed) == 1 and said in failed[0]
    pool.shutdown()


def test_the_current_settings_are_measured_first_with_the_command_line_of_a_normal_launch(tmp_path):
    pool, launcher = make_pool(tmp_path)
    load_once(pool)
    tuned(pool)
    normal, first = (without_changing_parts(command) for command in launcher.commands[:2])
    assert first == normal
    pool.shutdown()


def test_every_setting_is_tried_on_top_of_the_best_so_far(tmp_path):
    pool, launcher = make_pool(tmp_path, free_mb=CARD_THAT_HOLDS_HALF, flash_attn="on")
    fewest = tuning.fewest_layers_in_ram(pool._inputs_with(pool.plan(pool.store.get(MODEL), None), {}), CONTEXT,
                                         tuning.ExpertLayers(LAYERS, 0, WEIGHTS_MB))
    middle = (fewest + LAYERS + 1) // 2
    assert 0 < fewest < middle < LAYERS
    launcher.speeds = speeds_with_split({None: 1.0, str(LAYERS): 1.2, str(middle): 2.0, str(fewest): 1.5})
    result = tuned(pool)
    assert [value["cpu_moe_layers"] for value in tried_values(result, "expert_split")] == [LAYERS, middle, fewest]
    assert result["winner"] == {"gpu_layers": "all", "cpu_moe_layers": middle, "fit": False, "batch": 1024, "ubatch": 1024,
                                "threads": 4, "kv_cache_type": "f16", "spec_type": "ngram-mod"}
    best = min(result["tries"], key=lambda entry: entry["request_seconds"])
    assert best["settings"] == result["winner"]
    runner = load_once(pool)
    command = launcher.commands[-1]
    assert [value_of(command, flag) for flag in ("-ngl", "-ncmoe", "--fit", "-b", "-ub", "-t", "-ctk", "--spec-type")] == [
        "all", str(middle), "off", "1024", "1024", "4", "f16", "ngram-mod"]
    assert value_of(command, "-tb") == "8" and server.ps_entry(runner)["speculative"] == "ngram-mod"
    pool.shutdown()


def speeds_with_split(split_speeds):
    def speeds(arguments):
        split = split_speeds[value_of(arguments, "-ncmoe")]
        batch = {"512": 1.0, "256": 0.5, "1024": 1.4, "2048": 1.0}[value_of(arguments, "-ub")]
        threads = {None: 1.0, "7": 1.0, "4": 1.5, "8": 0.8}[value_of(arguments, "-t")]
        cache = 1.3 if value_of(arguments, "-ctk") == "f16" else 1.0
        guess = 1.6 if value_of(arguments, "--spec-type") == "ngram-mod" else 1.0
        return 100.0 * split * batch * cache, 10.0 * split * threads * cache * guess
    return speeds


def test_a_gain_too_small_to_trust_keeps_the_current_settings_and_later_launches_as_they_were(tmp_path):
    pool, launcher = make_pool(tmp_path, TimedRuntime(lambda arguments: (100.0, 10.2 if "--spec-type" in arguments else 10.0)))
    result = tuned(pool)
    assert result["winner"] == {} and result["recorded"] and result["why"] == tuning.NOTHING_FASTER
    load_once(pool)
    assert without_changing_parts(launcher.commands[-1]) == without_changing_parts(launcher.commands[0])
    pool.shutdown()


def test_the_warm_up_and_the_measured_prompts_are_fixed_and_differ(tmp_path):
    pool, launcher = make_pool(tmp_path)
    tuned(pool)
    asked = [json.dumps(body, sort_keys=True) for body in launcher.asked]
    one_try = tuning.WARM_UPS + tuning.SAMPLES
    assert tuning.SAMPLES >= 3 and asked[:one_try] * (len(asked) // one_try) == asked and len(set(asked[:one_try])) == one_try
    assert all(body["cache_prompt"] is False and body["temperature"] == 0 for body in launcher.asked)


def lists_no_options(server: Path) -> None:
    server.parent.mkdir(parents=True, exist_ok=True)
    server.write_text("#!/bin/sh\necho 'usage: server'\n")
    server.chmod(0o755)


def in_turn(launcher, speeds):
    return lambda arguments: speeds[(len(launcher.asked) - 1) % len(speeds)]


def test_the_middle_of_the_measured_prompts_counts_and_the_warm_up_does_not(tmp_path):
    pool, launcher = make_pool(tmp_path)
    launcher.speeds = in_turn(launcher, [(1.0, 1.0), (900.0, 90.0), (50.0, 5.0), (100.0, 10.0)])
    first = tuned(pool)["tries"][0]
    assert (first["prompt_tokens_per_second"], first["reply_tokens_per_second"]) == (100.0, 10.0)


@pytest.mark.parametrize("lucky", [1, 2, 3])
def test_one_lucky_measurement_does_not_make_a_winner(tmp_path, lucky):
    pool, launcher = make_pool(tmp_path)
    steady, fast = (100.0, 10.0), (200.0, 20.0)
    with_luck = in_turn(launcher, [fast if turn == lucky else steady for turn in range(4)])
    launcher.speeds = lambda arguments: with_luck(arguments) if value_of(arguments, "-ub") == "2048" else steady
    result = tuned(pool)
    assert result["winner"] == {} and result["why"] == tuning.NOTHING_FASTER


@pytest.mark.parametrize("reply_speed, winner", [(10.5, {}), (11.0, {"batch": 1024, "ubatch": 256})])
def test_the_default_stays_unless_a_value_is_faster_by_the_margin(tmp_path, reply_speed, winner):
    pool, _ = make_pool(tmp_path, TimedRuntime(lambda arguments: (100.0, reply_speed if value_of(arguments, "-ub") == "256" else 10.0)))
    assert tuned(pool)["winner"] == winner


def test_the_result_file_says_what_was_tried_and_why_the_winner_won(tmp_path):
    pool, _ = make_pool(tmp_path, TimedRuntime(reads_fast_with_big_batches))
    lists_no_options(Path(pool.config.runner_binary))
    result = tuned(pool)
    written = json.loads((tmp_path / "state" / "tuning" / "mix_latest.json").read_text())
    assert result == {**written, "result_file": str(tmp_path / "state" / "tuning" / "mix_latest.json")}
    assert written["tries"][0]["setting"] == "current settings"
    assert [value["ubatch"] for value in tried_values(written, "batch")] == [256, 1024, 2048]
    assert why_skipped(written, "expert_cache") == [tuning.NO_EXPERT_CACHE]
    assert written["why"].endswith("27.50 s with these settings and 35.00 s with the current ones, 21% less")
    assert written["machine"]["card_names"] == ["Made Up 12G"]


def test_a_setting_stops_at_its_first_failure_and_the_others_go_on(tmp_path):
    pool, launcher = make_pool(tmp_path, TimedRuntime(lambda arguments: (100.0, 20.0 if "--spec-type" in arguments else 10.0),
                                                      fails=lambda arguments: value_of(arguments, "-ub") == "256"))
    result = tuned(pool)
    batch = [entry for entry in result["tries"] if entry["setting"] == "batch"]
    assert len(batch) == 1 and "exited" in batch[0]["failed"]
    assert why_skipped(result, "batch") == [tuning.EARLIER_FAILURE] * 2
    assert not any(value_of(command, "-ub") in ("1024", "2048") for command in launcher.commands)
    assert result["winner"] == {"spec_type": "ngram-mod"} and result["recorded"]


def test_current_settings_that_fail_end_the_tuning_with_nothing_saved(tmp_path):
    pool, launcher = make_pool(tmp_path, TimedRuntime(fails=lambda arguments: True))
    result = tuned(pool)
    assert len(launcher.launched) == 1 and not result["recorded"] and "could not be measured" in result["why"]
    assert not pool.tuning.has_winners and os.path.exists(result["result_file"])


def test_a_runtime_that_gives_no_speeds_is_a_failure(tmp_path):
    pool, _ = make_pool(tmp_path, TimedRuntime(lambda arguments: (math.inf, 10.0)))
    result = tuned(pool)
    assert "did not say how fast" in result["tries"][0]["failed"] and not result["recorded"]


@pytest.mark.parametrize("runtime", [
    lambda: TimedRuntime(hangs=lambda arguments: value_of(arguments, "-ub") == "256"),
    lambda: TimedRuntime(loading_when=lambda arguments: value_of(arguments, "-ub") == "256"),
])
def test_a_try_that_takes_too_long_is_stopped(tmp_path, runtime):
    pool, launcher = make_pool(tmp_path, runtime())
    result = pool.tune(pool.store.get(MODEL), Limits(try_seconds=8))
    failed = [entry for entry in result["tries"] if "failed" in entry]
    assert [entry["setting"] for entry in failed] == ["batch"] and "time limit" in failed[0]["failed"]
    assert all(process.returncode == -15 for process in launcher.launched)
    launcher.let_go.set()


def test_the_total_time_ends_the_tuning_and_the_best_so_far_is_saved(tmp_path):
    runtime = TimedRuntime(lambda arguments: (100.0, 20.0 if value_of(arguments, "-ub") == "256" else 10.0),
                           hangs=lambda arguments: value_of(arguments, "-ub") == "1024")
    pool, launcher = make_pool(tmp_path, runtime)
    result = pool.tune(pool.store.get(MODEL), Limits(try_seconds=WAIT_SECONDS, total_seconds=12))
    assert len(launcher.launched) == 3 and result["winner"] == {"batch": 1024, "ubatch": 256} and result["recorded"]
    assert why_skipped(result, "cache_type") == why_skipped(result, "guessing_ahead") == [tuning.OUT_OF_TIME]
    runtime.let_go.set()


@pytest.mark.parametrize("limits", [{"try_seconds": 0}, {"try_seconds": 901}, {"total_seconds": 7201}, {"total_seconds": math.nan},
                                    {"try_seconds": True}, {"total_seconds": "9"}])
def test_limits_out_of_bounds_are_refused(limits):
    with pytest.raises(ValueError):
        Limits(**limits)


def test_a_number_too_large_for_a_float_is_refused_in_the_config_as_well():
    with pytest.raises(ValueError, match="rope_scale must be at most"):
        Config(model_settings={MODEL: {"rope_scale": 10 ** 400}})


def test_a_value_that_needs_more_memory_than_is_free_is_never_launched(tmp_path):
    pool, launcher = make_pool(tmp_path, tensors=ONLY_DENSE, ram_mb=None, free_mb=512 + 10 + WEIGHTS_MB + 12)
    result = tuned(pool)
    assert why_skipped(result, "batch") == [tuning.UNREADABLE_RAM]
    assert [value["ubatch"] for value in tried_values(result, "batch")] == [256, 1024]
    assert not any(value_of(command, "-ub") == "2048" for command in launcher.commands)
    assert why_skipped(result, "cache_type") == [tuning.UNREADABLE_RAM] and result["recorded"]


def test_a_model_is_not_tuned_when_the_free_memory_cannot_be_read(tmp_path):
    pool, launcher = make_pool(tmp_path)

    def broken():
        raise OSError("made up fault")
    pool.memories = broken
    with pytest.raises(LoadTestRefused, match="could not be read"):
        tuned(pool)
    assert launcher.launched == []


def test_a_model_that_does_not_fit_in_the_free_memory_is_not_tuned(tmp_path):
    pool, launcher = make_pool(tmp_path, free_mb=530, ram_mb=530)
    with pytest.raises(LoadTestRefused, match="more memory than is free"):
        tuned(pool)
    assert launcher.launched == []


@pytest.mark.parametrize("settings, tensors, why", [
    ({"free_mb": CARD_THAT_HOLDS_IT}, EXPERTS_LAST, "the whole model fits on the cards"),
    ({"free_mb": CARD_THAT_HOLDS_HALF}, ONLY_DENSE, "the model has no expert layers"),
])
def test_the_split_is_only_tried_where_there_is_something_to_split(tmp_path, settings, tensors, why):
    pool, _ = make_pool(tmp_path, tensors=tensors, **settings)
    assert why_skipped(tuned(pool), "expert_split") == [why]


BY_HAND = [
    ({"model_settings": {MODEL: {"batch": 512}}}, "batch"),
    ({"extra_args": {MODEL: ["--ubatch-size=128"]}}, "batch"),
    ({"ubatch": 512}, "batch"),
    ({"model_settings": {MODEL: {"cpu_moe_layers": 8}}}, "expert_split"),
    ({"extra_args": {MODEL: ["-ncmoe", "8"]}}, "expert_split"),
    ({"model_settings": {MODEL: {"threads": 3}}}, "threads"),
    ({"model_settings": {MODEL: {"kv_cache_type": "q8_0"}}}, "cache_type"),
    ({"kv_cache_type": "q8_0"}, "cache_type"),
    ({"extra_args": {MODEL: ["-ctk", "q8_0"]}}, "cache_type"),
    ({"speculative": {MODEL: {}}}, "guessing_ahead"),
    ({"extra_args": {MODEL: ["--spec-type", "ngram-mod"]}}, "guessing_ahead"),
]


@pytest.mark.parametrize("settings, setting", BY_HAND)
def test_a_setting_set_by_hand_is_not_tried(tmp_path, settings, setting):
    pool, _ = make_pool(tmp_path, free_mb=CARD_THAT_HOLDS_HALF, **settings)
    result = tuned(pool)
    assert why_skipped(result, setting) == [tuning.BY_HAND] and tried_values(result, setting) == []


EVERYTHING = {"gpu_layers": "all", "cpu_moe_layers": 8, "fit": False, "batch": 2048, "ubatch": 2048, "threads": 4,
              "kv_cache_type": "f16", "spec_type": "ngram-mod"}


def save_winner(pool, settings, **request):
    pool.tuning.note_winner(pool._tuning_key(pool.plan(pool.store.get(MODEL), None, **request)),
                            {"model": MODEL, "settings": settings, "why": "made up"})


@pytest.mark.parametrize("settings, setting", BY_HAND)
def test_a_value_set_by_hand_after_the_tuning_wins_at_the_next_launch(tmp_path, settings, setting):
    pool, launcher = make_pool(tmp_path, free_mb=CARD_THAT_HOLDS_HALF, flash_attn="on", **settings)
    save_winner(pool, EVERYTHING)
    used = load_once(pool).plan.tuned.settings
    split_in_extra_args = setting == "expert_split" and "extra_args" in settings
    left_out = {*tuning.TUNED_KEYS[setting], *(["threads"] if split_in_extra_args else [])}
    assert set(used) == set(EVERYTHING) - left_out
    by_hand, _ = make_pool(tmp_path, TimedRuntime(), free_mb=CARD_THAT_HOLDS_HALF, flash_attn="on", **settings)
    load_once(by_hand)
    flags = {"batch": ("-b", "-ub"), "expert_split": ("-ncmoe", "-ngl", "--fit"), "threads": ("-t",), "cache_type": ("-ctk",),
             "guessing_ahead": ("--spec-type",)}[setting]
    assert [value_of(launcher.commands[0], flag) for flag in flags] == [value_of(by_hand.launcher.commands[0], flag) for flag in flags]
    pool.shutdown()
    by_hand.shutdown()


def test_what_a_request_asks_for_wins_over_the_tuning(tmp_path):
    pool, launcher = make_pool(tmp_path)
    save_winner(pool, {"batch": 2048, "ubatch": 2048, "kv_cache_type": "f16"})
    load_once(pool, load_options={"batch": 300})
    assert [value_of(launcher.commands[0], flag) for flag in ("-b", "-ub", "-ctk")] == ["300", "512", "f16"]
    pool.shutdown()


def test_the_winner_survives_a_restart(tmp_path):
    pool, _ = make_pool(tmp_path, TimedRuntime(reads_fast_with_big_batches))
    tuned(pool)
    again, launcher = make_pool(tmp_path)
    load_once(again)
    assert value_of(launcher.commands[0], "-ub") == "2048"
    again.shutdown()


@pytest.mark.parametrize("change", [
    lambda pool: setattr(pool, "card_names", lambda: ["Another Card"]),
    lambda pool: setattr(pool, "memories", lambda: [GpuMemory(total_mb=24576, used_mb=0)]),
    lambda pool: setattr(pool, "processor", eight_cores(16)),
    lambda pool: os.utime(pool.store.get(MODEL).model_path, (1, 1)),
])
def test_another_machine_or_another_model_file_does_not_use_the_winner(tmp_path, change):
    pool, launcher = make_pool(tmp_path)
    save_winner(pool, {"batch": 2048, "ubatch": 2048})
    change(pool)
    runner = load_once(pool)
    assert value_of(launcher.commands[0], "-ub") == "512" and runner.plan.tuned.why == tuning.NOT_TUNED
    pool.shutdown()


def test_the_winner_is_for_that_model_and_for_the_card_only(tmp_path):
    pool, launcher = make_pool(tmp_path)
    save_winner(pool, {"batch": 2048, "ubatch": 2048})
    load_once(pool, OTHER)
    load_once(pool, cpu_only=True)
    assert [value_of(command, "-ub") for command in launcher.commands] == ["512", "512"]
    pool.shutdown()


def card_that_just_holds(pool, settings):
    inputs = pool._inputs_with(pool.plan(pool.store.get(MODEL), None), settings)
    free_mb = tuning.needed_mb(inputs, CONTEXT) + inputs.overhead_mb + MARGIN_FLOOR_MB
    return GpuMemory(total_mb=12288, used_mb=12288 - free_mb)


@pytest.mark.parametrize("larger", [{"kv_cache_type": "f16"}, {"batch": 2048, "ubatch": 2048},
                                    {"gpu_layers": "all", "cpu_moe_layers": 4, "fit": False}])
def test_a_winner_that_would_move_a_model_off_the_card_is_left_out_and_the_log_says_why(tmp_path, caplog, larger):
    pool, launcher = make_pool(tmp_path)
    save_winner(pool, {**larger, "spec_type": "ngram-mod"})
    card = card_that_just_holds(pool, {})
    pool.memories = lambda: [card]
    runner = load_once(pool)
    assert [value_of(launcher.commands[0], flag) for flag in ("-ctk", "-ub", "-ncmoe", "--fit")] == ["q8_0", "512", None, None]
    assert runner.plan.tuned.settings == {"spec_type": "ngram-mod"} and tuning.LEAVES_THE_CARDS in caplog.text
    pool.shutdown()


def test_a_winner_is_left_out_when_the_free_ram_it_would_need_is_unknown(tmp_path):
    pool, launcher = make_pool(tmp_path)
    save_winner(pool, {"kv_cache_type": "f16", "spec_type": "ngram-mod"})
    pool.ram = lambda: None
    full = GpuMemory(total_mb=12288, used_mb=12288 - 530)
    pool.memories = lambda: [full]
    runner = load_once(pool)
    assert value_of(launcher.commands[0], "-ctk") == "q8_0" and runner.plan.tuned.settings == {"spec_type": "ngram-mod"}
    pool.shutdown()


def test_a_winner_that_still_fits_on_the_card_is_used(tmp_path):
    pool, launcher = make_pool(tmp_path)
    save_winner(pool, {"kv_cache_type": "f16"})
    card = card_that_just_holds(pool, {"kv_cache_type": "f16"})
    pool.memories = lambda: [card]
    load_once(pool)
    assert value_of(launcher.commands[0], "-ctk") == "f16"
    pool.shutdown()


def test_a_value_that_would_move_the_model_off_the_card_is_not_tried(tmp_path):
    pool, launcher = make_pool(tmp_path)
    card = card_that_just_holds(pool, {})
    pool.memories = lambda: [card]
    result = tuned(pool)
    assert why_skipped(result, "cache_type") == [tuning.LEAVES_THE_CARDS]
    assert not any(value_of(command, "-ctk") == "f16" for command in launcher.commands)


def test_a_split_that_no_longer_fits_keeps_more_layers_in_ram(tmp_path):
    pool, launcher = make_pool(tmp_path, free_mb=CARD_THAT_HOLDS_HALF)
    save_winner(pool, {"gpu_layers": "all", "cpu_moe_layers": 1, "fit": False})
    load_once(pool)
    assert int(value_of(launcher.commands[0], "-ncmoe")) > 1
    pool.shutdown()


def test_a_winner_that_does_not_load_is_loaded_without(tmp_path):
    pool, launcher = make_pool(tmp_path, TimedRuntime(fails=lambda arguments: value_of(arguments, "-ub") == "2048"))
    save_winner(pool, {"batch": 2048, "ubatch": 2048})
    runner = load_once(pool)
    assert [value_of(command, "-ub") for command in launcher.commands] == ["2048", "512"]
    assert runner.alive and runner.plan.tuned.describe() == {"settings": {}, "why": tuning.WINNER_DID_NOT_LOAD}
    pool.shutdown()


def fails_with_big_batches(arguments):
    return value_of(arguments, "-ub") == "2048"


@pytest.mark.parametrize("holder, asked, is_kept", [
    ("plain", {"load_options": {"threads": 1}}, True), ("plain", {"ctx": 2048}, True), ("plain", {}, False),
    ("", {"load_options": {"threads": 1}}, False)])
def test_what_a_restricted_key_asks_for_never_marks_a_tuning_as_failed(tmp_path, holder, asked, is_kept):
    pool, _ = make_pool(tmp_path, TimedRuntime(fails=fails_with_big_batches))
    save_winner(pool, {"batch": 2048, "ubatch": 2048})
    runner, _ = pool.acquire(pool.store.get(MODEL), asked.get("ctx"), load_options=asked.get("load_options"), holder=holder)
    assert runner.plan.tuned.why == tuning.WINNER_DID_NOT_LOAD
    assert ("failed" not in pool.tuning.describe()[0]) is is_kept
    pool.shutdown()


def test_a_winner_that_did_not_load_is_not_used_again_until_a_new_tuning(tmp_path):
    pool, launcher = make_pool(tmp_path, TimedRuntime(fails=fails_with_big_batches))
    save_winner(pool, {"batch": 2048, "ubatch": 2048})
    load_once(pool)
    pool.unload(MODEL)
    assert load_once(pool).plan.tuned.describe() == {"settings": {}, "why": tuning.WINNER_FAILED_EARLIER}
    assert [value_of(command, "-ub") for command in launcher.commands] == ["2048", "512", "512"]
    assert "exited" in pool.tuning.describe()[0]["failed"]
    pool.shutdown()
    again, launcher = make_pool(tmp_path, TimedRuntime(reads_fast_with_big_batches))
    load_once(again)
    assert [value_of(command, "-ub") for command in launcher.commands] == ["512"]
    again.unload(MODEL)
    tuned(again)
    assert load_once(again).plan.tuned.settings == {"batch": 2048, "ubatch": 2048}
    again.shutdown()


def test_a_winner_is_kept_when_the_model_does_not_load_without_it_either(tmp_path):
    pool, launcher = make_pool(tmp_path, TimedRuntime(fails=lambda arguments: True))
    save_winner(pool, {"batch": 2048, "ubatch": 2048})
    with pytest.raises(LoadError):
        load_once(pool)
    launcher.fails = lambda arguments: False
    assert load_once(pool).plan.tuned.why == tuning.WINNER_USED
    pool.shutdown()


def test_a_failed_winner_that_cannot_be_written_down_is_still_not_used_again(tmp_path):
    pool, launcher = make_pool(tmp_path, TimedRuntime(fails=fails_with_big_batches))
    save_winner(pool, {"batch": 2048, "ubatch": 2048})
    (tmp_path / "state" / "tuning.json.partial").mkdir()
    assert load_once(pool).alive
    pool.unload(MODEL)
    load_once(pool)
    assert [value_of(command, "-ub") for command in launcher.commands] == ["2048", "512", "512"]
    pool.shutdown()


def test_a_fault_while_the_winner_is_read_loads_without_it(tmp_path):
    pool, launcher = make_pool(tmp_path)
    save_winner(pool, {"batch": 2048, "ubatch": 2048})
    pool.tuning.winner = lambda key: 1 / 0
    assert load_once(pool).plan.tuned.why == tuning.CHOICE_FAILED and value_of(launcher.commands[0], "-ub") == "512"
    pool.shutdown()


def test_the_tuning_never_changes_the_automatic_context(tmp_path):
    pool, _ = make_pool(tmp_path, auto_ctx=True, default_ctx=2048)
    before = pool.plan(pool.store.get(MODEL), None)
    save_winner(pool, EVERYTHING)
    after = pool.plan(pool.store.get(MODEL), None)
    assert (after.ctx, after.ctx_origin, after.key) == (before.ctx, before.ctx_origin, before.key)


@pytest.mark.parametrize("name, settings, why", [
    ("nomic-embed-text:latest", {}, "embedding"),
    (MODEL, {"folder": "build"}, "not a release"),
    (MODEL, {"model_settings": {MODEL: {"ctx": 1024}}}, "too short"),
    (MODEL, {"model_settings": {MODEL: {"parallel": 4}}}, "too short"),
    (MODEL, {"metadata": {"general.architecture": "mix", "mix.context_length": CONTEXT, "general.file_type": 15}}, "attention shape"),
])
def test_a_model_that_cannot_be_tuned_is_refused_and_nothing_is_unloaded(tmp_path, name, settings, why):
    pool, launcher = make_pool(tmp_path, **settings)
    idle = load_once(pool, OTHER)
    with pytest.raises(LoadTestRefused, match=why):
        pool.tune(pool.store.get(name), Limits())
    assert idle.alive and len(launcher.launched) == 1
    pool.shutdown()


def test_a_model_with_a_projector_is_not_tried_with_guessing_ahead(tmp_path):
    pool, _ = make_pool(tmp_path, projector={"general.architecture": "clip"}, free_mb=2000)
    assert "text models" in why_skipped(tuned(pool), "guessing_ahead")[0]


def test_a_processor_model_is_tuned_for_requests_that_run_it_there(tmp_path):
    runtime = TimedRuntime(lambda arguments: (100.0, 20.0 if value_of(arguments, "-t") == "4" else 10.0))
    pool, launcher = make_pool(tmp_path, runtime)
    result = tuned(pool, cpu_only=True)
    assert result["winner"] == {"threads": 4} and why_skipped(result, "expert_split") and why_skipped(result, "guessing_ahead")
    load_once(pool, cpu_only=True)
    load_once(pool)
    assert [value_of(command, "-t") for command in launcher.commands[-2:]] == ["4", None]
    pool.shutdown()


def test_a_tuning_is_refused_while_a_model_is_answering(tmp_path):
    pool, launcher = make_pool(tmp_path)
    busy, _ = pool.acquire(pool.store.get(OTHER), None)
    with pytest.raises(LoadTestRefused, match="start the tuning when it is done"):
        tuned(pool)
    assert busy.alive and len(launcher.launched) == 1
    pool.shutdown()


@pytest.mark.parametrize("stuck", ["loading_when", "hangs"])
def test_a_request_stops_the_tuning_and_nothing_is_saved(tmp_path, stuck):
    runtime = TimedRuntime(**{stuck: lambda arguments: value_of(arguments, "-ub") == "256"})
    pool, launcher = make_pool(tmp_path, runtime)
    outcome = {}
    tuner = threading.Thread(target=lambda: outcome.update(tuned(pool)), daemon=True)
    tuner.start()
    wait_until(lambda: len(launcher.launched) == 2 and (stuck == "loading_when" or len(launcher.asked) == 2 + tuning.SAMPLES))
    with pytest.raises(LoadTestRefused, match="already running"):
        tuned(pool)
    asked_at = time.monotonic()
    other = load_once(pool, OTHER)
    assert time.monotonic() - asked_at < WAIT_SECONDS / 2
    tuner.join(WAIT_SECONDS)
    assert outcome["interrupted"] and not outcome["recorded"] and not pool.tuning.has_winners
    assert other.alive and launcher.launched[1].returncode == -15 and len(launcher.launched) == 3
    runtime.let_go.set()
    pool.shutdown()


def wait_until(condition, seconds=WAIT_SECONDS):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.02)


def test_a_winner_that_cannot_be_written_is_not_reported_as_saved(tmp_path):
    pool, _ = make_pool(tmp_path, TimedRuntime(reads_fast_with_big_batches))
    (tmp_path / "state" / "tuning.json.partial").mkdir(parents=True)
    result = tuned(pool)
    assert not result["recorded"] and "could not be written" in result["why"] and not pool.tuning.has_winners


GOOD = {"model": MODEL, "settings": {"batch": 2048, "ubatch": 2048}, "why": "made up"}


@pytest.mark.parametrize("bad", [7, None, {}, {**GOOD, "settings": 1}, {**GOOD, "settings": {"batch": 0}}, {**GOOD, "why": None},
                                 {**GOOD, "settings": {"model": "x"}}, {**GOOD, "settings": {"spec_type": "other"}},
                                 {**GOOD, "settings": {"kv_cache_type": ["f16"]}}, {**GOOD, "settings": {"kv_cache_type": "q4_0"}},
                                 {**GOOD, "settings": {"batch": 10 ** 12, "ubatch": 2048}},
                                 {**GOOD, "settings": {"batch": 2048, "ubatch": 10 ** 12}},
                                 {**GOOD, "settings": {"batch": 2048.0}}, {**GOOD, "settings": {"gpu_layers": 10 ** 12}},
                                 {**GOOD, "settings": {"fit": True}}, {**GOOD, "settings": {"threads": 0}}, {**GOOD, "failed": 1}])
def test_a_bad_saved_winner_is_dropped_alone(tmp_path, bad):
    path = tmp_path / "tuning.json"
    path.write_text(json.dumps({"winners": {"bad": bad, "good": GOOD}}))
    assert TuningRecords(path).winners == {"good": GOOD}


@pytest.mark.parametrize("settings, cpu_only, used", [
    ({"threads": 100000}, True, False), ({"threads": 9}, True, False), ({"threads": 8}, True, True),
    ({"gpu_layers": "all", "cpu_moe_layers": 10 ** 12, "fit": False}, False, False),
    ({"gpu_layers": "all", "cpu_moe_layers": LAYERS, "fit": False}, False, True),
])
def test_a_winner_beyond_the_cores_or_the_layers_is_not_used(tmp_path, settings, cpu_only, used):
    before, _ = make_pool(tmp_path, free_mb=CARD_THAT_HOLDS_HALF)
    save_winner(before, settings, cpu_only=cpu_only)
    pool, launcher = make_pool(tmp_path, free_mb=CARD_THAT_HOLDS_HALF)
    runner = load_once(pool, cpu_only=cpu_only)
    assert runner.plan.tuned.describe() == ({"settings": settings, "why": tuning.WINNER_USED} if used
                                            else {"settings": {}, "why": tuning.WINNER_OUT_OF_BOUNDS})
    assert len(launcher.launched) == 1
    pool.shutdown()


@pytest.mark.parametrize("content", ["not json", "[]", "{}", '{"winners": []}'])
def test_a_broken_file_of_winners_starts_over(tmp_path, content):
    path = tmp_path / "tuning.json"
    path.write_text(content)
    assert not TuningRecords(path).has_winners


def test_the_oldest_winners_go_first(tmp_path):
    records = TuningRecords(tmp_path / "tuning.json")
    for number in range(tuning.KEPT_WINNERS + 1):
        records.winners[str(number)] = GOOD
    records.note_winner("new", GOOD)
    assert len(records.winners) == tuning.KEPT_WINNERS and "0" not in records.winners and "new" in records.winners


def test_dense_layers_at_the_start_hold_no_experts():
    experts = tuning.ExpertLayers(layers=10, dense_first=2, expert_mb=800)
    assert [experts.in_ram_mb(count) for count in (0, 2, 3, 10)] == [0, 0, 100, 800]


def test_a_split_needs_room_in_ram_as_well():
    inputs = SizingInputs(shapes=(KvShape(0, 0, 0),), cache_type="q8_0", weights_mb=1000, off_device_mb=0, expert_mb=800,
                          reading=MemoryReading((1112,), 1112, None), cpu_only=False, model_limit=0, overhead_mb=0, ubatch=1, heads=1,
                          flash_attention=True, good_enough=1)
    experts = tuning.ExpertLayers(8, 0, 800)
    assert [count for count in range(9) if tuning.split_fits(inputs, 256, experts, count)] == [4, 5, 6]


def test_the_speeds_are_weighed_as_one_request():
    assert Speeds(100.0, 10.0).request_seconds == 35.0
    assert Speeds(100.0, 11.0).is_clearly_faster_than(Speeds(100.0, 10.0))
    assert not Speeds(200.0, 8.0).is_clearly_faster_than(Speeds(100.0, 10.0))


@pytest.fixture
def running(tmp_path):
    engine = RunningEngine(tmp_path, {}, runner_binary=str(tmp_path / PINNED / "arty-runtime-server"), auto_ctx=False,
                           default_keep_alive="-1", default_ctx=CONTEXT, vram_budget_mb=100000)
    engine.launcher = engine.engine.pool.launcher = TimedRuntime(reads_fast_with_big_batches)
    engine.engine.pool.card_names = lambda: ["Made Up 12G"]
    yield engine
    engine.close()


def ask_for_a_tuning(running, headers=None, **body):
    request = urllib.request.Request(f"{running.url}/api/tune", data=json.dumps({"model": OTHER, **body}).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def test_the_route_tunes_and_the_state_routes_show_the_winner(running):
    assert http_json(f"{running.url}/api/status")["tuning"] == []
    result = ask_for_a_tuning(running)
    assert result["winner"] == {"batch": 2048, "ubatch": 2048}
    http_json(f"{running.url}/api/generate", {"model": OTHER})
    status = http_json(f"{running.url}/api/status")
    assert [(entry["model"], entry["settings"]) for entry in status["tuning"]] == [(OTHER, result["winner"])]
    assert status["loaded"][0]["tuned"] == {"settings": result["winner"], "why": tuning.WINNER_USED}


@pytest.mark.parametrize("body, status", [({"model": ""}, 400), ({"model": "gone"}, 404), ({"try_seconds": 0}, 400),
                                          ({"total_seconds": 10 ** 6}, 400), ({"model": "nomic-embed-text"}, 409)])
def test_the_route_refuses_what_it_cannot_tune(running, body, status):
    assert error_of(lambda: ask_for_a_tuning(running, **body))[0] == status
    assert running.launcher.launched == []


@pytest.mark.parametrize("name, longest", [("try_seconds", 900), ("total_seconds", 7200)])
def test_the_route_says_the_longest_time_for_a_number_too_large_for_a_float(running, name, longest):
    status, answer = error_of(lambda: ask_for_a_tuning(running, **{name: 10 ** 400}))
    assert status == 400 and answer["error"] == f"{name} must be at most {longest}"


@pytest.mark.parametrize("stuck", ["loading_when", "hangs"])
def test_a_client_that_goes_away_stops_the_tuning_and_nothing_is_saved(running, stuck):
    runtime = TimedRuntime(**{stuck: lambda arguments: value_of(arguments, "-ub") == "256"})
    pool = running.engine.pool
    pool.launcher = runtime
    body = json.dumps({"model": OTHER}).encode()
    with socket.create_connection(running.http.server_address) as client:
        client.sendall(b"POST /api/tune HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                       + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
        wait_until(lambda: len(runtime.launched) == 2 and (stuck == "loading_when" or len(runtime.asked) == 2 + tuning.SAMPLES))
        time.sleep(1)
        assert runtime.launched[1].returncode is None
    wait_until(lambda: runtime.launched[1].returncode == -15 and not pool.test_lock.locked(), WAIT_SECONDS / 2)
    report, = (pool.state_dir / "tuning").iterdir()
    assert "went away" in json.loads(report.read_text())["interrupted"]
    assert len(runtime.launched) == 2 and not pool.tuning.has_winners
    runtime.let_go.set()


def test_only_the_engine_s_own_machine_starts_a_tuning(running, monkeypatch):
    status, answer = error_of(lambda: ask_for_a_tuning(running, {"X-Forwarded-For": "127.0.0.1"}))
    assert status == 403 and "tuning" in answer["error"]
    monkeypatch.setattr(server, "is_this_machine", lambda address: False)
    status, answer = error_of(lambda: ask_for_a_tuning(running))
    assert status == 403 and "own machine" in answer["error"] and running.launcher.launched == []
