import json
import threading
from dataclasses import replace
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from arty_engine import store
from arty_engine.autoctx import VISION_BUFFER_MB
from arty_engine.gguf import GgufInfo
from arty_engine.server import make_handler
from arty_engine.store import Model
from arty_engine.suggest import Candidate, Room, answer_for, fit_of, identity_of, ranked
from engine_harness import error_of, http_json
from fake_machines import big_desktop, engine_on, integrated_amd, old_nvidia, small_laptop
from fake_store import EMBED, INLINE_VISION, QWEN3, add_model
from test_autoctx import MOE

MIB = 1024 * 1024
SOURCES = {"tiny": "hf.co/acme/Tiny-0.6B-GGUF:Q4_K_M", "little": "hf.co/acme/Little-1.7B-GGUF:Q4_K_M",
           "small": "hf.co/acme/Small-3B-GGUF:Q4_K_M", "middle": "hf.co/acme/Middle-14B-GGUF:Q4_K_M",
           "sparse": "hf.co/acme/Sparse-30B-A3B-GGUF:Q4_K_M", "huge": "hf.co/acme/Huge-70B-GGUF:Q4_K_M"}


@pytest.fixture
def catalogue(tmp_path):
    def write(sources=SOURCES) -> str:
        path = tmp_path / "names.json"
        path.write_text(json.dumps({name: {"source": source, "model_sha256": "a" * 64} for name, source in sources.items()}))
        return str(path)
    return write


@pytest.fixture
def ask():
    running = []

    def post(engine, **body):
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
        running.append((server, engine))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return http_json(f"http://127.0.0.1:{server.server_address[1]}/api/suggest", body)

    yield post
    for server, engine in running:
        server.shutdown()
        server.server_close()
        engine.pool.shutdown()


def names_in(answer):
    return [entry["model"].removesuffix(":latest") for entry in answer["models"]]


def why_left_out(answer):
    return {entry["model"].removesuffix(":latest"): entry["why"] for entry in answer["left_out"]}


def test_a_4_gb_laptop_gets_the_fastest_of_the_larger_small_models(tmp_path, monkeypatch, catalogue, ask):
    answer = ask(small_laptop(tmp_path, monkeypatch, short_names_file=catalogue()), num_ctx=8192)
    assert answer["weak_machine"] and answer["usable_mb"] == 3900 - 512 - 700
    assert names_in(answer) == ["little", "small", "tiny"]
    assert answer["suggested"]["pull"] == "little:latest" and answer["suggested"]["estimated"]
    assert answer["why"].startswith("little:latest comes first as the fastest")
    assert "is usable on the card" in why_left_out(answer)["middle"]


def test_leaving_room_for_a_longer_context_leaves_the_3b_model_out(tmp_path, monkeypatch, catalogue, ask):
    answer = ask(small_laptop(tmp_path, monkeypatch, short_names_file=catalogue()), num_ctx=16384)
    assert names_in(answer) == ["little", "tiny"] and "small" in why_left_out(answer)


def test_an_integrated_amd_chip_is_sized_by_the_memory_it_shares(tmp_path, monkeypatch, catalogue, ask):
    answer = ask(integrated_amd(tmp_path, monkeypatch, short_names_file=catalogue()))
    assert (answer["backend"], answer["device_kind"], answer["weak_machine"]) == ("vulkan", "integrated", True)
    assert answer["usable_mb"] == 6000 - 700
    assert names_in(answer) == ["little", "small", "tiny"]
    assert "integrated graphics" in answer["suggested"]["why"]


def test_an_integrated_chip_with_plenty_of_memory_gets_the_sparse_model(tmp_path, monkeypatch, catalogue, ask):
    engine = integrated_amd(tmp_path, monkeypatch, short_names_file=catalogue(), vram_budget_mb=64000)
    engine.pool.ram = lambda: 60000
    answer = ask(engine)
    assert names_in(answer)[0] == "sparse" and answer["suggested"]["sparse"] and answer["suggested"]["fits"] == "fits"


def test_an_old_nvidia_card_gets_a_small_model_on_vulkan(tmp_path, monkeypatch, catalogue, ask):
    answer = ask(old_nvidia(tmp_path, monkeypatch, short_names_file=catalogue()), num_ctx=8192)
    assert (answer["backend"], answer["device_kind"], answer["usable_mb"]) == ("vulkan", "discrete", 4000 - 512 - 700)
    assert answer["suggested"]["model"] == "little:latest" and answer["advice"].endswith("older NVIDIA card with vulkan")


def test_a_big_desktop_gets_the_sparse_model_over_the_dense_one_and_never_the_tiny_one(tmp_path, monkeypatch, catalogue, ask):
    answer = ask(big_desktop(tmp_path, monkeypatch, short_names_file=catalogue()))
    assert not answer["weak_machine"] and names_in(answer)[0] == "sparse"
    assert answer["suggested"]["read_per_token_mb"] < answer["suggested"]["size_mb"] / 5
    assert "it is sparse" in answer["suggested"]["why"] and names_in(answer).index("tiny") > 0
    assert "huge" in why_left_out(answer)


def test_the_processor_is_asked_for_with_num_gpu_0(tmp_path, monkeypatch, catalogue, ask):
    answer = ask(big_desktop(tmp_path, monkeypatch, short_names_file=catalogue()), num_gpu=0)
    assert answer["device"] == "processor" and answer["usable_mb"] == 30000 and answer["weak_machine"]
    assert answer["suggested"]["why"].count("in processor memory") == 1


def test_unreadable_memory_suggests_nothing_and_says_so(tmp_path, monkeypatch, catalogue, ask):
    answer = ask(engine_on(tmp_path, monkeypatch, tmp_path / "bare", ram=(None, None), short_names_file=catalogue()))
    assert answer["suggested"] is None and answer["usable_mb"] is None and "could not be read" in answer["why"]
    assert len(answer["left_out"]) == len(SOURCES)


def test_an_engine_that_knows_no_model_says_nothing_fits(tmp_path, monkeypatch, ask):
    answer = ask(small_laptop(tmp_path, monkeypatch))
    assert answer["suggested"] is None and answer["models"] == [] and "no model the engine knows" in answer["why"]


def test_a_name_without_a_size_is_left_out_and_embedding_models_are_not_listed(tmp_path, monkeypatch, catalogue, ask):
    sources = {"nameless": "hf.co/acme/Model-GGUF:Q4_K_M", "vectors": "hf.co/acme/Vectors-Embedding-0.6B-GGUF:Q8_0",
               "plain": "hf.co/acme/Plain-1B-GGUF"}
    answer = ask(small_laptop(tmp_path, monkeypatch, short_names_file=catalogue(sources)))
    assert names_in(answer) == ["plain"] and "does not say how large" in why_left_out(answer)["nameless"]
    assert "vectors" not in why_left_out(answer)


@pytest.mark.parametrize("value", [0, "big", 10 ** 400])
def test_a_context_that_makes_no_sense_is_refused(tmp_path, monkeypatch, ask, value):
    assert error_of(lambda: ask(small_laptop(tmp_path, monkeypatch), num_ctx=value))[0] == 400


def test_installed_models_are_read_from_the_store(tmp_path, monkeypatch, catalogue, ask):
    monkeypatch.setattr(store, "sync_folder", lambda folder: None)
    own = tmp_path / "own"
    add_model(own, "small", "latest", QWEN3, {"blk.0.w": (10, 10)})
    add_model(own, "hidden", "latest", QWEN3, {"blk.0.w": (10, 10)})
    add_model(own, "vectors", "latest", EMBED, {"blk.0.w": (10, 10)})
    add_model(own, "inline", "latest", INLINE_VISION, {"blk.0.w": (10, 10), "v.blk.0.w": (10, 10)})
    engine = small_laptop(tmp_path, monkeypatch, short_names_file=catalogue({"small": SOURCES["small"]}), internal_models=["hidden"])
    answer = ask(engine)
    assert names_in(answer) == ["small"] and list(why_left_out(answer)) == ["inline"]
    entry = answer["suggested"]
    assert entry["installed"] and entry["pull"] is None and not entry["estimated"] and entry["parameters"] == 100
    assert entry["label"] and entry["memory_needed_mb"] == 1020


def sized_file(mebibytes):
    return SimpleNamespace(stat=lambda: SimpleNamespace(st_size=mebibytes * MIB))


def installed(name, metadata, weights_mb, parameters, expert_mb=0, source=""):
    info = GgufInfo(3, metadata, parameter_count=parameters, expert_bytes=expert_mb * MIB)
    return Model(name=f"{name}:latest", root=Path("."), digest="", manifest={"source": {"name": source}},
                 modified_at=datetime.now(timezone.utc),
                 size=weights_mb * MIB, model_path=sized_file(weights_mb), projector_path=None, gguf=info)


def with_installed(engine, *models):
    engine.listed_models = lambda: list(models)
    return engine


def test_an_installed_sparse_model_reads_only_the_experts_it_uses_and_may_keep_them_in_ram(tmp_path, monkeypatch, ask):
    engine = with_installed(big_desktop(tmp_path, monkeypatch), installed("experts", MOE, 40000, 80_000_000_000, expert_mb=36000),
                            installed("dense", QWEN3, 40000, 80_000_000_000))
    answer = ask(engine)
    assert names_in(answer) == ["experts"] and "dense" in why_left_out(answer)
    assert answer["suggested"]["read_per_token_mb"] == 4000 + 36000 * 8 // 128 and answer["suggested"]["fits"] == "partly"
    assert "experts can sit in processor memory" in answer["suggested"]["why"]


def test_the_checks_decide_on_a_weak_machine(tmp_path, monkeypatch, ask):
    report = tmp_path / "bench.json"
    report.write_text(json.dumps({"code:tiny": {"passed": 6, "cases": 8}, "code:little": {"passed": 1, "cases": 8},
                                  "code:small": {"passed": 7, "cases": 8}, "speed:tiny": {"generate_tokens_per_second": 90.5}}))
    engine = with_installed(small_laptop(tmp_path, monkeypatch, bench_report=str(report)),
                            installed("tiny", QWEN3, 350, 600_000_000), installed("little", QWEN3, 990, 1_700_000_000),
                            installed("small", QWEN3, 1600, 3_000_000_000))
    answer = ask(engine)
    assert names_in(answer) == ["tiny", "small"]
    assert answer["suggested"]["checks"] == {"passed": 6, "cases": 8}
    assert answer["suggested"]["measured_tokens_per_second"] == 90.5
    assert "passed only 1 of 8" in why_left_out(answer)["little"]


@pytest.mark.parametrize("result", [{"skipped": "no sandbox"}, {"passed": 3, "cases": 0}, {"passed": 9, "cases": 8},
                                    {"passed": True, "cases": 1}, "text"])
def test_a_bench_result_without_usable_counts_is_no_check(tmp_path, monkeypatch, ask, result):
    report = tmp_path / "bench.json"
    report.write_text(json.dumps({"code:tiny": result}))
    engine = with_installed(small_laptop(tmp_path, monkeypatch, bench_report=str(report)), installed("tiny", QWEN3, 350, 6))
    assert ask(engine)["suggested"]["checks"] is None


def candidate(name, parameters, read_mb, **fields):
    return Candidate(name, parameters, fields.pop("weights_mb", read_mb), read_mb, fields.pop("beside_mb", 0), 4096, **fields)


def test_a_dense_model_never_counts_as_fitting_partly():
    room = Room("on the card", 1000, 5000)
    assert fit_of(candidate("dense", 1, 1001), room) == "too big" and fit_of(candidate("dense", 1, 1000), room) == "fits"
    sparse = candidate("sparse", 1, 300, weights_mb=4000, sparse=True, kept_on_card_mb=900, beside_mb=100)
    assert fit_of(sparse, room) == "partly"
    assert fit_of(sparse, Room("on the card", 999, 5000)) == "too big"


ROOMY, WEAK = Room("on the card", 5000, 5000, is_weak=False), Room("on the card", 5000, 5000)


def test_an_installed_model_comes_before_an_equal_one_that_has_to_be_pulled():
    models = [candidate("a", 1, 100, installed=False), candidate("b", 1, 100)]
    assert [model.name for model in ranked(models, WEAK)] == ["b", "a"]


def test_a_tiny_model_that_passes_the_checks_does_not_win_on_a_roomy_machine():
    models = [candidate("tiny", 6, 100, checks=(8, 8)), candidate("large", 300, 2000)]
    assert [model.name for model in ranked(models, ROOMY)] == ["large", "tiny"]
    assert [model.name for model in ranked(models, WEAK)] == ["tiny", "large"]


def test_every_model_left_out_says_why():
    answer = answer_for([candidate("big", 1, 5000)], [{"model": "odd", "why": "unread"}], Room("on the card", 1000))
    assert [entry["model"] for entry in answer["left_out"]] == ["odd", "big"] and all(entry["why"] for entry in answer["left_out"])


def quants_of(repo, *quants):
    return {f"{repo.lower()}-{quant.lower()}": f"hf.co/acme/{repo}-GGUF:{quant}" for quant in quants}


def test_the_best_quant_that_fits_is_the_only_one_of_its_model(tmp_path, monkeypatch, catalogue, ask):
    sources = {**quants_of("Middle-14B", "IQ1_S", "IQ2_M", "Q4_K_M", "Q6_K"), "huge-q6": "hf.co/acme/Huge-70B-GGUF:Q6_K"}
    answer = ask(big_desktop(tmp_path, monkeypatch, short_names_file=catalogue(sources)), num_ctx=8192)
    assert names_in(answer) == ["middle-14b-q6_k"]
    assert "middle-14b-q6_k:latest is the same model" in why_left_out(answer)["middle-14b-iq1_s"]
    assert "it needs" in why_left_out(answer)["huge-q6"]


def test_a_better_quant_that_does_not_fit_leaves_the_lower_one_in(tmp_path, monkeypatch, catalogue, ask):
    engine = small_laptop(tmp_path, monkeypatch, short_names_file=catalogue(quants_of("Small-3B", "Q4_K_M", "F16")))
    assert names_in(ask(engine, num_ctx=8192)) == ["small-3b-q4_k_m"]


@pytest.mark.parametrize("quant", ["IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_M"])
def test_a_very_low_bit_file_ranks_below_a_smaller_model_with_enough_bits(tmp_path, monkeypatch, catalogue, ask, quant):
    sources = {**quants_of("Large-32B", quant), **quants_of("Middle-14B", "Q4_K_M"), **quants_of("Small-8B", "Q4_K_M")}
    answer = ask(big_desktop(tmp_path, monkeypatch, short_names_file=catalogue(sources)), num_ctx=8192)
    assert names_in(answer) == ["middle-14b-q4_k_m", "small-8b-q4_k_m", f"large-32b-{quant.lower()}"]
    assert "the best expected quality" in answer["why"]


def test_an_installed_file_is_the_same_model_as_the_listed_quants_of_its_repository(tmp_path, monkeypatch, catalogue, ask):
    engine = with_installed(big_desktop(tmp_path, monkeypatch, short_names_file=catalogue(quants_of("Middle-14B", "IQ1_S"))),
                            installed("own", QWEN3, 8000, 14_000_000_000, source="hf.co/other/Middle-14B-GGUF:Q4_K_M"))
    answer = ask(engine)
    assert names_in(answer) == ["own"] and "middle-14b-iq1_s" in why_left_out(answer)


def test_an_installed_file_without_a_known_format_is_judged_by_its_bits(tmp_path, monkeypatch, ask):
    unnamed = {**QWEN3, "general.file_type": 999}
    engine = with_installed(big_desktop(tmp_path, monkeypatch), installed("squeezed", unnamed, 6000, 32_000_000_000),
                            installed("whole", unnamed, 16000, 8_000_000_000))
    assert names_in(ask(engine)) == ["whole", "squeezed"]


def test_different_models_with_different_quants_are_both_kept(tmp_path, monkeypatch, catalogue, ask):
    sources = {**quants_of("Middle-14B", "Q6_K"), **quants_of("Middle-14B-Coder", "Q4_K_M")}
    answer = ask(big_desktop(tmp_path, monkeypatch, short_names_file=catalogue(sources)))
    assert names_in(answer) == ["middle-14b-q6_k", "middle-14b-coder-q4_k_m"]


def test_versions_written_with_dashes_are_not_joined_into_another_number(tmp_path, monkeypatch, catalogue, ask):
    sources = {**quants_of("Middle-1-2-14B", "Q6_K"), **quants_of("Middle-12-14B", "Q4_K_M"), **quants_of("Middle-1.2-14B", "IQ2_M")}
    answer = ask(big_desktop(tmp_path, monkeypatch, short_names_file=catalogue(sources)), num_ctx=8192)
    assert names_in(answer) == ["middle-1-2-14b-q6_k", "middle-12-14b-q4_k_m"]
    assert "is the same model" in why_left_out(answer)["middle-1.2-14b-iq2_m"]


@pytest.mark.parametrize("digits", [300, 400])
def test_a_size_in_a_file_too_large_to_be_one_is_no_size(tmp_path, monkeypatch, ask, digits):
    named = {**QWEN3, "general.name": f"Middle-{'9' * digits}B"}
    engine = with_installed(big_desktop(tmp_path, monkeypatch), installed("middle", named, 8000, 14_000_000_000))
    assert names_in(ask(engine, num_ctx=8192)) == ["middle"]


@pytest.mark.parametrize("size", ["0", "9" * 230])
def test_a_listed_size_that_can_be_none_is_not_suggested(tmp_path, monkeypatch, catalogue, ask, size):
    sources = {**quants_of("Middle-14B", "Q4_K_M"), "odd": f"hf.co/acme/Odd-{size}B-GGUF:Q4_K_M"}
    answer = ask(big_desktop(tmp_path, monkeypatch, short_names_file=catalogue(sources)), num_ctx=8192)
    assert names_in(answer) == ["middle-14b-q4_k_m"] and "odd" in why_left_out(answer)


@pytest.mark.parametrize("rate", ["1e999", "NaN", "-1", "9" * 400])
def test_a_bench_rate_that_is_no_number_is_not_shown(tmp_path, monkeypatch, ask, rate):
    report = tmp_path / "bench.json"
    report.write_text(f'{{"speed:tiny": {{"generate_tokens_per_second": {rate}}}}}')
    engine = with_installed(small_laptop(tmp_path, monkeypatch, bench_report=str(report)), installed("tiny", QWEN3, 350, 6))
    assert ask(engine)["suggested"]["measured_tokens_per_second"] is None


def test_speed_decides_between_models_of_equal_quality():
    models = [candidate("dense", 30, 300), candidate("sparse", 30, 30, weights_mb=300, sparse=True), candidate("better", 31, 310)]
    assert [model.name for model in ranked(models, ROOMY)] == ["better", "sparse", "dense"]
    assert [model.name for model in ranked(models, WEAK)] == ["sparse", "dense", "better"]


@pytest.mark.parametrize("name, repo", [
    ("scout", "Llama-4-Scout-17B-16E"), ("llama-4-scout-17b-16e", "Scout-17B"), ("eight", "Mixed-8x7B"),
    ("nine", "Mixed-8x22B-9B"), ("active", "Sparse-A3B"), ("worded", "SparseMoE-1B-7B"),
    ("spelled", "Scout-17B-16-Experts"), ("counted", "Scout-17B-16-Expert"), ("mixture", "Mixture-of-Experts-7B"),
    ("joined", "MixtureOfExperts-7B"),
])
def test_experts_without_a_total_size_come_last_and_are_never_suggested(tmp_path, monkeypatch, catalogue, ask, name, repo):
    unsized = f"hf.co/acme/{repo}-GGUF:Q4_K_M"
    sources = {name: unsized, "tiny": SOURCES["tiny"]}
    answer = ask(big_desktop(tmp_path, monkeypatch, short_names_file=catalogue(sources)))
    assert names_in(answer) == ["tiny", name] and answer["suggested"]["model"] == "tiny:latest"
    entry = answer["models"][-1]
    assert entry["size_unknown"] and entry["fits"] == "unknown" and entry["why"].startswith("size unknown")
    assert {entry[key] for key in ("parameters", "size_mb", "read_per_token_mb", "memory_needed_mb")} == {None}
    alone = ask(big_desktop(tmp_path / "alone", monkeypatch, short_names_file=catalogue({name: unsized})))
    assert names_in(alone) == [name] and alone["suggested"] is None and "knows the size of" in alone["why"]


@pytest.mark.parametrize("repo", ["Sparse-30B-A3B", "Sparse-30B-A3B-128E", "Dense-14B", "Small-E4B-8B", "Expert-Coder-7B", "Some-3-Expert-8B",
                                  "Sparse-30B-A3B-Experts"])
def test_a_name_that_gives_the_total_size_is_sized(tmp_path, monkeypatch, catalogue, ask, repo):
    answer = ask(big_desktop(tmp_path, monkeypatch, short_names_file=catalogue({"model": f"hf.co/acme/{repo}-GGUF:Q4_K_M"})))
    assert answer["suggested"]["size_unknown"] is False and answer["suggested"]["size_mb"] > 0


def test_an_installed_mixture_of_experts_is_sized_from_its_file(tmp_path, monkeypatch, catalogue, ask):
    scout = "hf.co/acme/Llama-4-Scout-17B-16E-GGUF:Q4_K_M"
    engine = with_installed(big_desktop(tmp_path, monkeypatch, short_names_file=catalogue({"scout": scout})),
                            installed("scout", MOE, 40000, 109_000_000_000, expert_mb=36000, source=scout))
    engine.is_installed = lambda name: name == "scout:latest"
    answer = ask(engine)
    assert names_in(answer) == ["scout"] and answer["suggested"]["parameters"] == 109_000_000_000
    assert answer["suggested"]["size_mb"] == 40000 and not answer["suggested"]["size_unknown"]


def test_a_restricted_model_says_so_before_it_is_installed(tmp_path, monkeypatch, catalogue, ask):
    sources = {"plain": "hf.co/acme/Qwen3-14B-GGUF:Q4_K_M", "marked": "hf.co/acme/Qwen3-8B-Wild-GGUF:Q4_K_M",
               "wild-one": "hf.co/acme/Qwen3-4B-GGUF:Q4_K_M", "unsized": "hf.co/acme/Qwen3-Wild-A3B-GGUF:Q4_K_M",
               "allowed": "hf.co/acme/Qwen3-1.7B-Wild-GGUF:Q4_K_M"}
    engine = big_desktop(tmp_path, monkeypatch, short_names_file=catalogue(sources), restricted_words=["wild"])
    engine.names.record_restricted("allowed:latest", False)
    shown = {entry["model"].removesuffix(":latest"): entry.get("restricted") for entry in ask(engine)["models"]}
    assert shown == {"plain": None, "marked": True, "wild-one": True, "unsized": True, "allowed": None}


@pytest.mark.parametrize("cards_readable", [True, False])
def test_an_integrated_chip_never_gets_more_than_the_memory_budget(tmp_path, monkeypatch, ask, cards_readable):
    engine = integrated_amd(tmp_path, monkeypatch, vram_budget_mb=3000)
    if not cards_readable:
        engine.pool.free_memory_for = lambda name, settings, cpu_only: None
    assert ask(engine)["usable_mb"] == 3000 - 700


def test_the_projector_of_an_installed_model_takes_memory_too(tmp_path, monkeypatch, ask):
    plain = installed("plain", QWEN3, 1000, 3_000_000_000)
    seeing = replace(plain, name="seeing:latest", projector_path=sized_file(300))
    answer = ask(with_installed(small_laptop(tmp_path, monkeypatch), plain, seeing), num_ctx=4096)
    needed = {entry["model"]: entry["memory_needed_mb"] for entry in answer["models"]}
    assert needed["seeing:latest"] == needed["plain:latest"] + 300 + VISION_BUFFER_MB


def test_an_internal_name_is_not_listed(tmp_path, monkeypatch, catalogue, ask):
    answer = ask(small_laptop(tmp_path, monkeypatch, short_names_file=catalogue(), internal_models=["tiny"]), num_ctx=8192)
    assert names_in(answer) == ["little", "small"] and "tiny" not in why_left_out(answer)


@pytest.mark.parametrize("room", [WEAK, ROOMY])
def test_a_model_that_passes_the_checks_comes_before_an_unchecked_faster_one(room):
    models = [candidate("faster", 100, 100), candidate("checked", 100, 200, checks=(8, 8))]
    assert [model.name for model in ranked(models, room)] == ["checked", "faster"]


def test_an_installed_model_whose_file_cannot_be_read_is_left_out(tmp_path, monkeypatch, ask):
    def refuse():
        raise OSError(5, "Input/output error")

    unreadable = replace(installed("broken", QWEN3, 1000, 3_000_000_000), model_path=SimpleNamespace(stat=refuse))
    readable = installed("small", QWEN3, 1000, 3_000_000_000)
    answer = ask(with_installed(small_laptop(tmp_path, monkeypatch), unreadable, readable))
    assert names_in(answer) == ["small"] and why_left_out(answer)["broken"] == "its file could not be read (Input/output error)"


def roomy_but_weak(tmp_path, monkeypatch, **settings):
    engine = integrated_amd(tmp_path, monkeypatch, vram_budget_mb=64000, **settings)
    engine.pool.ram = lambda: 60000
    return engine


LOW_QUANT = {**QWEN3, "general.file_type": 12}
QWEN3_14B = 14_770_000_000


@pytest.mark.parametrize("described_by", [
    {}, {"general.name": "Qwen3 14B"}, {"general.name": "Qwen_Qwen3-14B"},
    {"general.name": "export", "general.basename": "Qwen3", "general.size_label": "14B"},
])
def test_an_installed_file_of_another_name_gives_way_to_a_better_copy_of_its_model(tmp_path, monkeypatch, catalogue, ask, described_by):
    engine = roomy_but_weak(tmp_path, monkeypatch, short_names_file=catalogue(quants_of("Qwen3-14B", "Q6_K")))
    answer = ask(with_installed(engine, installed("mychat", {**LOW_QUANT, **described_by}, 7000, QWEN3_14B)))
    assert answer["weak_machine"] and names_in(answer) == ["qwen3-14b-q6_k"]
    assert "qwen3-14b-q6_k:latest is the same model" in why_left_out(answer)["mychat"]


@pytest.mark.parametrize("metadata, parameters", [
    ({**LOW_QUANT, "general.architecture": "llama"}, QWEN3_14B),
    (LOW_QUANT, 8_190_000_000),
    ({**LOW_QUANT, "general.name": "Qwen3 14B Tuned"}, QWEN3_14B),
    ({**LOW_QUANT, "general.basename": "Qwen3", "general.size_label": "14B", "general.finetune": "Tuned"}, QWEN3_14B),
])
def test_an_installed_file_of_another_model_is_kept(tmp_path, monkeypatch, catalogue, ask, metadata, parameters):
    engine = roomy_but_weak(tmp_path, monkeypatch, short_names_file=catalogue(quants_of("Qwen3-14B", "Q6_K")))
    answer = ask(with_installed(engine, installed("mychat", metadata, 7000, parameters)))
    assert set(names_in(answer)) == {"mychat", "qwen3-14b-q6_k"}


def test_two_installed_files_of_one_name_but_another_architecture_are_both_kept(tmp_path, monkeypatch, ask):
    low, high = {**LOW_QUANT, "general.name": "Model"}, {**QWEN3, "general.name": "Model", "general.architecture": "llama"}
    engine = with_installed(roomy_but_weak(tmp_path, monkeypatch), installed("low", low, 7000, QWEN3_14B),
                            installed("high", high, 9000, QWEN3_14B))
    assert set(names_in(ask(engine))) == {"low", "high"}


def test_the_source_of_an_installed_file_says_more_than_the_name_it_inherited(tmp_path, monkeypatch, catalogue, ask):
    engine = roomy_but_weak(tmp_path, monkeypatch, short_names_file=catalogue(quants_of("Qwen3-14B", "Q6_K")))
    tuned = installed("own", {**LOW_QUANT, "general.name": "Qwen3 14B"}, 7000, QWEN3_14B, source="hf.co/acme/Qwen3-14B-Tuned-GGUF:Q3_K_M")
    assert set(names_in(ask(with_installed(engine, tuned)))) == {"own", "qwen3-14b-q6_k"}


def test_listed_copies_from_different_owners_are_one_model(tmp_path, monkeypatch, catalogue, ask):
    sources = {"low": "hf.co/acme/Qwen_Qwen3-14B-GGUF:Q4_0", "high": "hf.co/other/Qwen3-14B-GGUF:Q6_K"}
    assert names_in(ask(roomy_but_weak(tmp_path, monkeypatch, short_names_file=catalogue(sources)))) == ["high"]


@pytest.mark.parametrize("one, other", [
    ("Qwen_Qwen3-14B-GGUF:Q4_0", "Qwen3-14B-GGUF:Q6_K"), ("qwen-3_14b:latest", "Qwen3-14B-UD-Q4_K_XL"),
    ("acme-lab_Some-Model-1.5B-GGUF", "somemodel 1.5b"), ("meta-llama_Llama-3.1-8B", "Meta-Llama-3.1-8B-Q8_0-GGUF"),
    ("Sparse-30B-A3B-Instruct", "Sparse-Instruct-30B-A3B"), ("Small-0.6B", "small-600m"),
])
def test_two_spellings_of_a_name_are_one_model(one, other):
    assert identity_of(f"hf.co/acme/{one}", "") == identity_of(f"hf.co/other/{other}", "")


@pytest.mark.parametrize("one, other", [
    ("Qwen3-14B", "Qwen3-8B"), ("Qwen3-14B", "Qwen2.5-14B"), ("Qwen3-14B-Coder", "Qwen3-14B"), ("Qwen3_Coder-14B", "Coder-14B"),
    ("Coder_Some-14B", "Some-14B"), ("Sparse-30B-A3B", "Sparse-30B"), ("Some-3-1B", "Some-31B"), ("Small-6B", "Small-6M"),
    ("Qwen2.5-14B-Instruct-1M", "Qwen2.5-14B-Instruct"), ("GLM-4-9B-Chat-1M", "GLM-4-9B-Chat"),
])
def test_different_models_keep_different_identities(one, other):
    assert identity_of(f"hf.co/acme/{one}-GGUF:Q4_K_M", "Q4_K_M") != identity_of(f"hf.co/acme/{other}-GGUF:Q4_K_M", "Q4_K_M")


SPARSE_QUANTS = quants_of("Sparse-30B-A3B", "Q8_0", "Q4_K_M")


def test_a_copy_that_fits_wholly_replaces_one_that_fits_partly(tmp_path, monkeypatch, catalogue, ask):
    answer = ask(big_desktop(tmp_path, monkeypatch, short_names_file=catalogue(SPARSE_QUANTS)))
    assert names_in(answer) == ["sparse-30b-a3b-q4_k_m"] and answer["suggested"]["fits"] == "fits"
    assert "is the same model and fits wholly on the card" in why_left_out(answer)["sparse-30b-a3b-q8_0"]


def test_a_copy_that_loses_much_does_not_replace_one_that_fits_partly(tmp_path, monkeypatch, catalogue, ask):
    sources = quants_of("Sparse-30B-A3B", "Q8_0", "IQ1_S")
    answer = ask(big_desktop(tmp_path, monkeypatch, short_names_file=catalogue(sources)))
    assert names_in(answer) == ["sparse-30b-a3b-q8_0", "sparse-30b-a3b-iq1_s"] and answer["suggested"]["fits"] == "partly"


def test_the_smaller_of_two_files_of_nearly_equal_quality_comes_first(tmp_path, monkeypatch, catalogue, ask):
    answer = ask(big_desktop(tmp_path, monkeypatch, short_names_file=catalogue(quants_of("Small-8B", "BF16", "Q8_0"))))
    assert names_in(answer) == ["small-8b-q8_0", "small-8b-bf16"]


def test_of_nearly_equal_models_the_one_that_fits_wholly_comes_first():
    partly = candidate("partly", 100, 200, weights_mb=8000, sparse=True, kept_on_card_mb=200)
    models = [partly, candidate("wholly", 98, 3000), candidate("lower", 96, 100)]
    assert fit_of(partly, ROOMY) == "partly"
    assert [model.name for model in ranked(models, ROOMY)] == ["wholly", "partly", "lower"]


def test_an_unchecked_model_does_not_split_two_checked_ones_of_nearly_equal_quality():
    models = [candidate("unchecked", 100, 400), candidate("slower", 98, 300, checks=(8, 8)), candidate("faster", 96, 200, checks=(8, 8))]
    assert [model.name for model in ranked(models, ROOMY)] == ["faster", "slower", "unchecked"]


def test_an_nvfp4_file_is_judged_as_its_own_format(tmp_path, monkeypatch, catalogue, ask):
    both = ask(big_desktop(tmp_path, monkeypatch, short_names_file=catalogue(quants_of("Middle-14B", "NVFP4", "Q4_K_M"))))
    assert names_in(both) == ["middle-14b-q4_k_m"] and "less quantisation loss" in why_left_out(both)["middle-14b-nvfp4"]
    alone = ask(big_desktop(tmp_path / "alone", monkeypatch, short_names_file=catalogue(quants_of("Middle-14B", "NVFP4"))))
    assert alone["suggested"]["size_mb"] == int(14_000_000_000 * 4.5 / 8) // MIB and "restricted" not in alone["suggested"]


def test_copies_of_practically_the_same_loss_are_both_offered(tmp_path, monkeypatch, catalogue, ask):
    answer = ask(big_desktop(tmp_path, monkeypatch, short_names_file=catalogue(quants_of("Small-8B", "F16", "Q8_0"))))
    assert set(names_in(answer)) == {"small-8b-f16", "small-8b-q8_0"} and answer["left_out"] == []


def test_a_better_copy_that_fits_only_partly_leaves_the_lower_one_in(tmp_path, monkeypatch, catalogue, ask):
    sources = quants_of("Sparse-30B-A3B", "Q8_0", "Q2_K")
    answer = ask(big_desktop(tmp_path, monkeypatch, short_names_file=catalogue(sources)))
    assert set(names_in(answer)) == {"sparse-30b-a3b-q8_0", "sparse-30b-a3b-q2_k"}


def test_files_whose_names_say_only_a_size_are_not_one_model(tmp_path, monkeypatch, catalogue, ask):
    sources = {"one": "hf.co/acme/7B-GGUF:Q6_K", "two": "hf.co/other/7B-GGUF:Q4_K_M"}
    assert set(names_in(ask(big_desktop(tmp_path, monkeypatch, short_names_file=catalogue(sources))))) == {"one", "two"}


def test_a_weak_machine_counts_a_squeezed_large_model_as_small(tmp_path, monkeypatch, catalogue, ask):
    sources = {"squeezed": "hf.co/acme/Small-3B-GGUF:IQ1_S", "little": SOURCES["little"]}
    answer = ask(small_laptop(tmp_path, monkeypatch, short_names_file=catalogue(sources)), num_ctx=8192)
    assert answer["models"][1]["read_per_token_mb"] < answer["models"][0]["read_per_token_mb"]
    assert names_in(answer) == ["little", "squeezed"]


@pytest.mark.parametrize("room", [WEAK, ROOMY])
def test_a_model_of_unknown_size_comes_after_the_smallest_known_one(room):
    models = [candidate("unknown", 0, 0, size_unknown=True), candidate("tiny", 1, 100), candidate("large", 100, 2000)]
    assert [model.name for model in ranked(models, room)] == ["large", "tiny", "unknown"]


def test_the_quant_in_a_short_name_does_not_make_it_another_model(tmp_path, monkeypatch, catalogue, ask):
    engine = roomy_but_weak(tmp_path, monkeypatch, short_names_file=catalogue(quants_of("Qwen3-14B", "Q6_K")))
    answer = ask(with_installed(engine, installed("qwen3-14b-q3km", LOW_QUANT, 7000, QWEN3_14B)))
    assert names_in(answer) == ["qwen3-14b-q6_k"]


def test_equal_sizes_in_the_names_count_more_than_the_weights_in_the_file(tmp_path, monkeypatch, catalogue, ask):
    engine = roomy_but_weak(tmp_path, monkeypatch, short_names_file=catalogue(quants_of("Qwen3-0.6B", "Q6_K")))
    small = installed("own", {**LOW_QUANT, "general.name": "Qwen3 0.6B"}, 350, 751_630_000)
    assert names_in(ask(with_installed(engine, small))) == ["qwen3-0.6b-q6_k"]


def test_an_installed_mixture_of_experts_replaces_a_lower_listed_copy_of_unknown_size(tmp_path, monkeypatch, catalogue, ask):
    engine = roomy_but_weak(tmp_path, monkeypatch, short_names_file=catalogue(quants_of("Mixed-8x7B", "Q3_K_M")))
    own = installed("own", MOE, 26000, 46_700_000_000, expert_mb=24000, source="hf.co/other/Mixed-8x7B-GGUF:Q4_K_M")
    assert names_in(ask(with_installed(engine, own))) == ["own"]
