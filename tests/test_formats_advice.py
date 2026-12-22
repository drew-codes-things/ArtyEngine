import io
import json
import threading

import pytest

from arty_engine import advisor, gpu, picker, pull
from arty_engine.autoctx import VISION_BUFFER_MB
from arty_engine.processor import Processor
from arty_engine.server import runtime_release_name
from arty_engine.store import engine_manifest, parse_name, write_manifest
from engine_harness import RunningEngine, error_of, http_json
from fake_store import QWEN3, add_model


RELEASE = "runtime-b12110-linux-cuda-12.8-x64"
REPO = "acme/model-GGUF"


def sibling(name, mebibytes):
    return {"rfilename": name, "size": mebibytes * 1024 * 1024}


LISTING = [sibling("model-Q4_K_M.gguf", 4700), sibling("model-mxfp4.gguf", 4400), sibling("model-Q8_0.gguf", 8100),
           sibling("model-F16-00001-of-00002.gguf", 8000), sibling("model-F16-00002-of-00002.gguf", 7000),
           sibling("model-special.gguf", 100), {"rfilename": "README.md"}]


@pytest.fixture
def engine_for(tmp_path, monkeypatch):
    running = []
    listing = {"siblings": list(LISTING)}
    monkeypatch.setattr(pull, "get_json", lambda url, source: listing)
    monkeypatch.setattr(gpu, "nvidia_compute_capabilities", lambda: [(8, 6)])
    monkeypatch.setattr(gpu, "nvidia_names", lambda: ["Test Card"])
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(gpu, "host_memory_available_mb", lambda: 64000)

    def start(siblings=None, **settings):
        if siblings is not None:
            listing["siblings"] = siblings
        folder = tmp_path / RELEASE
        folder.mkdir(exist_ok=True)
        engine = RunningEngine(tmp_path / f"engine{len(running)}", {}, runner_binary=str(folder / "arty-runtime-server"), **settings)
        engine.engine.pool.processor = Processor("linux", instruction_sets=(("avx2", True),))
        running.append(engine)
        return engine

    yield start
    for engine in running:
        engine.close()


def advice(engine, **body):
    return http_json(f"{engine.url}/api/formats", {"model": f"hf.co/{REPO}", **body})


def by_file(answer):
    return {entry["file"]: entry for entry in answer["files"]}


def test_the_engine_advises_a_file_for_this_card_and_lists_every_file(engine_for):
    answer = advice(engine_for())
    assert answer["device"] == "card" and "Test Card (compute capability 8.6)" in answer["machine"]
    assert answer["recommended"]["pull"] == f"hf.co/{REPO}:Q8_0"
    assert answer["smaller"]["format"] == "Q4_K_M" and answer["better"] is None
    files = by_file(answer)
    assert len(files) == 5
    assert files["model-mxfp4.gguf"]["recommendable"]
    assert "without the FP4 speed-up" in files["model-mxfp4.gguf"]["speed"]
    assert "compute capability 8.6" in files["model-mxfp4.gguf"]["speed"]
    assert files["model-F16.gguf"]["parts"] == 2 and files["model-F16.gguf"]["size_mb"] == 15000
    assert "split into 2 files" in files["model-F16.gguf"]["not_recommended_because"]
    assert files["model-special.gguf"]["format"] is None and not files["model-special.gguf"]["recommendable"]
    assert "is not counted" in answer["notes"][0] and answer["context_memory_mb"] is None


@pytest.mark.parametrize("capabilities, release, native", [
    ([(12, 0)], RELEASE, True), ([(12, 0), (8, 6)], RELEASE, False), ([], RELEASE, False), ([(10, 0)], RELEASE, False),
    ([(12, 0)], "runtime-b12110-windows-cuda-12.4-x64", False), ([(12, 0)], "own-build", False),
    ([(12, 0)], "runtime-b1-linux-cuda-12.8-x64", False),
])
def test_fp4_needs_the_cards_and_the_runtime_build(engine_for, monkeypatch, tmp_path, capabilities, release, native):
    engine = engine_for([sibling("model-mxfp4.gguf", 4400)])
    monkeypatch.setattr(gpu, "nvidia_compute_capabilities", lambda: capabilities)
    backend = engine.engine.pool.backend
    binary = str(tmp_path / release / "arty-runtime-server")
    engine.engine.pool.backend = type(backend)(backend.name, backend.reason, binary, backend.library_path)
    assert runtime_release_name(binary) == (release if release != "own-build" else "external")
    answer = advice(engine)
    speed = answer["recommended"]["speed"]
    assert (speed == "expected: uses the card's FP4 instructions") is native
    assert ("without the FP4 speed-up" in speed) is not native


def install(tmp_path, name, file, repo=REPO, metadata=QWEN3):
    root = tmp_path / "engine0" / "own"
    add_model(root, name, "latest", metadata, {"blk.0.w": (10, 10)})
    path = parse_name(name).manifest_path(root)
    manifest = json.loads(path.read_text())
    manifest["layers"][0]["from"] = file
    write_manifest(root, parse_name(name), {**engine_manifest(manifest["layers"], manifest["config"]),
                                            "source": {"name": f"hf.co/{repo}:Q8_0"}})


def test_an_installed_file_of_the_model_gives_the_context_cost_and_the_measured_speed(engine_for, tmp_path):
    report = tmp_path / "bench.json"
    report.write_text(json.dumps({"num_ctx": 24576, "speed:model-q8:latest": {"generate_tokens_per_second": 41.5},
                                  "cpu:model-q8:latest": {"results": [{"asked_threads": "engine's choice",
                                                                        "generate_tokens_per_second": 3.5}]}}))
    engine = engine_for(bench_report=str(report))
    install(tmp_path, "model-q8", "model-Q8_0.gguf")
    answer = advice(engine, num_ctx=8192)
    assert answer["context_memory_mb"] > 0 and answer["notes"] == []
    assert answer["recommended"]["speed"] == ("measured by the engine's bench: 41.5 tokens per second generating at context 24576")
    assert answer["smaller"]["speed"].startswith("expected")
    on_processor = advice(engine, num_gpu=0)
    assert "3.5 tokens per second" in by_file(on_processor)["model-Q8_0.gguf"]["speed"]


def test_a_short_name_and_the_processor_are_understood(engine_for, tmp_path):
    names = tmp_path / "names.json"
    names.write_text(json.dumps({"tiny": {"source": f"hf.co/{REPO}:Q8_0", "model_sha256": "a" * 64}}))
    engine = engine_for(short_names_file=str(names))
    answer = http_json(f"{engine.url}/api/formats", {"model": "tiny", "num_gpu": 0})
    assert answer["model"] == f"hf.co/{REPO}" and answer["device"] == "processor"
    assert answer["recommended"]["format"] == "Q4_K_M" and "AVX2" not in answer["why"]
    assert "avx2" in answer["recommended"]["speed"]


@pytest.mark.parametrize("body, status", [
    ({}, 400), ({"model": "nothing-here"}, 404), ({"model": f"hf.co/{REPO}", "num_ctx": 0}, 400),
    ({"model": f"hf.co/{REPO}", "num_ctx": "big"}, 400),
    ({"model": f"hf.co/{REPO}", "num_ctx": 10 ** 400}, 400), ({"model": "remote/x/y"}, 400),
])
def test_a_request_that_can_not_be_answered_says_why(engine_for, body, status):
    engine = engine_for()
    code, answer = error_of(lambda: http_json(f"{engine.url}/api/formats", body))
    assert code == status and answer["error"]


def test_a_repo_without_model_files_is_not_found(engine_for):
    engine = engine_for([{"rfilename": "README.md"}])
    assert error_of(lambda: advice(engine))[0] == 404


MAIN_FILES = [sibling("model-Q4_K_M.gguf", 4700), sibling("model-Q8_0.gguf", 8100)]


@pytest.mark.parametrize("helper, size, why", [
    ("tiny-F16.gguf", 900, "holds about"), ("draft/tiny-F16.gguf", 900, "holds about"),
    ("model-draft-F16.gguf", 15000, "name marks it"), ("model.mtp.F16.gguf", 15000, "name marks it"),
])
def test_a_helper_file_beside_the_model_is_listed_and_never_recommended(engine_for, helper, size, why):
    answer = advice(engine_for([*MAIN_FILES, sibling(helper, size)]))
    assert answer["recommended"]["file"] == "model-Q8_0.gguf" and answer["better"] is None
    entry = by_file(answer)[helper]
    assert not entry["recommendable"] and why in entry["not_recommended_because"]


def test_a_repo_whose_every_file_carries_a_helper_word_is_advised_on(engine_for):
    answer = advice(engine_for([sibling("x-draft-Q4_K_M.gguf", 600), sibling("x-draft-Q8_0.gguf", 1000)]))
    assert answer["recommended"]["file"] == "x-draft-Q8_0.gguf"


def test_a_model_only_split_and_a_helper_leaves_nothing_to_recommend(engine_for):
    listing = [sibling("model-Q8_0-00001-of-00002.gguf", 5000), sibling("model-Q8_0-00002-of-00002.gguf", 3000),
               sibling("model-draft-F16.gguf", 900)]
    assert advice(engine_for(listing))["recommended"] is None


def test_an_installed_helper_does_not_give_the_context_cost(engine_for, tmp_path):
    engine = engine_for([*MAIN_FILES, sibling("tiny-F16.gguf", 900)])
    install(tmp_path, "tiny", "tiny-F16.gguf")
    answer = advice(engine)
    assert answer["context_memory_mb"] is None and "is not counted" in answer["notes"][0]


def test_only_one_file_list_is_read_at_a_time(engine_for, monkeypatch):
    engine = engine_for()
    reading, finish = threading.Event(), threading.Event()

    def slow_listing(url, source):
        reading.set()
        finish.wait(10)
        return {"siblings": list(LISTING)}
    monkeypatch.setattr(pull, "get_json", slow_listing)
    first = []
    thread = threading.Thread(target=lambda: first.append(advice(engine)))
    thread.start()
    assert reading.wait(10)
    threading.Timer(3, finish.set).start()
    code, answer = error_of(lambda: advice(engine))
    finish.set()
    thread.join(10)
    assert code == 409 and "being read" in answer["error"] and first[0]["recommended"]
    assert advice(engine)["recommended"]


def test_a_file_list_that_can_not_be_read_leaves_the_next_one_free(engine_for, monkeypatch):
    engine = engine_for()

    def broken(url, source):
        raise pull.PullError("no list")
    with monkeypatch.context() as patched:
        patched.setattr(pull, "get_json", broken)
        assert error_of(lambda: advice(engine))[0] == 502
    assert advice(engine)["recommended"]


@pytest.mark.parametrize("extra, refused", [(0, False), (1, True)])
def test_a_file_list_past_the_size_limit_is_not_read(monkeypatch, extra, refused):
    listing = b'{"siblings": []}'
    body = listing + b" " * (16 * 1024 * 1024 - len(listing) + extra)
    monkeypatch.setattr(pull, "_open", lambda url: io.BytesIO(body))
    if refused:
        with pytest.raises(pull.PullError, match="more than"):
            pull.get_json("https://example.invalid/list", "somewhere")
    else:
        assert pull.get_json("https://example.invalid/list", "somewhere") == {"siblings": []}


def test_a_file_a_pull_would_not_take_is_not_offered_for_pull(engine_for):
    files = by_file(advice(engine_for([sibling("a-Q8_0.gguf", 8100), sibling("model-Q8_0.gguf", 8100)])))
    hidden = files["model-Q8_0.gguf"]
    assert hidden["pull"] is None and "takes another file" in hidden["not_recommended_because"]
    assert files["a-Q8_0.gguf"]["pull"] == f"hf.co/{REPO}:Q8_0"


@pytest.mark.parametrize("listed, file, why", [
    ({"rfilename": "model-Q8_0.gguf"}, "model-Q8_0.gguf", "gives no size"),
    (sibling("model-Q8_0-00001-of-00002.gguf", 5000), "model-Q8_0.gguf", "only 1 of them are listed"),
])
def test_a_file_whose_size_is_not_known_says_why(engine_for, listed, file, why):
    entry = by_file(advice(engine_for([listed])))[file]
    assert entry["size_mb"] is None and not entry["recommendable"] and why in entry["not_recommended_because"]


SPREADS = {
    "0.5B": {"IQ1_S": 300, "IQ2_M": 310, "Q2_K": 300, "Q3_K_M": 340, "Q4_K_M": 380, "Q5_K_M": 420, "Q6_K": 500,
             "Q8_0": 507, "F16": 949},
    "1B": {"IQ1_S": 390, "IQ2_M": 460, "Q2_K": 550, "Q3_K_M": 660, "Q4_K_M": 770, "Q5_K_M": 870, "Q6_K": 970,
           "Q8_0": 1020, "F16": 1925},
    "4B": {"IQ1_S": 1150, "IQ2_M": 1550, "Q2_K": 1650, "Q3_K_M": 2000, "Q4_K_M": 2370, "Q5_K_M": 2700, "Q6_K": 3050,
           "Q8_0": 3940, "F16": 7410},
    "27B": {"IQ1_S": 6200, "IQ2_M": 9300, "Q2_K": 10000, "Q3_K_M": 12700, "Q4_K_M": 15750, "Q5_K_M": 18300,
            "Q6_K": 21150, "Q8_0": 27370, "F16": 51500},
    "35B mixture of experts": {"IQ1_S": 7800, "IQ2_M": 11500, "Q2_K": 12800, "Q3_K_M": 16400, "Q4_K_M": 20900,
                               "Q5_K_M": 24300, "Q6_K": 27400, "Q8_0": 35400, "F16": 66800},
}


def spread_listing(model):
    return [sibling(f"model-{name}.gguf", size) for name, size in SPREADS[model].items()]


@pytest.mark.parametrize("model", SPREADS)
def test_no_quant_of_a_model_of_any_size_is_taken_for_a_helper(engine_for, model):
    answer = advice(engine_for(spread_listing(model)))
    assert [entry["file"] for entry in answer["files"] if not entry["recommendable"]] == []


@pytest.mark.parametrize("model", SPREADS)
def test_a_draft_model_beside_the_quants_of_any_size_is_still_taken_for_one(engine_for, model):
    draft = sibling("tiny-Q8_0.gguf", SPREADS[model]["Q8_0"] // 8)
    entry = by_file(advice(engine_for([*spread_listing(model), draft])))["tiny-Q8_0.gguf"]
    assert "holds about" in entry["not_recommended_because"]


def test_a_small_model_is_advised_to_take_its_best_file(engine_for, monkeypatch):
    monkeypatch.setattr(advisor, "gpu_usable_mb", lambda reading, main: 12000)
    assert advice(engine_for(spread_listing("0.5B")))["recommended"]["format"] == "Q8_0"


@pytest.mark.parametrize("size", [0, -5, 10 ** 18, 10 ** 400, float("nan"), float("inf"), "big", True])
@pytest.mark.parametrize("bad", ["model-F16.gguf", "junk.gguf", "mmproj-F16.gguf"])
def test_a_bad_size_drops_that_entry_only(engine_for, size, bad):
    answer = advice(engine_for([*MAIN_FILES, {"rfilename": bad, "size": size}]))
    assert answer["recommended"]["file"] == "model-Q8_0.gguf"
    if bad in by_file(answer):
        assert by_file(answer)[bad]["size_mb"] is None and not by_file(answer)[bad]["recommendable"]


@pytest.mark.parametrize("main, lack", [
    ([sibling("model.gguf", 5000)], "does not know"),
    ([sibling("model-Q4_K_XL.gguf", 5000)], "does not know"),
    ([sibling("model-Q8_0-00001-of-00002.gguf", 5000)], "misses a part"),
    ([sibling("model-Q8_0-00002-of-00003.gguf", 700)], "misses a part"),
])
def test_no_helper_stands_in_for_a_main_file_that_can_not_be_judged(engine_for, main, lack):
    answer = advice(engine_for([*main, sibling("tiny-Q8_0.gguf", 900)]))
    assert answer["recommended"] is None and "each one says why" in answer["why"]
    reason = by_file(answer)["tiny-Q8_0.gguf"]["not_recommended_because"]
    assert "looks like the model" in reason and lack in reason


@pytest.mark.parametrize("main", [sibling("model.gguf", 9000), sibling("model-F16-00001-of-00002.gguf", 8000)])
def test_a_quant_named_like_a_main_file_that_can_not_be_judged_is_still_recommended(engine_for, main):
    answer = advice(engine_for([main, sibling("Model.Q4_K_M.gguf", 4700)]))
    assert answer["recommended"]["file"] == "Model.Q4_K_M.gguf"


def usable_in(siblings, repo=REPO):
    offers, _ = advisor.offers_in(siblings, f"hf.co/{repo}")
    return [offer.file for offer in offers if offer.known and not offer.problem]


@pytest.mark.parametrize("unknown, size", [
    ("X-UD-Q8_K_XL.gguf", 10500), ("X-UD-Q4_K_XL.gguf", 5300), ("owner_X-Q8_K_XL.gguf", 10500), ("X-imat-Q9_Z.gguf", 9000),
    ("X.i1-Q8_K_XL.gguf", 10500), ("other.gguf", 16000), ("X-UD.gguf", 16000),
])
@pytest.mark.parametrize("known", ["X-{}.gguf", "X-{}-imat.gguf", "X-UD-{}.gguf", "X.i1-{}.gguf", "owner_X-{}.gguf"])
def test_a_larger_file_of_unknown_format_or_name_part_does_not_block_the_known_ones(unknown, size, known):
    files = [known.format("Q4_K_M"), known.format("Q8_0")]
    assert usable_in([sibling(files[0], 4700), sibling(files[1], 8100), sibling(unknown, size)]) == files


def test_the_known_files_beside_a_larger_one_of_unknown_format_are_recommended(engine_for):
    listing = [sibling("X-Q4_K_M.gguf", 4700), sibling("X-Q8_0.gguf", 8100), sibling("X-UD-Q8_K_XL.gguf", 10500)]
    assert advice(engine_for(listing))["recommended"]["file"] == "X-Q8_0.gguf"


@pytest.mark.parametrize("known", ["X-Q8_0.gguf", "X-UD-Q8_0.gguf", "X-Q8_0-imat.gguf", "X.i1-Q8_0.gguf"])
def test_a_packaging_word_is_not_part_of_the_models_name(known):
    assert usable_in([sibling(known, 8100), sibling("X-UD.gguf", 40000)]) == [known]


@pytest.mark.parametrize("model, main", [("X", "other.gguf"), ("X-8B", "Y-4B.gguf"), ("X-7B", "X-1.7B.gguf")])
def test_a_file_named_like_the_repository_is_not_blocked_by_one_that_is_not(model, main):
    file = f"{model}-Q4_K_M.gguf"
    assert usable_in([sibling(file, 900), sibling(main, 9000)], f"acme/{model}-GGUF") == [file]


@pytest.mark.parametrize("main, size", [("Qwen3-8B-UD-Q8_K_XL.gguf", 10500), ("Qwen3-4B-UD-Q8_K_XL.gguf", 4500),
                                        ("Qwen3-27B.gguf", 28000)])
@pytest.mark.parametrize("repo", ["Qwen3-GGUF", "collection"])
def test_a_smaller_model_does_not_stand_in_for_a_larger_one_of_unknown_format(repo, main, size):
    assert usable_in([sibling(main, size), sibling("Qwen3-1.7B-Q8_0.gguf", 1750)], f"acme/{repo}") == []


def test_the_heaviest_file_that_can_not_be_judged_is_taken_for_the_model(engine_for):
    listing = [sibling("small.gguf", 4000), sibling("big.gguf", 5000), sibling("tiny-Q8_0.gguf", 900)]
    reason = by_file(advice(engine_for(listing)))["tiny-Q8_0.gguf"]["not_recommended_because"]
    assert reason.startswith("big.gguf looks like the model")


def test_a_small_model_is_a_helper_beside_a_low_bit_file_of_a_larger_one(engine_for):
    answer = advice(engine_for([sibling("X-8B-Q1_0.gguf", 1100), sibling("X-1.7B-Q8_0.gguf", 1750)]))
    assert answer["recommended"]["file"] == "X-8B-Q1_0.gguf"
    assert "holds about" in by_file(answer)["X-1.7B-Q8_0.gguf"]["not_recommended_because"]


@pytest.mark.parametrize("low, high", [("X-IQ1_S.gguf", "X-Q8_0.gguf"), ("X-UD-IQ1_S.gguf", "X-Q8_0-imat.gguf"),
                                       ("owner_X-IQ1_S.gguf", "X-Q8_0.gguf"), ("X-IQ1_S.gguf", "owner_X-Q8_0.gguf")])
def test_a_low_bit_file_of_a_small_model_does_not_make_its_other_quants_helpers(low, high):
    assert usable_in([sibling(low, 300), sibling(high, 507)]) == [low, high]


def test_a_low_bit_format_counts_as_four_bits_when_the_names_do_not_tell_two_models_apart():
    assert usable_in([sibling("X-Q4_K_M.gguf", 4700), sibling("tiny-X-Q8_0.gguf", 2700)]) == ["X-Q4_K_M.gguf"]


UNSIZED = [None, 0, 10 ** 18]


@pytest.mark.parametrize("size", UNSIZED)
def test_no_helper_stands_in_for_a_main_file_without_a_believable_size(engine_for, size):
    answer = advice(engine_for([{"rfilename": "model-Q8_0.gguf", "size": size}, sibling("tiny-F16.gguf", 900)]))
    assert answer["recommended"] is None and "each one says why" in answer["why"]
    reason = by_file(answer)["tiny-F16.gguf"]["not_recommended_because"]
    assert "model-Q8_0.gguf looks like the model" in reason and "misses a part or a size" in reason


@pytest.mark.parametrize("size", UNSIZED)
@pytest.mark.parametrize("listed, unsized, repo", [
    ("model-Q8_0.gguf", "tiny-F16.gguf", REPO), ("X-Q8_0.gguf", "X-F16.gguf", "acme/collection"),
    ("X-Q8_0.gguf", "junk.gguf", "acme/collection"), ("X-Q8_0.gguf", "other-draft-F16.gguf", "acme/collection"),
])
def test_a_file_without_a_believable_size_does_not_block_the_model(listed, unsized, repo, size):
    assert usable_in([sibling(listed, 8100), {"rfilename": unsized, "size": size}], repo) == [listed]


def test_a_listed_size_under_one_mebibyte_is_still_a_size():
    listing = [sibling("X-Q8_0.gguf", 8100), {"rfilename": "other-Q8_0.gguf", "size": 1000}]
    assert usable_in(listing, "acme/collection") == ["X-Q8_0.gguf"]


def test_a_helper_file_of_unknown_format_is_not_taken_for_the_model():
    assert usable_in([sibling("X-Q8_0.gguf", 8100), sibling("other-draft.gguf", 40000)]) == ["X-Q8_0.gguf"]


@pytest.mark.parametrize("word", ["fp16", "FP32"])
def test_a_full_precision_word_is_not_part_of_the_models_name(engine_for, word):
    answer = advice(engine_for([sibling(f"model-{word}.gguf", 16000), sibling("model-Q8_0.gguf", 8100)]))
    assert answer["recommended"]["file"] == "model-Q8_0.gguf"


def test_a_shorter_helper_name_does_not_take_the_place_of_the_model_in_a_pull(engine_for):
    answer = advice(engine_for([sibling("model-Q8_0.gguf", 8100), sibling("mtp-Q8_0.gguf", 900)]))
    assert answer["recommended"]["pull"] == f"hf.co/{REPO}:Q8_0"
    assert answer["recommended"]["file"] == "model-Q8_0.gguf"


@pytest.mark.parametrize("names, taken", [
    (["mtp-Q8_0.gguf", "model-Q8_0.gguf"], "model-Q8_0.gguf"), (["mtp-Q8_0.gguf"], "mtp-Q8_0.gguf"),
    (["embd-Q8_0.gguf", "Model-8B-Q8_0.gguf"], "Model-8B-Q8_0.gguf"), (["embd-Q8_0.gguf"], "embd-Q8_0.gguf"),
    (["embedding-Q8_0.gguf", "Model-8B-Instruct-Q8_0.gguf"], "Model-8B-Instruct-Q8_0.gguf"),
    (["embeddings-Q8_0.gguf", "Model-8B-Instruct-Q8_0.gguf"], "Model-8B-Instruct-Q8_0.gguf"),
    (["Qwen3-Embedding-0.6B-Q8_0.gguf", "Qwen3-Embedding-0.6B-f16.gguf"], "Qwen3-Embedding-0.6B-Q8_0.gguf"),
    (["Q8_0/model-Q4_K_M.gguf", "all/the/model-of-acme-Q8_0.gguf"], "all/the/model-of-acme-Q8_0.gguf"),
])
def test_a_pull_takes_a_helper_file_only_when_no_other_file_matches(names, taken):
    assert pull.choose_hf_files([{"rfilename": name} for name in names], "Q8_0")[0]["rfilename"] == taken


@pytest.mark.parametrize("size, recommendable", [(2600, False), (5700, True)])
def test_a_file_with_under_half_the_weights_of_the_largest_is_a_helper(engine_for, size, recommendable):
    entry = by_file(advice(engine_for([*MAIN_FILES, sibling("tiny-Q8_0.gguf", size)])))["tiny-Q8_0.gguf"]
    assert ("holds about" not in (entry["not_recommended_because"] or "")) is recommendable


def test_the_size_of_a_file_is_told_before_its_name(engine_for):
    answer = advice(engine_for([*MAIN_FILES, sibling("model-draft-F16.gguf", 900)]))
    assert "holds about" in by_file(answer)["model-draft-F16.gguf"]["not_recommended_because"]


@pytest.mark.parametrize("word", ["draft", "mtp", "dflash", "eagle3", "projector", "vocoder", "vae", "imatrix", "lora",
                                  "adapter", "embd", "embedding", "embeddings"])
def test_every_helper_word_marks_a_file(engine_for, word):
    helper = f"model-{word}-F16.gguf"
    entry = by_file(advice(engine_for([*MAIN_FILES, sibling(helper, 15000)])))[helper]
    assert "name marks it" in entry["not_recommended_because"]


@pytest.mark.parametrize("name", ["deflora-F16.gguf", "vaelith-F16.gguf"])
def test_a_helper_word_inside_a_longer_word_does_not_mark_a_file(engine_for, name):
    assert by_file(advice(engine_for([*MAIN_FILES, sibling(name, 15000)])))[name]["recommendable"]


def test_a_file_of_unknown_format_does_not_make_the_real_files_look_small(engine_for):
    answer = advice(engine_for([*MAIN_FILES, sibling("model.gguf", 32000)]))
    assert answer["recommended"]["file"] == "model-Q8_0.gguf"


def test_a_small_file_of_unknown_format_is_not_judged_by_its_size(engine_for):
    entry = by_file(advice(engine_for()))["model-special.gguf"]
    assert "does not know" in entry["not_recommended_because"]


def test_a_split_model_counts_as_the_largest_file(engine_for):
    listing = [sibling("model-F16-00001-of-00002.gguf", 8000), sibling("model-F16-00002-of-00002.gguf", 7000),
               sibling("tiny-F16.gguf", 900)]
    answer = advice(engine_for(listing))
    assert answer["recommended"] is None
    assert "holds about" in by_file(answer)["tiny-F16.gguf"]["not_recommended_because"]


def test_a_file_list_is_never_read_past_the_size_limit(monkeypatch):
    asked = []

    class Listing(io.BytesIO):
        def read(self, size=-1):
            asked.append(size)
            return super().read(size)
    monkeypatch.setattr(pull, "_open", lambda url: Listing(b'{"siblings": []}'))
    pull.get_json("https://example.invalid/list", "somewhere")
    assert asked == [16 * 1024 * 1024 + 1]


@pytest.fixture
def card_room(monkeypatch):
    monkeypatch.setattr(advisor, "gpu_usable_mb", lambda reading, main: 10000)
    monkeypatch.setattr(advisor, "usable_ram_mb", lambda free: 5000)


def fits_of(engine, **body):
    return advice(engine, **body)["files"][0]["fits"]


@pytest.mark.parametrize("cards, size, fits", [
    (1, 9900, "fits"), (1, 9901, "partly"), (2, 9800, "fits"), (2, 9801, "partly"),
    (1, 14900, "partly"), (1, 14901, "too big"),
])
def test_each_card_adds_a_load_overhead_and_the_rest_spills_to_memory(engine_for, card_room, cards, size, fits):
    engine = engine_for([sibling("model-Q4_K_M.gguf", size)])
    engine.engine.pool.memories = lambda: [gpu.GpuMemory(total_mb=12288, used_mb=0)] * cards
    assert fits_of(engine) == fits


@pytest.mark.parametrize("size, fits", [(5000, "fits"), (5001, "too big")])
def test_the_processor_has_no_load_overhead_of_a_card(engine_for, card_room, size, fits):
    assert fits_of(engine_for([sibling("model-Q4_K_M.gguf", size)]), num_gpu=0) == fits


@pytest.mark.parametrize("projectors, needed", [([], 0), (["mmproj-F16.gguf", "mmproj-Q8_0.gguf"], 1000)])
def test_a_projector_is_not_listed_and_its_memory_is_counted(engine_for, card_room, projectors, needed):
    sizes = {"mmproj-F16.gguf": needed, "mmproj-Q8_0.gguf": 1}
    buffer = VISION_BUFFER_MB if projectors else 0
    largest = 9900 - needed - buffer
    for size, fits in ((largest, "fits"), (largest + 1, "partly")):
        listing = [sibling("model-Q4_K_M.gguf", size)] + [sibling(name, sizes[name]) for name in projectors]
        answer = advice(engine_for(listing))
        assert [(entry["file"], entry["fits"]) for entry in answer["files"]] == [("model-Q4_K_M.gguf", fits)]


def test_only_the_engines_own_thread_choice_is_shown_as_the_processors_speed(engine_for, tmp_path):
    report = tmp_path / "bench.json"
    runs = [{"asked_threads": 2, "generate_tokens_per_second": 9.5},
            {"asked_threads": "engine's choice", "generate_tokens_per_second": 3.5}]
    report.write_text(json.dumps({"cpu:model-q8:latest": {"results": runs}}))
    engine = engine_for(bench_report=str(report))
    install(tmp_path, "model-q8", "model-Q8_0.gguf")
    speed = by_file(advice(engine, num_gpu=0))["model-Q8_0.gguf"]["speed"]
    assert "3.5 tokens per second" in speed


def test_an_installed_model_of_another_repository_is_not_taken_for_this_one(engine_for, tmp_path):
    report = tmp_path / "bench.json"
    report.write_text(json.dumps({"speed:model-q8:latest": {"generate_tokens_per_second": 41.5}}))
    engine = engine_for(bench_report=str(report))
    install(tmp_path, "model-q8", "model-Q8_0.gguf", repo="other/model-GGUF")
    answer = advice(engine)
    assert answer["context_memory_mb"] is None
    assert by_file(answer)["model-Q8_0.gguf"]["speed"].startswith("expected")


@pytest.mark.parametrize("settings, context", [({}, 40960), ({"model-q8": {"max_ctx": 4096}}, 4096)])
def test_the_context_is_capped_by_the_model_and_by_its_settings(engine_for, tmp_path, settings, context):
    engine = engine_for(model_settings=settings)
    install(tmp_path, "model-q8", "model-Q8_0.gguf")
    answer = http_json(f"{engine.url}/api/formats", {"model": "model-q8", "num_ctx": 100000})
    assert answer["context_length"] == context and answer["context_memory_mb"] > 0


@pytest.mark.parametrize("backend_name", ["vulkan", "rocm"])
def test_fp4_on_another_makers_card_runs_without_the_speed_up(engine_for, backend_name):
    engine = engine_for([sibling("model-mxfp4.gguf", 4400)])
    backend = engine.engine.pool.backend
    engine.engine.pool.backend = type(backend)(backend_name, backend.reason, backend.runner_binary, backend.library_path)
    speed = advice(engine)["recommended"]["speed"]
    assert "without the FP4 speed-up" in speed and "only on NVIDIA cards" in speed


def test_asking_downloads_and_changes_nothing(engine_for, tmp_path):
    engine = engine_for()
    before = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*"))
    advice(engine)
    assert sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*")) == before
    assert engine.launcher.launched == []


def test_the_command_line_prints_the_advice(engine_for, capsys):
    engine = engine_for()
    assert picker.main([f"hf.co/{REPO}", "--engine", engine.url]) == 0
    printed = capsys.readouterr().out
    assert "recommended: Q8_0" in printed and f"pull: hf.co/{REPO}:Q8_0" in printed and "model-special.gguf" in printed
    assert picker.main(["nothing-here", "--engine", engine.url]) == 1
    assert "no advice" in capsys.readouterr().err


def test_the_compute_capability_of_each_card_is_read(monkeypatch):
    monkeypatch.setattr(gpu, "_query", lambda arguments: [["8.6"], ["12.0"]])
    assert gpu.nvidia_compute_capabilities() == [(8, 6), (12, 0)]
    monkeypatch.setattr(gpu, "_query", lambda arguments: [["[N/A]"]])
    assert gpu.nvidia_compute_capabilities() == []


def test_cards_of_different_sizes_are_pooled_with_a_load_overhead_each(engine_for, monkeypatch):
    engine = engine_for([sibling("model-Q4_K_M.gguf", 9000)])
    pool = engine.engine.pool
    pool.memories = lambda: [gpu.GpuMemory(total_mb=8192, used_mb=0), gpu.GpuMemory(total_mb=6144, used_mb=0)]
    monkeypatch.setattr(gpu, "nvidia_compute_capabilities", lambda: [(12, 0), (8, 6)])
    monkeypatch.setattr(gpu, "nvidia_names", lambda: ["Big Card", "Old Card"])
    pool.config.vram_budget_mb = 20000
    answer = advice(engine)
    assert "Big Card (compute capability 12.0), Old Card (compute capability 8.6)" in answer["machine"]
    assert answer["recommended"]["fits"] == "fits"


def test_no_card_means_the_processor_and_a_card_whose_memory_is_unreadable_says_so(engine_for):
    engine = engine_for()
    pool = engine.engine.pool
    backend = pool.backend
    pool.memories = lambda: []
    unreadable = advice(engine)
    assert unreadable["device"] == "card" and unreadable["recommended"]["fits"] == "unknown"
    pool.backend = type(backend)("cpu", "test", backend.runner_binary, ())
    assert advice(engine)["device"] == "processor"
