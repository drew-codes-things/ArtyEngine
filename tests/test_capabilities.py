import json

import pytest

from arty_engine import store as store_module
from arty_engine.capabilities import capability_record
from arty_engine.config import Config, load_config
from arty_engine.store import ModelStore
from engine_harness import http_json
from every_model_type import (EXPECTED_RECORDS, PICTURE_PROJECTOR, PLAIN, PLAIN_TEMPLATE, TENSORS, add_every_type,
                              engine_with_every_type)
from fake_store import GO_TEMPLATE, QWEN3, add_model
from gguf_writer import write_gguf


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    return ModelStore([add_every_type(tmp_path_factory.mktemp("types") / "own")])


@pytest.fixture(scope="module")
def unchecked(tmp_path_factory):
    engine = engine_with_every_type(tmp_path_factory.mktemp("unchecked"), {})
    yield engine
    engine.close()


@pytest.fixture(scope="module")
def checking(tmp_path_factory):
    engine = engine_with_every_type(tmp_path_factory.mktemp("checking"), {}, capability_records=True)
    yield engine
    engine.close()


@pytest.mark.parametrize("name", EXPECTED_RECORDS)
def test_every_type_gets_its_record_from_its_files(store, name):
    assert capability_record(store, store.get(name)).describe() == EXPECTED_RECORDS[name]


def test_the_record_says_how_many_prediction_layers_the_file_carries(tmp_path):
    add_model(tmp_path, "predicts", "1", {**PLAIN, "llama.nextn_predict_layers": 2}, {**TENSORS, "blk.1.nextn.eh_proj.weight": (4, 4)})
    store = ModelStore([tmp_path])
    assert capability_record(store, store.get("predicts:1")).describe()["prediction_layers"] == 2


def test_a_template_kept_outside_the_file_counts_only_when_the_engine_can_use_it(tmp_path):
    root = tmp_path / "own"
    untemplated = {**QWEN3, "tokenizer.chat_template": ""}
    add_model(root, "untemplated", "1", untemplated, TENSORS, template=GO_TEMPLATE)
    store = ModelStore([root])
    alone = capability_record(store, store.get("untemplated:1"))
    assert (alone.chat_template, alone.tools, alone.thinking) == (False, False, False)
    add_model(root, "donor", "1", QWEN3, TENSORS, template=GO_TEMPLATE)
    lent = capability_record(store, store.get("untemplated:1"))
    assert (lent.chat_template, lent.tools, lent.thinking) == (True, True, True)


def test_a_separate_tool_template_in_the_file_counts(tmp_path):
    root = tmp_path / "own"
    add_model(root, "two-templates", "1", {**PLAIN, "tokenizer.chat_template.tool_use": PLAIN_TEMPLATE}, TENSORS)
    store = ModelStore([root])
    assert capability_record(store, store.get("two-templates:1")).tools


def test_an_unreadable_projector_gives_no_vision(tmp_path):
    root = tmp_path / "own"
    add_model(root, "sees", "1", PLAIN, TENSORS, projector=PICTURE_PROJECTOR)
    store = ModelStore([root])
    model = store.get("sees:1")
    model.projector_path.write_bytes(b"not a model file")
    assert not capability_record(store, store.get("sees:1")).vision
    model.projector_path.unlink()
    assert not capability_record(store, store.get("sees:1")).vision


@pytest.mark.parametrize("flags, vision, speech", [
    ({}, True, False),
    ({"clip.has_vision_encoder": False}, False, False),
    ({"clip.has_vision_encoder": 1}, True, False),
    ({"clip.has_vision_encoder": 1, "clip.has_audio_encoder": True}, False, True),
    ({"clip.has_gen_audio_encoder": True}, False, True),
    ({"clip.has_audio_encoder": 1}, True, False),
])
def test_a_projector_is_judged_by_the_flags_it_states(tmp_path, flags, vision, speech):
    root = tmp_path / "own"
    add_model(root, "m", "1", PLAIN, TENSORS, projector={"general.architecture": "clip", **flags})
    store = ModelStore([root])
    record = capability_record(store, store.get("m:1"))
    assert (record.vision, record.speech) == (vision, speech)


def test_vision_weights_inside_the_model_file_count(tmp_path):
    root = tmp_path / "own"
    add_model(root, "m", "1", PLAIN, {**TENSORS, "v.blk.0.w": (10, 10)})
    store = ModelStore([root])
    assert capability_record(store, store.get("m:1")).vision


def test_expert_tensors_make_a_mixture_when_the_file_gives_no_count(tmp_path):
    root = tmp_path / "own"
    add_model(root, "m", "1", PLAIN, TENSORS)
    store = ModelStore([root])
    write_gguf(store.get("m:1").model_path, PLAIN, {"blk.0.ffn_gate_exps.weight": (10, 10)}, {"blk.0.ffn_gate_exps.weight": 64})
    assert capability_record(store, store.get("m:1")).type == "mixture-of-experts"


@pytest.mark.parametrize("file_type, shown", [(39, "NVFP4"), (143, "PTQ1_0"), (1024 + 15, "Q4_K_M"), (999, "999"), ("MY_MIX", "MY_MIX"),
                                              (True, None)])
def test_the_quantisation_is_named(tmp_path, file_type, shown):
    root = tmp_path / "own"
    add_model(root, "m", "1", {**PLAIN, "general.file_type": file_type}, TENSORS)
    store = ModelStore([root])
    assert capability_record(store, store.get("m:1")).quantization == shown


def test_the_lists_show_no_record_unless_asked(unchecked):
    engine = unchecked
    http_json(f"{engine.url}/api/generate", {"model": "plain:1"})
    listed = [*http_json(f"{engine.url}/api/tags")["models"], *http_json(f"{engine.url}/v1/models")["data"],
              *http_json(f"{engine.url}/api/ps")["models"], *http_json(f"{engine.url}/api/status")["loaded"],
              http_json(f"{engine.url}/api/show", {"model": "plain:1"})]
    assert not any("capability_record" in entry for entry in listed)


def test_the_lists_and_the_status_show_the_record(checking):
    http_json(f"{checking.url}/api/generate", {"model": "thinker:1"})
    tags = {entry["name"]: entry.get("capability_record") for entry in http_json(f"{checking.url}/api/tags")["models"]}
    assert {name: tags[name] for name in EXPECTED_RECORDS} == EXPECTED_RECORDS
    openai = {entry["id"]: entry.get("capability_record") for entry in http_json(f"{checking.url}/v1/models")["data"]}
    assert {name: openai[name] for name in EXPECTED_RECORDS} == EXPECTED_RECORDS
    expected = EXPECTED_RECORDS["thinker:1"]
    for loaded in (http_json(f"{checking.url}/api/ps")["models"], http_json(f"{checking.url}/api/status")["loaded"]):
        assert {entry["name"]: entry["capability_record"] for entry in loaded}["thinker:1"] == expected
    assert http_json(f"{checking.url}/api/show", {"model": "thinker:1"})["capability_record"] == expected


def test_a_listing_looks_for_lent_templates_once(tmp_path, monkeypatch):
    own = tmp_path / "own"
    for number in range(5):
        add_model(own, f"borrower{number}", "1", {**QWEN3, "tokenizer.chat_template": ""}, TENSORS, template=GO_TEMPLATE)
    add_model(own, "lender", "1", QWEN3, TENSORS, template=GO_TEMPLATE)
    engine = engine_with_every_type(tmp_path, {}, capability_records=True)
    listings = []
    list_models = store_module.ModelStore.models
    monkeypatch.setattr(store_module.ModelStore, "models", lambda self: listings.append(1) or list_models(self))
    try:
        for number in range(2):
            http_json(f"{engine.url}/api/generate", {"model": f"borrower{number}:1"})
        for path, field, most in (("/api/tags", "models", 2), ("/v1/models", "data", 2), ("/api/ps", "models", 1),
                                  ("/api/status", "loaded", 1)):
            listings.clear()
            entries = http_json(f"{engine.url}{path}")[field]
            borrowers = [entry for entry in entries if (entry.get("name") or entry["id"]).startswith("borrower")]
            assert len(borrowers) >= 2 and all(entry["capability_record"]["tools"] for entry in borrowers)
            assert len(listings) <= most, path
    finally:
        engine.close()


def test_the_setting_is_off_by_default_and_must_be_a_truth_value(tmp_path):
    assert Config().capability_records is False
    path = tmp_path / "engine.json"
    path.write_text(json.dumps({"capability_records": "yes"}))
    with pytest.raises(ValueError, match="capability_records must be true or false"):
        load_config(str(path))
