import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import model_matrix
from arty_engine.failures import MODEL_FAILED
from arty_engine.scrub import CORE_WORD
from engine_harness import RunningEngine
from every_model_type import EXPECTED_RECORDS, PLAIN, PLAIN_TEMPLATE, TENSORS, add_every_type
from fake_store import GO_TEMPLATE, INLINE_VISION, QWEN3, add_model

GOOD_CALL = {"id": "c1", "type": "function", "function": {"name": "calculate", "arguments": "{\"expression\": \"12*15\"}"}}


def message(**fields) -> dict:
    return {"json": {"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "", **fields}}]}}


def working_chat(body: dict) -> dict:
    if body.get("tools"):
        return message(tool_calls=[GOOD_CALL])
    if isinstance(body["messages"][-1]["content"], list):
        return message(content="Red.")
    if (body.get("chat_template_kwargs") or {}).get("enable_thinking"):
        return message(content="42", reasoning_content="17 and 25 make 42")
    return message(content="Hello to you")


def working_embeddings(body: dict) -> dict:
    return {"json": {"data": [{"index": index, "embedding": [0.1, 0.2 + index]} for index, _ in enumerate(body["input"])]}}


def working_rerank(body: dict) -> dict:
    return {"json": {"results": [{"index": index, "relevance_score": 0.9 if "Paris" in text else 0.1}
                                 for index, text in enumerate(body["documents"])]}}


WORKING = {"/v1/chat/completions": working_chat, "/v1/embeddings": working_embeddings, "/v1/rerank": working_rerank}


class Bench:
    def __init__(self, tmp_path):
        self.tmp_path = tmp_path
        self.engines = []

    def run(self, replies: dict | None = None, only: str = "", records: bool = True) -> tuple[int, dict]:
        engine = RunningEngine(self.tmp_path, {**WORKING, **(replies or {})}, vram_budget_mb=100000, capability_records=records)
        self.engines.append(engine)
        config, output = self.tmp_path / "engine.json", self.tmp_path / "matrix.json"
        config.write_text(json.dumps({"store": str(self.tmp_path / "own"), "capability_records": records}))
        status = model_matrix.main([str(output), "--config", str(config), "--engine-url", engine.url, "--only", only])
        return status, {entry["model"]: entry for entry in json.loads(output.read_text())["models"]}


@pytest.fixture
def bench(tmp_path):
    add_every_type(tmp_path / "own")
    made = Bench(tmp_path)
    yield made
    for engine in made.engines:
        engine.close()


def failures(entry: dict) -> dict:
    return {check["check"]: check["why"] for check in entry["checks"] if check["result"] == "failed"}


def test_every_type_is_checked_for_what_it_can_and_cannot_do(bench, capsys):
    status, entries = bench.run()
    assert status == 0, entries
    assert {name: entry["capability_record"] for name, entry in entries.items()} == EXPECTED_RECORDS
    checked = {name: [check["check"] for check in entry["checks"]] for name, entry in entries.items()}
    assert checked == {
        "plain:1": ["text", "tools refused", "pictures refused"],
        "bare:1": ["text", "tools refused", "pictures refused"],
        "experts:1": ["text", "tools", "pictures refused"],
        "thinker:1": ["text", "tools", "pictures refused", "thinking"],
        "sees:1": ["text", "tools refused", "vision"],
        "hears:1": ["text", "tools refused", "pictures refused", "speech"],
        "sees-and-hears:1": ["text", "tools refused", "vision", "speech"],
        "embedder:1": ["embedding", "chat refused"],
        "reranker:1": ["reranker", "chat refused"],
        "speaker:1": ["speech"],
    }
    outcomes = {name: entry["outcome"] for name, entry in entries.items()}
    assert outcomes == {**dict.fromkeys(EXPECTED_RECORDS, "passed"), "speaker:1": "not checked"}
    assert "9 passed, 0 failed, 1 not checked" in capsys.readouterr().out


@pytest.mark.parametrize("model, path, reply, check, why", [
    ("plain:1", "/v1/chat/completions", message(content="  "), "text", "empty"),
    ("experts:1", "/v1/chat/completions", message(content="180"), "tools", "no tool call"),
    ("thinker:1", "/v1/chat/completions", message(content="42", tool_calls=[GOOD_CALL]), "thinking", "no thinking"),
    ("sees:1", "/v1/chat/completions", message(content="Blue"), "vision", "red"),
    ("embedder:1", "/v1/embeddings", {"json": {"data": [{"index": 0, "embedding": [0.0]}, {"index": 1, "embedding": [0.0]}]}},
     "embedding", "all zero"),
    ("embedder:1", "/v1/embeddings", {"json": {"data": [{"index": 0, "embedding": [0.1]}, {"index": 1, "embedding": [0.1]}]}},
     "embedding", "same vector"),
    ("reranker:1", "/v1/rerank", {"json": {"results": [{"index": 0, "relevance_score": 0.9}, {"index": 1, "relevance_score": 0.1}]}},
     "reranker", "unrelated"),
    ("reranker:1", "/v1/rerank", {"json": {"results": 3}}, "reranker", "wrong shape"),
    ("plain:1", "/v1/chat/completions", {"error": "it fell over", "status": 500}, "text", MODEL_FAILED),
])
def test_a_model_that_misbehaves_is_marked_failed(bench, capsys, model, path, reply, check, why):
    status, entries = bench.run({path: reply}, only=model)
    assert status == 1
    assert why in failures(entries[model])[check]
    assert f"FAILED       {model}" in capsys.readouterr().out


def test_only_the_model_that_fails_is_marked(bench):
    status, entries = bench.run({"/v1/embeddings": {"error": "no"}})
    assert status == 1
    assert [name for name, entry in entries.items() if entry["outcome"] == "failed"] == ["embedder:1"]


def test_files_that_cannot_be_read_or_run_are_marked_failed(bench):
    own = bench.tmp_path / "own"
    add_model(own, "inline", "1", INLINE_VISION, {"v.blk.0.w": (10, 10)})
    add_model(own, "broken", "1", {"general.architecture": "llama"}, {}).write_text("{")
    status, entries = bench.run(only="inline:1,broken:1,absent:1")
    assert status == 1
    assert {name: list(failures(entry)) for name, entry in entries.items()} == {
        "inline:1": ["runnable"], "broken:1": ["read"], "absent:1": ["read"]}


def test_an_engine_that_does_not_answer_passes_no_refusal_check():
    client = model_matrix.EngineClient("http://127.0.0.1:1", "plain:1", 5)
    assert model_matrix.run_check("tools refused", model_matrix.check_tools_refused, client)["result"] == "failed"


def test_a_request_passed_on_to_a_model_that_cannot_serve_it_is_a_failure(bench):
    bench.run(only="sees:1")
    client = model_matrix.EngineClient(bench.engines[0].url, "sees:1", 30)
    outcome = model_matrix.run_check("pictures refused", model_matrix.check_pictures_refused, client)
    assert outcome["result"] == "failed" and "cannot serve" in outcome["why"]


def test_a_refusal_with_another_status_is_a_failure(bench):
    bench.run({"/v1/chat/completions": {"error": "it fell over", "status": 500}}, only="sees:1")
    client = model_matrix.EngineClient(bench.engines[0].url, "sees:1", 30)
    outcome = model_matrix.run_check("pictures refused", model_matrix.check_pictures_refused, client)
    assert outcome["result"] == "failed" and "refused with the wrong error" in outcome["why"]


def outcomes_of(entry: dict) -> dict:
    return {check["check"]: check["result"] for check in entry["checks"]}


def test_every_type_passes_with_the_setting_off(bench):
    add_model(bench.tmp_path / "own", "two-templates", "1", {**PLAIN, "tokenizer.chat_template.tool_use": PLAIN_TEMPLATE}, TENSORS)
    status, entries = bench.run(records=False)
    assert status == 0, entries
    assert outcomes_of(entries["hears:1"]) == {"text": "passed", "tools refused": "passed", "vision": "not checked", "speech": "not checked"}
    assert outcomes_of(entries["two-templates:1"]) == {"text": "passed", "tools": "not checked", "pictures refused": "passed"}
    assert outcomes_of(entries["plain:1"]) == {"text": "passed", "tools refused": "passed", "pictures refused": "passed"}


def test_what_the_files_leave_open_is_not_checked(bench):
    add_model(bench.tmp_path / "own", "stored-only", "1", {**QWEN3, "tokenizer.chat_template": ""}, TENSORS,
              template=GO_TEMPLATE + "{{ .Prompt }}")
    status, entries = bench.run(only="stored-only:1")
    assert status == 0, entries
    assert outcomes_of(entries["stored-only:1"]) == {"text": "passed", "tools": "not checked", "pictures refused": "passed"}


def test_a_reason_is_scrubbed_and_then_cut():
    why = model_matrix.result("text", "failed", f"https://example.com/{CORE_WORD}-org/" + "x" * 1000 + " " + "y" * 1000)["why"]
    assert why.startswith("(link removed) y") and len(why) == 300


@pytest.mark.parametrize("fields, config_fields", [
    ({"general.file_type": "\x1b[2J\n\u202e" + "Q" * 1_000_000}, {}),
    ({}, {"model_type": "\x1b[2J\n\u202e" + "7" * 1_000_000}),
    ({}, {"model_type": ["\x1b[2J\n"]}),
])
def test_text_from_a_model_file_is_cut_and_escaped_before_it_is_printed(bench, capsys, fields, config_fields):
    add_model(bench.tmp_path / "own", "hostile", "1", {**PLAIN, **fields}, TENSORS, config_fields=config_fields)
    status, _ = bench.run(only="hostile:1")
    line, counts, end = capsys.readouterr().out.split("\n")
    assert status == 0 and counts.startswith("1 passed") and end == ""
    assert line.isprintable() and "\\x1b[2J" in line and len(line) < 300


def test_a_reason_and_a_name_are_printed_on_one_line():
    reasons = [model_matrix.result("runnable", "failed", "\x1b[31m\nPASSED other:1" + "z" * 1000)]
    line = model_matrix.summary_line({"model": "a\n\x1b[0m" + "b" * 1000, "outcome": "failed", "checks": reasons})
    assert line.isprintable() and "\\x1b[31m\\nPASSED other:1" in line and len(line) < 700


def test_the_lent_templates_are_looked_up_once_for_all_models(bench, monkeypatch):
    own = bench.tmp_path / "own"
    for number in range(3):
        add_model(own, f"borrower{number}", "1", {**QWEN3, "tokenizer.chat_template": ""}, TENSORS, template=GO_TEMPLATE)
    add_model(own, "lender", "1", QWEN3, TENSORS, template=GO_TEMPLATE)
    store = model_matrix.ModelStore([own])
    listings = []
    list_models = store.models
    monkeypatch.setattr(store, "models", lambda: listings.append(1) or list_models())
    borrowers = [f"borrower{number}:1" for number in range(3)]
    entries = model_matrix.run_matrix(store, borrowers, "http://127.0.0.1:1", show=lambda line: None)
    assert all(entry["capability_record"]["tools"] for entry in entries) and len(listings) == 1


def test_an_empty_store_checks_nothing_and_says_so(tmp_path, capsys):
    config = tmp_path / "engine.json"
    config.write_text(json.dumps({"store": str(tmp_path / "nothing")}))
    assert model_matrix.main([str(tmp_path / "out.json"), "--config", str(config)]) == 1
    assert "nothing was checked" in capsys.readouterr().err
