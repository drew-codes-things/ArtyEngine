import json
import sys
import urllib.error
from pathlib import Path

import pytest

from bench import bench
from engine_harness import RunningEngine

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def bench_arguments(tmp_path, *extra):
    prompt = tmp_path / "prompt.md"
    prompt.write_text("You are Arty.")
    return ["bench", "http://127.0.0.1:9", "test", "--parts", "code", "--code-models", "qwen3:14b", "--support", str(tmp_path),
            "--system-prompt", str(prompt), "--tools", str(FIXTURES / "brain_tools.json"),
            "--edit-tools", str(FIXTURES / "cli_edit_tools.json"), "--output", str(tmp_path / "bench.json"), *extra]


@pytest.fixture
def answers_without_edits(monkeypatch):
    bodies = []

    def fake_call(base, path, body=None, timeout=bench.TIMEOUT_SECONDS):
        bodies.append(body)
        return {"message": {"content": "Nothing to change."}, "eval_count": 3, "eval_duration": 100_000_000}

    monkeypatch.setattr(bench, "call", fake_call)
    monkeypatch.setattr(bench, "sandbox_problem", lambda: "")
    return bodies


def test_requests_use_the_context_size_the_brain_sends_by_default(tmp_path, monkeypatch, answers_without_edits):
    monkeypatch.setattr(sys, "argv", bench_arguments(tmp_path))
    assert bench.main() == 0
    assert {body["options"]["num_ctx"] for body in answers_without_edits} == {bench.DEFAULT_CONTEXT_TOKENS}
    assert bench.DEFAULT_CONTEXT_TOKENS == 24576
    assert json.loads((tmp_path / "bench.json").read_text())["num_ctx"] == 24576


def test_a_chosen_context_size_reaches_every_request(tmp_path, monkeypatch, answers_without_edits):
    monkeypatch.setattr(sys, "argv", bench_arguments(tmp_path, "--num-ctx", "12288"))
    assert bench.main() == 0
    assert {body["options"]["num_ctx"] for body in answers_without_edits} == {12288}


def test_the_stop_file_ends_the_run_after_the_case_in_progress(tmp_path, monkeypatch, answers_without_edits):
    stop_file = tmp_path / "stop"
    real_call = bench.call

    def call_then_ask_to_stop(*arguments, **keywords):
        stop_file.touch()
        return real_call(*arguments, **keywords)

    monkeypatch.setattr(bench, "call", call_then_ask_to_stop)
    monkeypatch.setattr(sys, "argv", bench_arguments(tmp_path, "--stop-file", str(stop_file)))
    assert bench.main() == 0
    report = json.loads((tmp_path / "bench.json").read_text())
    assert len(answers_without_edits) == 1
    assert report["code:qwen3:14b"]["cases"] == 1 and report["code:qwen3:14b"]["stopped_early"] is True
    assert report["stopped"] == f"stop file {stop_file} appeared"


def test_a_stop_file_present_at_the_start_runs_nothing(tmp_path, monkeypatch, answers_without_edits):
    stop_file = tmp_path / "stop"
    stop_file.touch()
    monkeypatch.setattr(sys, "argv", bench_arguments(tmp_path, "--stop-file", str(stop_file)))
    assert bench.main() == 0
    assert answers_without_edits == []
    assert "code:qwen3:14b" not in json.loads((tmp_path / "bench.json").read_text())


def test_the_speed_part_runs_without_a_readable_card(monkeypatch):
    monkeypatch.setattr(bench.gpu, "nvidia_card_memory", lambda: None)
    monkeypatch.setattr(bench.gpu, "amd_card_memory", lambda drm=None: None)
    monkeypatch.setattr(bench, "call", lambda base, path, body=None, timeout=bench.TIMEOUT_SECONDS:
                        {"models": []} if path == "/api/ps" else {"eval_count": 4, "eval_duration": 100_000_000})
    monkeypatch.setattr(bench, "stream", lambda base, body: {"first_token_seconds": 0.1, "wall_seconds": 0.2, "content": "hi"})
    monkeypatch.setattr(bench.time, "sleep", lambda seconds: None)
    result = bench.speed("http://127.0.0.1:9", "qwen3:14b", "You are Arty.", [])
    assert result["vram_mb"] is None


def test_the_speed_part_reports_the_growth_an_amd_card_shows(monkeypatch):
    readings = iter([bench.gpu.GpuMemory(total_mb=16384, used_mb=500), bench.gpu.GpuMemory(total_mb=16384, used_mb=9500)])
    monkeypatch.setattr(bench.gpu, "nvidia_card_memory", lambda: None)
    monkeypatch.setattr(bench.gpu, "amd_card_memory", lambda drm=None: next(readings))
    monkeypatch.setattr(bench, "call", lambda base, path, body=None, timeout=bench.TIMEOUT_SECONDS:
                        {"models": []} if path == "/api/ps" else {"eval_count": 4, "eval_duration": 100_000_000})
    monkeypatch.setattr(bench, "stream", lambda base, body: {"first_token_seconds": 0.1, "wall_seconds": 0.2, "content": "hi"})
    monkeypatch.setattr(bench.time, "sleep", lambda seconds: None)
    assert bench.speed("http://127.0.0.1:9", "qwen3:14b", "You are Arty.", [])["vram_mb"] == 9000


def test_code_report_shows_inputs_and_units_on_request(tmp_path, monkeypatch, answers_without_edits):
    monkeypatch.setattr(sys, "argv", bench_arguments(tmp_path, "--show-inputs"))
    assert bench.main() == 0
    result = json.loads((tmp_path / "bench.json").read_text())["code:qwen3:14b"]["results"][0]
    assert result["tokens_per_second"] == {"value": 30.0, "unit": "tok/s", "samples": [{"tokens": 3, "seconds": 0.1}]}


def test_code_report_says_unavailable_when_the_server_sent_no_duration(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "call", lambda base, path, body=None, timeout=bench.TIMEOUT_SECONDS:
                        {"message": {"content": "Nothing to change."}, "eval_count": 3})
    monkeypatch.setattr(bench, "sandbox_problem", lambda: "")
    monkeypatch.setattr(sys, "argv", bench_arguments(tmp_path))
    assert bench.main() == 0
    report = json.loads((tmp_path / "bench.json").read_text())["code:qwen3:14b"]
    assert report["results"][0]["tokens_per_second"] == "unavailable"
    assert report["median_tokens_per_second"] == "unavailable"
    assert report["unavailable_speeds"] == len(report["results"])


def test_code_report_says_unavailable_when_the_server_sent_no_token_count(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "call", lambda base, path, body=None, timeout=bench.TIMEOUT_SECONDS:
                        {"message": {"content": "Nothing to change."}, "eval_duration": 100_000_000})
    monkeypatch.setattr(bench, "sandbox_problem", lambda: "")
    monkeypatch.setattr(sys, "argv", bench_arguments(tmp_path))
    assert bench.main() == 0
    report = json.loads((tmp_path / "bench.json").read_text())["code:qwen3:14b"]
    assert report["results"][0]["generated_tokens"] == "unavailable"
    assert report["generated_tokens"] == "unavailable"


def test_the_speed_part_says_unavailable_for_counts_and_first_tokens_it_never_got(monkeypatch):
    monkeypatch.setattr(bench.gpu, "nvidia_card_memory", lambda: None)
    monkeypatch.setattr(bench.gpu, "amd_card_memory", lambda drm=None: None)
    monkeypatch.setattr(bench, "call", lambda base, path, body=None, timeout=bench.TIMEOUT_SECONDS:
                        {"models": []} if path == "/api/ps" else {"eval_duration": 100_000_000})
    monkeypatch.setattr(bench, "stream", lambda base, body: {"first_token_seconds": None, "wall_seconds": 0.2, "content": ""})
    monkeypatch.setattr(bench.time, "sleep", lambda seconds: None)
    result = bench.speed("http://127.0.0.1:9", "qwen3:14b", "You are Arty.", [])
    assert result["first_token_short_seconds"] == "unavailable"
    assert result["long_prompt_tokens"] == "unavailable"
    assert result["story_tokens"] == "unavailable"
    assert result["unavailable_speeds"] == bench.SPEED_REPEATS


def speed_of(monkeypatch, stories=(400, 400), **long_prompt):
    replies = iter(stories)
    monkeypatch.setattr(bench, "unload_all", lambda base: None)
    monkeypatch.setattr(bench, "vram_used_mb", lambda: None)
    monkeypatch.setattr(bench, "call", lambda base, path, body=None: {"eval_count": next(replies) if path == "/api/chat" else 0, "eval_duration": 10_000})
    monkeypatch.setattr(bench, "stream", lambda base, body: {"first_token_seconds": 0.1, "wall_seconds": 0.2, "tools_used": [], "prompt_eval_count": 5000,
                                                             "prompt_eval_cached_count": 0, "prompt_eval_duration": 1_000_000_000, **long_prompt})
    return bench.speed("http://127.0.0.1:9", "qwen3:14b", "You are Arty.", [])


@pytest.mark.parametrize("stories", [(1, 400), (400, 1)])
def test_the_shortest_story_is_the_one_that_is_counted(monkeypatch, stories):
    assert speed_of(monkeypatch, stories)["story_tokens"] == 1


def test_the_reading_speed_counts_only_what_was_read_now(monkeypatch):
    found = speed_of(monkeypatch, prompt_eval_cached_count=4000)
    assert found["prompt_tokens_read"] == 1000 and found["prompt_tokens_per_second"] == 1000.0 and found["long_prompt_tokens"] == 5000


@pytest.mark.parametrize("reply, seconds", [
    ({}, 0.1), ({"first_token_seconds": None, "tools_used": ["calendar"]}, 0.2), ({"first_token_seconds": None}, "unavailable"),
    ({"prompt_eval_cached_count": 4000}, "unavailable")])
def test_a_first_word_counts_only_when_one_came_after_a_prompt_that_was_read(monkeypatch, reply, seconds):
    assert speed_of(monkeypatch, **reply)["first_token_long_cold_seconds"] == seconds


def test_the_cpu_part_compares_the_engine_s_choice_with_given_thread_counts(tmp_path, monkeypatch):
    bodies, processor = [], {"threads": 5, "prompt_threads": 14, "cpu_library": "haswell"}

    def fake_call(base, path, body=None, timeout=bench.TIMEOUT_SECONDS):
        if path == "/api/status":
            return {"processor": {"cores": 14}}
        if path == "/api/ps":
            return {"models": [{"name": "small:latest", "processor": processor}]}
        bodies.append(body)
        return {"eval_count": 20, "eval_duration": 2_000_000_000, "prompt_eval_count": 300, "prompt_eval_duration": 1_000_000_000}

    monkeypatch.setattr(bench, "call", fake_call)
    monkeypatch.setattr(bench, "unload_all", lambda base: None)
    monkeypatch.setattr(sys, "argv", bench_arguments(tmp_path, "--parts", "cpu", "--cpu-models", "small:latest", "--thread-counts", "0,4"))
    assert bench.main() == 0
    part = json.loads((tmp_path / "bench.json").read_text())["cpu:small:latest"]
    assert part["machine"] == {"cores": 14}
    assert [(result["asked_threads"], result["prompt_tokens_per_second"], result["generate_tokens_per_second"], result["processor"])
            for result in part["results"]] == [("engine's choice", 300.0, 10.0, processor), (4, 300.0, 10.0, processor)]
    assert all(body["options"]["num_gpu"] == 0 for body in bodies)
    assert [body["options"].get("num_thread") for body in bodies] == [None, None, 4, 4]


@pytest.mark.parametrize("counts", ["-1", "four", ""])
def test_a_thread_count_that_is_no_count_is_refused(tmp_path, monkeypatch, counts):
    monkeypatch.setattr(sys, "argv", bench_arguments(tmp_path, f"--thread-counts={counts}"))
    with pytest.raises(SystemExit):
        bench.main()


def test_a_sandbox_that_cannot_even_be_prepared_is_a_problem_and_no_crash(tmp_path, monkeypatch):
    (tmp_path / "file").write_text("")
    monkeypatch.setattr(bench, "CHECK_ROOT", str(tmp_path / "file" / "checks"))
    assert bench.sandbox_problem().startswith("NotADirectoryError")


def test_an_error_of_the_server_keeps_the_reason_it_gave(tmp_path):
    engine = RunningEngine(tmp_path, {})
    try:
        with pytest.raises(urllib.error.HTTPError, match="HTTP Error 404.*model 'gone' not found"):
            bench.call(engine.url, "/api/generate", {"model": "gone"})
    finally:
        engine.close()


@pytest.mark.parametrize("breaks", [False, True])
def test_the_chat_and_the_code_part_list_the_requests_that_failed(tmp_path, monkeypatch, answers_without_edits, breaks):
    (tmp_path / "eval_scoring.py").write_text("from collections import namedtuple\nOutcome = namedtuple('Outcome', 'text tools seconds error', defaults=[''])\n"
                                              "score = lambda case, outcome: {'tools_used': []}\nsummarise = len\n")
    (tmp_path / "e2e_battery.py").write_text("from types import SimpleNamespace\nCHAT_CASES = [SimpleNamespace(message='hi', tools=())]\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in ("eval_scoring", "e2e_battery"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    if breaks:
        monkeypatch.setattr(bench, "call", lambda *arguments, **more: 1 / 0)
    wanted = ["ZeroDivisionError: division by zero"] if breaks else []
    assert bench.chat_eval("http://127.0.0.1:9", "m", "prompt", [])["errors"] == wanted
    assert bench.code_eval("http://127.0.0.1:9", "m", [])["errors"] == wanted * len(bench.TASKS)
    for name in ("eval_scoring", "e2e_battery"):
        sys.modules.pop(name, None)
