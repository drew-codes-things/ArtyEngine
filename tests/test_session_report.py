import pytest

from bench import session

report = session.sys.modules["session_report"]
MODEL = "big:14b"


def record(kind, answer, **about):
    return {"kind": kind, "model": MODEL, "status": "done", "why": "", "about": about, "answer": answer, "seconds": 5,
            "session": "2026-12-24 22:00:00 aa", "conditions": {"context": 4096, "model file": ["big.gguf", 10, 20], "runtime build": "b1"}}


def speed(prompt, reply):
    return {"prompt_tokens_per_second": prompt, "generate_tokens_per_second": reply}


@pytest.mark.parametrize("reply, passes", [(10.0, False), (10.4, False), (10.8, True)])
def test_an_expert_cache_passes_only_by_the_margin_of_the_tuning(reply, passes):
    records = {"off": record("experts", speed(1000, 10.0), settings={}, compared_with="off")}
    size = record("experts", speed(1000, reply), settings={"expert_cache_mb": 1024}, compared_with="off")
    found = report.judged(size, records)
    assert found["passes"] is passes
    assert found["setting"] == ({"model_settings": {MODEL: {"expert_cache_mb": 1024}}} if passes else None)


def test_a_size_without_its_comparison_is_not_judged():
    size = record("experts", speed(1000, 20.0), settings={"expert_cache_mb": 1024}, compared_with="off")
    assert report.judged(size, {})["passes"] is None


@pytest.mark.parametrize("changed, said", [
    ({"conditions": {"context": 8192, "model file": ["big.gguf", 10, 20], "runtime build": "b1"}}, "another context"),
    ({"conditions": {"context": 4096, "model file": ["big.gguf", 10, 21], "runtime build": "b1"}}, "another model file"),
    ({"conditions": {"context": 4096, "model file": ["big.gguf", 10, 20], "runtime build": "b2"}}, "another runtime build"),
    ({"session": "2026-12-25 22:00:00 bb"}, "in this session")])
def test_a_size_is_not_compared_with_a_run_under_other_conditions(changed, said):
    size = record("experts", speed(1000, 20.0), settings={"expert_cache_mb": 1024}, compared_with="off")
    off = record("experts", speed(1000, 10.0), settings={}, compared_with="off")
    assert report.judged(size, {"off": off})["passes"] is True
    found = report.judged(size, {"off": {**off, **changed}})
    assert found["passes"] is None and found["setting"] is None and said in found["why"]


def test_a_size_keeps_its_own_comparison_when_the_other_step_ran_again():
    size = record("experts", speed(1000, 20.0), settings={"expert_cache_mb": 1024}, compared_with="off")
    old = record("experts", speed(1000, 10.0), settings={}, compared_with="off")
    new = {**record("experts", speed(1000, 40.0), settings={}, compared_with="off"), "session": "2026-12-25 22:00:00 bb"}
    assert report.judged(size, {"off": new, report.name_apart("off", old): old})["passes"] is True


def test_the_table_shows_sessions_and_unlike_sizes_apart():
    answer = {"speed": {**speed(1000, 20.0), "first_token_long_cold_seconds": 1, "vram_mb": 5}, "chat": {"summary": {"passed": 1}}, "code": {"skipped": "x"}}
    first = {**record("sizes", answer, size_mb=1), "model": "one:1b"}
    other_file = {**first, "model": "two:2b", "conditions": {**first["conditions"], "model file": ["two.gguf", 1, 2]}}
    other_context = {**first, "model": "three:3b", "conditions": {**first["conditions"], "context": 8192}}
    later = {**first, "model": "four:4b", "session": "2026-12-25 22:00:00 bb"}
    page = report.table({found["model"]: found for found in (first, other_file, other_context, later)})
    parts = [part for part in page.split("## ") if "What each size can do" in part]
    assert [[name for name in ("one:1b", "two:2b", "three:3b", "four:4b") if name in part] for part in parts] == [
        ["four:4b"], ["one:1b", "two:2b"], ["three:3b"]]
    steps = [part for part in page.split("## ") if part.startswith("Session")]
    assert ["four:4b |" in part for part in steps] == [True, False] and "| one:1b |" in steps[1]


@pytest.mark.parametrize("disk, passes", [(2.0, True), (4.2, False)])
def test_a_saved_prompt_counts_its_restore(disk, passes):
    answer = {"problem": "", "read_seconds": 4.5, "restore_seconds": 0.5, "first_word_seconds": {"read": 4.9, "memory": 0.1, "disk": disk}}
    found = report.judged(record("prompt", answer), {})
    assert found["passes"] is passes and "0.5 s, reading 4.5 s" in found["why"]


@pytest.mark.parametrize("kind", ["context", "guess", "pair", "experts", "tune", "prompt", "sizes"])
@pytest.mark.parametrize("answer", [None, {}, [], {"lengths": 3}, "text"])
def test_an_answer_of_another_shape_is_called_broken(kind, answer):
    with pytest.raises(report.BrokenAnswer):
        report.judged(record(kind, answer, settings={}, context_now=1), {})


def test_a_model_that_did_not_load_is_a_broken_answer():
    answer = {"lengths": [], "longest_useful_prompt": {"tokens": None, "reason": "no length passed; the model did not load"}}
    with pytest.raises(report.BrokenAnswer, match="did not load"):
        report.judged(record("context", answer, context_now=1), {})


def test_a_server_error_in_a_context_step_is_a_broken_answer_that_says_why():
    row = {"length": 1000, "prompt_tokens": 1000, "prompt_tokens_by_setting": {"text": 1000}}
    answer = {"lengths": [row], "longest_useful_prompt": {"tokens": 1000, "reason": ""}, "num_ctx": 8192, "error": "length 2000: HTTP Error 500"}
    with pytest.raises(report.BrokenAnswer, match="length 2000: HTTP Error 500"):
        report.judged(record("context", answer, context_now=1), {})
    assert report.judged(record("context", {**answer, "error": ""}, context_now=1), {})["passes"]


@pytest.mark.parametrize("part", ["chat", "code"])
def test_a_request_that_failed_in_the_sizes_step_is_a_broken_answer(part):
    answer = {"speed": speed(1000, 20.0), "chat": {"errors": []}, "code": {"errors": []}}
    assert report.judged(record("sizes", answer), {})["passes"] is None
    with pytest.raises(report.BrokenAnswer, match="HTTP Error 503"):
        report.judged(record("sizes", {**answer, part: {"errors": ["HTTP Error 503"]}}), {})


def test_a_prompt_step_with_nothing_to_compare_is_a_broken_answer():
    answer = {"problem": "restoring failed", "first_word_seconds": {}}
    with pytest.raises(report.BrokenAnswer, match="restoring failed"):
        report.judged(record("prompt", answer), {})


def test_a_guess_that_should_rest_while_thinking_says_so():
    kinds = {"code edit": {"gain": 0.3}, "thinking": {"gain": -0.2}}
    answer = {"interrupted": "", "types": {"draft-mtp": {"helps": True, "why": "used", "kinds": kinds, "rests_while_thinking": True},
                                           "ngram-mod": {"helps": False, "why": "not used: the runtime failed with it"}}}
    found = report.judged(record("guess", answer), {})
    assert found["setting"] == {"speculative": {MODEL: {"spec_type": "draft-mtp"}}} and "rest in chats that think" in found["note"]


def test_a_pipe_or_a_line_break_does_not_break_the_table():
    failed = {**record("sizes", None), "status": "failed", "why": "a | b\nc"}
    assert "| a / b c |" in report.table({"sizes:x": failed})


@pytest.mark.parametrize("option", ["--steps=other", "--pairs=big", "--until=25:00", "--expert-sizes=0"])
def test_an_option_that_makes_no_sense_is_refused(option):
    with pytest.raises(SystemExit):
        session.parser().parse_args(["--models", "x", "--folder", "y", option])
