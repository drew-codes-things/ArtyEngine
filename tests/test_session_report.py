import pytest

from bench import session

report = session.sys.modules["session_report"]
MODEL = "big:14b"


def run(answer, start=50, end=60):
    return {"answer": answer, "seconds": 5, "temperature_c": {"start": start, "end": end}}


def saved(seconds, tokens=2000, **counted):
    return {"problem": "", "read_seconds": 4.5, "restore_seconds": 0.5, "first_word_seconds": {"read": 4.9, "memory": 0.1, "disk": seconds},
            "tokens": tokens, "prompt_tokens": {"read": 2010, "memory": 2010, "disk": 2010, **counted}}


def with_runs(kind, answers, **about):
    return {**record(kind, None, **about), "runs": [run(answer, 50 + number, 60 + number) for number, answer in enumerate(answers)]}


def record(kind, answer, **about):
    return {"kind": kind, "model": MODEL, "status": "done", "why": "", "about": about, "runs": [run(answer)] * 3,
            "session": "2026-12-24 22:00:00 aa", "conditions": {"context": 4096, "model file": ["big.gguf", 10, 20], "runtime build": "b1"}}


def speed(prompt, reply, read=5000, written=400):
    return {"prompt_tokens_per_second": prompt, "generate_tokens_per_second": reply, "prompt_tokens_read": read, "story_tokens": written,
            "first_token_long_cold_seconds": 1}


@pytest.mark.parametrize("read, written, said", [
    (5000, 1, "the shortest story had 1 tokens and the comparison needs 250"), (5000, 249, "249 tokens"), (999, 400, "the prompt that was read had 999 tokens"),
    (5000, "unavailable", "did not say how many tokens the shortest story had"), ("unavailable", 400, "how many tokens the prompt that was read had")])
@pytest.mark.parametrize("kind", ["experts", "sizes"])
def test_a_speed_over_too_few_tokens_is_a_broken_answer(kind, read, written, said):
    def step(measured):
        answer = measured if kind == "experts" else {"speed": measured, "chat": {}, "code": {}}
        return record(kind, answer, settings={"x": 1}, compared_with="off")
    records = {"off": record("experts", speed(1000, 10.0), settings={}, compared_with="off")}
    with pytest.raises(report.BrokenAnswer, match=said):
        report.judged(step(speed(1000, 100_000.0, read, written)), records)
    report.judged(step(speed(1000, 100_000.0, 1000, 250)), records)


def test_a_size_without_a_first_word_is_a_broken_answer():
    answer = {"speed": {**speed(1000, 20.0), "first_token_long_cold_seconds": "unavailable"}, "chat": {}, "code": {}}
    with pytest.raises(report.BrokenAnswer, match="the first word was not timed"):
        report.judged(record("sizes", answer), {})


@pytest.mark.parametrize("reply, passes", [(10.0, False), (10.4, False), (10.8, True)])
def test_an_expert_cache_passes_only_by_the_margin_of_the_tuning(reply, passes):
    records = {"off": record("experts", speed(1000, 10.0), settings={}, compared_with="off")}
    size = record("experts", speed(1000, reply), settings={"expert_cache_mb": 1024}, compared_with="off")
    found = report.judged(size, records)
    assert found["passes"] is passes
    assert found["setting"] == ({"model_settings": {MODEL: {"expert_cache_mb": 1024}}} if passes else None)


@pytest.mark.parametrize("off, size, passes", [
    ([10, 10, 10], [10.8, 10.8, 10.8], True), ([10, 10, 10], [20, 5, 20], False), ([7, 10, 10], [11, 11, 11], False),
    ([10, 10.1, 9.9], [12, 12.1, 11.9], True), ([10, 10, 10], [5, 20, 20], False)])
def test_faster_means_over_the_margin_and_over_the_spread_of_both(off, size, passes):
    records = {"off": with_runs("experts", [speed(1000, reply) for reply in off], settings={}, compared_with="off")}
    found = report.judged(with_runs("experts", [speed(1000, reply) for reply in size], settings={"x": 1}, compared_with="off"), records)
    assert found["passes"] is passes


def test_the_middle_value_and_the_spread_are_named():
    found = report.judged(with_runs("experts", [speed(1000, reply) for reply in (10, 50, 25)], settings={}, compared_with="off"), {})
    assert "11 s (6 s to 26 s in 3 runs)" in found["why"]


def test_the_table_names_the_runs_and_the_temperatures():
    answers = [{"speed": {**speed(1000, reply), "first_token_long_cold_seconds": 1, "vram_mb": 5}, "chat": {"summary": {"passed": passed}},
                "code": {"passed": passed, "cases": 7}} for reply, passed in ((20.0, 3), (30.0, 5), (22.0, 4))]
    page = report.table({"sizes:x": with_runs("sizes", answers, size_mb=1)})
    assert "| 3 | 50 to 60, 51 to 61, 52 to 62 |" in page
    assert "| passed 4 (3 to 5) | 4 (3 to 5) of 7 | 1000 (1000 to 1000) | 22 (20 to 30) |" in page


@pytest.mark.parametrize("disks, passes", [((2.0, 2.0, 2.0), True), ((2.0, 0.5, 4.4), False)])
def test_a_saved_prompt_has_to_beat_the_spread(disks, passes):
    assert report.judged(with_runs("prompt", [saved(disk) for disk in disks]), {})["passes"] is passes


@pytest.mark.parametrize("answer, said", [
    (saved(2.0, disk=5), "the disk prompt had 5 tokens and the comparison needs 2000"), (saved(2.0, read=1999), "the read prompt had 1999 tokens"),
    (saved(2.0, memory="unavailable"), "how many tokens the memory prompt had"), (saved(2.0, tokens=999), "the saved prompt had 999 tokens")])
def test_a_first_word_after_another_or_a_short_prompt_is_a_broken_answer(answer, said):
    with pytest.raises(report.BrokenAnswer, match=said):
        report.judged(record("prompt", answer), {})


def guess(gain, helps=True, written=160, differs=()):
    return {"interrupted": "", "types": {"ngram-mod": {"helps": helps, "why": "measured", "kinds": {"code edit": {"gain": gain}}, "rests_while_thinking": False,
                                                       "fewest_tokens": {"code edit": written}, "differs": list(differs)}}}


@pytest.mark.parametrize("written, said", [(1, "the shortest code edit with ngram-mod had 1 tokens and the comparison needs 34"), (33, "33 tokens"),
                                           (None, "how many tokens the shortest code edit with ngram-mod had")])
def test_a_guess_over_too_few_tokens_is_a_broken_answer(written, said):
    with pytest.raises(report.BrokenAnswer, match=said):
        report.judged(record("guess", guess(9.0, written=written)), {})
    assert report.judged(record("guess", guess(0.3, written=34)), {})["passes"] is True
    assert report.judged(record("guess", guess(9.0, False, written, ["code edit"])), {})["passes"] is False


@pytest.mark.parametrize("answers, passes", [
    ([guess(0.3), guess(0.31), guess(0.29)], True), ([guess(0.3), guess(0.31), guess(0.02, False)], False),
    ([guess(0.12), guess(0.9), guess(0.5)], False)])
def test_a_guess_has_to_help_every_time_and_beat_the_spread(answers, passes):
    assert report.judged(with_runs("guess", answers), {})["passes"] is passes


def tuned(winner, first, best):
    return {"interrupted": "", "recorded": True, "why": "tuned", "winner": winner,
            "tries": [{"settings": {}, "request_seconds": first}, {"settings": winner, "request_seconds": best}]}


@pytest.mark.parametrize("answers, passes", [
    ([tuned({"batch": 2048}, 10, 8)] * 3, True), ([tuned({"batch": 2048}, 10, 8)] * 2 + [tuned({"batch": 1024}, 10, 8)], False),
    ([tuned({"batch": 2048}, 10, best) for best in (8, 9, 5)], False), ([tuned({}, 10, 10)] * 3, False)])
def test_a_tuning_has_to_choose_the_same_every_time_and_beat_the_spread(answers, passes):
    assert report.judged(with_runs("tune", answers), {})["passes"] is passes


def test_the_context_in_the_middle_counts():
    answers = [{"lengths": [{"length": tokens, "prompt_tokens": tokens, "prompt_tokens_by_setting": {"text": tokens}}] if tokens else [{}],
                "longest_useful_prompt": {"tokens": tokens, "reason": "none passed"}, "num_ctx": 100_000, "error": ""} for tokens in (16000, None, 4000)]
    found = report.judged(with_runs("context", answers, context_now=4096), {})
    assert found["passes"] and "useful up to 4000 tokens (0 to 16000 tokens in 3 runs)" in found["why"]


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
    found = report.judged(record("prompt", saved(disk)), {})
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
    answer = {"interrupted": "", "types": {"draft-mtp": {"helps": True, "why": "used", "kinds": kinds, "rests_while_thinking": True,
                                                         "fewest_tokens": dict.fromkeys(kinds, 160), "differs": []},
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


def test_the_help_can_be_shown(capsys):
    with pytest.raises(SystemExit) as ended:
        session.parser().parse_args(["--help"])
    assert ended.value.code == 0 and "(default: 85% of the card)" in " ".join(capsys.readouterr().out.split())
