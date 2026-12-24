import json
import sys
import time
from pathlib import Path

import pytest
from forgetful_server import ForgetfulServer

from bench import bench

long_context = sys.modules["long_context"]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
MODEL = "made-up:latest"
TOOLS = [{"type": "function", "function": {"name": "recall_conversations", "description": "Search past conversations.", "parameters": {}}}]
ROOMY = 100_000
UNLOAD_ALL = bench.unload_all
QUESTIONS_PER_LENGTH = 2 * (len(long_context.FACT_DEPTHS) + len(long_context.PAIR_DEPTHS) + long_context.ABSENT_QUESTIONS)


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(bench, "unload_all", lambda base, *limits: None)
    running = ForgetfulServer()
    yield running
    running.close()


def measured(server, lengths, seconds=60, recall=0.9, first_word=30, context=ROOMY, stop=bench.never, seed=1):
    return bench.context_eval(server.url, MODEL, "You are Arty.", TOOLS, lengths, seed, seconds, recall, first_word, context, stop)


def lengths_run(result):
    return [row["length"] for row in result["lengths"]]


def test_a_server_that_remembers_everything_passes_every_length(server):
    result = measured(server, [1000, 2000])
    assert lengths_run(result) == [1000, 2000]
    assert [(item["right"], item["asked"], item["ended"]) for item in result["lengths"]] == [(QUESTIONS_PER_LENGTH,) * 2 + ("",)] * 2
    useful = result["longest_useful_prompt"]
    assert useful["tokens"] == result["lengths"][1]["prompt_tokens"] >= 2000
    assert useful["tokens"] == result["lengths"][1]["prompt_tokens_by_setting"]["text"]
    assert useful["tokens"] < result["lengths"][1]["prompt_tokens_by_setting"]["chat with tools"]
    assert "nothing longer was measured" in useful["reason"]
    assert {body["options"]["num_ctx"] for body in server.requests} == {ROOMY}


def test_half_of_the_questions_are_asked_in_a_chat_with_tools(server):
    measured(server, [1000])
    chats = [body for body in server.requests if body.get("tools")]
    assert len(chats) == QUESTIONS_PER_LENGTH / 2 and all(body["tools"] == TOOLS for body in chats)
    assert [message["role"] for message in chats[0]["messages"]] == ["system", *["user", "assistant"] * long_context.CHAT_PARTS, "user"]


def test_no_two_lengths_start_their_chats_alike(server):
    measured(server, [1000, 2000])
    assert len({body["messages"][0]["content"] for body in server.requests if body.get("tools")}) == 2


def test_a_prompt_over_the_context_may_not_be_shortened_unseen(server):
    measured(server, [1000])
    assert all(body["truncate"] is False for body in server.requests)


def test_the_run_stops_at_the_length_where_the_server_forgets(server):
    server.forgets = lambda tokens, question, with_tools: tokens > 3000
    result = measured(server, [1000, 2000, 4000, 8000])
    assert lengths_run(result) == [1000, 2000, 4000]
    assert result["lengths"][-1]["ended"] == long_context.CLEARLY_FAILED
    assert result["lengths"][-1]["asked"] < QUESTIONS_PER_LENGTH / 2
    assert result["longest_useful_prompt"]["tokens"] == result["lengths"][1]["prompt_tokens"]
    assert "length 4000: 0 of 6 answers right, at least 90% wanted" in result["longest_useful_prompt"]["reason"]


def test_a_narrow_miss_does_not_stop_the_run(server):
    server.forgets = lambda tokens, question, with_tools: 1500 < tokens < 3000 and "key" in question and not with_tools
    result = measured(server, [1000, 2000, 4000])
    assert [item["right"] for item in result["lengths"]] == [18, 16, 18]
    assert result["longest_useful_prompt"]["tokens"] == result["lengths"][2]["prompt_tokens"]
    assert "length 2000: 16 of 18 answers right" in result["longest_useful_prompt"]["reason"]


def test_a_model_that_calls_a_tool_instead_of_answering_fails_the_chat(server):
    server.calls_a_tool = True
    result = measured(server, [1000, 2000])
    assert lengths_run(result) == [1000]
    assert result["longest_useful_prompt"]["tokens"] is None
    assert result["lengths"][0]["results"][-1]["tools_used"] == ["recall_conversations"]


def test_a_first_word_over_the_limit_stops_the_run(server):
    server.waits = lambda tokens: 0.6 if tokens > 1500 else 0
    result = measured(server, [1000, 2000, 4000], first_word=0.5)
    assert lengths_run(result) == [1000, 2000]
    assert result["lengths"][1]["first_word_seconds"] >= 0.6
    assert result["longest_useful_prompt"]["tokens"] == result["lengths"][0]["prompt_tokens"]
    assert "at most 0.5 s wanted" in result["longest_useful_prompt"]["reason"]


def test_the_reading_speed_leaves_out_what_the_server_had_read_before(server):
    row_of_length = measured(server, [1000])["lengths"][0]
    assert row_of_length["reading_tokens_per_second"] == 1000.0
    again = measured(server, [1000])["lengths"][0]
    assert again["right"] == QUESTIONS_PER_LENGTH
    assert again["first_word_seconds"] == again["reading_tokens_per_second"] == "unavailable"


def test_a_small_cached_start_is_left_out_of_the_reading_speed(server):
    server.share_of_chats_read_before = 0.05
    row_of_length = measured(server, [1000])["lengths"][0]
    assert row_of_length["reading_tokens_per_second"] == 1000.0
    assert row_of_length["first_word_seconds"] != "unavailable"


def test_a_text_read_before_names_no_length_and_asks_for_another_seed(server):
    measured(server, [1000])
    useful = measured(server, [1000])["longest_useful_prompt"]
    assert useful["tokens"] is None and "another seed" in useful["reason"]
    assert measured(server, [1000], seed=2)["longest_useful_prompt"]["tokens"]


@pytest.mark.parametrize("read_before, first_word, passes", [(0, 0.3, False), (0, 5, True), (0.5, 0.3, False), (0.5, 5, False)])
def test_a_length_passes_only_when_both_first_words_were_timed_on_unread_texts(server, read_before, first_word, passes):
    server.share_of_chats_read_before = read_before
    server.waits = lambda tokens: 0.4 if server.requests[-1].get("tools") else 0
    result = measured(server, [1000], first_word=first_word)
    assert (result["longest_useful_prompt"]["tokens"] is not None) is passes
    timed = result["lengths"][0]["first_word_seconds"]
    assert timed == "unavailable" if read_before else timed >= 0.4


@pytest.mark.time_limit(10)
@pytest.mark.parametrize("trickles", [False, True])
def test_the_run_ends_when_the_set_time_is_over_even_inside_an_answer(server, trickles):
    server.trickles = trickles
    server.waits = lambda tokens: 0 if trickles else 30
    started = time.monotonic()
    result = measured(server, [1000, 2000], seconds=1)
    assert time.monotonic() - started < 5
    assert [item["ended"] for item in result["lengths"]] == [bench.OUT_OF_TIME]
    assert result["longest_useful_prompt"]["tokens"] is None
    assert "not finished (the set time ran out)" in result["longest_useful_prompt"]["reason"]


@pytest.mark.time_limit(10)
@pytest.mark.parametrize("loaded, load_waits", [([], 30), ([MODEL], 30), ([MODEL], 0)])
def test_loading_and_unloading_end_when_the_set_time_is_over(server, monkeypatch, loaded, load_waits):
    monkeypatch.setattr(bench, "unload_all", UNLOAD_ALL)
    server.loaded, server.load_waits = loaded, load_waits
    started = time.monotonic()
    result = measured(server, [1000], seconds=2.5)
    assert time.monotonic() - started < 5
    assert result["lengths"] == [] and server.requests == []
    assert "the model did not load (TimeoutError" in result["longest_useful_prompt"]["reason"]


def test_a_server_error_is_named_and_not_counted_as_forgetting(server):
    server.breaks_at_tokens = 1500
    result = measured(server, [1000, 2000, 4000])
    assert lengths_run(result) == [1000, 2000]
    assert result["lengths"][1]["asked"] == 0
    assert "length 2000: not finished (HTTPError: HTTP Error 500" in result["longest_useful_prompt"]["reason"]


def test_the_answer_says_whether_there_was_an_error_apart_from_the_reason(server):
    assert measured(server, [1000])["error"] == ""
    server.forgets = lambda tokens, question, with_tools: True
    assert measured(server, [1000], seed=2)["error"] == ""
    server.breaks_at_tokens = 1500
    assert measured(server, [1000, 2000], seed=3)["error"] == ""
    server.forgets = lambda tokens, question, with_tools: False
    assert measured(server, [1000, 2000], seed=4)["error"].startswith("length 2000: HTTPError: HTTP Error 500")
    server.loads = False
    assert "did not load" in measured(server, [1000], seed=5)["error"]


def test_a_text_the_server_cut_is_not_reported_as_forgetting(server):
    server.cuts_at_tokens = 1500
    result = measured(server, [1000, 2000, 4000])
    assert lengths_run(result) == [1000, 2000]
    useful = result["longest_useful_prompt"]
    assert useful["tokens"] == result["lengths"][0]["prompt_tokens"]
    assert "length 2000: not finished (the server cut the text, it counted 1500 tokens for " in useful["reason"]
    assert "length 2000: 0 of" not in useful["reason"]


def test_a_length_that_does_not_fit_in_the_context_is_not_asked(server):
    result = measured(server, [1000, 2000, 4000], context=3000)
    assert lengths_run(result) == [1000, 2000]
    reason = result["longest_useful_prompt"]["reason"]
    assert "length 4000: does not fit with the tools in a context of 3000 tokens" in reason
    assert "so it was not asked, a larger --num-ctx is needed" in reason


def test_the_answer_and_the_tools_have_to_fit_as_well(server):
    chats = [case.messages for case in long_context.cases_of(1, 1000, "You are Arty.") if case.setting == long_context.TOOL_CHAT]
    longest_chat = max(sum(len(message["content"]) for message in messages) for messages in chats)
    needed = -(-(longest_chat + len(json.dumps(TOOLS))) // 4) + 256
    assert lengths_run(measured(server, [1000], context=needed)) == [1000]
    assert lengths_run(measured(server, [1000], context=needed - 1)) == []


def test_the_tokens_the_server_counted_decide_whether_the_next_length_fits(server):
    assert lengths_run(measured(server, [1000, 2000], context=3500)) == [1000, 2000]
    server.characters_per_token = 2
    assert lengths_run(measured(server, [1000, 2000], context=3500, seed=2)) == [1000]


@pytest.mark.parametrize("counts_tokens", [True, False])
def test_the_reason_says_that_the_number_is_without_tools(server, counts_tokens):
    server.counts_tokens = counts_tokens
    useful = measured(server, [1000])["longest_useful_prompt"]
    assert f"{useful['tokens']} tokens without tools" in useful["reason"]


def test_the_default_context_with_the_fixture_tools_says_that_16000_was_not_asked(server):
    tools = json.loads((FIXTURES / "brain_tools.json").read_text())
    result = bench.context_eval(server.url, MODEL, "You are Arty.", tools, [8000, 16000], 1, 60, 0.9, 30)
    assert lengths_run(result) == [8000]
    assert "length 16000: does not fit with the tools in a context of 24576 tokens, so it was not asked" in result["longest_useful_prompt"]["reason"]


def test_a_model_that_does_not_load_is_reported(server):
    server.loads = False
    result = measured(server, [1000])
    assert result["lengths"] == [] and server.requests == []
    assert "the model did not load (HTTPError: HTTP Error 404" in result["longest_useful_prompt"]["reason"]


def test_without_a_context_the_one_the_engine_chose_is_used(server, monkeypatch):
    server.loaded = [MODEL]
    asked, call = [], bench.call

    def noted(base, path, body=None, timeout=bench.TIMEOUT_SECONDS):
        asked.append((path, body))
        return {"models": [{"name": MODEL, "context_length": 3500}]} if path == "/api/ps" else call(base, path, body, timeout)
    monkeypatch.setattr(bench, "call", noted)
    result = measured(server, [1000, 4000], context=bench.ENGINE_S_CHOICE)
    assert asked[0] == ("/api/generate", {"model": MODEL, "keep_alive": -1})
    assert result["num_ctx"] == 3500 and {body["options"]["num_ctx"] for body in server.requests} == {3500}
    assert lengths_run(result) == [1000] and "in a context of 3500 tokens" in result["ended"]


def test_a_server_that_counts_no_tokens_gets_the_length_asked_for(server):
    server.counts_tokens = False
    result = measured(server, [1000])
    assert result["lengths"][0]["prompt_tokens"] == result["lengths"][0]["reading_tokens_per_second"] == "unavailable"
    assert result["longest_useful_prompt"]["tokens"] == 1000
    assert "the server counted no tokens" in result["longest_useful_prompt"]["reason"]


def test_the_stop_request_ends_the_run_between_two_questions(server):
    result = measured(server, [1000, 2000], stop=lambda: len(server.requests) >= 3)
    assert len(server.requests) == 3 and lengths_run(result) == [1000]
    assert result["stopped_early"] is True and result["longest_useful_prompt"]["tokens"] is None


def test_the_part_runs_from_the_command_line(tmp_path, monkeypatch, server):
    prompt = tmp_path / "prompt.md"
    prompt.write_text("You are Arty.")
    output = tmp_path / "bench.json"
    monkeypatch.setattr(sys, "argv", ["bench", server.url, "test", "--parts", "context", "--context-models", MODEL, "--context-lengths", "2000,1000",
                                      "--context-seed", "4", "--least-recall", "0.8", "--most-first-word-seconds", "20", "--num-ctx", "50000",
                                      "--support", str(tmp_path), "--system-prompt", str(prompt), "--tools", str(FIXTURES / "brain_tools.json"),
                                      "--edit-tools", str(FIXTURES / "cli_edit_tools.json"), "--output", str(output)])
    assert bench.main() == 0
    part = json.loads(output.read_text())[f"context:{MODEL}"]
    assert lengths_run(part) == [1000, 2000] and part["seed"] == 4
    assert part["longest_useful_prompt"]["least_recall"] == 0.8 and part["longest_useful_prompt"]["most_first_word_seconds"] == 20


@pytest.mark.parametrize("option", ["--context-lengths=10", "--context-lengths=", "--context-seconds=0", "--context-seconds=nan",
                                    "--least-recall=90", "--least-recall=0", "--most-first-word-seconds=-1"])
def test_a_limit_that_makes_no_sense_is_refused(tmp_path, monkeypatch, capsys, option):
    needed = [part for name in ("--support", "--system-prompt", "--tools", "--edit-tools", "--output") for part in (name, str(tmp_path / "none"))]
    monkeypatch.setattr(sys, "argv", ["bench", "http://127.0.0.1:9", "test", *needed, option])
    with pytest.raises(SystemExit):
        bench.main()
    assert f"argument {option.split('=')[0]}" in capsys.readouterr().err
