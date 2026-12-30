import re
from pathlib import Path

import pytest

from arty_engine import knownanswers
from arty_engine.knownanswers import (BROKEN, EMPTY, FEWEST_RIGHT, JSON_OBJECT, LOOPS, MOST_LOST, QUESTIONS, TEXT, TOOL_CALL, Outcome, fault_in,
                                      judged_answer, names)
from test_runtime_test import called, right_answer

DOCS = Path(__file__).resolve().parents[1] / "docs"
JSON_QUESTION, TOOL_QUESTION = (next(question for question in QUESTIONS if question.kind == kind) for kind in (JSON_OBJECT, TOOL_CALL))


def test_there_are_40_different_questions_and_the_right_answer_to_each_counts():
    assert len({question.prompt for question in QUESTIONS}) == len(QUESTIONS) == 40 and (FEWEST_RIGHT, MOST_LOST) == (30, 2)
    assert [question.kind for question in QUESTIONS if question.kind != TEXT] == [JSON_OBJECT, TOOL_CALL]
    assert all(judged_answer(question, right_answer(question.prompt)) == Outcome(True) for question in QUESTIONS)


def test_no_question_gives_its_answer_away_and_no_answer_fits_half_the_questions():
    texts = [question for question in QUESTIONS if question.kind == TEXT]
    assert not any(names(question.prompt, answer) for question in texts for answer in question.answers)
    for given in texts:
        assert sum(judged_answer(question, {"content": given.answers[0]}).is_right for question in texts) <= 3


@pytest.mark.parametrize("text, answer, is_named", [
    ("The answer is 42.", "42", True), ("**42**", "42", True), ("142", "42", False), ("42.5", "42", False), ("1,042", "42", False),
    ("-42", "42", False), ("PARIS!", "Paris", True), ("Parisian", "Paris", False), ("Weiss", "weiß", True), ("", "42", False)])
def test_an_answer_must_be_named_as_a_word_or_number_of_its_own(text, answer, is_named):
    assert names(text, answer) is is_named


@pytest.mark.parametrize("text, fault", [
    ("", EMPTY), (" \n", EMPTY), ("Paris\ufffd", BROKEN), ("Paris\x00", BROKEN), ("Paris\x1b[0m", BROKEN), ("\ud800", BROKEN), ("\ue000", BROKEN),
    ("!" * 20, LOOPS), ("the " * 9, LOOPS), ("no no no", ""), ("I will say it again and again. " * 4, LOOPS),
    ("I will say it again and again. " * 2, ""), ("| a | b |\n|---------|---------|\n", ""), ("def f():\n                return 1\t# x", ""),
    ("Größe, crème brûlée, 東京, 🙂", ""), ("=" * 60, "")])
def test_empty_broken_and_looping_text_is_told_from_good_text(text, fault):
    assert fault_in(text) == fault


def test_a_letter_cut_in_half_at_the_length_limit_is_not_broken_text():
    assert fault_in("a caf\ufffd", may_be_cut_off=True) == "" and fault_in("\ufffd\ufffd", may_be_cut_off=True) == EMPTY


@pytest.mark.parametrize("content, outcome", [
    ('{"city": "Oslo", "days": 3}', Outcome(True)), ('{"city": "Oslo", "days": "3"}', Outcome(False)),
    ('{"city": "Rome", "days": 3}', Outcome(False)), ('```json\n{"city": "Oslo", "days": 3}\n```', Outcome(False, knownanswers.NO_JSON)),
    ("3", Outcome(False, knownanswers.NO_JSON)), ('{"city": "Oslo", "days": 3', Outcome(False, knownanswers.NO_JSON))])
def test_the_json_must_be_whole_and_right(content, outcome):
    assert judged_answer(JSON_QUESTION, {"content": content}) == outcome


@pytest.mark.parametrize("message, outcome", [
    (called('{"city": "Paris, France"}'), Outcome(True)), (called('{"city": "Rome"}'), Outcome(False)),
    ({"content": "Sunny"}, Outcome(False, knownanswers.NO_CALL)), ({"tool_calls": []}, Outcome(False, knownanswers.NO_CALL)),
    *((message, Outcome(False, knownanswers.BAD_CALL)) for message in (
        called("Paris"), called("{}"), called('{"city": 5}'), called('{"city": "Paris"}', "other"), {"tool_calls": "get_weather"},
        {"tool_calls": [None]}, {"tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]}))])
def test_a_tool_call_must_name_the_tool_and_hold_valid_arguments(message, outcome):
    assert judged_answer(TOOL_QUESTION, message) == outcome


def test_the_page_shows_every_question_its_answers_and_the_numbers():
    page = (DOCS / "configuration.md").read_text()
    part = page[page.index("### The 40 questions"):page.index("## Choosing a card for each model")]
    rows = re.findall(r"^\| (\d+) \| (.+?) \| (.+?) \|$", part, re.MULTILINE)
    answers = {JSON_OBJECT: '`{"city": "Oslo", "days": 3}`', TOOL_CALL: "a call of `get_weather` with the city Paris"}
    assert rows == [(str(number), question.prompt, answers.get(question.kind) or " or ".join(question.answers))
                    for number, question in enumerate(QUESTIONS, 1)]
    assert f"at least {FEWEST_RIGHT} of them right" in part and f"at most {MOST_LOST} of those" in part
