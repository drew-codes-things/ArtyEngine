import re
from pathlib import Path
from random import Random

import pytest

from arty_engine import knownanswers
from arty_engine.knownanswers import (BROKEN, EMPTY, FEWEST_RIGHT, JSON_OBJECT, LOOPS, MOST_LOST, TEXT, TOOL_CALL, TOPICS, Outcome, Question,
                                      drawn_questions, fault_in, judged_answer)
from test_runtime_test import called, right_answer

DOCS = Path(__file__).resolve().parents[1] / "docs"
FIRST_WORDING = [variants[0] for variants in TOPICS]
EVERY_QUESTION = [question for variants in TOPICS for question in variants]
JSON_QUESTION, TOOL_QUESTION = (next(question for question in FIRST_WORDING if question.kind == kind) for kind in (JSON_OBJECT, TOOL_CALL))
DRAWS = 20


def asked(words: str) -> Question:
    return next(question for question in EVERY_QUESTION if question.prompt.startswith(words))


def is_right(question: Question, said: str) -> bool:
    return judged_answer(question, {"content": said}).is_right


def test_there_are_40_different_questions_and_the_right_answer_to_each_counts():
    assert len(TOPICS) == 40 and len({question.prompt for question in EVERY_QUESTION}) == len(EVERY_QUESTION)
    assert (FEWEST_RIGHT, MOST_LOST) == (30, 2)
    assert [question.kind for question in FIRST_WORDING if question.kind != TEXT] == [JSON_OBJECT, TOOL_CALL]
    assert all(judged_answer(question, right_answer(question)) == Outcome(True) for question in EVERY_QUESTION)
    assert all(is_right(question, answer) for question in EVERY_QUESTION if question.kind == TEXT for answer in question.answers)


def test_no_question_gives_its_answer_away_and_no_answer_fits_half_the_questions():
    texts = [question for question in EVERY_QUESTION if question.kind == TEXT]
    assert not any(re.search(rf"(?<!\w){re.escape(answer)}(?!\w)", question.prompt, re.IGNORECASE) for question in texts for answer in question.answers)
    for given in FIRST_WORDING[:-2]:
        assert sum(is_right(question, given.answers[0]) for question in FIRST_WORDING if question.kind == TEXT) <= 3


def test_every_run_asks_one_question_of_each_topic_in_an_order_and_with_numbers_of_its_own():
    first, second = drawn_questions(Random(1)), drawn_questions(Random(2))
    for drawn in (first, second):
        assert sorted(next(index for index, variants in enumerate(TOPICS) if question in variants) for question in drawn) == list(range(40))
    assert drawn_questions(Random(1)) == first and len(set(first) & set(second)) < 15
    assert [question.kind for question in first] != [question.kind for question in second]
    assert len({drawn_questions() for _ in range(5)}) == 5


def right_in(questions, text: str) -> int:
    return sum(is_right(question, text) for question in questions if question.kind == TEXT)


@pytest.mark.parametrize("between", [" ", ", ", "\n", " or ", "; ", "\n\nor rather: "])
def test_no_text_that_names_every_answer_passes(between):
    first_run = [question.answers[0] for question in FIRST_WORDING if question.kind == TEXT]
    everything = dict.fromkeys(answer for question in EVERY_QUESTION if question.kind == TEXT for answer in question.answers)
    assert right_in(drawn_questions(Random(0)), between.join(everything)) <= 3
    for seed in range(DRAWS):
        questions = drawn_questions(Random(seed))
        assert right_in(questions, between.join(first_run)) <= 3 and right_in(questions, between.join(reversed(first_run))) <= 3


def test_no_single_answer_is_right_for_many_questions():
    for seed in range(DRAWS):
        questions = drawn_questions(Random(seed))
        assert max(right_in(questions, question.answers[0]) for question in questions if question.kind == TEXT) <= 5


@pytest.mark.time_limit(10)
@pytest.mark.parametrize("filling", ["\n", " ", ", ", " or ", "* ", "-", "9", "9 ", "9,", "<think>"])
def test_a_very_long_answer_is_judged_in_a_moment(filling):
    for question in (asked("What is 7 + 5"), asked("Which letter comes after B")):
        assert not is_right(question, f"5 B{filling * 20_000}x")


def test_answers_learned_in_an_order_fail_in_the_next_run():
    learned = [right_answer(question) for question in drawn_questions(Random(1))]
    for seed in range(2, DRAWS):
        assert sum(judged_answer(question, message).is_right for question, message in zip(drawn_questions(Random(seed)), learned)) <= 8


@pytest.mark.parametrize("question, text, counts", [
    ("What is 7 + 5", "12", True), ("What is 7 + 5", "The answer is 12.", True), ("What is 7 + 5", "**12**", True), ("What is 7 + 5", "12.0", True),
    ("What is 7 + 5", "12,0", True), ("What is 7 + 5", "Twelve.", True), ("What is 7 + 5", "7 + 5 = 12", True), ("What is 7 + 5", "7 and 5 make 12.", True),
    ("What is 7 + 5", "twelve (12)", True), ("What is 7 + 5", "<think>13? No, 12.</think>\n12", True),
    ("What is 7 + 5", "I add 3 to 7 and get 10, then the last 2.\n\n12", True),
    ("What is 7 + 5", "13, not 12", False), ("What is 7 + 5", "12, not 13", False), ("What is 7 + 5", "not 12", False), ("What is 7 + 5", "12 or 13", False),
    ("What is 7 + 5", "11, 12", False), ("What is 7 + 5", "11\n12", False), ("What is 7 + 5", "I guess one of these:\n11\n12", False),
    ("What is 7 + 5", "5, 7, 12", False), ("What is 7 + 5", "5 7 12", False), ("What is 7 + 5", "5 or 12", False), ("What is 7 + 5", "eleven, twelve", False),
    ("What is 7 + 5", "7 + 5 = 13", False), ("What is 7 + 5", "<think>12", False), ("What is 7 + 5", "<think>12</think>", False),
    ("What is 7 + 5", "142", False), ("What is 7 + 5", "12.5", False), ("What is 7 + 5", "1,012", False), ("What is 7 + 5", "-12", False),
    ("What is 7 + 5", "\u221212", False), ("What is 7 + 5", "1.2.3", False), ("What is 7 + 5", "x12", False), ("What is 7 + 5", "11,12", False),
    ("What is 7 + 5", "I do not know", False), ("What is 7 + 5", "", False), ("What is 90 - 27", "90-27=63", True),
    ("What is 56 divided by 8", "56 / 8 = 7", True), ("What is 56 divided by 8", "56 / 7 = 8", False), ("What is 56 divided by 8", "seven", True),
    ("At how many degrees", "100C", True), ("At how many degrees", "100 \u00b0C", True), ("At how many degrees", "100\u00b0", True),
    ("At how many degrees", "100 degrees Celsius", True), ("How many days are in a week", "A week has seven (7) days.", True),
    ("What is the capital of France", "PARIS!", True), ("What is the capital of France", "The capital of France is **Paris**.", True),
    ("What is the capital of France", "Paris is the capital of France.", True), ("What is the capital of France", "Paris, France", True),
    ("What is the capital of France", "\\boxed{\\text{Paris}}", True), ("What is the capital of France", "\\boxed{\\text{Rome}}", False),
    ("What is the opposite of hot", "\\boxed{cold}", True), ("What is the opposite of hot", "The opposite of hot is \\boxed{\\text{cold}}.", True),
    ("What is the opposite of hot", "hot, cold", False), ("What is the opposite of hot", "\\boxed{hot}, \\boxed{cold}", False),
    ("What is the opposite of hot", "\\boxed{hot} or \\boxed{\\text{cold}}", False), ("What is the opposite of hot", "\\boxed{hot}\n\\boxed{cold}", False),
    ("What is the opposite of hot", "\\boxed{hot, cold}", False), ("What is the opposite of hot", "hot, the cold", False),
    ("What is the opposite of hot", "\\boxed{hot} \\boxed{cold}", False), ("What is the opposite of hot", "hot cold", False),
    ("What is the opposite of hot", "cold, hot", False), ("What is the opposite of hot", "\\boxed{cold}, \\boxed{hot}", False),
    ("What is the opposite of hot", "Cold, the opposite of hot.", True),
    ("What is the opposite of hot", "Hot is the opposite of cold.", True), ("What is the opposite of hot", "Cold is the opposite of hot.", True),
    ("What is 7 + 5", "\\boxed{12}", True), ("What is 7 + 5", "7 + 5 = \\boxed{12}", True),
    ("What is 7 + 5", "\\boxed{7}, \\boxed{12}", False), ("What is 7 + 5", "\\boxed{5} \\boxed{12}", False),
    ("What is the capital of France", "Parisian", False), ("What is the capital of France", "Not Paris", False),
    ("What is the capital of France", "Rome, Paris", False), ("What is the capital of France", "Paris or Rome", False),
    ("What is the capital of France", "Rome Paris", False), ("What is the capital of France", "Rome\nParis", False),
    ("What is the capital of France", "Let me think about the cities there.\nParis", True), ("What is the capital of France", "France", False),
    ("Which planet is called", "The planet Mars", True), ("Which planet is called", "Mars is known as the Red Planet.", True),
    ("Which letter comes after B", "C", True), ("Which letter comes after B", "c.", True), ("Which letter comes after B", "A, B, C", False),
    ("Which letter comes after B", "The letter C", True), ("What is a young dog", "A puppy", True), ("What is a young dog", "pup or puppy", False),
    ("Welche Farbe hat Schnee", "Weiss", True), ("Welche Farbe hat Schnee", "Schnee ist wei\u00df.", True), ("Welche Farbe hat Schnee", "nicht wei\u00df", False),
    ("Combien font 8 + 3", "onze", True), ("Quel jour vient", "C\u2019est mardi.", True)])
def test_only_the_final_answer_counts(question, text, counts):
    assert is_right(asked(question), text) is counts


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
    (called('{"city": "Rome, Paris"}'), Outcome(False)), (called('{"city": "Rome Paris"}'), Outcome(False)),
    ({"content": "Sunny"}, Outcome(False, knownanswers.NO_CALL)), ({"tool_calls": []}, Outcome(False, knownanswers.NO_CALL)),
    *((message, Outcome(False, knownanswers.BAD_CALL)) for message in (
        called("Paris"), called("{}"), called('{"city": 5}'), called('{"city": "Paris"}', "other"), {"tool_calls": "get_weather"},
        {"tool_calls": [None]}, {"tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]}))])
def test_a_tool_call_must_name_the_tool_and_hold_valid_arguments(message, outcome):
    assert judged_answer(TOOL_QUESTION, message) == outcome


def test_the_page_shows_every_question_its_answers_and_the_numbers():
    page = (DOCS / "configuration.md").read_text()
    part = page[page.index("### The 40 questions"):page.index("## Choosing a card for each model")]
    rows = re.findall(r"^\| (\d+) \| (.+?) \| (.+?) \| (\d+) \|$", part, re.MULTILINE)
    answers = {JSON_OBJECT: '`{"city": "Oslo", "days": 3}`', TOOL_CALL: "a call of `get_weather` with the city Paris"}
    assert rows == [(str(number), variants[0].prompt, answers.get(variants[0].kind) or " or ".join(variants[0].answers), str(len(variants)))
                    for number, variants in enumerate(TOPICS, 1)]
    assert f"at least {FEWEST_RIGHT} of them right" in part and f"at most {MOST_LOST} of those" in part
