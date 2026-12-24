import os
import subprocess
import sys
from pathlib import Path

import pytest

from bench import bench

long_context = sys.modules["long_context"]
BENCH = Path(bench.__file__).resolve().parent


def row(length, right=18, first_word=1.0, ended="", tokens=None):
    return {"length": length, "questions": 18, "asked": 18, "right": right, "first_word_seconds": first_word, "ended": ended,
            "prompt_tokens": tokens or length}


def named(rows, ended="", recall=0.9, first_word=30):
    return long_context.longest_useful_prompt(rows, ended, recall, first_word)


def test_the_same_seed_gives_the_same_text_in_another_process():
    script = ("import sys; sys.path.insert(0, sys.argv[1]); import long_context; "
              "print(long_context.cases_of(5, 1000, 'You are Arty.'), end='')")
    printed = [subprocess.run([sys.executable, "-c", script, str(BENCH)], capture_output=True, text=True,
                              check=True, env={**os.environ, "PYTHONHASHSEED": hash_seed}).stdout for hash_seed in ("1", "2")]
    assert printed[0] == printed[1] == str(long_context.cases_of(5, 1000, "You are Arty."))
    assert long_context.cases_of(6, 1000, "You are Arty.") != long_context.cases_of(5, 1000, "You are Arty.")


@pytest.mark.parametrize("length", [long_context.SHORTEST_LENGTH, 2000, 16000])
def test_the_text_has_the_asked_size_and_the_facts_lie_at_their_depths(length):
    sentences, questions = long_context.made_up_text(1, length, long_context.TEXT)
    text = " ".join(sentences)
    assert length * 4 <= len(text) <= length * 4 + 200
    for question in questions:
        if question.kind == long_context.NO_FACT:
            assert question.text.split(" at ")[1].split()[0] not in text
            continue
        place = next(index for index, sentence in enumerate(sentences) if question.answer in sentence)
        assert text.count(question.answer) == 1
        assert place / len(sentences) == pytest.approx(question.depths[-1], abs=0.1)


def test_the_two_facts_of_a_pair_lie_far_apart_and_in_both_orders():
    sentences, questions = long_context.made_up_text(1, 16000, long_context.TEXT)
    places = []
    for question in (question for question in questions if question.kind == long_context.TWO_FACTS):
        key = next(index for index, sentence in enumerate(sentences) if question.answer in sentence)
        person = sentences[key].split(" carries ")[0]
        guard = next(index for index, sentence in enumerate(sentences) if sentence.endswith(f" is {person}."))
        places.append((guard / len(sentences), key / len(sentences)))
    assert places == [pytest.approx((0.15, 0.85), abs=0.02), pytest.approx((0.6, 0.35), abs=0.02)]


def test_the_chat_hides_other_facts_than_the_text():
    cases = long_context.cases_of(1, 1000, "You are Arty.")
    asked = {setting: {case.question.text for case in cases if case.setting == setting} for setting in (long_context.TEXT, long_context.TOOL_CHAT)}
    assert asked[long_context.TEXT] != asked[long_context.TOOL_CHAT]


@pytest.mark.parametrize("kind, expected, answer, right", [
    ("one fact", "4827", "4827", True),
    ("one fact", "4827", "It keeps 4,827 crates.", True),
    ("one fact", "4827", "It keeps 4.827 crates.", True),
    ("one fact", "4827", "4827 or 5931", False),
    ("one fact", "4827", "4827 or 593", False),
    ("one fact", "4827", "4.827 or 5", False),
    ("one fact", "4827", "14827", False),
    ("one fact", "4827", "UNKNOWN", False),
    ("one fact", "4827", "", False),
    ("two facts", "4827", "Tarin Oske carries key 4827.", True),
    ("no fact", "UNKNOWN", "Unknown.", True),
    ("no fact", "UNKNOWN", "4827", False),
    ("no fact", "UNKNOWN", "UNKNOWN, or 4827", False),
    ("no fact", "UNKNOWN", "UNKNOWN 12", False),
    ("no fact", "UNKNOWN", "", False),
])
def test_an_answer_is_right_only_when_it_names_the_fact_and_no_other(kind, expected, answer, right):
    assert long_context.is_right(long_context.Question(kind, (), "", expected), answer) is right


def test_the_rule_follows_both_limits():
    rows = [row(1000), row(2000, right=17, first_word=5.0, tokens=1900), row(4000, right=15, first_word=9.0)]
    assert named(rows)["tokens"] == 1900
    assert named(rows, recall=0.8)["tokens"] == 4000
    assert named(rows, recall=1.0)["tokens"] == 1000
    assert named(rows, recall=0.8, first_word=9.0)["tokens"] == 4000
    assert named(rows, recall=0.8, first_word=8.9)["tokens"] == 1900
    assert named(rows)["least_recall"] == 0.9 and named(rows)["most_first_word_seconds"] == 30


def test_a_length_that_was_not_finished_is_never_named():
    assert named([row(1000), row(2000, ended="the set time ran out")])["tokens"] == 1000
    assert named([])["tokens"] is None


@pytest.mark.parametrize("counted, is_cut", [(0, False), (None, False), (2, True), (3, False)])
def test_only_a_real_count_below_the_words_says_that_the_server_cut_the_text(counted, is_cut):
    assert bool(long_context.cut_by_the_server([{"content": "three plain words"}], counted)) is is_cut
