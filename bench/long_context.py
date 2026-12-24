import json
import random
import re
from dataclasses import dataclass
from itertools import product

from throughput import UNAVAILABLE, is_amount

CHARACTERS_PER_TOKEN = 4
SHORTEST_LENGTH = 500
ONE_FACT = "one fact"
TWO_FACTS = "two facts"
NO_FACT = "no fact"
TEXT = "text"
TOOL_CHAT = "chat with tools"
FACT_DEPTHS = (0.05, 0.25, 0.5, 0.75, 0.95)
PAIR_DEPTHS = ((0.15, 0.85), (0.6, 0.35))
ABSENT_QUESTIONS = 2
CHAT_PARTS = 4
CLEAR_FAILURE_PART = 0.75
CLEARLY_FAILED = "too many wrong answers"
UNKNOWN = "UNKNOWN"
INSTRUCTION = ("Answer only from the text in this conversation, without calling a tool. Reply with the number alone. "
               f"If the text does not say, reply {UNKNOWN}.")
TOWNS = tuple(first + last for first, last in product(
    ("Vel", "Quor", "Tam", "Ozen", "Brim", "Yar", "Fenn", "Zil", "Korv", "Ulm"), ("mora", "dask", "wick", "itha", "holt", "essa", "rund", "ovar")))
PEOPLE = tuple(f"{first} {last}" for first, last in product(
    ("Tarin", "Ilsa", "Bodrun", "Mave", "Corvin", "Edda"), ("Oske", "Pellworth", "Druun", "Lathmere", "Quist", "Varrow")))
FILLER_SUBJECTS = ("The old ferry", "A grey cat", "The baker", "A travelling choir", "The north wind", "A patient teacher", "The river",
                   "A tired carpenter", "The market", "A young gardener", "The lamp lighter", "A flock of geese")
FILLER_ACTIONS = ("waited", "turned back", "made a slow round", "stayed out of sight", "left a trail", "came to rest", "kept moving",
                  "drew a small crowd", "went on without a sound", "lost its way", "took the long road", "began again")
FILLER_PLACES = ("beside the mill", "under the bridge", "near the orchard", "along the wall", "behind the chapel", "at the crossroads",
                 "below the hill", "outside the inn", "by the well", "across the meadow")
FILLER_TIMES = ("before dawn", "after the rain", "in early spring", "while the bells rang", "until evening", "on the first cold day",
                "as the fog lifted", "during the harvest", "when nobody looked", "at the end of the week")


@dataclass(frozen=True)
class Question:
    kind: str
    depths: tuple[float, ...]
    text: str
    answer: str


@dataclass(frozen=True)
class Case:
    setting: str
    question: Question
    messages: list[dict]


def crates_question(town: str) -> str:
    return f"How many crates of copper does the harbour at {town} keep?"


def filler_sentence(rng: random.Random) -> str:
    return " ".join(rng.choice(words) for words in (FILLER_SUBJECTS, FILLER_ACTIONS, FILLER_PLACES, FILLER_TIMES)) + "."


def made_up_text(seed: int, length: int, setting: str) -> tuple[list[str], list[Question]]:
    rng = random.Random(f"{seed}:{length}:{setting}")
    towns = iter(rng.sample(TOWNS, len(FACT_DEPTHS) + len(PAIR_DEPTHS) + ABSENT_QUESTIONS))
    people = iter(rng.sample(PEOPLE, len(PAIR_DEPTHS)))
    numbers = iter(rng.sample(range(1000, 10000), len(FACT_DEPTHS) + len(PAIR_DEPTHS)))
    placed, questions = [], []
    for depth in FACT_DEPTHS:
        town, number = next(towns), next(numbers)
        placed.append((depth, f"The harbour at {town} keeps {number} crates of copper."))
        questions.append(Question(ONE_FACT, (depth,), crates_question(town), str(number)))
    for depths in PAIR_DEPTHS:
        town, person, number = next(towns), next(people), next(numbers)
        placed += zip(depths, (f"The night guard of {town} is {person}.", f"{person} carries the key with number {number}."))
        questions.append(Question(TWO_FACTS, depths, f"What number is on the key that the night guard of {town} carries?", str(number)))
    questions += [Question(NO_FACT, (), crates_question(town), UNKNOWN) for town in towns]
    sentences, room = [], length * CHARACTERS_PER_TOKEN - sum(len(fact) + 1 for _, fact in placed)
    while room > 0:
        sentences.append(filler_sentence(rng))
        room -= len(sentences[-1]) + 1
    filler_count = len(sentences)
    for depth, fact in sorted(placed, reverse=True):
        sentences.insert(round(depth * filler_count), fact)
    return sentences, questions


def text_messages(sentences: list[str], question: Question) -> list[dict]:
    return [{"role": "user", "content": f"{INSTRUCTION}\n\n{' '.join(sentences)}\n\n{question.text}"}]


def chat_messages(sentences: list[str], question: Question, system_prompt: str) -> list[dict]:
    messages = [{"role": "system", "content": system_prompt}]
    part_size = -(-len(sentences) // CHAT_PARTS)
    for start in range(0, len(sentences), part_size):
        messages += [{"role": "user", "content": f"Remember this text:\n{' '.join(sentences[start:start + part_size])}"},
                     {"role": "assistant", "content": "Noted."}]
    return [*messages, {"role": "user", "content": f"{INSTRUCTION}\n\n{question.text}"}]


def cases_of(seed: int, length: int, system_prompt: str) -> list[Case]:
    sentences, questions = made_up_text(seed, length, TEXT)
    cases = [Case(TEXT, question, text_messages(sentences, question)) for question in questions]
    sentences, questions = made_up_text(seed, length, TOOL_CHAT)
    own_start = f"Conversation {seed}-{length}. {system_prompt}"
    return cases + [Case(TOOL_CHAT, question, chat_messages(sentences, question, own_start)) for question in questions]


def characters(messages: list[dict], tools: list) -> int:
    return sum(len(message["content"]) for message in messages) + (len(json.dumps(tools)) if tools else 0)


def cut_by_the_server(messages: list[dict], counted_tokens) -> str:
    words = sum(len(message["content"].split()) for message in messages)
    if not is_amount(counted_tokens) or not counted_tokens or counted_tokens >= words:
        return ""
    return f"the server cut the text, it counted {counted_tokens} tokens for {words} words"


def is_right(question: Question, answer: str) -> bool:
    numbers = set(re.findall(r"\d+", re.sub(r"(?<=\d)[.,\s](?=\d{3}\b)", "", answer)))
    says_unknown = UNKNOWN.lower() in answer.lower()
    if question.kind == NO_FACT:
        return says_unknown and not numbers
    return numbers == {question.answer} and not says_unknown


def clearly_failed(right: int, still_to_ask: int, questions: int, least_recall: float) -> bool:
    return right + still_to_ask < CLEAR_FAILURE_PART * least_recall * questions


def problem_with(row: dict, least_recall: float, most_seconds: float) -> str:
    if row["ended"] and row["ended"] != CLEARLY_FAILED:
        return f"not finished ({row['ended']})"
    if row["ended"] or row["right"] / row["questions"] < least_recall:
        return f"{row['right']} of {row['asked']} answers right, at least {least_recall:.0%} wanted"
    if not is_amount(row["first_word_seconds"]):
        return ("the server had read part of a first question before, so its first word says nothing, try another seed, "
                "or load the model again when it reads the tools first")
    if row["first_word_seconds"] > most_seconds:
        return f"first word after {row['first_word_seconds']} s, at most {most_seconds:g} s wanted"
    return ""


def longest_useful_prompt(rows: list[dict], ended: str, least_recall: float, most_seconds: float) -> dict:
    limits = {"least_recall": least_recall, "most_first_word_seconds": most_seconds}
    problems = [(row, problem_with(row, least_recall, most_seconds)) for row in rows]
    failures = [f"length {row['length']}: {problem}" for row, problem in problems if problem]
    useful = [row for row, problem in problems if not problem]
    if not useful:
        return {"tokens": None, "reason": "; ".join(["no length passed", *failures, *([ended] if ended else [])]), **limits}
    best = max(useful, key=lambda row: row["length"])
    reasons = [f"length {best['length']}: {best['right']} of {best['questions']} answers right, first word after {best['first_word_seconds']} s"]
    if best is rows[-1]:
        reasons.append("nothing longer was measured, so more may be useful")
    measured = best["prompt_tokens"] != UNAVAILABLE
    tokens = best["prompt_tokens"] if measured else best["length"]
    reasons.append(f"{tokens} tokens without tools, the tools of the chat come on top")
    if not measured:
        reasons.append("the server counted no tokens, so this is the length asked for")
    return {"tokens": tokens, "reason": "; ".join([*reasons, *failures, *([ended] if ended else [])]), **limits}
