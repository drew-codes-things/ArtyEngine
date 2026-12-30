import json
import re
import unicodedata
from dataclasses import dataclass

from .guesstest import SCHEMA, WEATHER_TOOL

TEXT, JSON_OBJECT, TOOL_CALL = "text", "json", "tool call"
FEWEST_RIGHT = 30
MOST_LOST = 2
NO_ANSWER, EMPTY, BROKEN, LOOPS = "no answer", "an empty answer", "broken characters", "text that repeats itself"
NO_JSON, NO_CALL, BAD_CALL = "no valid JSON", "no tool call", "a tool call that is not valid"
LEFT_OUT_WHERE_TOOLS_ARE_UNKNOWN = (NO_ANSWER, NO_CALL)
UNKNOWN_CHARACTER = "\ufffd"
UNREADABLE_KINDS = ("Cc", "Co", "Cs")
PLAIN_CONTROLS = "\n\r\t"
LONGEST_TEXT_SEARCHED = 4000
SHORT_LOOP, LONG_LOOP = re.compile(r"(\S.{0,18}?)\1{7,}"), re.compile(r"(\S.{19,199}?)\1{3,}")
DRAWN_LINES = frozenset(" -_=*#|.:~+`")
NUMBER_ONLY = "Answer with the number only."
WORD_ONLY = "Answer with one word only."
GERMAN_WORD_ONLY = "Antworte nur mit einem Wort."
FRENCH_WORD_ONLY = "Réponds avec un seul mot."
CITY, DAYS = "Oslo", 3
WEATHER, WEATHER_CITY = "get_weather", "Paris"


@dataclass(frozen=True)
class Question:
    prompt: str
    answers: tuple = ()
    kind: str = TEXT

    @property
    def fields(self) -> dict:
        if self.kind == JSON_OBJECT:
            return {"response_format": {"type": "json_schema", "json_schema": {"name": "response", "schema": SCHEMA}}}
        return {"tools": [WEATHER_TOOL]} if self.kind == TOOL_CALL else {}


@dataclass(frozen=True)
class Outcome:
    is_right: bool
    fault: str = ""


QUESTIONS = (
    Question(f"What is 7 + 5? {NUMBER_ONLY}", ("12", "twelve")),
    Question(f"What is 48 + 36? {NUMBER_ONLY}", ("84",)),
    Question(f"What is 90 - 27? {NUMBER_ONLY}", ("63",)),
    Question(f"What is 6 times 7? {NUMBER_ONLY}", ("42",)),
    Question(f"What is 12 times 9? {NUMBER_ONLY}", ("108",)),
    Question(f"What is 56 divided by 8? {NUMBER_ONLY}", ("7", "seven")),
    Question(f"What is 15 + 15 + 15? {NUMBER_ONLY}", ("45",)),
    Question(f"What is half of 64? {NUMBER_ONLY}", ("32",)),
    Question(f"What is 100 - 1? {NUMBER_ONLY}", ("99",)),
    Question(f"What is 9 times 9? {NUMBER_ONLY}", ("81",)),
    Question(f"What is the capital of France? {WORD_ONLY}", ("Paris",)),
    Question(f"What is the capital of Japan? {WORD_ONLY}", ("Tokyo",)),
    Question(f"How many days are in a week? {NUMBER_ONLY}", ("7", "seven")),
    Question(f"How many legs does a spider have? {NUMBER_ONLY}", ("8", "eight")),
    Question(f"Which planet is called the Red Planet? {WORD_ONLY}", ("Mars",)),
    Question(f"At how many degrees Celsius does water boil at sea level? {NUMBER_ONLY}", ("100",)),
    Question(f"Which month comes after March? {WORD_ONLY}", ("April",)),
    Question(f"What is the opposite of hot? {WORD_ONLY}", ("cold",)),
    Question(f"How many sides does a triangle have? {NUMBER_ONLY}", ("3", "three")),
    Question(f"What is a young dog called? {WORD_ONLY}", ("puppy", "pup")),
    Question(f"Which day comes after Monday? {WORD_ONLY}", ("Tuesday",)),
    Question(f"What is frozen water called? {WORD_ONLY}", ("ice",)),
    Question(f"Which color do you get when you mix blue and yellow paint? {WORD_ONLY}", ("green",)),
    Question(f"In which country are the pyramids of Giza? {WORD_ONLY}", ("Egypt",)),
    Question(f'Spell the word "recieve" correctly. {WORD_ONLY}', ("receive",)),
    Question(f'Spell the word "freind" correctly. {WORD_ONLY}', ("friend",)),
    Question(f'Spell the word "becuase" correctly. {WORD_ONLY}', ("because",)),
    Question(f'What is the plural of the word "child"? {WORD_ONLY}', ("children",)),
    Question(f'Write the word "cat" backwards. {WORD_ONLY}', ("tac",)),
    Question("Which letter comes after B in the alphabet? Answer with the letter only.", ("C",)),
    Question(f"Wie heißt die Hauptstadt von Deutschland? {GERMAN_WORD_ONLY}", ("Berlin",)),
    Question("Wie viele Tage hat eine Woche? Antworte nur mit der Zahl.", ("7", "sieben")),
    Question(f'Was ist das Gegenteil von "groß"? {GERMAN_WORD_ONLY}', ("klein",)),
    Question(f"Welche Farbe hat Schnee? {GERMAN_WORD_ONLY}", ("weiß", "weiss")),
    Question(f"Quelle est la capitale de l'Italie ? {FRENCH_WORD_ONLY}", ("Rome",)),
    Question(f'Quel est le contraire du mot "jour" ? {FRENCH_WORD_ONLY}', ("nuit",)),
    Question("Combien font 8 + 3 ? Réponds avec le nombre seulement.", ("11", "onze")),
    Question(f"Quel jour vient après lundi ? {FRENCH_WORD_ONLY}", ("mardi",)),
    Question(f'Someone stays in {CITY} for {DAYS} days. Answer only with JSON that has the keys "city" and "days".', kind=JSON_OBJECT),
    Question(f"What is the weather in {WEATHER_CITY} right now? Use the tool.", kind=TOOL_CALL),
)


def loops(text: str) -> bool:
    searched = " ".join([*text.split(), ""])[-LONGEST_TEXT_SEARCHED:]
    repeated = (found[1] for pattern in (SHORT_LOOP, LONG_LOOP) for found in pattern.finditer(searched))
    return any(not DRAWN_LINES.issuperset(piece) for piece in repeated)


def is_unreadable(character: str) -> bool:
    return character == UNKNOWN_CHARACTER or (character not in PLAIN_CONTROLS and unicodedata.category(character) in UNREADABLE_KINDS)


def fault_in(text: str, may_be_cut_off: bool = False) -> str:
    text = text.rstrip(UNKNOWN_CHARACTER) if may_be_cut_off else text
    if not text.strip():
        return EMPTY
    if any(is_unreadable(character) for character in text):
        return BROKEN
    return LOOPS if loops(text) else ""


def names(text: str, answer: str) -> bool:
    return re.search(rf"(?<![\w-])(?<!\d[.,]){re.escape(answer.casefold())}(?!\w)(?![.,]\d)", text.casefold()) is not None


def object_in(text: str) -> dict | None:
    try:
        found = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return found if isinstance(found, dict) else None


def called_city(call) -> str | None:
    called = call.get("function") if isinstance(call, dict) else None
    if not isinstance(called, dict) or called.get("name") != WEATHER or not isinstance(called.get("arguments"), str):
        return None
    city = (object_in(called["arguments"]) or {}).get("city")
    return city if isinstance(city, str) else None


def judged_calls(calls) -> Outcome:
    if not calls:
        return Outcome(False, NO_CALL)
    cities = [called_city(call) for call in calls] if isinstance(calls, list) else [None]
    return Outcome(False, BAD_CALL) if None in cities else Outcome(all(names(city, WEATHER_CITY) for city in cities))


def judged_answer(question: Question, message: dict) -> Outcome:
    text = message.get("content") or ""
    if not isinstance(text, str):
        return Outcome(False, NO_ANSWER)
    if question.kind == TOOL_CALL:
        fault = fault_in(text) if text.strip() else ""
        return Outcome(False, fault) if fault else judged_calls(message.get("tool_calls"))
    if fault := fault_in(text):
        return Outcome(False, fault)
    if question.kind == JSON_OBJECT:
        found = object_in(text)
        return Outcome(False, NO_JSON) if found is None else Outcome(found == {"city": CITY, "days": DAYS})
    return Outcome(any(names(text, answer) for answer in question.answers))


def count_right(outcomes: list[Outcome]) -> int:
    return sum(outcome.is_right for outcome in outcomes)


def lost_answers(normal: list[Outcome], extra: list[Outcome]) -> list[str]:
    return [question.prompt for question, before, after in zip(QUESTIONS, normal, extra) if before.is_right and not after.is_right]


def first_fault(extra: list[Outcome], may_lack_tools: bool) -> str:
    for question, outcome in zip(QUESTIONS, extra):
        is_left_out = may_lack_tools and question.kind == TOOL_CALL and outcome.fault in LEFT_OUT_WHERE_TOOLS_ARE_UNKNOWN
        if outcome.fault and not is_left_out:
            return f"it gave {outcome.fault} to: {question.prompt}"
    return ""


def lacks_tools(normal: list[Outcome]) -> bool:
    return any(question.kind == TOOL_CALL and outcome.fault in LEFT_OUT_WHERE_TOOLS_ARE_UNKNOWN
               for question, outcome in zip(QUESTIONS, normal))
