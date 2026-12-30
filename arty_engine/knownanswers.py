import json
import random
import re
import unicodedata
from dataclasses import dataclass
from itertools import product, takewhile

from .guesstest import SCHEMA, WEATHER_TOOL
from .translate import THINK_CLOSE, THINK_OPEN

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
WEATHER = "get_weather"
NUMBER_WORDS = {word: number for number, words in {
    0: "zero null zéro", 2: "two zwei deux", 3: "three drei trois", 4: "four vier quatre", 5: "five fünf cinq", 6: "six sechs",
    7: "seven sieben sept", 8: "eight acht huit", 9: "nine neun neuf", 10: "ten zehn dix", 11: "eleven elf onze",
    12: "twelve zwölf douze"}.items() for word in words.split()}
SPOKEN_NUMBER = re.compile(rf"(?<!\w)(?<!\d[.,])[-\u2212]?\d+(?:[.,]\d+)*|(?<![\w-])(?:{'|'.join(NUMBER_WORDS)})(?![\w-])", re.IGNORECASE)
IN_THOUSANDS = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?")
SPOKEN_WORD = re.compile(r"[^\W_]+")
NEGATIONS = frozenset("not no nicht kein pas non".split())
SMALL_WORDS = frozenset("""a an answer as be correct final in is it its known of s so spelled spelling sure that the to word would yes
antwort das der die ein eine einer es ist ja lautet c est l la le les oui réponse un une""".split())
MARKS = r"(?:[^\S\n]|[*_`()\[\]-])*"
LIST_JOINT = re.compile(rf"{MARKS}(?:(?:[,;/|\n]|\b(?:and|or|und|oder|et|ou)\b){MARKS})+", re.IGNORECASE)
ONLY_MARKS = re.compile(MARKS)
SIDE_BY_SIDE = re.compile(r"[^\w:=>?\u2192\u21d2]*")
TYPESETTING = re.compile(r"\\[A-Za-z]+\s*\{|[{}]")
ARTICLE = re.compile(r"\b(?:a|an|the|das|der|die|ein|eine|einer|l|la|le|les|un|une)\b", re.IGNORECASE)
NAMED_WITH_THEIR_COUNTRY = frozenset("capital hauptstadt capitale".split())
MOST_WORDS_OF_A_GUESS = 2


@dataclass(frozen=True)
class Question:
    prompt: str
    answers: tuple
    kind: str = TEXT
    subject: str = ""

    @property
    def fields(self) -> dict:
        if self.kind == JSON_OBJECT:
            return {"response_format": {"type": "json_schema", "json_schema": {"name": "response", "schema": SCHEMA}}}
        return {"tools": [WEATHER_TOOL]} if self.kind == TOOL_CALL else {}


@dataclass(frozen=True)
class Outcome:
    is_right: bool
    fault: str = ""


def variants(prompt: str, answers: dict) -> tuple[Question, ...]:
    return tuple(Question(prompt.format(*(given if isinstance(given, tuple) else (given,))), tuple(said.split(" or ")),
                          subject=given.casefold() if isinstance(given, str) else "")
                 for given, said in answers.items())


def sums(prompt: str, result, first: tuple, others) -> tuple[Question, ...]:
    return variants(prompt, {given: str(result(*given)) for given in (first, *others) if len({*given, result(*given)}) > len(given)})


DIGITS, TEENS = range(3, 10), range(11, 20)
TOPICS = (
    sums(f"What is {{}} + {{}}? {NUMBER_ONLY}", lambda one, two: one + two, (7, 5), product(DIGITS, DIGITS)),
    sums(f"What is {{}} + {{}}? {NUMBER_ONLY}", lambda one, two: one + two, (48, 36), product(range(21, 60), range(21, 40))),
    sums(f"What is {{}} - {{}}? {NUMBER_ONLY}", lambda one, two: one - two, (90, 27), product(range(60, 100), range(11, 50))),
    sums(f"What is {{}} times {{}}? {NUMBER_ONLY}", lambda one, two: one * two, (6, 7), product(DIGITS, DIGITS)),
    sums(f"What is {{}} times {{}}? {NUMBER_ONLY}", lambda one, two: one * two, (12, 9), product(TEENS, DIGITS)),
    sums(f"What is {{}} divided by {{}}? {NUMBER_ONLY}", lambda one, two: one // two, (56, 8),
         ((one * two, two) for one, two in product(DIGITS, DIGITS))),
    sums(f"What is {{0}} + {{0}} + {{0}}? {NUMBER_ONLY}", lambda one: 3 * one, (15,), product(range(11, 31))),
    sums(f"What is half of {{}}? {NUMBER_ONLY}", lambda one: one // 2, (64,), product(range(22, 100, 2))),
    sums(f"What is 100 - {{}}? {NUMBER_ONLY}", lambda one: 100 - one, (1,), product(range(1, 10))),
    sums(f"What is {{0}} times {{0}}? {NUMBER_ONLY}", lambda one: one * one, (9,), product(range(3, 13))),
    variants(f"What is the capital of {{}}? {WORD_ONLY}",
             {"France": "Paris", "Germany": "Berlin", "Spain": "Madrid", "Poland": "Warsaw", "Greece": "Athens"}),
    variants(f"What is the capital of {{}}? {WORD_ONLY}",
             {"Japan": "Tokyo", "China": "Beijing", "Egypt": "Cairo", "Russia": "Moscow", "Cuba": "Havana"}),
    variants(f"How many days are in {{}}? {NUMBER_ONLY}", {"a week": "7", "two weeks": "14", "April": "30", "January": "31"}),
    variants(f"How many legs does {{}} have? {NUMBER_ONLY}", {"a spider": "8", "an ant": "6", "a dog": "4", "a chicken": "2"}),
    variants(f"Which planet is {{}}? {WORD_ONLY}",
             {"called the Red Planet": "Mars", "closest to the sun": "Mercury", "the largest in our solar system": "Jupiter",
              "known for its large rings": "Saturn"}),
    variants(f"At how many degrees Celsius does water {{}} at sea level? {NUMBER_ONLY}", {"boil": "100", "freeze": "0"}),
    variants(f"Which month comes after {{}}? {WORD_ONLY}",
             {"March": "April", "January": "February", "May": "June", "July": "August", "October": "November"}),
    variants(f"What is the opposite of {{}}? {WORD_ONLY}",
             {"hot": "cold", "day": "night", "up": "down", "left": "right", "old": "young or new", "open": "closed or shut"}),
    variants(f"How many sides does {{}} have? {NUMBER_ONLY}",
             {"a triangle": "3", "a square": "4", "a pentagon": "5", "a hexagon": "6", "an octagon": "8"}),
    variants(f"What is a young {{}} called? {WORD_ONLY}", {"dog": "puppy or pup", "cat": "kitten", "cow": "calf", "sheep": "lamb"}),
    variants(f"Which day comes after {{}}? {WORD_ONLY}",
             {"Monday": "Tuesday", "Tuesday": "Wednesday", "Thursday": "Friday", "Friday": "Saturday", "Saturday": "Sunday"}),
    variants(f"What is {{}} called? {WORD_ONLY}",
             {"frozen water": "ice", "water that falls from clouds in drops": "rain", "the first meal of the day": "breakfast"}),
    variants(f"Which color do you get when you mix {{}} paint? {WORD_ONLY}",
             {"blue and yellow": "green", "red and yellow": "orange", "black and white": "gray or grey", "blue and red": "purple or violet"}),
    variants(f"In which country {{}}? {WORD_ONLY}",
             {"are the pyramids of Giza": "Egypt", "is the Eiffel Tower": "France", "is the Colosseum": "Italy", "is Mount Fuji": "Japan"}),
    variants(f'Spell the word "{{}}" correctly. {WORD_ONLY}', {"recieve": "receive", "beleive": "believe", "acheive": "achieve"}),
    variants(f'Spell the word "{{}}" correctly. {WORD_ONLY}', {"freind": "friend", "peice": "piece", "wierd": "weird"}),
    variants(f'Spell the word "{{}}" correctly. {WORD_ONLY}', {"becuase": "because", "tommorow": "tomorrow", "definately": "definitely"}),
    variants(f'What is the plural of the word "{{}}"? {WORD_ONLY}',
             {"child": "children", "mouse": "mice", "foot": "feet", "tooth": "teeth", "man": "men"}),
    variants(f'Write the word "{{}}" backwards. {WORD_ONLY}', {"cat": "tac", "dog": "god", "pen": "nep", "map": "pam", "sun": "nus"}),
    variants("Which letter comes after {} in the alphabet? Answer with the letter only.", {"B": "C", "D": "E", "J": "K", "M": "N", "P": "Q"}),
    variants(f"Wie heißt die Hauptstadt von {{}}? {GERMAN_WORD_ONLY}",
             {"Deutschland": "Berlin", "Österreich": "Wien", "Italien": "Rom", "Norwegen": "Oslo", "Polen": "Warschau"}),
    variants("Wie viele Tage hat {}? Antworte nur mit der Zahl.", {"eine Woche": "7", "der April": "30", "der Januar": "31"}),
    variants(f'Was ist das Gegenteil von "{{}}"? {GERMAN_WORD_ONLY}',
             {"groß": "klein", "hell": "dunkel", "lang": "kurz", "kalt": "warm or heiß"}),
    variants(f"Welche Farbe hat {{}}? {GERMAN_WORD_ONLY}", {"Schnee": "weiß or weiss", "Gras": "grün", "Blut": "rot", "Kohle": "schwarz"}),
    variants(f"Quelle est la capitale de {{}} ? {FRENCH_WORD_ONLY}",
             {"l'Italie": "Rome", "l'Espagne": "Madrid", "l'Autriche": "Vienne", "la Russie": "Moscou"}),
    variants(f'Quel est le contraire du mot "{{}}" ? {FRENCH_WORD_ONLY}', {"jour": "nuit", "chaud": "froid", "grand": "petit", "noir": "blanc"}),
    sums("Combien font {} + {} ? Réponds avec le nombre seulement.", lambda one, two: one + two, (8, 3), product(DIGITS, DIGITS)),
    variants(f"Quel jour vient après {{}} ? {FRENCH_WORD_ONLY}", {"lundi": "mardi", "mercredi": "jeudi", "vendredi": "samedi"}),
    tuple(Question(f'Someone stays in {city} for {days} days. Answer only with JSON that has the keys "city" and "days".', (city, days), JSON_OBJECT)
          for city, days in product(("Oslo", "Rome", "Madrid", "Berlin", "Tokyo"), DIGITS)),
    tuple(Question(f"What is the weather in {city} right now? Use the tool.", (city,), TOOL_CALL)
          for city in ("Paris", "Rome", "Madrid", "Berlin", "Tokyo")),
)


def drawn_questions(draw=random) -> tuple[Question, ...]:
    drawn = [draw.choice(topic) for topic in TOPICS]
    draw.shuffle(drawn)
    return tuple(drawn)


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


def is_short(line: str) -> bool:
    return len(line.split()) <= MOST_WORDS_OF_A_GUESS


def final_answer_in(text: str) -> str:
    said = text.rpartition(THINK_CLOSE)[2]
    lines = [line for line in said.splitlines() if line.strip()]
    if THINK_OPEN in said or not lines:
        return ""
    return "\n".join([*takewhile(is_short, reversed(lines))][::-1] or lines[-1:])


def value_of(number: str) -> float | None:
    if number.casefold() in NUMBER_WORDS:
        return NUMBER_WORDS[number.casefold()]
    plain = number.replace("\u2212", "-")
    plain = plain.replace(",", "") if IN_THOUSANDS.fullmatch(plain) else plain.replace(",", ".")
    try:
        return float(plain)
    except ValueError:
        return None


def words_in(text: str) -> list[str]:
    return [word.casefold() for word in SPOKEN_WORD.findall(text)]


def says_number(said: str, question: Question) -> bool:
    found = [(number, value_of(number[0])) for number in SPOKEN_NUMBER.finditer(said)]
    right = float(question.answers[0])
    if not found or found[-1][1] != right or not NEGATIONS.isdisjoint(words_in(said)):
        return False
    given = {value_of(number) for number in SPOKEN_NUMBER.findall(question.prompt)}
    others = [index for index, (_, value) in enumerate(found) if value != right]
    if not others:
        return True
    joint = said[found[others[-1]][0].end():found[others[-1] + 1][0].start()]
    is_a_list = LIST_JOINT.fullmatch(joint) or ONLY_MARKS.fullmatch(joint)
    return not is_a_list and all(found[index][1] in given for index in others)


def are_two_answers(said: str, neighbours: list, question: Question, may_be_any_word: bool = True) -> bool:
    if len(neighbours) < 2:
        return False
    (one, first), (other, second) = neighbours
    joint = ARTICLE.sub("", said[one.end():other.start()])
    if question.subject in (first, second) and SIDE_BY_SIDE.fullmatch(joint):
        return True
    return may_be_any_word and LIST_JOINT.fullmatch(joint) is not None


def says_word(said: str, question: Question) -> bool:
    right = {answer.casefold() for answer in question.answers}
    found = [(word, word[0].casefold()) for word in SPOKEN_WORD.finditer(said)]
    if not {word for _, word in found} <= right | SMALL_WORDS | set(words_in(question.prompt)):
        return False
    telling = [(place, word) for place, word in found if word in right or word not in SMALL_WORDS]
    first = next((index for index, (_, word) in enumerate(telling) if word in right), None)
    if first is None:
        return False
    before, after = telling[max(first - 1, 0):first + 1], telling[first:first + 2]
    names_its_country = not NAMED_WITH_THEIR_COUNTRY.isdisjoint(words_in(question.prompt))
    return not are_two_answers(said, before, question) and (names_its_country or not are_two_answers(said, after, question, False))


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


def names_city(said: str, city: str) -> bool:
    return said.partition(",")[0].strip().casefold() == city.casefold()


def judged_calls(calls, question: Question) -> Outcome:
    if not calls:
        return Outcome(False, NO_CALL)
    cities = [called_city(call) for call in calls] if isinstance(calls, list) else [None]
    return Outcome(False, BAD_CALL) if None in cities else Outcome(all(names_city(city, question.answers[0]) for city in cities))


def judged_answer(question: Question, message: dict) -> Outcome:
    text = message.get("content") or ""
    if not isinstance(text, str):
        return Outcome(False, NO_ANSWER)
    if question.kind == TOOL_CALL:
        fault = fault_in(text) if text.strip() else ""
        return Outcome(False, fault) if fault else judged_calls(message.get("tool_calls"), question)
    if fault := fault_in(text):
        return Outcome(False, fault)
    if question.kind == JSON_OBJECT:
        found = object_in(text)
        return Outcome(False, NO_JSON) if found is None else Outcome(found == dict(zip(SCHEMA["required"], question.answers)))
    says_it = says_number if question.answers[0].isdigit() else says_word
    return Outcome(says_it(TYPESETTING.sub(" ", final_answer_in(text)), question))


def count_right(outcomes: list[Outcome]) -> int:
    return sum(outcome.is_right for outcome in outcomes)


def lost_answers(questions: tuple, normal: list[Outcome], extra: list[Outcome]) -> list[str]:
    return [question.prompt for question, before, after in zip(questions, normal, extra) if before.is_right and not after.is_right]


def first_fault(questions: tuple, extra: list[Outcome], may_lack_tools: bool) -> str:
    for question, outcome in zip(questions, extra):
        is_left_out = may_lack_tools and question.kind == TOOL_CALL and outcome.fault in LEFT_OUT_WHERE_TOOLS_ARE_UNKNOWN
        if outcome.fault and not is_left_out:
            return f"it gave {outcome.fault} to: {question.prompt}"
    return ""


def lacks_tools(questions: tuple, normal: list[Outcome]) -> bool:
    return any(question.kind == TOOL_CALL and outcome.fault in LEFT_OUT_WHERE_TOOLS_ARE_UNKNOWN
               for question, outcome in zip(questions, normal))
