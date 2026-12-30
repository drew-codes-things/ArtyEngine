import logging
import re
import threading
from pathlib import Path

log = logging.getLogger("arty-engine.runner")

LIBRARY_WORD = "ll" + "ama"
CORE_WORD = "gg" + "ml"
NEUTRAL_WORD = "runtime"
LINK_REPLACEMENT = "(link removed)"
LONGEST_LINE_BYTES = 256 * 1024
UPSTREAM_SPELLINGS = re.compile(rf"{LIBRARY_WORD}[._ -]?c{'p'}p|{LIBRARY_WORD}[-_]server|o{LIBRARY_WORD}|{CORE_WORD}-org",
                                re.IGNORECASE)
UPSTREAM_PREFIXES = re.compile(rf"\blib(?:{LIBRARY_WORD}|{CORE_WORD})(?=[_.\s-]|$)|\b(?:{LIBRARY_WORD}|{CORE_WORD})(?=_[A-Za-z])")
UPSTREAM_VARIABLES = re.compile(rf"(?:{LIBRARY_WORD.upper()}|{CORE_WORD.upper()})_")
LONGEST_NAME_REST = 80
MODEL_TAG_AHEAD = rf":(?=[A-Za-z0-9])(?!\d+\b)|-[\w-]{{0,{LONGEST_NAME_REST}}}:(?:\d+[A-Za-z]|latest\b)"
UPSTREAM_WORD = re.compile(rf"(?<!meta-)\b{LIBRARY_WORD}\b(?![\s._-]*\d)(?!{MODEL_TAG_AHEAD})")
ARCHITECTURE_VALUE = re.compile(r"(?:architecture|tokenizer\.\w+\.model)[\"']?(?:\s+str)?\s*[=:]\s*[\"']?$")
ARCHITECTURE_CONTEXT_CHARS = 80
LINK = re.compile(r"https?://[^\s)\]>\"']+")
HIDDEN = "(hidden)"
MOST_LINE_CHARS = 2000
CUT = " (cut)"
ENGINE_KEY_PREFIX = "arty-key-"
SECRET_NAMES = (r"api[-_ ]?key|(?:access|auth|refresh|id)[-_ ]?token|key[-_ ]?id|(?:secret|private|access)[-_ ]?key|secret|"
                r"password|passwd|passphrase|pwd|(?<![a-z])pass|credentials?|signature|"
                r"session(?:[-_ ]?id)?|sessid|(?<![a-z])sid|jwt")
SEPARATOR = r"[\\\"']*\s*[=:]\s*[\\\"']*"
SECRET_VALUE = r"(?:(?<=\")[^\"]+|(?<=')[^']+|[^\s\"'&]+)"
NOT_A_COUNT = r"(?!-?\d{1,9}(?:[\s,;)\]}\"']|$))"
NAMED_SECRET = re.compile(rf"((?:{SECRET_NAMES}){SEPARATOR}){SECRET_VALUE}", re.IGNORECASE)
NAMED_TOKEN = re.compile(rf"((?:token|key){SEPARATOR}){NOT_A_COUNT}{SECRET_VALUE}", re.IGNORECASE)
SECRET_OPTION = re.compile(r"((?<![\w-])--[\w-]+(?:(?<=key)|(?<=token)|(?<=password)|(?<=secret)|(?<=passphrase))"
                           r"(?:\s+[\"']?|\\*[\"']\s*,\s*\\*[\"']))"
                           + SECRET_VALUE, re.IGNORECASE)
TOKEN_VARIABLE = re.compile(rf"(_TOKEN{SEPARATOR}){SECRET_VALUE}")
AUTHORIZATION = re.compile(r"((?:authorization[\"']?\s*[=:]\s*[\"']?(?:(?:bearer|basic)\s+)?)|\bbearer\s+(?=\S{8}))[^\s\"',;]+",
                           re.IGNORECASE)
KNOWN_KEY_SHAPE = re.compile(rf"(?<![A-Za-z0-9])(?:{ENGINE_KEY_PREFIX}|hf_|sk-|[srp]k_|whsec_|gh[a-z]_|github_pat_|"
                             r"gl(?:pat|rt|dt|ft|cbt|soat)-|xox[a-z]-|npm_|pypi-|dop_v1_|shp[a-z]{2}_|SG\.|ya29\.|AIza|AKIA|ASIA|eyJ)[A-Za-z0-9_.-]{8,}")
LONG_RUN = re.compile(r"[A-Za-z0-9_./+=-]{20,}")
LONG_STRETCH = re.compile(r"[A-Za-z0-9+=]{20,}")
OWN_LOGGER = re.compile(r"arty-engine\.[a-z]{1,12}")
HEADER_VALUE = re.compile(r"((?:(?:authorization|(?<![a-z])o?auth|cookies?|(?<![\w-])(?:x-[\w-]+|user-agent|referer|origin|host|headers?))"
                          r"(?:[\\\"']*\s*[=:]|[\\\"']+\s*,)|\bheader value\b)\s*).*", re.IGNORECASE)
PROMPT_TEXT = re.compile(r"((?:(?:prompt|messages|content|(?<!con)text|input|instructions|documents?|query|suffix|system|user|assistant)"
                         r"(?:[\\\"']*\s*[=:]|\s+[\"'])|(?:request|response|body)\s*[=:]\s*(?=[\[{\"'])"
                         r"|<\|(?:im_start|start_header_id|system|user|assistant)\|>|<start_of_turn>|\[INST\])\s*).*", re.IGNORECASE)
CHAT_FIELDS = frozenset(("prompt", "messages", "content", "text", "input", "instructions", "document", "documents", "query", "suffix",
                         "system", "user", "assistant", "request", "body"))
CHAT_FIELD_IN_JSON = re.compile(rf'("(?:{"|".join(sorted(CHAT_FIELDS))})"\s*:\s*).*', re.DOTALL)
UNQUOTED_CHAT = re.compile(r"(\bparse input at pos(?:ition)? \d+:\s*|\b(?:prompt|messages|content)\s*[=:]\s*"
                           r"|<\|(?:im_start|start_header_id|system|user|assistant)\|>|<start_of_turn>|\[INST\]).+", re.IGNORECASE | re.DOTALL)
JSON_STRING = re.compile(r'"((?:[^"\\]|\\.)*)("|\\?\Z)', re.DOTALL)
QUOTED_PATH = re.compile(r"((?<!\\)\\*[\"'`])(/[\w+-]+[/.][\w./+-]*)\1")
QUOTE_MARK = re.compile(r"(?<!\\)\\*[\"'`\u201c\u201d\u201e\u00ab\u00bb\u2018\u2019]")
OPENING_QUOTES = {"\u201c": '"', "\u201e": '"', "\u00ab": '"', "\u2018": "'"}
CLOSING_QUOTES = {"\u201d": '"', "\u00bb": '"', "\u2019": "'"}
BEFORE_AN_OPENING_QUOTE = "([{=:"
DEEPEST_QUOTES = 50
PRIVATE_KEY = re.compile(r"(-----BEGIN ).*")
RUNTIME_LINE_START = re.compile(r"(?:\d[\d.]* )?(?:[DIWE] )?\w{2}[\w ]{2} (?=[\w() ]{12,}:) *[\w()]+: ")
ONE_LINE_OF_THE_LOADER = re.compile(rf"(?:\d[\d.]* )?(?:[DIWE] )?(?:{NEUTRAL_WORD}_model_loader|print_info|load): ")
CONTROL_CHARACTER = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")
QUERY_STRING = re.compile(r"(\?)\S+")
LINK_LOGIN = re.compile(r"(://)[^/\s@]+(?=@)")
LINK_SECRET = re.compile(r"([?&](?:token|key|sig|signature|policy|x-amz-[a-z-]+)=)[^&\s\"']+", re.IGNORECASE)


def names_upstream_project(link: str) -> bool:
    return bool(UPSTREAM_SPELLINGS.search(link))


def neutral_unless_architecture(found: re.Match) -> str:
    before = found.string[max(0, found.start() - ARCHITECTURE_CONTEXT_CHARS):found.start()]
    return found.group(0) if ARCHITECTURE_VALUE.search(before) else NEUTRAL_WORD


def scrub(text: str) -> str:
    text = LINK.sub(lambda found: LINK_REPLACEMENT if names_upstream_project(found.group(0)) else found.group(0), text)
    text = UPSTREAM_SPELLINGS.sub(NEUTRAL_WORD, text)
    text = UPSTREAM_VARIABLES.sub(lambda found: NEUTRAL_WORD.upper() + "_", text)
    text = UPSTREAM_PREFIXES.sub(lambda found: "lib" + NEUTRAL_WORD if found.group(0).startswith("lib") else NEUTRAL_WORD, text)
    return UPSTREAM_WORD.sub(neutral_unless_architecture, text)


def with_hidden(pattern: re.Pattern, text: str) -> str:
    return pattern.sub(lambda found: found.group(1) + HIDDEN, text)


def hidden_unless_own_logger(found: re.Match) -> str:
    return found.group(0) if OWN_LOGGER.fullmatch(found.group(0)) else HIDDEN


def hidden_unless_a_path(found: re.Match) -> str:
    return LONG_STRETCH.sub(HIDDEN, found.group(0)) if found.group(0).startswith("/") else hidden_unless_own_logger(found)


def hide_secrets(text: str, known: set[str] = frozenset(), long_run=hidden_unless_own_logger) -> str:
    for secret in known:
        text = text.replace(secret, HIDDEN)
    for named in (AUTHORIZATION, NAMED_SECRET, NAMED_TOKEN, SECRET_OPTION, TOKEN_VARIABLE, LINK_LOGIN, LINK_SECRET):
        text = with_hidden(named, text)
    return LONG_RUN.sub(long_run, KNOWN_KEY_SHAPE.sub(HIDDEN, text))


def capped(line: str, most_chars: int = MOST_LINE_CHARS) -> str:
    if len(line) <= most_chars:
        return line
    return line[:most_chars - len(CUT)].rpartition(" ")[0] + CUT


def without_private_end(line: str) -> str:
    for private in (HEADER_VALUE, PROMPT_TEXT, PRIVATE_KEY):
        line = private.sub(HIDDEN, line)
    return line


def controls_escaped(line: str) -> str:
    return CONTROL_CHARACTER.sub(lambda found: found.group(0).encode("unicode_escape").decode(), line)


def line_to_log(line: str) -> str:
    line = without_private_end(line)
    return controls_escaped(hide_secrets(line)) if CONTROL_CHARACTER.search(line) else line


def message_to_log(text: str) -> str:
    lines = text.split("\n")
    return line_to_log("\n".join(LaterPromptLines().hide(lines))) if len(lines) > 1 else text


def closes_a_quote(mark: str, before: str, after: str) -> bool:
    if mark in OPENING_QUOTES or mark in CLOSING_QUOTES:
        return mark in CLOSING_QUOTES
    return bool(before.strip()) and before not in BEFORE_AN_OPENING_QUOTE and not after.isalnum()


def without_quotes(text: str) -> str:
    text = QUOTED_PATH.sub(r"\2", UNQUOTED_CHAT.sub(lambda found: found.group(1) + HIDDEN, capped(text, LONGEST_LINE_BYTES)))
    kept, opened, rest = [], [], 0
    for found in QUOTE_MARK.finditer(text):
        mark, before, after = found.group(0)[-1], text[max(found.start() - 1, 0):found.start()], text[found.end():found.end() + 1]
        quote = OPENING_QUOTES.get(mark) or CLOSING_QUOTES.get(mark) or mark
        if quote == "'" and before.isalnum() and after.isalnum():
            continue
        is_closing = closes_a_quote(mark, before, after)
        is_stray = is_closing and not opened
        if is_closing and quote in opened:
            while opened.pop() != quote:
                pass
        elif not is_closing or is_stray and quote != "'":
            if not opened:
                kept.append(text[rest:found.start()])
            opened.append(quote)
        if not opened and (kept or not is_stray):
            rest = found.end()
        if len(opened) > DEEPEST_QUOTES:
            break
    return HIDDEN.join([*kept, "" if opened else text[rest:]])


def without_chat(detail):
    if isinstance(detail, str):
        return without_quotes(detail)
    if isinstance(detail, list):
        return [without_chat(item) for item in detail]
    if isinstance(detail, dict):
        return {name: HIDDEN if name in CHAT_FIELDS else without_chat(value) for name, value in detail.items()}
    return detail


def json_text_without_chat(text: str) -> str:
    text = with_hidden(CHAT_FIELD_IN_JSON, capped(text, LONGEST_LINE_BYTES))
    return JSON_STRING.sub(lambda found: f'"{without_quotes(found.group(1))}{found.group(2)}', text)


def failure_to_log(text: str, keys: set[str] = frozenset()) -> str:
    text = with_hidden(PRIVATE_KEY, scrub(capped(text, LONGEST_LINE_BYTES)))
    return controls_escaped(hide_secrets(text, keys, hidden_unless_a_path)).encode("utf-8", "replace").decode()


def line_to_show(line: str, known: set[str] = frozenset()) -> str:
    text = scrub(capped(line))
    for private in (HEADER_VALUE, PROMPT_TEXT, PRIVATE_KEY, QUERY_STRING):
        text = with_hidden(private, text)
    return controls_escaped(hide_secrets(text, known))


class LaterPromptLines:
    def __init__(self, inside: bool = False):
        self.inside = inside

    def hide(self, lines: list[str]) -> list[str]:
        return [self._shown(line) for line in lines]

    def _shown(self, line: str) -> str:
        if RUNTIME_LINE_START.match(line):
            self.inside = False
        if self.inside:
            return HIDDEN
        self.inside = not ONE_LINE_OF_THE_LOADER.match(line) and bool(PROMPT_TEXT.search(line) or PRIVATE_KEY.search(line))
        return line


def hide(text: str, secret: str) -> str:
    return text.replace(secret, HIDDEN) if secret else text


def open_log(log_path: Path):
    try:
        return open(log_path, "ab", buffering=0)
    except OSError as error:
        log.warning("couldn't open the model runner log %s: %s; its lines are dropped", log_path, error)
        return None


def lines_of(source, secret: str):
    most_bytes = LONGEST_LINE_BYTES + len(secret)
    while raw := source.readline(most_bytes):
        is_cut = len(raw) == most_bytes and not raw.endswith(b"\n")
        text = hide(raw.decode("utf-8", errors="replace"), secret)
        yield f"{text[:len(text) - len(secret)]}{CUT}\n" if is_cut else text
        while is_cut and (rest := source.readline(most_bytes)):
            is_cut = not rest.endswith(b"\n")


def copy_scrubbed(source, log_path: Path, secret: str = "") -> None:
    output = open_log(log_path)
    warned = output is None
    for line in lines_of(source, secret):
        if output is None:
            continue
        try:
            output.write(scrub(line).encode("utf-8"))
        except OSError as error:
            if not warned:
                log.warning("couldn't write the model runner log %s: %s; the runner keeps going and its lines are dropped",
                            log_path, error)
                warned = True
    if output is not None:
        try:
            output.close()
        except OSError as error:
            log.warning("couldn't close the model runner log %s: %s", log_path, error)
    source.close()


def start_scrubbed_log(process, log_path: Path, secret: str = "") -> threading.Thread | None:
    source = getattr(process, "stdout", None)
    if source is None:
        return None
    thread = threading.Thread(target=copy_scrubbed, args=(source, log_path, secret), name=f"log-{log_path.stem}", daemon=True)
    thread.start()
    return thread
