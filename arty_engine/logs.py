import copy
import logging
from collections import deque
from pathlib import Path

from .scrub import HIDDEN, MOST_LINE_CHARS, capped

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"
MOST_LINES = 5000
DEFAULT_LINES = 200
MOST_KEPT_BYTES = 2 * 1024 * 1024
READ_BYTES = 1024 * 1024
LINE_END = b"\n"


def newest(lines: list[str], count: int) -> list[str]:
    return lines[-count:] if count else []


def lines_in(raw: bytes) -> list[str]:
    return [capped(line.rstrip(b"\r").decode("utf-8", errors="replace")) for line in raw.split(LINE_END)]


def bytes_in(line: str) -> int:
    return len(line.encode("utf-8", errors="replace"))


class NotForTheApi(str):
    pass


def for_the_api(record: logging.LogRecord) -> logging.LogRecord:
    if not isinstance(record.args, tuple):
        return record
    shown = copy.copy(record)
    shown.args = tuple(HIDDEN if isinstance(value, NotForTheApi) else value for value in record.args)
    return shown


class RecentLog(logging.Handler):
    def __init__(self):
        super().__init__()
        self.setFormatter(logging.Formatter(LOG_FORMAT))
        self.lines: deque[str] = deque()
        self.kept_bytes = 0
        self.written = 0

    def emit(self, record: logging.LogRecord) -> None:
        try:
            lines = self.format(for_the_api(record)).splitlines()
        except Exception:
            self.handleError(record)
            return
        for line in map(capped, lines):
            self.lines.append(line)
            self.kept_bytes += bytes_in(line)
        self.written += len(lines)
        while len(self.lines) > MOST_LINES or self.kept_bytes > MOST_KEPT_BYTES:
            self.kept_bytes -= bytes_in(self.lines.popleft())

    def since(self, position: int) -> tuple[list[str], int]:
        with self.lock:
            return newest(list(self.lines), self.written - position), self.written


class RecentLogReader:
    def __init__(self, recent: RecentLog):
        self.recent = recent
        self.position = 0

    def last(self, count: int, with_unfinished: bool) -> list[str]:
        return newest(self.fresh(), count)

    def fresh(self) -> list[str]:
        lines, self.position = self.recent.since(self.position)
        return lines


class LogFileReader:
    def __init__(self, path: Path):
        self.path = path
        self.offset = 0
        self.inside_a_cut_line = False

    def last(self, count: int, with_unfinished: bool) -> list[str]:
        size = self._size()
        start = max(0, size - READ_BYTES)
        raw = self._read(start)
        if start:
            raw = raw.partition(LINE_END)[2]
        finished, end, unfinished = raw.rpartition(LINE_END)
        self.offset = size - len(unfinished)
        lines = lines_in(finished) if end else []
        if with_unfinished and unfinished:
            lines += lines_in(unfinished)
        return newest(lines, count)

    def fresh(self) -> list[str]:
        if self._size() < self.offset:
            self.offset = 0
            self.inside_a_cut_line = False
        raw = self._read(self.offset)
        finished, end, _ = raw.rpartition(LINE_END)
        if not end:
            if len(raw) < READ_BYTES:
                return []
            finished = raw
        self.offset += len(finished) + len(end)
        lines = lines_in(finished)[1 if self.inside_a_cut_line else 0:]
        self.inside_a_cut_line = not end and (self.inside_a_cut_line or len(raw) > MOST_LINE_CHARS)
        return lines

    def _size(self) -> int:
        try:
            return self.path.stat().st_size
        except OSError:
            return 0

    def _read(self, start: int) -> bytes:
        try:
            with open(self.path, "rb") as handle:
                handle.seek(start)
                return handle.read(READ_BYTES)
        except OSError:
            return b""
