import os
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

from .processgroup import ProcessGroup
from .wsl import runtime_environment

LAST_WORDS_SECONDS = 1


@dataclass(frozen=True)
class Answer:
    text: str = ""
    code: int = 0
    problem: str = ""


def start_reading(process: ProcessGroup, answer: bytearray, most_bytes: int) -> threading.Thread:
    own_end = os.dup(process.stdout.fileno())

    def read() -> None:
        try:
            while len(answer) < most_bytes and (piece := os.read(own_end, most_bytes - len(answer))):
                answer.extend(piece)
        finally:
            os.close(own_end)
        if len(answer) == most_bytes:
            process.kill()

    reader = threading.Thread(target=read, name="runtime-answer", daemon=True)
    reader.start()
    return reader


def read_answer(process: ProcessGroup, seconds: float, most_bytes: int) -> tuple[bytes, bool]:
    answer, is_late = bytearray(), False
    reader = start_reading(process, answer, most_bytes)
    try:
        process.wait(seconds)
    except subprocess.TimeoutExpired:
        is_late = True
        process.kill()
        process.wait()
    reader.join(LAST_WORDS_SECONDS)
    return bytes(answer), is_late


def ask_runtime(binary: Path, question: str, folders: list[str], backend_name: str, seconds: float, most_bytes: int) -> Answer:
    try:
        with ProcessGroup([str(binary), question], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          env=runtime_environment(folders, backend_name), start_new_session=True) as process:
            output, is_late = read_answer(process, seconds, most_bytes)
    except OSError as error:
        return Answer(problem=error.strerror or str(error))
    if len(output) == most_bytes:
        return Answer(problem=f"it wrote {most_bytes} bytes and more, which no runtime does")
    if is_late:
        return Answer(problem=f"there was no answer within {seconds} seconds")
    return Answer(output.decode(errors="replace"), process.returncode)
