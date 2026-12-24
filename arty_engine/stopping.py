import signal
import subprocess
import time
from contextlib import contextmanager

STOP_POLL_SECONDS = 0.1


class StopSignals:
    def __init__(self):
        self.is_stopping = False
        self.is_urgent = False
        self.is_held = False

    def listen(self) -> None:
        signal.signal(signal.SIGTERM, self.take)
        signal.signal(signal.SIGINT, self.take)

    def take(self, *_) -> None:
        if self.is_stopping:
            self.is_urgent = True
            return
        self.is_stopping = True
        if not self.is_held:
            raise SystemExit(0)

    @contextmanager
    def held(self):
        self.is_held = True
        yield
        self.is_held = False
        if self.is_stopping:
            raise SystemExit(0)


def end_process(process: subprocess.Popen, grace_seconds: float, signals: StopSignals, is_asked: bool = False) -> None:
    if not is_asked:
        process.terminate()
    ends = time.monotonic() + grace_seconds
    while not signals.is_urgent and time.monotonic() < ends:
        try:
            process.wait(timeout=STOP_POLL_SECONDS)
            return
        except subprocess.TimeoutExpired:
            continue
    process.kill()
    process.wait()
