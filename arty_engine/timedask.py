import http.client
import io
import socket
import time
import urllib.error

LONGEST_ANSWER_BYTES = 16 * 1024 * 1024
OWN_ADDRESS = "127.0.0.1"
GOOD_ANSWERS = range(200, 300)


def seconds_left(ends: float) -> float:
    left = ends - time.monotonic()
    if left <= 0:
        raise TimeoutError("no whole answer came within the time limit")
    return left


class TimedReader(io.RawIOBase):
    def __init__(self, connected: socket.socket, ends: float):
        self.connected, self.ends = connected, ends
        self.source = connected.makefile("rb", buffering=0)

    def readable(self) -> bool:
        return True

    def readinto(self, buffer):
        self.connected.settimeout(seconds_left(self.ends))
        return self.source.readinto(buffer)

    def close(self) -> None:
        self.source.close()
        super().close()


class TimedSocket:
    def __init__(self, connected: socket.socket, ends: float):
        self.connected, self.ends = connected, ends

    def sendall(self, data) -> None:
        self.connected.settimeout(seconds_left(self.ends))
        self.connected.sendall(data)

    def makefile(self, *_, **__) -> io.BufferedReader:
        return io.BufferedReader(TimedReader(self.connected, self.ends))

    def close(self) -> None:
        self.connected.close()


def ask_within(seconds: float, port: int, path: str, headers: dict, data: bytes | None = None,
               most_bytes: int = LONGEST_ANSWER_BYTES) -> bytes:
    ends = time.monotonic() + seconds
    connection = http.client.HTTPConnection(OWN_ADDRESS, port, timeout=seconds)
    try:
        connection.connect()
        connection.sock = TimedSocket(connection.sock, ends)
        connection.request("GET" if data is None else "POST", path, body=data, headers={**headers, "Connection": "close"})
        with connection.getresponse() as response:
            if response.status not in GOOD_ANSWERS:
                raise urllib.error.HTTPError(f"http://{OWN_ADDRESS}:{port}{path}", response.status, response.reason,
                                             response.headers, None)
            answer = response.read(most_bytes + 1)
    finally:
        connection.close()
    if len(answer) > most_bytes:
        raise ValueError(f"its answer is longer than {most_bytes} bytes")
    return answer
