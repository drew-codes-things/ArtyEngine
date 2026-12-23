import sys

from . import keys, picker, rename, runtime, server, worker

COMMANDS = {"worker": worker.main, "runtime": runtime.main, "rename": rename.main, "formats": picker.main, "key": keys.main}


def run(argv: list[str]) -> int:
    if argv and argv[0] in COMMANDS:
        return COMMANDS[argv[0]](argv[1:])
    server.main(argv)
    return 0


def entry() -> None:
    sys.exit(run(sys.argv[1:]))
