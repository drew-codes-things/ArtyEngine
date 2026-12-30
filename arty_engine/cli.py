import sys

from . import extrascommand, guesstest, keys, layout, modelcards, picker, readiness, rename, runtime, server, tune, worker

COMMANDS = {"worker": worker.main, "runtime": runtime.main, "rename": rename.main, "formats": picker.main,
            "guess-test": guesstest.main, "tune": tune.main, "gpu-layout": layout.main, "model-cards": modelcards.main,
            "key": keys.main, "extras": extrascommand.main, "check": readiness.main}


def run(argv: list[str]) -> int:
    if argv and argv[0] in COMMANDS:
        return COMMANDS[argv[0]](argv[1:])
    server.main(argv)
    return 0


def entry() -> None:
    sys.exit(run(sys.argv[1:]))
