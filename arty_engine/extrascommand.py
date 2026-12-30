import argparse
import json
import sys
import urllib.error
import urllib.request
from functools import partial
from pathlib import Path

from .backend import resolve_backend
from .config import Config, load_config
from .extracheck import MET
from .extras import NOT_MEASURED, ExtraError, ExtraRuntimes
from .guessahead import GuessAhead
from .guesstest import WHOLE_TEST_TIMEOUT_SECONDS
from .keys import client_headers
from .rename import error_text
from .runner import GUESS_FILE

ROUTE = "/api/extra-runtimes"
TIMEOUT_SECONDS = 120
AGREED = 428
YES = ("y", "yes")


def headline(entry: dict) -> str:
    size = f"{entry['download_mb']} MB" if entry["download_mb"] else "size not listed for this machine"
    state = "installed" if entry["installed"] else "can run here" if entry["can_run"] else f"cannot be picked: {entry['why_not']}"
    return f"{entry['id']}  {entry['name']} {entry['version']}, {size}, {entry['licence']}: {state}"


def report(listing: dict) -> None:
    for entry in listing["runtimes"]:
        print(headline(entry))
        for line in entry["requirements"]:
            print(f"  [{line['status']}] {line['needs']}" + ("" if line["status"] == MET else f" ({line['has']})"))
        if entry["reads"]:
            print(f"  reads: {', '.join(f'.{name} files' for name in entry['reads'])}")
        if entry["not_stated"]:
            print(f"  its project gives no number for: {', '.join(entry['not_stated'])}")
        for note in filter(None, dict.fromkeys((entry["install_note"], entry["start_note"]))):
            print(f"  note: {note}")
        for model, why in entry["measured"].items():
            print(f"  {model}: {why}")
        for model, why in entry["held_back"].items():
            print(f"  {model} is not used here now: {why}")
        for model in entry["not_measured"]:
            print(f"  {model}: {NOT_MEASURED}")
        for model, why in entry["went_back"].items():
            print(f"  {model} went back to the normal runtime: {why}")
    best = listing["best_pick"]
    print(f"best pick: {best['id'] or 'none'} ({best['why']})")
    if listing["switch_note"]:
        print(listing["switch_note"])


def place_problem(config: Config) -> str:
    return GuessAhead(config, resolve_backend(config), Path(config.state_dir) / GUESS_FILE, str).place_problem()


def agrees(question: str) -> bool:
    try:
        return input(f"{question}? [y/N] ").strip().lower() in YES
    except EOFError:
        return False


def install(extras: ExtraRuntimes, runtime_id: str, agreed: bool) -> None:
    try:
        extras.install(runtime_id, agreed)
    except ExtraError as question:
        if question.status != AGREED:
            raise
        print(str(question).rpartition(" Send ")[0])
        if not agrees("Install it"):
            raise ExtraError(409, "nothing was downloaded") from question
        extras.install(runtime_id, True)
    print(f"installed {runtime_id}; every model stays on the normal runtime until measure finds this one faster for it")


def ask_engine(base_url: str, body: dict, timeout_seconds: int = TIMEOUT_SECONDS) -> dict:
    request = urllib.request.Request(f"{base_url.rstrip('/')}{ROUTE}", data=json.dumps(body).encode(),
                                     headers=client_headers(), method="POST")
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        return json.loads(response.read())


def measure(base_url: str, body: dict) -> int:
    answer = ask_engine(base_url, body, WHOLE_TEST_TIMEOUT_SECONDS)
    if answer["interrupted"]:
        print(f"{answer['model']}: stopped, nothing was recorded: {answer['interrupted']}")
        return 1
    if not answer["recorded"]:
        print(f"{answer['model']}: {answer['why']}")
        return 1
    print(f"{answer['model']} runs on {answer['runtime'] if answer['helps'] else 'the normal runtime'} from its next load; "
          f"{answer['runtime']} was {answer['why']}")
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="arty-engine extras", description="List the extra runtimes, what they need and what this "
                                                                           "machine has; install one or pick one for a model")
    parser.add_argument("--config", default=None, help="engine.json (default: $ARTY_ENGINE_CONFIG or built-in defaults)")
    parser.add_argument("--engine", default="", help="the engine's address (default: the listen address in the engine config)")
    parser.add_argument("--json", action="store_true", help="print the list as JSON")
    actions = parser.add_subparsers(dest="action")
    installing = actions.add_parser("install", help="download one, after showing its size and licence and asking")
    installing.add_argument("id")
    installing.add_argument("--yes", action="store_true", help="agree to the size and the licence without being asked")
    for action, meaning in (("use", "pick an installed one for a model; it runs there once measure finds it faster"),
                            ("measure", "compare an installed one with the normal runtime for a model and keep it only when it is "
                                        "clearly faster; unloads idle models, and any request stops it")):
        using = actions.add_parser(action, help=meaning)
        using.add_argument("id")
        using.add_argument("model")
    actions.add_parser("normal", help="run a model on the normal runtime again").add_argument("model")
    arguments = parser.parse_args(argv)
    try:
        config = load_config(arguments.config)
        if arguments.action in ("use", "normal", "measure"):
            body = {key: value for key, value in vars(arguments).items() if key in ("action", "id", "model")}
            base_url = arguments.engine or f"http://{config.listen}"
            if arguments.action == "measure":
                return measure(base_url, body)
            answer = ask_engine(base_url, body)
            print(answer.get("note") or f"{answer['model']} runs on {answer['runtime']} from its next load")
        elif arguments.action == "install":
            install(ExtraRuntimes(config), arguments.id, arguments.yes)
        else:
            listing = ExtraRuntimes(config).listing(read_place_problem=partial(place_problem, config))
            print(json.dumps(listing, indent=2)) if arguments.json else report(listing)
    except urllib.error.HTTPError as error:
        print(f"not done: {error_text(error)}", file=sys.stderr)
        return 1
    except (ExtraError, OSError, ValueError) as error:
        print(f"not done: {error}", file=sys.stderr)
        return 1
    return 0
