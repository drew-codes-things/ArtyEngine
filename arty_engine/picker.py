import argparse
import json
import sys
import urllib.error
import urllib.request

from .config import load_config
from .keys import client_headers
from .rename import error_text

REQUEST_TIMEOUT_SECONDS = 120


def advised(base_url: str, body: dict) -> dict:
    request = urllib.request.Request(f"{base_url.rstrip('/')}/api/formats", data=json.dumps(body).encode(),
                                     headers=client_headers(), method="POST")
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        return json.loads(response.read())


def size_words(entry: dict) -> str:
    return "size unknown" if entry["size_mb"] is None else f"{entry['size_mb']} MiB"


def print_choice(title: str, entry: dict | None) -> None:
    if entry is None:
        return
    print(f"{title}: {entry['format']}, {size_words(entry)}, fits: {entry['fits']}")
    print(f"  pull: {entry['pull']}")
    print(f"  quality cost: {entry['quality_cost']}")
    print(f"  speed: {entry['speed']}")


def report(answer: dict) -> None:
    print(f"{answer['model']} on {answer['machine']}, context {answer['context_length']}")
    if answer["recommended"] is None:
        print("no file is recommended")
    print_choice("recommended", answer["recommended"])
    print(f"why: {answer['why']}")
    print_choice("smaller", answer["smaller"])
    print_choice("better", answer["better"])
    print("all files:")
    for entry in answer["files"]:
        refused = f"; not recommended: {entry['not_recommended_because']}" if entry["not_recommended_because"] else ""
        print(f"  {entry['file']}: {entry['format'] or 'unknown format'}, {size_words(entry)}, fits: {entry['fits']}{refused}")
    for note in answer["notes"]:
        print(f"note: {note}")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="arty-engine formats",
                                     description="Say which quantisation of a model runs best on the engine's machine. "
                                                 "Nothing is downloaded or changed.")
    parser.add_argument("model", help="hf.co/<owner>/<repo>, a short name or an installed model")
    parser.add_argument("--ctx", type=int, default=None, help="the context size to leave room for")
    parser.add_argument("--cpu", action="store_true", help="answer for running on the processor")
    parser.add_argument("--json", action="store_true", help="print the engine's whole answer as JSON")
    parser.add_argument("--engine", default="", help="the engine's address (default: the listen address in the engine config)")
    arguments = parser.parse_args(argv)
    base_url = arguments.engine or f"http://{load_config().listen}"
    body = {"model": arguments.model}
    if arguments.ctx is not None:
        body["num_ctx"] = arguments.ctx
    if arguments.cpu:
        body["num_gpu"] = 0
    try:
        answer = advised(base_url, body)
    except urllib.error.HTTPError as error:
        print(f"no advice: {error_text(error)}", file=sys.stderr)
        return 1
    except (urllib.error.URLError, OSError, ValueError) as error:
        print(f"couldn't reach the engine at {base_url}: {error}", file=sys.stderr)
        return 1
    if arguments.json:
        print(json.dumps(answer, indent=2))
    else:
        report(answer)
    return 0
