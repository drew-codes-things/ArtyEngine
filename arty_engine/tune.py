import argparse
import json
import sys
import urllib.error
import urllib.request

from .config import load_config
from .keys import client_headers
from .rename import error_text
from .tuning import CURRENT, DEFAULT_TOTAL_SECONDS, DEFAULT_TRY_SECONDS

SECONDS_TO_FINISH = 120


def tuned(base_url: str, body: dict) -> dict:
    request = urllib.request.Request(f"{base_url.rstrip('/')}/api/tune", data=json.dumps(body).encode(),
                                     headers=client_headers(), method="POST")
    with urllib.request.urlopen(request, timeout=body["total_seconds"] + SECONDS_TO_FINISH) as response:
        return json.loads(response.read())


def in_words(settings: dict) -> str:
    return ", ".join(f"{name} {json.dumps(value)}" for name, value in settings.items()) or CURRENT


def print_try(entry: dict) -> None:
    label = f"{entry['setting']}: {in_words(entry['value'])}" if entry["value"] else CURRENT
    if "failed" in entry:
        print(f"  {label}: failed, {entry['failed']}")
        return
    print(f"  {label}: prompt {entry['prompt_tokens_per_second']} tokens/s, reply {entry['reply_tokens_per_second']} tokens/s")


def report(answer: dict) -> None:
    print(f"{answer['model']}, context {answer['context_length']}")
    print("tried:")
    for entry in answer["tries"]:
        print_try(entry)
    for entry in answer["skipped"]:
        value = f" {in_words(entry['value'])}" if "value" in entry else ""
        print(f"  {entry['setting']}{value}: not tried, {entry['why']}")
    if answer["recorded"]:
        print(f"saved: {in_words(answer['winner'])}")
    print(f"why: {answer['why']}")
    if answer["result_file"]:
        print(f"result file: {answer['result_file']}")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="arty-engine tune",
                                     description="Try a small set of launch settings for one model on the engine's machine and save "
                                                 "the fastest. Unloads idle models, and stops when a request needs the engine.")
    parser.add_argument("model", help="an installed model")
    parser.add_argument("--try-seconds", type=float, default=DEFAULT_TRY_SECONDS, help="the longest one try may take, its load included")
    parser.add_argument("--total-seconds", type=float, default=DEFAULT_TOTAL_SECONDS, help="the longest all tries together may take")
    parser.add_argument("--json", action="store_true", help="print the engine's whole answer as JSON")
    parser.add_argument("--engine", default="", help="the engine's address (default: the listen address in the engine config)")
    arguments = parser.parse_args(argv)
    base_url = arguments.engine or f"http://{load_config().listen}"
    body = {"model": arguments.model, "try_seconds": arguments.try_seconds, "total_seconds": arguments.total_seconds}
    try:
        answer = tuned(base_url, body)
    except urllib.error.HTTPError as error:
        print(f"not tuned: {error_text(error)}", file=sys.stderr)
        return 1
    except (urllib.error.URLError, OSError, ValueError) as error:
        print(f"couldn't reach the engine at {base_url}: {error}", file=sys.stderr)
        return 1
    if arguments.json:
        print(json.dumps(answer, indent=2))
    else:
        report(answer)
    return 0 if answer["recorded"] else 1
