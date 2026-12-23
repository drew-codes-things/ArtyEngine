import argparse
import json
import sys
import urllib.error
import urllib.request

from .config import load_config
from .keys import client_headers

REQUEST_TIMEOUT_SECONDS = 60


def error_text(error: urllib.error.HTTPError) -> str:
    raw = error.read()
    try:
        return str(json.loads(raw).get("error") or raw.decode(errors="replace"))
    except (ValueError, AttributeError):
        return raw.decode(errors="replace") or f"the engine answered {error.code}"


def renamed(base_url: str, body: dict) -> dict:
    request = urllib.request.Request(f"{base_url.rstrip('/')}/api/rename", data=json.dumps(body).encode(),
                                     headers=client_headers(), method="POST")
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        return json.loads(response.read())


def report(answer: dict) -> None:
    print(f"{answer['model']} ({answer['label']})")
    if "restricted" in answer:
        print("restricted for ordinary accounts" if answer["restricted"] else "not restricted")
    if answer.get("old_names"):
        print("old names that still answer: " + ", ".join(answer["old_names"]))
    for setting in answer.get("config_still_names") or []:
        print(f"the engine config still names the old name in {setting}; rename that key and restart the engine")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="arty-engine rename",
                                     description="Serve an installed model under a new name or label. The old name keeps "
                                                 "answering but leaves the model lists.")
    parser.add_argument("model", help="the model's name now, or any old name of it")
    parser.add_argument("new_name", nargs="?", default="", help="the name to serve it as (leave out to change the label only)")
    parser.add_argument("--label", default=None, help="the name shown in pickers; an empty string goes back to the derived one")
    restriction = parser.add_mutually_exclusive_group()
    restriction.add_argument("--restricted", dest="restricted", action="store_const", const=True, default=None,
                             help="list the model as restricted, so ordinary accounts in apps that read the flag can't use it")
    restriction.add_argument("--not-restricted", dest="restricted", action="store_const", const=False,
                             help="list the model as not restricted, overriding what its names suggest")
    parser.add_argument("--engine", default="", help="the engine's address (default: the listen address in the engine config)")
    arguments = parser.parse_args(argv)
    if not arguments.new_name and arguments.label is None and arguments.restricted is None:
        parser.error("give a new name, --label, --restricted or --not-restricted")
    base_url = arguments.engine or f"http://{load_config().listen}"
    body = {"model": arguments.model, "new_name": arguments.new_name}
    if arguments.label is not None:
        body["label"] = arguments.label
    if arguments.restricted is not None:
        body["restricted"] = arguments.restricted
    try:
        answer = renamed(base_url, body)
    except urllib.error.HTTPError as error:
        print(f"not renamed: {error_text(error)}", file=sys.stderr)
        return 1
    except (urllib.error.URLError, OSError, ValueError) as error:
        print(f"couldn't reach the engine at {base_url}: {error}", file=sys.stderr)
        return 1
    report(answer)
    return 0
