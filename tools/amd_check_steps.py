import argparse
import base64
import http.client
import json
import os
import re
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arty_engine import gpu, wsl
from arty_engine.backend import ROCM, ROCM_BUILD_TARGETS, Machine, resolve_backend
from arty_engine.config import AUTO_BACKEND, load_config
from arty_engine.hardware import read_hardware
from arty_engine.pull import HF_API, Puller, PullError, choose_hf_files, hf_siblings
from arty_engine.runtime import ReleaseInfo, unpack
from arty_engine.store import ModelNotFound, parse_name
from arty_engine.tuning import fixed_prompt

REQUEST_TIMEOUT_SECONDS = 600
PULL_TIMEOUT_SECONDS = 3600
WAIT_POLL_SECONDS = 0.5
PULL_TRIES = 3
PROGRESS_SECONDS = float(os.environ.get("AMD_CHECK_PROGRESS_SECONDS", "10"))
BYTES_PER_MB = 1_000_000
BYTES_PER_GB = 1_000_000_000
LISTING_SECONDS = 10
DISK_SECONDS = 5
DISK_LINE = re.compile(r" (\d+) +[\d-]+%? +(/.*)$")
MB_PER_GB = 1000
UNKNOWN_MODEL_BYTES = 950_000_000
CHAT_QUESTION = "What is the capital of France? Answer with one word."
CHAT_ANSWER = "PARIS"
EMBED_LENGTH = 768
PICTURE_TEXT = "ROCK 42"
PICTURE_QUESTION = "What text is written in this picture? Reply with the text only."
PICTURE_SCALE = 16
PICTURE_MARGIN = 48
GLYPH_WIDTH = 5
GLYPH_GAP = 1
GLYPHS = {
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    " ": ("00000",) * 7,
}
GLYPH_HEIGHT = len(GLYPHS["R"])
WHITE, BLACK = 255, 0
BUDGET_HEADROOM_MB = 512
SMALLEST_BUDGET_MB = 1024
UNKNOWN_CARD_BUDGET_MB = 8192
CHECK_CONTEXT = 4096
CHECK_PULL_RESERVE_MB = 512
OFFLOAD_LINE = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")
CPU_BUFFER_LINE = re.compile(r"\bCPU\w* model buffer size = +([\d.]+) MiB")
NO_ROOM_LINE = re.compile(r"WARNING \S+ ((\S+) needs ~\d+ MiB but .*)")
ON_THE_CARD, ON_THE_CPU, SPLIT = "card", "cpu", "split"
PARTLY_STATUS = 3
NANOSECONDS = 1_000_000_000
SPEED_REPLY_TOKENS = 128
FEWEST_TIMED_TOKENS = 16
CARD_SPEED_SAMPLES, CPU_SPEED_SAMPLES = 3, 1
SECONDS_TO_FINISH = 60
NO_CARD_CHOICE = "-"
REPORT_VALUE_LINE = re.compile(r"  ([^:]+): (.*)")
REPORT_STEP_LINE = re.compile(r"  (PASS|PARTLY|FAIL|INFO) ([\w-]+): (.*)")
if "AMD_CHECK_DEV" in os.environ:
    wsl.ROOT = Path(os.environ["AMD_CHECK_DEV"]).parent


class CheckFailed(Exception):
    pass


class RanPartly(Exception):
    pass


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def published_digest(release_file: Path, asset: str) -> str:
    try:
        release = json.loads(release_file.read_text())
    except (OSError, ValueError) as error:
        raise CheckFailed(f"can't read the release listing: {error}") from error
    for entry in release.get("assets", []) if isinstance(release, dict) else []:
        digest = entry.get("digest") or ""
        if entry.get("name") == asset and digest.startswith("sha256:"):
            return digest[len("sha256:"):]
    raise CheckFailed(f"the release listing gives no sha256 for {asset}")


def budget_mb(memory: gpu.GpuMemory | None) -> int:
    if memory is None:
        return UNKNOWN_CARD_BUDGET_MB
    return max(memory.total_mb - BUDGET_HEADROOM_MB, SMALLEST_BUDGET_MB)


def write_config(out: Path, port: int, work: Path, store: Path, backend: str, runner: str, libraries: list[str]) -> dict:
    settings = {
        "listen": f"127.0.0.1:{port}",
        "store": str(store),
        "state_dir": str(work / "state"),
        "gpu_backend": backend,
        "runtimes": {backend: {"runner_binary": runner, "library_path": libraries}},
        "vram_budget_mb": budget_mb(gpu.card_memory(backend)),
        "default_ctx": CHECK_CONTEXT,
        "default_keep_alive": "5m",
        "pull_rate_bytes": 0,
        "pull_keep_free_mb": CHECK_PULL_RESERVE_MB,
    }
    out.write_text(json.dumps(settings, indent=2) + "\n")
    return settings


@contextmanager
def answer_to(url: str, path: str, body: dict | None, timeout: int):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(f"{url}{path}", data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            yield response
    except urllib.error.HTTPError as error:
        raise CheckFailed(f"{path} answered {error.code}: {error.read()[:300].decode(errors='replace')}") from error
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as error:
        raise CheckFailed(f"{path} failed: {error}") from error


def call(url: str, path: str, body: dict | None = None, timeout: int = REQUEST_TIMEOUT_SECONDS) -> dict:
    with answer_to(url, path, body, timeout) as response:
        return json.loads(response.read() or b"{}")


def tell(line: str) -> None:
    try:
        print(f"  {line}", file=sys.stderr, flush=True)
    except OSError:
        return


def wait_for_engine(url: str, seconds: float) -> str:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            return f"version {call(url, '/api/version', timeout=2).get('version', '?')}"
        except CheckFailed:
            time.sleep(WAIT_POLL_SECONDS)
    raise CheckFailed(f"the engine did not answer on {url} within {seconds:.0f} s")


def follow_pull(url: str, model: str) -> None:
    update, told_at = {}, time.monotonic()
    with answer_to(url, "/api/pull", {"model": model, "stream": True}, PULL_TIMEOUT_SECONDS) as updates:
        for line in updates:
            update = json.loads(line)
            if update.get("total") and time.monotonic() - told_at >= PROGRESS_SECONDS:
                tell(f"{model}: {update.get('completed', 0) // BYTES_PER_MB} of {update['total'] // BYTES_PER_MB} MB")
                told_at = time.monotonic()
    if update.get("status") != "success":
        raise CheckFailed(f"pull of {model} answered {update}")


def pull(url: str, model: str, pause_seconds: float) -> str:
    for attempt in range(1, PULL_TRIES):
        try:
            follow_pull(url, model)
            return f"{model} pulled"
        except CheckFailed as error:
            tell(f"try {attempt} of {PULL_TRIES} stopped, going on from there in {pause_seconds:g} s: {error}")
            time.sleep(pause_seconds)
    follow_pull(url, model)
    return f"{model} pulled"


def listing(url: str):
    command = ["curl", "-fsSL", "--max-time", str(LISTING_SECONDS), url]
    try:
        return json.loads(subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True,
                                         timeout=LISTING_SECONDS + 1).stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def model_bytes(name: str) -> int | None:
    try:
        model = parse_name(name)
        quant = "" if model.tag == "latest" else model.tag
        files = choose_hf_files(hf_siblings(listing(HF_API.format(repo=f"{model.namespace}/{model.model}"))), quant)
        return sum(Puller._listed_file(entry, "")[3] for entry in files if entry)
    except (PullError, ModelNotFound):
        return None


def runtime_bytes(release_url: str, asset: str) -> int | None:
    release = listing(release_url)
    assets = release.get("assets", []) if isinstance(release, dict) else []
    return next((entry.get("size") for entry in assets if entry.get("name") == asset), None)


def estimate(release_url: str, asset: str, models: list[str]) -> str:
    with ThreadPoolExecutor() as readers:
        sizes = {"model runtime": readers.submit(runtime_bytes, release_url, asset)} if asset else {}
        sizes.update({model: readers.submit(model_bytes, model) for model in models})
    known = {name: size.result() for name, size in sizes.items()}
    parts = ", ".join(f"{name} {size / BYTES_PER_GB:.2f} GB" if size else f"{name} of unknown size" for name, size in known.items())
    total = sum(size or 0 for size in known.values()) / BYTES_PER_GB
    models_mb = sum(known[model] or UNKNOWN_MODEL_BYTES for model in models) // BYTES_PER_MB
    return (f"{models_mb + CHECK_PULL_RESERVE_MB * gpu.MIB // BYTES_PER_MB}\n"
            f"{'about' if all(known.values()) else 'at least'} {total:.2f} GB: {parts}")


def folder_mb(folder: Path) -> int:
    total = 0
    for parent, _, names in os.walk(folder):
        for name in names:
            try:
                total += os.lstat(os.path.join(parent, name)).st_size
            except FileNotFoundError:
                continue
    return total // BYTES_PER_MB


def kept_mb(path: Path) -> int:
    return path.stat().st_size // BYTES_PER_MB if path.is_file() else folder_mb(path)


def nearest_existing(path: Path) -> Path:
    return next(folder for folder in (path, *path.absolute().parents) if folder.exists())


def disks_of(folders: list[Path]) -> list[tuple[int, str]]:
    command = ["df", "-Pk", "--", *(str(nearest_existing(folder)) for folder in folders)]
    try:
        listed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=True,
                                timeout=DISK_SECONDS).stdout.splitlines()[1:]
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    found = [DISK_LINE.search(line) for line in listed]
    if len(found) != len(folders) or not all(found):
        return []
    return [(int(line.group(1)) * 1024 // BYTES_PER_MB, line.group(2)) for line in found]


def space(needs: list[tuple[int, Path]]) -> str:
    folders = [folder for _, folder in needs]
    disks = disks_of(folders)
    if not disks:
        return f"the free disk space of {', '.join(sorted(set(map(str, folders))))} is not readable, so it was not checked"
    fits, short = [], []
    for mount, free in {mount: free for free, mount in disks}.items():
        on_it = [need for need, (_, its_mount) in zip(needs, disks) if its_mount == mount]
        needed, named = sum(mb for mb, _ in on_it), ", ".join(sorted({str(folder) for _, folder in on_it}))
        line = f"{free / MB_PER_GB:.1f} GB free, {needed / MB_PER_GB:.1f} GB needed on the disk of {named}"
        (short if free < needed else fits).append(line)
    if short:
        raise CheckFailed(f"not enough disk space: {'; '.join(short)}")
    return "; ".join(fits)


def show_progress(label: str, folder: Path) -> str:
    check, before = os.getppid(), folder_mb(folder)
    while True:
        time.sleep(PROGRESS_SECONDS)
        if os.getppid() != check:
            return f"{label}: the check is gone"
        tell(f"{label}: {folder_mb(folder) - before} MB written so far")


def chat_answer(url: str, model: str, cpu_only: bool) -> dict:
    options = {"temperature": 0, **({"num_gpu": 0} if cpu_only else {})}
    answer = call(url, "/api/chat", {"model": model, "stream": False, "think": False, "options": options,
                                     "messages": [{"role": "user", "content": CHAT_QUESTION}]})
    content = (answer.get("message") or {}).get("content", "")
    if CHAT_ANSWER not in content.upper():
        raise CheckFailed(f"{model} answered {content[:200]!r}, expected {CHAT_ANSWER.title()}")
    return answer


def chat(url: str, model: str, cpu_only: bool) -> str:
    return f"{model} answered {chat_answer(url, model, cpu_only)['message']['content'].strip()[:60]!r}"


def write_numbers(numbers: Path, measured: dict) -> None:
    numbers.parent.mkdir(parents=True, exist_ok=True)
    numbers.write_text(json.dumps(measured))


def unload(url: str, model: str) -> str:
    return call(url, "/api/generate", {"model": model, "keep_alive": 0}).get("model") or model


def tokens_per_second(answer: dict, count_key: str, duration_key: str, cached_key: str = "") -> float:
    tokens, nanoseconds = answer.get(count_key, 0) - answer.get(cached_key, 0), answer.get(duration_key, 0)
    if tokens < FEWEST_TIMED_TOKENS or nanoseconds <= 0:
        raise CheckFailed(f"only {tokens} tokens in {nanoseconds} ns under {count_key}, too few to time")
    return tokens * NANOSECONDS / nanoseconds


def speed_sample(url: str, model: str, options: dict, variant: int) -> dict:
    answer = call(url, "/api/generate", {"model": model, "stream": False, "raw": True, "prompt": fixed_prompt(variant),
                                         "options": options})
    return {"reading_tokens_per_second": round(tokens_per_second(answer, "prompt_eval_count", "prompt_eval_duration",
                                                                 "prompt_eval_cached_count"), 1),
            "writing_tokens_per_second": round(tokens_per_second(answer, "eval_count", "eval_duration"), 1)}


def speed(url: str, model: str, cpu_only: bool, numbers: Path, logs: Path | None = None, since: Path | None = None) -> str:
    unload(url, model)
    options = {"temperature": 0, "num_predict": SPEED_REPLY_TOKENS, **({"num_gpu": 0} if cpu_only else {})}
    count = CPU_SPEED_SAMPLES if cpu_only else CARD_SPEED_SAMPLES
    samples = [speed_sample(url, model, options, variant) for variant in range(1 + count)][1:]
    middle = sorted(samples, key=lambda sample: sample["writing_tokens_per_second"])[count // 2]
    write_numbers(numbers, middle)
    return (f"{model}, {where_layers_ran(logs, since)}: reading {middle['reading_tokens_per_second']} "
            f"tokens/s, writing {middle['writing_tokens_per_second']} tokens/s")


def speeds_of(entry: dict) -> dict:
    return {"reading_tokens_per_second": entry["prompt_tokens_per_second"],
            "writing_tokens_per_second": entry["reply_tokens_per_second"]}


def tune(url: str, model: str, try_seconds: int, total_seconds: int, numbers: Path) -> str:
    answer = call(url, "/api/tune", {"model": model, "try_seconds": try_seconds, "total_seconds": total_seconds},
                  timeout=total_seconds + SECONDS_TO_FINISH)
    measured = [entry for entry in answer.get("tries", []) if "failed" not in entry]
    if not answer.get("recorded") or not measured:
        raise CheckFailed(f"the tuning saved nothing: {answer.get('why', answer)}")
    winner = answer["winner"]
    before, after = measured[0], next(entry for entry in reversed(measured) if entry["settings"] == winner)
    write_numbers(numbers, {"settings": winner, "before": speeds_of(before), "after": speeds_of(after), "why": answer["why"]})
    return (f"{model}: before reading {before['prompt_tokens_per_second']} and writing {before['reply_tokens_per_second']} "
            f"tokens/s, after reading {after['prompt_tokens_per_second']} and writing {after['reply_tokens_per_second']} "
            f"tokens/s with {json.dumps(winner) if winner else 'the same settings'}; {answer['why']}")


def big_model(url: str, model: str, backend: str, numbers: Path) -> str:
    name, card = unload(url, model), gpu.card_memory(backend)
    if card is None:
        raise CheckFailed("the card's memory is not readable, so whether the model is bigger than it is unknown")
    size = next((entry.get("size", 0) for entry in call(url, "/api/tags").get("models", []) if entry.get("name") == name), 0)
    model_mb = size // gpu.MIB
    if model_mb <= card.total_mb:
        raise CheckFailed(f"{model} is {model_mb} MiB, not bigger than the card's {card.total_mb} MiB, so it shows no split")
    answer = chat_answer(url, model, False)
    write_numbers(numbers, {"model_mb": model_mb, "card_mb": card.total_mb})
    seconds = answer.get("total_duration", 0) / NANOSECONDS
    return f"{model}, {model_mb} MiB on a card with {card.total_mb} MiB, answered {CHAT_ANSWER.title()} in {seconds:.1f} s with its load"


def embed(url: str, model: str) -> str:
    vectors = call(url, "/api/embed", {"model": model, "input": "a short test sentence"}).get("embeddings") or [[]]
    if len(vectors[0]) != EMBED_LENGTH:
        raise CheckFailed(f"{model} gave a vector of {len(vectors[0])} numbers, expected {EMBED_LENGTH}")
    return f"{model} gave {EMBED_LENGTH} numbers"


def text_rows(text: str) -> list[list[int]]:
    rows = []
    for row in range(GLYPH_HEIGHT):
        pixels = []
        for character in text:
            pixels += [BLACK if bit == "1" else WHITE for bit in GLYPHS[character][row]] + [WHITE] * GLYPH_GAP
        rows.append(pixels[:-GLYPH_GAP])
    return rows


def png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def text_picture(text: str) -> bytes:
    glyph_rows = text_rows(text)
    width = len(glyph_rows[0]) * PICTURE_SCALE + 2 * PICTURE_MARGIN
    blank = bytes([WHITE] * width)
    lines = [blank] * PICTURE_MARGIN
    for row in glyph_rows:
        scaled = bytes([WHITE] * PICTURE_MARGIN + [pixel for pixel in row for _ in range(PICTURE_SCALE)] + [WHITE] * PICTURE_MARGIN)
        lines += [scaled] * PICTURE_SCALE
    lines += [blank] * PICTURE_MARGIN
    raw = b"".join(b"\x00" + line for line in lines)
    header = struct.pack(">IIBBBBB", width, len(lines), 8, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", header) + png_chunk(b"IDAT", zlib.compress(raw)) + png_chunk(b"IEND", b"")


def picture(url: str, model: str, image_out: Path) -> str:
    image = text_picture(PICTURE_TEXT)
    image_out.write_bytes(image)
    answer = call(url, "/api/chat", {"model": model, "stream": False, "think": False, "options": {"temperature": 0},
                                     "messages": [{"role": "user", "content": PICTURE_QUESTION,
                                                   "images": [base64.b64encode(image).decode()]}]})
    content = (answer.get("message") or {}).get("content", "")
    words = re.findall(r"[A-Z0-9]+", content.upper())
    if not all(word in words for word in PICTURE_TEXT.split()):
        raise CheckFailed(f"{model} read {content[:200]!r}, expected {PICTURE_TEXT!r}")
    return f"{model} read {content.strip()[:60]!r}"


def loaded(url: str) -> str:
    models = call(url, "/api/ps").get("models", [])
    if not models:
        return "no model loaded"
    return ", ".join(f"{model['name']} size_vram {model.get('size_vram', 0) // gpu.MIB} MiB" for model in models)


def log_sizes(logs: Path) -> str:
    sizes = {path.name: path.stat().st_size for path in sorted(logs.glob("*.log"))} if logs.is_dir() else {}
    return json.dumps(sizes)


def new_log_text(logs: Path, since: Path) -> str:
    try:
        before = json.loads(since.read_text())
    except (OSError, ValueError) as error:
        raise CheckFailed(f"can't read the log sizes taken before the step: {error}") from error
    text = ""
    for path in sorted(logs.glob("*.log")) if logs.is_dir() else []:
        with open(path, "rb") as log:
            log.seek(before.get(path.name, 0))
            text += log.read().decode(errors="replace")
    return text


def layers_logged(text: str) -> list[tuple[int, int]]:
    return [(int(on_card), int(total)) for on_card, total in OFFLOAD_LINE.findall(text)]


def described_layers(on_card: int, total: int) -> str:
    if on_card >= total:
        return f"{on_card}/{total} layers on the card"
    if on_card == 0:
        return f"0/{total} layers on the card, all on the CPU"
    return f"{on_card}/{total} layers on the card and {total - on_card} on the CPU"


def where_layers_ran(logs: Path | None, since: Path | None) -> str:
    loads = layers_logged(new_log_text(logs, since)) if logs and since else []
    return " then ".join(described_layers(*load) for load in dict.fromkeys(loads)) or "where its layers ran is not known"


def why_not_all_fitted(engine_log: Path | None, model: str) -> str:
    text = engine_log.read_text(errors="replace") if engine_log and engine_log.exists() else ""
    told = [line for line, name in NO_ROOM_LINE.findall(text) if name.casefold() == model.casefold()]
    return f"the engine said: {told[-1]}" if told else "the engine's log gives no reason"


def outside_the_card_mb(numbers: Path) -> int:
    try:
        measured = json.loads(numbers.read_text())
        return measured["model_mb"] - measured["card_mb"]
    except (OSError, ValueError, KeyError) as error:
        raise CheckFailed(f"can't read the sizes of the model and the card: {error}") from error


def offload(logs: Path, since: Path, expect: str, numbers: Path | None = None, engine_log: Path | None = None,
            model: str = "") -> str:
    text = new_log_text(logs, since)
    loads = layers_logged(text)
    if not loads:
        raise CheckFailed("the log did not tell where the model ran: the runtime logged no 'offloaded N/M layers to GPU' "
                          "line for this step, which is not the same as running on the CPU")
    described = ", ".join(f"{on_card}/{total} layers on the card" for on_card, total in loads)
    if expect in (ON_THE_CARD, SPLIT) and not all(on_card > 0 for on_card, _ in loads):
        raise CheckFailed(f"{described}: the model ran on the CPU, not on the card")
    if expect == ON_THE_CARD and any(on_card < total for on_card, total in loads):
        raise RanPartly(f"{described}, the rest on the CPU, so this step does not show the card's own speed; "
                        f"{why_not_all_fitted(engine_log, model)}")
    if expect == ON_THE_CPU and any(on_card > 0 for on_card, _ in loads):
        raise CheckFailed(f"{described}: num_gpu 0 still put layers on the card")
    if expect == SPLIT and any(on_card >= total for on_card, total in loads):
        in_ram_mb = round(sum(map(float, CPU_BUFFER_LINE.findall(text))))
        if in_ram_mb < outside_the_card_mb(numbers):
            raise CheckFailed(f"{described} and only {in_ram_mb} MiB in normal memory: the model is bigger than the card, so "
                              "this is no split the runtime made")
        return f"{described}, {in_ram_mb} MiB of the model in normal memory"
    return described


def wsl_card() -> str:
    cards = wsl.cards()
    if not cards:
        raise CheckFailed("rocminfo shows no AMD gfx target")
    card = next((card for card in cards if card.target in ROCM_BUILD_TARGETS), cards[0])
    left_out = ", ".join(f"{other.name} ({other.target})" for other in wsl.fitted_cards() if other not in cards)
    shown = wsl.card_choice().get(wsl.SHOWN_CARDS, NO_CARD_CHOICE)
    return (f"{card.target} {shown} {card.name}, {card.total_mb} MiB"
            f"{f'; integrated graphics left out: {left_out}' if left_out else ''}")


def recognise(config_file: Path) -> str:
    config, machine = replace(load_config(str(config_file)), gpu_backend=AUTO_BACKEND), Machine(root=wsl.ROOT)
    backend = resolve_backend(config, machine)
    if backend.name != ROCM:
        raise CheckFailed(f"left to itself the engine picks {backend.name} ({backend.reason})")
    return f"{backend.reason}; {read_hardware(config, backend, machine).advice}"


def numbers_in(folder: Path) -> str:
    found = {path.stem: json.loads(path.read_text()) for path in sorted(folder.glob("*.json"))}
    return json.dumps(found)


def json_report(report: Path, measured: str) -> dict:
    described = {"steps": [], "versions": {}, "measured": json.loads(measured or "{}")}
    title, *lines = report.read_text().splitlines()
    described["checked_at"] = title.rpartition(", ")[2]
    for line in lines:
        if step := REPORT_STEP_LINE.fullmatch(line):
            described["steps"].append(dict(zip(("status", "step", "detail"), step.groups())))
        elif value := REPORT_VALUE_LINE.fullmatch(line):
            described["versions"][value.group(1)] = value.group(2)
        elif line.startswith("machine: "):
            described["machine"] = line.partition(": ")[2]
        elif line.startswith("result: "):
            result, _, reason = line.partition(": ")[2].partition(" (")
            described.update(result=result, reason=reason.removesuffix(")"))
    return described


def card_memory(backend: str) -> str:
    memory = gpu.card_memory(backend)
    if memory is None:
        return "card memory not readable"
    return f"{memory.free_mb} MiB free of {memory.total_mb} MiB ({memory.source})"


def parser() -> argparse.ArgumentParser:
    commands = argparse.ArgumentParser(description="Steps of tools/amd-check.sh, each printing one line")
    steps = commands.add_subparsers(dest="step", required=True)
    steps.add_parser("free-port")
    digest = steps.add_parser("published-digest")
    digest.add_argument("release_file", type=Path)
    digest.add_argument("asset")
    steps.add_parser("pinned-digest").add_argument("platform")
    unpacking = steps.add_parser("unpack")
    unpacking.add_argument("archive", type=Path)
    unpacking.add_argument("folder", type=Path)
    config = steps.add_parser("write-config")
    for name in ("out", "work", "store"):
        config.add_argument(f"--{name}", type=Path, required=True)
    config.add_argument("--port", type=int, required=True)
    config.add_argument("--backend", required=True, choices=("rocm", "vulkan"))
    config.add_argument("--runner", required=True)
    config.add_argument("--library", action="append", default=[])
    steps.add_parser("wsl-card")
    steps.add_parser("recognise").add_argument("config", type=Path)
    steps.add_parser("numbers").add_argument("folder", type=Path)
    machine_report = steps.add_parser("json-report")
    machine_report.add_argument("report", type=Path)
    machine_report.add_argument("out", type=Path)
    machine_report.add_argument("--measured", default="")
    for name in ("wait", "pull", "chat", "embed", "picture", "loaded", "speed", "tune", "big-model"):
        step = steps.add_parser(name)
        step.add_argument("--url", required=True)
        if name not in ("wait", "loaded"):
            step.add_argument("--model", required=True)
        if name in ("speed", "tune", "big-model"):
            step.add_argument("--numbers", type=Path, required=True)
    steps.choices["wait"].add_argument("--seconds", type=float, default=60)
    for name in ("chat", "speed"):
        steps.choices[name].add_argument("--cpu-only", action="store_true")
    for name in ("--logs", "--since"):
        steps.choices["speed"].add_argument(name, type=Path)
    for name in ("--try-seconds", "--total-seconds"):
        steps.choices["tune"].add_argument(name, type=int, required=True)
    steps.choices["big-model"].add_argument("--backend", required=True)
    steps.choices["picture"].add_argument("--image-out", type=Path, required=True)
    steps.choices["pull"].add_argument("--pause-seconds", type=float, required=True)
    sizing = steps.add_parser("estimate")
    sizing.add_argument("--release-url", required=True)
    sizing.add_argument("--asset", default="")
    sizing.add_argument("models", nargs="+")
    room = steps.add_parser("space")
    for name in ("--need", "--need-beyond-kept"):
        room.add_argument(name, nargs=2, action="append", default=[], metavar=("MB", "FOLDER"))
    progress = steps.add_parser("progress")
    progress.add_argument("label")
    progress.add_argument("folder", type=Path)
    memory = steps.add_parser("card-memory")
    memory.add_argument("--backend", required=True)
    sizes = steps.add_parser("log-sizes")
    sizes.add_argument("--logs", type=Path, required=True)
    layers = steps.add_parser("offload")
    layers.add_argument("--logs", type=Path, required=True)
    layers.add_argument("--since", type=Path, required=True)
    layers.add_argument("--expect", required=True, choices=(ON_THE_CARD, ON_THE_CPU, SPLIT))
    layers.add_argument("--numbers", type=Path)
    layers.add_argument("--engine-log", type=Path)
    layers.add_argument("--model", default="")
    return commands


def run(arguments: argparse.Namespace) -> str:
    step = arguments.step
    if step == "free-port":
        return str(free_port())
    if step == "published-digest":
        return published_digest(arguments.release_file, arguments.asset)
    if step == "pinned-digest":
        return ReleaseInfo.read().sha256.get(arguments.platform, "")
    if step == "unpack":
        unpack(arguments.archive, arguments.folder)
        return str(arguments.folder)
    if step == "write-config":
        settings = write_config(arguments.out, arguments.port, arguments.work, arguments.store, arguments.backend,
                                arguments.runner, arguments.library)
        return f"{arguments.out} (listen {settings['listen']}, vram_budget_mb {settings['vram_budget_mb']})"
    if step == "wait":
        return wait_for_engine(arguments.url, arguments.seconds)
    if step == "pull":
        return pull(arguments.url, arguments.model, arguments.pause_seconds)
    if step == "chat":
        return chat(arguments.url, arguments.model, arguments.cpu_only)
    if step == "embed":
        return embed(arguments.url, arguments.model)
    if step == "picture":
        return picture(arguments.url, arguments.model, arguments.image_out)
    if step == "loaded":
        return loaded(arguments.url)
    if step == "estimate":
        return estimate(arguments.release_url, arguments.asset, arguments.models)
    if step == "space":
        needs = [(int(mb), Path(folder)) for mb, folder in arguments.need]
        needs += [(max(int(mb) - kept_mb(Path(path)), 0), Path(path)) for mb, path in arguments.need_beyond_kept]
        return space([need for need in needs if need[0]])
    if step == "progress":
        return show_progress(arguments.label, arguments.folder)
    if step == "log-sizes":
        return log_sizes(arguments.logs)
    if step == "offload":
        return offload(arguments.logs, arguments.since, arguments.expect, arguments.numbers, arguments.engine_log, arguments.model)
    if step == "speed":
        return speed(arguments.url, arguments.model, arguments.cpu_only, arguments.numbers, arguments.logs, arguments.since)
    if step == "tune":
        return tune(arguments.url, arguments.model, arguments.try_seconds, arguments.total_seconds, arguments.numbers)
    if step == "big-model":
        return big_model(arguments.url, arguments.model, arguments.backend, arguments.numbers)
    if step == "wsl-card":
        return wsl_card()
    if step == "recognise":
        return recognise(arguments.config)
    if step == "numbers":
        return numbers_in(arguments.folder)
    if step == "json-report":
        beside = arguments.out.with_name(arguments.out.name + ".part")
        beside.write_text(json.dumps(json_report(arguments.report, arguments.measured), indent=2) + "\n")
        beside.replace(arguments.out)
        return str(arguments.out)
    return card_memory(arguments.backend)


def main(argv: list[str] | None = None) -> int:
    try:
        print(run(parser().parse_args(argv)))
    except CheckFailed as error:
        print(error)
        return 1
    except RanPartly as partly:
        print(partly)
        return PARTLY_STATUS
    return 0


if __name__ == "__main__":
    sys.exit(main())
