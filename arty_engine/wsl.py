import os
import re
import shutil
import signal
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from . import system

ROOT = Path("/")
DXG_DEVICE = "dev/dxg"
KFD_DEVICE = "dev/kfd"
ROCM, CUDA = "rocm", "cuda"
LABEL = "AMD card through WSL"
ROCMINFO = "rocminfo"
ROCM_FOLDER_VARIABLE, USUAL_ROCM_FOLDER = "ROCM_PATH", "/opt/rocm"
TOOL_TIMEOUT_SECONDS = 20
KIB_PER_MIB = 1024
LIBRARY_PATH = "LD_LIBRARY_PATH"
SHOWN_CARDS = "ROCR_VISIBLE_DEVICES"
CARD_CHOICE_VARIABLES = (SHOWN_CARDS, "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
INTEGRATED_TARGETS = frozenset({
    "gfx902", "gfx909", "gfx90c", "gfx1013", "gfx1033", "gfx1035", "gfx1036", "gfx1037", "gfx1103", "gfx1150", "gfx1151",
    "gfx1152", "gfx1153",
})
AGENT_HEADING = re.compile(r"^Agent \d+ *$", re.M)
GFX_TARGET = re.compile(r"gfx[0-9a-f]+")
CARD_ID = re.compile(r"GPU-(?!0{16})[0-9a-f]{16}")
GLOBAL_POOL = re.compile(r"^ *Segment: *GLOBAL.*\n *Size: *(\d+)", re.M)


@dataclass(frozen=True)
class WslCard:
    number: int
    target: str
    name: str
    total_mb: int
    is_integrated: bool = False
    id: str = ""

    @property
    def label(self) -> str:
        return f"{self.name} ({LABEL})"


def is_wsl(root: Path | None = None) -> bool:
    folder = root or ROOT
    return (folder / DXG_DEVICE).exists() and not (folder / KFD_DEVICE).exists()


def output_of(command) -> str | None:
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace",
                                   start_new_session=True)
    except OSError:
        return None
    try:
        output, _ = process.communicate(timeout=TOOL_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.stdout.close()
        return None
    return output if process.returncode == 0 else None


def rocminfo_program() -> str:
    rocm_folder = os.environ.get(ROCM_FOLDER_VARIABLE) or USUAL_ROCM_FOLDER
    return shutil.which(ROCMINFO) or shutil.which(ROCMINFO, path=f"{rocm_folder}/bin") or ROCMINFO


def field_of(agent: str, name: str) -> str:
    found = re.search(rf"^ *{name}:[ \t]*(.*?)[ \t]*$", agent, re.M)
    return found.group(1) if found else ""


def cards_in(listing: str) -> list[WslCard]:
    agents = [agent for agent in AGENT_HEADING.split(listing)[1:] if field_of(agent, "Device Type") == "GPU"]
    cards = []
    for number, agent in enumerate(agents):
        target, card_id = field_of(agent, "Name"), field_of(agent, "Uuid")
        if not GFX_TARGET.fullmatch(target):
            continue
        cards.append(WslCard(number=number, target=target, name=field_of(agent, "Marketing Name") or f"AMD {target}",
                             total_mb=max(map(int, GLOBAL_POOL.findall(agent)), default=0) // KIB_PER_MIB,
                             is_integrated="APU" in field_of(agent, "Memory Properties") or target in INTEGRATED_TARGETS,
                             id=card_id if CARD_ID.fullmatch(card_id) else ""))
    return cards


@lru_cache(maxsize=1)
def fitted_cards() -> tuple[WslCard, ...]:
    return tuple(cards_in(output_of((rocminfo_program(),)) or ""))


def cards(root: Path | None = None) -> list[WslCard]:
    if not is_wsl(root):
        return []
    fitted = fitted_cards()
    return [card for card in fitted if not card.is_integrated] or list(fitted)


def reaches_the_card(backend_name: str) -> bool:
    return backend_name != CUDA and is_wsl() and (backend_name == ROCM or bool(cards()))


def card_choice() -> dict[str, str]:
    used = cards()
    if len(used) == len(fitted_cards()) or any(name in os.environ for name in CARD_CHOICE_VARIABLES):
        return {}
    return {SHOWN_CARDS: ",".join(str(card.number) for card in used)}


def runtime_environment(folders: list[str], backend_name: str) -> dict[str, str]:
    if not reaches_the_card(backend_name):
        return {**os.environ, system.current().library_path_variable: ":".join(folders)}
    given = [folder for folder in os.environ.get(LIBRARY_PATH, "").split(":") if folder]
    return {**os.environ, **card_choice(), LIBRARY_PATH: ":".join([*given, *folders])}
