import re
from pathlib import Path

import pytest

from arty_engine.cli import COMMANDS

REPO = Path(__file__).resolve().parents[1]
PAGES = [REPO / "README.md", *sorted((REPO / "docs").glob("*.md"))]
NOT_INSTALLED_COMMAND = re.compile(rf"\barty-engine\s(?:{'|'.join(COMMANDS)})\b")
SAID_COMMAND = re.compile(rf"(?<!prog=\"){NOT_INSTALLED_COMMAND.pattern}")
SHELL_BLOCK = re.compile(r"^ *```bash\n(.*?)^ *```", re.MULTILINE | re.DOTALL)


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_every_command_on_a_page_runs_from_a_fresh_copy(page):
    text = page.read_text()
    assert NOT_INSTALLED_COMMAND.findall(text) == [] and "arty-engine[" not in text
    assert [line for block in SHELL_BLOCK.findall(text) for line in block.splitlines() if re.match(r"\s*python ", line)] == []


def test_no_message_of_the_engine_tells_to_run_a_command_a_fresh_copy_lacks():
    named = {path.name: SAID_COMMAND.findall(path.read_text()) for path in (REPO / "arty_engine").glob("*.py")}
    assert {name: found for name, found in named.items() if found} == {}


@pytest.mark.parametrize("page", ["README.md", "docs/install.md", "docs/any-program.md"])
def test_the_install_pages_name_the_library_the_runtime_needs(page):
    assert re.search(r"apt install [\w ]*\blibgomp1\b", (REPO / page).read_text())


@pytest.mark.parametrize("page", ["README.md", "docs/install.md"])
def test_the_first_question_waits_for_the_service_to_listen(page):
    after_start = (REPO / page).read_text().split("sudo systemctl enable --now arty-engine\n")[1]
    assert "--retry-connrefused" in after_start.splitlines()[0]


def test_the_page_for_any_program_says_how_to_stop_and_remove_the_engine():
    page = (REPO / "docs" / "any-program.md").read_text()
    assert "Ctrl+C" in page and "rm -r ~/arty-engine\n" in page


def test_the_amd_check_page_names_the_models_before_it_starts_the_check():
    block = next(block for block in SHELL_BLOCK.findall((REPO / "docs" / "amd-check.md").read_text()) if "--dry-run" in block)
    before_the_check = block.split("tools/amd-check.sh")[0]
    assert all(f"export AMD_CHECK_{kind}_MODEL=hf.co/" in before_the_check for kind in ("CHAT", "EMBED", "VISION"))
