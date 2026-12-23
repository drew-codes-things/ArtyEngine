import json

import pytest

from arty_engine import cli
from test_tuning import OTHER, running

__all__ = ["running"]
pytestmark = pytest.mark.time_limit(120)


def test_the_command_prints_what_was_tried_and_what_was_saved(running, capsys):
    assert cli.run(["tune", OTHER, "--engine", running.url]) == 0
    printed = capsys.readouterr().out
    assert "saved: batch 2048, ubatch 2048" in printed and "current settings: prompt 100.0 tokens/s" in printed
    assert "expert_cache: not tried" in printed and "result file: " in printed
    assert cli.run(["tune", OTHER, "--engine", running.url, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["recorded"]


def test_the_command_says_why_nothing_was_tuned(running, capsys):
    assert cli.run(["tune", "gone", "--engine", running.url]) == 1
    assert "not tuned: model 'gone' not found" in capsys.readouterr().err
