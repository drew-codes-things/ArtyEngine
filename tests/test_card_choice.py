import pytest

from arty_engine import store
from arty_engine.gpu import Card, GpuMemory
from engine_harness import RunningEngine, http_json

BIG, SMALL = "GPU-aaaa-1111", "GPU-bbbb-2222"


@pytest.fixture(autouse=True)
def folders_that_need_no_sync(monkeypatch):
    monkeypatch.setattr(store, "sync_folder", lambda folder: None)


def a_card(card_id, name, total_mb, used_mb=0):
    return Card(card_id, name, GpuMemory(total_mb=total_mb, used_mb=used_mb))


def two_cards():
    return [a_card(BIG, "Big Card", 24576), a_card(SMALL, "Small Card", 12288, 288)]


def test_the_status_api_lists_every_card_with_its_id_name_and_memory(tmp_path):
    running = RunningEngine(tmp_path, {})
    running.engine.pool.cards = lambda: [*two_cards(), Card("", "Unreadable Card", None)]
    try:
        assert http_json(f"{running.url}/api/status")["cards"] == [
            {"id": BIG, "name": "Big Card", "free_mb": 24576, "total_mb": 24576},
            {"id": SMALL, "name": "Small Card", "free_mb": 12000, "total_mb": 12288},
            {"id": None, "name": "Unreadable Card", "free_mb": None, "total_mb": None}]
    finally:
        running.close()
