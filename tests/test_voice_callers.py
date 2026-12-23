import json
import urllib.request

import pytest

from arty_engine.callers import VoiceCallers
from arty_engine.config import Config
from engine_harness import RunningEngine

OWNER_KEY = "test-owner-key"
CHAT_REPLY = {"json": {"choices": [{"message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}]}}


def key_file(tmp_path, text: str = f"{OWNER_KEY}\n", mode: int = 0o600) -> str:
    path = tmp_path / "owner.key"
    path.write_text(text)
    path.chmod(mode)
    return str(path)


def kind_taken(tmp_path, headers: dict, path: str = "/api/chat", asked: str = "voice", **settings) -> str:
    engine = RunningEngine(tmp_path, {"/v1/chat/completions": CHAT_REPLY}, **settings)
    kinds = []
    enter = engine.engine.turns.enter
    engine.engine.turns.enter = lambda turn, lane: (kinds.append(turn.kind), enter(turn, lane))
    body = {"model": "qwen3:14b", "stream": False, "priority": asked, "messages": [{"role": "user", "content": "hi"}]}
    request = urllib.request.Request(f"{engine.url}{path}", data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            assert response.status == 200
    finally:
        engine.close()
    assert len(kinds) == 1
    return kinds[0]


@pytest.mark.parametrize("path", ["/api/chat", "/v1/chat/completions"])
def test_a_voice_claim_of_a_caller_nobody_named_is_background(tmp_path, path):
    assert kind_taken(tmp_path, {}, path) == "background"


@pytest.mark.parametrize("headers, kind", [
    ({"Authorization": f"Bearer {OWNER_KEY}"}, "voice"), ({"Authorization": f"bearer {OWNER_KEY}"}, "voice"),
    ({"Authorization": f"Bearer {OWNER_KEY}", "X-Forwarded-For": "192.0.2.7"}, "voice"),
    ({"Authorization": "Bearer another-key"}, "background"), ({"Authorization": "Bearer "}, "background"),
    ({"Authorization": f"Basic {OWNER_KEY}"}, "background"), ({}, "background"),
], ids=["key", "lower_case_scheme", "key_through_a_proxy", "wrong_key", "empty_key", "other_scheme", "no_key"])
def test_the_owners_key_makes_a_voice_claim_count(tmp_path, headers, kind):
    assert kind_taken(tmp_path, headers, owner_key_file=key_file(tmp_path)) == kind


@pytest.mark.parametrize("text, mode", [(f"{OWNER_KEY}\n", 0o644), ("\n", 0o600), (None, 0o600)],
                         ids=["readable_by_others", "empty", "missing"])
def test_a_key_file_that_can_not_be_trusted_lets_nobody_claim_voice(tmp_path, text, mode):
    path = str(tmp_path / "missing.key") if text is None else key_file(tmp_path, text, mode)
    assert not VoiceCallers([], path).allow("127.0.0.1", False, f"Bearer {OWNER_KEY}")
    assert not VoiceCallers([], path).allow("127.0.0.1", False, "Bearer ")


@pytest.mark.parametrize("callers, headers, kind", [
    (["127.0.0.1"], {}, "voice"), (["127.0.0.0/8"], {}, "voice"), (["192.0.2.7"], {}, "background"),
    (["127.0.0.1"], {"X-Forwarded-For": "192.0.2.7"}, "background"),
], ids=["address", "network", "another_address", "through_a_proxy"])
def test_a_caller_the_settings_name_may_claim_voice(tmp_path, callers, headers, kind):
    assert kind_taken(tmp_path, headers, voice_callers=callers) == kind


@pytest.mark.parametrize("asked", ["chat", "background"])
def test_other_kinds_need_no_permission(tmp_path, asked):
    assert kind_taken(tmp_path, {}, asked=asked) == asked


def test_an_address_written_for_both_protocols_is_the_same_caller():
    assert VoiceCallers(["192.0.2.7"], "").allow("::ffff:192.0.2.7", False, None)
    assert VoiceCallers(["fe80::/10"], "").allow("fe80::1%eth0", False, None)


@pytest.mark.parametrize("settings", [{"voice_callers": "127.0.0.1"}, {"voice_callers": ["kitchen"]}, {"voice_callers": [1]},
                                      {"voice_callers": ["192.0.2.7/24"]}, {"owner_key_file": 1}])
def test_wrong_voice_settings_are_refused(settings):
    with pytest.raises(ValueError):
        Config(**settings)
