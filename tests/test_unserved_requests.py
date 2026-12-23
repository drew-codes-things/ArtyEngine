import pytest

from arty_engine.capabilities import media_in
from engine_harness import error_of, http_json
from every_model_type import PICTURE_PROJECTOR, PLAIN, PLAIN_TEMPLATE, TENSORS, engine_with_every_type
from fake_store import GO_TEMPLATE, add_model

CHAT_REPLY = {"json": {"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}]}}
REPLIES = {"/v1/chat/completions": CHAT_REPLY, "/apply-template": {"json": {"prompt": "hi"}},
           "/v1/completions": {"json": {"choices": [{"text": "hi"}]}}, "/infill": {"json": {"content": "hi"}},
           "/completion": {"json": {"content": "hi", "stop": True}}, "/v1/responses": {"json": {"output": []}},
           "/v1/messages": {"json": {"content": []}}, "/v1/messages/count_tokens": {"json": {"input_tokens": 1}},
           "/v1/rerank": {"json": {"results": []}},
           "/v1/embeddings": {"json": {"data": [{"index": 0, "embedding": [0.1, 0.2]}]}}}
TOOL = {"type": "function", "function": {"name": "calculate", "parameters": {"type": "object"}}}
UNSHARED_TEMPLATE = GO_TEMPLATE + "{{ .Prompt }}"
HELLO = [{"role": "user", "content": "hello"}]
SOUND = {"type": "input_audio", "input_audio": {"data": "aGk=", "format": "wav"}}
SOUND_PARTS = [SOUND, {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64,aGk="}}, {"type": "audio", "source": {}}]


def saying(*parts) -> list:
    return [{"role": "user", "content": [{"type": "text", "text": "what is this?"}, *parts]}]


IMAGE_URL = saying({"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}})
PICTURE_REQUESTS = [
    ("/api/chat", {"messages": [{"role": "user", "content": "look", "images": ["aGk="]}]}),
    ("/api/generate", {"prompt": "look", "images": ["aGk="]}),
    ("/v1/chat/completions", {"messages": IMAGE_URL}),
    ("/apply-template", {"messages": IMAGE_URL}),
    ("/v1/responses", {"input": saying({"type": "input_image", "image_url": "data:image/png;base64,aGk="})}),
    ("/v1/messages", {"messages": saying({"type": "tool_result", "content": [{"type": "image", "source": {}}]})}),
    ("/v1/messages/count_tokens", {"messages": saying({"type": "image", "source": {}})}),
    ("/completion", {"prompt": {"prompt_string": "look", "multimodal_data": ["aGk="]}}),
]
TOOL_REQUESTS = [("/api/chat", {"messages": HELLO}), ("/v1/chat/completions", {"messages": HELLO}),
                 ("/apply-template", {"messages": HELLO}), ("/v1/responses", {"input": "hello"}), ("/v1/messages", {"messages": HELLO})]
CHAT_REQUESTS = [*TOOL_REQUESTS, ("/api/generate", {"prompt": "hello"}), ("/api/generate", {"prompt": "hello", "raw": True}),
                 ("/v1/completions", {"prompt": "hello"}), ("/completion", {"prompt": "hello"}), ("/infill", {"input_prefix": "a"})]


@pytest.fixture(scope="module")
def unchecked(tmp_path_factory):
    engine = engine_with_every_type(tmp_path_factory.mktemp("unchecked"), REPLIES)
    yield engine
    engine.close()


@pytest.fixture(scope="module")
def checking(tmp_path_factory):
    engine = engine_with_every_type(tmp_path_factory.mktemp("checking"), REPLIES, capability_records=True)
    yield engine
    engine.close()


def refusal(engine, path, model, body) -> str:
    launched = len(engine.launcher.launched)
    status, answer = error_of(lambda: http_json(f"{engine.url}{path}", {"model": model, "stream": False, **body}))
    assert status == 400
    assert len(engine.launcher.launched) == launched
    return answer["error"]["message"] if isinstance(answer["error"], dict) else answer["error"]


def test_media_is_found_at_any_depth_and_odd_shapes_are_passed_over():
    deep = {"type": "image"}
    for _ in range(5000):
        deep = {"type": "tool_result", "content": [deep]}
    assert media_in({"messages": [deep]}) == {"images"}
    assert media_in({"messages": [None, 3, "x", {"type": ["image"], "content": {"type": {}}}], "prompt": [1, 2]}) == set()
    assert media_in({"messages": [{"role": "assistant", "content": [{"type": "tool_use", "input": {"type": "image"}}]}]}) == set()


@pytest.mark.parametrize("path, body", PICTURE_REQUESTS)
def test_pictures_to_a_model_that_reads_none_are_refused_before_a_load(checking, path, body):
    assert "plain:1 does not support images" in refusal(checking, path, "plain:1", body)


@pytest.mark.parametrize("path, body", PICTURE_REQUESTS)
def test_pictures_reach_a_model_that_reads_them(checking, path, body):
    http_json(f"{checking.url}{path}", {"model": "sees:1", "stream": False, **body})


def test_a_model_that_only_hears_gets_no_pictures(checking):
    for path, body in PICTURE_REQUESTS[:3]:
        assert "hears:1 does not support images" in refusal(checking, path, "hears:1", body)


@pytest.mark.parametrize("part", SOUND_PARTS)
def test_sound_reaches_only_a_model_that_hears(checking, part):
    body = {"messages": saying(part)}
    assert "sees:1 does not support audio" in refusal(checking, "/v1/chat/completions", "sees:1", body)
    http_json(f"{checking.url}/v1/chat/completions", {"model": "hears:1", **body})


@pytest.mark.parametrize("path, body", TOOL_REQUESTS)
def test_tools_to_a_model_whose_template_takes_none_are_refused_before_a_load(checking, path, body):
    assert "plain:1 does not support tools" in refusal(checking, path, "plain:1", {**body, "tools": [TOOL]})


@pytest.mark.parametrize("path, body", TOOL_REQUESTS)
def test_tools_reach_a_model_whose_template_takes_them(checking, path, body):
    http_json(f"{checking.url}{path}", {"model": "experts:1", "stream": False, **body, "tools": [TOOL]})


def test_a_model_with_a_separate_tool_template_gets_tools_on_the_engine_s_own_chat_route(checking):
    add_model(checking.engine.store.own_root, "two-templates", "1", {**PLAIN, "tokenizer.chat_template.tool_use": PLAIN_TEMPLATE}, TENSORS)
    http_json(f"{checking.url}/api/chat", {"model": "two-templates:1", "stream": False, "messages": HELLO, "tools": [TOOL]})
    assert checking.upstream_requests()[-1]["body"]["tools"] == [TOOL]


@pytest.mark.parametrize("path, body, choice", [
    ("/v1/chat/completions", {"messages": HELLO}, "none"),
    ("/v1/responses", {"input": "hello"}, "none"),
    ("/v1/messages", {"messages": HELLO}, {"type": "none"}),
])
def test_tools_the_model_may_not_call_are_passed_on(checking, path, body, choice):
    http_json(f"{checking.url}{path}", {"model": "plain:1", **body, "tools": [TOOL], "tool_choice": choice})
    assert checking.upstream_requests()[-1]["body"]["tool_choice"] == choice


@pytest.mark.parametrize("path, body", TOOL_REQUESTS)
def test_an_empty_tools_list_needs_no_tools(checking, path, body):
    http_json(f"{checking.url}{path}", {"model": "plain:1", "stream": False, **body, "tools": []})


@pytest.mark.parametrize("choice", ["auto", "required", {"type": "auto"}, {"type": "function", "function": {"name": "none"}}])
def test_tools_the_model_may_call_are_refused(checking, choice):
    body = {"messages": HELLO, "tools": [TOOL], "tool_choice": choice}
    assert "plain:1 does not support tools" in refusal(checking, "/v1/chat/completions", "plain:1", body)


def test_a_model_with_only_a_stored_template_is_asked_as_before(checking):
    add_model(checking.engine.store.own_root, "stored-only", "1", {**PLAIN, "tokenizer.chat_template": ""}, TENSORS,
              template=UNSHARED_TEMPLATE)
    for asked in ({"tools": [TOOL]}, {"think": True}):
        http_json(f"{checking.url}/api/chat", {"model": "stored-only:1", "stream": False, "messages": HELLO, **asked})
    for path, body in TOOL_REQUESTS:
        http_json(f"{checking.url}{path}", {"model": "stored-only:1", "stream": False, **body, "tools": [TOOL]})


def test_a_model_without_any_template_is_asked_as_before(checking):
    for path, body in TOOL_REQUESTS[1:]:
        http_json(f"{checking.url}{path}", {"model": "bare:1", "stream": False, **body, "tools": [TOOL]})


def test_a_model_whose_template_does_not_think_is_not_asked_to(checking):
    assert "does not support thinking" in refusal(checking, "/api/chat", "plain:1", {"messages": HELLO, "think": True})


def test_a_projector_that_cannot_be_read_refuses_nothing(checking):
    store = checking.engine.store
    add_model(store.own_root, "damaged", "1", PLAIN, TENSORS, projector={**PICTURE_PROJECTOR, "general.name": "damaged"})
    store.get("damaged:1").projector_path.write_bytes(b"not a model file")
    for path, body in [*PICTURE_REQUESTS, ("/v1/chat/completions", {"messages": saying(SOUND)})]:
        http_json(f"{checking.url}{path}", {"model": "damaged:1", "stream": False, **body})


def test_a_projector_that_does_not_say_what_it_handles_gets_sound(checking):
    add_model(checking.engine.store.own_root, "unlabelled", "1", PLAIN, TENSORS, projector={"general.architecture": "clip"})
    http_json(f"{checking.url}/v1/chat/completions", {"model": "unlabelled:1", "messages": saying(SOUND)})


def test_media_in_a_tool_output_counts(checking):
    body = {"input": [{"type": "function_call_output", "call_id": "c1", "output": [{"type": "input_image", "image_url": "x"}]}]}
    assert "plain:1 does not support images" in refusal(checking, "/v1/responses", "plain:1", body)
    http_json(f"{checking.url}/v1/responses", {"model": "sees:1", **body})


def test_pictures_and_sound_together_need_a_model_that_takes_both(checking):
    body = {"messages": saying(SOUND, {"type": "image_url", "image_url": {"url": "x"}})}
    assert "sees:1 does not support audio" in refusal(checking, "/v1/chat/completions", "sees:1", body)
    assert "hears:1 does not support images" in refusal(checking, "/v1/chat/completions", "hears:1", body)
    http_json(f"{checking.url}/v1/chat/completions", {"model": "sees-and-hears:1", **body})


def test_media_of_an_unnamed_kind_needs_a_model_that_takes_either(checking):
    path, body = PICTURE_REQUESTS[-1]
    assert "plain:1 does not support images or audio" in refusal(checking, path, "plain:1", body)
    for model in ("sees:1", "hears:1"):
        http_json(f"{checking.url}{path}", {"model": model, **body})


@pytest.mark.parametrize("model", ["embedder:1", "reranker:1", "speaker:1"])
@pytest.mark.parametrize("path, body", CHAT_REQUESTS)
def test_a_model_that_writes_no_text_is_never_asked_for_any(checking, model, path, body):
    assert f'"{model}" does not support' in refusal(checking, path, model, body)


@pytest.mark.parametrize("path, body", [("/api/embed", {"input": "hello"}), ("/v1/embeddings", {"input": "hello"})])
def test_a_reranker_is_not_asked_for_embeddings(checking, path, body):
    assert '"reranker:1" does not support embeddings' in refusal(checking, path, "reranker:1", body)
    http_json(f"{checking.url}{path}", {"model": "embedder:1", **body})


def test_without_the_setting_requests_go_through_as_before(unchecked):
    engine = unchecked
    http_json(f"{engine.url}/v1/chat/completions", {"model": "plain:1", "messages": IMAGE_URL, "tools": [TOOL]})
    assert engine.upstream_requests()[-1]["body"]["tools"] == [TOOL]
    http_json(f"{engine.url}/api/chat", {"model": "hears:1", "stream": False, **PICTURE_REQUESTS[0][1]})
    http_json(f"{engine.url}/v1/embeddings", {"model": "reranker:1", "input": "hello"})
