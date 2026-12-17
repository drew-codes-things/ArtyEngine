import json
from pathlib import Path

import pytest

from arty_engine import toolcalls
from schema_check import accepts_call, fits, sample, tool_schemas, wrong_value

TOOLS = json.loads((Path(__file__).parent / "fixtures" / "brain_tools.json").read_text())
TOOL_NAMES = [tool["function"]["name"] for tool in TOOLS]
TIGHT = toolcalls.tighten_tools(TOOLS)


def call_text(name, arguments) -> str:
    return json.dumps({"name": name, "arguments": arguments})


def schema_of(name) -> dict:
    return tool_schemas(TIGHT)[name]


def declares_properties(name) -> bool:
    return bool(tool_schemas(TOOLS)[name].get("properties"))


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_the_shipped_samples_fit_the_original_schema(name):
    original = tool_schemas(TOOLS)[name]
    assert fits(original, sample(original)) and fits(original, sample(original, everything=True))


@pytest.mark.parametrize("name", TOOL_NAMES)
@pytest.mark.parametrize("everything", [False, True])
def test_a_valid_call_to_each_tool_is_accepted(name, everything):
    assert accepts_call(TIGHT, call_text(name, sample(tool_schemas(TOOLS)[name], everything)))


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_a_call_with_an_argument_the_tool_does_not_declare_is_rejected_when_it_declares_arguments(name):
    arguments = {**sample(schema_of(name)), "invented_argument": 1}
    assert accepts_call(TIGHT, call_text(name, arguments)) is not declares_properties(name)


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_a_call_missing_a_required_argument_is_rejected(name):
    required = schema_of(name).get("required", [])
    if not required:
        pytest.skip("the tool has no required arguments")
    for missing in required:
        arguments = {key: value for key, value in sample(schema_of(name)).items() if key != missing}
        assert not accepts_call(TIGHT, call_text(name, arguments))


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_a_call_with_a_wrongly_typed_argument_is_rejected(name):
    properties = schema_of(name)["properties"]
    if not properties:
        pytest.skip("the tool takes no arguments")
    for broken, schema in properties.items():
        arguments = {**sample(schema_of(name)), broken: wrong_value(schema)}
        assert not accepts_call(TIGHT, call_text(name, arguments))


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_a_call_to_a_tool_that_was_not_given_is_rejected(name):
    assert not accepts_call(TIGHT, call_text(name + "_x", sample(schema_of(name))))


@pytest.mark.parametrize("text", ['{"name": "calculate", "arguments": {', "not json", "[]", '{"name": "calculate"}'])
def test_text_that_is_not_a_call_is_rejected(text):
    assert not accepts_call(TIGHT, text)


def test_the_original_tools_are_not_changed():
    before = json.dumps(TOOLS)
    toolcalls.tighten_tools(TOOLS)
    assert json.dumps(TOOLS) == before


def test_a_tool_without_parameters_is_left_as_it_is(caplog):
    tool = {"type": "function", "function": {"name": "ping"}}
    assert toolcalls.tighten_tools([tool]) == [tool]
    assert caplog.text == ""


@pytest.mark.parametrize("parameters", [
    {"type": "object"},
    {"type": "object", "properties": {}},
    {"type": "object", "properties": {"a": {"type": "object"}, "b": {"anyOf": [{"type": "object"}, {"type": "string"}]}}},
])
def test_an_object_that_declares_no_properties_stays_open(parameters):
    tool = {"type": "function", "function": {"name": "free", "parameters": parameters}}
    tools = toolcalls.tighten_tools([tool])
    assert accepts_call(tools, call_text("free", {}))
    assert accepts_call(tools, call_text("free", {"a": {"x": 1}}))


def test_alternatives_are_passed_through_untouched():
    alternatives = {"anyOf": [{"type": "object", "properties": {"a": {"type": "string"}}}, {"type": "null"}]}
    tool = {"type": "function", "function": {"name": "alt", "parameters": {
        "type": "object", "properties": {"choice": alternatives}}}}
    assert toolcalls.tighten_tools([tool])[0]["function"]["parameters"]["properties"]["choice"] == alternatives


def test_an_enum_argument_only_takes_its_values():
    tool = {"type": "function", "function": {"name": "pick", "parameters": {
        "type": "object", "properties": {"unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["unit"]}}}
    tools = toolcalls.tighten_tools([tool])
    assert accepts_call(tools, call_text("pick", {"unit": "c"}))
    assert not accepts_call(tools, call_text("pick", {"unit": "k"}))


def test_nested_objects_are_closed_too():
    tool = {"type": "function", "function": {"name": "nest", "parameters": {
        "type": "object", "properties": {"inner": {"type": "object", "properties": {"a": {"type": "integer"}}}}}}}
    tools = toolcalls.tighten_tools([tool])
    assert accepts_call(tools, call_text("nest", {"inner": {"a": 1}}))
    assert not accepts_call(tools, call_text("nest", {"inner": {"b": 1}}))


def test_an_open_object_the_author_asked_for_stays_open():
    tool = {"type": "function", "function": {"name": "free", "parameters": {
        "type": "object", "properties": {}, "additionalProperties": True}}}
    assert accepts_call(toolcalls.tighten_tools([tool]), call_text("free", {"anything": 1}))


INEXPRESSIBLE = {
    "reference": {"type": "object", "properties": {"a": {"$ref": "#/$defs/a"}}, "$defs": {"a": {"type": "string"}}},
    "all of": {"type": "object", "properties": {}, "allOf": [{"type": "object"}]},
    "untyped property": {"type": "object", "properties": {"a": {}}},
    "required but undeclared": {"type": "object", "properties": {}, "required": ["a"]},
    "bad type": {"type": "object", "properties": {"a": {"type": "text"}}},
    "empty enum": {"type": "object", "properties": {"a": {"type": "string", "enum": []}}},
    "root not an object": {"type": "array", "items": {"type": "string"}},
    "empty schema": {},
}


@pytest.mark.parametrize("label", sorted(INEXPRESSIBLE))
def test_a_schema_that_cannot_be_expressed_is_left_alone_and_logged(label, caplog):
    tool = {"type": "function", "function": {"name": "odd", "parameters": INEXPRESSIBLE[label]}}
    with caplog.at_level("WARNING", logger="arty-engine.toolcalls"):
        assert toolcalls.tighten_tools([tool]) == [tool]
    assert "odd" in caplog.text and "unconstrained" in caplog.text


def test_one_odd_tool_does_not_stop_the_others_being_tightened(caplog):
    odd = {"type": "function", "function": {"name": "odd", "parameters": {}}}
    tools = toolcalls.tighten_tools([odd, TOOLS[0]])
    assert tools[0] == odd and tools[1]["function"]["parameters"].get("additionalProperties") is False


def test_a_repeated_tool_name_is_left_alone(caplog):
    tools = [TOOLS[0], TOOLS[0]]
    assert toolcalls.tighten_tools(tools) == tools


@pytest.mark.parametrize("junk", ["text", 3, None, {}, {"type": "function"}, {"type": "function", "function": "x"}])
def test_a_malformed_tool_entry_never_raises(junk):
    assert toolcalls.tighten_tools([junk]) == [junk]


def test_a_body_without_tools_is_returned_as_it_is():
    body = {"messages": []}
    assert toolcalls.constrain_body(body) is body
    assert toolcalls.constrain_body({"tools": []}) == {"tools": []}


def test_the_body_keeps_every_other_field():
    body = {"messages": [1], "stream": True, "tool_choice": "required", "tools": TOOLS[:1]}
    shaped = toolcalls.constrain_body(body)
    assert {key: value for key, value in shaped.items() if key != "tools"} == {key: value for key, value in body.items() if key != "tools"}
    assert shaped["tools"] == toolcalls.tighten_tools(TOOLS[:1])


BOUNDED_TOOL = {"type": "function", "function": {"name": "bounded", "parameters": {
    "type": "object", "required": ["count", "code", "tags"], "properties": {
        "count": {"type": "integer", "minimum": 1, "maximum": 5},
        "code": {"type": "string", "pattern": "^[a-z]+$", "minLength": 2},
        "tags": {"type": "array", "minItems": 1, "items": {"type": "string", "enum": ["a", "b"]}}}}}}
GOOD_BOUNDED = {"count": 3, "code": "ab", "tags": ["a", "b"]}


def test_the_oracle_treats_a_missing_additional_properties_as_open():
    original = tool_schemas([BOUNDED_TOOL])["bounded"]
    assert fits(original, {**GOOD_BOUNDED, "extra": 1})
    assert not fits(toolcalls.tighten_tools([BOUNDED_TOOL])[0]["function"]["parameters"], {**GOOD_BOUNDED, "extra": 1})


@pytest.mark.parametrize("arguments", [
    GOOD_BOUNDED,
    {**GOOD_BOUNDED, "count": 1},
    {**GOOD_BOUNDED, "count": 5, "code": "zz"},
])
def test_a_call_inside_every_bound_is_accepted(arguments):
    assert accepts_call(toolcalls.tighten_tools([BOUNDED_TOOL]), call_text("bounded", arguments))


@pytest.mark.parametrize("arguments", [
    {**GOOD_BOUNDED, "count": 0},
    {**GOOD_BOUNDED, "count": 6},
    {**GOOD_BOUNDED, "count": True},
    {**GOOD_BOUNDED, "code": "a"},
    {**GOOD_BOUNDED, "code": "AB"},
    {**GOOD_BOUNDED, "tags": []},
    {**GOOD_BOUNDED, "tags": ["c"]},
    {**GOOD_BOUNDED, "tags": "a"},
])
def test_a_call_outside_a_bound_is_rejected(arguments):
    assert not accepts_call(toolcalls.tighten_tools([BOUNDED_TOOL]), call_text("bounded", arguments))
