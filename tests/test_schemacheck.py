import json
from pathlib import Path

import pytest

from arty_engine.schemacheck import Unsupported, fits
from schema_check import accepts_call, sample, tool_schemas, wrong_value

TOOLS = json.loads((Path(__file__).parent / "fixtures" / "brain_tools.json").read_text())
TOOL_NAMES = [tool["function"]["name"] for tool in TOOLS]


def call_text(name, arguments) -> str:
    return json.dumps({"name": name, "arguments": arguments})


def schema_of(name) -> dict:
    return tool_schemas(TOOLS)[name]


@pytest.mark.parametrize("name", TOOL_NAMES)
@pytest.mark.parametrize("everything", [False, True])
def test_a_valid_call_to_each_tool_is_accepted(name, everything):
    assert accepts_call(TOOLS, call_text(name, sample(schema_of(name), everything)))


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_a_call_missing_a_required_argument_is_rejected(name):
    required = schema_of(name).get("required", [])
    if not required:
        pytest.skip("the tool has no required arguments")
    for missing in required:
        arguments = {key: value for key, value in sample(schema_of(name)).items() if key != missing}
        assert not accepts_call(TOOLS, call_text(name, arguments))


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_a_call_with_a_wrongly_typed_argument_is_rejected(name):
    properties = schema_of(name).get("properties", {})
    if not properties:
        pytest.skip("the tool takes no arguments")
    for broken, schema in properties.items():
        arguments = {**sample(schema_of(name)), broken: wrong_value(schema)}
        assert not accepts_call(TOOLS, call_text(name, arguments))


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_a_call_to_a_tool_that_was_not_given_is_rejected(name):
    assert not accepts_call(TOOLS, call_text(name + "_x", sample(schema_of(name))))


@pytest.mark.parametrize("text", ['{"name": "calculate", "arguments": {', "not json", "[]", '{"name": "calculate"}'])
def test_text_that_is_not_a_call_is_rejected(text):
    assert not accepts_call(TOOLS, text)


BOUNDED = {"type": "object", "required": ["count", "code", "tags"], "properties": {
    "count": {"type": "integer", "minimum": 1, "maximum": 5},
    "code": {"type": "string", "pattern": "^[a-z]+$", "minLength": 2},
    "tags": {"type": "array", "minItems": 1, "items": {"type": "string", "enum": ["a", "b"]}}}}
GOOD = {"count": 3, "code": "ab", "tags": ["a", "b"]}


@pytest.mark.parametrize("arguments", [GOOD, {**GOOD, "count": 1}, {**GOOD, "count": 5, "code": "zz"}])
def test_a_value_inside_every_bound_fits(arguments):
    assert fits(BOUNDED, arguments)


@pytest.mark.parametrize("arguments", [
    {**GOOD, "count": 0}, {**GOOD, "count": 6}, {**GOOD, "count": True}, {**GOOD, "code": "a"}, {**GOOD, "code": "AB"},
    {**GOOD, "tags": []}, {**GOOD, "tags": ["c"]}, {**GOOD, "tags": "a"},
])
def test_a_value_outside_a_bound_does_not_fit(arguments):
    assert not fits(BOUNDED, arguments)


def test_a_missing_additional_properties_means_open():
    assert fits(BOUNDED, {**GOOD, "extra": 1})
    assert not fits({**BOUNDED, "additionalProperties": False}, {**GOOD, "extra": 1})


def test_a_bare_object_allows_any_keys():
    assert fits({"type": "object"}, {"a": 1})
    assert fits({"type": "object", "properties": {}}, {"a": 1})


def test_a_type_list_allows_null():
    assert fits({"type": ["object", "null"]}, None) and fits({"type": ["object", "null"]}, {})


def test_alternatives_work():
    assert fits({"anyOf": [{"type": "string"}, {"type": "integer"}]}, 3)
    assert not fits({"oneOf": [{"type": "integer"}, {"type": "number"}]}, 3)


@pytest.mark.parametrize("schema", [{"$ref": "#/a"}, {"allOf": []}, {"type": "text"}, {"type": "string", "pattern": "("}, "x"])
def test_a_schema_it_cannot_reason_about_raises(schema):
    with pytest.raises(Unsupported):
        fits(schema, "x")


@pytest.mark.parametrize("value", [1, 1.0, -3.0])
def test_an_integer_schema_accepts_a_whole_number_written_with_a_fraction(value):
    assert fits({"type": "integer"}, value)


def test_an_integer_schema_refuses_a_real_fraction_and_a_boolean():
    assert not fits({"type": "integer"}, 1.5) and not fits({"type": "integer"}, True)


@pytest.mark.parametrize("schema,value", [
    ({"enum": [1, 0]}, True), ({"enum": [1, 0]}, False), ({"const": 1}, True), ({"enum": [True]}, 1), ({"const": False}, 0),
    ({"enum": [[1]]}, [True]),
])
def test_a_boolean_never_matches_a_number_in_an_enum_or_const(schema, value):
    assert not fits(schema, value)


@pytest.mark.parametrize("schema,value", [({"enum": [True, 2]}, True), ({"const": 1}, 1), ({"const": 1}, 1.0), ({"enum": [[True]]}, [True])])
def test_equal_values_still_match_in_an_enum_or_const(schema, value):
    assert fits(schema, value)
