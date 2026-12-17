import re

JSON_TYPES = {
    "object": lambda value: isinstance(value, dict),
    "array": lambda value: isinstance(value, list),
    "string": lambda value: isinstance(value, str),
    "integer": lambda value: (isinstance(value, int) and not isinstance(value, bool)) or (isinstance(value, float) and value.is_integer()),
    "number": lambda value: isinstance(value, (int, float)) and not isinstance(value, bool),
    "boolean": lambda value: isinstance(value, bool),
    "null": lambda value: value is None,
}
UNSUPPORTED_KEYWORDS = frozenset({
    "$ref", "$defs", "definitions", "allOf", "not", "if", "then", "else", "patternProperties", "propertyNames",
    "dependencies", "dependentSchemas", "dependentRequired", "unevaluatedProperties", "unevaluatedItems", "contains",
    "prefixItems", "uniqueItems", "multipleOf",
})


class Unsupported(Exception):
    pass


def same(first, second) -> bool:
    if isinstance(first, bool) != isinstance(second, bool):
        return False
    if isinstance(first, list) and isinstance(second, list):
        return len(first) == len(second) and all(same(a, b) for a, b in zip(first, second))
    if isinstance(first, dict) and isinstance(second, dict):
        return first.keys() == second.keys() and all(same(first[key], second[key]) for key in first)
    return first == second


def type_names(schema: dict) -> list:
    kind = schema.get("type")
    return kind if isinstance(kind, list) else [kind] if kind else []


def fits_number(schema: dict, value) -> bool:
    if "minimum" in schema and value < schema["minimum"]:
        return False
    if "maximum" in schema and value > schema["maximum"]:
        return False
    if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
        return False
    return not ("exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"])


def fits_string(schema: dict, value: str) -> bool:
    if "minLength" in schema and len(value) < schema["minLength"]:
        return False
    if "maxLength" in schema and len(value) > schema["maxLength"]:
        return False
    if "pattern" not in schema:
        return True
    try:
        return re.search(schema["pattern"], value) is not None
    except re.error as error:
        raise Unsupported(f"pattern {schema['pattern']!r} is not a usable expression") from error


def fits_array(schema: dict, value: list) -> bool:
    if "minItems" in schema and len(value) < schema["minItems"]:
        return False
    if "maxItems" in schema and len(value) > schema["maxItems"]:
        return False
    return "items" not in schema or all(fits(schema["items"], item) for item in value)


def fits_object(schema: dict, value: dict) -> bool:
    properties = schema.get("properties", {})
    if any(name not in value for name in schema.get("required", [])):
        return False
    extra = schema.get("additionalProperties", True)
    for name, item in value.items():
        if name in properties:
            if not fits(properties[name], item):
                return False
        elif extra is False or (isinstance(extra, dict) and not fits(extra, item)):
            return False
    return True


def fits_kind(schema: dict, value) -> bool:
    if isinstance(value, dict):
        return fits_object(schema, value)
    if isinstance(value, list):
        return fits_array(schema, value)
    if isinstance(value, str):
        return fits_string(schema, value)
    if JSON_TYPES["number"](value):
        return fits_number(schema, value)
    return True


def fits(schema, value) -> bool:
    if not isinstance(schema, dict):
        raise Unsupported("a schema must be an object")
    blocked = sorted(UNSUPPORTED_KEYWORDS & set(schema))
    if blocked:
        raise Unsupported(f"keyword {blocked[0]} is not supported")
    names = type_names(schema)
    if any(name not in JSON_TYPES for name in names):
        raise Unsupported(f"type {schema['type']!r} is not a JSON schema type")
    if "const" in schema and not same(value, schema["const"]):
        return False
    if "enum" in schema and not any(same(value, option) for option in schema["enum"]):
        return False
    if names and not any(JSON_TYPES[name](value) for name in names):
        return False
    if "anyOf" in schema and not any(fits(option, value) for option in schema["anyOf"]):
        return False
    if "oneOf" in schema and sum(fits(option, value) for option in schema["oneOf"]) != 1:
        return False
    return fits_kind(schema, value)
