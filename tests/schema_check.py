import json

JSON_TYPES = {
    "object": lambda value: isinstance(value, dict),
    "array": lambda value: isinstance(value, list),
    "string": lambda value: isinstance(value, str),
    "integer": lambda value: isinstance(value, int) and not isinstance(value, bool),
    "number": lambda value: isinstance(value, (int, float)) and not isinstance(value, bool),
    "boolean": lambda value: isinstance(value, bool),
    "null": lambda value: value is None,
}


def type_names(schema) -> list:
    kind = schema.get("type")
    return kind if isinstance(kind, list) else [kind] if kind else []


def fits(schema: dict, value) -> bool:
    if "const" in schema and value != schema["const"]:
        return False
    if "enum" in schema and value not in schema["enum"]:
        return False
    names = type_names(schema)
    if names and not any(JSON_TYPES[name](value) for name in names):
        return False
    if "anyOf" in schema and not any(fits(option, value) for option in schema["anyOf"]):
        return False
    if "oneOf" in schema and sum(fits(option, value) for option in schema["oneOf"]) != 1:
        return False
    if isinstance(value, dict):
        return fits_object(schema, value)
    if isinstance(value, list) and "items" in schema:
        return all(fits(schema["items"], item) for item in value)
    return True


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


def tool_schemas(tools: list) -> dict:
    return {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}


def accepts_call(tools: list, text: str) -> bool:
    try:
        call = json.loads(text)
    except ValueError:
        return False
    if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
        return False
    schema = tool_schemas(tools).get(call["name"])
    return schema is not None and fits(schema, call["arguments"])


def sample(schema: dict):
    if "const" in schema:
        return schema["const"]
    if "enum" in schema:
        return schema["enum"][0]
    if "anyOf" in schema or "oneOf" in schema:
        return sample((schema.get("anyOf") or schema["oneOf"])[0])
    kind = type_names(schema)[0]
    if kind == "object":
        return {name: sample(schema["properties"][name]) for name in schema.get("required", [])}
    if kind == "array":
        return []
    return {"string": "text", "integer": 1, "number": 1.5, "boolean": True, "null": None}[kind]


def wrong_value(schema: dict):
    names = type_names(schema)
    if "enum" in schema:
        return {"not": "in the list"}
    if "string" in names:
        return {"not": "a string"}
    return "not the declared type"
