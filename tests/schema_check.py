import json

from arty_engine.schemacheck import fits

TYPE_SAMPLES = {"string": "text", "integer": 1, "number": 1.5, "boolean": True, "null": None}


def type_names(schema: dict) -> list:
    kind = schema.get("type")
    return kind if isinstance(kind, list) else [kind] if kind else []


def tool_schemas(tools: list) -> dict:
    return {tool["function"]["name"]: tool["function"].get("parameters", {}) for tool in tools}


def accepts_call(tools: list, text: str) -> bool:
    try:
        call = json.loads(text)
    except ValueError:
        return False
    if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
        return False
    schema = tool_schemas(tools).get(call["name"])
    return schema is not None and fits(schema, call["arguments"])


def sample(schema: dict, everything: bool = False):
    if "const" in schema:
        return schema["const"]
    if "enum" in schema:
        return schema["enum"][0]
    if "anyOf" in schema or "oneOf" in schema:
        return sample((schema.get("anyOf") or schema["oneOf"])[0], everything)
    kind = type_names(schema)[0]
    if kind == "object":
        names = schema.get("properties", {}) if everything else schema.get("required", [])
        return {name: sample(schema["properties"][name], everything) for name in names}
    if kind == "array":
        return [sample(schema["items"], everything)] if everything and "items" in schema else []
    return TYPE_SAMPLES[kind]


def wrong_value(schema: dict):
    if "enum" in schema:
        return {"not": "in the list"}
    if "string" in type_names(schema):
        return {"not": "a string"}
    return "not the declared type"
