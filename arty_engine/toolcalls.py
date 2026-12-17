import copy
import logging

log = logging.getLogger("arty-engine.toolcalls")

SCHEMA_TYPES = frozenset({"object", "array", "string", "number", "integer", "boolean", "null"})
SCHEMA_KEYWORDS = frozenset({
    "type", "properties", "required", "items", "enum", "const", "additionalProperties", "description",
    "title", "default", "examples", "format", "pattern", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
    "minLength", "maxLength", "minItems", "maxItems", "nullable",
})
UNTOUCHED_ALTERNATIVES = ("anyOf", "oneOf")


class Inexpressible(Exception):
    pass


def tool_function(tool) -> dict | None:
    if not isinstance(tool, dict) or tool.get("type") != "function":
        return None
    function = tool.get("function")
    return function if isinstance(function, dict) else None


def closed(schema: dict) -> dict:
    return {**schema, "additionalProperties": False}


def check_type(value) -> None:
    kinds = value if isinstance(value, list) else [value]
    if not kinds or not all(isinstance(kind, str) and kind in SCHEMA_TYPES for kind in kinds):
        raise Inexpressible(f"type {value!r} is not a JSON schema type")


def check_enum(values) -> None:
    if not isinstance(values, list) or not values:
        raise Inexpressible("enum must be a non-empty list")


def declares_properties(schema: dict) -> bool:
    return bool(schema.get("properties"))


def tighten_object(schema: dict) -> dict:
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        raise Inexpressible("properties must be an object")
    required = schema.get("required", [])
    if not isinstance(required, list) or any(name not in properties for name in required):
        raise Inexpressible("required names a property that is not declared")
    tightened = {**schema, "properties": {name: tighten_schema(sub) for name, sub in properties.items()}}
    if "additionalProperties" in schema:
        extra = schema["additionalProperties"]
        return {**tightened, "additionalProperties": tighten_schema(extra) if isinstance(extra, dict) else extra}
    return closed(tightened) if declares_properties(schema) else tightened


def tighten_schema(schema) -> dict:
    if not isinstance(schema, dict):
        raise Inexpressible("a schema must be an object")
    if any(key in schema for key in UNTOUCHED_ALTERNATIVES):
        return schema
    unknown = sorted(set(schema) - SCHEMA_KEYWORDS)
    if unknown:
        raise Inexpressible(f"keyword {unknown[0]} is not supported")
    if not any(key in schema for key in ("type", "enum", "const")):
        raise Inexpressible("a schema needs a type, enum or const")
    if "type" in schema:
        check_type(schema["type"])
    if "enum" in schema:
        check_enum(schema["enum"])
    tightened = dict(schema)
    if "items" in schema:
        tightened["items"] = tighten_schema(schema["items"])
    if schema.get("type") == "object":
        return tighten_object(tightened)
    return tightened


def tighten_parameters(parameters) -> dict:
    if not isinstance(parameters, dict) or parameters.get("type") != "object":
        raise Inexpressible("parameters must be an object schema")
    return tighten_schema(parameters)


def tighten_tool(tool: dict) -> dict:
    function = tool_function(tool)
    if function is None or not isinstance(function.get("name"), str) or not function["name"]:
        raise Inexpressible("the tool has no function name")
    if "parameters" not in function:
        return tool
    tightened = copy.deepcopy(tool)
    tightened["function"]["parameters"] = tighten_parameters(function.get("parameters"))
    return tightened


def duplicated_names(tools: list) -> set:
    seen, repeated = set(), set()
    for tool in tools:
        function = tool_function(tool)
        name = function.get("name") if function else None
        (repeated if name in seen else seen).add(name)
    return repeated


def tighten_tools(tools: list) -> list:
    repeated = duplicated_names(tools)
    result = []
    for tool in tools:
        function = tool_function(tool)
        name = function.get("name") if function else None
        try:
            if name in repeated:
                raise Inexpressible("the name is used by more than one tool")
            result.append(tighten_tool(tool))
        except Inexpressible as problem:
            log.warning("tool %s keeps its schema unconstrained: %s", name, problem)
            result.append(tool)
    return result


def constrain_body(body: dict) -> dict:
    tools = body.get("tools")
    if not isinstance(tools, list) or not tools:
        return body
    return {**body, "tools": tighten_tools(tools)}
