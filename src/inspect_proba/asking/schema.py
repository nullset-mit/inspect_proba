"""Response schemas that ask servers for structured output: the reply must
be a JSON object of a given shape."""

from typing import Any

from inspect_ai.model import ResponseSchema
from inspect_ai.util import JSONSchema


def object_schema(properties: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """A JSON schema for an object with exactly these properties, all required.

    Strict structured output needs every property required and no others allowed.
    """
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def response_schema(name: str, schema: dict[str, Any]) -> ResponseSchema:
    """A strict response schema for Inspect's GenerateConfig."""
    return ResponseSchema(name=name, json_schema=JSONSchema.model_validate(schema), strict=True)
