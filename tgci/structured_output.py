"""Shared schema controls for compact, auditable structured model output."""

from __future__ import annotations

from typing import Any

AUDIT_REASONING_MAX_CHARS = 1024


def configure_reasoning_field(
    schema: dict[str, Any],
    *,
    include_reasoning: bool,
    definition: str | None = None,
    description: str,
) -> dict[str, Any]:
    """Require a nonempty reasoning string or remove it from one object schema."""

    target = schema
    if definition is not None:
        definitions = schema.get("$defs")
        if not isinstance(definitions, dict) or definition not in definitions:
            raise ValueError(f"schema definition is missing: {definition}")
        target = definitions[definition]
    properties = target.get("properties")
    if not isinstance(properties, dict):
        raise ValueError("structured output schema must define object properties")
    required = target.get("required")
    required_fields = list(required) if isinstance(required, list) else []

    if include_reasoning:
        properties["reasoning"] = {
            "description": description,
            "minLength": 1,
            "maxLength": AUDIT_REASONING_MAX_CHARS,
            "type": "string",
        }
        if "reasoning" not in required_fields:
            required_fields.append("reasoning")
    else:
        properties.pop("reasoning", None)
        required_fields = [item for item in required_fields if item != "reasoning"]

    if required_fields:
        target["required"] = required_fields
    else:
        target.pop("required", None)
    return schema


def constraint_compatible_schema(value: Any) -> Any:
    """Copy a schema while removing one redundant unsupported LMFE combination."""

    if isinstance(value, list):
        return [constraint_compatible_schema(item) for item in value]
    if not isinstance(value, dict):
        return value
    normalized = {
        key: constraint_compatible_schema(item) for key, item in value.items()
    }
    if "pattern" in normalized:
        normalized.pop("minLength", None)
        normalized.pop("maxLength", None)
    return normalized
