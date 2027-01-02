"""
ros2_lingua_core.plan_schema
-----------------------------
Builds a JSON Schema for the plan the LLM must return, from the capabilities
offered to it. Backends that support structured output (OpenAI Structured
Outputs, Anthropic structured outputs, Ollama's `format`) pass it to the provider, so
the reply is a plan-shaped object instead of free text.

The schema is a convenience, not a safety check: GroundingEngine and the
dispatcher still check every plan against the registry.

Shape:
    {"feasible": bool, "reason": str, "steps": [step, ...]}

where each step is one of the offered capabilities:
    {"capability_name": "<name>", "parameters": {...}, "rationale": str}

with the capability's parameters typed, and minimum/maximum/enum included.
Every object lists all of its properties as required and allows no others,
as OpenAI's strict mode requires. An optional parameter is therefore nullable,
and null means "use the default".
"""

from dataclasses import dataclass
from typing import Any

from .schema import Capability, CapabilityParameter

# CapabilityParameter.type -> JSON Schema type. Types not listed here (lists,
# ROS message types such as "geometry_msgs/Pose") have no fixed JSON shape.
_JSON_TYPES = {
    "string": "string",
    "str": "string",
    "float": "number",
    "double": "number",
    "int": "integer",
    "integer": "integer",
    "bool": "boolean",
    "boolean": "boolean",
}


@dataclass
class PlanSchema:
    """
    The JSON Schema a plan must follow, for one grounding call.

    schema: The JSON Schema (a dict), with {"feasible", "reason", "steps"} at the top.
    strict: True if the schema uses only what strict structured output supports
            (e.g. OpenAI's strict mode): every parameter has a fixed JSON type.
            False when a parameter is a list or a ROS message type, whose values
            the schema leaves open; backends should then not ask for strict mode.
    """

    schema: dict[str, Any]
    strict: bool = True


def _parameter_schema(param: CapabilityParameter) -> tuple[dict[str, Any], bool]:
    """The JSON Schema for one parameter, and whether it is strict-compatible."""
    declared = param.type.lower().strip()
    json_type = None if "/" in param.type else _JSON_TYPES.get(declared)

    schema: dict[str, Any] = {}
    if param.description:
        schema["description"] = param.description

    if json_type is None:
        # Lists and ROS message types: any JSON value. The validator and the
        # receiving node check these.
        return schema, False

    schema["type"] = json_type if param.required else [json_type, "null"]
    if json_type in ("number", "integer"):
        if param.minimum is not None:
            schema["minimum"] = param.minimum
        if param.maximum is not None:
            schema["maximum"] = param.maximum
    if param.enum is not None:
        schema["enum"] = list(param.enum) if param.required else [*param.enum, None]
    return schema, True


def _step_schema(capability: Capability) -> tuple[dict[str, Any], bool]:
    """The JSON Schema for a step that calls this capability."""
    properties = {}
    strict = True
    for param in capability.parameters:
        properties[param.name], param_strict = _parameter_schema(param)
        strict = strict and param_strict

    step = {
        "type": "object",
        "properties": {
            # A one-value enum rather than "const", which some providers don't support
            "capability_name": {"type": "string", "enum": [capability.name]},
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
            "rationale": {"type": "string", "description": "Brief reason for this step"},
        },
        "required": ["capability_name", "parameters", "rationale"],
        "additionalProperties": False,
    }
    if capability.description:
        step["description"] = capability.description
    return step, strict


def build_plan_schema(capabilities: list[Capability]) -> PlanSchema | None:
    """
    Build the plan schema for these capabilities (the ones offered to the LLM).

    Returns None if there are no capabilities: a schema can't describe a step then.
    """
    if not capabilities:
        return None

    variants = []
    strict = True
    for capability in capabilities:
        step, step_strict = _step_schema(capability)
        variants.append(step)
        strict = strict and step_strict

    schema = {
        "type": "object",
        "properties": {
            "feasible": {
                "type": "boolean",
                "description": "False if the instruction cannot be done with these capabilities",
            },
            "reason": {
                "type": "string",
                "description": "Why the instruction is not feasible; empty if it is",
            },
            "steps": {
                "type": "array",
                "description": "The steps in execution order; empty if not feasible",
                "items": {"anyOf": variants},
            },
        },
        "required": ["feasible", "reason", "steps"],
        "additionalProperties": False,
    }
    return PlanSchema(schema=schema, strict=strict)
