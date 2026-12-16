"""
Parsing plans and checking their steps against the registry, for the
dispatcher. No ROS: the registry comes in as a lookup function, so the
dispatcher can wait for capabilities that haven't been broadcast yet.
"""

import json
import uuid
from collections.abc import Callable
from typing import Any

from ros2_lingua_core import (
    Capability,
    CapabilityRegistry,
    ErrorCode,
    ParameterValidationError,
    ParameterValidator,
)

# (message, error_code, step_index); step_index is -1 for the whole plan
Problem = tuple[str, str, int]


def parse_plan(plan_json: str) -> tuple[dict | None, str | None]:
    """
    Parse a plan from lingua/current_plan or lingua/execute.

    Returns (plan, None), with a new plan_id if the plan has none, or
    (None, error) if it isn't an object with a 'steps' list.
    """
    try:
        plan_data = json.loads(plan_json)
    except json.JSONDecodeError as e:
        return None, f"Invalid plan JSON: {e}"
    if not isinstance(plan_data, dict) or not isinstance(plan_data.get("steps", []), list):
        return None, "Invalid plan: expected an object with a 'steps' list"
    plan_id = plan_data.get("plan_id")
    if not isinstance(plan_id, str) or not plan_id:
        plan_data["plan_id"] = uuid.uuid4().hex
    return plan_data, None


def check_plan_steps(
    steps: list,
    lookup: Callable[[str], dict | None],
    validator: ParameterValidator,
    max_plan_steps: int,
    verify: bool,
) -> tuple[list | None, Problem | None]:
    """
    Check steps against the registry before any of them runs (issue #6).

    Each step must name a registered capability, any routing it carries
    must match the registered ros_action/ros_service, and its parameters
    must pass ParameterValidator (types, required, minimum/maximum/enum).

    A plan longer than max_plan_steps (0 = no limit) is rejected first,
    even when verify is False; with verify False nothing else is checked.

    lookup(name) returns the registered capability as a dict (as broadcast
    on lingua/capabilities), or None if it isn't registered.

    Returns (checked_steps, None) with parameters normalised (defaults
    filled in, types coerced), or (None, (message, error_code, index)).
    """
    if 0 < max_plan_steps < len(steps):
        return None, (
            f"Plan rejected: it has {len(steps)} steps, more than max_plan_steps "
            f"({max_plan_steps})",
            ErrorCode.PLAN_TOO_LONG,
            -1,
        )
    if not verify:
        return steps, None
    checked = []
    for index, step in enumerate(steps):

        def reject(message, code, index=index):
            return None, (f"Plan rejected at step {index + 1}: {message}", code, index)

        if not isinstance(step, dict):
            return reject("not an object", ErrorCode.INVALID_PLAN)
        name = step.get("capability_name")
        params = step.get("parameters", {})
        if not isinstance(name, str) or not name:
            return reject("no capability_name", ErrorCode.INVALID_PLAN)
        if not isinstance(params, dict):
            return reject(f"'{name}' parameters must be an object", ErrorCode.INVALID_PLAN)

        data = lookup(name)
        if data is None:
            return reject(f"'{name}' is not a registered capability", ErrorCode.UNKNOWN_CAPABILITY)
        try:
            capability = Capability.from_dict(data)
        except (KeyError, TypeError, ValueError) as e:
            return reject(f"registered '{name}' is unreadable: {e}", ErrorCode.INTERNAL_ERROR)

        for field_name in ("ros_action", "ros_service"):
            if field_name in step and step[field_name] != getattr(capability, field_name):
                return reject(
                    f"'{name}' is routed to {field_name} {step[field_name]!r}, but it is "
                    f"registered with {getattr(capability, field_name)!r}",
                    ErrorCode.INVALID_PLAN,
                )

        try:
            normalised = validator.validate(capability, params)
        except ParameterValidationError as e:
            return reject(str(e), ErrorCode.INVALID_PARAMETERS)
        checked.append(dict(step, parameters=normalised))
    return checked, None


def plan_routes(steps: list) -> tuple[dict[str, dict], list[Any]]:
    """
    The routing that plan steps carry (from the GroundingNode), by
    capability name: {"ros_action": ..., "ros_service": ...}.

    Returns (routes, invalid): invalid lists the capability names of steps
    whose routing isn't strings, which are left out. Steps without routing
    are skipped.
    """
    routes: dict[str, dict] = {}
    invalid = []
    for step in steps:
        if not isinstance(step, dict) or not ("ros_action" in step or "ros_service" in step):
            continue
        name = step.get("capability_name")
        route = {
            "ros_action": step.get("ros_action"),
            "ros_service": step.get("ros_service"),
        }
        valid = isinstance(name, str) and all(
            v is None or isinstance(v, str) for v in (route["ros_action"], route["ros_service"])
        )
        if not valid:
            invalid.append(name)
            continue
        routes[name] = route
    return routes, invalid


def step_effects(step: dict) -> tuple[list, list] | None:
    """
    A plan step's own (postconditions, delete_conditions), filled in by
    the GroundingNode; None if the step doesn't carry valid ones.
    """
    post = step.get("postconditions")
    deletes = step.get("delete_conditions", [])
    if not isinstance(post, list) or not isinstance(deletes, list):
        return None
    if not all(isinstance(t, str) for t in post + deletes):
        return None
    return list(post), list(deletes)


def effects_from_capability(data: dict, parameters: dict) -> tuple[tuple, str | None]:
    """
    A step's effects from its registered capability (a broadcast dict), for
    steps that don't carry them: templates are filled in with the parameters
    and their defaults.

    Returns ((postconditions, delete_conditions), None), or (([], []), error)
    if the capability can't be read.
    """
    try:
        capability = Capability.from_dict(data)
    except (KeyError, TypeError, ValueError) as e:
        return ([], []), str(e)
    return CapabilityRegistry.effects(capability, parameters), None
