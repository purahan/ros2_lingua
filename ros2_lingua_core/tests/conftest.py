"""Shared fixtures and helpers for the ros2_lingua_core test suite."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ros2_lingua_core import (
    Capability,
    CapabilityParameter,
    CapabilityRegistry,
    GroundingEngine,
)

# ------------------------------------------------------------------
# Shared fixtures
# ------------------------------------------------------------------


@pytest.fixture
def basic_capability():
    return Capability(
        name="navigate_to_location",
        description="Walks the robot to a named location",
        ros_action="humanoid/navigate",
        parameters=[CapabilityParameter("location_name", "string", "Where to go")],
        preconditions=["robot_is_balanced"],
        postconditions=["robot_at_location"],
        tags=["locomotion", "navigation"],
    )


@pytest.fixture
def stabilize_capability():
    return Capability(
        name="stabilize_robot",
        description="Stabilizes the robot",
        ros_action="humanoid/stabilize",
        parameters=[],
        preconditions=[],
        postconditions=["robot_is_balanced"],
        tags=["balance"],
    )


@pytest.fixture
def registry(basic_capability, stabilize_capability):
    r = CapabilityRegistry()
    r.register(stabilize_capability)
    r.register(basic_capability)
    return r


@pytest.fixture
def cache_engine(registry, monkeypatch):
    clock = SimpleNamespace(now=1000.0)
    # Cover the old wall clock implementation as well as the monotonic clock.
    monkeypatch.setattr("ros2_lingua_core.grounding.time.time", lambda: clock.now)
    monkeypatch.setattr("ros2_lingua_core.grounding.time.monotonic", lambda: clock.now)
    response = json.dumps(
        {
            "feasible": True,
            "steps": [
                {
                    "capability_name": "navigate_to_location",
                    "parameters": {"location_name": "table", "route": {"points": [1, 2]}},
                    "rationale": "Go to table",
                }
            ],
        }
    )

    def make_engine(**kwargs):
        backend = Mock(spec=["complete"])
        backend.complete.return_value = response
        options = {"cache_ttl_sec": 10.0, "max_retries": 1}
        options.update(kwargs)
        engine = GroundingEngine(registry, backend, **options)
        return engine, backend, clock

    return make_engine


# ------------------------------------------------------------------
# Shared helpers
# ------------------------------------------------------------------


def _structured_registry():
    """Mock-robot-like capabilities with limits, enums and an optional parameter."""
    r = CapabilityRegistry()
    r.register(
        Capability(
            name="stabilize_robot",
            description="Stabilizes the robot",
            ros_action="humanoid/stabilize",
            postconditions=["robot_is_balanced"],
            tags=["balance"],
        )
    )
    r.register(
        Capability(
            name="navigate_to_location",
            description="Walks the robot to a named location",
            ros_action="humanoid/navigate",
            parameters=[
                CapabilityParameter(
                    "location_name", "string", "Where to go", enum=["table", "door"]
                ),
                CapabilityParameter(
                    "speed",
                    "float",
                    "Fraction of max speed",
                    required=False,
                    default=0.5,
                    minimum=0.1,
                    maximum=1.0,
                ),
            ],
            preconditions=["robot_is_balanced"],
            postconditions=["robot_at_location"],
            tags=["locomotion"],
        )
    )
    r.register(
        Capability(
            name="say",
            description="Speaks a message",
            ros_service="speech/say",
            parameters=[CapabilityParameter("message", "string", "What to say")],
        )
    )
    return r


def _plan_json(*steps, feasible=True, reason=""):
    return json.dumps(
        {
            "feasible": feasible,
            "reason": reason,
            "steps": [
                {"capability_name": name, "parameters": params, "rationale": ""}
                for name, params in steps
            ],
        }
    )


def _variants(plan_schema):
    return plan_schema.schema["properties"]["steps"]["items"]["anyOf"]
