"""
Unit tests for ros2_lingua.dispatcher.plan_check and ros2_lingua.dispatcher.config:
the dispatcher's plan checks and configuration, without a running node (#106).
"""

import json
import sys
import types

import pytest

from ros2_lingua.dispatch_config import DispatchConfig
from ros2_lingua.dispatcher.config import load_config_module, planner_from_parameters
from ros2_lingua.dispatcher.plan_check import (
    check_plan_steps,
    effects_from_capability,
    parse_plan,
    plan_routes,
    step_effects,
)
from ros2_lingua_core import (
    Capability,
    CapabilityParameter,
    ErrorCode,
    ParameterValidator,
    RecoveryConfig,
    RecoveryPlanner,
)

NAVIGATE = Capability(
    name="navigate",
    description="Go to a place",
    ros_action="robot/lingua",
    parameters=[
        CapabilityParameter(
            name="location_name",
            type="string",
            description="Where to go",
            required=True,
            enum=["kitchen", "door"],
        ),
        CapabilityParameter(
            name="speed",
            type="float",
            description="Fraction of top speed",
            required=False,
            default=0.5,
            minimum=0.1,
            maximum=1.0,
        ),
    ],
    postconditions=["at({location_name})"],
    delete_conditions=["at({*})"],
)
SAY = Capability(
    name="say",
    description="Speak",
    ros_service="robot/say",
    parameters=[
        CapabilityParameter(name="message", type="string", description="Text", required=True)
    ],
)
REGISTRY = {c.name: c.to_dict() for c in (NAVIGATE, SAY)}


def check(steps, max_plan_steps=0, verify=True, registry=REGISTRY):
    return check_plan_steps(steps, registry.get, ParameterValidator(), max_plan_steps, verify)


# ------------------------------------------------------------------ parse_plan


class TestParsePlan:
    def test_keeps_plan_id(self):
        plan, error = parse_plan(json.dumps({"plan_id": "p1", "steps": []}))
        assert error is None
        assert plan == {"plan_id": "p1", "steps": []}

    @pytest.mark.parametrize("plan_id", [None, "", 7])
    def test_gives_a_plan_id(self, plan_id):
        raw = {"steps": []}
        if plan_id is not None:
            raw["plan_id"] = plan_id
        plan, _ = parse_plan(json.dumps(raw))
        assert isinstance(plan["plan_id"], str) and len(plan["plan_id"]) == 32

    def test_missing_steps_is_an_empty_plan(self):
        plan, error = parse_plan("{}")
        assert error is None and "plan_id" in plan

    def test_invalid_json(self):
        plan, error = parse_plan("{nope")
        assert plan is None
        assert error.startswith("Invalid plan JSON:")

    @pytest.mark.parametrize("raw", ["[]", '"plan"', '{"steps": {}}', '{"steps": "go"}'])
    def test_not_a_plan(self, raw):
        assert parse_plan(raw) == (None, "Invalid plan: expected an object with a 'steps' list")


# ------------------------------------------------------------------ check_plan_steps


class TestCheckPlanSteps:
    def test_normalises_parameters(self):
        steps, problem = check(
            [{"capability_name": "navigate", "parameters": {"location_name": "kitchen"}}]
        )
        assert problem is None
        assert steps[0]["parameters"] == {"location_name": "kitchen", "speed": 0.5}

    def test_keeps_other_step_fields(self):
        step = {
            "capability_name": "say",
            "parameters": {"message": "hi"},
            "ros_service": "robot/say",
            "rationale": "greet",
        }
        steps, problem = check([step])
        assert problem is None
        assert steps[0]["rationale"] == "greet"
        assert steps[0]["ros_service"] == "robot/say"

    def test_does_not_change_the_input(self):
        step = {"capability_name": "navigate", "parameters": {"location_name": "door"}}
        check([step])
        assert step["parameters"] == {"location_name": "door"}

    def test_missing_parameters_means_none(self):
        steps, problem = check([{"capability_name": "navigate"}])
        assert steps is None
        assert problem[1] == ErrorCode.INVALID_PARAMETERS

    def test_empty_plan(self):
        assert check([]) == ([], None)

    @pytest.mark.parametrize(
        "step, code, text",
        [
            ("navigate", ErrorCode.INVALID_PLAN, "not an object"),
            ({"parameters": {}}, ErrorCode.INVALID_PLAN, "no capability_name"),
            ({"capability_name": ""}, ErrorCode.INVALID_PLAN, "no capability_name"),
            (
                {"capability_name": "say", "parameters": []},
                ErrorCode.INVALID_PLAN,
                "'say' parameters must be an object",
            ),
            (
                {"capability_name": "fly"},
                ErrorCode.UNKNOWN_CAPABILITY,
                "'fly' is not a registered capability",
            ),
            (
                {
                    "capability_name": "say",
                    "parameters": {"message": "hi"},
                    "ros_service": "elsewhere/say",
                },
                ErrorCode.INVALID_PLAN,
                "'say' is routed to ros_service 'elsewhere/say', but it is registered with "
                "'robot/say'",
            ),
            (
                {
                    "capability_name": "say",
                    "parameters": {"message": "hi"},
                    "ros_action": "robot/lingua",
                },
                ErrorCode.INVALID_PLAN,
                "'say' is routed to ros_action 'robot/lingua', but it is registered with None",
            ),
            (
                {"capability_name": "navigate", "parameters": {"location_name": "garage"}},
                ErrorCode.INVALID_PARAMETERS,
                "location_name",
            ),
            (
                {
                    "capability_name": "navigate",
                    "parameters": {"location_name": "door", "speed": 5},
                },
                ErrorCode.INVALID_PARAMETERS,
                "speed",
            ),
        ],
    )
    def test_rejects(self, step, code, text):
        ok = {"capability_name": "say", "parameters": {"message": "first"}}
        steps, problem = check([ok, step])
        assert steps is None
        message, error_code, index = problem
        assert error_code == code
        assert index == 1
        assert message.startswith("Plan rejected at step 2: ")
        assert text in message

    def test_unreadable_registered_capability(self):
        steps, problem = check([{"capability_name": "say"}], registry={"say": {"name": "say"}})
        assert steps is None
        assert problem[1] == ErrorCode.INTERNAL_ERROR
        assert "registered 'say' is unreadable" in problem[0]

    def test_stops_at_the_first_problem(self):
        looked_up = []

        def lookup(name):
            looked_up.append(name)
            return REGISTRY.get(name)

        steps = [{"capability_name": "fly"}, {"capability_name": "say"}]
        check_plan_steps(steps, lookup, ParameterValidator(), 0, True)
        assert looked_up == ["fly"]

    def test_too_many_steps(self):
        steps = [{"capability_name": "say", "parameters": {"message": "x"}}] * 3
        result, problem = check(steps, max_plan_steps=2)
        assert result is None
        assert problem == (
            "Plan rejected: it has 3 steps, more than max_plan_steps (2)",
            ErrorCode.PLAN_TOO_LONG,
            -1,
        )

    def test_step_limit_applies_without_verify(self):
        steps = [{"capability_name": "fly"}] * 3
        assert check(steps, max_plan_steps=2, verify=False)[1][1] == ErrorCode.PLAN_TOO_LONG

    def test_at_the_step_limit(self):
        steps = [{"capability_name": "say", "parameters": {"message": "x"}}] * 2
        assert check(steps, max_plan_steps=2)[1] is None

    def test_no_step_limit(self):
        steps = [{"capability_name": "say", "parameters": {"message": "x"}}] * 50
        assert check(steps, max_plan_steps=0)[1] is None

    def test_without_verify_steps_pass_unchanged(self):
        steps = [{"capability_name": "fly", "parameters": {"anything": 1}}]
        result, problem = check(steps, verify=False)
        assert problem is None
        assert result is steps


# ------------------------------------------------------------------ routes and effects


class TestPlanRoutes:
    def test_routes(self):
        routes, invalid = plan_routes(
            [
                {"capability_name": "navigate", "ros_action": "robot/lingua"},
                {"capability_name": "say", "ros_service": "robot/say"},
                {"capability_name": "plain"},
                "not a step",
            ]
        )
        assert invalid == []
        assert routes == {
            "navigate": {"ros_action": "robot/lingua", "ros_service": None},
            "say": {"ros_action": None, "ros_service": "robot/say"},
        }

    def test_invalid_routing_is_left_out(self):
        routes, invalid = plan_routes(
            [
                {"capability_name": "navigate", "ros_action": 3},
                {"capability_name": None, "ros_service": "robot/say"},
            ]
        )
        assert routes == {}
        assert invalid == ["navigate", None]

    def test_later_steps_win(self):
        routes, _ = plan_routes(
            [
                {"capability_name": "say", "ros_service": "a/say"},
                {"capability_name": "say", "ros_service": "b/say"},
            ]
        )
        assert routes["say"]["ros_service"] == "b/say"


class TestEffects:
    def test_step_effects(self):
        step = {"postconditions": ["at(door)"], "delete_conditions": ["at(*)"]}
        assert step_effects(step) == (["at(door)"], ["at(*)"])

    def test_step_effects_deletes_default_to_none(self):
        assert step_effects({"postconditions": ["done"]}) == (["done"], [])

    @pytest.mark.parametrize(
        "step",
        [
            {},
            {"postconditions": "done"},
            {"postconditions": ["done"], "delete_conditions": "x"},
            {"postconditions": ["done", 1]},
        ],
    )
    def test_step_without_valid_effects(self, step):
        assert step_effects(step) is None

    def test_effects_from_capability(self):
        effects, error = effects_from_capability(REGISTRY["navigate"], {"location_name": "door"})
        assert error is None
        assert effects == (["at(door)"], ["at(*)"])

    def test_effects_from_unreadable_capability(self):
        effects, error = effects_from_capability({"name": "broken"}, {})
        assert effects == ([], [])
        assert error


# ------------------------------------------------------------------ config


def _fake_module(monkeypatch, name, **functions):
    module = types.ModuleType(name)
    for key, value in functions.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    return name


def _planner(node, grounding):
    return RecoveryPlanner(RecoveryConfig(max_retries=0), grounding_engine=grounding)


class TestLoadConfigModule:
    def test_sets_config_then_planner(self, monkeypatch):
        events = []

        def make_dispatch_config(node):
            events.append(("make_config", node))
            return DispatchConfig()

        def make_recovery_planner(node, grounding):
            events.append(("make_planner", node, grounding))
            return _planner(node, grounding)

        name = _fake_module(
            monkeypatch,
            "fake_lingua_config_both",
            make_dispatch_config=make_dispatch_config,
            make_recovery_planner=make_recovery_planner,
        )
        load_config_module(
            name,
            "node",
            "grounding",
            set_config=lambda c: events.append(("set_config", type(c).__name__)),
            set_planner=lambda p: events.append(("set_planner", type(p).__name__)),
        )
        # The config is set before the planner is made
        assert events == [
            ("make_config", "node"),
            ("set_config", "DispatchConfig"),
            ("make_planner", "node", "grounding"),
            ("set_planner", "RecoveryPlanner"),
        ]

    def test_skips_what_the_constructor_gave(self, monkeypatch):
        def fail(*args):
            raise AssertionError("should not be called")

        name = _fake_module(
            monkeypatch,
            "fake_lingua_config_skip",
            make_dispatch_config=fail,
            make_recovery_planner=fail,
        )
        load_config_module(name, "node", "grounding", set_config=None, set_planner=None)

    def test_only_a_planner(self, monkeypatch):
        got = []
        name = _fake_module(
            monkeypatch, "fake_lingua_config_planner", make_recovery_planner=_planner
        )
        load_config_module(name, "node", "g", set_config=got.append, set_planner=got.append)
        assert [type(x) for x in got] == [RecoveryPlanner]

    def test_cannot_import(self):
        with pytest.raises(RuntimeError, match="cannot import 'no_such_lingua_module'"):
            load_config_module("no_such_lingua_module", None, None, None, None)

    def test_defines_neither(self, monkeypatch):
        name = _fake_module(monkeypatch, "fake_lingua_config_empty")
        with pytest.raises(RuntimeError, match="defines neither"):
            load_config_module(name, None, None, None, None)

    def test_wrong_config_type(self, monkeypatch):
        name = _fake_module(
            monkeypatch, "fake_lingua_config_bad", make_dispatch_config=lambda node: {}
        )
        with pytest.raises(RuntimeError, match="returned dict, not a DispatchConfig"):
            load_config_module(name, None, None, set_config=print, set_planner=None)

    def test_wrong_planner_type(self, monkeypatch):
        name = _fake_module(
            monkeypatch, "fake_lingua_config_bad_planner", make_recovery_planner=lambda n, g: 1
        )
        with pytest.raises(RuntimeError, match="returned int, not a RecoveryPlanner"):
            load_config_module(name, None, None, set_config=None, set_planner=print)


def _params(**overrides):
    values = {
        "max_retries": 2,
        "enable_replan": True,
        "max_replans": 1,
        "safe_fallback": "",
        "safe_fallback_params": "{}",
    }
    values.update(overrides)
    return values.__getitem__


class TestPlannerFromParameters:
    def test_defaults(self):
        grounding = object()
        planner = planner_from_parameters(_params(), grounding)
        assert planner.config.max_retries == 2
        assert planner.config.enable_replan is True
        assert planner.config.max_replans == 1
        assert planner.config.safe_fallback is None
        assert planner.config.safe_fallback_params == {}

    def test_fallback(self):
        planner = planner_from_parameters(
            _params(safe_fallback=" home ", safe_fallback_params='{"speed": 0.2}'), object()
        )
        assert planner.config.safe_fallback == "home"
        assert planner.config.safe_fallback_params == {"speed": 0.2}

    @pytest.mark.parametrize(
        "overrides, message",
        [
            ({"max_retries": -1}, "must be >= 0"),
            ({"max_replans": -1}, "must be >= 0"),
            ({"safe_fallback_params": "{bad"}, "not valid JSON"),
            ({"safe_fallback_params": "[1]"}, "must be a JSON object"),
        ],
    )
    def test_invalid(self, overrides, message):
        with pytest.raises(ValueError, match=message):
            planner_from_parameters(_params(**overrides), object())
