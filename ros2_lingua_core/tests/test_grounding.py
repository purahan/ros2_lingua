"""Unit tests for ros2_lingua_core.grounding."""

import json
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import pytest
from conftest import _plan_json, _structured_registry, _variants

from ros2_lingua_core import (
    ActionPlan,
    Capability,
    CapabilityParameter,
    CapabilityRegistry,
    ErrorCode,
    GroundingEngine,
    InfeasibleError,
    MockBackend,
)


class TestPlanId:
    """Every grounding call gets its own plan_id (issue #37)."""

    def test_plan_has_an_id_in_its_dict(self, registry):
        engine = GroundingEngine(registry, MockBackend('{"feasible": true, "steps": []}'))
        plan = engine.ground("do nothing")
        assert isinstance(plan.plan_id, str) and plan.plan_id
        assert plan.to_dict()["plan_id"] == plan.plan_id

    def test_each_call_gets_a_new_id(self, registry):
        engine = GroundingEngine(registry, MockBackend('{"feasible": true, "steps": []}'))
        assert engine.ground("wait").plan_id != engine.ground("wait").plan_id

    def test_cache_hits_get_a_new_id(self, registry):
        backend = MockBackend('{"feasible": true, "steps": []}')
        engine = GroundingEngine(registry, backend, cache_ttl_sec=60.0)
        first = engine.ground("wait")
        second = engine.ground("wait")
        assert second == first  # served from the cache: same content
        assert second.plan_id != first.plan_id

    def test_infeasible_plans_have_an_id(self):
        plan = GroundingEngine(CapabilityRegistry(), MockBackend("{}")).ground("go")
        assert plan.feasible is False
        assert plan.plan_id

    def test_directly_built_plans_have_distinct_ids(self):
        first = ActionPlan(steps=[], original_instruction="x")
        second = ActionPlan(steps=[], original_instruction="x")
        assert first.plan_id != second.plan_id
        assert first == second  # the ID is not part of the plan's content


class TestGroundingEngine:
    def test_successful_grounding(self, registry):
        mock_response = json.dumps(
            {
                "feasible": True,
                "reason": "",
                "steps": [
                    {
                        "capability_name": "navigate_to_location",
                        "parameters": {"location_name": "table"},
                        "rationale": "Go to table",
                    }
                ],
            }
        )
        engine = GroundingEngine(registry, MockBackend(mock_response), auto_chain=False)
        plan = engine.ground("go to the table")
        assert plan.feasible is True
        assert len(plan.steps) == 1
        assert plan.steps[0].capability_name == "navigate_to_location"
        assert plan.steps[0].parameters["location_name"] == "table"

    def test_auto_chain_inserts_prerequisites(self, registry):
        # LLM suggests navigate_to_location but robot_is_balanced is not set
        mock_response = json.dumps(
            {
                "feasible": True,
                "reason": "",
                "steps": [
                    {
                        "capability_name": "navigate_to_location",
                        "parameters": {"location_name": "table"},
                        "rationale": "Go to table",
                    }
                ],
            }
        )
        engine = GroundingEngine(registry, MockBackend(mock_response), auto_chain=True)
        # State is empty — robot_is_balanced not satisfied
        plan = engine.ground("go to the table")
        assert plan.feasible is True
        names = [s.capability_name for s in plan.steps]
        # stabilize_robot should have been auto-inserted
        assert "stabilize_robot" in names
        assert names.index("stabilize_robot") < names.index("navigate_to_location")


class TestPlanStepLimit:
    """GroundingEngine(max_plan_steps=...) (issue #104)."""

    @staticmethod
    def _reply(*names):
        return json.dumps(
            {
                "feasible": True,
                "reason": "",
                "steps": [
                    {
                        "capability_name": name,
                        "parameters": {"location_name": "table"}
                        if name == "navigate_to_location"
                        else {},
                    }
                    for name in names
                ],
            }
        )

    def test_plan_within_the_limit_is_unchanged(self, registry):
        backend = MockBackend(self._reply("stabilize_robot", "navigate_to_location"))
        plan = GroundingEngine(registry, backend, auto_chain=False, max_plan_steps=2).ground("go")
        assert plan.feasible
        assert len(plan.steps) == 2

    def test_longer_plan_is_infeasible(self, registry):
        backend = MockBackend(self._reply(*["stabilize_robot"] * 3))
        plan = GroundingEngine(registry, backend, auto_chain=False, max_plan_steps=2).ground("go")
        assert not plan.feasible
        assert plan.steps == []
        assert plan.error_code == ErrorCode.PLAN_TOO_LONG
        assert plan.error_details == {"steps": 3, "max_plan_steps": 2}
        assert "3 steps" in plan.reason and "limit of 2" in plan.reason
        with pytest.raises(InfeasibleError, match="max_plan_steps"):
            plan.raise_if_infeasible()

    def test_auto_chained_steps_count(self, registry):
        # One step from the LLM, plus stabilize_robot inserted to meet its precondition
        backend = MockBackend(self._reply("navigate_to_location"))
        plan = GroundingEngine(registry, backend, auto_chain=True, max_plan_steps=1).ground("go")
        assert plan.error_code == ErrorCode.PLAN_TOO_LONG
        assert plan.error_details["steps"] == 2

    def test_llm_is_told_the_limit(self, registry):
        backend = MockBackend(self._reply("stabilize_robot"))
        GroundingEngine(registry, backend, auto_chain=False, max_plan_steps=7).ground("go")
        system = backend.last_messages[0]["content"]
        assert "Use at most 7 steps in total" in system

    def test_structured_prompt_is_told_the_limit_too(self, registry):
        backend = MockBackend(self._reply("stabilize_robot"), structured=True)
        GroundingEngine(registry, backend, auto_chain=False, max_plan_steps=7).ground("go")
        assert backend.last_schema is not None
        assert "Use at most 7 steps in total" in backend.last_messages[0]["content"]

    def test_zero_means_no_limit(self, registry):
        backend = MockBackend(self._reply(*["stabilize_robot"] * 30))
        plan = GroundingEngine(registry, backend, auto_chain=False).ground("go")
        assert plan.feasible
        assert len(plan.steps) == 30
        assert "Use at most" not in backend.last_messages[0]["content"]

    @pytest.mark.parametrize("bad", [-1, 2.5, True, "3"])
    def test_invalid_limit_is_rejected(self, registry, bad):
        with pytest.raises((TypeError, ValueError)):
            GroundingEngine(registry, MockBackend(""), max_plan_steps=bad)


class TestAutoChainValidation:
    """Auto-inserted prerequisite steps are validated like LLM steps (issue #31)."""

    @staticmethod
    def _plan(*steps):
        return json.dumps(
            {
                "feasible": True,
                "reason": "",
                "steps": [
                    {"capability_name": name, "parameters": params, "rationale": ""}
                    for name, params in steps
                ],
            }
        )

    @staticmethod
    def _charging_registry(station_required=True):
        r = CapabilityRegistry()
        r.register(
            Capability(
                name="dock",
                description="Docks at a charging station",
                ros_action="robot/dock",
                parameters=[
                    CapabilityParameter(
                        "station",
                        "string",
                        "Which station",
                        required=station_required,
                        default=None if station_required else "station_a",
                    ),
                    CapabilityParameter("speed", "float", "Approach speed", False, 0.2),
                ],
                postconditions=["docked"],
            )
        )
        r.register(
            Capability(
                name="charge",
                description="Charges the battery",
                ros_action="robot/charge",
                preconditions=["docked"],
                postconditions=["charged"],
            )
        )
        return r

    def test_missing_required_param_makes_plan_infeasible(self):
        engine = GroundingEngine(self._charging_registry(), MockBackend(self._plan(("charge", {}))))
        plan = engine.ground("charge the battery")
        assert plan.feasible is False
        assert plan.steps == []
        assert "'dock'" in plan.reason
        assert "'station'" in plan.reason
        assert "'charge'" in plan.reason

    def test_missing_required_param_rejected_without_validate_params(self):
        engine = GroundingEngine(
            self._charging_registry(),
            MockBackend(self._plan(("charge", {}))),
            validate_params=False,
        )
        plan = engine.ground("charge the battery")
        assert plan.feasible is False
        assert "'station'" in plan.reason

    def test_inserted_step_gets_defaults(self):
        engine = GroundingEngine(
            self._charging_registry(station_required=False),
            MockBackend(self._plan(("charge", {}))),
        )
        plan = engine.ground("charge the battery")
        assert plan.feasible is True
        assert [s.capability_name for s in plan.steps] == ["dock", "charge"]
        assert plan.steps[0].parameters == {"station": "station_a", "speed": 0.2}

    def test_llm_supplied_prerequisite_is_not_duplicated(self):
        engine = GroundingEngine(
            self._charging_registry(),
            MockBackend(self._plan(("dock", {"station": "b"}), ("charge", {}))),
        )
        plan = engine.ground("dock at b and charge")
        assert plan.feasible is True
        assert [s.capability_name for s in plan.steps] == ["dock", "charge"]
        assert plan.steps[0].parameters["station"] == "b"

    def test_inserted_postconditions_are_tracked(self):
        # 'prepare' produces both tokens. 'other' also produces 'calibrated' and is
        # registered first, so if the state ignored prepare's postconditions, the
        # chainer would insert 'other' before 'measure' as well.
        r = CapabilityRegistry()
        r.register(
            Capability(
                name="other", description="d", ros_action="a/o", postconditions=["calibrated"]
            )
        )
        r.register(
            Capability(
                name="prepare",
                description="d",
                ros_action="a/p",
                postconditions=["powered", "calibrated"],
            )
        )
        r.register(
            Capability(name="move", description="d", ros_action="a/m", preconditions=["powered"])
        )
        r.register(
            Capability(
                name="measure", description="d", ros_action="a/s", preconditions=["calibrated"]
            )
        )
        engine = GroundingEngine(r, MockBackend(self._plan(("move", {}), ("measure", {}))))
        plan = engine.ground("move then measure")
        assert plan.feasible is True
        assert [s.capability_name for s in plan.steps] == ["prepare", "move", "measure"]

    def test_producer_later_in_plan_is_out_of_order(self, registry):
        engine = GroundingEngine(
            registry,
            MockBackend(
                self._plan(
                    ("navigate_to_location", {"location_name": "table"}),
                    ("stabilize_robot", {}),
                )
            ),
        )
        plan = engine.ground("go to the table")
        assert plan.feasible is False
        assert plan.steps == []
        assert "out of order" in plan.reason
        assert "'robot_is_balanced'" in plan.reason
        assert "'stabilize_robot' (step 2)" in plan.reason

    def test_indirect_producer_later_in_plan_is_out_of_order(self):
        # goal needs mid_done (from mid), mid needs ready (from prep). The plan has
        # prep only after goal, so chaining goal would run prep twice.
        r = CapabilityRegistry()
        r.register(
            Capability(name="prep", description="d", ros_action="a/p", postconditions=["ready"])
        )
        r.register(
            Capability(
                name="mid",
                description="d",
                ros_action="a/m",
                preconditions=["ready"],
                postconditions=["mid_done"],
            )
        )
        r.register(
            Capability(name="goal", description="d", ros_action="a/g", preconditions=["mid_done"])
        )
        engine = GroundingEngine(r, MockBackend(self._plan(("goal", {}), ("prep", {}))))
        plan = engine.ground("do the goal")
        assert plan.feasible is False
        assert "'ready'" in plan.reason
        assert "'prep' (step 2)" in plan.reason

    def test_infeasible_plan(self, registry):
        mock_response = json.dumps(
            {
                "feasible": False,
                "reason": "No capability for flying.",
                "steps": [],
            }
        )
        engine = GroundingEngine(registry, MockBackend(mock_response))
        plan = engine.ground("fly to the moon")
        assert plan.feasible is False
        assert "flying" in plan.reason

    def test_hallucinated_capability_caught(self, registry):
        mock_response = json.dumps(
            {
                "feasible": True,
                "reason": "",
                "steps": [
                    {
                        "capability_name": "nonexistent_capability",
                        "parameters": {},
                        "rationale": "test",
                    }
                ],
            }
        )
        engine = GroundingEngine(registry, MockBackend(mock_response))
        plan = engine.ground("do something fake")
        assert plan.feasible is False
        assert "hallucination" in plan.reason.lower() or "unknown" in plan.reason.lower()

    @pytest.mark.parametrize(
        ("response", "expected_reason"),
        [
            ('{"feasible": "false", "steps": []}', "'feasible' must be a boolean"),
            ('{"feasible": 1, "steps": []}', "'feasible' must be a boolean"),
            ('{"steps": {}}', "'steps' must be a list"),
            ('{"steps": [null]}', "steps[0] must be an object"),
            (
                '{"steps": [{"capability_name": "navigate_to_location", "parameters": []}]}',
                "steps[0].parameters must be an object",
            ),
            ("[]", "top-level JSON value must be an object"),
        ],
    )
    def test_malformed_response_shapes_are_infeasible(self, registry, response, expected_reason):
        engine = GroundingEngine(registry, MockBackend(response), auto_chain=False)
        plan = engine.ground("anything")

        assert plan.feasible is False
        assert plan.steps == []
        assert expected_reason in plan.reason

    def test_invalid_json_from_llm(self, registry):
        engine = GroundingEngine(registry, MockBackend("this is not json"))
        plan = engine.ground("anything")
        assert plan.feasible is False
        assert "JSON" in plan.reason


class TestPlanCache:
    def test_uncopyable_plan_is_returned_without_caching(self, cache_engine, basic_capability):
        # JSON and the prompt accept this depth, but recursive deepcopy exceeds
        # the Python recursion limit. The cache must not turn success into failure.
        value = []
        for _ in range(sys.getrecursionlimit() // 2 + 50):
            value = [value]
        basic_capability.parameters.append(
            CapabilityParameter("fallback", "object", "Fallback", required=False, default=value)
        )
        engine, backend, _ = cache_engine()

        assert engine.ground("go to the table").feasible
        assert engine.ground("go to the table").feasible
        assert backend.complete.call_count == 2
        assert not engine._plan_cache

    def test_failed_cache_hit_copy_regenerates_plan(self, cache_engine, monkeypatch):
        engine, backend, _ = cache_engine()
        expected = engine.ground("go to the table")
        copier = Mock(side_effect=[TypeError("cannot copy cached plan"), deepcopy(expected)])
        monkeypatch.setattr("ros2_lingua_core.grounding.deepcopy", copier)

        assert engine.ground("go to the table") == expected
        assert backend.complete.call_count == 2
        assert len(engine._plan_cache) == 1

        monkeypatch.setattr("ros2_lingua_core.grounding.deepcopy", deepcopy)
        assert engine.ground("go to the table") == expected
        assert backend.complete.call_count == 2

    @pytest.mark.parametrize("field", ["metadata", "default"])
    @pytest.mark.parametrize("value_kind", ["path", "mixed-keys", "cycle"])
    def test_unserializable_definitions_bypass_cache(
        self, cache_engine, basic_capability, field, value_kind
    ):
        parameter = CapabilityParameter("fallback", "object", "Fallback", required=False)
        basic_capability.parameters.append(parameter)
        engine, backend, _ = cache_engine()
        expected = engine.ground("go to the table")
        assert expected.feasible

        if value_kind == "path":
            value = Path("maps/floor.yaml")
        elif value_kind == "mixed-keys":
            value = {1: 0.5, "default": 0.2}
        else:
            value = []
            value.append(value)

        if field == "metadata":
            basic_capability.metadata = {"configuration": value}
        else:
            parameter.default = value

        for _ in range(2):
            plan = engine.ground("go to the table")
            assert plan.feasible
            if field == "default":
                fallback = plan.steps[-1].parameters["fallback"]
                if value_kind == "cycle":
                    assert fallback[0] is fallback
                else:
                    assert fallback == value
        assert backend.complete.call_count == 3
        assert len(engine._plan_cache) == 1

        # Bypassing an unsafe key must neither reuse nor overwrite an existing entry.
        basic_capability.metadata = {}
        parameter.default = None
        assert engine.ground("go to the table") == expected
        assert backend.complete.call_count == 3

    def test_identical_request_uses_cached_chained_plan(self, cache_engine):
        engine, backend, _ = cache_engine()
        first = engine.ground("go to the table")
        second = engine.ground("go to the table")

        assert first.feasible
        assert [step.capability_name for step in first.steps] == [
            "stabilize_robot",
            "navigate_to_location",
        ]
        assert second == first
        assert second is not first
        assert backend.complete.call_count == 1

    @pytest.mark.parametrize(
        "response",
        [
            pytest.param("not JSON", id="invalid-json"),
            pytest.param('{"feasible": false, "reason": "try again"}', id="infeasible"),
            pytest.param('{"steps": {}}', id="invalid-shape"),
            pytest.param('{"steps": [{"capability_name": "missing"}]}', id="unknown-capability"),
            pytest.param(
                '{"steps": [{"capability_name": "navigate_to_location", "parameters": {}}]}',
                id="invalid-parameters",
            ),
            pytest.param('{"steps": [{"capability_name": "blocked"}]}', id="chaining-failure"),
        ],
    )
    def test_failed_plan_is_retried_on_next_request(self, cache_engine, registry, response):
        registry.register(
            Capability(
                name="blocked",
                description="Has an unavailable prerequisite",
                ros_action="robot/blocked",
                preconditions=["unavailable"],
            )
        )
        engine, backend, _ = cache_engine()
        backend.complete.side_effect = [response, backend.complete.return_value]

        assert not engine.ground("go to the table").feasible
        assert engine.ground("go to the table").feasible
        assert engine.ground("go to the table").feasible
        assert backend.complete.call_count == 2

    def test_backend_error_is_retried_on_next_request(self, cache_engine):
        from ros2_lingua_core import LLMTimeoutError

        engine, backend, _ = cache_engine()
        backend.complete.side_effect = [LLMTimeoutError("timed out"), backend.complete.return_value]

        assert not engine.ground("go to the table").feasible
        assert engine.ground("go to the table").feasible
        assert engine.ground("go to the table").feasible
        assert backend.complete.call_count == 2

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("description", "Navigate carefully to a named location"),
            ("ros_action", "robot/new_navigate"),
            ("ros_service", "robot/navigate_service"),
            ("preconditions", ["robot_is_balanced", "door_open"]),
            ("postconditions", ["robot_at_table"]),
            ("metadata", {"limits": {"speed": 0.5}}),
            ("tags", ["indoor"]),
        ],
    )
    def test_capability_definition_change_misses_cache(
        self, cache_engine, registry, basic_capability, field, value
    ):
        registry.set_state("door_open")
        engine, backend, _ = cache_engine()
        assert engine.ground("go to the table").feasible

        updated = deepcopy(basic_capability)
        setattr(updated, field, value)
        if field == "ros_service":
            updated.ros_action = None
        registry.update(updated)

        assert engine.ground("go to the table").feasible
        assert backend.complete.call_count == 2

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("name", "destination"),
            ("type", "int"),
            ("description", "Destination name or number"),
            ("required", False),
            ("default", "door"),
        ],
    )
    def test_parameter_definition_change_misses_cache(
        self, cache_engine, basic_capability, field, value
    ):
        engine, backend, _ = cache_engine()
        assert engine.ground("go to the table").feasible

        # In-place changes must also be detected, without registry.update().
        setattr(basic_capability.parameters[0], field, value)
        engine.ground("go to the table")
        assert backend.complete.call_count == 2

    def test_filtered_out_capability_change_misses_cache(self, cache_engine, stabilize_capability):
        engine, backend, _ = cache_engine()
        assert engine.ground("go to the table", tag_filter=["locomotion"]).feasible
        stabilize_capability.description = "Balance carefully before navigating"
        assert engine.ground("go to the table", tag_filter=["locomotion"]).feasible
        assert backend.complete.call_count == 2

    def test_state_change_recomputes_prerequisites(self, cache_engine, registry):
        engine, backend, _ = cache_engine()
        assert len(engine.ground("go to the table").steps) == 2
        registry.set_state("robot_is_balanced")
        assert len(engine.ground("go to the table").steps) == 1
        assert backend.complete.call_count == 2

    @pytest.mark.parametrize(
        ("first_filter", "second_filter"),
        [(None, []), (None, ["locomotion"]), (["locomotion"], ["balance"])],
    )
    def test_tag_filter_change_misses_cache(self, cache_engine, first_filter, second_filter):
        engine, backend, _ = cache_engine()
        engine.ground("go to the table", tag_filter=first_filter)
        engine.ground("go to the table", tag_filter=second_filter)
        engine.ground("go to the table", tag_filter=second_filter)
        assert backend.complete.call_count == 2
        first_prompt = backend.complete.call_args_list[0].args[0][0]["content"]
        second_prompt = backend.complete.call_args_list[1].args[0][0]["content"]
        assert first_prompt != second_prompt

    def test_mutating_filter_list_misses_cache(self, cache_engine):
        engine, backend, _ = cache_engine()
        tags = ["locomotion"]
        engine.ground("go to the table", tag_filter=tags)
        tags[:] = ["balance"]
        engine.ground("go to the table", tag_filter=tags)
        assert backend.complete.call_count == 2

    @pytest.mark.parametrize("mutate_cache_hit", [False, True], ids=["first-result", "cache-hit"])
    def test_returned_plan_mutations_do_not_change_cache(self, cache_engine, mutate_cache_hit):
        engine, backend, _ = cache_engine()
        result = engine.ground("go to the table")
        expected = deepcopy(result)
        if mutate_cache_hit:
            result = engine.ground("go to the table")

        result.original_instruction = "changed"
        result.feasible = False
        result.reason = "changed"
        result.steps[-1].parameters["route"]["points"].append(3)
        result.steps[-1].rationale = "changed"
        result.steps[-1].capability_name = "changed"
        result.steps.pop(0)

        assert engine.ground("go to the table") == expected
        assert backend.complete.call_count == 1

    def test_ttl_expires_from_insertion_not_last_hit(self, cache_engine):
        engine, backend, clock = cache_engine()
        engine.ground("go to the table")
        clock.now += 9
        engine.ground("go to the table")
        assert backend.complete.call_count == 1

        clock.now += 1
        engine.ground("go to the table")
        assert backend.complete.call_count == 2
        clock.now += 9
        engine.ground("go to the table")
        assert backend.complete.call_count == 2

    def test_ttl_uses_completion_time(self, cache_engine):
        engine, backend, clock = cache_engine()

        def slow_response(messages):
            clock.now += 20
            return backend.complete.return_value

        backend.complete.side_effect = slow_response
        engine.ground("go to the table")
        clock.now += 9
        engine.ground("go to the table")
        assert backend.complete.call_count == 1

    def test_ttl_is_unaffected_by_wall_clock_changes(self, cache_engine, monkeypatch):
        engine, backend, clock = cache_engine()
        engine.ground("go to the table")
        monkeypatch.setattr("ros2_lingua_core.grounding.time.time", lambda: 0.0)
        clock.now += 11
        engine.ground("go to the table")
        assert backend.complete.call_count == 2

    @pytest.mark.parametrize("ttl", [0, -1])
    def test_nonpositive_ttl_disables_cache(self, cache_engine, ttl):
        engine, backend, _ = cache_engine(cache_ttl_sec=ttl)
        engine.ground("go to the table")
        engine.ground("go to the table")
        assert backend.complete.call_count == 2
        assert not engine._plan_cache

    def test_lru_hit_protects_entry_from_eviction(self, cache_engine):
        engine, backend, _ = cache_engine(cache_max_size=2)
        for instruction in ["A", "B", "A", "C", "A", "C"]:
            assert engine.ground(instruction).feasible
        assert backend.complete.call_count == 3
        assert len(engine._plan_cache) == 2

        engine.ground("B")
        assert backend.complete.call_count == 4
        assert len(engine._plan_cache) == 2

    def test_default_cache_size_is_bounded(self, cache_engine):
        engine, backend, _ = cache_engine()
        for index in range(129):
            assert engine.ground(f"request {index}").feasible
        assert len(engine._plan_cache) == 128
        engine.ground("request 0")
        assert backend.complete.call_count == 130

    @pytest.mark.parametrize("size", [0, -1])
    def test_nonpositive_size_disables_cache(self, cache_engine, size):
        engine, backend, _ = cache_engine(cache_max_size=size)
        engine.ground("go to the table")
        engine.ground("go to the table")
        assert backend.complete.call_count == 2
        assert not engine._plan_cache

    def test_failure_does_not_evict_successful_plan(self, cache_engine):
        engine, backend, _ = cache_engine(cache_max_size=1)
        engine.ground("go to the table")
        backend.complete.return_value = '{"feasible": false}'
        assert not engine.ground("impossible").feasible
        assert engine.ground("go to the table").feasible
        assert backend.complete.call_count == 2
        assert len(engine._plan_cache) == 1


class TestStructuredGrounding:
    def test_structured_backend_gets_schema_and_structured_prompt(self):
        backend = MockBackend(
            _plan_json(("navigate_to_location", {"location_name": "table", "speed": 0.8})),
            structured=True,
        )
        engine = GroundingEngine(_structured_registry(), backend, auto_chain=False)

        plan = engine.ground("go to the table", tag_filter=["locomotion"])

        assert plan.feasible
        assert plan.steps[0].parameters == {"location_name": "table", "speed": 0.8}
        names = [
            v["properties"]["capability_name"]["enum"][0] for v in _variants(backend.last_schema)
        ]
        assert names == ["navigate_to_location", "say"]
        system_prompt = backend.last_messages[0]["content"]
        assert "Response format" not in system_prompt
        assert "use null" in system_prompt

    def test_null_optional_parameter_gets_its_default(self):
        backend = MockBackend(
            _plan_json(("navigate_to_location", {"location_name": "door", "speed": None})),
            structured=True,
        )
        plan = GroundingEngine(_structured_registry(), backend, auto_chain=False).ground("go")
        assert plan.steps[0].parameters == {"location_name": "door", "speed": 0.5}

    def test_structured_reply_still_checked_against_registry(self):
        registry = _structured_registry()
        cases = [
            (("fly_away", {}), ErrorCode.UNKNOWN_CAPABILITY),
            (
                ("navigate_to_location", {"location_name": "table", "speed": 5.0}),
                ErrorCode.INVALID_PARAMETERS,
            ),
            (
                ("navigate_to_location", {"location_name": "kitchen", "speed": None}),
                ErrorCode.INVALID_PARAMETERS,
            ),
            (("say", {"message": None}), ErrorCode.INVALID_PARAMETERS),
        ]
        for step, code in cases:
            backend = MockBackend(_plan_json(step), structured=True)
            plan = GroundingEngine(registry, backend, auto_chain=False).ground("do it")
            assert not plan.feasible, step
            assert plan.error_code == code, step

    def test_structured_reply_is_auto_chained(self):
        backend = MockBackend(
            _plan_json(("navigate_to_location", {"location_name": "table", "speed": None})),
            structured=True,
        )
        plan = GroundingEngine(_structured_registry(), backend).ground("go to the table")
        assert [s.capability_name for s in plan.steps] == [
            "stabilize_robot",
            "navigate_to_location",
        ]

    def test_declined_structured_reply(self):
        backend = MockBackend(_plan_json(feasible=False, reason="No arm"), structured=True)
        plan = GroundingEngine(_structured_registry(), backend).ground("juggle")
        assert not plan.feasible
        assert plan.error_code == ErrorCode.LLM_DECLINED
        assert plan.reason == "No arm"

    def test_backend_with_only_complete_is_unchanged(self):
        class TextOnlyBackend:
            def __init__(self):
                self.messages = None

            def complete(self, messages):
                self.messages = messages
                return _plan_json(("say", {"message": "hi"}))

        backend = TextOnlyBackend()
        plan = GroundingEngine(_structured_registry(), backend).ground("say hi")
        assert plan.feasible
        assert "Response format" in backend.messages[0]["content"]

    def test_mock_backend_is_text_only_by_default(self):
        backend = MockBackend(_plan_json(("say", {"message": "hi"})))
        plan = GroundingEngine(_structured_registry(), backend).ground("say hi")
        assert plan.feasible
        assert backend.last_schema is None

    def test_engine_option_turns_structured_output_off(self):
        backend = MockBackend(_plan_json(("say", {"message": "hi"})), structured=True)
        engine = GroundingEngine(_structured_registry(), backend, structured_output=False)
        assert engine.ground("say hi").feasible
        assert backend.last_schema is None
        assert "Response format" in backend.last_messages[0]["content"]

    def test_rejected_schema_falls_back_to_text_for_good(self):
        from ros2_lingua_core import StructuredOutputError

        class PickyBackend:
            structured_calls = 0
            prompts: list = []

            def complete_structured(self, messages, schema):
                self.structured_calls += 1
                raise StructuredOutputError("schema not supported")

            def complete(self, messages):
                self.prompts.append(messages[0]["content"])
                return _plan_json(("say", {"message": "hi"}))

        backend = PickyBackend()
        engine = GroundingEngine(_structured_registry(), backend, auto_chain=False)

        assert engine.ground("say hi").feasible
        assert engine.ground("say hi again").feasible
        assert backend.structured_calls == 1
        assert all("Response format" in prompt for prompt in backend.prompts)
        assert len(backend.prompts) == 2

    def test_structured_text_reply_that_is_not_json_is_retried(self, monkeypatch):
        import time

        monkeypatch.setattr(time, "sleep", lambda _: None)
        backend = MockBackend("Sure! Here is the plan.", structured=True)
        engine = GroundingEngine(_structured_registry(), backend, max_retries=2, retry_delay=0)
        plan = engine.ground("say hi")
        assert plan.error_code == ErrorCode.INVALID_LLM_RESPONSE
        assert backend._call_count == 2

    def test_structured_output_error_is_never_retried(self):
        from ros2_lingua_core import RetryConfig, StructuredOutputError
        from ros2_lingua_core.backends import _with_retry

        calls = 0

        def rejected():
            nonlocal calls
            calls += 1
            raise StructuredOutputError("bad schema")

        with pytest.raises(StructuredOutputError):
            _with_retry(rejected, RetryConfig(max_retries=5, base_delay_sec=0), "test")
        assert calls == 1


class TestGroundingRobustness:
    def test_empty_registry_returns_infeasible(self):

        from ros2_lingua_core import CapabilityRegistry, GroundingEngine, MockBackend

        r = CapabilityRegistry()
        engine = GroundingEngine(r, MockBackend("{}"), auto_chain=False)
        plan = engine.ground("do something")
        assert not plan.feasible
        assert "registered" in plan.reason.lower()

    def test_grounding_engine_retry_params(self):
        import json

        from ros2_lingua_core import Capability, CapabilityRegistry, GroundingEngine, MockBackend

        r = CapabilityRegistry()
        r.register(Capability(name="nav", description="d", ros_action="a/b"))
        mock = MockBackend(
            json.dumps(
                {
                    "feasible": True,
                    "reason": "",
                    "steps": [{"capability_name": "nav", "parameters": {}, "rationale": "go"}],
                }
            )
        )
        # Verify max_retries and retry params are accepted
        engine = GroundingEngine(
            r, mock, auto_chain=False, max_retries=5, retry_delay=0.1, retry_backoff=1.5
        )
        plan = engine.ground("do nav")
        assert plan.feasible

    def test_grounding_engine_does_not_retry_model_errors(self, registry):
        from ros2_lingua_core import LLMModelNotFoundError

        class FailingBackend:
            calls = 0

            def complete(self, messages):
                self.calls += 1
                raise LLMModelNotFoundError("model not found")

        backend = FailingBackend()
        engine = GroundingEngine(registry, backend, auto_chain=False, max_retries=3, retry_delay=0)

        plan = engine.ground("go to the table")

        assert not plan.feasible
        assert backend.calls == 1
        assert "model not found" in plan.reason

    def test_grounding_engine_retries_only_invalid_json(self, registry):
        import json

        class ResponseSequenceBackend:
            def __init__(self):
                self.responses = iter(
                    [
                        "not json",
                        json.dumps(
                            {
                                "feasible": True,
                                "reason": "",
                                "steps": [
                                    {
                                        "capability_name": "navigate_to_location",
                                        "parameters": {"location_name": "table"},
                                        "rationale": "go",
                                    }
                                ],
                            }
                        ),
                    ]
                )
                self.calls = 0

            def complete(self, messages):
                self.calls += 1
                return next(self.responses)

        backend = ResponseSequenceBackend()
        engine = GroundingEngine(registry, backend, auto_chain=False, max_retries=2, retry_delay=0)

        plan = engine.ground("go to the table")

        assert plan.feasible
        assert backend.calls == 2
