"""Unit tests for capability registry, state tokens, and backward chaining."""

import json

import pytest

from ros2_lingua_core import (
    Capability,
    CapabilityParameter,
    CapabilityRegistry,
    ErrorCode,
    GroundingEngine,
    MockBackend,
)


class TestCapabilityRegistry:
    def test_register_and_retrieve(self, basic_capability):
        r = CapabilityRegistry()
        r.register(basic_capability)
        assert r.get("navigate_to_location") is not None

    def test_duplicate_registration_raises(self, basic_capability):
        r = CapabilityRegistry()
        r.register(basic_capability)
        with pytest.raises(ValueError, match="already registered"):
            r.register(basic_capability)

    def test_update_overwrites(self, basic_capability):
        r = CapabilityRegistry()
        r.register(basic_capability)
        r.update(basic_capability)  # should not raise
        assert r.get("navigate_to_location") is not None

    def test_state_management(self):
        r = CapabilityRegistry()
        r.set_state("robot_is_balanced")
        assert "robot_is_balanced" in r.get_state()
        r.clear_state("robot_is_balanced")
        assert "robot_is_balanced" not in r.get_state()

    def test_apply_state_changes_keeps_other_tokens(self):
        r = CapabilityRegistry()
        r.update_state({"battery_ok", "door_open"})
        r.apply_state_changes(set_tokens=["at_table", "both"], clear_tokens=["door_open", "both"])
        # A token in both lists is cleared, as on the grounding node.
        assert r.get_state() == {"battery_ok", "at_table"}

    def test_preconditions_satisfied(self, registry):
        registry.set_state("robot_is_balanced")
        assert registry.is_satisfied(["robot_is_balanced"]) is True
        assert registry.is_satisfied(["robot_is_balanced", "arm_is_free"]) is False

    def test_llm_context_contains_all_caps(self, registry):
        context = registry.to_llm_context()
        assert "navigate_to_location" in context
        assert "stabilize_robot" in context

    def test_concurrent_reads_and_writes(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        from time import sleep

        registry = CapabilityRegistry()
        for index in range(64):
            registry.update(
                Capability(
                    name=f"cap_{index}",
                    description="concurrent capability",
                    ros_action="robot/action",
                    tags=["concurrency"],
                )
            )
        registry.update(Capability(name="goal", description="goal", ros_action="robot/goal"))

        start = Barrier(4)

        def writer():
            start.wait(timeout=5)
            for index in range(1000):
                name = f"cap_{index % 64}"
                registry.update(
                    Capability(
                        name=name,
                        description="updated capability",
                        ros_action="robot/action",
                        tags=["concurrency"],
                    )
                )
                if index % 2:
                    registry.unregister(name)
                registry.set_state(f"state_{index % 8}")
                if index % 3 == 0:
                    registry.clear_state(f"state_{index % 8}")
                if index % 10 == 0:
                    sleep(0)

        def reader():
            start.wait(timeout=5)
            for index in range(500):
                registry.get_all()
                registry.names()
                registry.get_by_tag("concurrency")
                registry.get_by_tags(["concurrency"])
                registry.get_all_tags()
                registry.get_untagged()
                registry.get_state()
                registry.is_satisfied(["state_1"])
                registry.to_llm_context(tags=["concurrency"])
                registry.resolve_chain("goal")
                if index % 10 == 0:
                    sleep(0)

        with ThreadPoolExecutor(max_workers=4) as executor:
            tasks = [executor.submit(writer)] + [executor.submit(reader) for _ in range(3)]
            for task in tasks:
                task.result(timeout=15)


class TestStateTokens:
    """State tokens with arguments and delete_conditions (issue #52)."""

    # ── tokens helpers ────────────────────────────────────────

    def test_instantiate(self):
        from ros2_lingua_core import tokens

        assert tokens.instantiate("at({location_name})", {"location_name": "table"}) == "at(table)"
        assert tokens.instantiate("robot_is_balanced", {}) == "robot_is_balanced"
        assert tokens.instantiate("at({*})", {}) == "at(*)"
        assert tokens.instantiate("lights({on})", {"on": True}) == "lights(true)"
        with pytest.raises(KeyError):
            tokens.instantiate("at({location_name})", {})

    def test_match_binds_placeholders(self):
        from ros2_lingua_core import tokens

        assert tokens.match("at({location_name})", "at(table)") == {"location_name": "table"}
        assert tokens.match("at({location_name})", "near(table)") is None
        assert tokens.match("robot_is_balanced", "robot_is_balanced") == {}
        assert tokens.match("robot_is_balanced", "robot_is_ready") is None
        # A repeated placeholder must take the same value both times
        assert tokens.match("same({x},{x})", "same(a,a)") == {"x": "a"}
        assert tokens.match("same({x},{x})", "same(a,b)") is None
        # Literal text is matched literally, not as a regex
        assert tokens.match("a.b({x})", "aXb(1)") is None

    def test_patterns_and_apply_order(self):
        from ros2_lingua_core import tokens

        assert tokens.matches_pattern("at(*)", "at(kitchen)")
        assert not tokens.matches_pattern("at(*)", "near(kitchen)")
        assert tokens.matches_pattern("arm_is_free", "arm_is_free")

        state = {"at(kitchen)", "arm_is_free"}
        # A pattern clear goes before the sets, so moving works in one change
        tokens.apply_changes(state, ["at(table)"], ["at(*)"])
        assert state == {"at(table)", "arm_is_free"}
        # An exact token in both lists is still cleared
        tokens.apply_changes(state, ["x"], ["x"])
        assert "x" not in state

    # ── schema checks ─────────────────────────────────────────

    @staticmethod
    def _nav(**overrides):
        fields = {
            "name": "navigate",
            "description": "Go somewhere",
            "ros_action": "r/nav",
            "parameters": [CapabilityParameter("location_name", "string", "Where")],
            "postconditions": ["at({location_name})"],
            "delete_conditions": ["at({*})"],
        }
        fields.update(overrides)
        return Capability(**fields)

    def test_valid_templates_register(self):
        r = CapabilityRegistry()
        r.register(self._nav())

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"postconditions": ["at({where})"]}, "not one of the capability's parameters"),
            ({"postconditions": ["at({*})"]}, "only allowed in delete_conditions"),
            ({"preconditions": ["at({location_name)"]}, "unbalanced braces"),
            ({"delete_conditions": ["at({bad name})"]}, "invalid placeholder"),
            (
                {
                    "parameters": [
                        CapabilityParameter("location_name", "string", "Where", required=False)
                    ]
                },
                "optional with no default",
            ),
        ],
    )
    def test_malformed_templates_are_rejected(self, overrides, message):
        with pytest.raises(ValueError, match=message):
            CapabilityRegistry().register(self._nav(**overrides))

    def test_optional_parameter_with_default_is_fine(self):
        param = CapabilityParameter(
            "location_name", "string", "Where", required=False, default="home"
        )
        CapabilityRegistry().register(self._nav(parameters=[param]))

    def test_round_trip_and_old_json(self):
        cap = self._nav()
        again = Capability.from_dict(cap.to_dict())
        assert again.delete_conditions == ["at({*})"]
        old = cap.to_dict()
        del old["delete_conditions"]
        assert Capability.from_dict(old).delete_conditions == []

    def test_llm_description_shows_templates(self):
        text = self._nav().to_llm_description()
        assert "produces: at({location_name})" in text
        assert "makes false: at({*})" in text

    # ── chaining ──────────────────────────────────────────────

    @staticmethod
    def _world():
        location = CapabilityParameter(
            "location_name", "string", "Where", enum=["kitchen", "table"]
        )
        r = CapabilityRegistry()
        r.register(
            Capability(
                name="navigate",
                description="Go somewhere",
                ros_action="r/nav",
                parameters=[location],
                postconditions=["at({location_name})"],
                delete_conditions=["at({*})"],
            )
        )
        r.register(
            Capability(
                name="pick",
                description="Pick something up there",
                ros_action="r/pick",
                parameters=[CapabilityParameter("location_name", "string", "Where")],
                preconditions=["at({location_name})", "arm_is_free"],
                postconditions=["holding"],
                delete_conditions=["arm_is_free"],
            )
        )
        r.update_state({"at(kitchen)", "arm_is_free"})
        return r

    def test_issue_repro_wrong_location_inserts_navigation(self):
        """At the kitchen, picking at the table needs a navigate(table) first."""
        r = self._world()
        steps = r.resolve_steps("pick", parameters={"location_name": "table"})
        assert [(c.name, p) for c, p in steps] == [
            ("navigate", {"location_name": "table"}),
            ("pick", {"location_name": "table"}),
        ]
        assert [c.name for c in r.resolve_chain("pick", parameters={"location_name": "table"})] == [
            "navigate",
            "pick",
        ]

    def test_right_location_inserts_nothing(self):
        r = self._world()
        assert [
            c.name for c in r.resolve_chain("pick", parameters={"location_name": "kitchen"})
        ] == ["pick"]

    def test_plain_tokens_unchanged(self):
        r = CapabilityRegistry()
        r.register(
            Capability(name="stand", description="Stand", ros_action="r/s", postconditions=["up"])
        )
        r.register(
            Capability(name="walk", description="Walk", ros_action="r/w", preconditions=["up"])
        )
        assert [c.name for c in r.resolve_chain("walk", current_state=set())] == ["stand", "walk"]

    def test_registry_state_clears_patterns(self):
        r = self._world()
        r.apply_state_changes({"at(table)"}, {"at(*)"})
        assert r.get_state() == {"at(table)", "arm_is_free"}

    @staticmethod
    def _ground(registry, *steps, **engine_args):
        response = json.dumps(
            {
                "feasible": True,
                "steps": [{"capability_name": n, "parameters": p} for n, p in steps],
            }
        )
        return GroundingEngine(registry, MockBackend(response), **engine_args).ground("x")

    def test_engine_inserts_navigation_with_bound_location(self):
        plan = self._ground(self._world(), ("pick", {"location_name": "table"}))
        assert plan.feasible, plan.reason
        assert [(s.capability_name, s.parameters) for s in plan.steps] == [
            ("navigate", {"location_name": "table"}),
            ("pick", {"location_name": "table"}),
        ]
        assert "Auto-inserted" in plan.steps[0].rationale

    def test_engine_simulates_delete_effects(self):
        """After one pick the arm is no longer free, and nothing frees it."""
        plan = self._ground(
            self._world(),
            ("pick", {"location_name": "kitchen"}),
            ("pick", {"location_name": "kitchen"}),
        )
        assert plan.error_code == ErrorCode.UNSATISFIED_PRECONDITION
        assert "arm_is_free" in plan.reason

    def test_engine_moves_between_locations(self):
        """navigate clears at(kitchen), so coming back needs another navigate."""
        plan = self._ground(
            self._world(),
            ("pick", {"location_name": "table"}),
            ("navigate", {"location_name": "kitchen"}),
        )
        assert plan.feasible, plan.reason
        assert [s.capability_name for s in plan.steps] == ["navigate", "pick", "navigate"]

    def test_bound_value_must_satisfy_the_producer(self):
        """The location is bound from the token, then validated: 'garage' isn't allowed."""
        plan = self._ground(self._world(), ("pick", {"location_name": "garage"}))
        assert plan.error_code == ErrorCode.INVALID_PARAMETERS
        assert "can't take the values" in plan.reason
        assert "garage" in plan.reason

    def test_bound_values_are_coerced(self):
        r = CapabilityRegistry()
        r.register(
            Capability(
                name="charge",
                description="Charge to a level",
                ros_action="r/c",
                parameters=[CapabilityParameter("level", "int", "Percent", maximum=100)],
                postconditions=["charged({level})"],
            )
        )
        r.register(
            Capability(
                name="sprint",
                description="Sprint",
                ros_action="r/s",
                parameters=[CapabilityParameter("level", "int", "Needed charge")],
                preconditions=["charged({level})"],
            )
        )
        plan = self._ground(r, ("sprint", {"level": 80}))
        assert plan.feasible, plan.reason
        assert plan.steps[0].capability_name == "charge"
        assert plan.steps[0].parameters == {"level": 80}  # the string "80" became an int

    def test_out_of_order_with_templates(self):
        plan = self._ground(
            self._world(),
            ("pick", {"location_name": "table"}),
            ("navigate", {"location_name": "table"}),
        )
        assert plan.error_code == ErrorCode.OUT_OF_ORDER
        assert "at(table)" in plan.reason


class TestBackwardChaining:
    def test_chain_with_unsatisfied_precondition(self, registry):
        # robot_is_balanced is NOT in state
        # navigate_to_location requires robot_is_balanced
        # stabilize_robot produces robot_is_balanced
        # So chain should be: [stabilize_robot, navigate_to_location]
        chain = registry.resolve_chain("navigate_to_location", current_state=set())
        names = [c.name for c in chain]
        assert names == ["stabilize_robot", "navigate_to_location"]

    def test_chain_with_satisfied_precondition(self, registry):
        # If robot_is_balanced is already true, no need to stabilize
        chain = registry.resolve_chain("navigate_to_location", current_state={"robot_is_balanced"})
        names = [c.name for c in chain]
        assert names == ["navigate_to_location"]

    def test_unsatisfiable_precondition_raises(self):
        r = CapabilityRegistry()
        r.register(
            Capability(
                name="do_thing",
                description="Does a thing",
                ros_action="robot/do_thing",
                preconditions=["impossible_condition"],
                postconditions=[],
            )
        )
        with pytest.raises(ValueError, match="Cannot satisfy precondition"):
            r.resolve_chain("do_thing", current_state=set())

    def test_unsatisfiable_precondition_error_says_what_and_why(self):
        from ros2_lingua_core import UnsatisfiablePreconditionError

        r = CapabilityRegistry()
        r.register(
            Capability(
                name="do_thing",
                description="Does a thing",
                ros_action="robot/do_thing",
                preconditions=["impossible_condition"],
            )
        )
        with pytest.raises(UnsatisfiablePreconditionError) as raised:
            r.resolve_chain("do_thing", current_state=set())
        assert raised.value.precondition == "impossible_condition"
        assert raised.value.required_by == "do_thing"

    def test_circular_dependency_is_still_a_recursion_error(self):
        from ros2_lingua_core import CircularDependencyError

        r = CapabilityRegistry()
        for name, needs, gives in (("a", "b_done", "a_done"), ("b", "a_done", "b_done")):
            r.register(
                Capability(
                    name=name,
                    description=f"Capability {name}",
                    ros_action=f"robot/{name}",
                    preconditions=[needs],
                    postconditions=[gives],
                )
            )
        with pytest.raises(CircularDependencyError):
            r.resolve_chain("a", current_state=set())
        # Code written against the old behaviour keeps working
        with pytest.raises(RecursionError):
            r.resolve_chain("a", current_state=set())
