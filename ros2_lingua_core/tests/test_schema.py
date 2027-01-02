"""Unit tests for ros2_lingua_core.schema."""

import pytest

from ros2_lingua_core import Capability, CapabilityRegistry, GroundingEngine, MockBackend


class TestCapability:
    def test_valid_capability(self, basic_capability):
        basic_capability.validate()  # should not raise

    def test_missing_name_raises(self):
        cap = Capability(name="", description="desc", ros_action="test/action")
        with pytest.raises(ValueError, match="must have a name"):
            cap.validate()

    def test_both_action_and_service_raises(self):
        cap = Capability(
            name="test",
            description="desc",
            ros_action="test/action",
            ros_service="test/service",
        )
        with pytest.raises(ValueError, match="cannot define both"):
            cap.validate()

    def test_neither_action_nor_service_raises(self):
        cap = Capability(name="test", description="desc")
        with pytest.raises(ValueError, match="must define either"):
            cap.validate()

    def test_serialization_roundtrip(self, basic_capability):
        json_str = basic_capability.to_json()
        restored = Capability.from_json(json_str)
        assert restored.name == basic_capability.name
        assert restored.description == basic_capability.description
        assert restored.ros_action == basic_capability.ros_action
        assert len(restored.parameters) == len(basic_capability.parameters)
        assert restored.preconditions == basic_capability.preconditions
        assert restored.postconditions == basic_capability.postconditions

    def test_llm_description_contains_name(self, basic_capability):
        desc = basic_capability.to_llm_description()
        assert "navigate_to_location" in desc
        assert "location_name" in desc


class TestCapabilityTagging:
    def test_tags_in_schema(self):
        cap = Capability(
            name="navigate",
            description="navigates",
            ros_action="a/b",
            tags=["locomotion", "navigation"],
        )
        assert "locomotion" in cap.tags
        assert "navigation" in cap.tags

    def test_tags_serialization_roundtrip(self):
        cap = Capability(
            name="navigate",
            description="navigates",
            ros_action="a/b",
            tags=["locomotion", "outdoor"],
        )
        restored = Capability.from_json(cap.to_json())
        assert restored.tags == ["locomotion", "outdoor"]

    def test_tags_default_empty(self):
        cap = Capability(name="test", description="d", ros_action="a/b")
        assert cap.tags == []

    def test_get_by_tag(self):
        r = CapabilityRegistry()
        r.register(Capability(name="nav", description="d", ros_action="a/b", tags=["locomotion"]))
        r.register(
            Capability(name="pick", description="d", ros_action="a/c", tags=["manipulation"])
        )
        r.register(Capability(name="say", description="d", ros_service="a/d", tags=["speech"]))
        loco = r.get_by_tag("locomotion")
        assert len(loco) == 1
        assert loco[0].name == "nav"

    def test_get_by_tags_any(self):
        r = CapabilityRegistry()
        r.register(Capability(name="nav", description="d", ros_action="a/b", tags=["locomotion"]))
        r.register(
            Capability(name="pick", description="d", ros_action="a/c", tags=["manipulation"])
        )
        r.register(Capability(name="say", description="d", ros_service="a/d", tags=["speech"]))
        result = r.get_by_tags(["locomotion", "manipulation"], match="any")
        names = {c.name for c in result}
        assert names == {"nav", "pick"}

    def test_get_by_tags_all(self):
        r = CapabilityRegistry()
        r.register(
            Capability(
                name="wave", description="d", ros_action="a/b", tags=["manipulation", "social"]
            )
        )
        r.register(
            Capability(name="pick", description="d", ros_action="a/c", tags=["manipulation"])
        )
        result = r.get_by_tags(["manipulation", "social"], match="all")
        assert len(result) == 1
        assert result[0].name == "wave"

    def test_get_all_tags(self):
        r = CapabilityRegistry()
        r.register(Capability(name="nav", description="d", ros_action="a/b", tags=["locomotion"]))
        r.register(
            Capability(
                name="pick", description="d", ros_action="a/c", tags=["manipulation", "social"]
            )
        )
        all_tags = r.get_all_tags()
        assert all_tags == sorted(["locomotion", "manipulation", "social"])

    def test_get_untagged(self):
        r = CapabilityRegistry()
        r.register(
            Capability(name="tagged", description="d", ros_action="a/b", tags=["locomotion"])
        )
        r.register(Capability(name="untagged", description="d", ros_action="a/c"))
        untagged = r.get_untagged()
        assert len(untagged) == 1
        assert untagged[0].name == "untagged"

    def test_llm_context_tag_filter(self):
        r = CapabilityRegistry()
        r.register(
            Capability(name="nav", description="navigates", ros_action="a/b", tags=["locomotion"])
        )
        r.register(
            Capability(name="pick", description="picks", ros_action="a/c", tags=["manipulation"])
        )
        context = r.to_llm_context(tags=["locomotion"])
        assert "nav" in context
        assert "pick" not in context

    def test_llm_context_no_filter_shows_all(self):
        r = CapabilityRegistry()
        r.register(Capability(name="nav", description="d", ros_action="a/b", tags=["locomotion"]))
        r.register(
            Capability(name="pick", description="d", ros_action="a/c", tags=["manipulation"])
        )
        context = r.to_llm_context()
        assert "nav" in context
        assert "pick" in context

    def test_untagged_always_included_in_filtered_context(self):
        r = CapabilityRegistry()
        r.register(Capability(name="nav", description="d", ros_action="a/b", tags=["locomotion"]))
        r.register(Capability(name="untagged_cap", description="d", ros_action="a/c"))
        # Filter by manipulation — nav should be excluded, untagged_cap included
        context = r.to_llm_context(tags=["manipulation"])
        assert "nav" not in context
        assert "untagged_cap" in context

    def test_ground_with_tag_filter(self, registry):
        import json

        mock_response = json.dumps(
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
        )
        from ros2_lingua_core import GroundingEngine, MockBackend

        engine = GroundingEngine(registry, MockBackend(mock_response), auto_chain=False)
        plan = engine.ground("go to table", tag_filter=["locomotion"])
        assert plan.feasible
        # The filter is recorded so a replan can use the same one (issue #43)
        assert plan.tag_filter == ["locomotion"]
        assert plan.to_dict()["tag_filter"] == ["locomotion"]

    def test_plan_without_tag_filter_records_none(self, registry):
        engine = GroundingEngine(registry, MockBackend('{"feasible": true, "steps": []}'))
        plan = engine.ground("do nothing")
        assert plan.tag_filter is None
        assert plan.to_dict()["tag_filter"] is None

    def test_infeasible_plan_records_tag_filter(self):
        engine = GroundingEngine(CapabilityRegistry(), MockBackend("{}"))
        plan = engine.ground("go", tag_filter=["locomotion"])
        assert plan.feasible is False
        assert plan.tag_filter == ["locomotion"]

    def test_cached_plan_records_the_callers_tag_filter(self, registry):
        response = '{"feasible": true, "steps": []}'
        engine = GroundingEngine(registry, MockBackend(response), cache_ttl_sec=60.0)
        tags = ["locomotion"]
        first = engine.ground("wait", tag_filter=tags)
        tags.append("mutated")  # the plan keeps its own copy
        second = engine.ground("wait", tag_filter=["locomotion"])
        assert first.tag_filter == ["locomotion"]
        assert second.tag_filter == ["locomotion"]
        assert engine.ground("wait").tag_filter is None
