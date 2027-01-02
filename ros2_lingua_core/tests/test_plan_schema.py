"""Unit tests for ros2_lingua_core.plan_schema."""

from conftest import _structured_registry, _variants

from ros2_lingua_core import Capability, CapabilityParameter, CapabilityRegistry


class TestPlanSchema:
    def test_one_variant_per_offered_capability(self):
        schema = _structured_registry().to_plan_schema()
        names = [v["properties"]["capability_name"]["enum"] for v in _variants(schema)]
        assert names == [["stabilize_robot"], ["navigate_to_location"], ["say"]]
        assert schema.schema["required"] == ["feasible", "reason", "steps"]

    def test_tag_filter_matches_the_prompt_context(self):
        registry = _structured_registry()
        schema = registry.to_plan_schema(tags=["locomotion"])
        names = [v["properties"]["capability_name"]["enum"][0] for v in _variants(schema)]
        # Tagged matches plus untagged capabilities, as in to_llm_context()
        assert names == ["navigate_to_location", "say"]
        assert [c.name for c in registry.offered_capabilities(["locomotion"])] == names

    def test_parameters_are_typed_with_limits(self):
        nav = _variants(_structured_registry().to_plan_schema())[1]
        params = nav["properties"]["parameters"]
        assert params["properties"]["location_name"] == {
            "description": "Where to go",
            "type": "string",
            "enum": ["table", "door"],
        }
        speed = params["properties"]["speed"]
        # Optional: nullable, and null means "use the default"
        assert speed["type"] == ["number", "null"]
        assert (speed["minimum"], speed["maximum"]) == (0.1, 1.0)

    def test_optional_enum_allows_null(self):
        from ros2_lingua_core import build_plan_schema

        cap = Capability(
            name="set_mode",
            description="",
            ros_service="mode",
            parameters=[
                CapabilityParameter("mode", "string", "", required=False, enum=["a", "b"]),
                CapabilityParameter("count", "int", "", minimum=1),
            ],
        )
        props = build_plan_schema([cap]).schema["properties"]["steps"]["items"]["anyOf"][0]
        props = props["properties"]["parameters"]["properties"]
        assert props["mode"]["enum"] == ["a", "b", None]
        assert props["count"] == {"type": "integer", "minimum": 1}

    def test_every_object_is_closed_and_fully_required(self):
        """What OpenAI's strict mode requires of every object in the schema."""

        def objects(node):
            if isinstance(node, dict):
                if node.get("type") == "object":
                    yield node
                for value in node.values():
                    yield from objects(value)
            elif isinstance(node, list):
                for value in node:
                    yield from objects(value)

        schema = _structured_registry().to_plan_schema()
        assert schema.strict
        found = list(objects(schema.schema))
        assert len(found) == 1 + 3 * 2  # the plan, and each step and its parameters
        for obj in found:
            assert obj["additionalProperties"] is False
            assert obj["required"] == list(obj["properties"])

    def test_untyped_parameters_make_the_schema_non_strict(self):
        from ros2_lingua_core import build_plan_schema

        for param_type in ("list", "geometry_msgs/Pose"):
            cap = Capability(
                name="go",
                description="",
                ros_action="go",
                parameters=[CapabilityParameter("target", param_type, "Target")],
            )
            schema = build_plan_schema([cap])
            assert not schema.strict
            target = _variants(schema)[0]["properties"]["parameters"]["properties"]["target"]
            assert target == {"description": "Target"}

    def test_no_offered_capability_gives_no_schema(self):
        from ros2_lingua_core import build_plan_schema

        assert build_plan_schema([]) is None
        assert CapabilityRegistry().to_plan_schema() is None
