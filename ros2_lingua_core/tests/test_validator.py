"""Unit tests for ros2_lingua_core.validator."""

import json

import pytest

from ros2_lingua_core import (
    Capability,
    CapabilityParameter,
    CapabilityRegistry,
    GroundingEngine,
    MockBackend,
)


class TestParameterValidation:
    """Tests for ParameterValidator and its integration into GroundingEngine."""

    def _make_cap(self, params):
        return Capability(
            name="test_cap",
            description="d",
            ros_action="a/b",
            parameters=params,
        )

    # ── Type coercion ──────────────────────────────────────────

    def test_string_coercion(self):
        from ros2_lingua_core import ParameterValidator

        cap = self._make_cap([CapabilityParameter("name", "string", "a name")])
        result = ParameterValidator().validate(cap, {"name": 42})
        assert result["name"] == "42"

    def test_float_from_int(self):
        from ros2_lingua_core import ParameterValidator

        cap = self._make_cap([CapabilityParameter("speed", "float", "speed")])
        result = ParameterValidator().validate(cap, {"speed": 1})
        assert result["speed"] == 1.0
        assert isinstance(result["speed"], float)

    def test_float_from_string(self):
        from ros2_lingua_core import ParameterValidator

        cap = self._make_cap([CapabilityParameter("speed", "float", "speed")])
        result = ParameterValidator().validate(cap, {"speed": "0.5"})
        assert result["speed"] == 0.5

    def test_float_invalid_string_fails(self):
        from ros2_lingua_core import ParameterValidationError, ParameterValidator

        cap = self._make_cap([CapabilityParameter("speed", "float", "speed")])
        with pytest.raises(ParameterValidationError) as exc_info:
            ParameterValidator().validate(cap, {"speed": "fast"})
        assert "speed" in str(exc_info.value)
        assert "fast" in str(exc_info.value)

    def test_int_from_float_whole_number(self):
        from ros2_lingua_core import ParameterValidator

        cap = self._make_cap([CapabilityParameter("count", "int", "count")])
        result = ParameterValidator().validate(cap, {"count": 3.0})
        assert result["count"] == 3
        assert isinstance(result["count"], int)

    def test_int_from_fractional_float_fails(self):
        from ros2_lingua_core import ParameterValidationError, ParameterValidator

        cap = self._make_cap([CapabilityParameter("count", "int", "count")])
        with pytest.raises(ParameterValidationError):
            ParameterValidator().validate(cap, {"count": 3.5})

    def test_float_non_finite_fails(self):
        from ros2_lingua_core import ParameterValidationError, ParameterValidator

        cap = self._make_cap([CapabilityParameter("speed", "float", "speed")])
        for val in [float("nan"), float("inf"), float("-inf"), "nan", "inf", "-inf"]:
            with pytest.raises(ParameterValidationError):
                ParameterValidator().validate(cap, {"speed": val})

    def test_float_rejects_bool(self):
        from ros2_lingua_core import ParameterValidationError, ParameterValidator

        cap = self._make_cap([CapabilityParameter("speed", "float", "speed")])
        with pytest.raises(ParameterValidationError):
            ParameterValidator().validate(cap, {"speed": True})

    def test_int_non_finite_float_fails(self):
        from ros2_lingua_core import ParameterValidationError, ParameterValidator

        cap = self._make_cap([CapabilityParameter("count", "int", "count")])
        for val in [float("inf"), float("-inf"), float("nan"), "inf", "-inf", "1e400"]:
            with pytest.raises(ParameterValidationError):
                ParameterValidator().validate(cap, {"count": val})

    def test_int_from_string(self):
        from ros2_lingua_core import ParameterValidator

        cap = self._make_cap([CapabilityParameter("count", "integer", "count")])
        result = ParameterValidator().validate(cap, {"count": "5"})
        assert result["count"] == 5

    def test_bool_from_string_true(self):
        from ros2_lingua_core import ParameterValidator

        cap = self._make_cap([CapabilityParameter("enabled", "bool", "flag")])
        for val in ["true", "True", "TRUE", "1", "yes"]:
            result = ParameterValidator().validate(cap, {"enabled": val})
            assert result["enabled"] is True, f"Failed for: {val}"

    def test_bool_from_string_false(self):
        from ros2_lingua_core import ParameterValidator

        cap = self._make_cap([CapabilityParameter("enabled", "bool", "flag")])
        for val in ["false", "False", "FALSE", "0", "no"]:
            result = ParameterValidator().validate(cap, {"enabled": val})
            assert result["enabled"] is False, f"Failed for: {val}"

    def test_bool_invalid_string_fails(self):
        from ros2_lingua_core import ParameterValidationError, ParameterValidator

        cap = self._make_cap([CapabilityParameter("enabled", "boolean", "flag")])
        with pytest.raises(ParameterValidationError):
            ParameterValidator().validate(cap, {"enabled": "maybe"})

    def test_list_from_json_string(self):
        from ros2_lingua_core import ParameterValidator

        cap = self._make_cap([CapabilityParameter("items", "list", "items")])
        result = ParameterValidator().validate(cap, {"items": '["a", "b", "c"]'})
        assert result["items"] == ["a", "b", "c"]

    def test_list_invalid_json_fails(self):
        from ros2_lingua_core import ParameterValidationError, ParameterValidator

        cap = self._make_cap([CapabilityParameter("items", "list", "items")])
        with pytest.raises(ParameterValidationError):
            ParameterValidator().validate(cap, {"items": "not json"})

    # ── Required / optional parameters ────────────────────────

    def test_missing_required_fails(self):
        from ros2_lingua_core import ParameterValidationError, ParameterValidator

        cap = self._make_cap([CapabilityParameter("loc", "string", "location", required=True)])
        with pytest.raises(ParameterValidationError) as exc_info:
            ParameterValidator().validate(cap, {})
        assert "required" in str(exc_info.value)

    def test_missing_optional_uses_default(self):
        from ros2_lingua_core import ParameterValidator

        cap = self._make_cap(
            [CapabilityParameter("speed", "float", "speed", required=False, default=0.5)]
        )
        result = ParameterValidator().validate(cap, {})
        assert result["speed"] == 0.5

    def test_all_failures_reported_at_once(self):
        from ros2_lingua_core import ParameterValidationError, ParameterValidator

        cap = self._make_cap(
            [
                CapabilityParameter("speed", "float", "speed", required=True),
                CapabilityParameter("name", "string", "name", required=True),
                CapabilityParameter("count", "int", "count", required=True),
            ]
        )
        with pytest.raises(ParameterValidationError) as exc_info:
            # speed is wrong type, name missing, count wrong type
            ParameterValidator().validate(cap, {"speed": "fast", "count": "three"})
        error_msg = str(exc_info.value)
        assert "speed" in error_msg
        assert "name" in error_msg
        assert "count" in error_msg

    # ── ROS message types pass through ────────────────────────

    def test_ros_message_type_passes_through(self):
        from ros2_lingua_core import ParameterValidator

        cap = self._make_cap([CapabilityParameter("pose", "geometry_msgs/Pose", "target pose")])
        pose_val = {"position": {"x": 1.0}, "orientation": {"w": 1.0}}
        result = ParameterValidator().validate(cap, {"pose": pose_val})
        assert result["pose"] == pose_val

    # ── Strict mode ────────────────────────────────────────────

    def test_strict_mode_rejects_unknown_params(self):
        from ros2_lingua_core import ParameterValidationError, ParameterValidator

        cap = self._make_cap([CapabilityParameter("name", "string", "name")])
        with pytest.raises(ParameterValidationError):
            ParameterValidator().validate(
                cap, {"name": "table", "unknown_extra": "value"}, strict=True
            )

    def test_non_strict_mode_passes_unknown_params(self):
        from ros2_lingua_core import ParameterValidator

        cap = self._make_cap([CapabilityParameter("name", "string", "name")])
        result = ParameterValidator().validate(
            cap, {"name": "table", "extra": "value"}, strict=False
        )
        assert result["name"] == "table"
        assert result["extra"] == "value"

    # ── Integration with GroundingEngine ──────────────────────

    def test_grounding_engine_validates_params(self):
        import json

        r = CapabilityRegistry()
        r.register(
            Capability(
                name="navigate_to_location",
                description="d",
                ros_action="a/n",
                parameters=[
                    CapabilityParameter("location_name", "string", "where", required=True),
                    CapabilityParameter("speed", "float", "how fast", required=False, default=0.5),
                ],
            )
        )
        mock_response = json.dumps(
            {
                "feasible": True,
                "reason": "",
                "steps": [
                    {
                        "capability_name": "navigate_to_location",
                        "parameters": {"location_name": "table", "speed": "fast"},
                        "rationale": "go",
                    }
                ],
            }
        )
        engine = GroundingEngine(
            r, MockBackend(mock_response), auto_chain=False, validate_params=True
        )
        plan = engine.ground("go to table")
        assert not plan.feasible
        assert "speed" in plan.reason and "fast" in plan.reason

    def test_grounding_engine_coerces_valid_params(self):
        import json

        r = CapabilityRegistry()
        r.register(
            Capability(
                name="navigate_to_location",
                description="d",
                ros_action="a/n",
                parameters=[
                    CapabilityParameter("location_name", "string", "where", required=True),
                    CapabilityParameter("speed", "float", "how fast", required=False, default=0.5),
                ],
            )
        )
        mock_response = json.dumps(
            {
                "feasible": True,
                "reason": "",
                "steps": [
                    {
                        "capability_name": "navigate_to_location",
                        "parameters": {"location_name": "table", "speed": "0.5"},
                        "rationale": "go",
                    }
                ],
            }
        )
        engine = GroundingEngine(
            r, MockBackend(mock_response), auto_chain=False, validate_params=True
        )
        plan = engine.ground("go to table")
        assert plan.feasible
        assert plan.steps[0].parameters["speed"] == 0.5
        assert isinstance(plan.steps[0].parameters["speed"], float)

    def test_grounding_engine_validation_disabled(self, registry):
        import json

        mock_response = json.dumps(
            {
                "feasible": True,
                "reason": "",
                "steps": [
                    {
                        "capability_name": "navigate_to_location",
                        "parameters": {"location_name": "table", "speed": "fast"},
                        "rationale": "go",
                    }
                ],
            }
        )
        engine = GroundingEngine(
            registry, MockBackend(mock_response), auto_chain=False, validate_params=False
        )
        plan = engine.ground("go to table")
        # With validation off, bad types pass through
        assert plan.feasible
        assert plan.steps[0].parameters["speed"] == "fast"


class TestParameterConstraints:
    """minimum / maximum / enum on CapabilityParameter (issue #33)."""

    @staticmethod
    def _cap(*params):
        return Capability(name="move", description="d", ros_action="a/m", parameters=list(params))

    @staticmethod
    def _speed(**kwargs):
        kwargs.setdefault("minimum", 0.1)
        kwargs.setdefault("maximum", 1.0)
        return CapabilityParameter("speed", "float", "Speed fraction", **kwargs)

    @staticmethod
    def _location(**kwargs):
        kwargs.setdefault("enum", ["table", "door"])
        return CapabilityParameter("location", "string", "Where", **kwargs)

    # ── Enforcement ────────────────────────────────────────────

    @pytest.mark.parametrize("value", [0.1, 0.5, 1.0, "0.7", 1])
    def test_value_in_range_passes(self, value):
        from ros2_lingua_core import ParameterValidator

        result = ParameterValidator().validate(self._cap(self._speed()), {"speed": value})
        assert result["speed"] == float(value)

    @pytest.mark.parametrize(
        ("value", "message"),
        [(1e9, r"above the maximum \(1.0\)"), (0.0, r"below the minimum \(0.1\)"), ("2", "above")],
    )
    def test_value_out_of_range_fails(self, value, message):
        from ros2_lingua_core import ParameterValidationError, ParameterValidator

        with pytest.raises(ParameterValidationError, match=message):
            ParameterValidator().validate(self._cap(self._speed()), {"speed": value})

    def test_one_sided_bound(self):
        from ros2_lingua_core import ParameterValidationError, ParameterValidator

        cap = self._cap(CapabilityParameter("count", "int", "How many", minimum=1))
        assert ParameterValidator().validate(cap, {"count": 500}) == {"count": 500}
        with pytest.raises(ParameterValidationError, match="below the minimum"):
            ParameterValidator().validate(cap, {"count": 0})

    def test_enum_value_passes_and_unknown_fails(self):
        from ros2_lingua_core import ParameterValidationError, ParameterValidator

        cap = self._cap(self._location())
        assert ParameterValidator().validate(cap, {"location": "door"}) == {"location": "door"}
        with pytest.raises(ParameterValidationError, match='not one of: "table", "door"'):
            ParameterValidator().validate(cap, {"location": "moon"})

    def test_numeric_enum_compares_coerced_values(self):
        from ros2_lingua_core import ParameterValidationError, ParameterValidator

        cap = self._cap(CapabilityParameter("gear", "int", "Gear", enum=[1, 2, 3]))
        assert ParameterValidator().validate(cap, {"gear": "2"}) == {"gear": 2}
        with pytest.raises(ParameterValidationError):
            ParameterValidator().validate(cap, {"gear": 4})

    def test_out_of_range_llm_value_makes_plan_infeasible(self):
        registry = CapabilityRegistry()
        registry.register(self._cap(self._speed(required=True)))
        response = json.dumps(
            {"feasible": True, "steps": [{"capability_name": "move", "parameters": {"speed": 1e9}}]}
        )
        plan = GroundingEngine(registry, MockBackend(response)).ground("move fast")
        assert plan.feasible is False
        assert "above the maximum" in plan.reason

    # ── Definitions ────────────────────────────────────────────

    @pytest.mark.parametrize(
        ("param", "message"),
        [
            (CapabilityParameter("p", "string", "d", minimum=1), "only applies to float and int"),
            (CapabilityParameter("p", "bool", "d", maximum=1), "only applies to float and int"),
            (CapabilityParameter("p", "float", "d", minimum=True), "must be a number"),
            (CapabilityParameter("p", "float", "d", maximum=float("inf")), "must be finite"),
            (CapabilityParameter("p", "float", "d", minimum=2, maximum=1), "greater than maximum"),
            (CapabilityParameter("p", "float", "d", enum=[]), "non-empty list"),
            (CapabilityParameter("p", "list", "d", enum=[["a"]]), "enum only applies"),
            (CapabilityParameter("p", "geometry_msgs/Pose", "d", minimum=0), "only applies"),
            (CapabilityParameter("p", "int", "d", enum=[1, "two"]), "enum value 'two'"),
            (CapabilityParameter("p", "int", "d", enum=[1, 9], maximum=5), "enum value 9"),
            (
                CapabilityParameter("p", "float", "d", False, 2.0, minimum=0, maximum=1),
                "default 2.0",
            ),
            (CapabilityParameter("p", "string", "d", False, "x", enum=["a"]), "default 'x'"),
        ],
    )
    def test_invalid_definition_is_rejected_at_registration(self, param, message):
        with pytest.raises(ValueError, match=message):
            CapabilityRegistry().register(self._cap(param))

    def test_definition_without_constraints_is_not_checked(self):
        # Mistyped defaults were accepted before #33; constraints don't change that.
        CapabilityRegistry().register(
            self._cap(CapabilityParameter("p", "float", "d", False, "fast"))
        )

    def test_omitted_parameter_gets_its_valid_default(self):
        from ros2_lingua_core import ParameterValidator

        cap = self._cap(self._speed(required=False, default=0.5))
        assert ParameterValidator().validate(cap, {}) == {"speed": 0.5}

    # ── Wire format and prompt ─────────────────────────────────

    def test_round_trip(self):
        cap = self._cap(self._speed(), self._location())
        restored = Capability.from_json(cap.to_json())
        assert restored.parameters[0].minimum == 0.1
        assert restored.parameters[0].maximum == 1.0
        assert restored.parameters[1].enum == ["table", "door"]

    def test_old_json_still_parses(self):
        data = {"name": "speed", "type": "float", "description": "d", "default": 0.5}
        param = CapabilityParameter.from_dict(data)
        assert param.minimum is None and param.maximum is None and param.enum is None

    def test_constraints_are_shown_to_the_llm(self):
        description = self._cap(
            self._speed(),
            self._location(),
            CapabilityParameter("count", "int", "How many", maximum=3),
        ).to_llm_description()
        assert "speed (float, required, range 0.1 to 1.0)" in description
        assert 'location (string, required, one of: "table", "door")' in description
        assert "count (int, required, maximum 3)" in description
