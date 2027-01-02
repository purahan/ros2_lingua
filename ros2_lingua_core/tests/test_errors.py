"""Unit tests for ros2_lingua_core.errors."""

import json

import pytest

from ros2_lingua_core import (
    Capability,
    CapabilityParameter,
    CapabilityRegistry,
    CircularDependencyError,
    ErrorCode,
    GroundingEngine,
    HallucinationError,
    InfeasibleError,
    LLMTimeoutError,
    MockBackend,
    ParameterValidationError,
    UnsatisfiablePreconditionError,
)


class TestErrorModel:
    """Infeasible plans carry an ErrorCode; raise_if_infeasible() raises (issue #49)."""

    @staticmethod
    def _engine(registry, response, **kwargs):
        kwargs.setdefault("auto_chain", False)
        kwargs.setdefault("retry_delay", 0.0)
        backend = response if hasattr(response, "complete") else MockBackend(response)
        return GroundingEngine(registry, backend, **kwargs)

    @staticmethod
    def _plan(*steps, feasible=True, reason=""):
        return json.dumps(
            {
                "feasible": feasible,
                "reason": reason,
                "steps": [
                    {"capability_name": name, "parameters": params} for name, params in steps
                ],
            }
        )

    def test_feasible_plan_has_no_error_code(self, registry):
        plan = self._engine(registry, self._plan(("navigate_to_location", {"location_name": "x"})))
        result = plan.ground("go")
        assert result.feasible
        assert result.error_code is None
        assert result.to_dict()["error_code"] is None
        result.raise_if_infeasible()  # does nothing

    def test_no_capabilities(self):
        plan = self._engine(CapabilityRegistry(), "{}").ground("go")
        assert plan.error_code == ErrorCode.NO_CAPABILITIES
        assert plan.to_dict()["error_code"] == "no_capabilities"

    def test_llm_error_keeps_the_backend_error_type(self, registry):
        backend = MockBackend.failing(LLMTimeoutError("timed out"))
        plan = self._engine(registry, backend).ground("go")
        assert plan.error_code == ErrorCode.LLM_ERROR
        with pytest.raises(LLMTimeoutError) as raised:
            plan.raise_if_infeasible()
        assert raised.value.plan is plan
        assert raised.value.error_code == "llm_error"

    def test_invalid_llm_response(self, registry):
        for response in ("not json at all", '{"feasible": "yes", "steps": []}'):
            plan = self._engine(registry, response, max_retries=1).ground("go")
            assert plan.error_code == ErrorCode.INVALID_LLM_RESPONSE, response

    def test_llm_declined(self, registry):
        plan = self._engine(registry, self._plan(feasible=False, reason="No arms")).ground("fly")
        assert not plan.feasible
        assert plan.error_code == ErrorCode.LLM_DECLINED
        with pytest.raises(InfeasibleError, match="No arms"):
            plan.raise_if_infeasible()

    def test_unknown_capability(self, registry):
        plan = self._engine(registry, self._plan(("teleport", {}))).ground("go")
        assert plan.error_code == ErrorCode.UNKNOWN_CAPABILITY
        with pytest.raises(HallucinationError) as raised:
            plan.raise_if_infeasible()
        assert raised.value.capability_name == "teleport"

    def test_invalid_parameters(self, registry):
        plan = self._engine(registry, self._plan(("navigate_to_location", {}))).ground("go")
        assert plan.error_code == ErrorCode.INVALID_PARAMETERS
        with pytest.raises(ParameterValidationError) as raised:
            plan.raise_if_infeasible()
        assert raised.value.capability_name == "navigate_to_location"
        assert "location_name" in str(raised.value)

    def test_missing_prerequisite_parameter_is_invalid_parameters(self):
        r = CapabilityRegistry()
        r.register(
            Capability(
                name="goto",
                description="Go somewhere",
                ros_action="robot/goto",
                parameters=[CapabilityParameter("where", "string", "Where")],
                postconditions=["arrived"],
            )
        )
        r.register(
            Capability(
                name="pick", description="Pick", ros_action="robot/pick", preconditions=["arrived"]
            )
        )
        plan = self._engine(r, self._plan(("pick", {})), auto_chain=True).ground("pick")
        assert plan.error_code == ErrorCode.INVALID_PARAMETERS
        with pytest.raises(ParameterValidationError) as raised:
            plan.raise_if_infeasible()
        assert raised.value.capability_name == "goto"

    def test_unsatisfied_precondition(self):
        r = CapabilityRegistry()
        r.register(
            Capability(
                name="pick", description="Pick", ros_action="robot/pick", preconditions=["magic"]
            )
        )
        plan = self._engine(r, self._plan(("pick", {})), auto_chain=True).ground("pick")
        assert plan.error_code == ErrorCode.UNSATISFIED_PRECONDITION
        with pytest.raises(UnsatisfiablePreconditionError) as raised:
            plan.raise_if_infeasible()
        assert (raised.value.precondition, raised.value.required_by) == ("magic", "pick")
        assert isinstance(raised.value, ValueError)

    def test_circular_dependency(self):
        r = CapabilityRegistry()
        for name, needs, gives in (("a", "b_done", "a_done"), ("b", "a_done", "b_done")):
            r.register(
                Capability(
                    name=name,
                    description=name,
                    ros_action=f"robot/{name}",
                    preconditions=[needs],
                    postconditions=[gives],
                )
            )
        plan = self._engine(r, self._plan(("a", {})), auto_chain=True).ground("a")
        assert plan.error_code == ErrorCode.CIRCULAR_DEPENDENCY
        with pytest.raises(CircularDependencyError):
            plan.raise_if_infeasible()

    def test_out_of_order(self):
        r = CapabilityRegistry()
        r.register(
            Capability(
                name="open", description="Open", ros_action="r/open", postconditions=["is_open"]
            )
        )
        r.register(
            Capability(
                name="enter", description="Enter", ros_action="r/enter", preconditions=["is_open"]
            )
        )
        plan = self._engine(r, self._plan(("enter", {}), ("open", {})), auto_chain=True)
        result = plan.ground("go in")
        assert result.error_code == ErrorCode.OUT_OF_ORDER
        with pytest.raises(InfeasibleError, match="out of order"):
            result.raise_if_infeasible()

    def test_internal_error(self, registry):
        class Broken:
            def complete(self, messages):
                raise RuntimeError("boom")

        plan = self._engine(registry, Broken()).ground("go")
        assert plan.error_code == ErrorCode.INTERNAL_ERROR
        with pytest.raises(InfeasibleError, match="boom"):
            plan.raise_if_infeasible()

    def test_every_code_is_listed(self):
        codes = {v for k, v in vars(ErrorCode).items() if k.isupper() and k != "ALL"}
        assert codes == ErrorCode.ALL
        assert len(codes) == 13

    def test_dispatch_errors_are_deprecated(self):
        import ros2_lingua_core
        import ros2_lingua_core.errors as errors_module

        for name in (
            "DispatchError",
            "StepTimeoutError",
            "StepFailedError",
            "RecoveryExhaustedError",
        ):
            for module in (ros2_lingua_core, errors_module):
                with pytest.warns(DeprecationWarning, match=f"{name} is deprecated"):
                    cls = getattr(module, name)
                assert cls.__name__ == name
                assert issubclass(cls, ros2_lingua_core.LinguaError)
            assert name not in ros2_lingua_core.__all__

    def test_unknown_attribute_still_raises(self):
        import ros2_lingua_core

        with pytest.raises(AttributeError):
            ros2_lingua_core.NoSuchError  # noqa: B018

    def test_abort_on_fallback_failure_is_deprecated(self):
        import warnings

        from ros2_lingua_core import RecoveryConfig

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            RecoveryConfig()  # the default doesn't warn
        with pytest.warns(DeprecationWarning, match="abort_on_fallback_failure"):
            RecoveryConfig(abort_on_fallback_failure=False)


class TestErrorClasses:
    def test_error_hierarchy(self):
        from ros2_lingua_core import (
            GroundingError,
            HallucinationError,
            LinguaError,
            LLMBackendError,
            LLMRateLimitError,
            LLMTimeoutError,
            PlanningError,
            UnsatisfiablePreconditionError,
        )

        assert issubclass(LLMBackendError, LinguaError)
        assert issubclass(LLMTimeoutError, LLMBackendError)
        assert issubclass(LLMRateLimitError, LLMBackendError)
        assert issubclass(HallucinationError, GroundingError)
        assert issubclass(GroundingError, LinguaError)
        assert issubclass(UnsatisfiablePreconditionError, PlanningError)
        assert issubclass(PlanningError, LinguaError)

    def test_step_timeout_error_message(self):
        with pytest.warns(DeprecationWarning, match="StepTimeoutError is deprecated"):
            from ros2_lingua_core import StepTimeoutError

        e = StepTimeoutError("navigate_to_location", 10.0)
        assert "navigate_to_location" in str(e)
        assert "10.0" in str(e)

    def test_hallucination_error_message(self):
        from ros2_lingua_core import HallucinationError

        e = HallucinationError("ghost_capability")
        assert "ghost_capability" in str(e)
        assert "hallucinated" in str(e).lower()

    def test_unsatisfiable_precondition_error_message(self):
        from ros2_lingua_core import UnsatisfiablePreconditionError

        e = UnsatisfiablePreconditionError("robot_is_balanced", "navigate_to_location")
        assert "robot_is_balanced" in str(e)
        assert "navigate_to_location" in str(e)
