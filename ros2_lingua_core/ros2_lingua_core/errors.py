"""
ros2_lingua_core.errors
------------------------
Custom exception hierarchy for ros2_lingua.

Error model:
- GroundingEngine.ground() never raises. An infeasible plan says why in
  ActionPlan.reason (text) and ActionPlan.error_code (one of ErrorCode).
- ActionPlan.raise_if_infeasible() turns an infeasible plan into the most
  specific exception below, carrying .plan and .error_code.
- CapabilityRegistry.resolve_chain() raises the planning errors. They also
  subclass ValueError / RecursionError, which it raised before.
- The dispatcher reports failures over ROS (ExecutionStatus), so nothing
  raises the old dispatch errors: DispatchError, StepTimeoutError,
  StepFailedError and RecoveryExhaustedError are deprecated.

Hierarchy:
    LinguaError                     (base)
    ├── LLMBackendError             (LLM call failed)
    │   ├── LLMAuthError            (credentials rejected)
    │   ├── LLMTimeoutError         (LLM took too long)
    │   ├── LLMRateLimitError       (API rate limit hit)
    │   ├── LLMModelNotFoundError   (model doesn't exist)
    │   └── StructuredOutputError   (provider rejected the plan schema)
    ├── GroundingError              (grounding engine logic failed)
    │   ├── HallucinationError      (LLM referenced unknown capability)
    │   ├── InfeasibleError         (instruction cannot be executed)
    │   └── ParameterValidationError (LLM returned bad parameter values)
    └── PlanningError               (backward chaining failed)
        ├── UnsatisfiablePreconditionError  (also a ValueError)
        └── CircularDependencyError         (also a RecursionError)
"""

import warnings
from typing import Any


class ErrorCode:
    """Machine-readable reasons an ActionPlan is infeasible (ActionPlan.error_code)."""

    NO_CAPABILITIES = "no_capabilities"  # nothing is registered
    LLM_ERROR = "llm_error"  # the backend failed: timeout, auth, rate limit, model
    INVALID_LLM_RESPONSE = "invalid_llm_response"  # the reply was not valid plan JSON
    LLM_DECLINED = "llm_declined"  # the LLM said the instruction is not feasible
    UNKNOWN_CAPABILITY = "unknown_capability"  # the LLM named an unregistered capability
    INVALID_PARAMETERS = "invalid_parameters"  # wrong type, missing, or out of limits
    UNSATISFIED_PRECONDITION = "unsatisfied_precondition"  # nothing produces a needed token
    CIRCULAR_DEPENDENCY = "circular_dependency"  # the prerequisite chain loops or is too deep
    OUT_OF_ORDER = "out_of_order"  # the plan produces a needed token too late
    INVALID_PLAN = "invalid_plan"  # malformed, or routed differently from the registry
    PLAN_TOO_LONG = "plan_too_long"  # more steps than max_plan_steps
    PLAN_TIMEOUT = "plan_timeout"  # ran longer than max_plan_duration_sec (dispatcher only)
    INTERNAL_ERROR = "internal_error"  # an unexpected exception

    ALL = frozenset(
        {
            NO_CAPABILITIES,
            LLM_ERROR,
            INVALID_LLM_RESPONSE,
            LLM_DECLINED,
            UNKNOWN_CAPABILITY,
            INVALID_PARAMETERS,
            UNSATISFIED_PRECONDITION,
            CIRCULAR_DEPENDENCY,
            OUT_OF_ORDER,
            INVALID_PLAN,
            PLAN_TOO_LONG,
            PLAN_TIMEOUT,
            INTERNAL_ERROR,
        }
    )


class LinguaError(Exception):
    """
    Base class for all ros2_lingua errors.

    An error raised by ActionPlan.raise_if_infeasible() also carries the plan
    (.plan) and its ErrorCode (.error_code); otherwise both are None.
    """

    plan: Any = None
    error_code: str | None = None


# --- LLM Backend Errors ---


class LLMBackendError(LinguaError):
    """Raised when an LLM backend call fails for any reason."""

    def __init__(self, message: str, original: Exception = None):
        super().__init__(message)
        self.original = original


class LLMTimeoutError(LLMBackendError):
    """Raised when the LLM backend does not respond within the timeout."""

    pass


class LLMAuthError(LLMBackendError):
    """Raised when the backend rejects the configured credentials or permissions."""

    pass


class LLMRateLimitError(LLMBackendError):
    """Raised when the LLM API rate limit is exceeded."""

    pass


class LLMModelNotFoundError(LLMBackendError):
    """Raised when the specified model does not exist on the backend."""

    pass


class StructuredOutputError(LLMBackendError):
    """
    Raised by a backend's complete_structured() when the provider rejects the
    plan schema, e.g. because the model doesn't support structured output or
    the schema exceeds the provider's limits. GroundingEngine then falls back
    to plain complete() for that backend. It is never retried.
    """

    pass


# --- Grounding Errors ---


class GroundingError(LinguaError):
    """Raised when the grounding engine cannot produce a valid plan."""

    pass


class HallucinationError(GroundingError):
    """Raised when the LLM references a capability that is not registered."""

    def __init__(self, capability_name: str):
        self.capability_name = capability_name
        super().__init__(
            f"LLM hallucinated capability '{capability_name}' — "
            "it is not registered in the CapabilityRegistry."
        )


class InfeasibleError(GroundingError):
    """Raised when the LLM determines the instruction cannot be executed."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(f"Instruction is not feasible: {reason}")


class ParameterValidationError(GroundingError):
    """
    Raised when one or more parameters in an LLM-generated step
    fail validation against the capability's schema.

    Contains a list of all validation failures so the caller gets
    the full picture in one error rather than failing one at a time.

    Example:
        ParameterValidationError(
            capability_name="navigate_to_location",
            failures=[
                "speed: expected float, got str ('fast')",
                "location_name: required parameter is missing",
            ]
        )
    """

    def __init__(self, capability_name: str, failures: list):
        self.capability_name = capability_name
        self.failures = failures
        failures_str = "\n  ".join(failures)
        super().__init__(f"Parameter validation failed for '{capability_name}':\n  {failures_str}")


# --- Planning Errors ---


class PlanningError(LinguaError):
    """Raised when the backward-chaining planner cannot build a valid plan."""

    pass


class UnsatisfiablePreconditionError(PlanningError, ValueError):
    """
    Raised when a precondition cannot be satisfied by any registered capability.
    Also a ValueError, which CapabilityRegistry.resolve_chain() raised before.
    """

    def __init__(self, precondition: str, required_by: str):
        self.precondition = precondition
        self.required_by = required_by
        super().__init__(
            f"Cannot satisfy precondition '{precondition}' "
            f"required by '{required_by}'. "
            "No registered capability produces this state token."
        )


class CircularDependencyError(PlanningError, RecursionError):
    """
    Raised when capability dependencies form a cycle, or the chain is deeper
    than allowed. Also a RecursionError, which resolve_chain() raised before.
    """

    pass


# --- Dispatcher Errors (deprecated) ---
# Nothing raises these: the dispatcher reports failures through ExecutionStatus.
# They stay importable, with a DeprecationWarning, until they are removed.


class _DeprecatedDispatchError(LinguaError):
    """Deprecated: nothing raises this; see ExecutionStatus."""

    pass


class _DeprecatedStepTimeoutError(_DeprecatedDispatchError):
    """Raised when a capability step does not complete within the timeout."""

    def __init__(self, capability_name: str, timeout_sec: float):
        self.capability_name = capability_name
        self.timeout_sec = timeout_sec
        super().__init__(f"Step '{capability_name}' did not complete within {timeout_sec}s.")


class _DeprecatedStepFailedError(_DeprecatedDispatchError):
    """Raised when a capability step returns a failure result."""

    def __init__(self, capability_name: str, reason: str = ""):
        self.capability_name = capability_name
        self.reason = reason
        super().__init__(f"Step '{capability_name}' failed" + (f": {reason}" if reason else "."))


class _DeprecatedRecoveryExhaustedError(_DeprecatedDispatchError):
    """Raised when all recovery strategies have been exhausted for a failed step."""

    def __init__(self, capability_name: str, strategies_tried: list):
        self.capability_name = capability_name
        self.strategies_tried = strategies_tried
        super().__init__(
            f"Recovery exhausted for '{capability_name}'. Tried: {', '.join(strategies_tried)}"
        )


_DEPRECATED = {
    "DispatchError": _DeprecatedDispatchError,
    "StepTimeoutError": _DeprecatedStepTimeoutError,
    "StepFailedError": _DeprecatedStepFailedError,
    "RecoveryExhaustedError": _DeprecatedRecoveryExhaustedError,
}
for _name, _cls in _DEPRECATED.items():
    _cls.__name__ = _cls.__qualname__ = _name


def __getattr__(name):
    """Import the deprecated dispatch errors with a DeprecationWarning."""
    if name in _DEPRECATED:
        warnings.warn(
            f"ros2_lingua_core.{name} is deprecated and will be removed: nothing raises it. "
            "The dispatcher reports failures through ExecutionStatus.",
            DeprecationWarning,
            stacklevel=2,
        )
        return _DEPRECATED[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
