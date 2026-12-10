from . import errors as _errors
from .backends import AnthropicBackend, MockBackend, OllamaBackend, OpenAIBackend, RetryConfig
from .errors import (
    CircularDependencyError,
    ErrorCode,
    GroundingError,
    HallucinationError,
    InfeasibleError,
    LinguaError,
    LLMAuthError,
    LLMBackendError,
    LLMModelNotFoundError,
    LLMRateLimitError,
    LLMTimeoutError,
    ParameterValidationError,
    PlanningError,
    StructuredOutputError,
    UnsatisfiablePreconditionError,
)
from .grounding import ActionPlan, ActionStep, GroundingEngine, LLMBackend
from .plan_schema import PlanSchema, build_plan_schema
from .recovery import RecoveryConfig, RecoveryDecision, RecoveryPlanner
from .registry import CapabilityRegistry
from .schema import Capability, CapabilityParameter, Tags
from .validator import ParameterValidator, validate_parameters

__version__ = "0.2.0"
__author__ = "ros2_lingua contributors"

__all__ = [
    "Capability",
    "CapabilityParameter",
    "Tags",
    "CapabilityRegistry",
    "GroundingEngine",
    "ActionPlan",
    "ActionStep",
    "LLMBackend",
    "PlanSchema",
    "build_plan_schema",
    "OpenAIBackend",
    "AnthropicBackend",
    "OllamaBackend",
    "MockBackend",
    "RetryConfig",
    "ParameterValidator",
    "validate_parameters",
    "RecoveryPlanner",
    "RecoveryConfig",
    "RecoveryDecision",
    "ErrorCode",
    "LinguaError",
    "LLMBackendError",
    "LLMAuthError",
    "LLMTimeoutError",
    "LLMRateLimitError",
    "LLMModelNotFoundError",
    "StructuredOutputError",
    "GroundingError",
    "HallucinationError",
    "InfeasibleError",
    "ParameterValidationError",
    "PlanningError",
    "UnsatisfiablePreconditionError",
    "CircularDependencyError",
]


def __getattr__(name):
    """The deprecated dispatch errors still import, with a DeprecationWarning."""
    if name in _errors._DEPRECATED:
        import warnings

        warnings.warn(
            f"ros2_lingua_core.{name} is deprecated and will be removed: nothing raises it. "
            "The dispatcher reports failures through ExecutionStatus.",
            DeprecationWarning,
            stacklevel=2,
        )
        return _errors._DEPRECATED[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
