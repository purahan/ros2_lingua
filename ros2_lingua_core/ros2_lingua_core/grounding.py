"""
ros2_lingua_core.grounding
---------------------------
The GroundingEngine is the brain of ros2_lingua.

Given:
  - A natural language instruction (e.g. "pick up the red cup")
  - A CapabilityRegistry (all registered capabilities + current state)

It returns:
  - An ActionPlan: an ordered list of ActionStep objects, each describing
    which capability to call and with what parameter values

The engine is LLM-backend agnostic — you plug in any backend that
implements the LLMBackend protocol (OpenAI, Anthropic, Ollama, etc.)
"""

import hashlib
import json
import logging
import time
import uuid
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Protocol

from . import tokens
from .errors import (
    CircularDependencyError,
    ErrorCode,
    HallucinationError,
    InfeasibleError,
    LinguaError,
    LLMBackendError,
    ParameterValidationError,
    StructuredOutputError,
    UnsatisfiablePreconditionError,
)
from .plan_schema import PlanSchema
from .registry import CapabilityRegistry
from .validator import ParameterValidator

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# LLM Backend Protocol
# ------------------------------------------------------------------


class LLMBackend(Protocol):
    """
    Any object that implements this protocol can be used as the LLM
    backend for the GroundingEngine.

    The only requirement is a complete() method that takes a list of
    messages (OpenAI-style format) and returns the assistant reply string.

    Structured output (optional): a backend may also define

        def complete_structured(self, messages, schema: PlanSchema) -> dict | str

    which asks the provider for a reply that follows schema.schema (a JSON
    Schema built from the registry; see ros2_lingua_core.plan_schema) and
    returns the plan object, or its JSON text. GroundingEngine uses it when
    present, unless the backend has an attribute structured_output = False.
    If the provider rejects the schema, raise StructuredOutputError: the
    engine then falls back to complete() for that backend.
    """

    def complete(self, messages: list[dict[str, str]]) -> str:
        """
        Args:
            messages: List of {"role": "system"|"user"|"assistant", "content": str}

        Returns:
            The model's reply as a plain string.
        """
        ...


# ------------------------------------------------------------------
# Action Plan structures
# ------------------------------------------------------------------


@dataclass
class ActionStep:
    """
    A single step in an execution plan.

    capability_name: Which capability to call
    parameters: The resolved parameter values for this call
    rationale: Why the LLM chose this step (useful for debugging/demo)
    """

    capability_name: str
    parameters: dict[str, Any]
    rationale: str = ""

    def to_dict(self) -> dict:
        return {
            "capability_name": self.capability_name,
            "parameters": self.parameters,
            "rationale": self.rationale,
        }


@dataclass
class ActionPlan:
    """
    The complete execution plan returned by the GroundingEngine.

    steps: Ordered list of ActionStep objects to execute
    original_instruction: The natural language instruction that was grounded
    feasible: False if the engine determined the plan cannot be executed
    reason: If not feasible, explains why
    tag_filter: The tag filter the instruction was grounded with (None for no
                filter), so a replan can use the same one
    error_code: Why the plan is infeasible, as one of ErrorCode (None if feasible)
    error_details: Values behind error_code (e.g. the unknown capability's name),
             used by raise_if_infeasible(); not serialized
    plan_id: Unique ID for this plan, used to match execution status to it.
             GroundingEngine.ground() gives every call a new one, cache hits included.
             It names one grounding call, so it is ignored when comparing plans.
    """

    steps: list[ActionStep]
    original_instruction: str
    feasible: bool = True
    reason: str = ""
    tag_filter: list[str] | None = None
    error_code: str | None = None
    error_details: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    plan_id: str = field(default_factory=lambda: uuid.uuid4().hex, compare=False)

    def to_dict(self) -> dict:
        return {
            "plan_id": self.plan_id,
            "original_instruction": self.original_instruction,
            "feasible": self.feasible,
            "reason": self.reason,
            "error_code": self.error_code,
            "tag_filter": self.tag_filter,
            "steps": [s.to_dict() for s in self.steps],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def raise_if_infeasible(self) -> None:
        """
        Raise the most specific exception for an infeasible plan; do nothing
        if it is feasible. The exception carries .plan and .error_code.

            unknown_capability       -> HallucinationError
            unsatisfied_precondition -> UnsatisfiablePreconditionError
            circular_dependency      -> CircularDependencyError
            invalid_parameters       -> ParameterValidationError
            llm_error                -> LLMBackendError (or the backend's subclass)
            anything else            -> InfeasibleError
        """
        if self.feasible:
            return
        details = self.error_details
        code = self.error_code
        exc: LinguaError
        if code == ErrorCode.UNKNOWN_CAPABILITY:
            exc = HallucinationError(details.get("capability_name", ""))
        elif code == ErrorCode.UNSATISFIED_PRECONDITION:
            exc = UnsatisfiablePreconditionError(
                details.get("precondition", ""), details.get("required_by", "")
            )
        elif code == ErrorCode.CIRCULAR_DEPENDENCY:
            exc = CircularDependencyError(self.reason)
        elif code == ErrorCode.INVALID_PARAMETERS:
            exc = ParameterValidationError(
                details.get("capability_name", ""), list(details.get("failures") or [self.reason])
            )
        elif code == ErrorCode.LLM_ERROR:
            original = details.get("backend_error")
            cls = type(original) if isinstance(original, LLMBackendError) else LLMBackendError
            exc = cls(self.reason, original=original)
        else:
            exc = InfeasibleError(self.reason)
        exc.plan = self
        exc.error_code = code
        raise exc


def _infeasible(instruction: str, reason: str, code: str, **details: Any) -> "ActionPlan":
    """An infeasible plan with its error code (see ErrorCode)."""
    return ActionPlan(
        steps=[],
        original_instruction=instruction,
        feasible=False,
        reason=reason,
        error_code=code,
        error_details=details,
    )


# ------------------------------------------------------------------
# Grounding Engine
# ------------------------------------------------------------------

_PROMPT_HEADER = """You are the action grounding engine for a ROS 2 robot.

Your job is to translate a natural language instruction into a structured
execution plan using ONLY the capabilities listed below.

{capability_context}

Rules:
1. Only use capabilities from the list above.
2. For each step, provide all required parameters. Use reasonable defaults for optional ones.
3. If the instruction cannot be fulfilled with the available capabilities, set feasible to false.
4. If multiple steps are needed, order them correctly based on their dependencies.
{step_limit}"""

# For backends without structured output: the format is described in the prompt.
SYSTEM_PROMPT_TEMPLATE = (
    _PROMPT_HEADER
    + """5. Respond ONLY with a valid JSON object — no explanation, no markdown.

Response format:
{{
  "feasible": true,
  "reason": "",
  "steps": [
    {{
      "capability_name": "<name>",
      "parameters": {{ "<param>": "<value>" }},
      "rationale": "<brief reason for this step>"
    }}
  ]
}}
"""
)

# For structured output: the provider enforces the format from the plan schema.
STRUCTURED_SYSTEM_PROMPT_TEMPLATE = (
    _PROMPT_HEADER
    + """5. Return the plan in the required structured format. For an optional
   parameter you want left at its default, use null.
"""
)


class GroundingEngine:
    """
    Translates natural language instructions into executable ActionPlans.

    Usage:
        backend = OpenAIBackend(api_key="...")   # or any LLMBackend
        engine = GroundingEngine(registry, backend)
        plan = engine.ground("pick up the bottle from the table")
        for step in plan.steps:
            print(step.capability_name, step.parameters)
    """

    def __init__(
        self,
        registry: CapabilityRegistry,
        backend: LLMBackend,
        auto_chain: bool = True,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        retry_backoff: float = 2.0,
        validate_params: bool = True,
        strict_params: bool = False,
        cache_ttl_sec: float = 0.0,
        cache_max_size: int = 128,
        structured_output: bool = True,
        max_plan_steps: int = 0,
    ):
        """
        Args:
            registry:        The CapabilityRegistry with all registered capabilities
            backend:         Any object implementing the LLMBackend protocol
            auto_chain:      Insert missing prerequisites automatically. Default True.
            max_retries:     Maximum attempts to obtain valid JSON. Default 3.
            retry_delay:     Initial delay between malformed-response attempts. Default 1.0.
            retry_backoff:   Multiply retry_delay by this each attempt. Default 2.0.
            validate_params: Validate and coerce LLM parameter values against the
                             capability schema before returning the plan. Default True.
                             Catches type errors (e.g. speed="fast") before dispatch.
            strict_params:   If True, reject unknown parameters in LLM responses.
                             If False (default), pass unknown params through unchanged.
            cache_ttl_sec:   How long to cache successful plans after completion, in seconds.
                             Cache hits do not extend the TTL. Nonpositive values disable
                             caching. Unserializable definitions and plans that cannot
                             be deep-copied bypass the cache.
                             Default 0.0 (disabled).
            cache_max_size: Maximum number of cached plans, evicting the least recently
                             used entry when full. Nonpositive values disable caching.
                             Default 128.
            structured_output: Use the backend's complete_structured(), if it has one,
                             so the reply follows a JSON Schema built from the
                             registry. If the provider rejects the schema, the engine
                             falls back to complete() from then on. Default True.
            max_plan_steps:  The most steps a plan may have, counting auto-chained
                             ones. The LLM is told the limit, and a longer plan is
                             returned infeasible (plan_too_long). 0 means no limit.
                             Default 0.
        """
        if isinstance(max_plan_steps, bool) or not isinstance(max_plan_steps, int):
            raise TypeError("max_plan_steps must be an int")
        if max_plan_steps < 0:
            raise ValueError("max_plan_steps must be 0 (no limit) or positive")
        self._registry = registry
        self._backend = backend
        self._auto_chain = auto_chain
        self._max_retries = max_retries
        self._retry_delay = retry_delay
        self._retry_backoff = retry_backoff
        self._validate_params = validate_params
        self._strict_params = strict_params
        self._cache_ttl_sec = cache_ttl_sec
        self._cache_max_size = cache_max_size
        self._validator = ParameterValidator() if validate_params else None
        # Turned off for good if the provider rejects the plan schema
        self._structured_output = structured_output
        self._max_plan_steps = max_plan_steps

        # Cache: (instruction_hash, registry_hash) -> (ActionPlan, timestamp)
        self._plan_cache: OrderedDict[tuple[str, str], tuple[ActionPlan, float]] = OrderedDict()

    def ground(self, instruction: str, tag_filter: list[str] | None = None) -> ActionPlan:
        """
        Ground a natural language instruction into an ActionPlan.

        Backend RetryConfig controls provider retries. The engine retries only
        malformed JSON responses.

        Args:
            instruction: Natural language command, e.g. "go to the kitchen"
            tag_filter: Optional list of tags to filter the capability context.

        Returns:
            ActionPlan with ordered steps ready for dispatch. Backend failures
            and exhausted malformed-JSON retries return an infeasible plan.
            The plan's tag_filter records the filter it was grounded with, and
            its plan_id is new for every call (a cached plan gets a fresh one).
        """
        plan = self._ground(instruction, tag_filter)
        plan.tag_filter = list(tag_filter) if tag_filter is not None else None
        plan.plan_id = uuid.uuid4().hex
        return plan

    def _ground(self, instruction: str, tag_filter: list[str] | None) -> ActionPlan:
        if not self._registry.get_all():
            return _infeasible(
                instruction,
                "No capabilities are registered. Nodes must register before grounding.",
                ErrorCode.NO_CAPABILITIES,
            )

        # Check cache if both TTL and capacity are enabled.
        cache_key = None
        if self._cache_ttl_sec > 0 and self._cache_max_size > 0:
            instruction_hash = hashlib.md5(instruction.encode()).hexdigest()
            # Include all definitions: even filtered-out capabilities can be prerequisites.
            # Preserve registration order, which determines the first prerequisite producer.
            registry_state = {
                "caps": [cap.to_dict() for cap in self._registry.get_all()],
                "state": sorted(self._registry.get_state()),
                "tag_filter": tag_filter,
            }
            try:
                registry_json = json.dumps(registry_state, sort_keys=True)
            except (TypeError, ValueError, RecursionError):
                # Metadata and parameter defaults may contain arbitrary Python values.
                # An optional cache must not prevent otherwise valid grounding.
                logger.debug("Skipping plan cache: registry context cannot be serialized.")
            else:
                registry_hash = hashlib.md5(registry_json.encode()).hexdigest()
                cache_key = (instruction_hash, registry_hash)

            if cache_key is not None and cache_key in self._plan_cache:
                cached_plan, timestamp = self._plan_cache[cache_key]
                if time.monotonic() - timestamp < self._cache_ttl_sec:
                    try:
                        plan = deepcopy(cached_plan)
                    except Exception:
                        logger.debug("Discarding cached plan: it cannot be copied.")
                        del self._plan_cache[cache_key]
                    else:
                        self._plan_cache.move_to_end(cache_key)
                        logger.info(f"Cache hit for instruction: '{instruction}'")
                        return plan
                else:
                    # Expired
                    del self._plan_cache[cache_key]

        capability_context = self._registry.to_llm_context(tags=tag_filter)
        schema = self._plan_schema(tag_filter)
        messages = self._messages(instruction, capability_context, schema)

        last_parse_error: str | None = None
        delay = self._retry_delay

        for attempt in range(1, self._max_retries + 1):
            try:
                if schema is not None:
                    try:
                        raw_response = self._backend.complete_structured(messages, schema)  # type: ignore[attr-defined]
                    except StructuredOutputError as e:
                        logger.warning(
                            f"The LLM provider rejected the plan schema ({e}). "
                            "Falling back to plain JSON replies for this backend."
                        )
                        self._structured_output = False
                        schema = None
                        messages = self._messages(instruction, capability_context, None)
                        raw_response = self._backend.complete(messages)
                else:
                    raw_response = self._backend.complete(messages)
            except LLMBackendError as e:
                logger.error(f"LLM backend failed: {e}")
                return _infeasible(
                    instruction, f"LLM backend error: {e}", ErrorCode.LLM_ERROR, backend_error=e
                )
            except Exception as e:
                logger.error(f"Unexpected grounding error: {e}")
                return _infeasible(instruction, f"Unexpected error: {e}", ErrorCode.INTERNAL_ERROR)

            try:
                plan = self._parse_response(
                    raw_response, instruction, structured=schema is not None
                )
            except json.JSONDecodeError as e:
                last_parse_error = (
                    f"LLM returned invalid JSON: {e}. Raw response: {str(raw_response)[:200]}"
                )
                if attempt < self._max_retries:
                    logger.warning(
                        f"LLM returned invalid JSON on attempt {attempt}/{self._max_retries}. "
                        f"Retrying in {delay:.1f}s..."
                    )
                    time.sleep(delay)
                    delay *= self._retry_backoff
                    continue
                break

            except Exception as e:
                logger.error(f"Unexpected grounding error: {e}")
                return _infeasible(instruction, f"Unexpected error: {e}", ErrorCode.INTERNAL_ERROR)

            try:
                if plan.feasible and self._auto_chain:
                    plan = self._apply_auto_chaining(plan, instruction)

                if plan.feasible and 0 < self._max_plan_steps < len(plan.steps):
                    return _infeasible(
                        instruction,
                        f"The plan has {len(plan.steps)} steps, more than the limit of "
                        f"{self._max_plan_steps} (max_plan_steps).",
                        ErrorCode.PLAN_TOO_LONG,
                        steps=len(plan.steps),
                        max_plan_steps=self._max_plan_steps,
                    )

                if cache_key is not None and plan.feasible:
                    try:
                        cached_plan = deepcopy(plan)
                    except Exception:
                        logger.debug("Skipping plan cache: plan cannot be copied.")
                    else:
                        self._plan_cache[cache_key] = (cached_plan, time.monotonic())
                        self._plan_cache.move_to_end(cache_key)
                        if len(self._plan_cache) > self._cache_max_size:
                            self._plan_cache.popitem(last=False)

                return plan
            except Exception as e:
                logger.error(f"Unexpected grounding error: {e}")
                return _infeasible(instruction, f"Unexpected error: {e}", ErrorCode.INTERNAL_ERROR)

        return _infeasible(
            instruction,
            last_parse_error or "No response attempts were configured.",
            ErrorCode.INVALID_LLM_RESPONSE,
        )

    def _plan_schema(self, tag_filter: list[str] | None) -> PlanSchema | None:
        """The plan schema, if this grounding call should use structured output."""
        if not self._structured_output:
            return None
        if not callable(getattr(self._backend, "complete_structured", None)):
            return None
        if getattr(self._backend, "structured_output", True) is False:
            return None
        return self._registry.to_plan_schema(tags=tag_filter)

    def _messages(
        self, instruction: str, capability_context: str, schema: PlanSchema | None
    ) -> list[dict[str, str]]:
        template = SYSTEM_PROMPT_TEMPLATE if schema is None else STRUCTURED_SYSTEM_PROMPT_TEMPLATE
        step_limit = ""
        if self._max_plan_steps > 0:
            step_limit = (
                f"   Use at most {self._max_plan_steps} steps in total, including any steps\n"
                "   needed to meet preconditions. If more are needed, set feasible to false.\n"
            )
        system = template.format(capability_context=capability_context, step_limit=step_limit)
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": instruction},
        ]

    def _parse_response(
        self, raw: str | dict, instruction: str, structured: bool = False
    ) -> ActionPlan:
        """
        Parse the LLM response into an ActionPlan. raw is the reply text, or
        for structured output the plan object (or its text). Every check runs
        either way: a reply that follows the schema can still name a
        capability or value the registry rejects.
        """
        if isinstance(raw, dict):
            data: Any = raw
        else:
            # Strip any accidental markdown fences, including language tags like ```json
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                # Drop the opening fence line entirely (handles ``` and ```json etc.)
                lines = cleaned.split("\n")
                cleaned = "\n".join(lines[1:])
            if cleaned.endswith("```"):
                lines = cleaned.split("\n")
                cleaned = "\n".join(lines[:-1])
            cleaned = cleaned.strip()

            data = json.loads(cleaned)

        def invalid_response(message: str) -> ActionPlan:
            return _infeasible(
                instruction,
                f"LLM returned invalid response: {message}",
                ErrorCode.INVALID_LLM_RESPONSE,
            )

        if not isinstance(data, dict):
            return invalid_response("the top-level JSON value must be an object")

        feasible = data.get("feasible", True)
        if type(feasible) is not bool:
            return invalid_response("'feasible' must be a boolean")

        reason = data.get("reason", "")
        response_steps = data.get("steps", [])
        if not isinstance(response_steps, list):
            return invalid_response("'steps' must be a list")

        steps = []

        for index, step_data in enumerate(response_steps):
            if not isinstance(step_data, dict):
                return invalid_response(f"steps[{index}] must be an object")
            cap_name = step_data.get("capability_name", "")
            parameters = step_data.get("parameters", {})
            if not isinstance(parameters, dict):
                return invalid_response(f"steps[{index}].parameters must be an object")
            if structured:
                # The schema makes every parameter present; null means "use the default".
                parameters = {k: v for k, v in parameters.items() if v is not None}
            # Validate that the capability actually exists
            if self._registry.get(cap_name) is None:
                return _infeasible(
                    instruction,
                    f"LLM referenced unknown capability '{cap_name}'. "
                    "This is a hallucination — the capability is not registered.",
                    ErrorCode.UNKNOWN_CAPABILITY,
                    capability_name=cap_name,
                )
            steps.append(
                ActionStep(
                    capability_name=cap_name,
                    parameters=parameters,
                    rationale=step_data.get("rationale", ""),
                )
            )

        # Parameter validation — coerce types and check required fields
        if self._validator and steps and feasible:
            lookup = {s.capability_name: self._registry.get(s.capability_name) for s in steps}
            validated, failures = self._validator.validate_plan_steps(
                [s.to_dict() for s in steps], lookup, strict=self._strict_params
            )
            if failures:
                return _infeasible(
                    instruction,
                    "Parameter validation failed:\n" + "\n".join(m for _, _, m in failures),
                    ErrorCode.INVALID_PARAMETERS,
                    capability_name=failures[0][1],
                    failures=[m for _, _, m in failures],
                )
            steps = [
                ActionStep(
                    capability_name=v["capability_name"],
                    parameters=v["parameters"],
                    rationale=v["rationale"],
                )
                for v in validated
            ]

        return ActionPlan(
            steps=steps,
            original_instruction=instruction,
            feasible=feasible,
            reason=reason,
            # The LLM itself judged the instruction infeasible
            error_code=None if feasible else ErrorCode.LLM_DECLINED,
        )

    def _apply_auto_chaining(self, plan: ActionPlan, instruction: str) -> ActionPlan:
        """
        For each step in the plan, check if its preconditions are met.
        If not, use the registry's backward chainer to prepend the
        necessary prerequisite steps.

        Inserted steps get their parameter defaults filled in. The plan is
        infeasible if an inserted step has a required parameter (there is
        no value to give it), or if a precondition is only produced by a
        later step of the LLM's own plan (the plan is out of order; it is
        not reordered, because that can change what the plan does).
        """

        def infeasible(reason: str, code: str, **details: Any) -> ActionPlan:
            return _infeasible(instruction, reason, code, **details)

        # Inserted steps are always checked, even with validate_params=False:
        # their parameters come from the engine, not from the LLM.
        validator = self._validator or ParameterValidator()
        current_state = self._registry.get_state()
        final_steps: list[ActionStep] = []

        def step_tokens(capability, parameters: dict) -> tuple[list[str], list[str], list[str]]:
            """Filled-in (preconditions, postconditions, delete_conditions)."""
            values = CapabilityRegistry._values(capability, parameters)
            pre = []
            for template in capability.preconditions:
                try:
                    pre.append(tokens.instantiate(template, values))
                except KeyError:
                    continue  # no value: validation reports the parameter
            post, deletes = CapabilityRegistry.effects(capability, parameters)
            return pre, post, deletes

        for index, step in enumerate(plan.steps):
            cap = self._registry.get(step.capability_name)
            if cap is None:
                continue

            preconditions, _, _ = step_tokens(cap, step.parameters)
            if any(p not in current_state for p in preconditions):
                try:
                    chain = self._registry.resolve_steps(
                        step.capability_name,
                        parameters=step.parameters,
                        current_state=set(current_state),
                    )
                except UnsatisfiablePreconditionError as e:
                    return infeasible(
                        str(e),
                        ErrorCode.UNSATISFIED_PRECONDITION,
                        precondition=e.precondition,
                        required_by=e.required_by,
                    )
                except CircularDependencyError as e:
                    return infeasible(str(e), ErrorCode.CIRCULAR_DEPENDENCY)
                except (ValueError, RecursionError) as e:
                    return infeasible(str(e), ErrorCode.INTERNAL_ERROR)

                # Tokens the chain had to produce, in the order they were needed.
                needed: list[str] = []
                for chain_cap, chain_params in chain:
                    for token in step_tokens(chain_cap, chain_params)[0]:
                        if token not in current_state and token not in needed:
                            needed.append(token)

                for later_index in range(index + 1, len(plan.steps)):
                    later = plan.steps[later_index]
                    later_cap = self._registry.get(later.capability_name)
                    if later_cap is None:
                        continue
                    later_post = step_tokens(later_cap, later.parameters)[1]
                    late_tokens = [t for t in needed if t in later_post]
                    if late_tokens:
                        return infeasible(
                            f"Plan is out of order: '{step.capability_name}' "
                            f"(step {index + 1}) needs '{late_tokens[0]}', which the plan "
                            f"only produces later, in '{later.capability_name}' "
                            f"(step {later_index + 1}).",
                            ErrorCode.OUT_OF_ORDER,
                        )

                # Prepend the prerequisites (the goal itself is 'step').
                for prerequisite_cap, bound in chain[:-1]:
                    try:
                        parameters = validator.validate(prerequisite_cap, bound)
                    except ParameterValidationError as e:
                        required = [
                            p.name
                            for p in prerequisite_cap.parameters
                            if p.required and p.name not in bound
                        ]
                        if required:
                            # Only the LLM can supply these: the step must be in its plan
                            missing = ", ".join(f"'{name}'" for name in required)
                            return infeasible(
                                f"Auto-inserted prerequisite '{prerequisite_cap.name}' "
                                f"(needed by '{step.capability_name}') is missing required "
                                f"parameter(s): {missing}. Include '{prerequisite_cap.name}' "
                                "with its parameters in the plan.",
                                ErrorCode.INVALID_PARAMETERS,
                                capability_name=prerequisite_cap.name,
                                failures=[
                                    f"{name}: required parameter is missing" for name in required
                                ],
                            )
                        # The values bound from a token break the producer's limits
                        return infeasible(
                            f"Auto-inserted prerequisite '{prerequisite_cap.name}' "
                            f"(needed by '{step.capability_name}') can't take the values "
                            f"bound from its state token: {e}",
                            ErrorCode.INVALID_PARAMETERS,
                            capability_name=prerequisite_cap.name,
                            failures=list(e.failures),
                        )
                    final_steps.append(
                        ActionStep(
                            capability_name=prerequisite_cap.name,
                            parameters=parameters,
                            rationale=f"Auto-inserted prerequisite for '{step.capability_name}'",
                        )
                    )
                    _, post, deletes = step_tokens(prerequisite_cap, parameters)
                    tokens.apply_changes(current_state, post, deletes)

            final_steps.append(step)
            _, post, deletes = step_tokens(cap, step.parameters)
            tokens.apply_changes(current_state, post, deletes)

        plan.steps = final_steps
        return plan
