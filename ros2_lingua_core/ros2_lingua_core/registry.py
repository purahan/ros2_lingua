"""
ros2_lingua_core.registry
--------------------------
The CapabilityRegistry is the in-memory store of all capabilities
that have been registered by nodes in the system.

It also handles:
- Capability lookup by name
- State tracking (which symbolic states are currently true)
- Dependency resolution (chaining capabilities via pre/postconditions)
"""

from collections.abc import Iterable
from threading import RLock
from typing import Any

from . import tokens
from .errors import CircularDependencyError, UnsatisfiablePreconditionError
from .plan_schema import PlanSchema, build_plan_schema
from .schema import Capability


class CapabilityRegistry:
    """
    Central store for all registered capabilities and current robot state.

    This is intentionally kept free of any ROS 2 dependencies so it
    can be unit-tested independently.

    Usage:
        registry = CapabilityRegistry()
        registry.register(my_capability)
        caps = registry.get_all()
        chain = registry.resolve_chain("pick_up_object", current_state={"robot_is_balanced"})
    """

    def __init__(self):
        self._lock = RLock()

        # name -> Capability
        self._capabilities: dict[str, Capability] = {}

        # Current symbolic state of the robot
        # e.g. {"robot_is_balanced", "arm_is_free"}
        self._state: set[str] = set()

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, capability: Capability) -> None:
        """
        Register a capability. Raises ValueError if malformed or duplicate.
        """
        with self._lock:
            capability.validate()
            if capability.name in self._capabilities:
                raise ValueError(
                    f"Capability '{capability.name}' is already registered. Use update() to replace it."
                )
            self._capabilities[capability.name] = capability

    def update(self, capability: Capability) -> None:
        """Register or overwrite a capability."""
        with self._lock:
            capability.validate()
            self._capabilities[capability.name] = capability

    def unregister(self, name: str) -> None:
        """Remove a capability by name."""
        with self._lock:
            self._capabilities.pop(name, None)

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def get(self, name: str) -> Capability | None:
        with self._lock:
            return self._capabilities.get(name)

    def get_all(self) -> list[Capability]:
        with self._lock:
            return list(self._capabilities.values())

    def names(self) -> list[str]:
        with self._lock:
            return list(self._capabilities.keys())

    def get_by_tag(self, tag: str) -> list[Capability]:
        """
        Return all capabilities that include the given tag.

        Example:
            locomotion_caps = registry.get_by_tag(Tags.LOCOMOTION)
            manipulation_caps = registry.get_by_tag("manipulation")
        """
        with self._lock:
            return [c for c in self._capabilities.values() if tag in c.tags]

    def get_by_tags(self, tags: list[str], match: str = "any") -> list[Capability]:
        """
        Return capabilities matching the given tags.

        Args:
            tags: List of tags to filter by
            match: "any" returns capabilities matching at least one tag (OR logic)
                   "all" returns capabilities matching every tag (AND logic)

        Example:
            # Capabilities tagged as both locomotion AND outdoor
            caps = registry.get_by_tags(["locomotion", "outdoor"], match="all")

            # Capabilities tagged as either manipulation OR speech
            caps = registry.get_by_tags(["manipulation", "speech"], match="any")
        """
        with self._lock:
            if match == "all":
                return [c for c in self._capabilities.values() if all(t in c.tags for t in tags)]
            else:  # "any"
                return [c for c in self._capabilities.values() if any(t in c.tags for t in tags)]

    def get_all_tags(self) -> list[str]:
        """Return a sorted list of all unique tags currently in the registry."""
        with self._lock:
            all_tags: set[str] = set()
            for cap in self._capabilities.values():
                all_tags.update(cap.tags)
            return sorted(all_tags)

    def get_untagged(self) -> list[Capability]:
        """Return all capabilities that have no tags assigned."""
        with self._lock:
            return [c for c in self._capabilities.values() if not c.tags]

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def set_state(self, token: str) -> None:
        """Mark a symbolic state token as true."""
        with self._lock:
            self._state.add(token)

    def clear_state(self, token: str) -> None:
        """Mark a symbolic state token as false."""
        with self._lock:
            self._state.discard(token)

    def update_state(self, tokens: set[str]) -> None:
        """Replace the entire state set."""
        with self._lock:
            self._state = set(tokens)

    def apply_state_changes(
        self, set_tokens: Iterable[str] = (), clear_tokens: Iterable[str] = ()
    ) -> None:
        """
        Mark set_tokens true and clear_tokens false in one step, leaving
        every other token as it is. A token in both is cleared.

        A clear token containing "*" is a pattern: "at(*)" clears every
        at(...) token. Patterns are applied before set_tokens, so clearing
        "at(*)" and setting "at(kitchen)" together leaves at(kitchen).
        """
        with self._lock:
            tokens.apply_changes(self._state, set_tokens, clear_tokens)

    def get_state(self) -> set[str]:
        with self._lock:
            return set(self._state)

    def is_satisfied(self, preconditions: list[str]) -> bool:
        """Returns True if all preconditions are in the current state."""
        with self._lock:
            return all(p in self._state for p in preconditions)

    # ------------------------------------------------------------------
    # Dependency resolution
    # ------------------------------------------------------------------

    def resolve_chain(
        self,
        goal_capability_name: str,
        current_state: set[str] | None = None,
        max_depth: int = 10,
        parameters: dict[str, Any] | None = None,
    ) -> list[Capability]:
        """
        Given a goal capability, return the ordered sequence of capabilities
        that need to execute to satisfy all preconditions, starting from
        the current state. resolve_steps() also returns each step's parameters.

        Uses a simple backward-chaining planner:
        - Start from the goal capability
        - For each unsatisfied precondition, find a capability that produces it
        - Recursively satisfy that capability's preconditions
        - Return the flattened, ordered execution plan

        Args:
            goal_capability_name: The capability we ultimately want to run
            current_state: The symbolic states currently true. Defaults to
                           the registry's tracked state if not provided.
            max_depth: Prevents infinite recursion in circular dependencies
            parameters: The goal's parameters, which fill in templated
                        preconditions such as "at({location_name})"

        Returns:
            Ordered list of capabilities to execute (goal is last)

        Raises:
            ValueError: If the goal capability is not registered
            UnsatisfiablePreconditionError: If a precondition cannot be satisfied
                by any capability (a ValueError subclass)
            CircularDependencyError: If dependency depth exceeds max_depth
                (a RecursionError subclass)
        """
        steps = self.resolve_steps(goal_capability_name, parameters, current_state, max_depth)
        return [capability for capability, _ in steps]

    def resolve_steps(
        self,
        goal_capability_name: str,
        parameters: dict[str, Any] | None = None,
        current_state: set[str] | None = None,
        max_depth: int = 10,
    ) -> list[tuple[Capability, dict[str, Any]]]:
        """
        Like resolve_chain(), but returns (capability, parameters) pairs.

        An inserted producer gets the parameters bound by matching its
        postcondition template to the token it must produce: to produce
        "at(table)", a producer of "at({location_name})" gets
        {"location_name": "table"}. Bound values are strings; the caller
        validates them (types, limits, defaults, required parameters).

        The goal keeps the parameters given. A precondition that refers to a
        parameter with no value can't be filled in, so it is skipped here;
        validating the step reports the missing parameter.

        Effects are simulated in order: a step's delete_conditions are applied
        (with {*} matching any value), then its postconditions.
        """
        with self._lock:
            current_state = self.get_state() if current_state is None else set(current_state)

            goal = self.get(goal_capability_name)
            if goal is None:
                raise ValueError(f"Capability '{goal_capability_name}' is not registered.")

            plan: list[tuple[Capability, dict[str, Any]]] = []
            self._backward_chain(
                goal, dict(parameters or {}), current_state, plan, depth=0, max_depth=max_depth
            )
            return plan

    @staticmethod
    def _values(capability: Capability, parameters: dict[str, Any]) -> dict[str, Any]:
        """The values templates are filled in with: defaults, then the given parameters."""
        values = {p.name: p.default for p in capability.parameters if p.default is not None}
        values.update(parameters)
        return values

    @classmethod
    def effects(
        cls, capability: Capability, parameters: dict[str, Any]
    ) -> tuple[list[str], list[str]]:
        """
        A step's filled-in (postconditions, delete_conditions). A template
        that refers to a parameter with no value is left out.
        """
        values = cls._values(capability, parameters)

        def fill(templates: list[str]) -> list[str]:
            filled = []
            for template in templates:
                try:
                    filled.append(tokens.instantiate(template, values))
                except KeyError:
                    continue
            return filled

        return fill(capability.postconditions), fill(capability.delete_conditions)

    def _backward_chain(
        self,
        capability: Capability,
        parameters: dict[str, Any],
        current_state: set[str],
        plan: list[tuple[Capability, dict[str, Any]]],
        depth: int,
        max_depth: int,
    ) -> set[str]:
        """
        Recursive backward chaining. Returns the state after this
        capability and all its prerequisites have been resolved.
        """
        if depth > max_depth:
            raise CircularDependencyError(
                f"Dependency chain exceeded max depth of {max_depth}. Possible circular dependency."
            )

        values = self._values(capability, parameters)
        for template in capability.preconditions:
            try:
                precondition = tokens.instantiate(template, values)
            except KeyError:
                continue  # a parameter with no value: validation reports it
            # Checked as we go: an earlier producer may already have made it true
            if precondition in current_state:
                continue
            found = self._find_producer(precondition)
            if found is None:
                raise UnsatisfiablePreconditionError(precondition, capability.name)
            producer, bindings = found
            # Recursively satisfy the producer's preconditions
            current_state = self._backward_chain(
                producer, bindings, current_state, plan, depth + 1, max_depth
            )

        # All preconditions satisfied — add this step to the plan
        step = (capability, dict(parameters))
        if step not in plan:
            plan.append(step)

        # Apply its effects to the state
        set_tokens, clear_tokens = self.effects(capability, parameters)
        tokens.apply_changes(current_state, set_tokens, clear_tokens)
        return current_state

    def _find_producer(self, token: str) -> tuple[Capability, dict[str, str]] | None:
        """
        Find the first registered capability with a postcondition matching
        token, and the parameter values that match binds ({} for a plain token).
        """
        with self._lock:
            for cap in self._capabilities.values():
                for template in cap.postconditions:
                    bindings = tokens.match(template, token)
                    if bindings is not None:
                        return cap, bindings
            return None

    # ------------------------------------------------------------------
    # LLM context generation
    # ------------------------------------------------------------------

    def offered_capabilities(self, tags: list[str] | None = None) -> list[Capability]:
        """
        The capabilities offered to the LLM for this tag filter: those with at
        least one of the tags, plus every untagged capability (so nothing is
        hidden by accident). With tags=None, all of them.
        """
        with self._lock:
            if tags is None:
                return list(self._capabilities.values())
            capabilities = self.get_by_tags(tags, match="any")
            seen = {c.name for c in capabilities}
            capabilities.extend(c for c in self.get_untagged() if c.name not in seen)
            return capabilities

    def to_plan_schema(self, tags: list[str] | None = None) -> PlanSchema | None:
        """
        The JSON Schema for a plan using the capabilities to_llm_context(tags)
        shows the LLM, for backends with structured output. None if no
        capability is offered. See ros2_lingua_core.plan_schema.
        """
        return build_plan_schema(self.offered_capabilities(tags))

    def to_llm_context(self, tags: list[str] | None = None) -> str:
        """
        Returns a formatted string describing registered capabilities,
        suitable for injection into an LLM system prompt.

        Args:
            tags: Optional list of tags to filter by. If provided, only
                  capabilities matching at least one of these tags are
                  included. If None, all capabilities are included.

        Example:
            # Only show locomotion and manipulation capabilities
            context = registry.to_llm_context(tags=["locomotion", "manipulation"])
        """
        with self._lock:
            if not self._capabilities:
                return "No capabilities are currently registered."

            capabilities = self.offered_capabilities(tags)
            if not capabilities:
                return f"No capabilities found matching tags: {tags}"

            tag_note = f" (filtered by tags: {tags})" if tags else ""
            lines = [f"Available robot capabilities{tag_note}:\n"]
            for cap in capabilities:
                lines.append(cap.to_llm_description())
                lines.append("")

            lines.append(f"\nCurrent robot state: {sorted(self._state) or 'none'}")
            return "\n".join(lines)
