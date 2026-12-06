"""
ros2_lingua.remote_grounding
-----------------------------
Lets a RecoveryPlanner in the dispatcher replan through the grounding node.

RecoveryPlanner needs a grounding engine (to replan) and a registry (to sync
the state before replanning, and to check the fallback exists). Both live in
the grounding node's process. RemoteGrounding stands in for both:

    planner = RecoveryPlanner(config, grounding_engine=remote, registry=remote)

  - apply_state_changes() records the state diff instead of applying it.
  - ground() calls lingua/replan with that diff, so the grounding node
    updates its registry and grounds in one call, and returns the new plan
    without publishing it.
  - get() looks a capability up in the dispatcher's plan routing and cache.

The DispatcherNode creates one and passes it to make_recovery_planner() in a
dispatch_config_module, so a custom planner can replan too.
"""

import json
from collections.abc import Iterable

from ros2_lingua_core import ActionPlan, ActionStep, ErrorCode
from ros2_lingua_interfaces.srv import Replan


class RemoteGrounding:
    """GroundingEngine and registry stand-in for RecoveryPlanner, backed by lingua/replan."""

    def __init__(self, node, client, timeout_sec: float):
        """
        Args:
            node:        The DispatcherNode (its worker waits on the call).
            client:      A client for the Replan service at lingua/replan.
            timeout_sec: How long to wait for a replan.
        """
        self._node = node
        self._client = client
        self._timeout_sec = timeout_sec
        self._state_set: set[str] = set()
        self._state_clear: set[str] = set()
        # The capability whose failure led to the replan (for the grounding node's log)
        self.failed_step = ""

    # ── Registry stand-in ──────────────────────────────────────────

    def apply_state_changes(
        self, set_tokens: Iterable[str] = (), clear_tokens: Iterable[str] = ()
    ) -> None:
        """Record the state to send with the next replan."""
        self._state_set = set(set_tokens)
        self._state_clear = set(clear_tokens)

    def get(self, name: str):
        """The capability's routing, if the dispatcher knows it; else None."""
        return self._node._lookup_capability(name)

    # ── Grounding engine stand-in ──────────────────────────────────

    def ground(self, instruction: str, tag_filter: list[str] | None = None) -> ActionPlan:
        """
        Replan through lingua/replan. Call it from the dispatcher's plan worker:
        it waits for the response there, and gives up if the plan is cancelled.

        Never raises: a failure is returned as an infeasible plan.
        """
        request = Replan.Request()
        request.instruction = instruction
        request.tag_filter = list(tag_filter or [])
        request.state_set = sorted(self._state_set)
        request.state_clear = sorted(self._state_clear)
        request.failed_step = self.failed_step

        def infeasible(reason: str, code: str = ErrorCode.INTERNAL_ERROR) -> ActionPlan:
            # Failures here (no answer, cancelled, bad reply) are not the planner's
            return ActionPlan(
                steps=[],
                original_instruction=instruction,
                feasible=False,
                reason=reason,
                error_code=code,
            )

        if not self._client.wait_for_service(timeout_sec=2.0):
            return infeasible("lingua/replan is not available. Is the grounding node running?")

        future = self._client.call_async(request)
        outcome = self._node._wait_for_future(future, self._timeout_sec, cancellable=True)
        if outcome != "done":
            self._client.remove_pending_request(future)
            if outcome == "cancelled":
                return infeasible("The plan was cancelled while replanning.")
            return infeasible(f"lingua/replan did not answer within {self._timeout_sec}s.")

        response = future.result()
        if not response.success:
            return infeasible(
                response.message or "Replanning failed.",
                response.error_code or ErrorCode.INTERNAL_ERROR,
            )

        try:
            data = json.loads(response.plan_json)
            steps = data["steps"]
            plan = ActionPlan(
                steps=[
                    ActionStep(
                        capability_name=s["capability_name"],
                        parameters=s.get("parameters", {}),
                        rationale=s.get("rationale", ""),
                    )
                    for s in steps
                ],
                original_instruction=instruction,
                tag_filter=list(tag_filter) if tag_filter is not None else None,
                plan_id=response.plan_id or data.get("plan_id", ""),
            )
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            return infeasible(f"lingua/replan returned an invalid plan: {e}")

        # Keep the routing the new steps carry
        self._node._load_routes(steps)
        return plan
