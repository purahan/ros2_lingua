"""
PlanRunnerMixin: how DispatcherNode runs a whole plan, on its worker thread.

The worker takes the next plan from the queue (dispatcher.plan_queue) and
runs it:

1. Every step is checked against the registry before the first one moves
   the robot. A plan that fails the check runs nothing.
2. The plan's max_plan_duration_sec budget starts.
3. Steps run one at a time through RobotCallsMixin. After a step succeeds,
   its postconditions are set and its delete_conditions cleared.
4. When a step fails, the RecoveryPlanner, if there is one, decides: retry
   the step, replan the rest (the new steps are checked too), run the safe
   fallback, or abort.
5. A cancel or a newer plan stops it between steps or during one; a step
   that was cancelled never counts. When the time budget runs out, the safe
   fallback runs if one is set and the plan fails with plan_timeout.

Each plan ends with (success, message, failed_step_index) and a final
ExecutionStatus: COMPLETED, FAILED, CANCELLED or RECOVERY_FAILED.

This is a mixin so the plan loop keeps working on the node's own state, as
before. It uses these from the node: get_logger(), remote_grounding,
_plans, _cancel_event, _shutdown_event, _active_job, _max_plan_duration,
_recovery_planner, _plan_state, _plan_cleared, _plan_routes,
_check_plan_steps(), _load_routes(), _step_effects(), _effects_from_cache(),
_dispatch_step(), _update_state() and _publish_status().
"""

from ros2_lingua_core import ErrorCode


class PlanRunnerMixin:
    """Runs plans for DispatcherNode. See the module docstring."""

    def _worker_loop(self):
        while not self._shutdown_event.is_set():
            job = self._plans.take_next(timeout=0.2)
            if job is None:
                continue
            outcome = (False, "Plan execution did not finish", -1)
            try:
                outcome = self._execute_plan(job.plan)
            except Exception as e:
                self.get_logger().error(f"Plan execution crashed: {e}")
                outcome = (False, f"Plan execution crashed: {e}", -1)
                self._publish_status(
                    "FAILED",
                    instruction=str(job.plan.get("original_instruction", "")),
                    message=outcome[1],
                )
            finally:
                self._plans.finish_active()
                job.finish(*outcome)

    def _start_plan_clock(self) -> None:
        """Start the running plan's max_plan_duration_sec budget."""
        self._plans.start_clock(self._max_plan_duration, self._plan_duration_exceeded)

    def _plan_duration_exceeded(self, job) -> None:
        """Timer callback: cancel the plan the budget was started for, if it still runs."""
        reason = f"Plan exceeded max_plan_duration_sec ({self._max_plan_duration:g} s)"
        if not self._plans.time_out(job, reason):
            return
        self.get_logger().error(
            f"Plan {job.plan_id} exceeded max_plan_duration_sec "
            f"({self._max_plan_duration:g} s). Cancelling it."
        )

    def _cancelled(self, i: int, total: int, cap_name: str, instruction: str, during: bool):
        """Report a cancelled plan; returns the plan outcome."""
        reason, timed_out = self._plans.cancel_state()
        if timed_out:
            return self._plan_timed_out_outcome(i, cap_name if during else "", reason, instruction)
        where = "during" if during else "before"
        self.get_logger().warning(f"Plan cancelled {where} step {i + 1}/{total}: {reason}")
        self._publish_status(
            "CANCELLED",
            step=cap_name if during else "",
            instruction=instruction,
            step_index=i if during else -1,
            message=reason,
        )
        return False, reason, -1

    def _plan_timed_out_outcome(self, i: int, cap_name: str, reason: str, instruction: str):
        """
        End a plan whose max_plan_duration_sec ran out: its step has been
        cancelled on the robot. Run the safe fallback, if one is set, then
        report FAILED with plan_timeout. Returns the plan outcome.
        """
        message = (
            f"{reason} during step {i + 1} '{cap_name}'"
            if cap_name
            else (f"{reason} before step {i + 1}")
        )
        self.get_logger().error(message)
        if self._active_job is not None:
            self._active_job.error_code = ErrorCode.PLAN_TIMEOUT

        has_fallback = (
            self._recovery_planner is not None and self._recovery_planner.config.safe_fallback
        )
        # Only if nothing else (a newer plan, a cancel) has stopped it since
        if has_fallback and self._plans.resume_after_timeout():
            message += f"; {self._run_safe_fallback(i, instruction)}"

        self._publish_status(
            "FAILED", step=cap_name, instruction=instruction, step_index=i, message=message
        )
        return False, message, i

    def _run_safe_fallback(self, step_index: int, instruction: str) -> str:
        """
        Check and run the recovery planner's safe fallback. Returns what
        happened, to append to the plan's failure message.
        """
        fallback_name = self._recovery_planner.config.safe_fallback
        fallback_params = self._recovery_planner.config.safe_fallback_params
        self.get_logger().warning(f"Recovery: executing fallback '{fallback_name}'")
        fallback, problem = self._check_plan_steps(
            [{"capability_name": fallback_name, "parameters": fallback_params}]
        )
        if problem:
            self.get_logger().error(f"Fallback '{fallback_name}' was not run: {problem[0]}")
            return f"fallback '{fallback_name}' was not run: {problem[0]}"
        fallback_params = fallback[0]["parameters"]
        self._publish_status(
            "FALLBACK", step=fallback_name, instruction=instruction, step_index=step_index
        )
        fb_success, fb_set, fb_clear = self._execute_step(fallback_name, fallback_params)
        if (fb_set or fb_clear) and not self._cancel_event.is_set():
            self._update_state(fb_set, fb_clear)
        if not fb_success:
            self.get_logger().error(f"Fallback '{fallback_name}' also failed.")
            return f"ran fallback '{fallback_name}', which also failed"
        return f"ran fallback '{fallback_name}'"

    def _reject_plan(self, problem: tuple, instruction: str, status: str = "FAILED") -> tuple:
        """Report a plan (or part of one) the registry check rejected; nothing ran."""
        message, code, index = problem
        self.get_logger().error(message)
        if self._active_job is not None:
            self._active_job.error_code = code
        self._publish_status(status, instruction=instruction, step_index=index, message=message)
        return False, message, index

    def _execute_plan(self, plan_data: dict) -> tuple:
        """Run a plan. Returns (success, message, failed_step_index)."""
        steps = plan_data.get("steps", [])
        instruction = str(plan_data.get("original_instruction", ""))
        # Replans use the same tag filter as the original grounding call
        tag_filter = plan_data.get("tag_filter")
        if tag_filter is not None and (
            not isinstance(tag_filter, list) or not all(isinstance(t, str) for t in tag_filter)
        ):
            self.get_logger().warning("Plan has an invalid 'tag_filter'; replanning without one.")
            tag_filter = None
        total = len(steps)
        plan_id = plan_data["plan_id"]

        self.get_logger().info(f"Executing plan {plan_id}: '{instruction}' ({total} steps)")
        self._publish_status("STARTED", instruction=instruction)

        # Every step is checked before the first one moves the robot
        steps, problem = self._check_plan_steps(steps)
        if problem:
            return self._reject_plan(problem, instruction)
        self._start_plan_clock()

        # Reset recovery planner state for this new plan
        if self._recovery_planner:
            self._recovery_planner.reset()

        # Track the symbolic state for recovery replanning. Start from the snapshot
        # the grounding node publishes with the plan; _update_state keeps it current.
        snapshot = plan_data.get("state", [])
        if not isinstance(snapshot, list) or not all(isinstance(t, str) for t in snapshot):
            self.get_logger().warning("Plan has an invalid 'state' snapshot; ignoring it.")
            snapshot = []
        self._plan_state = set(snapshot)
        self._plan_cleared = set()
        self._plan_routes = {}
        self._load_routes(steps)

        i = 0
        while i < len(steps):
            if self._cancel_event.is_set():
                return self._cancelled(i, len(steps), "", instruction, during=False)

            step = steps[i]
            if not isinstance(step, dict):
                message = f"Invalid plan: step {i + 1} is not an object"
                self.get_logger().error(message)
                self._publish_status(
                    "FAILED", instruction=instruction, step_index=i, message=message
                )
                return False, message, i
            cap_name = step.get("capability_name", "")
            params = step.get("parameters", {})

            self.get_logger().info(f"Step {i + 1}/{len(steps)}: {cap_name}")
            self._publish_status(
                "STEP_STARTED", step=cap_name, instruction=instruction, step_index=i
            )

            success, state_set, state_clear = self._execute_step(
                cap_name, params, self._step_effects(step)
            )

            # A cancelled step never counts, whatever it returned
            if self._cancel_event.is_set():
                return self._cancelled(i, len(steps), cap_name, instruction, during=True)

            if state_set or state_clear:
                self._update_state(state_set, state_clear)

            if success:
                self._publish_status(
                    "STEP_COMPLETE", step=cap_name, instruction=instruction, step_index=i
                )
                i += 1
                continue

            # ── Step failed — attempt recovery if planner available ──
            if self._recovery_planner is None:
                message = f"Step '{cap_name}' failed (no recovery planner)."
                self.get_logger().error(f"{message} Aborting plan.")
                self._publish_status(
                    "FAILED", step=cap_name, instruction=instruction, step_index=i, message=message
                )
                return False, message, i

            self.remote_grounding.failed_step = cap_name
            decision = self._recovery_planner.on_step_failed(
                failed_step=step,
                step_index=i,
                original_instruction=instruction,
                current_state=set(self._plan_state),
                error=f"Step '{cap_name}' returned failure",
                tag_filter=tag_filter,
                state_clear=set(self._plan_cleared),
            )

            # Replanning can take a while; a plan cancelled meanwhile stops here
            if self._cancel_event.is_set():
                return self._cancelled(i, len(steps), cap_name, instruction, during=True)

            if decision.strategy == "retry":
                self.get_logger().info(f"Recovery: retrying '{cap_name}'")
                self._publish_status(
                    "STEP_RETRY", step=cap_name, instruction=instruction, step_index=i
                )
                # Loop will re-execute the same step (i not incremented)
                continue

            elif decision.strategy == "replan":
                self.get_logger().info(
                    f"Recovery: replanned — {len(decision.new_plan.steps)} new step(s)"
                )
                self._publish_status(
                    "REPLANNING",
                    step=cap_name,
                    instruction=instruction,
                    step_index=i,
                    message=f"{len(decision.new_plan.steps)} new step(s)",
                )
                # Replace remaining steps with the new plan, once it passes the check
                new_steps = [
                    s.to_dict() if hasattr(s, "to_dict") else s for s in decision.new_plan.steps
                ]
                new_steps, problem = self._check_plan_steps(new_steps)
                if self._cancel_event.is_set():
                    return self._cancelled(i, len(steps), cap_name, instruction, during=True)
                if problem:
                    return self._reject_plan(problem, instruction, status="RECOVERY_FAILED")
                steps = new_steps
                self._load_routes(steps)
                i = 0  # restart from the beginning of the new plan
                continue

            elif decision.strategy == "fallback":
                message = f"Step '{cap_name}' failed; {self._run_safe_fallback(i, instruction)}"
                self._publish_status(
                    "RECOVERY_FAILED",
                    step=cap_name,
                    instruction=instruction,
                    step_index=i,
                    message=message,
                )
                return False, message, i

            else:  # abort
                message = f"Step '{cap_name}' failed; recovery aborted: {decision.reason}"
                self.get_logger().error(f"Recovery: aborting. Reason: {decision.reason}")
                self._publish_status(
                    "RECOVERY_FAILED",
                    step=cap_name,
                    instruction=instruction,
                    step_index=i,
                    message=message,
                )
                return False, message, i

        self._publish_status("COMPLETED", instruction=instruction)
        self.get_logger().info(f"Plan {plan_id} executed successfully.")
        return True, "Plan completed", -1

    def _execute_step(
        self, capability_name: str, parameters: dict, effects: tuple | None = None
    ) -> tuple:
        """
        Route a single step to the appropriate dispatch level.
        Returns (success: bool, state_set: list, state_clear: list): on success,
        the step's postconditions and delete_conditions (effects, or else
        filled in from the capability cache).
        """
        if effects is None:
            effects = self._effects_from_cache(capability_name, parameters)
        success, _, _ = self._dispatch_step(capability_name, parameters)
        if not success:
            return False, [], []
        return True, list(effects[0]), list(effects[1])
