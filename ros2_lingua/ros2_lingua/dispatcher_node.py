"""
ros2_lingua.dispatcher_node
----------------------------
Executes plans and routes each step to the appropriate dispatch protocol.

Plans arrive two ways:
  - The lingua/current_plan topic, published by the GroundingNode.
  - The lingua/execute action (ExecutePlan), for callers that want the
    outcome, per-step feedback and cancellation of their own plan.
Either way the newest plan wins: it preempts the running one.

Every plan has a plan_id (generated here if the plan has none), which is
in each ExecutionStatus on lingua/execution_status. A step's ros_action
and ros_service come from the plan when it carries them, otherwise from the
lingua/capabilities broadcast. After a step succeeds, its postconditions are
set and its delete_conditions cleared: the plan carries them filled in with
the step's parameters ("at(table)"); for steps without them they are filled
in from the broadcast capability. A clear like "at(*)" matches any value.

Three dispatch levels, checked in order:

  Level 1 — LinguaAction server (preferred)
    The capability's ros_action points to a node implementing the
    generic LinguaAction interface. Works out of the box.

  Level 2 — DispatchConfig mapping
    A DispatchConfig instance is provided mapping capability names to
    existing typed actions/services. Zero subclassing required.

  Level 3 — Subclass override (escape hatch)
    Override _call_action_typed() / _call_service_typed(), which are
    called when no LinguaAction / LinguaService server answers.

After each step completes, the dispatcher automatically updates
/lingua/update_state with the state_set/state_clear from the result.

Threading model:
  Plans run on a dedicated worker thread. ROS callbacks only enqueue
  work or set flags, so they never block the executor. The worker waits
  on futures that the executor completes, which keeps /lingua/cancel
  responsive and lets a new plan preempt the running one.

Failure handling:
  A step whose server is unavailable FAILS. Set the allow_demo_mode
  parameter to simulate missing servers instead (never on a real robot).
  On timeout or cancellation the in-flight goal is cancelled on the
  server, and no postconditions are applied.

Where the code is:
  This module has DispatcherNode itself: parameters, ROS endpoints, plan
  intake, the registry copy, state updates and status publishing. The rest
  is in ros2_lingua.dispatcher: plan_check (parsing and checks), config
  (dispatch_config_module, recovery.*), plan_queue (which plan runs),
  plan_runner (PlanRunnerMixin: running a plan) and robot_calls
  (RobotCallsMixin: running a step on the robot).
"""

import contextlib
import json
import threading
import time

from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.task import Future
from std_msgs.msg import String
from std_srvs.srv import Empty

from ros2_lingua.dispatcher.config import load_config_module, planner_from_parameters
from ros2_lingua.dispatcher.plan_check import (
    check_plan_steps,
    effects_from_capability,
    parse_plan,
    plan_routes,
    step_effects,
)
from ros2_lingua.dispatcher.plan_queue import PlanJob, PlanQueue
from ros2_lingua.dispatcher.plan_runner import PlanRunnerMixin
from ros2_lingua.dispatcher.robot_calls import (  # noqa: F401 (re-exported)
    CANCEL_TIMEOUT_SEC,
    CANCELLED,
    DONE,
    SERVER_WAIT_SEC,
    TIMED_OUT,
    RobotCallsMixin,
)
from ros2_lingua.node_runner import run_node
from ros2_lingua.remote_grounding import RemoteGrounding
from ros2_lingua_core import (
    ParameterValidator,
    RecoveryPlanner,
    tokens,
)
from ros2_lingua_interfaces.action import ExecutePlan
from ros2_lingua_interfaces.msg import ExecutionStatus
from ros2_lingua_interfaces.srv import Replan, UpdateState

# How long a plan waits for a capability missing from the broadcast registry copy
CAPABILITY_WAIT_SEC = 2.0

# Matches the GroundingNode's publisher: the latest capability list, kept for
# subscribers that start later. A publisher must be transient-local to match.
CAPABILITIES_QOS = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)


# The name the node used before the queue moved to dispatcher.plan_queue
_PlanJob = PlanJob


class DispatcherNode(PlanRunnerMixin, RobotCallsMixin, Node):
    """
    Executes ActionPlans produced by the GroundingNode.

    Parameters:
        step_timeout_sec (float): Max seconds to wait for a single step.
                                  Default: 60.0
        allow_demo_mode (bool):   Simulate steps whose server is unavailable
                                  and report them as successful. Default: False.
                                  Never enable this on a real robot.
        verify_plans (bool):      Check every plan against the registry (the
                                  lingua/capabilities broadcast) before it runs:
                                  registered capabilities, routing that matches
                                  the registry, valid parameters. Replanned steps
                                  and the safe fallback are checked too. A plan
                                  that fails runs nothing. Default: True.
        max_plan_steps (int):     The most steps a plan may have. A longer plan,
                                  or a replan longer than this, runs nothing and
                                  fails with plan_too_long. 0 means no limit.
                                  Default: 20.
        max_plan_duration_sec (float): The longest a plan may run, from its first
                                  step. When it runs out, the running step is
                                  cancelled on the robot, the safe fallback runs
                                  if one is set, and the plan fails with
                                  plan_timeout. 0 means no limit. Default: 600.0.
        dispatch_config_module (str): Python module to load a DispatchConfig
                                  and/or RecoveryPlanner from, e.g.
                                  "my_robot.lingua_config". It may define
                                  make_dispatch_config(node) -> DispatchConfig and
                                  make_recovery_planner(node, grounding) -> RecoveryPlanner.
                                  Default: "" (none).
        recovery.enabled (bool):  Build a RecoveryPlanner from the recovery.*
                                  parameters below. Default: False (a failed
                                  step aborts the plan).
        recovery.max_retries (int):        Retries per step. Default: 2.
        recovery.enable_replan (bool):     Replan via lingua/replan. Default: True.
        recovery.max_replans (int):        Replans per plan. Default: 1.
        recovery.safe_fallback (str):      Capability to run before giving up,
                                           e.g. "return_to_home". Default: "" (none).
        recovery.safe_fallback_params (str): Its parameters as a JSON object. Default: "{}".
        recovery.replan_timeout_sec (float): How long to wait for lingua/replan. Default: 30.0.

    Constructor arguments (for a custom entry point) take precedence over
    dispatch_config_module, which takes precedence over the parameters:
        dispatch_config:          Optional DispatchConfig instance (Level 2).
        recovery_planner:         Optional RecoveryPlanner for step failure handling.
                                  To let it replan, build it after the node with
                                  node.remote_grounding as its grounding_engine and
                                  registry, and pass it to set_recovery_planner().
        **kwargs:                 Passed to rclpy.node.Node (e.g. namespace,
                                  parameter_overrides).
    """

    def __init__(self, dispatch_config=None, recovery_planner=None, **kwargs):
        super().__init__("lingua_dispatcher_node", **kwargs)

        self.declare_parameter("step_timeout_sec", 60.0)
        self.declare_parameter("allow_demo_mode", False)
        # Check every plan against the registry before running it
        self.declare_parameter("verify_plans", True)
        # Bounds on a whole plan (0 = no limit)
        self.declare_parameter("max_plan_steps", 20)
        self.declare_parameter("max_plan_duration_sec", 600.0)
        self.declare_parameter("dispatch_config_module", "")
        self.declare_parameter("recovery.enabled", False)
        self.declare_parameter("recovery.max_retries", 2)
        self.declare_parameter("recovery.enable_replan", True)
        self.declare_parameter("recovery.max_replans", 1)
        self.declare_parameter("recovery.safe_fallback", "")
        self.declare_parameter("recovery.safe_fallback_params", "{}")
        self.declare_parameter("recovery.replan_timeout_sec", 30.0)
        self._step_timeout = self.get_parameter("step_timeout_sec").value
        self._allow_demo_mode = self.get_parameter("allow_demo_mode").value
        self._verify_plans = self.get_parameter("verify_plans").value
        self._max_plan_steps = self.get_parameter("max_plan_steps").value
        self._max_plan_duration = self.get_parameter("max_plan_duration_sec").value
        self._validator = ParameterValidator()
        self._dispatch_config = dispatch_config
        self._recovery_planner = recovery_planner

        self._callback_group = ReentrantCallbackGroup()

        # Subscribe to plans from the GroundingNode
        self._plan_sub = self.create_subscription(
            String,
            "lingua/current_plan",
            self._handle_plan,
            10,
            callback_group=self._callback_group,
        )

        # Run plans on request, reporting the outcome to the caller
        self._execute_server = ActionServer(
            self,
            ExecutePlan,
            "lingua/execute",
            execute_callback=self._handle_execute_goal,
            cancel_callback=self._handle_execute_cancel,
            callback_group=self._callback_group,
        )

        # Capability registry, for steps whose plan does not carry their routing
        self._caps_sub = self.create_subscription(
            String,
            "lingua/capabilities",
            self._handle_capabilities,
            CAPABILITIES_QOS,
        )

        # Publish execution status
        self._status_pub = self.create_publisher(
            ExecutionStatus,
            "lingua/execution_status",
            10,
        )

        # State update client — used after each step completes
        self._state_client = self.create_client(
            UpdateState,
            "lingua/update_state",
            callback_group=self._callback_group,
        )

        # Plan cancellation handling
        self._cancel_srv = self.create_service(
            Empty,
            "lingua/cancel",
            self._handle_cancel,
            callback_group=self._callback_group,
        )

        # Cached action clients keyed by action name
        self._action_clients = {}

        # Cached service clients keyed by service name
        self._service_clients = {}

        # Capability cache from registry broadcast
        self._capability_map = {}

        # Routing carried by the running plan's steps, by capability name (worker thread only)
        self._plan_routes: dict[str, dict] = {}

        # Symbolic state as seen by the running plan (worker thread only):
        # tokens known true, and tokens the plan has cleared since it started.
        self._plan_state: set[str] = set()
        self._plan_cleared: set[str] = set()

        # --- Plan worker ---
        # The queue holds the newest plan not yet started (latest wins) and the
        # running one; _cancel_event is set to stop it (see dispatcher.plan_queue).
        self._plans = PlanQueue()
        self._cancel_event = self._plans.cancel_event
        self._shutdown_event = self._plans.shutdown_event
        self._open_goals = set()  # lingua/execute goals that have no result yet
        self._worker = threading.Thread(
            target=self._worker_loop, name="lingua_plan_worker", daemon=True
        )
        self._worker.start()

        # Replanning through the grounding node, for recovery planners in this process
        self._replan_client = self.create_client(
            Replan, "lingua/replan", callback_group=self._callback_group
        )

        try:
            if self._max_plan_steps < 0:
                raise ValueError("max_plan_steps must be 0 (no limit) or positive")
            if self._max_plan_duration < 0:
                raise ValueError("max_plan_duration_sec must be 0 (no limit) or positive")
            replan_timeout = self.get_parameter("recovery.replan_timeout_sec").value
            if not replan_timeout > 0:
                raise ValueError("recovery.replan_timeout_sec must be positive")
            self.remote_grounding = RemoteGrounding(self, self._replan_client, replan_timeout)
            self._configure(
                explicit_config=dispatch_config is not None,
                explicit_planner=recovery_planner is not None,
            )
        except Exception:
            # Don't leave the worker thread and servers running
            self.destroy_node()
            raise

        recovery_status = (
            f"recovery={self._recovery_planner.config.max_retries} retries"
            if self._recovery_planner
            else "recovery=off"
        )
        self.get_logger().info(f"DispatcherNode ready ({recovery_status}).")
        if not self._verify_plans:
            self.get_logger().warning(
                "verify_plans is OFF: plans run without being checked against the "
                "registry. Any process on the graph can send the robot any step."
            )
        if self._allow_demo_mode:
            self.get_logger().warning(
                "allow_demo_mode is ON: steps whose server is unavailable are "
                "SIMULATED and reported as successful. Never use this on a real robot."
            )

    def _configure(self, explicit_config: bool, explicit_planner: bool) -> None:
        """
        Fill in what the constructor was not given: first from
        dispatch_config_module, then the recovery planner from parameters.
        Raises if the module or a parameter is invalid, so the node does not
        start with half its configuration.
        """
        module_path = self.get_parameter("dispatch_config_module").value.strip()
        if module_path:
            self._load_config_module(module_path, explicit_config, explicit_planner)

        if self._recovery_planner is None and self.get_parameter("recovery.enabled").value:
            self._recovery_planner = self._planner_from_parameters()

    def _load_config_module(
        self, module_path: str, explicit_config: bool, explicit_planner: bool
    ) -> None:
        load_config_module(
            module_path,
            self,
            self.remote_grounding,
            set_config=None if explicit_config else self.set_dispatch_config,
            set_planner=None if explicit_planner else self.set_recovery_planner,
        )

    def _planner_from_parameters(self) -> RecoveryPlanner:
        return planner_from_parameters(
            lambda name: self.get_parameter(f"recovery.{name}").value, self.remote_grounding
        )

    def set_dispatch_config(self, dispatch_config) -> None:
        """Set or replace the DispatchConfig after construction."""
        self._dispatch_config = dispatch_config
        self.get_logger().info(
            f"DispatchConfig registered for: {dispatch_config.registered_capabilities()}"
        )

    def set_recovery_planner(self, recovery_planner) -> None:
        """Set or replace the RecoveryPlanner after construction."""
        self._recovery_planner = recovery_planner
        self.get_logger().info(
            f"RecoveryPlanner set: max_retries={recovery_planner.config.max_retries}, "
            f"replan={recovery_planner.config.enable_replan}, "
            f"fallback={recovery_planner.config.safe_fallback}"
        )

    def stop_plans(self) -> bool:
        """
        Cancel the running plan, and its step on the robot, and accept no more.

        Returns True once the plan has ended and the clients of lingua/execute
        have their results. Doesn't block: call it until then while the node
        spins, since the robot's answers arrive through the executor.
        """
        if not self._shutdown_event.is_set():
            pending = self._plans.shutdown("Dispatcher shutting down")
            if pending is not None:
                pending.finish(False, "Dispatcher shutting down")
        return not self._worker.is_alive() and not self._open_goals

    def destroy_node(self):
        """Stop the plan worker before tearing down the node."""
        self.stop_plans()
        self._worker.join(timeout=CANCEL_TIMEOUT_SEC + 1.0)
        self._execute_server.destroy()
        super().destroy_node()

    @property
    def _active_job(self) -> PlanJob | None:
        """The running plan, if any."""
        return self._plans.active

    @property
    def _plan_timer(self) -> threading.Timer | None:
        """The running plan's max_plan_duration_sec timer, if one is set."""
        return self._plans.timer

    # ------------------------------------------------------------------
    # Capability cache
    # ------------------------------------------------------------------

    def _handle_capabilities(self, msg: String):
        try:
            caps = json.loads(msg.data)
            self._capability_map = {c["name"]: c for c in caps}
        except Exception as e:
            self.get_logger().error(f"Failed to parse capabilities: {e}")

    # ------------------------------------------------------------------
    # Plan intake (ROS callbacks — must never block)
    # ------------------------------------------------------------------

    def _make_job(self, plan_json: str, goal_handle=None) -> tuple:
        """Parse a plan into a job. Returns (job, None) or (None, error)."""
        plan_data, error = parse_plan(plan_json)
        if plan_data is None:
            return None, error
        return _PlanJob(plan=plan_data, goal_handle=goal_handle), None

    def _submit(self, job: PlanJob) -> None:
        """Queue a plan to run next, preempting the running plan."""
        if self._shutdown_event.is_set():
            job.finish(False, "Dispatcher shutting down")
            return
        replaced, preempted = self._plans.submit(job)
        if preempted:
            self.get_logger().info("New plan received. Cancelling current running plan...")
        if replaced is not None:
            replaced.finish(False, f"Preempted by plan {job.plan_id} before it started")

    def _handle_plan(self, msg: String):
        job, error = self._make_job(msg.data)
        if job is None:
            self.get_logger().error(error)
            return
        self._submit(job)

    def _handle_cancel(self, request, response):
        """Service callback to cancel the running plan and any queued plan."""
        self.get_logger().warning("Cancellation requested via lingua/cancel service.")
        pending = self._plans.cancel_all("Cancelled via lingua/cancel")
        if pending is not None:
            pending.finish(False, "Cancelled via lingua/cancel before it started")
        return response

    async def _handle_execute_goal(self, goal_handle):
        """lingua/execute: run the goal's plan, keeping track that it is open."""
        self._open_goals.add(id(goal_handle))
        try:
            return await self._run_execute_goal(goal_handle)
        finally:
            self._open_goals.discard(id(goal_handle))

    async def _run_execute_goal(self, goal_handle):
        """
        lingua/execute: run the goal's plan and return its outcome.

        Awaits the plan rather than blocking, so waiting goals never hold the
        executor threads that step actions and services need.
        """
        result = ExecutePlan.Result()
        result.failed_step_index = -1
        job, error = self._make_job(goal_handle.request.plan_json, goal_handle)
        if job is None:
            self.get_logger().error(f"lingua/execute: {error}")
            result.success = False
            result.message = error
            goal_handle.abort()
            return result

        result.plan_id = job.plan_id
        job.finished = Future(executor=self.executor)
        self._submit(job)
        await job.finished

        result.success = job.success
        result.message = job.message
        result.failed_step_index = job.failed_step_index
        result.error_code = job.error_code
        if job.success:
            goal_handle.succeed()
        elif goal_handle.is_cancel_requested:
            goal_handle.canceled()
        else:
            goal_handle.abort()
        return result

    def _handle_execute_cancel(self, goal_handle):
        """lingua/execute cancel request: stop that goal's plan, queued or running."""
        pending = self._plans.cancel_goal(goal_handle, "Goal cancelled")
        if pending is not None:
            pending.finish(False, "Goal cancelled before it started")
        return CancelResponse.ACCEPT

    # ------------------------------------------------------------------
    # Registry copy and plan checks (worker thread)
    # ------------------------------------------------------------------

    def _load_routes(self, steps: list) -> None:
        """Remember the routing that plan steps carry (from the GroundingNode)."""
        routes, invalid = plan_routes(steps)
        for name in invalid:
            self.get_logger().warning(
                f"Ignoring invalid routing in plan step '{name}'; using the capability cache."
            )
        self._plan_routes.update(routes)

    @staticmethod
    def _step_effects(step: dict) -> tuple | None:
        """
        A plan step's own (postconditions, delete_conditions), filled in by
        the GroundingNode; None if the step doesn't carry valid ones.
        """
        return step_effects(step)

    def _effects_from_cache(self, capability_name: str, parameters: dict) -> tuple:
        """
        A step's effects from the broadcast capability, for steps that don't
        carry them (the safe fallback, replanned steps, hand-written plans).
        Templates are filled in with the parameters and their defaults.
        """
        data = self._capability_map.get(capability_name)
        if not data:
            return [], []
        effects, error = effects_from_capability(data, parameters)
        if error is not None:
            self.get_logger().warning(
                f"Cached capability '{capability_name}' is unreadable: {error}"
            )
        return effects

    def _wait_for_capability(self, name: str) -> dict | None:
        """The registry copy's entry for name, waiting briefly for the broadcast."""
        deadline = time.monotonic() + CAPABILITY_WAIT_SEC
        while True:
            data = self._capability_map.get(name)
            if data is not None or time.monotonic() >= deadline:
                return data
            if self._cancel_event.is_set() or self._shutdown_event.is_set():
                return None
            time.sleep(0.05)

    def _check_plan_steps(self, steps: list) -> tuple:
        """
        Check steps against the registry before any of them runs; see
        plan_check.check_plan_steps. Waits briefly for capabilities missing
        from the broadcast. Returns (checked_steps, None) or
        (None, (message, error_code, index)).
        """
        return check_plan_steps(
            steps,
            self._wait_for_capability,
            self._validator,
            self._max_plan_steps,
            self._verify_plans,
        )

    def _lookup_capability(self, capability_name: str) -> dict | None:
        """The running plan's routing for a capability, else the broadcast registry."""
        return self._plan_routes.get(capability_name) or self._capability_map.get(capability_name)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _update_state(self, set_tokens: list, clear_tokens: list) -> None:
        """
        Record state token updates for the running plan and push them to the
        GroundingNode. A token in both lists is cleared, as on the GroundingNode,
        and a clear like "at(*)" removes every match before tokens are set.
        A pattern is kept in _plan_cleared as it is: the registry applies it
        the same way when recovery sends the diff.
        """
        tokens.apply_changes(self._plan_state, set_tokens, clear_tokens)
        self._plan_cleared.update(clear_tokens)
        self._plan_cleared.difference_update(set(set_tokens) - set(clear_tokens))

        if not self._state_client.wait_for_service(timeout_sec=2.0):
            self.get_logger().warning("lingua/update_state not available — state update skipped.")
            return
        req = UpdateState.Request()
        req.state_json = json.dumps({"set": set_tokens, "clear": clear_tokens})
        future = self._state_client.call_async(req)
        if self._wait_for_future(future, 3.0) != DONE:
            self._state_client.remove_pending_request(future)
            self.get_logger().warning("State update timed out.")

    def _publish_status(
        self,
        status: str,
        step: str = "",
        instruction: str = "",
        step_index: int = -1,
        message: str = "",
    ) -> None:
        """Publish status for the running plan, and feedback if it came from lingua/execute."""
        job = self._active_job
        plan_id = job.plan_id if job is not None else ""

        msg = ExecutionStatus()
        msg.status = status
        msg.current_step = step
        msg.instruction = instruction
        msg.plan_id = plan_id
        msg.step_index = step_index
        msg.message = message
        self._status_pub.publish(msg)

        if job is not None and job.goal_handle is not None:
            feedback = ExecutePlan.Feedback()
            feedback.plan_id = plan_id
            feedback.status = status
            feedback.step_index = step_index
            feedback.step = step
            feedback.message = message
            with contextlib.suppress(Exception):
                job.goal_handle.publish_feedback(feedback)


def main(args=None):
    run_node(
        DispatcherNode,
        lambda: MultiThreadedExecutor(),
        args=args,
        # Before the context closes: cancel the running step and wait for the robot to stop
        stop_node=DispatcherNode.stop_plans,
    )


if __name__ == "__main__":
    main()
