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
"""

import contextlib
import importlib
import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import rclpy
from action_msgs.msg import GoalStatus
from rclpy.action import ActionClient, ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.task import Future
from std_msgs.msg import String
from std_srvs.srv import Empty

from ros2_lingua.dispatch_config import DispatchConfig
from ros2_lingua.remote_grounding import RemoteGrounding
from ros2_lingua_core import (
    Capability,
    CapabilityRegistry,
    ErrorCode,
    ParameterValidationError,
    ParameterValidator,
    RecoveryConfig,
    RecoveryPlanner,
    tokens,
)
from ros2_lingua_interfaces.action import ExecutePlan, LinguaAction
from ros2_lingua_interfaces.msg import ExecutionStatus
from ros2_lingua_interfaces.srv import LinguaService, Replan, UpdateState

# How long to wait for a cancel request to be acknowledged by an action server
CANCEL_TIMEOUT_SEC = 5.0

# How long to wait for a server to appear before treating it as unavailable
SERVER_WAIT_SEC = 5.0

# How long a plan waits for a capability missing from the broadcast registry copy
CAPABILITY_WAIT_SEC = 2.0

# Outcomes of _wait_for_future
DONE = "done"
TIMED_OUT = "timed_out"
CANCELLED = "cancelled"

# Matches the GroundingNode's publisher: the latest capability list, kept for
# subscribers that start later. A publisher must be transient-local to match.
CAPABILITIES_QOS = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)


@dataclass
class _PlanJob:
    """A plan waiting for, or in, execution, and its outcome once finished."""

    plan: dict
    goal_handle: Any = None  # set when the plan came from lingua/execute
    finished: Future | None = None  # completed by finish(), for lingua/execute to await
    done: threading.Event = field(default_factory=threading.Event)
    success: bool = False
    message: str = ""
    failed_step_index: int = -1
    error_code: str = ""  # set when the plan is rejected before it runs

    @property
    def plan_id(self) -> str:
        return self.plan["plan_id"]

    def finish(self, success: bool, message: str, failed_step_index: int = -1) -> None:
        self.success = success
        self.message = message
        self.failed_step_index = failed_step_index
        self.done.set()
        if self.finished is not None:
            self.finished.set_result(True)


class DispatcherNode(Node):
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
        # _pending_job holds the newest plan not yet started (latest wins).
        # _active_job is the running one. _cancel_event is set to stop it,
        # with _cancel_reason saying why.
        self._plan_lock = threading.Lock()
        self._pending_job: _PlanJob | None = None
        self._active_job: _PlanJob | None = None
        self._plan_active = False
        self._cancel_reason = ""
        # True when the cancel was max_plan_duration_sec running out
        self._plan_timed_out = False
        # Fires when the running plan's time budget runs out (worker thread only)
        self._plan_timer: threading.Timer | None = None
        self._plan_ready = threading.Event()
        self._cancel_event = threading.Event()
        self._shutdown_event = threading.Event()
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
            self.get_logger().warn(
                "verify_plans is OFF: plans run without being checked against the "
                "registry. Any process on the graph can send the robot any step."
            )
        if self._allow_demo_mode:
            self.get_logger().warn(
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
        try:
            module = importlib.import_module(module_path)
        except Exception as e:
            raise RuntimeError(f"dispatch_config_module: cannot import '{module_path}': {e}") from e

        make_config = getattr(module, "make_dispatch_config", None)
        make_planner = getattr(module, "make_recovery_planner", None)
        if not callable(make_config) and not callable(make_planner):
            raise RuntimeError(
                f"dispatch_config_module '{module_path}' defines neither "
                "make_dispatch_config(node) nor make_recovery_planner(node, grounding)."
            )

        if callable(make_config) and not explicit_config:
            config = make_config(self)
            if not isinstance(config, DispatchConfig):
                raise RuntimeError(
                    f"{module_path}.make_dispatch_config() returned "
                    f"{type(config).__name__}, not a DispatchConfig."
                )
            self.set_dispatch_config(config)

        if callable(make_planner) and not explicit_planner:
            planner = make_planner(self, self.remote_grounding)
            if not isinstance(planner, RecoveryPlanner):
                raise RuntimeError(
                    f"{module_path}.make_recovery_planner() returned "
                    f"{type(planner).__name__}, not a RecoveryPlanner."
                )
            self.set_recovery_planner(planner)

    def _planner_from_parameters(self) -> RecoveryPlanner:
        def param(name):
            return self.get_parameter(f"recovery.{name}").value

        max_retries = param("max_retries")
        max_replans = param("max_replans")
        if max_retries < 0 or max_replans < 0:
            raise ValueError("recovery.max_retries and recovery.max_replans must be >= 0")
        try:
            fallback_params = json.loads(param("safe_fallback_params"))
        except json.JSONDecodeError as e:
            raise ValueError(f"recovery.safe_fallback_params is not valid JSON: {e}") from e
        if not isinstance(fallback_params, dict):
            raise ValueError("recovery.safe_fallback_params must be a JSON object")

        config = RecoveryConfig(
            max_retries=max_retries,
            enable_replan=param("enable_replan"),
            safe_fallback=param("safe_fallback").strip() or None,
            safe_fallback_params=fallback_params,
            max_replans=max_replans,
        )
        return RecoveryPlanner(
            config,
            grounding_engine=self.remote_grounding,
            registry=self.remote_grounding,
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

    def destroy_node(self):
        """Stop the plan worker before tearing down the node."""
        self._shutdown_event.set()
        with self._plan_lock:
            pending, self._pending_job = self._pending_job, None
            self._request_cancel("Dispatcher shutting down")
        if pending is not None:
            pending.finish(False, "Dispatcher shutting down")
        self._plan_ready.set()
        self._worker.join(timeout=CANCEL_TIMEOUT_SEC + 1.0)
        self._execute_server.destroy()
        super().destroy_node()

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
        try:
            plan_data = json.loads(plan_json)
        except json.JSONDecodeError as e:
            return None, f"Invalid plan JSON: {e}"
        if not isinstance(plan_data, dict) or not isinstance(plan_data.get("steps", []), list):
            return None, "Invalid plan: expected an object with a 'steps' list"
        plan_id = plan_data.get("plan_id")
        if not isinstance(plan_id, str) or not plan_id:
            plan_data["plan_id"] = uuid.uuid4().hex
        return _PlanJob(plan=plan_data, goal_handle=goal_handle), None

    def _submit(self, job: _PlanJob) -> None:
        """Queue a plan to run next, preempting the running plan."""
        with self._plan_lock:
            replaced, self._pending_job = self._pending_job, job
            if self._plan_active:
                self.get_logger().info("New plan received. Cancelling current running plan...")
                self._request_cancel(f"Preempted by plan {job.plan_id}")
        self._plan_ready.set()
        if replaced is not None:
            replaced.finish(False, f"Preempted by plan {job.plan_id} before it started")

    def _request_cancel(self, reason: str, timed_out: bool = False) -> None:
        """Stop the running plan; the latest reason wins. Call with _plan_lock held."""
        self._cancel_reason = reason
        self._plan_timed_out = timed_out
        self._cancel_event.set()

    def _handle_plan(self, msg: String):
        job, error = self._make_job(msg.data)
        if job is None:
            self.get_logger().error(error)
            return
        self._submit(job)

    def _handle_cancel(self, request, response):
        """Service callback to cancel the running plan and any queued plan."""
        self.get_logger().warn("Cancellation requested via lingua/cancel service.")
        with self._plan_lock:
            pending, self._pending_job = self._pending_job, None
            if self._plan_active:
                self._request_cancel("Cancelled via lingua/cancel")
        if pending is not None:
            pending.finish(False, "Cancelled via lingua/cancel before it started")
        return response

    async def _handle_execute_goal(self, goal_handle):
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
        with self._plan_lock:
            pending = None
            if self._pending_job is not None and self._pending_job.goal_handle is goal_handle:
                pending, self._pending_job = self._pending_job, None
            elif self._active_job is not None and self._active_job.goal_handle is goal_handle:
                self._request_cancel("Goal cancelled")
        if pending is not None:
            pending.finish(False, "Goal cancelled before it started")
        return CancelResponse.ACCEPT

    # ------------------------------------------------------------------
    # Plan execution (worker thread)
    # ------------------------------------------------------------------

    def _worker_loop(self):
        while not self._shutdown_event.is_set():
            if not self._plan_ready.wait(timeout=0.2):
                continue
            with self._plan_lock:
                job = self._pending_job
                self._pending_job = None
                self._plan_ready.clear()
                if job is None:
                    continue
                if self._shutdown_event.is_set():
                    job.finish(False, "Dispatcher shutting down")
                    continue
                self._cancel_event.clear()
                self._cancel_reason = ""
                self._plan_timed_out = False
                self._plan_active = True
                self._active_job = job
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
                if self._plan_timer is not None:
                    self._plan_timer.cancel()
                    self._plan_timer = None
                with self._plan_lock:
                    self._plan_active = False
                    self._active_job = None
                job.finish(*outcome)

    def _start_plan_clock(self) -> None:
        """Start the running plan's max_plan_duration_sec budget."""
        if self._max_plan_duration <= 0:
            return
        timer = threading.Timer(
            self._max_plan_duration, self._plan_duration_exceeded, args=(self._active_job,)
        )
        timer.daemon = True
        self._plan_timer = timer
        timer.start()

    def _plan_duration_exceeded(self, job) -> None:
        """Timer callback: cancel the plan the budget was started for, if it still runs."""
        with self._plan_lock:
            if job is None or self._active_job is not job or self._cancel_event.is_set():
                return
            self._request_cancel(
                f"Plan exceeded max_plan_duration_sec ({self._max_plan_duration:g} s)",
                timed_out=True,
            )
        self.get_logger().error(
            f"Plan {job.plan_id} exceeded max_plan_duration_sec "
            f"({self._max_plan_duration:g} s). Cancelling it."
        )

    def _cancelled(self, i: int, total: int, cap_name: str, instruction: str, during: bool):
        """Report a cancelled plan; returns the plan outcome."""
        with self._plan_lock:
            reason = self._cancel_reason or "Cancelled"
            timed_out = self._plan_timed_out
        if timed_out:
            return self._plan_timed_out_outcome(i, cap_name if during else "", reason, instruction)
        where = "during" if during else "before"
        self.get_logger().warn(f"Plan cancelled {where} step {i + 1}/{total}: {reason}")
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

        if self._recovery_planner is not None and self._recovery_planner.config.safe_fallback:
            with self._plan_lock:
                # Only if nothing else (a newer plan, a cancel) has stopped it since
                run_fallback = self._plan_timed_out
                if run_fallback:
                    self._cancel_event.clear()
            if run_fallback:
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
        self.get_logger().warn(f"Recovery: executing fallback '{fallback_name}'")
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

    def _load_routes(self, steps: list) -> None:
        """Remember the routing that plan steps carry (from the GroundingNode)."""
        for step in steps:
            if not isinstance(step, dict) or not ("ros_action" in step or "ros_service" in step):
                continue
            name = step.get("capability_name")
            route = {
                "ros_action": step.get("ros_action"),
                "ros_service": step.get("ros_service"),
            }
            valid = isinstance(name, str) and all(
                v is None or isinstance(v, str) for v in (route["ros_action"], route["ros_service"])
            )
            if not valid:
                self.get_logger().warn(
                    f"Ignoring invalid routing in plan step '{name}'; using the capability cache."
                )
                continue
            self._plan_routes[name] = route

    @staticmethod
    def _step_effects(step: dict) -> tuple | None:
        """
        A plan step's own (postconditions, delete_conditions), filled in by
        the GroundingNode; None if the step doesn't carry valid ones.
        """
        post = step.get("postconditions")
        deletes = step.get("delete_conditions", [])
        if not isinstance(post, list) or not isinstance(deletes, list):
            return None
        if not all(isinstance(t, str) for t in post + deletes):
            return None
        return list(post), list(deletes)

    def _effects_from_cache(self, capability_name: str, parameters: dict) -> tuple:
        """
        A step's effects from the broadcast capability, for steps that don't
        carry them (the safe fallback, replanned steps, hand-written plans).
        Templates are filled in with the parameters and their defaults.
        """
        data = self._capability_map.get(capability_name)
        if not data:
            return [], []
        try:
            capability = Capability.from_dict(data)
        except (KeyError, TypeError, ValueError) as e:
            self.get_logger().warn(f"Cached capability '{capability_name}' is unreadable: {e}")
            return [], []
        return CapabilityRegistry.effects(capability, parameters)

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
        Check steps against the registry before any of them runs (issue #6).

        Each step must name a registered capability, any routing it carries
        must match the registered ros_action/ros_service, and its parameters
        must pass ParameterValidator (types, required, minimum/maximum/enum).

        A plan longer than max_plan_steps is rejected first, even with
        verify_plans off.

        Returns (checked_steps, None) with parameters normalised (defaults
        filled in, types coerced), or (None, (message, error_code, index)).
        """
        if 0 < self._max_plan_steps < len(steps):
            return None, (
                f"Plan rejected: it has {len(steps)} steps, more than max_plan_steps "
                f"({self._max_plan_steps})",
                ErrorCode.PLAN_TOO_LONG,
                -1,
            )
        if not self._verify_plans:
            return steps, None
        checked = []
        for index, step in enumerate(steps):

            def reject(message, code, index=index):
                return None, (f"Plan rejected at step {index + 1}: {message}", code, index)

            if not isinstance(step, dict):
                return reject("not an object", ErrorCode.INVALID_PLAN)
            name = step.get("capability_name")
            params = step.get("parameters", {})
            if not isinstance(name, str) or not name:
                return reject("no capability_name", ErrorCode.INVALID_PLAN)
            if not isinstance(params, dict):
                return reject(f"'{name}' parameters must be an object", ErrorCode.INVALID_PLAN)

            data = self._wait_for_capability(name)
            if data is None:
                return reject(
                    f"'{name}' is not a registered capability", ErrorCode.UNKNOWN_CAPABILITY
                )
            try:
                capability = Capability.from_dict(data)
            except (KeyError, TypeError, ValueError) as e:
                return reject(f"registered '{name}' is unreadable: {e}", ErrorCode.INTERNAL_ERROR)

            for field_name in ("ros_action", "ros_service"):
                if field_name in step and step[field_name] != getattr(capability, field_name):
                    return reject(
                        f"'{name}' is routed to {field_name} {step[field_name]!r}, but it is "
                        f"registered with {getattr(capability, field_name)!r}",
                        ErrorCode.INVALID_PLAN,
                    )

            try:
                normalised = self._validator.validate(capability, params)
            except ParameterValidationError as e:
                return reject(str(e), ErrorCode.INVALID_PARAMETERS)
            checked.append(dict(step, parameters=normalised))
        return checked, None

    def _reject_plan(self, problem: tuple, instruction: str, status: str = "FAILED") -> tuple:
        """Report a plan (or part of one) the registry check rejected; nothing ran."""
        message, code, index = problem
        self.get_logger().error(message)
        if self._active_job is not None:
            self._active_job.error_code = code
        self._publish_status(status, instruction=instruction, step_index=index, message=message)
        return False, message, index

    def _lookup_capability(self, capability_name: str) -> dict | None:
        """The running plan's routing for a capability, else the broadcast registry."""
        return self._plan_routes.get(capability_name) or self._capability_map.get(capability_name)

    def _execute_plan(self, plan_data: dict) -> tuple:
        """Run a plan. Returns (success, message, failed_step_index)."""
        steps = plan_data.get("steps", [])
        instruction = str(plan_data.get("original_instruction", ""))
        # Replans use the same tag filter as the original grounding call
        tag_filter = plan_data.get("tag_filter")
        if tag_filter is not None and (
            not isinstance(tag_filter, list) or not all(isinstance(t, str) for t in tag_filter)
        ):
            self.get_logger().warn("Plan has an invalid 'tag_filter'; replanning without one.")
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
            self.get_logger().warn("Plan has an invalid 'state' snapshot; ignoring it.")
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

    def _dispatch_step(self, capability_name: str, parameters: dict) -> tuple:
        """Run one step on the robot. Returns (success, state_set, state_clear)."""
        cap = self._lookup_capability(capability_name)

        # ── Level 2: DispatchConfig ──────────────────────────────────
        if self._dispatch_config and self._dispatch_config.has(capability_name):
            return self._dispatch_via_config(capability_name, parameters)

        # ── Level 1 / Level 3: Route via capability interface type ───
        if cap is None:
            self.get_logger().error(
                f"Capability '{capability_name}' is neither routed by the plan nor in "
                "the cache. Is the GroundingNode broadcasting capabilities?"
            )
            return False, [], []

        ros_action = cap.get("ros_action")
        ros_service = cap.get("ros_service")

        if ros_action:
            return self._call_action(ros_action, capability_name, parameters), [], []

        elif ros_service:
            return self._call_service(ros_service, capability_name, parameters), [], []

        self.get_logger().error(f"Capability '{capability_name}' has no ros_action or ros_service.")
        return False, [], []

    # ------------------------------------------------------------------
    # Waiting helpers (worker thread only)
    # ------------------------------------------------------------------

    def _wait_for_future(self, future, timeout_sec, cancellable: bool = False) -> str:
        """
        Block the worker until the future completes, the timeout expires,
        or (if cancellable) the plan is cancelled. The executor completes
        the future on another thread, so this never spins the node.

        Returns DONE, TIMED_OUT or CANCELLED.
        """
        done = threading.Event()
        future.add_done_callback(lambda _: done.set())
        deadline = time.monotonic() + timeout_sec
        while not done.is_set():
            if cancellable and self._cancel_event.is_set():
                return CANCELLED
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return TIMED_OUT
            done.wait(timeout=min(0.1, remaining))
        return DONE

    def _run_goal(self, client, goal, timeout_sec: float, action_name: str):
        """
        Send a goal and wait for its result.

        On timeout or plan cancellation the goal is cancelled on the server
        before returning, so the robot never keeps executing a step the
        dispatcher has given up on.

        Returns the GetResult response (with .status and .result), or None
        if the goal was rejected, timed out or was cancelled.
        """
        send_future = client.send_goal_async(goal)
        outcome = self._wait_for_future(send_future, timeout_sec, cancellable=True)
        if outcome != DONE:
            if outcome == TIMED_OUT:
                self.get_logger().error(
                    f"Action '{action_name}' did not respond to the goal request "
                    f"within {timeout_sec}s."
                )
            # If the server accepts it later, cancel it straight away
            send_future.add_done_callback(self._cancel_late_goal)
            return None

        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error(f"Goal rejected by '{action_name}'")
            return None

        result_future = goal_handle.get_result_async()
        outcome = self._wait_for_future(result_future, timeout_sec, cancellable=True)
        if outcome == DONE:
            return result_future.result()

        if outcome == TIMED_OUT:
            self.get_logger().error(
                f"Action '{action_name}' timed out after {timeout_sec}s. Cancelling goal."
            )
        else:
            self.get_logger().warn(f"Plan cancelled. Cancelling goal on '{action_name}'.")
        self._cancel_goal(goal_handle, result_future, action_name)
        return None

    def _cancel_goal(self, goal_handle, result_future, action_name: str) -> None:
        """
        Cancel a goal and wait until it has actually stopped, so the next
        step or plan never overlaps with it on the robot.
        """
        deadline = time.monotonic() + CANCEL_TIMEOUT_SEC
        cancel_future = goal_handle.cancel_goal_async()
        acknowledged = self._wait_for_future(cancel_future, CANCEL_TIMEOUT_SEC) == DONE
        remaining = max(0.0, deadline - time.monotonic())
        if not acknowledged or self._wait_for_future(result_future, remaining) != DONE:
            self.get_logger().error(
                f"Goal on '{action_name}' did not stop within {CANCEL_TIMEOUT_SEC}s "
                f"of the cancel request. It may still be running."
            )

    def _cancel_late_goal(self, send_future) -> None:
        goal_handle = send_future.result()
        if goal_handle is not None and goal_handle.accepted:
            goal_handle.cancel_goal_async()

    def _call_service_once(self, client, request, timeout_sec: float, service_name: str):
        """
        Call a service and wait for the response. Services cannot be
        cancelled, so on timeout or plan cancellation the request is
        abandoned. Returns the response, or None.
        """
        future = client.call_async(request)
        outcome = self._wait_for_future(future, timeout_sec, cancellable=True)
        if outcome == DONE:
            return future.result()
        client.remove_pending_request(future)
        if outcome == TIMED_OUT:
            self.get_logger().error(f"Service '{service_name}' timed out after {timeout_sec}s.")
        return None

    # ------------------------------------------------------------------
    # Level 1 — LinguaAction protocol
    # ------------------------------------------------------------------

    def _call_action(self, action_name: str, cap_name: str, params: dict) -> bool:
        """
        Call a ROS 2 action.

        Sends a LinguaAction goal. If no LinguaAction server answers,
        falls back to _call_action_typed() (Level 3), which fails the
        step unless a subclass overrides it or demo mode is enabled.
        """
        return self._call_lingua_action(action_name, cap_name, params)

    def _call_lingua_action(self, action_name: str, cap_name: str, params: dict) -> bool:
        """Send a LinguaAction goal to the action server."""
        if action_name not in self._action_clients:
            self._action_clients[action_name] = ActionClient(
                self,
                LinguaAction,
                action_name,
                callback_group=self._callback_group,
            )

        client = self._action_clients[action_name]

        if not client.wait_for_server(timeout_sec=SERVER_WAIT_SEC):
            return self._call_action_typed(action_name, cap_name, params)

        goal = LinguaAction.Goal()
        goal.capability_name = cap_name
        goal.parameters_json = json.dumps(params)

        self.get_logger().info(f"  → LinguaAction '{action_name}' | {cap_name} | {params}")

        response = self._run_goal(client, goal, self._step_timeout, action_name)
        if response is None:
            return False

        result = response.result
        if not result.success:
            self.get_logger().error(f"Action '{action_name}' failed: {result.message}")

        # Apply state updates from result
        if result.state_set or result.state_clear:
            self._update_state(list(result.state_set), list(result.state_clear))

        return result.success

    def _call_service(self, service_name: str, cap_name: str, params: dict) -> bool:
        """
        Call a ROS 2 service.

        Sends a LinguaService request. If no LinguaService server answers,
        falls back to _call_service_typed() (Level 3).
        """
        return self._call_lingua_service(service_name, cap_name, params)

    def _call_lingua_service(self, service_name: str, cap_name: str, params: dict) -> bool:
        """Send a LinguaService request."""
        if service_name not in self._service_clients:
            self._service_clients[service_name] = self.create_client(
                LinguaService,
                service_name,
                callback_group=self._callback_group,
            )

        client = self._service_clients[service_name]

        if not client.wait_for_service(timeout_sec=SERVER_WAIT_SEC):
            return self._call_service_typed(service_name, cap_name, params)

        request = LinguaService.Request()
        request.capability_name = cap_name
        request.parameters_json = json.dumps(params)

        self.get_logger().info(f"  → LinguaService '{service_name}' | {cap_name} | {params}")

        result = self._call_service_once(client, request, self._step_timeout, service_name)
        if result is None:
            return False

        if result.state_set or result.state_clear:
            self._update_state(list(result.state_set), list(result.state_clear))

        return result.success

    # ------------------------------------------------------------------
    # Level 2 — DispatchConfig
    # ------------------------------------------------------------------

    def _dispatch_via_config(self, capability_name: str, parameters: dict) -> tuple:
        """Dispatch using a registered DispatchConfig mapping."""
        config = self._dispatch_config

        action_mapping = config.get_action(capability_name)
        if action_mapping:
            return self._call_typed_action(action_mapping, parameters)

        service_mapping = config.get_service(capability_name)
        if service_mapping:
            return self._call_typed_service(service_mapping, parameters)

        return False, [], []

    def _call_typed_action(self, mapping, parameters: dict) -> tuple:
        """Call a typed action via a DispatchConfig ActionMapping."""
        key = f"{mapping.action_name}::{mapping.action_type.__name__}"
        if key not in self._action_clients:
            self._action_clients[key] = ActionClient(
                self,
                mapping.action_type,
                mapping.action_name,
                callback_group=self._callback_group,
            )

        client = self._action_clients[key]
        if not client.wait_for_server(timeout_sec=SERVER_WAIT_SEC):
            self.get_logger().error(f"Action server '{mapping.action_name}' not available.")
            return False, [], []

        try:
            goal = mapping.goal_adapter(parameters)
        except Exception as e:
            self.get_logger().error(f"goal_adapter for '{mapping.capability_name}' raised: {e}")
            return False, [], []

        self.get_logger().info(
            f"  → Config action '{mapping.action_name}' ({mapping.capability_name})"
        )

        response = self._run_goal(client, goal, mapping.timeout_sec, mapping.action_name)
        if response is None:
            return False, [], []

        # Without a result_checker, only a SUCCEEDED goal counts as success
        if mapping.result_checker:
            success = mapping.result_checker(response.result)
        else:
            success = response.status == GoalStatus.STATUS_SUCCEEDED

        return success, [], []

    def _call_typed_service(self, mapping, parameters: dict) -> tuple:
        """Call a typed service via a DispatchConfig ServiceMapping."""
        key = f"{mapping.service_name}::{mapping.service_type.__name__}"
        if key not in self._service_clients:
            self._service_clients[key] = self.create_client(
                mapping.service_type,
                mapping.service_name,
                callback_group=self._callback_group,
            )

        client = self._service_clients[key]
        if not client.wait_for_service(timeout_sec=SERVER_WAIT_SEC):
            self.get_logger().error(f"Service '{mapping.service_name}' not available.")
            return False, [], []

        try:
            request = mapping.request_adapter(parameters)
        except Exception as e:
            self.get_logger().error(f"request_adapter for '{mapping.capability_name}' raised: {e}")
            return False, [], []

        result = self._call_service_once(client, request, mapping.timeout_sec, mapping.service_name)
        if result is None:
            return False, [], []

        success = True
        if mapping.result_checker:
            success = mapping.result_checker(result)

        return success, [], []

    # ------------------------------------------------------------------
    # Level 3 — Override these in subclasses
    # ------------------------------------------------------------------

    def _call_action_typed(self, action_name: str, cap_name: str, params: dict) -> bool:
        """
        Override this in a subclass to call typed actions on existing robots.
        Called when no LinguaAction server answers on action_name.

        The default fails the step, or simulates it if allow_demo_mode is set.
        """
        if self._allow_demo_mode:
            return self._call_action_demo(action_name, cap_name, params)
        self.get_logger().error(
            f"Action server '{action_name}' for '{cap_name}' is not available "
            f"(waited {SERVER_WAIT_SEC}s). Step failed."
        )
        return False

    def _call_service_typed(self, service_name: str, cap_name: str, params: dict) -> bool:
        """
        Override this in a subclass to call typed services.
        Called when no LinguaService server answers on service_name.

        The default fails the step, or simulates it if allow_demo_mode is set.
        """
        if self._allow_demo_mode:
            return self._call_service_demo(service_name, cap_name, params)
        self.get_logger().error(
            f"Service '{service_name}' for '{cap_name}' is not available "
            f"(waited {SERVER_WAIT_SEC}s). Step failed."
        )
        return False

    # ------------------------------------------------------------------
    # Demo mode (only when allow_demo_mode is set)
    # ------------------------------------------------------------------

    def _call_action_demo(self, action_name: str, cap_name: str, params: dict) -> bool:
        self.get_logger().warn(
            f"  → [DEMO] action '{action_name}' unavailable; simulating "
            f"{cap_name} {params} as successful."
        )
        return True

    def _call_service_demo(self, service_name: str, cap_name: str, params: dict) -> bool:
        self.get_logger().warn(
            f"  → [DEMO] service '{service_name}' unavailable; simulating "
            f"{cap_name} {params} as successful."
        )
        return True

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
            self.get_logger().warn("lingua/update_state not available — state update skipped.")
            return
        req = UpdateState.Request()
        req.state_json = json.dumps({"set": set_tokens, "clear": clear_tokens})
        future = self._state_client.call_async(req)
        if self._wait_for_future(future, 3.0) != DONE:
            self._state_client.remove_pending_request(future)
            self.get_logger().warn("State update timed out.")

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
    rclpy.init(args=args)
    node = DispatcherNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        with contextlib.suppress(Exception):
            rclpy.shutdown()


if __name__ == "__main__":
    main()
