"""
RobotCallsMixin: how DispatcherNode runs one step on the robot.

The three dispatch levels, tried in this order for each step:

  Level 2  DispatchConfig: the capability maps to an existing typed action
           or service (_dispatch_via_config).
  Level 1  LinguaAction / LinguaService on the capability's ros_action or
           ros_service (_call_action, _call_service).
  Level 3  _call_action_typed() / _call_service_typed(), called when no
           LinguaAction / LinguaService server answers. Subclasses override
           them; by default they fail the step, or simulate it in demo mode.

Every call waits on a future that the executor completes on another thread,
with a timeout, and stops when the plan is cancelled. A goal the dispatcher
gives up on is cancelled on the server before the call returns.

This is a mixin rather than a separate object so that subclasses of
DispatcherNode keep overriding the Level 3 methods and calling super()
exactly as before. It runs on the worker thread and uses these from the node:
get_logger(), create_client(), _callback_group, _cancel_event,
_shutdown_event, _action_clients, _service_clients, _step_timeout, _allow_demo_mode,
_dispatch_config, _lookup_capability() and _update_state().
"""

import json
import threading
import time

from action_msgs.msg import GoalStatus
from rclpy.action import ActionClient

from ros2_lingua_interfaces.action import LinguaAction
from ros2_lingua_interfaces.srv import LinguaService

# How long to wait for a cancel request to be acknowledged by an action server
CANCEL_TIMEOUT_SEC = 5.0

# The same while the dispatcher is shutting down. Shorter than
# node_runner.STOP_TIMEOUT_SEC, so the plan can still report how it ended.
SHUTDOWN_CANCEL_TIMEOUT_SEC = 2.0

# How long to wait for a server to appear before treating it as unavailable
SERVER_WAIT_SEC = 5.0

# Outcomes of _wait_for_future
DONE = "done"
TIMED_OUT = "timed_out"
CANCELLED = "cancelled"


class RobotCallsMixin:
    """Calls to the robot for DispatcherNode. See the module docstring."""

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
        if outcome == CANCELLED and self._shutdown_event.is_set():
            # Nobody will be here to cancel it later, so wait for the answer
            outcome = self._wait_for_future(send_future, SHUTDOWN_CANCEL_TIMEOUT_SEC / 2)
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
            self.get_logger().warning(f"Plan cancelled. Cancelling goal on '{action_name}'.")
        self._cancel_goal(goal_handle, result_future, action_name)
        return None

    def _cancel_goal(self, goal_handle, result_future, action_name: str) -> None:
        """
        Cancel a goal and wait until it has actually stopped, so the next
        step or plan never overlaps with it on the robot.
        """
        shutting_down = self._shutdown_event.is_set()
        timeout = SHUTDOWN_CANCEL_TIMEOUT_SEC if shutting_down else CANCEL_TIMEOUT_SEC
        deadline = time.monotonic() + timeout
        cancel_future = goal_handle.cancel_goal_async()
        acknowledged = self._wait_for_future(cancel_future, timeout) == DONE
        remaining = max(0.0, deadline - time.monotonic())
        if not acknowledged or self._wait_for_future(result_future, remaining) != DONE:
            self.get_logger().error(
                f"Goal on '{action_name}' did not stop within {timeout}s "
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
        if self._cancel_event.is_set():  # cancelled while waiting for the server
            return False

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
        if self._cancel_event.is_set():  # cancelled while waiting for the server
            return False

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
        if self._cancel_event.is_set():  # cancelled while waiting for the server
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
        if self._cancel_event.is_set():  # cancelled while waiting for the server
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
        self.get_logger().warning(
            f"  → [DEMO] action '{action_name}' unavailable; simulating "
            f"{cap_name} {params} as successful."
        )
        return True

    def _call_service_demo(self, service_name: str, cap_name: str, params: dict) -> bool:
        self.get_logger().warning(
            f"  → [DEMO] service '{service_name}' unavailable; simulating "
            f"{cap_name} {params} as successful."
        )
        return True
