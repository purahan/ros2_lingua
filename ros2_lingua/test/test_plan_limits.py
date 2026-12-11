"""
test/test_plan_limits.py
-------------------------
max_plan_steps and max_plan_duration_sec (issue #104).

Runs in this process, each stack in its own namespace:
  - limits_test:   a DispatcherNode with max_plan_steps=3,
                   max_plan_duration_sec=2 and a safe fallback, a
                   LinguaActionServer test robot and a harness.
  - nolimits_test: the same with both limits set to 0.
A GroundingNode with the mock backend checks the grounding side.

Run with:
    colcon test --packages-select ros2_lingua
    colcon test-result --verbose
"""

import json
import threading
import time
import unittest
import uuid

import rclpy
from action_msgs.msg import GoalStatus
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import String

from ros2_lingua.dispatcher_node import CAPABILITIES_QOS, DispatcherNode
from ros2_lingua.grounding_node import GroundingNode
from ros2_lingua.lingua_action_server import LinguaActionServer
from ros2_lingua_core import Capability, ErrorCode
from ros2_lingua_interfaces.action import ExecutePlan
from ros2_lingua_interfaces.msg import ExecutionStatus
from ros2_lingua_interfaces.srv import GroundInstruction, UpdateState

ROBOT_NODE_NAME = "limits_robot"
ROBOT_ACTION = f"{ROBOT_NODE_NAME}/lingua"
MAX_STEPS = 3
MAX_DURATION_SEC = 2.0
RESULT_TIMEOUT = 30.0

REGISTERED = [
    Capability(name=name, description=f"test step {name}", ros_action=ROBOT_ACTION)
    for name in ("ok_step", "slow_step", "home_step")
]


def _plan(plan_id, *names):
    return {
        "plan_id": plan_id,
        "original_instruction": f"run {' and '.join(names)}",
        "feasible": True,
        "reason": "",
        "steps": [{"capability_name": n, "parameters": {}, "rationale": ""} for n in names],
    }


class LimitsTestRobot(LinguaActionServer, Node):
    def __init__(self, namespace):
        Node.__init__(self, ROBOT_NODE_NAME, namespace=namespace)
        LinguaActionServer.__init__(self, ["ok_step", "slow_step", "home_step"])
        self.calls = []  # capability names, in the order they ran
        self.slow_step_cancelled = threading.Event()

    async def execute_capability(self, capability_name, parameters, goal_handle):
        self.calls.append(capability_name)
        if capability_name != "slow_step":
            return True, "done", [], []
        # Runs until the dispatcher cancels it
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and not goal_handle.is_cancel_requested:
            time.sleep(0.02)
        if goal_handle.is_cancel_requested:
            self.slow_step_cancelled.set()
        return False, "stopped", [], []


class Harness(Node):
    """Sends plans both ways, records statuses, stands in for lingua/update_state."""

    def __init__(self, namespace):
        super().__init__(f"limits_harness_{uuid.uuid4().hex[:8]}", namespace=namespace)
        self._lock = threading.Lock()
        self._statuses = []
        self.execute_client = ActionClient(self, ExecutePlan, "lingua/execute")
        self.plan_pub = self.create_publisher(String, "lingua/current_plan", 10)
        self.caps_pub = self.create_publisher(String, "lingua/capabilities", CAPABILITIES_QOS)
        self.create_subscription(ExecutionStatus, "lingua/execution_status", self._on_status, 10)
        self.create_service(UpdateState, "lingua/update_state", self._on_update_state)

    def _on_status(self, msg):
        with self._lock:
            self._statuses.append(msg)

    @staticmethod
    def _on_update_state(request, response):
        response.success = True
        return response

    def statuses_for(self, plan_id):
        with self._lock:
            return [s for s in self._statuses if s.plan_id == plan_id]

    def run(self, plan):
        """Send a plan on lingua/execute; returns (status, result, feedback)."""
        feedback = []
        send = self.execute_client.send_goal_async(
            ExecutePlan.Goal(plan_json=json.dumps(plan)),
            feedback_callback=lambda msg: feedback.append(msg.feedback),
        )
        handle = _wait(send, 10.0)
        assert handle.accepted
        response = _wait(handle.get_result_async(), RESULT_TIMEOUT)
        return response.status, response.result, feedback


def _wait(future, timeout):
    deadline = time.monotonic() + timeout
    while not future.done():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)
    return future.result()


class _Stack:
    """A dispatcher, a robot and a harness in one namespace."""

    def __init__(self, executor, namespace, **params):
        overrides = [Parameter(name, value=value) for name, value in params.items()]
        self.dispatcher = DispatcherNode(namespace=namespace, parameter_overrides=overrides)
        self.robot = LimitsTestRobot(namespace)
        self.harness = Harness(namespace)
        self.nodes = (self.dispatcher, self.robot, self.harness)
        for node in self.nodes:
            executor.add_node(node)
        assert self.harness.execute_client.wait_for_server(timeout_sec=10.0)
        self.harness.caps_pub.publish(String(data=json.dumps([c.to_dict() for c in REGISTERED])))
        deadline = time.monotonic() + 10.0
        while len(self.dispatcher._capability_map) < len(REGISTERED):
            assert time.monotonic() < deadline, "the dispatcher never got the capabilities"
            time.sleep(0.05)

    def destroy(self):
        for node in self.nodes:
            node.destroy_node()


class TestPlanLimits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not rclpy.ok():
            rclpy.init()
        cls.executor = MultiThreadedExecutor(num_threads=6)
        cls.spin_thread = threading.Thread(target=cls.executor.spin, daemon=True)
        cls.spin_thread.start()
        cls.limited = _Stack(
            cls.executor,
            "limits_test",
            max_plan_steps=MAX_STEPS,
            max_plan_duration_sec=MAX_DURATION_SEC,
            **{
                "recovery.enabled": True,
                "recovery.max_retries": 0,
                "recovery.enable_replan": False,
                "recovery.safe_fallback": "home_step",
            },
        )
        cls.unlimited = _Stack(
            cls.executor, "nolimits_test", max_plan_steps=0, max_plan_duration_sec=0.0
        )

    @classmethod
    def tearDownClass(cls):
        cls.executor.shutdown(timeout_sec=3.0)
        cls.spin_thread.join(timeout=3.0)
        cls.limited.destroy()
        cls.unlimited.destroy()
        rclpy.shutdown()

    def test_01_defaults(self):
        dispatcher = DispatcherNode(namespace="limits_defaults")
        try:
            self.assertEqual(dispatcher.get_parameter("max_plan_steps").value, 20)
            self.assertEqual(dispatcher.get_parameter("max_plan_duration_sec").value, 600.0)
        finally:
            dispatcher.destroy_node()

    def test_02_negative_limits_are_refused(self):
        for name, value in (("max_plan_steps", -1), ("max_plan_duration_sec", -1.0)):
            with self.assertRaisesRegex(ValueError, name):
                DispatcherNode(
                    namespace="limits_invalid", parameter_overrides=[Parameter(name, value=value)]
                )

    def test_03_plan_at_the_limit_runs(self):
        calls = len(self.limited.robot.calls)
        status, result, _ = self.limited.harness.run(_plan("at-limit", *["ok_step"] * MAX_STEPS))
        self.assertEqual(status, GoalStatus.STATUS_SUCCEEDED, result.message)
        self.assertEqual(len(self.limited.robot.calls) - calls, MAX_STEPS)

    def test_04_longer_plan_on_execute_runs_nothing(self):
        calls = len(self.limited.robot.calls)
        status, result, _ = self.limited.harness.run(
            _plan("too-long", *["ok_step"] * (MAX_STEPS + 1))
        )
        self.assertEqual(status, GoalStatus.STATUS_ABORTED)
        self.assertFalse(result.success)
        self.assertEqual(result.error_code, ErrorCode.PLAN_TOO_LONG)
        self.assertEqual(result.failed_step_index, -1)
        self.assertIn("4 steps, more than max_plan_steps (3)", result.message)
        self.assertEqual(len(self.limited.robot.calls), calls)

    def test_05_longer_plan_on_the_topic_runs_nothing(self):
        calls = len(self.limited.robot.calls)
        plan = _plan("too-long-topic", *["ok_step"] * (MAX_STEPS + 1))
        self.limited.harness.plan_pub.publish(String(data=json.dumps(plan)))
        deadline = time.monotonic() + 10.0
        while not any(
            s.status == "FAILED" for s in self.limited.harness.statuses_for("too-long-topic")
        ):
            self.assertLess(time.monotonic(), deadline, "the plan never failed")
            time.sleep(0.02)
        failed = [
            s for s in self.limited.harness.statuses_for("too-long-topic") if s.status == "FAILED"
        ]
        self.assertIn("max_plan_steps", failed[0].message)
        self.assertNotIn(
            "STEP_STARTED", [s.status for s in self.limited.harness.statuses_for("too-long-topic")]
        )
        self.assertEqual(len(self.limited.robot.calls), calls)

    def test_06_replanned_steps_are_held_to_the_limit(self):
        """Replans go through the same check as new plans."""
        steps = _plan("replan", *["ok_step"] * (MAX_STEPS + 1))["steps"]
        checked, problem = self.limited.dispatcher._check_plan_steps(steps)
        self.assertIsNone(checked)
        self.assertEqual(problem[1], ErrorCode.PLAN_TOO_LONG)

    def test_07_running_out_of_time_cancels_the_step_and_runs_the_fallback(self):
        robot = self.limited.robot
        robot.slow_step_cancelled.clear()
        calls = len(robot.calls)
        started = time.monotonic()
        status, result, feedback = self.limited.harness.run(
            _plan("too-slow", "slow_step", "ok_step")
        )
        elapsed = time.monotonic() - started

        self.assertEqual(status, GoalStatus.STATUS_ABORTED)
        self.assertFalse(result.success)
        self.assertEqual(result.error_code, ErrorCode.PLAN_TIMEOUT)
        self.assertEqual(result.failed_step_index, 0)
        self.assertIn("max_plan_duration_sec (2 s) during step 1 'slow_step'", result.message)
        self.assertIn("ran fallback 'home_step'", result.message)
        self.assertGreaterEqual(elapsed, MAX_DURATION_SEC)
        self.assertLess(elapsed, MAX_DURATION_SEC + 10.0)

        # The goal was cancelled on the robot, then only the fallback ran
        self.assertTrue(robot.slow_step_cancelled.is_set())
        self.assertEqual(robot.calls[calls:], ["slow_step", "home_step"])
        statuses = [f.status for f in feedback]
        self.assertEqual(statuses[-2:], ["FALLBACK", "FAILED"])
        self.assertNotIn("CANCELLED", statuses)

    def test_08_budget_ends_with_its_plan(self):
        """A finished plan's budget never cancels the next one."""
        status, _, _ = self.limited.harness.run(_plan("quick", "ok_step"))
        self.assertEqual(status, GoalStatus.STATUS_SUCCEEDED)
        time.sleep(MAX_DURATION_SEC + 0.5)
        status, result, _ = self.limited.harness.run(_plan("after-quick", "ok_step", "ok_step"))
        self.assertEqual(status, GoalStatus.STATUS_SUCCEEDED, result.message)

    def test_09_zero_means_no_limit(self):
        calls = len(self.unlimited.robot.calls)
        status, result, _ = self.unlimited.harness.run(_plan("long", *["ok_step"] * 25))
        self.assertEqual(status, GoalStatus.STATUS_SUCCEEDED, result.message)
        self.assertEqual(len(self.unlimited.robot.calls) - calls, 25)
        self.assertIsNone(self.unlimited.dispatcher._plan_timer)


class TestGroundingStepLimit(unittest.TestCase):
    """The grounding node returns an over-long plan as infeasible."""

    @classmethod
    def setUpClass(cls):
        if not rclpy.ok():
            rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def _ground(self, *params):
        reply = json.dumps(
            {
                "feasible": True,
                "reason": "",
                "steps": [{"capability_name": "ok_step", "parameters": {}}] * 3,
            }
        )
        node = GroundingNode(
            namespace="limits_grounding",
            parameter_overrides=[
                Parameter("llm_backend", value="mock"),
                Parameter("mock_response", value=reply),
                Parameter("auto_execute", value=False),
                *params,
            ],
        )
        try:
            node._registry.update(REGISTERED[0])
            request = GroundInstruction.Request(instruction="run ok_step three times")
            return node._handle_ground(request, GroundInstruction.Response())
        finally:
            node.destroy_node()

    def test_over_the_limit_is_infeasible(self):
        response = self._ground(Parameter("max_plan_steps", value=2))
        self.assertFalse(response.success)
        self.assertEqual(response.error_code, ErrorCode.PLAN_TOO_LONG)

    def test_within_the_limit_is_feasible(self):
        response = self._ground(Parameter("max_plan_steps", value=3))
        self.assertTrue(response.success, response.message)
        self.assertEqual(len(json.loads(response.plan_json)["steps"]), 3)
