"""
test/test_execute_plan.py
--------------------------
Plan IDs, the lingua/execute action and plan delivery (issue #37).

Runs a DispatcherNode, a LinguaActionServer test robot and a stand-in for
lingua/update_state in this process. Nothing publishes lingua/capabilities:
every step is routed by the ros_action and postconditions its plan carries.

A GroundingNode in its own namespace checks that a ground response carries
the plan_id and routing, and that a plan nobody is subscribed to is reported
as not executed instead of as a success.

Run with:
    colcon test --packages-select ros2_lingua
    colcon test-result --verbose
"""

import json
import threading
import time
import unittest

import rclpy
from action_msgs.msg import GoalStatus
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import String

from ros2_lingua.dispatcher_node import DispatcherNode
from ros2_lingua.grounding_node import GroundingNode
from ros2_lingua.lingua_action_server import LinguaActionServer
from ros2_lingua_core import Capability
from ros2_lingua_interfaces.action import ExecutePlan
from ros2_lingua_interfaces.msg import ExecutionStatus
from ros2_lingua_interfaces.srv import GroundInstruction, UpdateState

ROBOT_NODE_NAME = "execute_test_robot"
ROBOT_ACTION = f"{ROBOT_NODE_NAME}/lingua"
GROUNDING_NAMESPACE = "execute_test_grounding"
RESULT_TIMEOUT = 30.0


def _step(name):
    """A step routed the way the GroundingNode publishes it."""
    return {
        "capability_name": name,
        "parameters": {},
        "rationale": "",
        "ros_action": ROBOT_ACTION,
        "ros_service": None,
        "postconditions": [f"{name}_done"],
    }


def _plan(plan_id, *names):
    plan = {
        "original_instruction": f"run {' and '.join(names)}",
        "feasible": True,
        "reason": "",
        "tag_filter": None,
        "steps": [_step(n) for n in names],
        "state": [],
    }
    if plan_id is not None:
        plan["plan_id"] = plan_id
    return plan


class ExecuteTestRobot(LinguaActionServer, Node):
    def __init__(self):
        Node.__init__(self, ROBOT_NODE_NAME)
        LinguaActionServer.__init__(self, ["ok_step", "fail_step", "slow_step"])

    async def execute_capability(self, capability_name, parameters, goal_handle):
        if capability_name == "ok_step":
            return True, "done", [], []
        if capability_name == "fail_step":
            return False, "gripper jammed", [], []
        # slow_step: runs until the dispatcher cancels it
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and not goal_handle.is_cancel_requested:
            time.sleep(0.05)
        return False, "stopped", [], []


class Harness(Node):
    """Sends ExecutePlan goals, records statuses, stands in for lingua/update_state."""

    def __init__(self):
        super().__init__("execute_test_harness")
        self._lock = threading.Lock()
        self.statuses = []
        self.state_updates = []
        self.execute_client = ActionClient(self, ExecutePlan, "lingua/execute")
        self.create_subscription(ExecutionStatus, "lingua/execution_status", self._on_status, 10)
        self.create_service(UpdateState, "lingua/update_state", self._on_update_state)

    def _on_status(self, msg):
        with self._lock:
            self.statuses.append(msg)

    def _on_update_state(self, request, response):
        with self._lock:
            self.state_updates.append(json.loads(request.state_json))
        response.success = True
        return response

    def statuses_for(self, plan_id):
        with self._lock:
            return [s for s in self.statuses if s.plan_id == plan_id]


class Goal:
    """One ExecutePlan goal: its feedback and its result."""

    def __init__(self, harness, plan):
        self.feedback = []
        self._harness = harness
        plan_json = plan if isinstance(plan, str) else json.dumps(plan)
        self._send_future = harness.execute_client.send_goal_async(
            ExecutePlan.Goal(plan_json=plan_json),
            feedback_callback=lambda msg: self.feedback.append(msg.feedback),
        )
        self.handle = None
        self._result_future = None

    def accepted(self, timeout=10.0):
        deadline = time.monotonic() + timeout
        while not self._send_future.done():
            assert time.monotonic() < deadline, "goal was never answered"
            time.sleep(0.02)
        self.handle = self._send_future.result()
        return self.handle.accepted

    def result(self, timeout=RESULT_TIMEOUT):
        """Returns (status, result)."""
        if self.handle is None:
            assert self.accepted()
        if self._result_future is None:
            self._result_future = self.handle.get_result_async()
        deadline = time.monotonic() + timeout
        while not self._result_future.done():
            assert time.monotonic() < deadline, "goal never finished"
            time.sleep(0.02)
        response = self._result_future.result()
        return response.status, response.result

    def wait_for_status(self, status, timeout=10.0):
        if self.handle is None:
            assert self.accepted()
        deadline = time.monotonic() + timeout
        while not any(f.status == status for f in self.feedback):
            assert time.monotonic() < deadline, f"no {status} feedback"
            time.sleep(0.02)


class TestExecutePlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not rclpy.ok():
            rclpy.init()
        cls.dispatcher = DispatcherNode()
        cls.robot = ExecuteTestRobot()
        cls.harness = Harness()
        cls.executor = MultiThreadedExecutor(num_threads=4)
        for node in (cls.dispatcher, cls.robot, cls.harness):
            cls.executor.add_node(node)
        cls.spin_thread = threading.Thread(target=cls.executor.spin, daemon=True)
        cls.spin_thread.start()
        assert cls.harness.execute_client.wait_for_server(timeout_sec=10.0), (
            "lingua/execute is not available"
        )

    @classmethod
    def tearDownClass(cls):
        cls.executor.shutdown(timeout_sec=3.0)
        cls.spin_thread.join(timeout=3.0)
        for node in (cls.dispatcher, cls.robot, cls.harness):
            node.destroy_node()
        rclpy.shutdown()

    def test_01_plan_runs_from_its_own_routing(self):
        """A plan succeeds with no capability broadcast; status and feedback carry its ID."""
        self.assertEqual(self.dispatcher._capability_map, {})

        goal = Goal(self.harness, _plan("plan-ok", "ok_step", "ok_step"))
        status, result = goal.result()

        self.assertEqual(status, GoalStatus.STATUS_SUCCEEDED)
        self.assertTrue(result.success)
        self.assertEqual(result.plan_id, "plan-ok")
        self.assertEqual(result.failed_step_index, -1)

        progress = [(f.status, f.step_index) for f in goal.feedback]
        self.assertEqual(
            progress,
            [
                ("STARTED", -1),
                ("STEP_STARTED", 0),
                ("STEP_COMPLETE", 0),
                ("STEP_STARTED", 1),
                ("STEP_COMPLETE", 1),
                ("COMPLETED", -1),
            ],
        )
        self.assertTrue(all(f.plan_id == "plan-ok" for f in goal.feedback))

        # The same events reach lingua/execution_status, tagged with the plan ID
        deadline = time.monotonic() + 5.0
        while len(self.harness.statuses_for("plan-ok")) < len(progress):
            self.assertLess(time.monotonic(), deadline, "statuses missing")
            time.sleep(0.02)
        self.assertEqual(
            [(s.status, s.step_index) for s in self.harness.statuses_for("plan-ok")], progress
        )

        # Postconditions came from the plan, not from a cache
        pushed = {t for u in self.harness.state_updates for t in u["set"]}
        self.assertIn("ok_step_done", pushed)

    def test_02_failure_reports_the_step(self):
        goal = Goal(self.harness, _plan("plan-fail", "ok_step", "fail_step"))
        status, result = goal.result()

        self.assertEqual(status, GoalStatus.STATUS_ABORTED)
        self.assertFalse(result.success)
        self.assertEqual(result.plan_id, "plan-fail")
        self.assertEqual(result.failed_step_index, 1)
        self.assertIn("fail_step", result.message)

        failed = [s for s in self.harness.statuses_for("plan-fail") if s.status == "FAILED"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0].step_index, 1)
        self.assertIn("fail_step", failed[0].message)

    def test_03_cancelling_the_goal_stops_the_plan(self):
        goal = Goal(self.harness, _plan("plan-cancel", "slow_step", "ok_step"))
        goal.wait_for_status("STEP_STARTED")
        cancel = goal.handle.cancel_goal_async()

        status, result = goal.result()
        self.assertTrue(cancel.done())
        self.assertEqual(status, GoalStatus.STATUS_CANCELED)
        self.assertFalse(result.success)
        self.assertEqual(result.message, "Goal cancelled")
        # The second step never ran
        self.assertNotIn(("STEP_STARTED", 1), [(f.status, f.step_index) for f in goal.feedback])

    def test_04_newer_plan_preempts_the_running_one(self):
        first = Goal(self.harness, _plan("plan-first", "slow_step"))
        first.wait_for_status("STEP_STARTED")
        second = Goal(self.harness, _plan("plan-second", "ok_step"))

        status, result = first.result()
        self.assertEqual(status, GoalStatus.STATUS_ABORTED)
        self.assertFalse(result.success)
        self.assertEqual(result.message, "Preempted by plan plan-second")

        status, result = second.result()
        self.assertEqual(status, GoalStatus.STATUS_SUCCEEDED)
        self.assertTrue(result.success)

    def test_05_invalid_plan_is_aborted(self):
        goal = Goal(self.harness, "{ not json")
        status, result = goal.result()
        self.assertEqual(status, GoalStatus.STATUS_ABORTED)
        self.assertFalse(result.success)
        self.assertIn("Invalid plan JSON", result.message)

    def test_06_plan_without_id_gets_one(self):
        goal = Goal(self.harness, _plan(None, "ok_step"))
        status, result = goal.result()
        self.assertEqual(status, GoalStatus.STATUS_SUCCEEDED)
        self.assertEqual(len(result.plan_id), 32)
        self.assertTrue(all(f.plan_id == result.plan_id for f in goal.feedback))


MOCK_RESPONSE = json.dumps(
    {
        "feasible": True,
        "reason": "",
        "steps": [{"capability_name": "ok_step", "parameters": {}, "rationale": "test"}],
    }
)


class TestGroundResponse(unittest.TestCase):
    """The ground response names the plan, and says when no dispatcher got it."""

    @classmethod
    def setUpClass(cls):
        if not rclpy.ok():
            rclpy.init()
        cls.node = GroundingNode(
            namespace=GROUNDING_NAMESPACE,
            parameter_overrides=[
                Parameter("llm_backend", value="mock"),
                Parameter("mock_response", value=MOCK_RESPONSE),
            ],
        )
        cls.node._registry.update(
            Capability(
                name="ok_step",
                description="A step that succeeds",
                ros_action=ROBOT_ACTION,
                postconditions=["ok_step_done"],
            )
        )

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    def _ground(self):
        request = GroundInstruction.Request(instruction="run ok_step")
        return self.node._handle_ground(request, GroundInstruction.Response())

    def test_01_plan_nobody_receives_is_not_a_success(self):
        response = self._ground()

        self.assertFalse(response.success)
        self.assertIn("no dispatcher", response.message)
        plan = json.loads(response.plan_json)
        self.assertTrue(plan["feasible"])
        self.assertTrue(response.plan_id)
        self.assertEqual(plan["plan_id"], response.plan_id)
        step = plan["steps"][0]
        self.assertEqual(step["ros_action"], ROBOT_ACTION)
        self.assertIsNone(step["ros_service"])
        self.assertEqual(step["postconditions"], ["ok_step_done"])

    def test_02_published_plan_matches_the_response(self):
        listener = Node("execute_test_plan_listener", namespace=GROUNDING_NAMESPACE)
        received = []
        listener.create_subscription(
            String, "lingua/current_plan", lambda msg: received.append(json.loads(msg.data)), 10
        )
        try:
            deadline = time.monotonic() + 10.0
            while self.node._plan_pub.get_subscription_count() == 0:
                self.assertLess(time.monotonic(), deadline, "listener never matched")
                time.sleep(0.05)

            response = self._ground()
            self.assertTrue(response.success, response.message)

            deadline = time.monotonic() + 10.0
            while not received:
                self.assertLess(time.monotonic(), deadline, "plan never arrived")
                rclpy.spin_once(listener, timeout_sec=0.1)
        finally:
            listener.destroy_node()

        self.assertEqual(received[0]["plan_id"], response.plan_id)
        self.assertEqual(received[0], json.loads(response.plan_json))

    def test_03_each_call_gets_a_new_plan_id(self):
        self.assertNotEqual(self._ground().plan_id, self._ground().plan_id)


if __name__ == "__main__":
    unittest.main()
