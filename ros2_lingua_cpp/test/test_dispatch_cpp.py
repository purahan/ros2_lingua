"""
test/test_dispatch_cpp.py
--------------------------
End-to-end: the Python dispatcher runs steps on a C++ LinguaActionServer
(issue #96).

Starts the GroundingNode, the DispatcherNode (3 s step timeout) and
e2e_cpp_robot, a C++ node that registers its capabilities with
LinguaMixin and serves them with LinguaActionServer. Plans are sent on
lingua/execute; the robot reports what its handlers did on e2e_cpp/events.

Run with:
    colcon test --packages-select ros2_lingua_cpp
    colcon test-result --verbose
"""

import json
import threading
import time
import unittest

import launch
import launch.actions
import launch.substitutions
import launch_ros.actions
import launch_testing
import launch_testing.actions
import launch_testing.asserts
import pytest
import rclpy
from action_msgs.msg import GoalStatus
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from ros2_lingua_interfaces.action import ExecutePlan

CPP_CAPABILITIES = {"cpp_fetch", "cpp_fail", "cpp_hold"}
STEP_TIMEOUT_SEC = 3.0
RESULT_TIMEOUT = 30.0
# lingua/capabilities is latched, so a late subscriber still gets the registry
CAPABILITIES_QOS = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)


@pytest.mark.launch_test
def generate_test_description():
    robot_executable = launch.substitutions.LaunchConfiguration("robot_executable")

    grounding_node = launch_ros.actions.Node(
        package="ros2_lingua",
        executable="grounding_node",
        name="lingua_grounding_node",
        parameters=[{"llm_backend": "mock", "auto_execute": False}],
        output="screen",
    )
    dispatcher_node = launch_ros.actions.Node(
        package="ros2_lingua",
        executable="dispatcher_node",
        name="lingua_dispatcher_node",
        parameters=[{"allow_demo_mode": False, "step_timeout_sec": STEP_TIMEOUT_SEC}],
        output="screen",
    )
    cpp_robot = launch.actions.ExecuteProcess(cmd=[robot_executable], output="screen")

    return (
        launch.LaunchDescription(
            [
                launch.actions.DeclareLaunchArgument("robot_executable"),
                grounding_node,
                dispatcher_node,
                cpp_robot,
                launch_testing.actions.ReadyToTest(),
            ]
        ),
        {
            "grounding_node": grounding_node,
            "dispatcher_node": dispatcher_node,
            "cpp_robot": cpp_robot,
        },
    )


def _plan(plan_id, *steps):
    """A plan of (capability_name, parameters) steps, routed by the registry."""
    return json.dumps(
        {
            "plan_id": plan_id,
            "original_instruction": "cpp end-to-end test",
            "feasible": True,
            "reason": "",
            "steps": [
                {"capability_name": name, "parameters": params, "rationale": ""}
                for name, params in steps
            ],
        }
    )


class Harness(Node):
    """Sends ExecutePlan goals and records the C++ robot's events."""

    def __init__(self):
        super().__init__("cpp_e2e_harness")
        self._lock = threading.Lock()
        self._events = []
        self._capability_names = set()
        self.execute_client = ActionClient(self, ExecutePlan, "lingua/execute")
        self.create_subscription(String, "e2e_cpp/events", self._on_event, 10)
        self.create_subscription(String, "lingua/capabilities", self._on_caps, CAPABILITIES_QOS)

    def _on_event(self, msg):
        with self._lock:
            self._events.append(msg.data)

    def _on_caps(self, msg):
        with self._lock:
            self._capability_names = {c["name"] for c in json.loads(msg.data)}

    def events(self):
        with self._lock:
            return list(self._events)

    def capability_names(self):
        with self._lock:
            return set(self._capability_names)

    def wait_for_event(self, event, timeout=10.0):
        deadline = time.monotonic() + timeout
        while event not in self.events():
            if time.monotonic() > deadline:
                return False
            time.sleep(0.02)
        return True


def _wait(future, timeout):
    deadline = time.monotonic() + timeout
    while not future.done():
        assert time.monotonic() < deadline, "timed out waiting for the dispatcher"
        time.sleep(0.02)
    return future.result()


class TestDispatchCpp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not rclpy.ok():
            rclpy.init()
        cls.harness = Harness()
        cls.executor = MultiThreadedExecutor()
        cls.executor.add_node(cls.harness)
        cls.spin_thread = threading.Thread(target=cls.executor.spin, daemon=True)
        cls.spin_thread.start()

        assert cls.harness.execute_client.wait_for_server(timeout_sec=15.0), (
            "lingua/execute not available"
        )
        # The C++ robot registers through LinguaMixin; the dispatcher learns
        # the routing from the same broadcast
        deadline = time.monotonic() + 30.0
        while CPP_CAPABILITIES - cls.harness.capability_names():
            assert time.monotonic() < deadline, "the C++ robot never registered"
            time.sleep(0.1)
        time.sleep(1.0)

    @classmethod
    def tearDownClass(cls):
        cls.executor.shutdown(timeout_sec=3.0)
        cls.spin_thread.join(timeout=3.0)
        cls.harness.destroy_node()
        rclpy.shutdown()

    def _send(self, plan_json):
        goal = ExecutePlan.Goal(plan_json=plan_json)
        handle = _wait(self.harness.execute_client.send_goal_async(goal), 10.0)
        self.assertTrue(handle.accepted, "lingua/execute rejected the goal")
        return handle

    def _result(self, handle):
        response = _wait(handle.get_result_async(), RESULT_TIMEOUT)
        return response.status, response.result

    def test_01_step_runs_on_the_cpp_node(self):
        handle = self._send(_plan("cpp-ok", ("cpp_fetch", {"object_name": "cup"})))
        status, result = self._result(handle)
        self.assertEqual(status, GoalStatus.STATUS_SUCCEEDED, result.message)
        self.assertTrue(result.success)
        self.assertIn("fetch:cup", self.harness.events())

    def test_02_failed_step_fails_the_plan(self):
        handle = self._send(
            _plan("cpp-fail", ("cpp_fail", {}), ("cpp_fetch", {"object_name": "x"}))
        )
        status, result = self._result(handle)
        self.assertEqual(status, GoalStatus.STATUS_ABORTED)
        self.assertFalse(result.success)
        self.assertEqual(result.failed_step_index, 0)
        self.assertNotIn("fetch:x", self.harness.events())

    def test_03_cancelling_the_plan_cancels_the_cpp_step(self):
        handle = self._send(
            _plan("cpp-cancel", ("cpp_hold", {}), ("cpp_fetch", {"object_name": "y"}))
        )
        self.assertTrue(self.harness.wait_for_event("hold:started"))
        started = time.monotonic()
        handle.cancel_goal_async()

        status, result = self._result(handle)
        self.assertEqual(status, GoalStatus.STATUS_CANCELED)
        self.assertFalse(result.success)
        self.assertTrue(self.harness.wait_for_event("hold:cancelled"))
        # Cancelled well before the step timeout, and the next step never ran
        self.assertLess(time.monotonic() - started, STEP_TIMEOUT_SEC)
        self.assertNotIn("fetch:y", self.harness.events())

    def test_04_step_timeout_cancels_the_cpp_step(self):
        before = self.harness.events().count("hold:cancelled")
        started = time.monotonic()
        handle = self._send(_plan("cpp-timeout", ("cpp_hold", {})))

        status, result = self._result(handle)
        self.assertEqual(status, GoalStatus.STATUS_ABORTED)
        self.assertFalse(result.success)
        self.assertGreaterEqual(time.monotonic() - started, STEP_TIMEOUT_SEC)
        # The dispatcher cancelled the goal on the C++ server when the step timed out
        deadline = time.monotonic() + 5.0
        while self.harness.events().count("hold:cancelled") == before:
            self.assertLess(time.monotonic(), deadline, "the C++ step was never cancelled")
            time.sleep(0.02)


@launch_testing.post_shutdown_test()
class TestDispatchCppShutdown(unittest.TestCase):
    def test_nodes_exited_cleanly(self, proc_info, grounding_node, dispatcher_node):
        for process in (grounding_node, dispatcher_node):
            launch_testing.asserts.assertExitCodes(
                proc_info, [launch_testing.asserts.EXIT_OK], process
            )
