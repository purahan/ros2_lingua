"""
test/test_recovery_nodes.py
----------------------------
Recovery and DispatchConfig from the shipped nodes (issue #36).

  - TestReplanThroughGroundingNode: a DispatcherNode with recovery turned on
    by parameters replans through a real GroundingNode's lingua/replan.
  - TestFallback: a failed step runs the configured safe fallback.
  - TestConfiguration: recovery.* parameters and dispatch_config_module
    build the planner and DispatchConfig, and bad values stop the node.

Each class uses its own namespace so its nodes don't hear the others'.

Run with:
    colcon test --packages-select ros2_lingua
    colcon test-result --verbose
"""

import json
import sys
import tempfile
import textwrap
import threading
import time
import unittest
import uuid
from pathlib import Path

import rclpy
from action_msgs.msg import GoalStatus
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import String

from ros2_lingua.dispatch_config import DispatchConfig
from ros2_lingua.dispatcher_node import CAPABILITIES_QOS, DispatcherNode
from ros2_lingua.grounding_node import GroundingNode
from ros2_lingua.lingua_action_server import LinguaActionServer
from ros2_lingua_core import Capability, CapabilityParameter, RecoveryPlanner
from ros2_lingua_interfaces.action import ExecutePlan
from ros2_lingua_interfaces.srv import UpdateState

ROBOT = "recovery_test_robot"
RESULT_TIMEOUT = 30.0


class RecoveryTestRobot(LinguaActionServer, Node):
    """flaky fails on its first call only; broken always fails; ok_step succeeds."""

    def __init__(self, namespace):
        Node.__init__(self, ROBOT, namespace=namespace)
        LinguaActionServer.__init__(self, ["flaky", "broken", "ok_step"])
        self.calls = []

    async def execute_capability(self, capability_name, parameters, goal_handle):
        self.calls.append(capability_name)
        if capability_name == "ok_step":
            return True, "done", [], []
        if capability_name == "flaky" and self.calls.count("flaky") > 1:
            return True, "worked this time", [], []
        return False, "motor stalled", [], []


def _step(name):
    return {
        "capability_name": name,
        "parameters": {},
        "rationale": "",
        "ros_action": f"{ROBOT}/lingua",
        "ros_service": None,
        "postconditions": [],
    }


def _plan(*names, state=()):
    return {
        "plan_id": uuid.uuid4().hex,
        "original_instruction": "do the thing",
        "feasible": True,
        "reason": "",
        "tag_filter": None,
        "steps": [_step(n) for n in names],
        "state": list(state),
    }


def _capability(name):
    return Capability(
        name=name, description=f"test capability {name}", ros_action=f"{ROBOT}/lingua"
    )


def _execute(client, plan):
    """Send an ExecutePlan goal; returns (status, result, feedback statuses)."""
    feedback = []
    send = client.send_goal_async(
        ExecutePlan.Goal(plan_json=json.dumps(plan)),
        feedback_callback=lambda msg: feedback.append(msg.feedback.status),
    )
    deadline = time.monotonic() + RESULT_TIMEOUT
    while not send.done():
        assert time.monotonic() < deadline, "goal never answered"
        time.sleep(0.02)
    handle = send.result()
    assert handle.accepted
    result_future = handle.get_result_async()
    while not result_future.done():
        assert time.monotonic() < deadline, "goal never finished"
        time.sleep(0.02)
    response = result_future.result()
    return response.status, response.result, feedback


class _SpinningTest(unittest.TestCase):
    """Spins the class's nodes on a background executor."""

    nodes: list = []

    @classmethod
    def start(cls, *nodes):
        cls.nodes = list(nodes)
        cls.executor = MultiThreadedExecutor(num_threads=4)
        for node in cls.nodes:
            cls.executor.add_node(node)
        cls.spin_thread = threading.Thread(target=cls.executor.spin, daemon=True)
        cls.spin_thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.executor.shutdown(timeout_sec=3.0)
        cls.spin_thread.join(timeout=3.0)
        for node in cls.nodes:
            node.destroy_node()
        rclpy.shutdown()


class TestReplanThroughGroundingNode(_SpinningTest):
    NS = "replan_test"

    @classmethod
    def setUpClass(cls):
        if not rclpy.ok():
            rclpy.init()
        # Every grounding call (including the replan) returns a plan with one flaky step
        mock_response = json.dumps(
            {
                "feasible": True,
                "reason": "",
                "steps": [{"capability_name": "flaky", "parameters": {}, "rationale": ""}],
            }
        )
        cls.grounding = GroundingNode(
            namespace=cls.NS,
            parameter_overrides=[
                Parameter("llm_backend", value="mock"),
                Parameter("mock_response", value=mock_response),
            ],
        )
        cls.grounding._registry.update(_capability("flaky"))
        cls.dispatcher = DispatcherNode(
            namespace=cls.NS,
            parameter_overrides=[
                Parameter("recovery.enabled", value=True),
                Parameter("recovery.max_retries", value=0),
            ],
        )
        cls.robot = RecoveryTestRobot(cls.NS)
        cls.harness = Node("replan_test_harness", namespace=cls.NS)
        cls.published = []
        cls.harness.create_subscription(
            String, "lingua/current_plan", lambda m: cls.published.append(m.data), 10
        )
        cls.client = ActionClient(cls.harness, ExecutePlan, "lingua/execute")
        cls.start(cls.grounding, cls.dispatcher, cls.robot, cls.harness)
        assert cls.client.wait_for_server(timeout_sec=10.0)
        # Broadcast it as a registration through the service would, so the
        # dispatcher's registry copy has it (plans are checked against it, #6)
        cls.grounding._publish_capabilities()
        deadline = time.monotonic() + 10.0
        while "flaky" not in cls.dispatcher._capability_map:
            assert time.monotonic() < deadline, "dispatcher never got the capabilities"
            time.sleep(0.05)

    def test_failed_step_is_replanned_by_the_grounding_node(self):
        self.assertIsInstance(self.dispatcher._recovery_planner, RecoveryPlanner)

        plan = _plan("flaky", state=["battery_ok"])
        status, result, feedback = _execute(self.client, plan)

        self.assertEqual(status, GoalStatus.STATUS_SUCCEEDED, result.message)
        self.assertTrue(result.success)
        self.assertEqual(result.plan_id, plan["plan_id"])
        self.assertIn("REPLANNING", feedback)
        self.assertEqual(self.robot.calls, ["flaky", "flaky"])

        # The replan carried the dispatcher's view of the state to the registry
        self.assertIn("battery_ok", self.grounding._registry.get_state())
        # ... and was never published, which would have preempted the running plan
        self.assertEqual(self.published, [])


class TestFallback(_SpinningTest):
    NS = "fallback_test"

    @classmethod
    def setUpClass(cls):
        if not rclpy.ok():
            rclpy.init()
        cls.dispatcher = DispatcherNode(
            namespace=cls.NS,
            parameter_overrides=[
                Parameter("recovery.enabled", value=True),
                Parameter("recovery.max_retries", value=1),
                Parameter("recovery.enable_replan", value=False),
                Parameter("recovery.safe_fallback", value="ok_step"),
            ],
        )
        cls.robot = RecoveryTestRobot(cls.NS)
        cls.harness = Node("fallback_test_harness", namespace=cls.NS)
        # The fallback is not in the plan: the dispatcher finds it in the registry broadcast
        caps_pub = cls.harness.create_publisher(String, "lingua/capabilities", CAPABILITIES_QOS)
        caps_pub.publish(
            String(data=json.dumps([_capability(n).to_dict() for n in ("broken", "ok_step")]))
        )
        cls.harness.create_service(
            UpdateState,
            "lingua/update_state",
            lambda req, res: setattr(res, "success", True) or res,
        )
        cls.client = ActionClient(cls.harness, ExecutePlan, "lingua/execute")
        cls.start(cls.dispatcher, cls.robot, cls.harness)
        assert cls.client.wait_for_server(timeout_sec=10.0)
        deadline = time.monotonic() + 10.0
        while "ok_step" not in cls.dispatcher._capability_map:
            assert time.monotonic() < deadline, "dispatcher never got the capabilities"
            time.sleep(0.05)

    def test_retry_then_fallback(self):
        status, result, feedback = _execute(self.client, _plan("broken"))

        self.assertEqual(status, GoalStatus.STATUS_ABORTED)
        self.assertFalse(result.success)
        self.assertEqual(result.failed_step_index, 0)
        self.assertIn("ran fallback 'ok_step'", result.message)
        self.assertEqual(self.robot.calls, ["broken", "broken", "ok_step"])
        self.assertEqual(
            [s for s in feedback if s in ("STEP_RETRY", "FALLBACK", "RECOVERY_FAILED")],
            ["STEP_RETRY", "FALLBACK", "RECOVERY_FAILED"],
        )


class TestFallbackIsChecked(_SpinningTest):
    """A fallback whose parameters don't fit its capability is not run (#6)."""

    NS = "fallback_checked_test"

    @classmethod
    def setUpClass(cls):
        if not rclpy.ok():
            rclpy.init()
        cls.dispatcher = DispatcherNode(
            namespace=cls.NS,
            parameter_overrides=[
                Parameter("recovery.enabled", value=True),
                Parameter("recovery.max_retries", value=0),
                Parameter("recovery.enable_replan", value=False),
                Parameter("recovery.safe_fallback", value="ok_step"),
                Parameter("recovery.safe_fallback_params", value='{"speed": 5.0}'),
            ],
        )
        cls.robot = RecoveryTestRobot(cls.NS)
        cls.harness = Node("fallback_checked_harness", namespace=cls.NS)
        fallback = Capability(
            name="ok_step",
            description="Go home",
            ros_action=f"{ROBOT}/lingua",
            parameters=[
                CapabilityParameter(
                    "speed", "float", "Speed", required=False, default=0.5, maximum=1.0
                )
            ],
        )
        caps_pub = cls.harness.create_publisher(String, "lingua/capabilities", CAPABILITIES_QOS)
        caps_pub.publish(
            String(data=json.dumps([_capability("broken").to_dict(), fallback.to_dict()]))
        )
        cls.harness.create_service(
            UpdateState,
            "lingua/update_state",
            lambda req, res: setattr(res, "success", True) or res,
        )
        cls.client = ActionClient(cls.harness, ExecutePlan, "lingua/execute")
        cls.start(cls.dispatcher, cls.robot, cls.harness)
        assert cls.client.wait_for_server(timeout_sec=10.0)
        deadline = time.monotonic() + 10.0
        while "ok_step" not in cls.dispatcher._capability_map:
            assert time.monotonic() < deadline, "dispatcher never got the capabilities"
            time.sleep(0.05)

    def test_bad_fallback_parameters_are_not_sent(self):
        status, result, feedback = _execute(self.client, _plan("broken"))

        self.assertEqual(status, GoalStatus.STATUS_ABORTED)
        self.assertIn("fallback 'ok_step' was not run", result.message)
        self.assertIn("speed", result.message)
        self.assertEqual(self.robot.calls, ["broken"])  # the fallback never reached the robot
        self.assertNotIn("FALLBACK", feedback)
        self.assertEqual(feedback[-1], "RECOVERY_FAILED")


CONFIG_MODULE = """
from ros2_lingua.dispatch_config import DispatchConfig
from ros2_lingua_core import RecoveryConfig, RecoveryPlanner
from std_srvs.srv import Trigger


class CustomPlanner(RecoveryPlanner):
    pass


def make_dispatch_config(node):
    config = DispatchConfig()
    config.register_service(
        capability_name="beep",
        service_type=Trigger,
        service_name="beeper/beep",
        request_adapter=lambda params: Trigger.Request(),
    )
    return config


def make_recovery_planner(node, grounding):
    return CustomPlanner(
        RecoveryConfig(max_retries=5), grounding_engine=grounding, registry=grounding
    )
"""


class TestConfiguration(unittest.TestCase):
    NS = "config_test"

    @classmethod
    def setUpClass(cls):
        if not rclpy.ok():
            rclpy.init()
        cls.module_dir = tempfile.mkdtemp()
        sys.path.insert(0, cls.module_dir)

    @classmethod
    def tearDownClass(cls):
        sys.path.remove(cls.module_dir)
        rclpy.shutdown()

    def _module(self, source):
        name = f"lingua_test_config_{uuid.uuid4().hex}"
        Path(self.module_dir, f"{name}.py").write_text(textwrap.dedent(source))
        return name

    def _dispatcher(self, *params, **kwargs):
        node = DispatcherNode(
            namespace=self.NS,
            parameter_overrides=[Parameter(name, value=value) for name, value in params],
            **kwargs,
        )
        self.addCleanup(node.destroy_node)
        return node

    def test_plans_are_verified_unless_turned_off(self):
        self.assertTrue(self._dispatcher()._verify_plans)
        self.assertFalse(self._dispatcher(("verify_plans", False))._verify_plans)

    def test_recovery_is_off_by_default(self):
        self.assertIsNone(self._dispatcher()._recovery_planner)

    def test_parameters_build_the_planner(self):
        node = self._dispatcher(
            ("recovery.enabled", True),
            ("recovery.max_retries", 3),
            ("recovery.enable_replan", False),
            ("recovery.max_replans", 2),
            ("recovery.safe_fallback", "return_to_home"),
            ("recovery.safe_fallback_params", '{"speed": 0.3}'),
        )
        planner = node._recovery_planner
        self.assertIsInstance(planner, RecoveryPlanner)
        self.assertEqual(planner.config.max_retries, 3)
        self.assertFalse(planner.config.enable_replan)
        self.assertEqual(planner.config.max_replans, 2)
        self.assertEqual(planner.config.safe_fallback, "return_to_home")
        self.assertEqual(planner.config.safe_fallback_params, {"speed": 0.3})
        # It replans and checks the fallback through the grounding node
        self.assertIs(planner._engine, node.remote_grounding)
        self.assertIs(planner._registry, node.remote_grounding)

    def test_empty_fallback_means_none(self):
        node = self._dispatcher(("recovery.enabled", True))
        self.assertIsNone(node._recovery_planner.config.safe_fallback)

    def test_invalid_parameters_stop_the_node(self):
        for params in (
            [("recovery.enabled", True), ("recovery.safe_fallback_params", "[1, 2]")],
            [("recovery.enabled", True), ("recovery.safe_fallback_params", "{nope")],
            [("recovery.enabled", True), ("recovery.max_retries", -1)],
            [("recovery.replan_timeout_sec", 0.0)],
        ):
            with self.subTest(params=params), self.assertRaises(ValueError):
                self._dispatcher(*params)

    def test_config_module_provides_config_and_planner(self):
        node = self._dispatcher(("dispatch_config_module", self._module(CONFIG_MODULE)))
        self.assertIsInstance(node._dispatch_config, DispatchConfig)
        self.assertTrue(node._dispatch_config.has("beep"))
        planner = node._recovery_planner
        self.assertEqual(type(planner).__name__, "CustomPlanner")
        self.assertEqual(planner.config.max_retries, 5)
        self.assertIs(planner._engine, node.remote_grounding)

    def test_module_planner_wins_over_parameters(self):
        node = self._dispatcher(
            ("dispatch_config_module", self._module(CONFIG_MODULE)),
            ("recovery.enabled", True),
            ("recovery.max_retries", 1),
        )
        self.assertEqual(node._recovery_planner.config.max_retries, 5)

    def test_constructor_arguments_win_over_the_module(self):
        config = DispatchConfig()
        planner = RecoveryPlanner()
        node = self._dispatcher(
            ("dispatch_config_module", self._module(CONFIG_MODULE)),
            dispatch_config=config,
            recovery_planner=planner,
        )
        self.assertIs(node._dispatch_config, config)
        self.assertIs(node._recovery_planner, planner)

    def test_module_with_only_a_dispatch_config(self):
        name = self._module(
            """
            from ros2_lingua.dispatch_config import DispatchConfig

            def make_dispatch_config(node):
                return DispatchConfig()
            """
        )
        node = self._dispatcher(("dispatch_config_module", name))
        self.assertIsInstance(node._dispatch_config, DispatchConfig)
        self.assertIsNone(node._recovery_planner)

    def test_bad_modules_stop_the_node(self):
        cases = {
            "lingua_no_such_module_anywhere": "cannot import",
            self._module("X = 1\n"): "defines neither",
            self._module(
                "def make_dispatch_config(node):\n    return 42\n"
            ): "not a DispatchConfig",
            self._module(
                "def make_recovery_planner(node, grounding):\n    return None\n"
            ): "not a RecoveryPlanner",
        }
        for module, message in cases.items():
            with self.subTest(module=module), self.assertRaisesRegex(RuntimeError, message):
                self._dispatcher(("dispatch_config_module", module))


if __name__ == "__main__":
    unittest.main()
