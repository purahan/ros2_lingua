"""
test/test_grounding_pipeline.py
--------------------------------
Integration tests for the ros2_lingua grounding pipeline.

These tests spin up a real ROS 2 environment using launch_testing,
start the GroundingNode with a mock backend that always replies with the
same plan (MOCK_PLAN), and exercise the full service call pipeline end to
end. The reply is fixed so the feasible path always runs: no assertion is
skipped because a plan happened to be infeasible (issue #48).

Run with:
    cd ~/ros2_lingua_ws
    colcon test --packages-select ros2_lingua
    colcon test-result --verbose
"""

import json
import threading
import time
import unittest

import launch
import launch_ros.actions
import launch_testing
import launch_testing.actions
import launch_testing.markers
import pytest
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from ros2_lingua_interfaces.srv import GroundInstruction, RegisterCapability, UpdateState

# ------------------------------------------------------------------
# Test capability definitions
# ------------------------------------------------------------------

NAVIGATE_CAPABILITY = {
    "name": "navigate_to_location",
    "description": "Moves the robot to a named location",
    "ros_action": "robot/navigate",
    "ros_service": None,
    "parameters": [
        {
            "name": "location_name",
            "type": "string",
            "description": "Where to go",
            "required": True,
            "default": None,
        }
    ],
    # Not in the mock plan's state, so grounding must auto-insert stabilize_robot
    "preconditions": ["robot_is_balanced"],
    "postconditions": ["robot_at_location"],
    "metadata": {},
    "tags": ["locomotion"],
}

PICK_CAPABILITY = {
    "name": "pick_up_object",
    "description": "Picks up a named object using the robot arm",
    "ros_action": "robot/pick",
    "ros_service": None,
    "parameters": [
        {
            "name": "object_name",
            "type": "string",
            "description": "Object to pick up",
            "required": True,
            "default": None,
        }
    ],
    "preconditions": ["robot_at_location"],
    "postconditions": ["object_in_hand"],
    "metadata": {},
    "tags": ["manipulation"],
}

SAY_CAPABILITY = {
    "name": "say",
    "description": "Speaks a message aloud",
    "ros_action": None,
    "ros_service": "robot/tts",
    "parameters": [
        {
            "name": "message",
            "type": "string",
            "description": "What to say",
            "required": True,
            "default": None,
        }
    ],
    "preconditions": [],
    "postconditions": [],
    "metadata": {},
    "tags": ["speech"],
}

STABILIZE_CAPABILITY = {
    "name": "stabilize_robot",
    "description": "Stabilizes the robot before movement",
    "ros_action": "robot/stabilize",
    "ros_service": None,
    "parameters": [],
    "preconditions": [],
    "postconditions": ["robot_is_balanced"],
    "metadata": {},
    "tags": ["balance"],
}


# The mock LLM's reply to every instruction. It leaves out stabilize_robot,
# which navigate_to_location needs, so the backward chainer must add it.
MOCK_PLAN = {
    "feasible": True,
    "reason": "",
    "steps": [
        {
            "capability_name": "navigate_to_location",
            "parameters": {"location_name": "table"},
            "rationale": "go to the table",
        },
        {
            "capability_name": "pick_up_object",
            "parameters": {"object_name": "bottle"},
            "rationale": "pick up the bottle",
        },
    ],
}

# ------------------------------------------------------------------
# Launch description
# ------------------------------------------------------------------


@pytest.mark.launch_test
def generate_test_description():
    grounding_node = launch_ros.actions.Node(
        package="ros2_lingua",
        executable="grounding_node",
        name="lingua_grounding_node",
        parameters=[
            {
                "llm_backend": "mock",
                "llm_model": "mock",
                "auto_chain": True,
                "mock_response": json.dumps(MOCK_PLAN),
            }
        ],
        output="screen",
    )

    return launch.LaunchDescription(
        [
            grounding_node,
            launch_testing.actions.ReadyToTest(),
        ]
    )


# ------------------------------------------------------------------
# Helper node
# ------------------------------------------------------------------


class TestHelperNode(Node):
    def __init__(self):
        super().__init__("test_helper_node")
        self._register_client = self.create_client(
            RegisterCapability, "/lingua/register_capability"
        )
        self._ground_client = self.create_client(GroundInstruction, "/lingua/ground")
        self._state_client = self.create_client(UpdateState, "/lingua/update_state")
        self._received_plans = []
        self._plan_sub = self.create_subscription(
            String,
            "/lingua/current_plan",
            lambda msg: self._received_plans.append(msg.data),
            10,
        )

    def wait_for_services(self, timeout=15.0) -> bool:
        return (
            self._register_client.wait_for_service(timeout_sec=timeout)
            and self._ground_client.wait_for_service(timeout_sec=timeout)
            and self._state_client.wait_for_service(timeout_sec=timeout)
        )

    def register_capability(self, cap_dict: dict, timeout=5.0):
        req = RegisterCapability.Request()
        req.capability_json = json.dumps(cap_dict)
        future = self._register_client.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        return future.result()

    def ground(self, instruction: str, timeout=30.0, tag_filter=None):
        req = GroundInstruction.Request()
        req.instruction = instruction
        req.tag_filter = list(tag_filter or [])
        future = self._ground_client.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        return future.result()

    def update_state(self, set_tokens=None, clear_tokens=None, timeout=5.0):
        req = UpdateState.Request()
        req.state_json = json.dumps(
            {
                "set": set_tokens or [],
                "clear": clear_tokens or [],
            }
        )
        future = self._state_client.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        return future.result()

    def ground_and_receive(self, instruction: str, timeout=10.0):
        """Ground an instruction; returns (response, the plan published for it)."""
        result = self.ground(instruction)
        assert result is not None, "ground call failed"
        assert result.success, f"grounding failed: {result.message}"
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for data in list(self._received_plans):
                plan = json.loads(data)
                if plan.get("plan_id") == result.plan_id:
                    return result, plan
            time.sleep(0.05)
        raise AssertionError(f"plan {result.plan_id} was never published")

    def current_state(self) -> set:
        """The grounding node's symbolic state, from the snapshot in a published plan."""
        _, plan = self.ground_and_receive("report the state")
        return set(plan["state"])


# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------


class TestGroundingPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not rclpy.ok():
            rclpy.init()
        cls.node = TestHelperNode()
        cls.executor = rclpy.executors.SingleThreadedExecutor()
        cls.executor.add_node(cls.node)
        cls._spin_thread = threading.Thread(target=cls.executor.spin, daemon=True)
        cls._spin_thread.start()
        assert cls.node.wait_for_services(timeout=15.0), "Grounding node services not available."
        # Everything MOCK_PLAN uses, so grounding can succeed in any test
        for cap in (NAVIGATE_CAPABILITY, PICK_CAPABILITY, SAY_CAPABILITY, STABILIZE_CAPABILITY):
            result = cls.node.register_capability(cap)
            assert result is not None and result.success, f"could not register {cap['name']}"

    @classmethod
    def tearDownClass(cls):
        cls.executor.shutdown()
        cls.node.destroy_node()
        rclpy.shutdown()

    def setUp(self):
        available = self.node.wait_for_services(timeout=15.0)
        self.assertTrue(available, "Grounding node services not available.")

    # ── Service availability ──────────────────────────────────────

    def test_01_services_available(self):
        """All three grounding services are reachable."""
        self.assertTrue(self.node._register_client.service_is_ready())
        self.assertTrue(self.node._ground_client.service_is_ready())
        self.assertTrue(self.node._state_client.service_is_ready())

    # ── Capability registration ───────────────────────────────────

    def test_02_register_valid_capability(self):
        """A valid capability registers successfully."""
        result = self.node.register_capability(NAVIGATE_CAPABILITY)
        self.assertIsNotNone(result)
        self.assertTrue(result.success, f"Registration failed: {result.message}")

    def test_03_register_invalid_capability_rejected(self):
        """A capability missing ros_action/ros_service is rejected."""
        bad = dict(NAVIGATE_CAPABILITY)
        bad["name"] = "bad_cap_no_interface"
        bad["ros_action"] = None
        bad["ros_service"] = None
        result = self.node.register_capability(bad)
        self.assertIsNotNone(result)
        self.assertFalse(result.success)

    def test_04_register_malformed_json_rejected(self):
        """Malformed JSON is handled gracefully — node does not crash."""
        req = RegisterCapability.Request()
        req.capability_json = "{ not valid json ]["
        future = self.node._register_client.call_async(req)
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=5.0)
        result = future.result()
        self.assertIsNotNone(result)
        self.assertFalse(result.success)

    def test_05_register_multiple_capabilities(self):
        """Registering capabilities again updates them; each call succeeds."""
        for cap in [PICK_CAPABILITY, SAY_CAPABILITY, STABILIZE_CAPABILITY]:
            result = self.node.register_capability(cap)
            self.assertIsNotNone(result)
            self.assertTrue(result.success, f"{cap['name']}: {result.message}")

    # ── State management ──────────────────────────────────────────

    def test_06_set_state_tokens(self):
        """State tokens can be set over the update_state service."""
        result = self.node.update_state(set_tokens=["integration_test_token"])
        self.assertIsNotNone(result)
        self.assertTrue(result.success)
        self.assertIn("integration_test_token", self.node.current_state())

    def test_07_clear_state_tokens(self):
        """State tokens can be cleared over the update_state service."""
        self.node.update_state(set_tokens=["token_to_clear"])
        self.assertIn("token_to_clear", self.node.current_state())
        result = self.node.update_state(clear_tokens=["token_to_clear"])
        self.assertIsNotNone(result)
        self.assertTrue(result.success)
        self.assertNotIn("token_to_clear", self.node.current_state())

    def test_08_update_state_both_set_and_clear(self):
        """Set and clear can happen in the same call; other tokens are kept."""
        self.node.update_state(set_tokens=["integration_test_token", "untouched_token"])
        result = self.node.update_state(
            set_tokens=["state_a", "state_b"],
            clear_tokens=["integration_test_token"],
        )
        self.assertIsNotNone(result)
        self.assertTrue(result.success)
        state = self.node.current_state()
        self.assertTrue({"state_a", "state_b", "untouched_token"} <= state, state)
        self.assertNotIn("integration_test_token", state)

    # ── Ground service response structure ────────────────────────

    def test_09_ground_response_always_valid_structure(self):
        """
        The ground service always returns a correctly structured
        response regardless of success or failure.
        """
        result = self.node.ground("some test instruction")
        self.assertIsNotNone(result)
        self.assertIsInstance(result.success, bool)
        self.assertIsInstance(result.plan_json, str)
        self.assertIsInstance(result.message, str)

        # plan_json must always be valid JSON
        plan = json.loads(result.plan_json)
        self.assertIsInstance(plan, dict)

    def test_10_plan_has_required_fields(self):
        """Returned plan JSON always contains required fields."""
        result = self.node.ground("another test instruction")
        self.assertIsNotNone(result)
        plan = json.loads(result.plan_json)
        for field in ("plan_id", "feasible", "steps", "original_instruction"):
            self.assertIn(field, plan)
        self.assertEqual(plan["plan_id"], result.plan_id)
        self.assertEqual(plan["original_instruction"], "another test instruction")

    # ── Grounding logic ───────────────────────────────────────────

    def test_11_plan_is_grounded_and_auto_chained(self):
        """
        The LLM's plan is validated and the missing prerequisite is inserted:
        navigate_to_location needs robot_is_balanced, so stabilize_robot comes first.
        """
        result = self.node.ground("go to the table and pick up the bottle")
        self.assertIsNotNone(result)
        self.assertTrue(result.success, result.message)

        plan = json.loads(result.plan_json)
        self.assertTrue(plan["feasible"])
        steps = [(s["capability_name"], s["parameters"]) for s in plan["steps"]]
        self.assertEqual(
            steps,
            [
                ("stabilize_robot", {}),
                ("navigate_to_location", {"location_name": "table"}),
                ("pick_up_object", {"object_name": "bottle"}),
            ],
        )
        self.assertIn("Auto-inserted", plan["steps"][0]["rationale"])
        # Every step names a capability that is actually registered
        registered = {
            c["name"] for c in (NAVIGATE_CAPABILITY, PICK_CAPABILITY, STABILIZE_CAPABILITY)
        }
        self.assertTrue({name for name, _ in steps} <= registered)

    def test_12_infeasible_plan_has_reason(self):
        """
        A plan that breaks a capability's constraints is infeasible, and says why.
        "table" is not one of the allowed locations here.
        """
        restricted = json.loads(json.dumps(NAVIGATE_CAPABILITY))
        restricted["parameters"][0]["enum"] = ["kitchen", "door"]
        self.assertTrue(self.node.register_capability(restricted).success)
        try:
            result = self.node.ground("go to the table and pick up the bottle")
        finally:
            self.assertTrue(self.node.register_capability(NAVIGATE_CAPABILITY).success)

        self.assertIsNotNone(result)
        self.assertFalse(result.success)
        plan = json.loads(result.plan_json)
        self.assertFalse(plan["feasible"])
        self.assertIn("location_name", plan["reason"])
        self.assertIn("not one of", plan["reason"])
        self.assertEqual(result.message, plan["reason"])
        # ... and a machine-readable code (issue #49)
        self.assertEqual(result.error_code, "invalid_parameters")
        self.assertEqual(plan["error_code"], "invalid_parameters")

    def test_13_plan_published_on_success(self):
        """
        A successful plan is published to /lingua/current_plan so the
        dispatcher can pick it up, with a snapshot of the symbolic state (#35).
        """
        self.assertTrue(self.node.update_state(set_tokens=["plan_snapshot_token"]).success)

        result, published = self.node.ground_and_receive("go to the table")

        self.assertTrue(result.dispatched)
        self.assertEqual(result.error_code, "")
        self.assertIsNone(published["error_code"])
        self.assertEqual(published["plan_id"], result.plan_id)
        self.assertIn("plan_snapshot_token", published["state"])
        self.assertEqual(published, json.loads(result.plan_json))

    def test_13b_tag_filter_reaches_the_plan(self):
        """
        The request's tag_filter is passed to the engine and recorded in the
        plan; an empty list means no filter (issue #43). The plan JSON is
        returned whether or not the plan is feasible.
        """
        self.node.register_capability(SAY_CAPABILITY)

        result = self.node.ground("say hello", tag_filter=["speech"])
        self.assertIsNotNone(result)
        self.assertEqual(json.loads(result.plan_json)["tag_filter"], ["speech"])

        result = self.node.ground("say hello")
        self.assertIsNotNone(result)
        self.assertIsNone(json.loads(result.plan_json)["tag_filter"])

    # ── Robustness ────────────────────────────────────────────────

    def test_14_empty_instruction_handled(self):
        """An empty instruction string does not crash the node."""
        result = self.node.ground("")
        self.assertIsNotNone(result, "Node crashed on empty instruction")

    def test_15_very_long_instruction_handled(self):
        """A very long instruction does not crash the node."""
        long_instruction = "go to the table and " * 50 + "pick something up"
        result = self.node.ground(long_instruction, timeout=30.0)
        self.assertIsNotNone(result, "Node crashed on long instruction")

    def test_16_repeated_registration_does_not_crash(self):
        """
        Re-registering the same capability (update) does not crash
        the node — update() should silently overwrite.
        """
        for _ in range(5):
            result = self.node.register_capability(SAY_CAPABILITY)
            self.assertIsNotNone(result)


# ------------------------------------------------------------------
# Post-shutdown checks
# ------------------------------------------------------------------


@launch_testing.post_shutdown_test()
class TestGroundingNodeShutdown(unittest.TestCase):
    def test_node_exit_code(self, proc_info):
        """Grounding node shuts down cleanly."""
        launch_testing.asserts.assertExitCodes(
            proc_info,
            allowable_exit_codes=[0, -2],
        )
