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
from ros2_lingua_core import ActionPlan, ActionStep, Capability, CapabilityParameter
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


def _registered(name, **fields):
    return Capability(name=name, description=f"test step {name}", ros_action=ROBOT_ACTION, **fields)


# What the dispatcher's registry copy holds: plans are checked against it (#6)
REGISTERED = [
    _registered("ok_step"),
    _registered("fail_step"),
    _registered("slow_step"),
    _registered(
        "move",
        parameters=[
            CapabilityParameter("location", "string", "Where", enum=["table", "door"]),
            CapabilityParameter(
                "speed", "float", "Speed", required=False, default=0.5, minimum=0.1, maximum=1.0
            ),
        ],
    ),
]


def _publish_capabilities(harness, dispatcher, capabilities):
    """Broadcast a registry and wait until the dispatcher has it."""
    harness.caps_pub.publish(String(data=json.dumps([c.to_dict() for c in capabilities])))
    names = {c.name for c in capabilities}
    deadline = time.monotonic() + 10.0
    while set(dispatcher._capability_map) != names:
        assert time.monotonic() < deadline, "the dispatcher never got the capabilities"
        time.sleep(0.05)


class ExecuteTestRobot(LinguaActionServer, Node):
    def __init__(self):
        Node.__init__(self, ROBOT_NODE_NAME)
        LinguaActionServer.__init__(
            self, ["ok_step", "fail_step", "slow_step", "move", "late_step"]
        )
        self.calls = []  # (capability_name, parameters) of every goal it ran

    async def execute_capability(self, capability_name, parameters, goal_handle):
        self.calls.append((capability_name, dict(parameters)))
        if capability_name in ("ok_step", "move", "late_step"):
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
        self.caps_pub = self.create_publisher(String, "lingua/capabilities", CAPABILITIES_QOS)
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
        _publish_capabilities(cls.harness, cls.dispatcher, REGISTERED)

    @classmethod
    def tearDownClass(cls):
        cls.executor.shutdown(timeout_sec=3.0)
        cls.spin_thread.join(timeout=3.0)
        for node in (cls.dispatcher, cls.robot, cls.harness):
            node.destroy_node()
        rclpy.shutdown()

    def test_01_plan_runs_and_reports_progress(self):
        """A valid plan runs; status and feedback carry its ID."""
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

    def _updates_after(self, count, timeout=5.0):
        deadline = time.monotonic() + timeout
        while len(self.harness.state_updates) <= count:
            self.assertLess(time.monotonic(), deadline, "no state update arrived")
            time.sleep(0.02)
        return self.harness.state_updates[count:]

    def test_07_step_effects_reach_update_state(self):
        """A step's filled-in postconditions and delete_conditions are pushed (#52)."""
        step = dict(_step("ok_step"), postconditions=["at(table)"], delete_conditions=["at(*)"])
        plan = dict(_plan("plan-effects"), steps=[step])
        before = len(self.harness.state_updates)

        status, _ = Goal(self.harness, plan).result()

        self.assertEqual(status, GoalStatus.STATUS_SUCCEEDED)
        self.assertIn({"set": ["at(table)"], "clear": ["at(*)"]}, self._updates_after(before))
        self.assertEqual(self.dispatcher._plan_state, {"at(table)"})

    def test_08_effects_filled_in_from_the_cache(self):
        """A step without effects gets them from the broadcast capability's templates."""
        capability = Capability(
            name="ok_step",
            description="Goes somewhere",
            ros_action=ROBOT_ACTION,
            parameters=[CapabilityParameter("where", "string", "Where")],
            postconditions=["at({where})"],
            delete_conditions=["at({*})"],
        )
        others = [c for c in REGISTERED if c.name != "ok_step"]
        _publish_capabilities(self.harness, self.dispatcher, [capability, *others])
        self.addCleanup(_publish_capabilities, self.harness, self.dispatcher, REGISTERED)

        step = {
            "capability_name": "ok_step",
            "parameters": {"where": "door"},
            "rationale": "",
            "ros_action": ROBOT_ACTION,
            "ros_service": None,
        }
        plan = dict(_plan("plan-cache-effects"), steps=[step])
        before = len(self.harness.state_updates)

        status, _ = Goal(self.harness, plan).result()

        self.assertEqual(status, GoalStatus.STATUS_SUCCEEDED)
        self.assertIn({"set": ["at(door)"], "clear": ["at(*)"]}, self._updates_after(before))

    # ── Plans are checked against the registry before they run (#6) ──

    def _rejected(self, plan, error_code, failed_step_index):
        """Run a plan that must be rejected; check nothing reached the robot."""
        calls = len(self.robot.calls)
        status, result = Goal(self.harness, plan).result()
        self.assertEqual(status, GoalStatus.STATUS_ABORTED)
        self.assertFalse(result.success)
        self.assertEqual(result.error_code, error_code)
        self.assertEqual(result.failed_step_index, failed_step_index)
        self.assertIn("Plan rejected", result.message)
        self.assertEqual(self.robot.calls[calls:], [], "a rejected plan moved the robot")
        failed = [s for s in self.harness.statuses_for(plan["plan_id"]) if s.status == "FAILED"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0].step_index, failed_step_index)
        return result

    def test_09_unknown_capability_is_rejected_before_anything_runs(self):
        plan = _plan("plan-ghost", "ok_step", "ghost_step")
        result = self._rejected(plan, "unknown_capability", 1)
        self.assertIn("'ghost_step' is not a registered capability", result.message)

    def test_10_routing_must_match_the_registry(self):
        step = dict(_step("ok_step"), ros_action="someone_else/lingua")
        result = self._rejected(dict(_plan("plan-hijack"), steps=[step]), "invalid_plan", 0)
        self.assertIn("someone_else/lingua", result.message)

    def test_11_bad_parameters_reject_the_whole_plan(self):
        """The first step is fine, but the plan is rejected before it runs."""
        steps = [_step("ok_step"), dict(_step("move"), parameters={"location": "moon"})]
        result = self._rejected(dict(_plan("plan-moon"), steps=steps), "invalid_parameters", 1)
        self.assertIn("moon", result.message)
        steps = [dict(_step("move"), parameters={"location": "table", "speed": 9.0})]
        self._rejected(dict(_plan("plan-fast"), steps=steps), "invalid_parameters", 0)

    def test_12_parameters_reach_the_robot_normalised(self):
        """Types are coerced and defaults filled in before the robot sees them."""
        steps = [
            dict(_step("move"), parameters={"location": "table", "speed": "0.7"}),
            dict(_step("move"), parameters={"location": "door"}),
        ]
        calls = len(self.robot.calls)
        status, _ = Goal(self.harness, dict(_plan("plan-normal"), steps=steps)).result()
        self.assertEqual(status, GoalStatus.STATUS_SUCCEEDED)
        self.assertEqual(
            self.robot.calls[calls:],
            [
                ("move", {"location": "table", "speed": 0.7}),
                ("move", {"location": "door", "speed": 0.5}),
            ],
        )

    def test_13_a_capability_registered_just_after_the_plan_is_waited_for(self):
        late = _registered("late_step")
        goal = Goal(self.harness, _plan("plan-late", "late_step"))
        time.sleep(0.5)
        _publish_capabilities(self.harness, self.dispatcher, [*REGISTERED, late])
        self.addCleanup(_publish_capabilities, self.harness, self.dispatcher, REGISTERED)
        status, result = goal.result()
        self.assertEqual(status, GoalStatus.STATUS_SUCCEEDED, result.message)


MOCK_RESPONSE = json.dumps(
    {
        "feasible": True,
        "reason": "",
        "steps": [{"capability_name": "ok_step", "parameters": {}, "rationale": "test"}],
    }
)


class _Listener:
    """Subscribes to a namespace's lingua/current_plan and records what arrives."""

    def __init__(self, grounding_node, namespace):
        self.node = Node(f"plan_listener_{uuid.uuid4().hex[:8]}", namespace=namespace)
        self.received = []
        self.node.create_subscription(
            String, "lingua/current_plan", lambda m: self.received.append(json.loads(m.data)), 10
        )
        deadline = time.monotonic() + 10.0
        while grounding_node._plan_pub.get_subscription_count() == 0:
            assert time.monotonic() < deadline, "listener never matched"
            time.sleep(0.05)

    def spin_for(self, seconds, until=None):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline and not (until and until()):
            rclpy.spin_once(self.node, timeout_sec=0.1)

    def close(self):
        self.node.destroy_node()


def _grounding_node(namespace, *extra_params):
    node = GroundingNode(
        namespace=namespace,
        parameter_overrides=[
            Parameter("llm_backend", value="mock"),
            Parameter("mock_response", value=MOCK_RESPONSE),
            *extra_params,
        ],
    )
    node._registry.update(
        Capability(
            name="ok_step",
            description="A step that succeeds",
            ros_action=ROBOT_ACTION,
            postconditions=["ok_step_done"],
        )
    )
    node._registry.update_state({"battery_ok"})
    return node


def _ground(node, plan_only=False):
    request = GroundInstruction.Request(instruction="run ok_step", plan_only=plan_only)
    return node._handle_ground(request, GroundInstruction.Response())


class TestGroundResponse(unittest.TestCase):
    """The ground response names the plan, and says when no dispatcher got it."""

    @classmethod
    def setUpClass(cls):
        if not rclpy.ok():
            rclpy.init()
        cls.node = _grounding_node(GROUNDING_NAMESPACE)

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    def _ground(self, plan_only=False):
        return _ground(self.node, plan_only)

    def _listener(self):
        listener = _Listener(self.node, GROUNDING_NAMESPACE)
        self.addCleanup(listener.close)
        return listener

    def test_01_plan_nobody_receives_is_not_a_success(self):
        response = self._ground()

        self.assertFalse(response.success)
        self.assertFalse(response.dispatched)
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
        listener = self._listener()
        response = self._ground()
        self.assertTrue(response.success, response.message)
        self.assertTrue(response.dispatched)

        listener.spin_for(10.0, until=lambda: listener.received)
        self.assertTrue(listener.received, "plan never arrived")
        self.assertEqual(listener.received[0]["plan_id"], response.plan_id)
        self.assertEqual(listener.received[0], json.loads(response.plan_json))
        self.assertEqual(listener.received[0]["state"], ["battery_ok"])

    def test_03_each_call_gets_a_new_plan_id(self):
        self.assertNotEqual(self._ground().plan_id, self._ground().plan_id)

    def test_05_plan_steps_carry_filled_in_effects(self):
        """at({where}) goes out as at(dock), for the dispatcher to apply (#52)."""
        self.node._registry.update(
            Capability(
                name="goto",
                description="Go somewhere",
                ros_action=ROBOT_ACTION,
                parameters=[CapabilityParameter("where", "string", "Where")],
                postconditions=["at({where})"],
                delete_conditions=["at({*})"],
            )
        )
        plan = ActionPlan(
            steps=[ActionStep(capability_name="goto", parameters={"where": "dock"})],
            original_instruction="go to the dock",
        )
        step = self.node._executable_plan(plan)["steps"][0]
        self.assertEqual(step["postconditions"], ["at(dock)"])
        self.assertEqual(step["delete_conditions"], ["at(*)"])

    def test_04_plan_only_is_returned_not_sent(self):
        """A plan-only request is never sent, even with a dispatcher listening (#38)."""
        listener = self._listener()
        response = self._ground(plan_only=True)

        self.assertTrue(response.success, response.message)
        self.assertFalse(response.dispatched)
        self.assertIn("plan_only", response.message)
        plan = json.loads(response.plan_json)
        self.assertEqual(plan["plan_id"], response.plan_id)
        self.assertEqual(plan["steps"][0]["ros_action"], ROBOT_ACTION)
        # No snapshot: it could be stale by the time the plan is approved and run
        self.assertNotIn("state", plan)

        listener.spin_for(1.0)
        self.assertEqual(listener.received, [])


class TestAutoExecuteOff(unittest.TestCase):
    """With auto_execute:=false every request is plan-only (#38)."""

    NAMESPACE = "auto_execute_off_test"

    @classmethod
    def setUpClass(cls):
        if not rclpy.ok():
            rclpy.init()
        cls.node = _grounding_node(cls.NAMESPACE, Parameter("auto_execute", value=False))

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    def test_plan_is_returned_not_sent(self):
        listener = _Listener(self.node, self.NAMESPACE)
        self.addCleanup(listener.close)

        response = _ground(self.node)

        self.assertTrue(response.success, response.message)
        self.assertFalse(response.dispatched)
        self.assertIn("auto_execute is off", response.message)
        self.assertNotIn("state", json.loads(response.plan_json))
        listener.spin_for(1.0)
        self.assertEqual(listener.received, [])


if __name__ == "__main__":
    unittest.main()
