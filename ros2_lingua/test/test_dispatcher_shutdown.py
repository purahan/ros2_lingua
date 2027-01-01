"""
Stopping the dispatcher in the middle of a plan must stop the robot too.

Runs dispatcher_node as its own process and the robot in this one, so only
the dispatcher gets the signal and the test sees what the robot was told.
"""

import json
import signal
import subprocess
import sys
import threading
import time

import pytest
import rclpy
from action_msgs.msg import GoalStatus
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from ros2_lingua.lingua_action_server import LinguaActionServer
from ros2_lingua_interfaces.action import ExecutePlan
from ros2_lingua_interfaces.msg import ExecutionStatus


class HoldingRobot(LinguaActionServer, Node):
    """Runs its one step until it is cancelled; ignores the cancel if stubborn."""

    def __init__(self):
        Node.__init__(self, "shutdown_test_robot")
        LinguaActionServer.__init__(self, ["hold"])
        self.stubborn = False
        self.release = threading.Event()
        self.started = threading.Event()
        self.cancelled = threading.Event()
        self.statuses = []
        self.create_subscription(
            ExecutionStatus,
            "lingua/execution_status",
            lambda msg: self.statuses.append(msg.status),
            10,
        )
        self.execute_client = ActionClient(self, ExecutePlan, "lingua/execute")

    async def execute_capability(self, capability_name, parameters, goal_handle):
        self.started.set()
        while not self.release.is_set():
            if goal_handle.is_cancel_requested:
                self.cancelled.set()
                if not self.stubborn:
                    return False, "cancelled", [], []
            time.sleep(0.02)
        return True, "released", [], []


@pytest.fixture
def robot():
    rclpy.init()
    node = HoldingRobot()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    yield node
    node.release.set()
    executor.shutdown(timeout_sec=3.0)
    thread.join(timeout=3.0)
    node.destroy_node()
    rclpy.shutdown()


@pytest.fixture
def dispatcher():
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from ros2_lingua.dispatcher_node import main; main()",
            *("--ros-args", "-p", "verify_plans:=false"),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    yield process
    if process.poll() is None:
        process.kill()
    process.communicate()


def _wait(future, timeout):
    deadline = time.monotonic() + timeout
    while not future.done():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)
    return future.result()


def _start_plan(robot):
    """Send a one-step plan and return the future of its result, once the step runs."""
    assert robot.execute_client.wait_for_server(timeout_sec=15.0)
    step = {
        "capability_name": "hold",
        "parameters": {},
        "rationale": "",
        "ros_action": "shutdown_test_robot/lingua",
    }
    plan = {"plan_id": "shutdown", "original_instruction": "hold", "feasible": True}
    goal = ExecutePlan.Goal(plan_json=json.dumps({**plan, "reason": "", "steps": [step]}))
    handle = _wait(robot.execute_client.send_goal_async(goal), 10.0)
    assert handle.accepted
    result = handle.get_result_async()
    assert robot.started.wait(10.0), "the step never started"
    return result


def _stop(process, signum=signal.SIGINT):
    """Signal the dispatcher; returns (seconds to exit, its output)."""
    started = time.monotonic()
    process.send_signal(signum)
    output, _ = process.communicate(timeout=15.0)
    return time.monotonic() - started, output


@pytest.mark.timeout(60)
@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_stopping_the_dispatcher_cancels_the_running_step(robot, dispatcher, signum):
    result = _start_plan(robot)

    seconds, output = _stop(dispatcher, signum)

    assert robot.cancelled.is_set(), f"the robot was never told to stop\n{output}"
    assert dispatcher.returncode == 0, output
    assert "Traceback" not in output
    assert seconds < 2.5, output
    # Whoever sent the plan hears how it ended
    response = _wait(result, 2.0)
    assert response.status == GoalStatus.STATUS_ABORTED
    assert response.result.message == "Dispatcher shutting down"
    assert robot.statuses[-1] == "CANCELLED"


@pytest.mark.timeout(60)
def test_a_robot_that_ignores_the_cancel_does_not_block_the_exit(robot, dispatcher):
    robot.stubborn = True
    _start_plan(robot)

    seconds, output = _stop(dispatcher)

    assert robot.cancelled.is_set(), output
    assert dispatcher.returncode == 0, output
    assert "may still be running" in output
    assert "Traceback" not in output
    # ros2 launch sends SIGTERM after 5 s
    assert seconds < 4.5, output
