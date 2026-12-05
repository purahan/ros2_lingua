"""The CLI shows the plan and asks before the robot moves (issue #38).

The CLI always grounds with plan_only, so the grounding node never runs the
plan by itself. It asks "Execute? [y/N]" (skipped with --yes) and only then
sends the plan to the lingua/execute action.
"""

import json

import pytest
import rclpy
from pytest import MonkeyPatch

from ros2_lingua_mock import cli

PLAN = {
    "plan_id": "plan-under-test",
    "feasible": True,
    "steps": [{"capability_name": "wave_hand", "parameters": {}, "rationale": "greet"}],
}


@pytest.fixture(scope="module")
def ros_context():
    if not rclpy.ok():
        rclpy.init()
    yield
    if rclpy.ok():
        rclpy.shutdown()


class FakeFuture:
    def __init__(self, value):
        self._value = value

    def result(self):
        return self._value

    def done(self):
        return True


class FakeGroundClient:
    def __init__(self):
        self.requests = []

    def wait_for_service(self, timeout_sec):
        return True

    def call_async(self, request):
        self.requests.append(request)
        response = cli.GroundInstruction.Response()
        response.success = True
        response.plan_json = json.dumps(PLAN)
        response.plan_id = PLAN["plan_id"]
        response.message = "Plan ready, not executed (plan_only was requested)."
        return FakeFuture(response)


class RejectedHandle:
    accepted = False


class FakeExecuteClient:
    def __init__(self):
        self.goals = []

    def wait_for_server(self, timeout_sec):
        return True

    def send_goal_async(self, goal):
        self.goals.append(goal)
        return FakeFuture(RejectedHandle())


def _cli(monkeypatch, answers=None, assume_yes=False):
    """A LinguaCLI with fake clients; answers are what the user types (None: no terminal)."""
    asked = []

    def fake_input(prompt):
        asked.append(prompt)
        if answers is None:
            raise EOFError
        return answers.pop(0)

    node = cli.LinguaCLI("wave", assume_yes=assume_yes, input_fn=fake_input)
    node._client = FakeGroundClient()
    node._execute_client = FakeExecuteClient()
    monkeypatch.setattr(cli.rclpy, "spin_until_future_complete", lambda *a, **k: None)
    return node, asked


@pytest.mark.parametrize("answer", ["y", "Y", "yes", " YES "])
def test_yes_runs_the_plan(ros_context, monkeypatch: MonkeyPatch, capsys, answer) -> None:
    node, asked = _cli(monkeypatch, answers=[answer])
    try:
        node.run()
    finally:
        node.destroy_node()

    assert node._client.requests[0].plan_only is True
    assert asked == ["❓  Execute? [y/N] "]
    goals = node._execute_client.goals
    assert len(goals) == 1
    assert json.loads(goals[0].plan_json) == PLAN
    assert node._plan_id == PLAN["plan_id"]
    # The fake dispatcher rejects the goal, which the CLI reports
    assert "did not accept" in capsys.readouterr().out


@pytest.mark.parametrize("answers", [[""], ["n"], ["no"], ["sure"], None])
def test_anything_else_does_not_run_it(ros_context, monkeypatch, capsys, answers) -> None:
    node, _ = _cli(monkeypatch, answers=answers)
    try:
        node.run()
    finally:
        node.destroy_node()

    assert node._execute_client.goals == []
    output = capsys.readouterr().out
    assert "wave_hand" in output  # the plan was shown
    assert "Not executed" in output


def test_assume_yes_does_not_ask(ros_context, monkeypatch: MonkeyPatch) -> None:
    node, asked = _cli(monkeypatch, answers=[], assume_yes=True)
    try:
        node.run()
    finally:
        node.destroy_node()

    assert asked == []
    assert len(node._execute_client.goals) == 1


def test_missing_dispatcher_is_reported(ros_context, monkeypatch: MonkeyPatch, capsys) -> None:
    node, _ = _cli(monkeypatch, assume_yes=True)
    node._execute_client.wait_for_server = lambda timeout_sec: False
    try:
        node.run()
    finally:
        node.destroy_node()

    assert node._execute_client.goals == []
    assert "Is the dispatcher running?" in capsys.readouterr().out
