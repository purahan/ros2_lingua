"""
Unit tests for ros2_lingua.dispatcher.robot_calls: how the dispatcher waits
for the robot, cancels goals it gives up on, and picks a dispatch level (#106).

The mixin runs on a stand-in for the node, with fake action and service
clients whose futures the test completes, so no ROS graph is needed.
"""

import json
import threading
import time
import types

import pytest
from action_msgs.msg import GoalStatus
from rclpy.task import Future

from ros2_lingua.dispatch_config import DispatchConfig
from ros2_lingua.dispatcher import robot_calls
from ros2_lingua.dispatcher.robot_calls import (
    CANCELLED,
    DONE,
    TIMED_OUT,
    RobotCallsMixin,
)

# --- Stand-ins -------------------------------------------------------------


class Logger:
    def __init__(self):
        self.lines = []

    def info(self, msg):
        self.lines.append(("info", msg))

    def warn(self, msg):
        self.lines.append(("warn", msg))

    warning = warn

    def error(self, msg):
        self.lines.append(("error", msg))

    def text(self, level):
        return "\n".join(m for lv, m in self.lines if lv == level)


def done_future(result=None):
    f = Future()
    f.set_result(result)
    return f


class GoalHandle:
    def __init__(self, accepted=True, result=None, stops=True):
        self.accepted = accepted
        self.result_future = Future() if result is None else done_future(result)
        self.cancel_requests = 0
        self._stops = stops

    def get_result_async(self):
        return self.result_future

    def cancel_goal_async(self):
        self.cancel_requests += 1
        if self._stops and not self.result_future.done():
            self.result_future.set_result(None)
        return done_future(object())


class ActionClient:
    """A fake rclpy ActionClient. send_future is what send_goal_async returns."""

    def __init__(self, available=True, send_future=None):
        self.available = available
        self.send_future = send_future if send_future is not None else Future()
        self.goals = []

    def wait_for_server(self, timeout_sec=None):
        return self.available

    def send_goal_async(self, goal):
        self.goals.append(goal)
        return self.send_future


class ServiceClient:
    """A fake rclpy Client. future is what call_async returns."""

    def __init__(self, available=True, future=None):
        self.available = available
        self.future = future if future is not None else Future()
        self.requests = []
        self.removed = []

    def wait_for_service(self, timeout_sec=None):
        return self.available

    def call_async(self, request):
        self.requests.append(request)
        return self.future

    def remove_pending_request(self, future):
        self.removed.append(future)


class Host(RobotCallsMixin):
    """What the mixin needs from DispatcherNode, and nothing else."""

    def __init__(self, capabilities=None, dispatch_config=None, demo=False):
        self._logger = Logger()
        self._callback_group = None
        self._cancel_event = threading.Event()
        self._shutdown_event = threading.Event()
        self._action_clients = {}
        self._service_clients = {}
        self._step_timeout = 1.0
        self._allow_demo_mode = demo
        self._dispatch_config = dispatch_config
        self._capabilities = capabilities or {}
        self.state_updates = []

    def get_logger(self):
        return self._logger

    def create_client(self, *args, **kwargs):
        raise AssertionError("tests put the client in _service_clients first")

    def _lookup_capability(self, name):
        return self._capabilities.get(name)

    def _update_state(self, set_tokens, clear_tokens):
        self.state_updates.append((set_tokens, clear_tokens))


def lingua_result(success=True, message="", state_set=(), state_clear=()):
    return types.SimpleNamespace(
        success=success,
        message=message,
        state_set=list(state_set),
        state_clear=list(state_clear),
    )


def get_result_response(result, status=GoalStatus.STATUS_SUCCEEDED):
    return types.SimpleNamespace(result=result, status=status)


@pytest.fixture
def host():
    return Host()


# --- _wait_for_future --------------------------------------------------------


class TestWaitForFuture:
    def test_done(self, host):
        assert host._wait_for_future(done_future(1), 1.0) == DONE

    def test_completed_by_another_thread(self, host):
        f = Future()
        threading.Timer(0.05, f.set_result, args=(1,)).start()
        assert host._wait_for_future(f, 2.0) == DONE

    def test_timed_out(self, host):
        assert host._wait_for_future(Future(), 0.05) == TIMED_OUT

    def test_cancelled(self, host):
        host._cancel_event.set()
        assert host._wait_for_future(Future(), 2.0, cancellable=True) == CANCELLED

    def test_cancel_ignored_unless_cancellable(self, host):
        host._cancel_event.set()
        assert host._wait_for_future(Future(), 0.05) == TIMED_OUT

    def test_done_wins_over_cancel(self, host):
        host._cancel_event.set()
        assert host._wait_for_future(done_future(1), 1.0, cancellable=True) == DONE

    def test_matches_remote_grounding(self):
        # remote_grounding.py compares the outcome with the literal "done"
        assert DONE == "done"


# --- _run_goal ---------------------------------------------------------------


class TestRunGoal:
    def test_returns_the_result(self, host):
        response = get_result_response(lingua_result())
        client = ActionClient(send_future=done_future(GoalHandle(result=response)))
        assert host._run_goal(client, "goal", 1.0, "robot/lingua") is response
        assert client.goals == ["goal"]

    def test_rejected(self, host):
        client = ActionClient(send_future=done_future(GoalHandle(accepted=False)))
        assert host._run_goal(client, "goal", 1.0, "robot/lingua") is None
        assert "rejected" in host.get_logger().text("error")

    def test_no_goal_handle(self, host):
        client = ActionClient(send_future=done_future(None))
        assert host._run_goal(client, "goal", 1.0, "robot/lingua") is None

    def test_result_timeout_cancels_the_goal(self, host):
        handle = GoalHandle()
        client = ActionClient(send_future=done_future(handle))
        assert host._run_goal(client, "goal", 0.05, "robot/lingua") is None
        assert handle.cancel_requests == 1
        assert "timed out" in host.get_logger().text("error")

    def test_plan_cancel_cancels_the_goal(self, host):
        handle = GoalHandle()
        client = ActionClient(send_future=done_future(handle))
        host._cancel_event.set()
        assert host._run_goal(client, "goal", 2.0, "robot/lingua") is None
        assert handle.cancel_requests == 1
        assert "Cancelling goal" in host.get_logger().text("warn")

    def test_goal_that_does_not_stop_is_reported(self, host, monkeypatch):
        monkeypatch.setattr(robot_calls, "CANCEL_TIMEOUT_SEC", 0.05)
        handle = GoalHandle(stops=False)
        client = ActionClient(send_future=done_future(handle))
        assert host._run_goal(client, "goal", 0.05, "robot/lingua") is None
        assert "may still be running" in host.get_logger().text("error")

    def test_goal_accepted_after_timeout_is_cancelled(self, host):
        client = ActionClient()
        assert host._run_goal(client, "goal", 0.05, "robot/lingua") is None
        assert "did not respond" in host.get_logger().text("error")
        late = GoalHandle()
        client.send_future.set_result(late)
        assert late.cancel_requests == 1

    def test_goal_rejected_after_timeout_is_left_alone(self, host):
        client = ActionClient()
        host._run_goal(client, "goal", 0.05, "robot/lingua")
        late = GoalHandle(accepted=False)
        client.send_future.set_result(late)
        assert late.cancel_requests == 0

    def test_goal_accepted_during_shutdown_is_cancelled_before_returning(self, host):
        client = ActionClient()
        host._cancel_event.set()
        host._shutdown_event.set()
        handle = GoalHandle()
        accept = threading.Timer(0.1, client.send_future.set_result, args=(handle,))
        accept.start()
        assert host._run_goal(client, "goal", 2.0, "robot/lingua") is None
        assert handle.cancel_requests == 1

    def test_shutdown_waits_less_for_the_goal_to_stop(self, host, monkeypatch):
        monkeypatch.setattr(robot_calls, "SHUTDOWN_CANCEL_TIMEOUT_SEC", 0.05)
        client = ActionClient(send_future=done_future(GoalHandle(stops=False)))
        host._cancel_event.set()
        host._shutdown_event.set()
        started = time.monotonic()
        assert host._run_goal(client, "goal", 2.0, "robot/lingua") is None
        assert time.monotonic() - started < 1.0
        assert "may still be running" in host.get_logger().text("error")


# --- _call_service_once ------------------------------------------------------


class TestCallServiceOnce:
    def test_returns_the_response(self, host):
        client = ServiceClient(future=done_future("response"))
        assert host._call_service_once(client, "req", 1.0, "robot/srv") == "response"
        assert client.removed == []

    def test_timeout_abandons_the_request(self, host):
        client = ServiceClient()
        assert host._call_service_once(client, "req", 0.05, "robot/srv") is None
        assert client.removed == [client.future]
        assert "timed out" in host.get_logger().text("error")

    def test_plan_cancel_abandons_the_request(self, host):
        client = ServiceClient()
        host._cancel_event.set()
        assert host._call_service_once(client, "req", 2.0, "robot/srv") is None
        assert client.removed == [client.future]
        assert host.get_logger().text("error") == ""


# --- Level 1: LinguaAction / LinguaService -----------------------------------


class TestLinguaAction:
    def test_sends_the_goal_and_applies_state(self, host):
        result = lingua_result(state_set=["at(table)"], state_clear=["at(dock)"])
        handle = GoalHandle(result=get_result_response(result))
        client = ActionClient(send_future=done_future(handle))
        host._action_clients["robot/lingua"] = client

        assert host._call_action("robot/lingua", "navigate", {"where": "table"})
        goal = client.goals[0]
        assert goal.capability_name == "navigate"
        assert json.loads(goal.parameters_json) == {"where": "table"}
        assert host.state_updates == [(["at(table)"], ["at(dock)"])]

    def test_failure_is_logged(self, host):
        handle = GoalHandle(result=get_result_response(lingua_result(False, "blocked")))
        host._action_clients["robot/lingua"] = ActionClient(send_future=done_future(handle))
        assert not host._call_action("robot/lingua", "navigate", {})
        assert "blocked" in host.get_logger().text("error")
        assert host.state_updates == []

    def test_no_server_falls_back_to_level_3(self, host):
        host._action_clients["robot/lingua"] = ActionClient(available=False)
        assert not host._call_action("robot/lingua", "navigate", {})
        assert "is not available" in host.get_logger().text("error")

    def test_nothing_is_sent_once_the_plan_is_cancelled(self, host):
        """The cancel came while waiting for the server to appear."""
        client = host._action_clients["robot/lingua"] = ActionClient()
        host._cancel_event.set()
        assert not host._call_action("robot/lingua", "navigate", {})
        assert client.goals == []


class TestLinguaService:
    def test_sends_the_request_and_applies_state(self, host):
        client = ServiceClient(future=done_future(lingua_result(state_set=["spoken"])))
        host._service_clients["robot/say"] = client

        assert host._call_service("robot/say", "say", {"message": "hi"})
        request = client.requests[0]
        assert request.capability_name == "say"
        assert json.loads(request.parameters_json) == {"message": "hi"}
        assert host.state_updates == [(["spoken"], [])]

    def test_failure(self, host):
        host._service_clients["robot/say"] = ServiceClient(future=done_future(lingua_result(False)))
        assert not host._call_service("robot/say", "say", {})

    def test_no_server_falls_back_to_level_3(self, host):
        host._service_clients["robot/say"] = ServiceClient(available=False)
        assert not host._call_service("robot/say", "say", {})
        assert "is not available" in host.get_logger().text("error")

    def test_nothing_is_sent_once_the_plan_is_cancelled(self, host):
        """A service call can't be cancelled, so it must not go out at all."""
        client = host._service_clients["robot/say"] = ServiceClient()
        host._cancel_event.set()
        assert not host._call_service("robot/say", "say", {})
        assert client.requests == []


# --- Level 3 and demo mode ---------------------------------------------------


class TestLevel3:
    def test_action_fails_by_default(self, host):
        assert not host._call_action_typed("robot/lingua", "navigate", {})

    def test_service_fails_by_default(self, host):
        assert not host._call_service_typed("robot/say", "say", {})

    def test_demo_mode_simulates(self):
        host = Host(demo=True)
        assert host._call_action_typed("robot/lingua", "navigate", {})
        assert host._call_service_typed("robot/say", "say", {})
        assert "[DEMO]" in host.get_logger().text("warn")

    def test_subclass_override_and_super(self):
        class Robot(Host):
            def _call_action_typed(self, action_name, cap_name, params):
                if cap_name == "wave":
                    return True
                return super()._call_action_typed(action_name, cap_name, params)

        robot = Robot()
        robot._action_clients["robot/lingua"] = ActionClient(available=False)
        assert robot._call_action("robot/lingua", "wave", {})
        assert not robot._call_action("robot/lingua", "navigate", {})


# --- Level 2: DispatchConfig -------------------------------------------------


class FakeType:
    """Stands in for a typed action or service class (only __name__ is used)."""


def action_config(goal_adapter=lambda params: ("goal", params), **kwargs):
    return DispatchConfig().register_action(
        "dock", FakeType, "robot/dock", goal_adapter=goal_adapter, **kwargs
    )


def service_config(request_adapter=lambda params: ("req", params), **kwargs):
    return DispatchConfig().register_service(
        "beep", FakeType, "robot/beep", request_adapter=request_adapter, **kwargs
    )


class TestDispatchConfig:
    def test_typed_action_succeeds_on_succeeded_status(self):
        host = Host(dispatch_config=action_config())
        handle = GoalHandle(result=get_result_response("r"))
        client = ActionClient(send_future=done_future(handle))
        host._action_clients["robot/dock::FakeType"] = client

        assert host._dispatch_step("dock", {"x": 1}) == (True, [], [])
        assert client.goals == [("goal", {"x": 1})]

    def test_typed_action_fails_on_other_status(self):
        host = Host(dispatch_config=action_config())
        response = get_result_response("r", status=GoalStatus.STATUS_ABORTED)
        host._action_clients["robot/dock::FakeType"] = ActionClient(
            send_future=done_future(GoalHandle(result=response))
        )
        assert host._dispatch_step("dock", {}) == (False, [], [])

    def test_typed_action_result_checker(self):
        host = Host(dispatch_config=action_config(result_checker=lambda r: r == "ok"))
        response = get_result_response("ok", status=GoalStatus.STATUS_ABORTED)
        host._action_clients["robot/dock::FakeType"] = ActionClient(
            send_future=done_future(GoalHandle(result=response))
        )
        assert host._dispatch_step("dock", {}) == (True, [], [])

    def test_typed_action_server_unavailable(self):
        host = Host(dispatch_config=action_config())
        host._action_clients["robot/dock::FakeType"] = ActionClient(available=False)
        assert host._dispatch_step("dock", {}) == (False, [], [])
        assert "not available" in host.get_logger().text("error")

    def test_goal_adapter_error(self):
        def broken(params):
            raise KeyError("x")

        host = Host(dispatch_config=action_config(goal_adapter=broken))
        client = ActionClient()
        host._action_clients["robot/dock::FakeType"] = client
        assert host._dispatch_step("dock", {}) == (False, [], [])
        assert "goal_adapter" in host.get_logger().text("error")
        assert client.goals == []

    def test_typed_service(self):
        host = Host(dispatch_config=service_config())
        client = ServiceClient(future=done_future("resp"))
        host._service_clients["robot/beep::FakeType"] = client
        assert host._dispatch_step("beep", {"n": 2}) == (True, [], [])
        assert client.requests == [("req", {"n": 2})]

    def test_typed_service_result_checker(self):
        host = Host(dispatch_config=service_config(result_checker=lambda r: r == "ok"))
        host._service_clients["robot/beep::FakeType"] = ServiceClient(future=done_future("no"))
        assert host._dispatch_step("beep", {}) == (False, [], [])

    def test_request_adapter_error(self):
        def broken(params):
            raise ValueError("bad")

        host = Host(dispatch_config=service_config(request_adapter=broken))
        host._service_clients["robot/beep::FakeType"] = ServiceClient()
        assert host._dispatch_step("beep", {}) == (False, [], [])
        assert "request_adapter" in host.get_logger().text("error")

    def test_typed_service_unavailable(self):
        host = Host(dispatch_config=service_config())
        host._service_clients["robot/beep::FakeType"] = ServiceClient(available=False)
        assert host._dispatch_step("beep", {}) == (False, [], [])


# --- _dispatch_step routing --------------------------------------------------


class TestDispatchStep:
    def test_config_wins_over_the_capability_route(self):
        host = Host(
            capabilities={"dock": {"ros_action": "robot/lingua"}},
            dispatch_config=action_config(),
        )
        host._action_clients["robot/dock::FakeType"] = ActionClient(available=False)
        lingua = ActionClient()
        host._action_clients["robot/lingua"] = lingua
        host._dispatch_step("dock", {})
        assert lingua.goals == []

    def test_unknown_capability(self, host):
        assert host._dispatch_step("fly", {}) == (False, [], [])
        assert "neither routed by the plan nor in the cache" in host.get_logger().text("error")

    def test_no_route(self):
        host = Host(capabilities={"wave": {}})
        assert host._dispatch_step("wave", {}) == (False, [], [])
        assert "no ros_action or ros_service" in host.get_logger().text("error")

    def test_action_route(self):
        host = Host(capabilities={"wave": {"ros_action": "robot/lingua"}})
        handle = GoalHandle(result=get_result_response(lingua_result()))
        host._action_clients["robot/lingua"] = ActionClient(send_future=done_future(handle))
        assert host._dispatch_step("wave", {}) == (True, [], [])

    def test_service_route(self):
        host = Host(capabilities={"say": {"ros_service": "robot/say"}})
        host._service_clients["robot/say"] = ServiceClient(future=done_future(lingua_result()))
        assert host._dispatch_step("say", {}) == (True, [], [])

    def test_action_route_wins_over_service(self):
        host = Host(capabilities={"x": {"ros_action": "robot/lingua", "ros_service": "robot/x"}})
        handle = GoalHandle(result=get_result_response(lingua_result()))
        host._action_clients["robot/lingua"] = ActionClient(send_future=done_future(handle))
        service = ServiceClient()
        host._service_clients["robot/x"] = service
        assert host._dispatch_step("x", {}) == (True, [], [])
        assert service.requests == []
