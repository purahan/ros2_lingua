"""Tests for ros2_lingua.node_runner.run_node."""

import os
import signal
import time

import pytest
import rclpy
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Empty

from ros2_lingua import node_runner
from ros2_lingua.node_runner import run_node


class _SignalsItself(Node):
    """Sends a signal to its own process shortly after it starts spinning."""

    destroyed = False

    def __init__(self, signum):
        super().__init__("node_runner_test")
        self._signum = signum
        self.ticks = 0
        self.create_timer(0.05, self._tick)

    def _tick(self):
        self.ticks += 1
        if self.ticks == 3:
            os.kill(os.getpid(), self._signum)

    def destroy_node(self):
        type(self).destroyed = True
        super().destroy_node()


@pytest.fixture(autouse=True)
def _reset():
    _SignalsItself.destroyed = False
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    yield
    for sig, handler in before.items():
        assert signal.getsignal(sig) is handler, f"{sig.name} handler not restored"
    assert not rclpy.ok()


@pytest.mark.timeout(10)
@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("executor", [SingleThreadedExecutor, MultiThreadedExecutor])
def test_a_signal_stops_the_node_and_cleans_up(signum, executor):
    nodes = []

    def make_node():
        nodes.append(_SignalsItself(signum))
        return nodes[0]

    run_node(make_node, executor)

    assert nodes[0].ticks >= 3
    assert _SignalsItself.destroyed


@pytest.mark.timeout(10)
@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_a_signal_interrupts_a_slow_startup(signum):
    made = []

    def make_node():
        os.kill(os.getpid(), signum)
        time.sleep(5)  # e.g. waiting for the grounding node
        made.append("node")

    started = time.monotonic()
    run_node(make_node, SingleThreadedExecutor)

    assert made == []
    assert time.monotonic() - started < 2


@pytest.mark.timeout(10)
def test_a_running_callback_is_stopped_not_finished():
    """A robot must not finish a long motion after Ctrl-C."""
    finished = []

    class Busy(Node):
        def __init__(self):
            super().__init__("node_runner_busy_test")
            self._pub = self.create_publisher(Empty, "node_runner_busy", 1)
            self.create_timer(0.05, self._work)
            self._started = False

        def _work(self):
            if self._started:
                return
            self._started = True
            os.kill(os.getpid(), signal.SIGINT)
            for _ in range(50):
                time.sleep(0.1)
                self._pub.publish(Empty())  # fails once the context is closed
            finished.append(True)

    started = time.monotonic()
    run_node(Busy, MultiThreadedExecutor)

    assert finished == []
    assert time.monotonic() - started < 3


@pytest.mark.timeout(10)
def test_stop_node_runs_while_the_node_still_works():
    calls = []

    def stop_node(node):
        calls.append((rclpy.ok(), node.ticks))
        return len(calls) == 5

    run_node(lambda: _SignalsItself(signal.SIGINT), SingleThreadedExecutor, stop_node=stop_node)

    assert len(calls) == 5
    assert all(ok for ok, _ in calls)
    assert _SignalsItself.destroyed


@pytest.mark.timeout(10)
def test_stop_node_gets_limited_time(monkeypatch):
    monkeypatch.setattr(node_runner, "STOP_TIMEOUT_SEC", 0.2)
    started = time.monotonic()
    run_node(
        lambda: _SignalsItself(signal.SIGINT), SingleThreadedExecutor, stop_node=lambda node: False
    )
    assert time.monotonic() - started < 3
    assert _SignalsItself.destroyed


@pytest.mark.timeout(10)
def test_a_failing_node_constructor_still_shuts_rclpy_down():
    def make_node():
        raise RuntimeError("bad parameter")

    with pytest.raises(RuntimeError, match="bad parameter"):
        run_node(make_node, SingleThreadedExecutor)
