"""
ros2_lingua.node_runner
-----------------------
Run a node until SIGINT or SIGTERM, then shut it down in order.

rclpy's own signal handling shuts the context down from a background thread,
then wakes the executors through a list of guard conditions that it reads
without a lock. If the main thread is already cleaning up, the list is freed
while that thread reads it and the process segfaults. A busy executor can also
trip over the closed context and raise. Here rclpy handles no signals: the
main thread leaves the spin loop, closes the context and then cleans up.
"""

from __future__ import annotations

import signal
import threading
import time
from collections.abc import Callable

import rclpy
from rclpy.executors import Executor, ExternalShutdownException
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions

_SIGNALS = (signal.SIGINT, signal.SIGTERM)

# How long a node may take to stop its work after a signal. ros2 launch sends
# SIGTERM 5 s after SIGINT, so stay well below that.
STOP_TIMEOUT_SEC = 3.0


def run_node(
    make_node: Callable[[], Node],
    make_executor: Callable[[], Executor],
    args: list[str] | None = None,
    poll_sec: float = 0.1,
    stop_node: Callable[[Node], bool] | None = None,
) -> None:
    """
    Create the node and executor, spin until a stop signal, then clean up.

    stop_node(node), if given, runs after the signal while the node still
    works, e.g. to cancel a goal. It must not block: it is called after every
    spin until it returns True, or for at most STOP_TIMEOUT_SEC.
    """
    stop = threading.Event()
    starting = True

    def _request_stop(signum, frame):
        stop.set()
        if starting:
            # A constructor may wait for other nodes; don't make the user wait too
            raise KeyboardInterrupt

    previous = {sig: signal.getsignal(sig) for sig in _SIGNALS}
    node = None
    executor = None
    try:
        for sig in _SIGNALS:
            signal.signal(sig, _request_stop)
        rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
        node = make_node()
        executor = make_executor()
        executor.add_node(node)
        starting = False
        while not stop.is_set() and rclpy.ok():
            executor.spin_once(timeout_sec=poll_sec)
        # A second signal changes nothing here: with ros2 launch, one Ctrl-C
        # reaches the node twice (from the terminal and from launch)
        if stop_node is not None:
            deadline = time.monotonic() + STOP_TIMEOUT_SEC
            while rclpy.ok() and not stop_node(node) and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=0.02)
            # Let the last replies and status messages go out
            deadline = time.monotonic() + 0.1
            while rclpy.ok() and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=0.02)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        starting = False  # a second signal must not interrupt the cleanup
        # Close only the underlying context first, as rclpy does on a signal:
        # handlers that are still running fail on their next ROS call instead of
        # finishing their work. rclpy.shutdown() would also destroy the node.
        if rclpy.ok():
            rclpy.get_default_context().handle.shutdown()
        if executor is not None:
            executor.shutdown()
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
