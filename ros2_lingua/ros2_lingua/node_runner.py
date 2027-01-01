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
from collections.abc import Callable

import rclpy
from rclpy.executors import Executor, ExternalShutdownException
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions

_SIGNALS = (signal.SIGINT, signal.SIGTERM)


def run_node(
    make_node: Callable[[], Node],
    make_executor: Callable[[], Executor],
    args: list[str] | None = None,
    poll_sec: float = 0.1,
) -> None:
    """Create the node and executor, spin until a stop signal, then clean up."""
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
