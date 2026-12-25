"""
The dispatcher's plan queue: which plan runs next, stopping the running one,
and its time budget. Threading only, no ROS node.

The rules:
- One plan runs at a time, on the dispatcher's worker thread.
- The newest plan wins: a submitted plan replaces any plan still waiting
  (which finishes as preempted) and cancels the running one.
- A cancel says why; the latest reason wins.
- A plan's time budget is tied to that plan, so a finished plan's timer
  can never cancel the next one.

ROS callbacks call submit(), cancel_all(), cancel_goal() and shutdown();
the worker calls take_next() and finish_active(). Everything that reads or
changes the queue takes the lock, except the events, which are thread-safe.
"""

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class PlanJob:
    """A plan waiting for, or in, execution, and its outcome once finished."""

    plan: dict
    goal_handle: Any = None  # set when the plan came from lingua/execute
    finished: Any = None  # an rclpy Future completed by finish(), for lingua/execute to await
    done: threading.Event = field(default_factory=threading.Event)
    success: bool = False
    message: str = ""
    failed_step_index: int = -1
    error_code: str = ""  # set when the plan is rejected or times out

    @property
    def plan_id(self) -> str:
        return self.plan["plan_id"]

    def finish(self, success: bool, message: str, failed_step_index: int = -1) -> None:
        self.success = success
        self.message = message
        self.failed_step_index = failed_step_index
        self.done.set()
        if self.finished is not None:
            self.finished.set_result(True)


class PlanQueue:
    """
    The newest plan not yet started (pending), the running one (active), and
    the request to stop it.

    cancel_event is set to stop the running plan, with cancel_reason saying
    why, and timed_out True when the reason is the time budget running out.
    ready is set when a plan is waiting; shutdown_event when the dispatcher
    is shutting down.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.pending: PlanJob | None = None
        self.active: PlanJob | None = None
        self.plan_active = False
        self.cancel_reason = ""
        self.timed_out = False
        # Fires when the running plan's time budget runs out (worker thread only)
        self.timer: threading.Timer | None = None
        self.ready = threading.Event()
        self.cancel_event = threading.Event()
        self.shutdown_event = threading.Event()

    # ------------------------------------------------------------------
    # From ROS callbacks
    # ------------------------------------------------------------------

    def submit(self, job: PlanJob) -> tuple[PlanJob | None, bool]:
        """
        Queue a plan to run next, cancelling the running plan.

        Returns (replaced, preempted): the plan it replaced in the queue
        (not finished yet: the caller finishes it), and whether a running
        plan was cancelled.
        """
        with self.lock:
            replaced, self.pending = self.pending, job
            preempted = self.plan_active
            if preempted:
                self._request_cancel(f"Preempted by plan {job.plan_id}")
        self.ready.set()
        return replaced, preempted

    def cancel_all(self, reason: str) -> PlanJob | None:
        """
        Cancel the running plan, if any, and drop the waiting one. Returns
        the dropped plan (not finished yet: the caller finishes it).
        """
        with self.lock:
            pending, self.pending = self.pending, None
            if self.plan_active:
                self._request_cancel(reason)
        return pending

    def cancel_goal(self, goal_handle: Any, reason: str) -> PlanJob | None:
        """
        Stop the plan of one lingua/execute goal: drop it if it is waiting
        (returned, not finished yet), cancel it if it is running.
        """
        with self.lock:
            pending = None
            if self.pending is not None and self.pending.goal_handle is goal_handle:
                pending, self.pending = self.pending, None
            elif self.active is not None and self.active.goal_handle is goal_handle:
                self._request_cancel(reason)
        return pending

    def shutdown(self, reason: str) -> PlanJob | None:
        """
        Stop for good: cancel the running plan, drop the waiting one
        (returned, not finished yet) and wake the worker so it exits.
        """
        self.shutdown_event.set()
        with self.lock:
            pending, self.pending = self.pending, None
            self._request_cancel(reason)
        self.ready.set()
        return pending

    # ------------------------------------------------------------------
    # From the worker thread
    # ------------------------------------------------------------------

    def take_next(self, timeout: float = 0.2) -> PlanJob | None:
        """
        Wait up to timeout for a plan and make it the running one, with a
        fresh cancel state. Returns None if there is none, or if shutting
        down (a plan taken then is finished as cancelled).
        """
        if not self.ready.wait(timeout=timeout):
            return None
        with self.lock:
            job = self.pending
            self.pending = None
            self.ready.clear()
            if job is None:
                return None
            if self.shutdown_event.is_set():
                job.finish(False, "Dispatcher shutting down")
                return None
            self.cancel_event.clear()
            self.cancel_reason = ""
            self.timed_out = False
            self.plan_active = True
            self.active = job
        return job

    def finish_active(self) -> None:
        """The running plan has ended: stop its time budget and clear it."""
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        with self.lock:
            self.plan_active = False
            self.active = None

    def start_clock(self, duration: float, on_expired: Callable[[PlanJob | None], None]) -> None:
        """
        Start the running plan's time budget: after duration seconds,
        on_expired(job) is called on a timer thread with the plan it was
        started for. Does nothing if duration is 0 or less.
        """
        if duration <= 0:
            return
        timer = threading.Timer(duration, on_expired, args=(self.active,))
        timer.daemon = True
        self.timer = timer
        timer.start()

    def time_out(self, job: PlanJob | None, reason: str) -> bool:
        """
        Cancel job because its time budget ran out, if it is still the
        running plan and nothing has cancelled it yet. Returns True if it
        was cancelled.
        """
        with self.lock:
            if job is None or self.active is not job or self.cancel_event.is_set():
                return False
            self._request_cancel(reason, timed_out=True)
        return True

    def cancel_state(self) -> tuple[str, bool]:
        """Why the running plan was cancelled ("Cancelled" if no reason), and whether it timed out."""
        with self.lock:
            return self.cancel_reason or "Cancelled", self.timed_out

    def resume_after_timeout(self) -> bool:
        """
        Clear the cancel so the safe fallback can run after a timeout, but
        only if the timeout is still the reason (a newer plan or a cancel
        since then wins). Returns True if cleared.
        """
        with self.lock:
            if not self.timed_out:
                return False
            self.cancel_event.clear()
            return True

    # ------------------------------------------------------------------

    def _request_cancel(self, reason: str, timed_out: bool = False) -> None:
        """Stop the running plan; the latest reason wins. Call with the lock held."""
        self.cancel_reason = reason
        self.timed_out = timed_out
        self.cancel_event.set()
