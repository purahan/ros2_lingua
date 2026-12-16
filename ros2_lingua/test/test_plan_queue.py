"""
Unit tests for ros2_lingua.dispatcher.plan_queue: the dispatcher's plan queue,
preemption, cancellation and time budget, with threads but no node (#106).
"""

import threading
import time

import pytest

from ros2_lingua.dispatcher.plan_queue import PlanJob, PlanQueue


def job(plan_id="p", goal_handle=None):
    return PlanJob(plan={"plan_id": plan_id, "steps": []}, goal_handle=goal_handle)


@pytest.fixture
def queue():
    q = PlanQueue()
    yield q
    if q.timer is not None:
        q.timer.cancel()


def start(queue, plan_id="p", goal_handle=None):
    """Submit a plan and make it the running one, as the worker does."""
    j = job(plan_id, goal_handle)
    queue.submit(j)
    assert queue.take_next(timeout=0) is j
    return j


class TestPlanJob:
    def test_finish(self):
        j = job("p1")
        assert j.plan_id == "p1"
        j.finish(False, "nope", 2)
        assert j.done.is_set()
        assert (j.success, j.message, j.failed_step_index) == (False, "nope", 2)

    def test_finish_completes_the_future(self):
        class FakeFuture:
            result = None

            def set_result(self, value):
                self.result = value

        j = job()
        j.finished = FakeFuture()
        j.finish(True, "Plan completed")
        assert j.finished.result is True


class TestSubmitAndTake:
    def test_take_nothing(self, queue):
        assert queue.take_next(timeout=0) is None

    def test_take_next(self, queue):
        j = job()
        assert queue.submit(j) == (None, False)
        assert queue.ready.is_set()
        assert queue.take_next(timeout=0) is j
        assert queue.active is j
        assert queue.plan_active
        assert queue.pending is None
        assert not queue.ready.is_set()

    def test_newest_waiting_plan_wins(self, queue):
        first, second = job("a"), job("b")
        queue.submit(first)
        replaced, preempted = queue.submit(second)
        assert replaced is first
        assert not preempted
        # The replaced plan is left for the caller to finish
        assert not first.done.is_set()
        assert queue.take_next(timeout=0) is second

    def test_new_plan_cancels_the_running_one(self, queue):
        start(queue, "a")
        replaced, preempted = queue.submit(job("b"))
        assert replaced is None
        assert preempted
        assert queue.cancel_event.is_set()
        assert queue.cancel_state() == ("Preempted by plan b", False)

    def test_taking_a_plan_resets_the_cancel_state(self, queue):
        start(queue, "a")
        queue.submit(job("b"))
        queue.finish_active()
        queue.take_next(timeout=0)
        assert not queue.cancel_event.is_set()
        assert queue.cancel_state() == ("Cancelled", False)

    def test_finish_active(self, queue):
        start(queue)
        queue.finish_active()
        assert queue.active is None
        assert not queue.plan_active

    def test_take_waits_for_a_plan(self, queue):
        j = job()
        threading.Timer(0.05, queue.submit, args=(j,)).start()
        assert queue.take_next(timeout=2.0) is j


class TestCancel:
    def test_cancel_all_running_and_waiting(self, queue):
        start(queue, "a")
        waiting = job("b")
        queue.pending = waiting
        assert queue.cancel_all("Cancelled via lingua/cancel") is waiting
        assert queue.pending is None
        assert queue.cancel_event.is_set()
        assert queue.cancel_state() == ("Cancelled via lingua/cancel", False)

    def test_cancel_all_with_nothing_running_sets_no_cancel(self, queue):
        waiting = job()
        queue.submit(waiting)
        assert queue.cancel_all("stop") is waiting
        assert not queue.cancel_event.is_set()

    def test_cancel_waiting_goal(self, queue):
        handle = object()
        start(queue, "running", goal_handle=object())
        waiting = job("waiting", goal_handle=handle)
        queue.submit(waiting)
        queue.cancel_event.clear()
        assert queue.cancel_goal(handle, "Goal cancelled") is waiting
        assert queue.pending is None
        # The running plan belongs to another goal: untouched
        assert not queue.cancel_event.is_set()

    def test_cancel_running_goal(self, queue):
        handle = object()
        start(queue, goal_handle=handle)
        assert queue.cancel_goal(handle, "Goal cancelled") is None
        assert queue.cancel_state() == ("Goal cancelled", False)

    def test_cancel_other_goal(self, queue):
        start(queue, goal_handle=object())
        assert queue.cancel_goal(object(), "Goal cancelled") is None
        assert not queue.cancel_event.is_set()

    def test_latest_reason_wins(self, queue):
        start(queue, "a")
        queue.submit(job("b"))
        queue.cancel_all("Cancelled via lingua/cancel")
        assert queue.cancel_state()[0] == "Cancelled via lingua/cancel"


class TestShutdown:
    def test_shutdown(self, queue):
        start(queue, "a")
        waiting = job("b")
        queue.pending = waiting
        assert queue.shutdown("Dispatcher shutting down") is waiting
        assert queue.shutdown_event.is_set()
        assert queue.ready.is_set()
        assert queue.cancel_state() == ("Dispatcher shutting down", False)

    def test_plan_taken_while_shutting_down_is_finished(self, queue):
        late = job()
        queue.submit(late)
        queue.shutdown_event.set()
        assert queue.take_next(timeout=0) is None
        assert late.done.is_set()
        assert (late.success, late.message) == (False, "Dispatcher shutting down")


class TestTimeBudget:
    def test_no_budget(self, queue):
        start(queue)
        queue.start_clock(0, lambda j: None)
        assert queue.timer is None

    def test_budget_fires_with_its_plan(self, queue):
        running = start(queue)
        fired = []
        done = threading.Event()

        def on_expired(j):
            fired.append(j)
            done.set()

        queue.start_clock(0.05, on_expired)
        assert queue.timer is not None
        assert done.wait(2.0)
        assert fired == [running]

    def test_finish_active_stops_the_budget(self, queue):
        start(queue)
        fired = []
        queue.start_clock(0.1, fired.append)
        queue.finish_active()
        assert queue.timer is None
        time.sleep(0.2)
        assert fired == []

    def test_time_out_cancels_the_running_plan(self, queue):
        running = start(queue)
        assert queue.time_out(running, "Plan exceeded max_plan_duration_sec (1 s)")
        assert queue.cancel_event.is_set()
        assert queue.cancel_state() == ("Plan exceeded max_plan_duration_sec (1 s)", True)

    def test_time_out_of_a_finished_plan_does_nothing(self, queue):
        old = start(queue, "old")
        queue.finish_active()
        start(queue, "new")
        assert not queue.time_out(old, "late timer")
        assert not queue.cancel_event.is_set()

    def test_time_out_after_another_cancel_does_nothing(self, queue):
        running = start(queue)
        queue.cancel_all("Cancelled via lingua/cancel")
        assert not queue.time_out(running, "timer")
        assert queue.cancel_state() == ("Cancelled via lingua/cancel", False)

    def test_time_out_with_no_job(self, queue):
        start(queue)
        assert not queue.time_out(None, "timer")

    def test_resume_after_timeout(self, queue):
        running = start(queue)
        queue.time_out(running, "timer")
        assert queue.resume_after_timeout()
        assert not queue.cancel_event.is_set()

    def test_no_resume_when_something_else_cancelled_since(self, queue):
        running = start(queue, "a")
        queue.time_out(running, "timer")
        queue.submit(job("b"))  # a newer plan replaces the timeout as the reason
        assert not queue.resume_after_timeout()
        assert queue.cancel_event.is_set()


class TestConcurrentSubmits:
    def test_every_plan_finishes_or_runs(self, queue):
        """Many threads submitting at once: one plan is left waiting, the rest are replaced."""
        jobs = [job(str(i)) for i in range(50)]
        replaced = []
        lock = threading.Lock()

        def submit(j):
            r, _ = queue.submit(j)
            if r is not None:
                with lock:
                    replaced.append(r)

        threads = [threading.Thread(target=submit, args=(j,)) for j in jobs]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        remaining = queue.take_next(timeout=0)
        assert remaining is not None
        assert sorted([remaining, *replaced], key=lambda j: int(j.plan_id)) == jobs
