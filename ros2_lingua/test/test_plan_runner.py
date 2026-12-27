"""
Unit tests for ros2_lingua.dispatcher.plan_runner: running a whole plan,
recovery, cancellation and the time budget (#106).

The mixin runs on a stand-in for the node with a real PlanQueue. Steps run
through a scripted _dispatch_step instead of the robot, so no ROS graph is
needed.
"""

import threading
import types

import pytest

from ros2_lingua.dispatcher.plan_check import step_effects
from ros2_lingua.dispatcher.plan_queue import PlanJob, PlanQueue
from ros2_lingua.dispatcher.plan_runner import PlanRunnerMixin
from ros2_lingua_core import ErrorCode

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


def decision(strategy, steps=(), reason=""):
    return types.SimpleNamespace(
        strategy=strategy, new_plan=types.SimpleNamespace(steps=list(steps)), reason=reason
    )


class RecoveryPlanner:
    """Returns the scripted decisions in order, and records what it was told."""

    def __init__(self, *decisions, safe_fallback="", safe_fallback_params=None):
        self.config = types.SimpleNamespace(
            safe_fallback=safe_fallback, safe_fallback_params=safe_fallback_params or {}
        )
        self.decisions = list(decisions)
        self.calls = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def on_step_failed(self, **kwargs):
        self.calls.append(kwargs)
        return self.decisions.pop(0)


class Host(PlanRunnerMixin):
    """What the mixin needs from DispatcherNode, and nothing else."""

    def __init__(self, results=None, recovery_planner=None, max_plan_duration=0.0):
        self._logger = Logger()
        self.remote_grounding = types.SimpleNamespace(failed_step=None)
        self._plans = PlanQueue()
        self._cancel_event = self._plans.cancel_event
        self._shutdown_event = self._plans.shutdown_event
        self._max_plan_duration = max_plan_duration
        self._recovery_planner = recovery_planner
        self._plan_state = set()
        self._plan_cleared = set()
        self._plan_routes = {}
        # capability -> list of results (True/False or a callable run during the step)
        self.results = {k: list(v) for k, v in (results or {}).items()}
        self.dispatched = []
        self.statuses = []
        self.state_updates = []
        self.loaded_routes = []
        self.check_problem = {}  # call number -> problem tuple
        self.checks = []

    @property
    def _active_job(self):
        return self._plans.active

    def get_logger(self):
        return self._logger

    def _check_plan_steps(self, steps):
        self.checks.append(steps)
        problem = self.check_problem.get(len(self.checks))
        return (None, problem) if problem else (steps, None)

    def _load_routes(self, steps):
        self.loaded_routes.append([s["capability_name"] for s in steps if isinstance(s, dict)])

    @staticmethod
    def _step_effects(step):
        return step_effects(step)

    def _effects_from_cache(self, capability_name, parameters):
        return [f"done({capability_name})"], []

    def _dispatch_step(self, capability_name, parameters):
        self.dispatched.append((capability_name, parameters))
        queue = self.results.get(capability_name, [True])
        result = queue.pop(0) if len(queue) > 1 else queue[0]
        if callable(result):
            result = result(self)
        return result, [], []

    def _update_state(self, set_tokens, clear_tokens):
        self.state_updates.append((list(set_tokens), list(clear_tokens)))
        self._plan_state.update(set_tokens)
        self._plan_cleared.update(clear_tokens)

    def _publish_status(self, status, step="", instruction="", step_index=-1, message=""):
        self.statuses.append((status, step, step_index, message))

    # Helpers for the tests

    def status_names(self):
        return [s[0] for s in self.statuses]

    def run(self, steps, **plan):
        """Run a plan as the worker does: make it the active job first."""
        job = PlanJob(plan={"plan_id": "p1", "steps": steps, **plan})
        self._plans.submit(job)
        assert self._plans.take_next(timeout=0) is job
        try:
            return self._execute_plan(job.plan), job
        finally:
            self._plans.finish_active()


def step(name, **params):
    return {"capability_name": name, "parameters": params}


def cancel(reason="Cancelled via lingua/cancel"):
    def during_step(host):
        host._plans.cancel_all(reason)
        return True

    return during_step


# --- A plan that runs --------------------------------------------------------


class TestPlanRuns:
    def test_runs_every_step_in_order(self):
        host = Host()
        (outcome, _) = host.run([step("a", x=1), step("b")], original_instruction="do it")
        assert outcome == (True, "Plan completed", -1)
        assert host.dispatched == [("a", {"x": 1}), ("b", {})]
        assert host.status_names() == [
            "STARTED",
            "STEP_STARTED",
            "STEP_COMPLETE",
            "STEP_STARTED",
            "STEP_COMPLETE",
            "COMPLETED",
        ]

    def test_effects_from_the_plan_step(self):
        host = Host()
        s = step("navigate", where="table")
        s["postconditions"] = ["at(table)"]
        s["delete_conditions"] = ["at(dock)"]
        host.run([s])
        assert host.state_updates == [(["at(table)"], ["at(dock)"])]

    def test_effects_from_the_cache_otherwise(self):
        host = Host()
        host.run([step("wave")])
        assert host.state_updates == [(["done(wave)"], [])]

    def test_starts_from_the_state_snapshot(self):
        host = Host()
        host._plan_state = {"stale"}
        host.run([step("wave")], state=["arm_is_free"])
        assert host._plan_state == {"arm_is_free", "done(wave)"}

    def test_invalid_state_snapshot_is_ignored(self):
        host = Host()
        host.run([step("wave")], state="arm_is_free")
        assert host._plan_state == {"done(wave)"}
        assert "invalid 'state'" in host.get_logger().text("warn")

    def test_routes_are_reset_and_loaded(self):
        host = Host()
        host._plan_routes = {"old": {}}
        host.run([step("a"), step("b")])
        assert host._plan_routes == {}
        assert host.loaded_routes == [["a", "b"]]

    def test_recovery_planner_is_reset(self):
        planner = RecoveryPlanner()
        Host(recovery_planner=planner).run([step("a")])
        assert planner.resets == 1


# --- Rejected plans ----------------------------------------------------------


class TestRejected:
    def test_failed_check_runs_nothing(self):
        host = Host()
        host.check_problem[1] = ("Unknown capability 'fly'", ErrorCode.UNKNOWN_CAPABILITY, 0)
        (outcome, job) = host.run([step("fly")])
        assert outcome == (False, "Unknown capability 'fly'", 0)
        assert host.dispatched == []
        assert host.status_names() == ["STARTED", "FAILED"]
        assert job.error_code == ErrorCode.UNKNOWN_CAPABILITY

    def test_step_that_is_not_an_object(self):
        host = Host()
        (outcome, _) = host.run(["wave"])
        assert outcome == (False, "Invalid plan: step 1 is not an object", 0)
        assert host.dispatched == []


# --- Step failure and recovery -----------------------------------------------


class TestRecovery:
    def test_no_planner_aborts(self):
        host = Host(results={"b": [False]})
        (outcome, _) = host.run([step("a"), step("b"), step("c")])
        assert outcome == (False, "Step 'b' failed (no recovery planner).", 1)
        assert [d[0] for d in host.dispatched] == ["a", "b"]
        assert host.statuses[-1][0] == "FAILED"

    def test_failed_step_sets_no_state(self):
        host = Host(results={"a": [False]})
        host.run([step("a")])
        assert host.state_updates == []

    def test_retry(self):
        planner = RecoveryPlanner(decision("retry"))
        host = Host(results={"a": [False, True]}, recovery_planner=planner)
        (outcome, _) = host.run([step("a")])
        assert outcome[0]
        assert [d[0] for d in host.dispatched] == ["a", "a"]
        assert "STEP_RETRY" in host.status_names()

    def test_planner_is_told_the_state(self):
        planner = RecoveryPlanner(decision("abort", reason="no"))
        host = Host(results={"b": [False]}, recovery_planner=planner)
        host.run([step("a"), step("b")], original_instruction="go", tag_filter=["kitchen"])
        call = planner.calls[0]
        assert call["step_index"] == 1
        assert call["original_instruction"] == "go"
        assert call["current_state"] == {"done(a)"}
        assert call["tag_filter"] == ["kitchen"]
        assert host.remote_grounding.failed_step == "b"

    def test_invalid_tag_filter_is_dropped(self):
        planner = RecoveryPlanner(decision("abort"))
        host = Host(results={"a": [False]}, recovery_planner=planner)
        host.run([step("a")], tag_filter="kitchen")
        assert planner.calls[0]["tag_filter"] is None
        assert "invalid 'tag_filter'" in host.get_logger().text("warn")

    def test_replan_runs_the_new_steps(self):
        planner = RecoveryPlanner(decision("replan", steps=[step("c"), step("d")]))
        host = Host(results={"b": [False]}, recovery_planner=planner)
        (outcome, _) = host.run([step("a"), step("b")])
        assert outcome[0]
        assert [d[0] for d in host.dispatched] == ["a", "b", "c", "d"]
        assert host.checks[-1] == [step("c"), step("d")]
        assert host.loaded_routes[-1] == ["c", "d"]

    def test_replan_steps_with_to_dict(self):
        class Step:
            def to_dict(self):
                return step("c")

        planner = RecoveryPlanner(decision("replan", steps=[Step()]))
        host = Host(results={"a": [False]}, recovery_planner=planner)
        host.run([step("a")])
        assert host.dispatched[-1] == ("c", {})

    def test_rejected_replan_runs_nothing(self):
        planner = RecoveryPlanner(decision("replan", steps=[step("fly")]))
        host = Host(results={"a": [False]}, recovery_planner=planner)
        host.check_problem[2] = ("plan too long", ErrorCode.PLAN_TOO_LONG, 0)
        (outcome, job) = host.run([step("a")])
        assert outcome == (False, "plan too long", 0)
        assert [d[0] for d in host.dispatched] == ["a"]
        assert host.statuses[-1][0] == "RECOVERY_FAILED"
        assert job.error_code == ErrorCode.PLAN_TOO_LONG

    def test_fallback(self):
        planner = RecoveryPlanner(
            decision("fallback"), safe_fallback="go_home", safe_fallback_params={"fast": True}
        )
        host = Host(results={"a": [False]}, recovery_planner=planner)
        (outcome, _) = host.run([step("a")])
        assert outcome == (False, "Step 'a' failed; ran fallback 'go_home'", 0)
        assert host.dispatched[-1] == ("go_home", {"fast": True})
        assert host.checks[-1] == [step("go_home", fast=True)]
        assert host.status_names()[-2:] == ["FALLBACK", "RECOVERY_FAILED"]
        assert host.state_updates[-1] == (["done(go_home)"], [])

    def test_fallback_that_fails(self):
        planner = RecoveryPlanner(decision("fallback"), safe_fallback="go_home")
        host = Host(results={"a": [False], "go_home": [False]}, recovery_planner=planner)
        (outcome, _) = host.run([step("a")])
        assert outcome[1] == "Step 'a' failed; ran fallback 'go_home', which also failed"

    def test_fallback_that_fails_the_check(self):
        planner = RecoveryPlanner(decision("fallback"), safe_fallback="go_home")
        host = Host(results={"a": [False]}, recovery_planner=planner)
        host.check_problem[2] = ("Unknown capability 'go_home'", ErrorCode.UNKNOWN_CAPABILITY, 0)
        (outcome, _) = host.run([step("a")])
        assert "fallback 'go_home' was not run" in outcome[1]
        assert [d[0] for d in host.dispatched] == ["a"]

    def test_abort(self):
        planner = RecoveryPlanner(decision("abort", reason="out of retries"))
        host = Host(results={"a": [False]}, recovery_planner=planner)
        (outcome, _) = host.run([step("a")])
        assert outcome == (False, "Step 'a' failed; recovery aborted: out of retries", 0)
        assert host.statuses[-1][0] == "RECOVERY_FAILED"


# --- Cancellation ------------------------------------------------------------


class TestCancel:
    def test_cancelled_during_a_step(self):
        host = Host(results={"a": [cancel("Cancelled via lingua/cancel")]})
        (outcome, _) = host.run([step("a"), step("b")])
        assert outcome == (False, "Cancelled via lingua/cancel", -1)
        assert [d[0] for d in host.dispatched] == ["a"]
        # A cancelled step never counts, even though it returned success
        assert host.state_updates == []
        assert "STEP_COMPLETE" not in host.status_names()
        assert host.statuses[-1] == ("CANCELLED", "a", 0, "Cancelled via lingua/cancel")

    def test_cancelled_before_the_first_step(self):
        host = Host()
        job = PlanJob(plan={"plan_id": "p1", "steps": [step("a")]})
        host._plans.submit(job)
        host._plans.take_next(timeout=0)
        host._plans.cancel_all("stop")
        assert host._execute_plan(job.plan) == (False, "stop", -1)
        assert host.dispatched == []
        assert host.statuses[-1] == ("CANCELLED", "", -1, "stop")

    def test_cancelled_while_replanning(self):
        class Planner(RecoveryPlanner):
            def on_step_failed(self, **kwargs):
                host._plans.cancel_all("stop")
                return decision("retry")

        host = Host(results={"a": [False]})
        host._recovery_planner = Planner()
        (outcome, _) = host.run([step("a")])
        assert outcome == (False, "stop", -1)
        assert len(host.dispatched) == 1

    def test_cancelled_after_the_replan_check(self):
        planner = RecoveryPlanner(decision("replan", steps=[step("b")]))
        host = Host(results={"a": [False]}, recovery_planner=planner)
        real_check = host._check_plan_steps

        def check_then_cancel(steps):
            result = real_check(steps)
            if len(host.checks) == 2:
                host._plans.cancel_all("stop")
            return result

        host._check_plan_steps = check_then_cancel
        (outcome, _) = host.run([step("a")])
        assert outcome == (False, "stop", -1)
        assert [d[0] for d in host.dispatched] == ["a"]


# --- The time budget ---------------------------------------------------------


def time_out(host):
    job = host._plans.active
    assert host._plans.time_out(job, "Plan exceeded max_plan_duration_sec (1 s)")
    return True


class TestTimeBudget:
    def test_timed_out_plan_fails_with_plan_timeout(self):
        host = Host(results={"a": [time_out]})
        (outcome, job) = host.run([step("a"), step("b")])
        assert outcome == (
            False,
            "Plan exceeded max_plan_duration_sec (1 s) during step 1 'a'",
            0,
        )
        assert job.error_code == ErrorCode.PLAN_TIMEOUT
        assert host.statuses[-1][0] == "FAILED"
        assert host.state_updates == []

    def test_timed_out_plan_runs_the_fallback(self):
        planner = RecoveryPlanner(safe_fallback="go_home")
        host = Host(results={"a": [time_out]}, recovery_planner=planner)
        (outcome, _) = host.run([step("a")])
        assert outcome[1].endswith("; ran fallback 'go_home'")
        assert host.dispatched[-1] == ("go_home", {})

    def test_no_fallback_once_something_else_cancelled(self):
        def time_out_then_cancel(host):
            time_out(host)
            host._plans.cancel_all("Cancelled via lingua/cancel")
            return True

        planner = RecoveryPlanner(safe_fallback="go_home")
        host = Host(results={"a": [time_out_then_cancel]}, recovery_planner=planner)
        (outcome, _) = host.run([step("a")])
        assert outcome == (False, "Cancelled via lingua/cancel", -1)
        assert [d[0] for d in host.dispatched] == ["a"]

    def test_clock_starts_after_the_check(self):
        host = Host(max_plan_duration=60.0)
        host.check_problem[1] = ("bad", ErrorCode.UNKNOWN_CAPABILITY, 0)
        host.run([step("a")])
        assert host._plans.timer is None

    def test_clock_runs_out(self):
        expired = threading.Event()

        def slow(host):
            assert expired.wait(2.0)
            return True

        host = Host(results={"a": [slow]}, max_plan_duration=0.05)
        real = host._plan_duration_exceeded

        def exceeded(job):
            real(job)
            expired.set()

        host._plan_duration_exceeded = exceeded
        (outcome, job) = host.run([step("a")])
        assert "exceeded max_plan_duration_sec (0.05 s)" in outcome[1]
        assert job.error_code == ErrorCode.PLAN_TIMEOUT
        assert "Cancelling it" in host.get_logger().text("error")


# --- The worker loop ---------------------------------------------------------


@pytest.fixture
def worker():
    hosts = []

    def start(host):
        thread = threading.Thread(target=host._worker_loop, daemon=True)
        thread.start()
        hosts.append((host, thread))
        return host

    yield start
    for host, thread in hosts:
        host._plans.shutdown("test over")
        thread.join(timeout=2.0)
        assert not thread.is_alive()


class TestWorkerLoop:
    def test_runs_submitted_plans(self, worker):
        host = worker(Host())
        job = PlanJob(plan={"plan_id": "p1", "steps": [step("a")]})
        host._plans.submit(job)
        assert job.done.wait(2.0)
        assert (job.success, job.message) == (True, "Plan completed")
        assert host._plans.active is None

    def test_crash_fails_the_plan_and_keeps_going(self, worker):
        def crash(host):
            raise RuntimeError("boom")

        host = worker(Host(results={"a": [crash]}))
        job = PlanJob(plan={"plan_id": "p1", "steps": [step("a")], "original_instruction": "x"})
        host._plans.submit(job)
        assert job.done.wait(2.0)
        assert (job.success, job.message) == (False, "Plan execution crashed: boom")
        assert host.statuses[-1] == ("FAILED", "", -1, "Plan execution crashed: boom")

        nxt = PlanJob(plan={"plan_id": "p2", "steps": [step("b")]})
        host._plans.submit(nxt)
        assert nxt.done.wait(2.0)
        assert nxt.success
