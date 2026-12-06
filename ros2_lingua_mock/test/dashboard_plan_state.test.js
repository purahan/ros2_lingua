// Tests for the dashboard's plan tracker (issue #51). Run with:
//   node --test ros2_lingua_mock/test/dashboard_plan_state.test.js
// test_dashboard_plan_state.py runs this from pytest.

const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");

const PlanState = require(path.join(
  __dirname, "..", "ros2_lingua_mock", "dashboard", "plan_state.js"
));

const PLAN = {
  plan_id: "p1",
  original_instruction: "go to the table",
  feasible: true,
  steps: [
    { capability_name: "stabilize_robot", parameters: {}, rationale: "Auto-inserted: needs balance" },
    { capability_name: "navigate_to_location", parameters: { location_name: "table" }, rationale: "go" },
  ],
};

function status(status, step_index = -1, current_step = "", extra = {}) {
  return Object.assign(
    { plan_id: "p1", status, step_index, current_step, instruction: "go to the table", message: "" },
    extra
  );
}

const states = (tracker) => tracker.plan.steps.map((s) => s.state);

test("a plan waits until the dispatcher reports it started", () => {
  const t = PlanState.createTracker();
  PlanState.loadPlan(t, PLAN);
  assert.equal(t.plan.status, "waiting");
  assert.deepEqual(states(t), ["pending", "pending"]);
  assert.equal(t.plan.steps[0].auto, true);
  assert.deepEqual(t.plan.steps[1].params, { location_name: "table" });
});

test("steps follow the real statuses, with timings", () => {
  const t = PlanState.createTracker();
  PlanState.loadPlan(t, PLAN);
  PlanState.applyStatus(t, status("STARTED"), 0);
  assert.equal(t.plan.status, "executing");
  PlanState.applyStatus(t, status("STEP_STARTED", 0, "stabilize_robot"), 1000);
  assert.deepEqual(states(t), ["running", "pending"]);
  PlanState.applyStatus(t, status("STEP_COMPLETE", 0, "stabilize_robot"), 3500);
  assert.equal(t.plan.steps[0].elapsed, 2.5);
  PlanState.applyStatus(t, status("STEP_STARTED", 1, "navigate_to_location"), 4000);
  PlanState.applyStatus(t, status("STEP_COMPLETE", 1, "navigate_to_location"), 5000);
  PlanState.applyStatus(t, status("COMPLETED"), 5000);
  assert.deepEqual(states(t), ["done", "done"]);
  assert.equal(t.plan.status, "complete");
});

test("a failure is shown, not covered up by a timer", () => {
  const t = PlanState.createTracker();
  PlanState.loadPlan(t, PLAN);
  PlanState.applyStatus(t, status("STARTED"));
  PlanState.applyStatus(t, status("STEP_STARTED", 0, "stabilize_robot"));
  const entry = PlanState.applyStatus(
    t, status("FAILED", 0, "stabilize_robot", { message: "Step 'stabilize_robot' failed" })
  );
  assert.deepEqual(states(t), ["failed", "skipped"]);
  assert.equal(t.plan.status, "failed");
  assert.equal(t.plan.message, "Step 'stabilize_robot' failed");
  assert.equal(entry.level, "warn");
  assert.match(entry.text, /stabilize_robot' failed/);
});

test("retries are counted on the step", () => {
  const t = PlanState.createTracker();
  PlanState.loadPlan(t, PLAN);
  PlanState.applyStatus(t, status("STEP_STARTED", 0, "stabilize_robot"));
  PlanState.applyStatus(t, status("STEP_RETRY", 0, "stabilize_robot"));
  assert.equal(t.plan.steps[0].state, "retrying");
  assert.equal(t.plan.steps[0].retries, 1);
  PlanState.applyStatus(t, status("STEP_STARTED", 0, "stabilize_robot"));
  assert.equal(t.plan.steps[0].state, "running");
  assert.equal(t.plan.steps[0].retries, 1);
});

test("cancellation stops the running step and skips the rest", () => {
  const t = PlanState.createTracker();
  PlanState.loadPlan(t, PLAN);
  PlanState.applyStatus(t, status("STEP_STARTED", 0, "stabilize_robot"));
  PlanState.applyStatus(t, status("CANCELLED", 0, "stabilize_robot", { message: "Goal cancelled" }));
  assert.deepEqual(states(t), ["cancelled", "skipped"]);
  assert.equal(t.plan.status, "cancelled");
  assert.equal(t.plan.message, "Goal cancelled");
});

test("a replan adds its steps in a new section instead of overwriting", () => {
  const t = PlanState.createTracker();
  PlanState.loadPlan(t, PLAN);
  PlanState.applyStatus(t, status("STEP_STARTED", 0, "stabilize_robot"));
  PlanState.applyStatus(t, status("STEP_COMPLETE", 0, "stabilize_robot"));
  PlanState.applyStatus(t, status("STEP_STARTED", 1, "navigate_to_location"));
  PlanState.applyStatus(t, status("REPLANNING", 1, "navigate_to_location"));
  // The new plan's step_index starts at 0 again
  PlanState.applyStatus(t, status("STEP_STARTED", 0, "navigate_to_location"));
  PlanState.applyStatus(t, status("STEP_COMPLETE", 0, "navigate_to_location"));
  PlanState.applyStatus(t, status("COMPLETED"));

  assert.deepEqual(states(t), ["done", "failed", "done"]);
  assert.deepEqual(t.plan.sections.map((s) => [s.label, s.start]), [["", 0], ["Replanned", 2]]);
  assert.equal(t.plan.steps[2].name, "navigate_to_location");
  assert.equal(t.plan.status, "complete");
});

test("a fallback is shown as its own step, failed or done", () => {
  for (const [message, expected] of [
    ["Step 'navigate_to_location' failed; ran fallback 'return_to_home'", "done"],
    ["Step 'navigate_to_location' failed; ran fallback 'return_to_home', which also failed", "failed"],
  ]) {
    const t = PlanState.createTracker();
    PlanState.loadPlan(t, PLAN);
    PlanState.applyStatus(t, status("STEP_STARTED", 0, "stabilize_robot"));
    PlanState.applyStatus(t, status("FALLBACK", 0, "return_to_home"));
    PlanState.applyStatus(t, status("RECOVERY_FAILED", 0, "stabilize_robot", { message }));
    assert.deepEqual(states(t), ["failed", "skipped", expected]);
    assert.equal(t.plan.steps[2].name, "return_to_home");
    assert.equal(t.plan.sections.at(-1).label, "Fallback");
    assert.equal(t.plan.status, "failed");
  }
});

test("statuses for another plan are ignored while one is running", () => {
  const t = PlanState.createTracker();
  PlanState.loadPlan(t, PLAN);
  PlanState.applyStatus(t, status("STARTED"));
  const entry = PlanState.applyStatus(t, status("COMPLETED", -1, "", { plan_id: "other" }));
  assert.equal(entry, null);
  assert.equal(t.plan.planId, "p1");
  assert.equal(t.plan.status, "executing");
});

test("a plan run from elsewhere (CLI) is built from its statuses", () => {
  const t = PlanState.createTracker();
  PlanState.applyStatus(t, status("STARTED", -1, "", { plan_id: "cli", instruction: "wave" }));
  PlanState.applyStatus(t, status("STEP_STARTED", 0, "wave_hand", { plan_id: "cli" }));
  PlanState.applyStatus(t, status("STEP_COMPLETE", 0, "wave_hand", { plan_id: "cli" }));
  PlanState.applyStatus(t, status("COMPLETED", -1, "", { plan_id: "cli" }));
  assert.equal(t.plan.planId, "cli");
  assert.equal(t.plan.instruction, "wave");
  assert.deepEqual(t.plan.steps.map((s) => [s.name, s.state]), [["wave_hand", "done"]]);
});

test("a new plan replaces a finished one", () => {
  const t = PlanState.createTracker();
  PlanState.loadPlan(t, PLAN);
  PlanState.applyStatus(t, status("COMPLETED"));
  PlanState.applyStatus(t, status("STARTED", -1, "", { plan_id: "p2", instruction: "next" }));
  assert.equal(t.plan.planId, "p2");
});

test("the plan arriving after its first statuses keeps their progress", () => {
  const t = PlanState.createTracker();
  // The status topic can beat current_plan to the dashboard
  PlanState.applyStatus(t, status("STARTED"));
  PlanState.applyStatus(t, status("STEP_STARTED", 0, "stabilize_robot"));
  PlanState.loadPlan(t, PLAN);
  assert.deepEqual(states(t), ["running", "pending"]);
  assert.equal(t.plan.steps[1].name, "navigate_to_location");
  assert.deepEqual(t.plan.steps[1].params, { location_name: "table" });
});

test("plans that were not run say why", () => {
  const t = PlanState.createTracker();
  PlanState.loadPlan(t, PLAN, { notExecuted: true, message: "Plan ready, not executed (auto_execute is off)." });
  assert.equal(t.plan.status, "not_executed");
  assert.match(t.plan.message, /auto_execute is off/);

  PlanState.loadPlan(t, {
    plan_id: "bad", feasible: false, reason: "No route", error_code: "unsatisfied_precondition", steps: [],
  });
  assert.equal(t.plan.status, "infeasible");
  assert.equal(t.plan.message, "No route");
  assert.equal(t.plan.errorCode, "unsatisfied_precondition");
});

test("a plan-only plan that is later run from the CLI comes alive", () => {
  const t = PlanState.createTracker();
  PlanState.loadPlan(t, PLAN, { notExecuted: true, message: "not executed" });
  PlanState.applyStatus(t, status("STARTED"));
  PlanState.applyStatus(t, status("STEP_STARTED", 0, "stabilize_robot"));
  assert.equal(t.plan.status, "executing");
  assert.deepEqual(states(t), ["running", "pending"]);
});
