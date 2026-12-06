// plan_state.js
// ---------------
// Tracks the plan the dashboard shows, driven by real messages:
//   - loadPlan():    a plan from /lingua/current_plan or a /lingua/ground response
//   - applyStatus(): an ExecutionStatus from /lingua/execution_status
//
// No DOM access, so it can be tested with Node (test/test_dashboard_plan_state.py).
//
// Step states: pending, running, retrying, done, failed, cancelled, skipped.
// Plan states: waiting, executing, complete, failed, cancelled, infeasible, not_executed.
//
// After REPLANNING the dispatcher restarts step_index at 0 for the new steps,
// and a FALLBACK step has no index of its own, so each starts a new section:
// the dashboard keeps the steps that already ran and adds the new ones below.

(function (root) {
  "use strict";

  const FINISHED = new Set(["complete", "failed", "cancelled", "infeasible", "not_executed"]);

  function createTracker() {
    return { plan: null };
  }

  function newStep(name, extra) {
    return Object.assign(
      { name: name || "", params: {}, rationale: "", auto: false, state: "pending",
        retries: 0, startedAt: null, elapsed: null },
      extra || {}
    );
  }

  function stepFromPlan(s) {
    const rationale = s.rationale || "";
    return newStep(s.capability_name, {
      params: s.parameters || {},
      rationale,
      auto: rationale.includes("Auto-inserted"),
    });
  }

  function newPlan(planId, instruction) {
    return {
      planId: planId || "",
      instruction: instruction || "",
      steps: [],
      // Index of each section's first step; the first section starts at 0
      sections: [{ label: "", start: 0 }],
      offset: 0, // step_index 0 of the current section is steps[offset]
      status: "waiting",
      message: "",
      errorCode: "", // why it is infeasible (an ErrorCode value), if it is
    };
  }

  /**
   * Show a plan. opts: { notExecuted: bool, message: str }.
   * A plan already being tracked (same plan_id) keeps its step states;
   * its first section gets the plan's parameters and rationale.
   */
  function loadPlan(tracker, data, opts) {
    opts = opts || {};
    const steps = Array.isArray(data.steps) ? data.steps : [];
    const current = tracker.plan;

    if (current && data.plan_id && current.planId === data.plan_id) {
      steps.forEach((s, i) => {
        const fresh = stepFromPlan(s);
        const existing = current.steps[i];
        if (!existing) current.steps.push(fresh);
        else Object.assign(existing, { name: fresh.name, params: fresh.params,
                                        rationale: fresh.rationale, auto: fresh.auto });
      });
      if (!current.instruction) current.instruction = data.original_instruction || "";
      return current;
    }

    const plan = newPlan(data.plan_id, data.original_instruction);
    plan.steps = steps.map(stepFromPlan);
    if (data.feasible === false) {
      plan.status = "infeasible";
      plan.message = data.reason || opts.message || "";
      plan.errorCode = data.error_code || "";
    } else if (opts.notExecuted) {
      plan.status = "not_executed";
      plan.message = opts.message || "";
    }
    tracker.plan = plan;
    return plan;
  }

  function finishOpenSteps(plan, runningState) {
    plan.steps.forEach((s) => {
      if (s.state === "pending") s.state = "skipped";
      else if (s.state === "running" || s.state === "retrying") s.state = runningState;
    });
  }

  function stepAt(plan, msg) {
    if (!(msg.step_index >= 0)) return null;
    const i = plan.offset + msg.step_index;
    while (plan.steps.length <= i) plan.steps.push(newStep(""));
    const step = plan.steps[i];
    if (msg.current_step && !step.name) step.name = msg.current_step;
    return step;
  }

  function startSection(plan, label) {
    plan.sections.push({ label, start: plan.steps.length });
    plan.offset = plan.steps.length;
  }

  /**
   * Apply one ExecutionStatus. Returns { text, level } for the log, or null
   * if the status belongs to another plan and was ignored.
   * now: milliseconds (Date.now() by default), for step timings.
   */
  function applyStatus(tracker, msg, now) {
    now = now === undefined ? Date.now() : now;
    if (!msg || !msg.plan_id) return null;

    let plan = tracker.plan;
    if (!plan || plan.planId !== msg.plan_id) {
      // A new plan starts, or the dashboard joins one that is already running
      // (e.g. sent from the CLI through lingua/execute).
      const canSwitch = msg.status === "STARTED" || !plan || FINISHED.has(plan.status);
      if (!canSwitch) return null;
      plan = newPlan(msg.plan_id, msg.instruction);
      tracker.plan = plan;
    }

    const step = stepAt(plan, msg);
    const name = msg.current_step || (step && step.name) || "";
    const detail = msg.message ? `: ${msg.message}` : "";
    const at = msg.step_index >= 0 ? ` ${msg.step_index + 1}` : "";

    switch (msg.status) {
      case "STARTED":
        plan.status = "executing";
        if (!plan.instruction) plan.instruction = msg.instruction || "";
        return { text: `[exec] plan started: "${plan.instruction}"`, level: "exec" };

      case "STEP_STARTED":
        if (step) Object.assign(step, { state: "running", startedAt: now, elapsed: null });
        plan.status = "executing";
        return { text: `[exec] step${at}: ${name} running`, level: "exec" };

      case "STEP_COMPLETE":
        if (step) {
          step.state = "done";
          if (step.startedAt !== null) step.elapsed = (now - step.startedAt) / 1000;
        }
        return { text: `step${at} complete: ${name}`, level: "success" };

      case "STEP_RETRY":
        if (step) Object.assign(step, { state: "retrying", retries: step.retries + 1 });
        return { text: `[warn] step${at} failed, retrying: ${name}`, level: "warn" };

      case "REPLANNING":
        if (step) step.state = "failed";
        finishOpenSteps(plan, "failed");
        startSection(plan, "Replanned");
        return { text: `[warn] ${name} failed, replanning${detail}`, level: "warn" };

      case "FALLBACK":
        if (step) step.state = "failed";
        finishOpenSteps(plan, "failed");
        startSection(plan, "Fallback");
        plan.steps.push(newStep(name, { state: "running", startedAt: now }));
        return { text: `[warn] running fallback: ${name}`, level: "warn" };

      case "RECOVERY_FAILED": {
        const fallback = plan.sections[plan.sections.length - 1].label === "Fallback"
          ? plan.steps[plan.steps.length - 1] : null;
        if (fallback && fallback.state === "running") {
          fallback.state = /also failed/.test(msg.message || "") ? "failed" : "done";
          if (fallback.startedAt !== null) fallback.elapsed = (now - fallback.startedAt) / 1000;
        }
        finishOpenSteps(plan, "failed");
        Object.assign(plan, { status: "failed", message: msg.message || "Recovery failed" });
        return { text: `[warn] recovery failed${detail}`, level: "warn" };
      }

      case "FAILED":
        if (step) step.state = "failed";
        finishOpenSteps(plan, "failed");
        Object.assign(plan, { status: "failed", message: msg.message || "Execution failed" });
        return { text: `[warn] plan failed${detail}`, level: "warn" };

      case "CANCELLED":
        finishOpenSteps(plan, "cancelled");
        Object.assign(plan, { status: "cancelled", message: msg.message || "Cancelled" });
        return { text: `[warn] plan cancelled${detail}`, level: "warn" };

      case "COMPLETED":
        finishOpenSteps(plan, "done");
        plan.status = "complete";
        return { text: "[success] plan complete", level: "success" };

      default:
        return { text: `[info] ${msg.status}${detail}`, level: "info" };
    }
  }

  const api = { createTracker, loadPlan, applyStatus, FINISHED };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.PlanState = api;
})(typeof self !== "undefined" ? self : this);
