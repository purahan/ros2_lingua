"""
Running evaluation cases through a GroundingEngine and scoring the plans.

Scoring rules:
- A feasible case passes if grounding returns a feasible plan whose
  capabilities match one expected plan exactly, in order (auto-chained steps
  included), and whose parameters equal every expected parameter.
- An infeasible case passes if grounding rejects the instruction, with one of
  the expected error codes if the case lists any.
- A plan that failed because of the LLM call or its reply (invalid_llm_response,
  llm_error, internal_error) is wrong for every case: it is not a rejection.
"""

import json
import math
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from ..backends import MockBackend
from ..errors import ErrorCode
from ..grounding import ActionPlan, GroundingEngine, LLMBackend
from ..registry import CapabilityRegistry
from .cases import CATEGORIES, EvalCase, ExpectedStep
from .robot import DEFAULT_STATE, mock_robot_registry

# Grounding failed rather than reached a decision
FAILURE_CODES = frozenset(
    {ErrorCode.INVALID_LLM_RESPONSE, ErrorCode.LLM_ERROR, ErrorCode.INTERNAL_ERROR}
)

# The grounding node's default max_plan_steps
DEFAULT_MAX_PLAN_STEPS = 20


@dataclass
class CaseResult:
    """The outcome of one case."""

    case_id: str
    category: str
    instruction: str
    expect_feasible: bool
    passed: bool
    feasible: bool
    error_code: str | None
    reason: str
    steps: list[dict[str, Any]]
    latency_sec: float
    # Why the case failed ("" if it passed)
    failure: str = ""


@dataclass
class Summary:
    """
    Scores over a run. Rates are fractions (0-1) or None when nothing counts
    towards them (e.g. plan_accuracy with no feasible cases).

    pass_rate:             cases that passed / all cases
    plan_accuracy:         feasible cases that got the expected plan / feasible cases
    rejection_accuracy:    infeasible cases that were rejected as expected / infeasible cases
    feasibility_accuracy:  cases judged feasible or not correctly / all cases
                           (a failed grounding counts as wrong)
    invalid_response_rate: replies that weren't a valid plan (invalid_llm_response) / all cases
    error_rate:            other failed calls (llm_error, internal_error) / all cases
    hallucination_rate:    plans naming a capability that doesn't exist (unknown_capability)
                           / all cases. The engine rejects these, so on an infeasible
                           case they still pass; this shows how often the model did it.
    """

    cases: int
    passed: int
    pass_rate: float
    plan_accuracy: float | None
    rejection_accuracy: float | None
    feasibility_accuracy: float
    invalid_response_rate: float
    error_rate: float
    hallucination_rate: float
    mean_latency_sec: float
    median_latency_sec: float
    by_category: dict[str, dict[str, int]] = field(default_factory=dict)


def _format_steps(steps: list[dict[str, Any]]) -> str:
    parts = []
    for step in steps:
        params = step.get("parameters") or {}
        if params:
            inner = ", ".join(f"{k}={v!r}" for k, v in params.items())
            parts.append(f"{step['capability_name']}({inner})")
        else:
            parts.append(step["capability_name"])
    return "[" + ", ".join(parts) + "]"


def _format_expected(plan: tuple[ExpectedStep, ...]) -> str:
    return "[" + ", ".join(str(s) for s in plan) + "]"


# An expected parameter value meaning "present, any non-empty value"
ANY_VALUE = "*"


def _values_equal(expected: Any, actual: Any) -> bool:
    if expected == ANY_VALUE:
        return actual is not None and actual != ""
    # 1 and 1.0 are the same value; True is not 1
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual
    if isinstance(expected, int | float) and isinstance(actual, int | float):
        return math.isclose(expected, actual, rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(expected, str) and isinstance(actual, str):
        return expected.strip().lower() == actual.strip().lower()
    return bool(expected == actual)


def plan_matches(expected: tuple[ExpectedStep, ...], steps: list[dict[str, Any]]) -> bool:
    """True if the steps have the expected capabilities in order and every expected parameter."""
    if len(expected) != len(steps):
        return False
    for want, got in zip(expected, steps, strict=True):
        if want.capability_name != got["capability_name"]:
            return False
        params = got.get("parameters") or {}
        for name, value in want.parameters.items():
            if name not in params or not _values_equal(value, params[name]):
                return False
    return True


def score_case(case: EvalCase, plan: ActionPlan, latency_sec: float) -> CaseResult:
    """Score one grounded plan against its case."""
    steps = [s.to_dict() for s in plan.steps]
    failure = ""
    if plan.error_code in FAILURE_CODES:
        failure = f"grounding failed ({plan.error_code}): {plan.reason}"
    elif case.expect_feasible:
        if not plan.feasible:
            failure = f"rejected ({plan.error_code}): {plan.reason}"
        elif not any(plan_matches(p, steps) for p in case.plans):
            expected = " or ".join(_format_expected(p) for p in case.plans)
            failure = f"got {_format_steps(steps)}, expected {expected}"
    else:
        if plan.feasible:
            failure = f"expected a rejection, got {_format_steps(steps)}"
        elif case.error_codes and plan.error_code not in case.error_codes:
            failure = (
                f"rejected with {plan.error_code}, expected one of {list(case.error_codes)}: "
                f"{plan.reason}"
            )
    return CaseResult(
        case_id=case.id,
        category=case.category,
        instruction=case.instruction,
        expect_feasible=case.expect_feasible,
        passed=not failure,
        feasible=plan.feasible,
        error_code=plan.error_code,
        reason=plan.reason,
        steps=steps,
        latency_sec=latency_sec,
        failure=failure,
    )


def mock_reply(case: EvalCase) -> dict[str, Any]:
    """The reply the mock backend gives for a case: its mock_reply, the first expected plan, or a decline."""
    if case.mock_reply is not None:
        return case.mock_reply
    if case.expect_feasible:
        return {
            "feasible": True,
            "reason": "",
            "steps": [
                {"capability_name": s.capability_name, "parameters": dict(s.parameters)}
                for s in case.plans[0]
            ],
        }
    return {"feasible": False, "reason": "Not possible with these capabilities.", "steps": []}


def run_case(case: EvalCase, engine: GroundingEngine, registry: CapabilityRegistry) -> CaseResult:
    """Ground one case with an engine that uses registry, and score it."""
    registry.update_state(set(DEFAULT_STATE if case.state is None else case.state))
    start = time.perf_counter()
    plan = engine.ground(case.instruction, list(case.tags) if case.tags is not None else None)
    latency = time.perf_counter() - start
    return score_case(case, plan, latency)


def run_eval(
    cases: list[EvalCase],
    backend: LLMBackend | None = None,
    *,
    structured_output: bool = True,
    max_plan_steps: int = DEFAULT_MAX_PLAN_STEPS,
    on_result: Callable[[CaseResult], None] | None = None,
) -> list[CaseResult]:
    """
    Run the cases against a backend and return one result per case, in order.

    With backend=None each case is answered by MockBackend with mock_reply(case).
    That checks the runner and the cases (every expected plan must get through
    the engine), not a model. Otherwise the engine uses its defaults, like the
    grounding node: auto-chaining, parameter checks and malformed-reply retries.
    """

    def make_engine(llm: LLMBackend) -> tuple[GroundingEngine, CapabilityRegistry]:
        registry = mock_robot_registry()
        engine = GroundingEngine(
            registry, llm, structured_output=structured_output, max_plan_steps=max_plan_steps
        )
        return engine, registry

    # One engine for a real backend, so a rejected plan schema is only tried once
    shared = make_engine(backend) if backend is not None else None
    results = []
    for case in cases:
        if shared is None:
            mock = MockBackend(json.dumps(mock_reply(case)), structured=structured_output)
            engine, registry = make_engine(mock)
        else:
            engine, registry = shared
        result = run_case(case, engine, registry)
        results.append(result)
        if on_result is not None:
            on_result(result)
    return results


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def summarize(results: list[CaseResult]) -> Summary:
    """Score a run. See Summary for what each number means."""
    if not results:
        raise ValueError("no results to summarize")
    total = len(results)
    passed = sum(r.passed for r in results)
    feasible_cases = [r for r in results if r.expect_feasible]
    infeasible_cases = [r for r in results if not r.expect_feasible]
    feasibility_correct = sum(
        r.error_code not in FAILURE_CODES and r.feasible == r.expect_feasible for r in results
    )
    latencies = [r.latency_sec for r in results]

    by_category: dict[str, dict[str, int]] = {}
    for category in CATEGORIES:
        in_category = [r for r in results if r.category == category]
        if in_category:
            by_category[category] = {
                "cases": len(in_category),
                "passed": sum(r.passed for r in in_category),
            }

    return Summary(
        cases=total,
        passed=passed,
        pass_rate=passed / total,
        plan_accuracy=_rate(sum(r.passed for r in feasible_cases), len(feasible_cases)),
        rejection_accuracy=_rate(sum(r.passed for r in infeasible_cases), len(infeasible_cases)),
        feasibility_accuracy=feasibility_correct / total,
        invalid_response_rate=sum(r.error_code == ErrorCode.INVALID_LLM_RESPONSE for r in results)
        / total,
        error_rate=sum(
            r.error_code in (ErrorCode.LLM_ERROR, ErrorCode.INTERNAL_ERROR) for r in results
        )
        / total,
        hallucination_rate=sum(r.error_code == ErrorCode.UNKNOWN_CAPABILITY for r in results)
        / total,
        mean_latency_sec=statistics.fmean(latencies),
        median_latency_sec=statistics.median(latencies),
        by_category=by_category,
    )


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def format_summary(summary: Summary) -> str:
    """The summary as text, for the terminal or a README table."""
    lines = [
        f"Passed:                {summary.passed}/{summary.cases} ({_percent(summary.pass_rate)})",
        f"Exact-plan accuracy:   {_percent(summary.plan_accuracy)}",
        f"Rejection accuracy:    {_percent(summary.rejection_accuracy)}",
        f"Feasibility accuracy:  {_percent(summary.feasibility_accuracy)}",
        f"Invalid-response rate: {_percent(summary.invalid_response_rate)}",
        f"LLM error rate:        {_percent(summary.error_rate)}",
        f"Hallucination rate:    {_percent(summary.hallucination_rate)}",
        f"Latency:               mean {summary.mean_latency_sec:.2f} s, "
        f"median {summary.median_latency_sec:.2f} s",
        "By category:",
    ]
    for category, counts in summary.by_category.items():
        lines.append(f"  {category:<15} {counts['passed']}/{counts['cases']}")
    return "\n".join(lines)


def results_to_dict(
    results: list[CaseResult], summary: Summary, run_info: dict[str, Any]
) -> dict[str, Any]:
    """Everything about a run, for --json."""
    return {
        "run": run_info,
        "summary": asdict(summary),
        "results": [asdict(r) for r in results],
    }
