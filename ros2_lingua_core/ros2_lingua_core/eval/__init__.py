"""
ros2_lingua_core.eval
---------------------
A grounding evaluation set and runner: how well does a model turn the mock
robot's instructions into the right plans?

    python -m ros2_lingua_core.eval --backend ollama --model granite4.1:8b

From Python:

    from ros2_lingua_core.eval import load_cases, run_eval, summarize, format_summary
    results = run_eval(load_cases(), backend)
    print(format_summary(summarize(results)))

Loading the shipped cases needs PyYAML (pip install "ros2_lingua_core[eval]").
"""

from .cases import CATEGORIES, CaseFileError, EvalCase, ExpectedStep, load_cases, parse_cases
from .robot import DEFAULT_STATE, mock_robot_capabilities, mock_robot_registry
from .runner import (
    FAILURE_CODES,
    CaseResult,
    Summary,
    format_summary,
    mock_reply,
    plan_matches,
    run_case,
    run_eval,
    score_case,
    summarize,
)

__all__ = [
    "CATEGORIES",
    "DEFAULT_STATE",
    "FAILURE_CODES",
    "CaseFileError",
    "CaseResult",
    "EvalCase",
    "ExpectedStep",
    "Summary",
    "format_summary",
    "load_cases",
    "mock_reply",
    "mock_robot_capabilities",
    "mock_robot_registry",
    "parse_cases",
    "plan_matches",
    "run_case",
    "run_eval",
    "score_case",
    "summarize",
]
