"""
Loading and checking evaluation cases (cases.yaml).

A case file looks like this:

    version: 1
    cases:
      - id: go-to-kitchen
        category: simple
        instruction: go to the kitchen
        state: [robot_is_balanced]          # optional: replaces DEFAULT_STATE
        tags: [navigation]                  # optional: the tag filter
        expect:
          plan:                             # the plan after auto-chaining
            - navigate_to_location: {location_name: kitchen}

    Other forms of expect:

        expect:
          any_of:                           # several plans are equally right
            - [return_to_home]
            - [{navigate_to_location: {location_name: home}}]

        expect:
          feasible: false                   # any rejection passes...
          error_codes: [llm_declined]       # ...or only these ErrorCodes

A step is a capability name, or a one-key mapping from the name to the
parameters to check. Parameters that aren't listed aren't checked; "*"
checks only that a parameter is there (for free text such as a message).

mock_reply (optional) is the reply the mock backend gives for the case. By
default it replies with the first expected plan, or declines.
"""

from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from ..errors import ErrorCode

CASES_VERSION = 1

CATEGORIES = (
    "simple",
    "multi_step",
    "paraphrase",
    "precondition",
    "unknown_target",
    "impossible",
)

_CASE_KEYS = {"id", "category", "instruction", "state", "tags", "expect", "mock_reply", "note"}
_EXPECT_KEYS = {"plan", "any_of", "feasible", "error_codes"}


class CaseFileError(ValueError):
    """The case file is malformed. The message names the case and the problem."""


@dataclass(frozen=True)
class ExpectedStep:
    capability_name: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        if not self.parameters:
            return self.capability_name
        params = ", ".join(f"{k}={v!r}" for k, v in self.parameters.items())
        return f"{self.capability_name}({params})"


@dataclass(frozen=True)
class EvalCase:
    """One instruction and what grounding it should give."""

    id: str
    category: str
    instruction: str
    expect_feasible: bool
    # Acceptable plans (feasible cases); any one of them passes
    plans: tuple[tuple[ExpectedStep, ...], ...] = ()
    # Accepted error codes (infeasible cases); empty means any rejection
    error_codes: tuple[str, ...] = ()
    state: tuple[str, ...] | None = None
    tags: tuple[str, ...] | None = None
    mock_reply: dict[str, Any] | None = None
    note: str = ""


def _string_list(value: Any, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise CaseFileError(f"{where} must be a list of non-empty strings")
    return tuple(value)


def _parse_step(raw: Any, where: str) -> ExpectedStep:
    if isinstance(raw, str) and raw:
        return ExpectedStep(raw)
    if isinstance(raw, dict) and len(raw) == 1:
        ((name, params),) = raw.items()
        if params is None:
            params = {}
        if isinstance(name, str) and name and isinstance(params, dict):
            if not all(isinstance(k, str) for k in params):
                raise CaseFileError(f"{where}: parameter names must be strings")
            return ExpectedStep(name, dict(params))
    raise CaseFileError(
        f"{where} must be a capability name or {{capability_name: {{param: value}}}}"
    )


def _parse_plan(raw: Any, where: str) -> tuple[ExpectedStep, ...]:
    if not isinstance(raw, list) or not raw:
        raise CaseFileError(f"{where} must be a non-empty list of steps")
    return tuple(_parse_step(step, f"{where}[{i}]") for i, step in enumerate(raw))


def _parse_case(raw: Any, index: int) -> EvalCase:
    if not isinstance(raw, dict):
        raise CaseFileError(f"cases[{index}] must be a mapping")
    case_id = raw.get("id")
    if not isinstance(case_id, str) or not case_id:
        raise CaseFileError(f"cases[{index}] needs an id")
    where = f"case '{case_id}'"

    unknown = set(raw) - _CASE_KEYS
    if unknown:
        raise CaseFileError(f"{where}: unknown keys {sorted(unknown)}")

    category = raw.get("category")
    if category not in CATEGORIES:
        raise CaseFileError(f"{where}: category must be one of {list(CATEGORIES)}")
    instruction = raw.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        raise CaseFileError(f"{where} needs an instruction")

    expect = raw.get("expect")
    if not isinstance(expect, dict):
        raise CaseFileError(f"{where} needs an expect mapping")
    unknown = set(expect) - _EXPECT_KEYS
    if unknown:
        raise CaseFileError(f"{where}: unknown keys in expect {sorted(unknown)}")

    plans: tuple[tuple[ExpectedStep, ...], ...] = ()
    error_codes: tuple[str, ...] = ()
    if "plan" in expect or "any_of" in expect:
        if "plan" in expect and "any_of" in expect:
            raise CaseFileError(f"{where}: give expect.plan or expect.any_of, not both")
        if expect.get("feasible", True) is not True or "error_codes" in expect:
            raise CaseFileError(f"{where}: an expected plan can't also be infeasible")
        if "plan" in expect:
            plans = (_parse_plan(expect["plan"], f"{where} expect.plan"),)
        else:
            alternatives = expect["any_of"]
            if not isinstance(alternatives, list) or len(alternatives) < 2:
                raise CaseFileError(f"{where}: expect.any_of must list at least two plans")
            plans = tuple(
                _parse_plan(p, f"{where} expect.any_of[{i}]") for i, p in enumerate(alternatives)
            )
        expect_feasible = True
    elif expect.get("feasible") is False:
        expect_feasible = False
        if "error_codes" in expect:
            error_codes = _string_list(expect["error_codes"], f"{where} expect.error_codes")
            bad = [c for c in error_codes if c not in ErrorCode.ALL]
            if bad:
                raise CaseFileError(f"{where}: unknown error codes {bad}")
    else:
        raise CaseFileError(f"{where}: expect needs plan, any_of, or feasible: false")

    state = raw.get("state")
    tags = raw.get("tags")
    mock_reply = raw.get("mock_reply")
    if mock_reply is not None and not isinstance(mock_reply, dict):
        raise CaseFileError(f"{where}: mock_reply must be a mapping")
    note = raw.get("note", "")
    if not isinstance(note, str):
        raise CaseFileError(f"{where}: note must be a string")

    return EvalCase(
        id=case_id,
        category=category,
        instruction=instruction.strip(),
        expect_feasible=expect_feasible,
        plans=plans,
        error_codes=error_codes,
        state=None if state is None else _string_list(state, f"{where} state"),
        tags=None if tags is None else _string_list(tags, f"{where} tags"),
        mock_reply=mock_reply,
        note=note,
    )


def parse_cases(data: Any) -> list[EvalCase]:
    """Check a loaded case file (a mapping with version and cases) and return its cases."""
    if not isinstance(data, dict):
        raise CaseFileError("the case file must be a mapping with 'version' and 'cases'")
    if data.get("version") != CASES_VERSION:
        raise CaseFileError(f"unsupported case file version {data.get('version')!r}")
    raw_cases = data.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise CaseFileError("'cases' must be a non-empty list")
    cases = [_parse_case(raw, i) for i, raw in enumerate(raw_cases)]
    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            raise CaseFileError(f"duplicate case id '{case.id}'")
        seen.add(case.id)
    return cases


def load_cases(path: str | Path | None = None) -> list[EvalCase]:
    """
    Load a case file. With no path, load the cases shipped with ros2_lingua_core.

    Needs PyYAML (pip install "ros2_lingua_core[eval]").
    """
    try:
        import yaml
    except ImportError:
        raise ImportError(
            'Loading cases needs PyYAML. Install with: pip install "ros2_lingua_core[eval]"'
        ) from None
    if path is None:
        text = resources.files(__package__).joinpath("cases.yaml").read_text(encoding="utf-8")
    else:
        text = Path(path).read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise CaseFileError(f"the case file is not valid YAML: {e}") from None
    return parse_cases(data)
