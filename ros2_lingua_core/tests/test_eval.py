"""Tests for ros2_lingua_core.eval: the grounding evaluation set and runner."""

import ast
import json
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

from ros2_lingua_core import ActionPlan, ActionStep, ErrorCode, MockBackend  # noqa: E402
from ros2_lingua_core.eval import (  # noqa: E402
    CATEGORIES,
    DEFAULT_STATE,
    CaseFileError,
    ExpectedStep,
    load_cases,
    mock_reply,
    mock_robot_capabilities,
    mock_robot_registry,
    parse_cases,
    plan_matches,
    run_eval,
    score_case,
    summarize,
)
from ros2_lingua_core.eval import robot as eval_robot  # noqa: E402
from ros2_lingua_core.eval.__main__ import main  # noqa: E402

MOCK_NODES = Path(__file__).resolve().parents[2] / "ros2_lingua_mock" / "ros2_lingua_mock"


def _cases(*raw_cases):
    return parse_cases({"version": 1, "cases": list(raw_cases)})


def _case(**overrides):
    raw = {
        "id": "c",
        "category": "simple",
        "instruction": "go to the kitchen",
        "expect": {"plan": [{"navigate_to_location": {"location_name": "kitchen"}}]},
    }
    raw.update(overrides)
    return raw


def _plan(*steps, feasible=True, error_code=None, reason=""):
    return ActionPlan(
        steps=[ActionStep(name, params) for name, params in steps],
        original_instruction="x",
        feasible=feasible,
        error_code=error_code,
        reason=reason,
    )


# ------------------------------------------------------------------ the shipped cases


class TestShippedCases:
    def test_load(self):
        cases = load_cases()
        assert 40 <= len(cases) <= 80
        assert {c.category for c in cases} == set(CATEGORIES)
        assert any(c.expect_feasible for c in cases)
        assert any(not c.expect_feasible for c in cases)

    def test_every_case_passes_with_the_mock_backend(self):
        # The mock replies with each case's expected plan, so this checks that
        # every expected plan gets through the engine unchanged.
        results = run_eval(load_cases())
        failures = [f"{r.case_id}: {r.failure}" for r in results if not r.passed]
        assert failures == []

    def test_every_case_passes_without_structured_output(self):
        results = run_eval(load_cases(), structured_output=False)
        assert all(r.passed for r in results)

    def test_capabilities_and_parameters_exist(self):
        capabilities = {c.name: c for c in mock_robot_capabilities()}
        for case in load_cases():
            for plan in case.plans:
                for step in plan:
                    assert step.capability_name in capabilities, case.id
                    known = {p.name for p in capabilities[step.capability_name].parameters}
                    assert set(step.parameters) <= known, case.id


# ----------------------------------------------------- the robot matches ros2_lingua_mock


def _literal(node):
    try:
        return ast.literal_eval(node)
    except ValueError:
        return None


def _mock_node_capabilities():
    """Capability(...) calls in the mock nodes, as {name: {keyword: literal value}}."""
    found = {}
    for path in sorted(MOCK_NODES.glob("*_node.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "Capability":
                fields = {kw.arg: kw.value for kw in node.keywords}
                found[_literal(fields["name"])] = fields
    return found


def _module_dict_keys(filename, name):
    tree = ast.parse((MOCK_NODES / filename).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == name:
            return list(_literal(node.value))
    raise AssertionError(f"{name} not found in {filename}")


@pytest.mark.skipif(not MOCK_NODES.is_dir(), reason="ros2_lingua_mock is not next to this package")
class TestRobotMatchesMockNodes:
    def test_locations_and_objects(self):
        locations = _module_dict_keys("navigation_node.py", "LOCATION_WALK_TIMES")
        objects = _module_dict_keys("manipulation_node.py", "OBJECT_PICK_TIMES")
        assert locations == eval_robot.LOCATIONS
        assert objects == eval_robot.OBJECTS

    def test_capabilities(self):
        nodes = _mock_node_capabilities()
        ours = {c.name: c for c in mock_robot_capabilities()}
        assert set(ours) == set(nodes)
        for name, capability in ours.items():
            fields = nodes[name]
            for key in ("preconditions", "postconditions", "delete_conditions", "tags"):
                if key in fields:
                    assert getattr(capability, key) == _literal(fields[key]), (name, key)
                else:
                    assert not getattr(capability, key), (name, key)
            params = [
                {kw.arg: _literal(kw.value) for kw in p.keywords} for p in fields["parameters"].elts
            ]
            assert [p.name for p in capability.parameters] == [p["name"] for p in params], name
            for ours_param, theirs in zip(capability.parameters, params, strict=True):
                for key in ("type", "required", "default", "minimum", "maximum"):
                    if key in theirs:
                        assert getattr(ours_param, key) == theirs[key], (name, ours_param.name, key)
                if theirs.get("enum") is not None:
                    assert ours_param.enum == theirs["enum"], (name, ours_param.name)


class TestRobot:
    def test_default_state(self):
        assert mock_robot_registry().get_state() == set(DEFAULT_STATE)

    def test_given_state(self):
        assert mock_robot_registry(["robot_is_balanced"]).get_state() == {"robot_is_balanced"}


# ------------------------------------------------------------------ case file parsing


class TestParseCases:
    def test_plan_steps(self):
        (case,) = _cases(
            _case(
                expect={"plan": ["stabilize_robot", {"navigate_to_location": {"speed": 1.0}}]},
                state=["arm_is_free"],
                tags=["navigation"],
            )
        )
        assert case.expect_feasible
        assert case.plans == (
            (ExpectedStep("stabilize_robot"), ExpectedStep("navigate_to_location", {"speed": 1.0})),
        )
        assert case.state == ("arm_is_free",)
        assert case.tags == ("navigation",)

    def test_any_of(self):
        (case,) = _cases(_case(expect={"any_of": [["return_to_home"], ["stabilize_robot"]]}))
        assert len(case.plans) == 2

    def test_infeasible(self):
        (case,) = _cases(_case(expect={"feasible": False, "error_codes": ["llm_declined"]}))
        assert not case.expect_feasible
        assert case.error_codes == ("llm_declined",)

    def test_step_with_null_parameters(self):
        (case,) = _cases(_case(expect={"plan": [{"say": None}]}))
        assert case.plans[0][0] == ExpectedStep("say")

    @pytest.mark.parametrize(
        "data, message",
        [
            ([], "mapping"),
            ({"version": 2, "cases": [_case()]}, "version"),
            ({"version": 1, "cases": []}, "non-empty"),
            ({"version": 1, "cases": [_case(), _case()]}, "duplicate"),
            ({"version": 1, "cases": [_case(id="")]}, "needs an id"),
            ({"version": 1, "cases": [_case(category="weird")]}, "category"),
            ({"version": 1, "cases": [_case(instruction=" ")]}, "instruction"),
            ({"version": 1, "cases": [_case(colour="red")]}, "unknown keys"),
            ({"version": 1, "cases": [_case(expect=None)]}, "expect mapping"),
            ({"version": 1, "cases": [_case(expect={})]}, "plan, any_of"),
            ({"version": 1, "cases": [_case(expect={"plan": []})]}, "non-empty list"),
            ({"version": 1, "cases": [_case(expect={"plan": [{"a": 1}]})]}, "capability name"),
            ({"version": 1, "cases": [_case(expect={"plan": [{"a": {}, "b": {}}]})]}, "name"),
            ({"version": 1, "cases": [_case(expect={"any_of": [["a"]]})]}, "at least two"),
            (
                {"version": 1, "cases": [_case(expect={"plan": ["a"], "any_of": [["a"], ["b"]]})]},
                "not both",
            ),
            (
                {"version": 1, "cases": [_case(expect={"plan": ["a"], "feasible": False})]},
                "also be infeasible",
            ),
            (
                {"version": 1, "cases": [_case(expect={"feasible": False, "error_codes": ["x"]})]},
                "unknown error codes",
            ),
            ({"version": 1, "cases": [_case(expect={"bogus": 1})]}, "unknown keys in expect"),
            ({"version": 1, "cases": [_case(state="balanced")]}, "list of non-empty strings"),
            ({"version": 1, "cases": [_case(mock_reply=[])]}, "mock_reply"),
        ],
    )
    def test_rejects(self, data, message):
        with pytest.raises(CaseFileError, match=message):
            parse_cases(data)

    def test_load_from_path(self, tmp_path):
        path = tmp_path / "cases.yaml"
        path.write_text(yaml.safe_dump({"version": 1, "cases": [_case()]}))
        assert [c.id for c in load_cases(path)] == ["c"]

    def test_load_invalid_yaml(self, tmp_path):
        path = tmp_path / "cases.yaml"
        path.write_text("cases: [unclosed")
        with pytest.raises(CaseFileError, match="not valid YAML"):
            load_cases(path)


# ------------------------------------------------------------------ scoring


class TestPlanMatches:
    def test_capabilities_in_order(self):
        expected = (ExpectedStep("a"), ExpectedStep("b"))
        assert plan_matches(expected, [{"capability_name": "a"}, {"capability_name": "b"}])
        assert not plan_matches(expected, [{"capability_name": "b"}, {"capability_name": "a"}])
        assert not plan_matches(expected, [{"capability_name": "a"}])

    def test_only_listed_parameters_are_checked(self):
        expected = (ExpectedStep("nav", {"location_name": "kitchen"}),)
        step = {"capability_name": "nav", "parameters": {"location_name": "kitchen", "speed": 0.5}}
        assert plan_matches(expected, [step])
        step["parameters"]["location_name"] = "door"
        assert not plan_matches(expected, [step])
        assert not plan_matches(expected, [{"capability_name": "nav", "parameters": {}}])

    @pytest.mark.parametrize(
        "expected, actual, match",
        [
            (1.0, 1, True),
            (1, 1.0, True),
            (0.5, 0.6, False),
            (True, 1, False),
            (True, True, True),
            ("Kitchen", " kitchen ", True),
            ("*", "anything", True),
            ("*", "", False),
            ("*", None, False),
            ([1, 2], [1, 2], True),
        ],
    )
    def test_values(self, expected, actual, match):
        steps = [{"capability_name": "s", "parameters": {"p": actual}}]
        assert plan_matches((ExpectedStep("s", {"p": expected}),), steps) is match


class TestScoreCase:
    def test_feasible_case_right_plan(self):
        (case,) = _cases(_case())
        result = score_case(
            case, _plan(("navigate_to_location", {"location_name": "kitchen"})), 0.5
        )
        assert result.passed and result.failure == ""
        assert result.latency_sec == 0.5

    def test_feasible_case_wrong_plan(self):
        (case,) = _cases(_case())
        result = score_case(case, _plan(("navigate_to_location", {"location_name": "door"})), 0)
        assert not result.passed
        assert "expected [navigate_to_location(location_name='kitchen')]" in result.failure

    def test_feasible_case_rejected(self):
        (case,) = _cases(_case())
        plan = _plan(feasible=False, error_code=ErrorCode.LLM_DECLINED, reason="no")
        assert "rejected (llm_declined)" in score_case(case, plan, 0).failure

    def test_infeasible_case_any_rejection(self):
        (case,) = _cases(_case(expect={"feasible": False}))
        for code in (ErrorCode.LLM_DECLINED, ErrorCode.INVALID_PARAMETERS):
            assert score_case(case, _plan(feasible=False, error_code=code), 0).passed

    def test_infeasible_case_accepted(self):
        (case,) = _cases(_case(expect={"feasible": False}))
        result = score_case(case, _plan(("say", {"message": "hi"})), 0)
        assert not result.passed
        assert "expected a rejection" in result.failure

    def test_infeasible_case_with_error_codes(self):
        (case,) = _cases(_case(expect={"feasible": False, "error_codes": ["llm_declined"]}))
        plan = _plan(feasible=False, error_code=ErrorCode.INVALID_PARAMETERS)
        assert "expected one of ['llm_declined']" in score_case(case, plan, 0).failure

    @pytest.mark.parametrize(
        "code", [ErrorCode.INVALID_LLM_RESPONSE, ErrorCode.LLM_ERROR, ErrorCode.INTERNAL_ERROR]
    )
    def test_failed_grounding_is_never_a_rejection(self, code):
        (case,) = _cases(_case(expect={"feasible": False}))
        result = score_case(case, _plan(feasible=False, error_code=code), 0)
        assert not result.passed
        assert result.failure.startswith("grounding failed")


class TestMockReply:
    def test_first_expected_plan(self):
        (case,) = _cases(_case(expect={"any_of": [[{"say": {"message": "hi"}}], ["stabilize"]]}))
        assert mock_reply(case)["steps"] == [
            {"capability_name": "say", "parameters": {"message": "hi"}}
        ]

    def test_decline(self):
        (case,) = _cases(_case(expect={"feasible": False}))
        assert mock_reply(case)["feasible"] is False

    def test_override(self):
        (case,) = _cases(_case(mock_reply={"feasible": False}))
        assert mock_reply(case) == {"feasible": False}


# ------------------------------------------------------------------ running


class TestRunEval:
    def test_uses_case_state_and_tag_filter(self):
        backend = MockBackend(
            json.dumps(
                {
                    "feasible": True,
                    "steps": [
                        {
                            "capability_name": "navigate_to_location",
                            "parameters": {"location_name": "door"},
                        }
                    ],
                }
            )
        )
        cases = _cases(
            _case(
                id="unbalanced",
                expect={
                    "plan": [
                        "stabilize_robot",
                        {"navigate_to_location": {"location_name": "door"}},
                    ]
                },
            ),
            _case(
                id="balanced",
                state=["robot_is_balanced"],
                tags=["navigation"],
                expect={"plan": [{"navigate_to_location": {"location_name": "door"}}]},
            ),
        )
        results = run_eval(cases, backend)
        assert [r.passed for r in results] == [True, True]
        # The tag filter reached the prompt: only navigation capabilities were offered
        prompt = backend.last_messages[0]["content"]
        assert "navigate_to_location" in prompt
        assert "pick_up_object" not in prompt

    def test_on_result(self):
        seen = []
        run_eval(_cases(_case()), on_result=seen.append)
        assert [r.case_id for r in seen] == ["c"]

    def test_invalid_reply_counts_as_failure(self):
        backend = MockBackend("not json")
        (result,) = run_eval(_cases(_case(expect={"feasible": False})), backend)
        assert result.error_code == ErrorCode.INVALID_LLM_RESPONSE
        assert not result.passed


class TestSummarize:
    def _result(self, case_raw, plan):
        (case,) = _cases(case_raw)
        return score_case(case, plan, 1.0)

    def test_rates(self):
        results = [
            self._result(
                _case(id="a"), _plan(("navigate_to_location", {"location_name": "kitchen"}))
            ),
            self._result(_case(id="b"), _plan(feasible=False, error_code=ErrorCode.LLM_DECLINED)),
            self._result(
                _case(id="c", category="impossible", expect={"feasible": False}),
                _plan(feasible=False, error_code=ErrorCode.UNKNOWN_CAPABILITY),
            ),
            self._result(
                _case(id="d", category="impossible", expect={"feasible": False}),
                _plan(feasible=False, error_code=ErrorCode.INVALID_LLM_RESPONSE),
            ),
        ]
        summary = summarize(results)
        assert (summary.cases, summary.passed) == (4, 2)
        assert summary.pass_rate == 0.5
        assert summary.plan_accuracy == 0.5
        assert summary.rejection_accuracy == 0.5
        # a: right, b: wrong, c: right, d: failed grounding counts as wrong
        assert summary.feasibility_accuracy == 0.5
        assert summary.invalid_response_rate == 0.25
        assert summary.hallucination_rate == 0.25
        assert summary.error_rate == 0.0
        assert summary.mean_latency_sec == 1.0
        assert summary.by_category == {
            "simple": {"cases": 2, "passed": 1},
            "impossible": {"cases": 2, "passed": 1},
        }

    def test_no_feasible_cases(self):
        results = [
            self._result(
                _case(expect={"feasible": False}),
                _plan(feasible=False, error_code=ErrorCode.LLM_DECLINED),
            )
        ]
        assert summarize(results).plan_accuracy is None

    def test_empty(self):
        with pytest.raises(ValueError):
            summarize([])


# ------------------------------------------------------------------ command line


class TestMain:
    def test_mock_run(self, capsys, tmp_path):
        out = tmp_path / "results.json"
        assert main(["--backend", "mock", "--json", str(out), "--fail-under", "100"]) == 0
        printed = capsys.readouterr().out
        assert "Passed:" in printed
        data = json.loads(out.read_text())
        assert data["run"]["backend"] == "mock"
        assert data["summary"]["pass_rate"] == 1.0
        assert len(data["results"]) == data["summary"]["cases"]

    def test_select_cases(self, capsys):
        assert main(["--backend", "mock", "--case", "go-to-kitchen", "--case", "say-hello"]) == 0
        assert "Running 2 cases" in capsys.readouterr().out

    def test_select_category(self, capsys):
        assert main(["--backend", "mock", "--category", "impossible", "--quiet"]) == 0
        printed = capsys.readouterr().out
        assert "PASS" not in printed
        assert "impossible" in printed

    def test_unknown_case(self, capsys):
        assert main(["--backend", "mock", "--case", "nope"]) == 2
        assert "Unknown case ids: nope" in capsys.readouterr().err

    def test_bad_case_file(self, tmp_path, capsys):
        path = tmp_path / "cases.yaml"
        path.write_text("version: 1\ncases: []\n")
        assert main(["--backend", "mock", "--cases", str(path)]) == 2
        assert "Can't load cases" in capsys.readouterr().err

    def test_fail_under(self, tmp_path, capsys):
        path = tmp_path / "cases.yaml"
        bad = _case(mock_reply={"feasible": False})
        path.write_text(yaml.safe_dump({"version": 1, "cases": [bad]}))
        assert main(["--backend", "mock", "--cases", str(path), "--fail-under", "50"]) == 1
        assert main(["--backend", "mock", "--cases", str(path)]) == 0

    def test_api_key_needed(self, monkeypatch):
        for var in ("LINGUA_LLM_API_KEY", "OPENAI_API_KEY"):
            monkeypatch.delenv(var, raising=False)
        with pytest.raises(SystemExit, match="LINGUA_LLM_API_KEY or OPENAI_API_KEY"):
            main(["--backend", "openai"])
