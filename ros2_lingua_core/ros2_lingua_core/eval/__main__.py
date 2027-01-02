"""
python -m ros2_lingua_core.eval: run the grounding evaluation against a backend.

    python -m ros2_lingua_core.eval --backend mock
    python -m ros2_lingua_core.eval --backend ollama --model granite4.1:8b
    LINGUA_LLM_API_KEY=sk-... python -m ros2_lingua_core.eval --backend openai --model gpt-6.2-sol \\
        --json results.json

No ROS needed. Real backends cost money and give different answers from run
to run; the mock backend checks the runner and the cases, not a model.
"""

import argparse
import datetime
import json
import os
import platform
import sys
from typing import Any

from .. import __version__
from ..backends import AnthropicBackend, OllamaBackend, OpenAIBackend
from ..grounding import LLMBackend
from .cases import CASES_VERSION, CaseFileError, load_cases
from .runner import (
    DEFAULT_MAX_PLAN_STEPS,
    CaseResult,
    format_summary,
    results_to_dict,
    run_eval,
    summarize,
)

BACKENDS = ("mock", "openai", "anthropic", "ollama")

# Where each backend looks for an API key, in order
_KEY_VARS = {
    "openai": ("LINGUA_LLM_API_KEY", "OPENAI_API_KEY"),
    "anthropic": ("LINGUA_LLM_API_KEY", "ANTHROPIC_API_KEY"),
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ros2_lingua_core.eval",
        description="Run the grounding evaluation set against an LLM backend.",
    )
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--model", default="", help="model name (default: the backend's)")
    parser.add_argument(
        "--host", default="http://localhost:11434", help="Ollama host (ollama only)"
    )
    parser.add_argument(
        "--timeout", type=float, default=None, help="seconds per LLM call (default: the backend's)"
    )
    parser.add_argument(
        "--cases", default=None, help="case file (default: the cases shipped with the package)"
    )
    parser.add_argument(
        "--case", action="append", default=[], metavar="ID", help="run only this case (repeatable)"
    )
    parser.add_argument(
        "--category", action="append", default=[], help="run only this category (repeatable)"
    )
    parser.add_argument(
        "--no-structured-output",
        action="store_true",
        help="ask for plain JSON replies instead of schema-constrained ones",
    )
    parser.add_argument(
        "--max-plan-steps",
        type=int,
        default=DEFAULT_MAX_PLAN_STEPS,
        help=f"GroundingEngine max_plan_steps, 0 for no limit (default: {DEFAULT_MAX_PLAN_STEPS})",
    )
    parser.add_argument("--json", metavar="PATH", help="write the results to this file")
    parser.add_argument("--quiet", action="store_true", help="print only failures and the summary")
    parser.add_argument(
        "--fail-under",
        type=float,
        default=None,
        metavar="PERCENT",
        help="exit with status 1 if fewer than this percent of cases pass",
    )
    return parser


def _api_key(backend: str) -> str:
    for var in _KEY_VARS[backend]:
        if os.environ.get(var):
            return os.environ[var]
    raise SystemExit(f"Set {' or '.join(_KEY_VARS[backend])} to use the {backend} backend.")


def _make_backend(args: argparse.Namespace) -> LLMBackend | None:
    options: dict[str, Any] = {"structured_output": not args.no_structured_output}
    if args.model:
        options["model"] = args.model
    if args.timeout is not None:
        options["timeout_sec"] = args.timeout
    if args.backend == "mock":
        return None
    if args.backend == "openai":
        return OpenAIBackend(api_key=_api_key("openai"), **options)
    if args.backend == "anthropic":
        return AnthropicBackend(api_key=_api_key("anthropic"), **options)
    return OllamaBackend(host=args.host, **options)


def _model_name(backend: LLMBackend | None, args: argparse.Namespace) -> str:
    if backend is None:
        return ""
    return args.model or str(getattr(backend, "_model", ""))


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.max_plan_steps < 0:
        raise SystemExit("--max-plan-steps must be 0 or more")

    try:
        cases = load_cases(args.cases)
    except (CaseFileError, OSError, ImportError) as e:
        print(f"Can't load cases: {e}", file=sys.stderr)
        return 2
    if args.case:
        unknown = sorted(set(args.case) - {c.id for c in cases})
        if unknown:
            print(f"Unknown case ids: {', '.join(unknown)}", file=sys.stderr)
            return 2
        cases = [c for c in cases if c.id in args.case]
    if args.category:
        cases = [c for c in cases if c.category in args.category]
    if not cases:
        print("No cases to run.", file=sys.stderr)
        return 2

    try:
        backend = _make_backend(args)
    except ImportError as e:
        print(str(e), file=sys.stderr)
        return 2
    model = _model_name(backend, args)
    label = args.backend + (f" ({model})" if model else "")
    print(f"Running {len(cases)} cases against {label}\n", flush=True)

    def report(result: CaseResult) -> None:
        if result.passed and args.quiet:
            return
        status = "PASS" if result.passed else "FAIL"
        lines = [f"{status}  {result.case_id:<34} {result.latency_sec:6.2f} s"]
        if not result.passed:
            lines += [f"      {result.instruction}", f"      {result.failure}"]
        # Flushed so a slow run shows progress even when output is redirected
        print("\n".join(lines), flush=True)

    started = datetime.datetime.now(datetime.timezone.utc)
    results = run_eval(
        cases,
        backend,
        structured_output=not args.no_structured_output,
        max_plan_steps=args.max_plan_steps,
        on_result=report,
    )
    summary = summarize(results)
    print()
    print(format_summary(summary))

    if args.json:
        run_info = {
            "backend": args.backend,
            "model": model,
            "structured_output": not args.no_structured_output,
            "max_plan_steps": args.max_plan_steps,
            "cases_version": CASES_VERSION,
            "cases_file": args.cases or "(shipped)",
            "started_at": started.isoformat(timespec="seconds"),
            "ros2_lingua_core": __version__,
            "python": platform.python_version(),
        }
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(results_to_dict(results, summary, run_info), f, indent=2)
            f.write("\n")
        print(f"\nWrote {args.json}")

    if args.fail_under is not None and 100 * summary.pass_rate < args.fail_under:
        print(
            f"\n{100 * summary.pass_rate:.1f}% of cases passed, under --fail-under {args.fail_under}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
