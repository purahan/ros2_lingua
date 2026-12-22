"""
The dispatcher's configuration from outside the constructor: a
dispatch_config_module, and the recovery.* parameters. The node decides the
precedence (constructor, then the module, then the parameters).
"""

import importlib
import json
from collections.abc import Callable
from typing import Any

from ros2_lingua.dispatch_config import DispatchConfig
from ros2_lingua_core import RecoveryConfig, RecoveryPlanner


def load_config_module(
    module_path: str,
    node: Any,
    grounding: Any,
    set_config: Callable[[DispatchConfig], None] | None,
    set_planner: Callable[[RecoveryPlanner], None] | None,
) -> None:
    """
    Import dispatch_config_module and use what it defines:
    make_dispatch_config(node) -> DispatchConfig is passed to set_config,
    then make_recovery_planner(node, grounding) -> RecoveryPlanner to
    set_planner. The config is set before the planner is made, so the
    planner's factory can see it.

    Pass None for set_config or set_planner when the constructor already
    gave one; that function is then not called. Raises RuntimeError if the
    module can't be imported, defines neither function, or one returns the
    wrong type.
    """
    try:
        module = importlib.import_module(module_path)
    except Exception as e:
        raise RuntimeError(f"dispatch_config_module: cannot import '{module_path}': {e}") from e

    make_config = getattr(module, "make_dispatch_config", None)
    make_planner = getattr(module, "make_recovery_planner", None)
    if not callable(make_config) and not callable(make_planner):
        raise RuntimeError(
            f"dispatch_config_module '{module_path}' defines neither "
            "make_dispatch_config(node) nor make_recovery_planner(node, grounding)."
        )

    if callable(make_config) and set_config is not None:
        config = make_config(node)
        if not isinstance(config, DispatchConfig):
            raise RuntimeError(
                f"{module_path}.make_dispatch_config() returned "
                f"{type(config).__name__}, not a DispatchConfig."
            )
        set_config(config)

    if callable(make_planner) and set_planner is not None:
        planner = make_planner(node, grounding)
        if not isinstance(planner, RecoveryPlanner):
            raise RuntimeError(
                f"{module_path}.make_recovery_planner() returned "
                f"{type(planner).__name__}, not a RecoveryPlanner."
            )
        set_planner(planner)


def planner_from_parameters(param: Callable[[str], Any], grounding: Any) -> RecoveryPlanner:
    """
    Build a RecoveryPlanner from the recovery.* parameters. param(name)
    returns the value of recovery.<name>; grounding replans and tracks state
    (the node's RemoteGrounding). Raises ValueError for an invalid value.
    """
    max_retries = param("max_retries")
    max_replans = param("max_replans")
    if max_retries < 0 or max_replans < 0:
        raise ValueError("recovery.max_retries and recovery.max_replans must be >= 0")
    try:
        fallback_params = json.loads(param("safe_fallback_params"))
    except json.JSONDecodeError as e:
        raise ValueError(f"recovery.safe_fallback_params is not valid JSON: {e}") from e
    if not isinstance(fallback_params, dict):
        raise ValueError("recovery.safe_fallback_params must be a JSON object")

    config = RecoveryConfig(
        max_retries=max_retries,
        enable_replan=param("enable_replan"),
        safe_fallback=param("safe_fallback").strip() or None,
        safe_fallback_params=fallback_params,
        max_replans=max_replans,
    )
    return RecoveryPlanner(config, grounding_engine=grounding, registry=grounding)
