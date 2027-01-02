# Changelog

All notable changes to ros2_lingua. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/). Before 1.0, a minor version (0.x.0) may contain breaking changes; they are listed under "Upgrading".

## [Unreleased]

## [0.3.0] - 2027-01-02

0.3.0 makes grounding more reliable. The LLM is now asked for a plan that follows a schema, there is an evaluation to measure how well a model grounds instructions, and the default models are current again: the old Claude default no longer exists, and OpenAI shuts down `gpt-4o` on January 14, 2027. Plans have a length and time limit, nodes stop cleanly, C++ robots can serve actions, and the core is on PyPI.

### Upgrading from 0.2.0

- **New default models**: `granite4.1:8b` for `OllamaBackend` and the mock demo (was `llama3.1`; run `ollama pull granite4.1:8b`), `claude-sonnet-5-6` for `AnthropicBackend` (`claude-sonnet-4-20250514` was retired in June 2026, so the old default fails), and `gpt-6.2-sol` for `OpenAIBackend` (`gpt-4o` shuts down on January 14, 2027). Plans may differ from before. To keep another model, set `llm_model` ([#94](https://github.com/purahan/ros2_lingua/issues/94)).
- **Plans are now limited by default** to 20 steps and 600 seconds, through the grounding node and the dispatcher. If your robot runs longer plans, raise `max_plan_steps` and `max_plan_duration_sec`, or set them to `0` to turn the limits off. `GroundingEngine` used on its own is unchanged: its `max_plan_steps` defaults to `0` ([#104](https://github.com/purahan/ros2_lingua/issues/104)).
- **The names deprecated in 0.2.0 are gone.** Importing `DispatchError`, `StepTimeoutError`, `StepFailedError` or `RecoveryExhaustedError` is now an `ImportError`, and `RecoveryConfig(abort_on_fallback_failure=...)` a `TypeError`. Nothing ever raised the errors or read the option, so delete them from your code ([#93](https://github.com/purahan/ros2_lingua/issues/93)).

### Added

- Structured output: the OpenAI, Anthropic and Ollama backends ask the provider for a reply that follows a JSON Schema of the plan, built from the registry (OpenAI Structured Outputs, Anthropic structured outputs, Ollama's `format`). If the provider rejects the schema, grounding falls back to plain JSON replies. Turn it off with `structured_output=False` on a backend or `GroundingEngine`, or the grounding node's `structured_output` parameter. Custom backends can opt in with `complete_structured()`. Adds `CapabilityRegistry.to_plan_schema()`, `offered_capabilities()`, `PlanSchema`, `build_plan_schema()` and `StructuredOutputError` ([#95](https://github.com/purahan/ros2_lingua/issues/95)).
- Limits on a whole plan: `max_plan_steps` (default 20) and `max_plan_duration_sec` (default 600) on the dispatcher, and `max_plan_steps` on the grounding node and `GroundingEngine`. A longer plan runs nothing (`plan_too_long`); a plan that runs out of time has its step cancelled on the robot, runs the safe fallback if one is set, and fails (`plan_timeout`). `0` turns either limit off; both are launch arguments. Adds `ErrorCode.PLAN_TOO_LONG` and `ErrorCode.PLAN_TIMEOUT` ([#104](https://github.com/purahan/ros2_lingua/issues/104)).
- `lingua::LinguaActionServer` in `ros2_lingua_cpp`: the C++ version of `LinguaActionServer`. It serves the generic `LinguaAction` on `<node name>/lingua` with one handler per capability, runs each goal off the executor, and ends a cancelled goal CANCELED. `ros2_lingua_cpp` now depends on `rclcpp_action` ([#96](https://github.com/purahan/ros2_lingua/issues/96)).
- A grounding evaluation: `python -m ros2_lingua_core.eval --backend ollama --model granite4.1:8b` runs 54 instructions for the mock robot through `GroundingEngine` and reports exact-plan, rejection and feasibility accuracy, invalid-response and hallucination rates, and latency, with `--json` for the full results. No ROS needed. The cases are in `ros2_lingua_core/eval/cases.yaml`; CI runs them against the mock backend. Loading cases needs PyYAML: the new `eval` extra, and `python3-yaml` in `package.xml` ([#97](https://github.com/purahan/ros2_lingua/issues/97)).
- `ros2_lingua_core` can be installed without ROS: `pip install ros2-lingua-core`, with the `openai`, `anthropic`, `ollama`, `all` and `eval` extras. Each release from now on is published to PyPI. It no longer requires `setuptools` at runtime ([#111](https://github.com/purahan/ros2_lingua/issues/111)).

### Changed

- With structured output, the LLM can only name capabilities offered by the tag filter (the prompt already said so); before, a reply naming a registered capability outside the filter was accepted ([#95](https://github.com/purahan/ros2_lingua/issues/95)).

### Fixed

- `demo.launch.py llm_backend:=openai` (or `anthropic`) without `llm_model` uses that backend's default model. Before, it asked the provider for `llama3.1` ([#94](https://github.com/purahan/ros2_lingua/issues/94)).
- `AnthropicBackend` and `OpenAIBackend` work with current models and SDKs, which reject `temperature`: it is no longer sent. `AnthropicBackend` also skips thinking blocks when it reads a reply, and its `max_tokens` default is 16000 instead of 1024, because thinking counts towards it ([#94](https://github.com/purahan/ros2_lingua/issues/94)).
- The grounding, dispatcher and mock nodes shut down cleanly on SIGINT and SIGTERM. rclpy's signal handling could free memory that its signal thread was still reading, so a node sometimes crashed on exit (seen on Lyrical), and a busy node could exit with a traceback. The nodes now handle the signals themselves, through `ros2_lingua.node_runner.run_node()`.
- Stopping the dispatcher in the middle of a plan now ends the plan properly: it cancels the step on the robot, waits up to 2 seconds for the robot to stop, reports `CANCELLED`, and answers the `lingua/execute` client. Before, it exited after 5 seconds with a traceback and never reported the outcome. A step is also no longer sent if the plan was cancelled while waiting for the robot's server to appear.

## [0.2.0] - 2026-12-07

0.1.0 was a working prototype. 0.2.0 makes it safe to point at a robot: steps really run on the robot and fail closed, plans are checked before anything moves, failures can be recovered from, and a person can approve plans first. The stabilization work is tracked in [#53](https://github.com/purahan/ros2_lingua/issues/53).

### Upgrading from 0.1.0

- **Steps really run now, and fail closed.** In 0.1.0 the dispatcher logged each step and reported it successful without calling anything. It now calls the capability's `LinguaAction`/`LinguaService` server, a `DispatchConfig` mapping or your subclass, and a step whose server isn't available **fails**. Set `allow_demo_mode:=true` to simulate missing servers (never on a real robot). ([#61](https://github.com/purahan/ros2_lingua/pull/61), [#73](https://github.com/purahan/ros2_lingua/pull/73))
- **The API key is no longer a ROS parameter.** `llm_api_key` was visible through `ros2 param` and in logs. Export `LINGUA_LLM_API_KEY` in the grounding node's environment instead.
- **The dispatcher rejects plans that don't match the registry.** Every step must name a registered capability, routing must match, and parameters must be valid; otherwise nothing runs. Setups that publish plans without a grounding node can set `verify_plans:=false`. ([#91](https://github.com/purahan/ros2_lingua/pull/91))
- **`/lingua/ground` reports `success=false` when no dispatcher is listening.** Check `dispatched` and `error_code` in the response. ([#81](https://github.com/purahan/ros2_lingua/pull/81))
- **`/lingua/capabilities` is reliable + transient-local.** If you publish to it yourself, use a transient-local publisher, or the dispatcher won't receive it. ([#81](https://github.com/purahan/ros2_lingua/pull/81))
- **The CLI takes a subcommand and asks before running.** `cli "instruction"` is now `cli ground "instruction"`; it shows the plan and asks `Execute? [y/N]`. Pass `--yes` to skip the question. ([#18](https://github.com/purahan/ros2_lingua/pull/18), [#83](https://github.com/purahan/ros2_lingua/pull/83))
- **Interfaces changed.** `GroundInstruction`, `ExecutionStatus` and `Replan` gained fields, and there is a new `ExecutePlan` action. Rebuild every package that uses `ros2_lingua_interfaces`.
- **C++:** `lingua::CapabilityParameter::default_value` is a JSON value (`0.5`, `true`, `"auto"`) instead of a string; an empty string still means "no default". ([#80](https://github.com/purahan/ros2_lingua/pull/80))
- **Mock nodes:** `navigate_to_location` only accepts the map's known locations, and `place_object` only accepts `table` or `shelf`. ([#80](https://github.com/purahan/ros2_lingua/pull/80), [#90](https://github.com/purahan/ros2_lingua/pull/90))

### Deprecated

These still work in 0.2.0 but warn, and will be removed in 0.3.0 ([#86](https://github.com/purahan/ros2_lingua/pull/86)):

- `DispatchError`, `StepTimeoutError`, `StepFailedError`, `RecoveryExhaustedError`. Nothing ever raised them: the dispatcher reports failures through `ExecutionStatus` and the `/lingua/execute` result. Importing them emits a `DeprecationWarning`.
- `RecoveryConfig.abort_on_fallback_failure`. It was never read: a plan always ends after its fallback runs. Setting it to `False` warns.

### Added

**Planning**
- Parameter limits: `minimum`, `maximum` and `enum` on `CapabilityParameter`, shown to the LLM and enforced ([#80](https://github.com/purahan/ros2_lingua/pull/80)).
- State tokens with arguments, such as `at({location_name})`, and `delete_conditions` for what a capability makes false. The chainer binds parameters when it inserts a step: "place it on the shelf" while at the table inserts `navigate(shelf)`. Adds `CapabilityRegistry.resolve_steps()` ([#90](https://github.com/purahan/ros2_lingua/pull/90)).
- Machine-readable errors: every infeasible plan carries an `ErrorCode`, also returned in `GroundInstruction.Response.error_code`. `plan.raise_if_infeasible()` raises the matching exception ([#86](https://github.com/purahan/ros2_lingua/pull/86)).
- Optional plan cache in `GroundingEngine` (`cache_ttl_sec`), isolated and bounded ([#62](https://github.com/purahan/ros2_lingua/pull/62)).

**Execution**
- Plan IDs on every plan, `ExecutionStatus` (with `step_index` and `message`) and the ground response ([#81](https://github.com/purahan/ros2_lingua/pull/81)).
- The `lingua/execute` action (`ExecutePlan`): run a plan, follow per-step feedback, get the outcome, cancel by cancelling the goal ([#81](https://github.com/purahan/ros2_lingua/pull/81)).
- `/lingua/cancel`, and preemption: a newer plan cancels the running one, including the in-flight goal on the robot.
- Recovery from the launch file: retry, replan through the new `/lingua/replan` service, then a safe fallback. Configured with `recovery.*` parameters, or a custom planner ([#59](https://github.com/purahan/ros2_lingua/pull/59), [#82](https://github.com/purahan/ros2_lingua/pull/82)).
- `dispatch_config_module`: load a `DispatchConfig` (and optionally a recovery planner) from a Python module, with no custom entry point ([#82](https://github.com/purahan/ros2_lingua/pull/82)).
- Plan checks in the dispatcher: every plan, however it arrives, is checked against the registry before it runs ([#91](https://github.com/purahan/ros2_lingua/pull/91)).

**Human approval**
- `auto_execute` on the grounding node (default `true`) and `plan_only` on `GroundInstruction`: review a plan before the robot moves, then run it through `lingua/execute`. The README documents the trust model ([#83](https://github.com/purahan/ros2_lingua/pull/83)).

**Integration**
- `lingua.launch.py`, and `robot_namespace` for running several robots in one graph.
- Header-only C++ bindings (`ros2_lingua_cpp`): `lingua::LinguaMixin<rclcpp::Node>` and `lingua::Capability`.
- `LinguaActionServer`, `DispatchConfig` and `LinguaMixin` exported from the `ros2_lingua` package root ([#56](https://github.com/purahan/ros2_lingua/pull/56)).
- Automatic re-registration when the grounding node restarts.

**Tools**
- CLI: `ground` and `list-capabilities` subcommands, `--namespace`, `--tag`, `--yes`, `--grounding-timeout` ([#18](https://github.com/purahan/ros2_lingua/pull/18), [#21](https://github.com/purahan/ros2_lingua/pull/21), [#83](https://github.com/purahan/ros2_lingua/pull/83)).
- The dashboard shows real execution from `/lingua/execution_status`: retries, replans, fallbacks, failures and error codes. `?ns=` and `?rosbridge=` select the robot and the rosbridge address ([#85](https://github.com/purahan/ros2_lingua/pull/85)).
- The project website is generated from the README, and CI fails if it falls behind ([#88](https://github.com/purahan/ros2_lingua/pull/88), [#89](https://github.com/purahan/ros2_lingua/pull/89)).

### Fixed

- Auto-inserted prerequisite steps are validated; a missing required parameter makes the plan infeasible instead of reaching the robot ([#77](https://github.com/purahan/ros2_lingua/pull/77)).
- The robot's symbolic state is kept across replanning, instead of being reset ([#78](https://github.com/purahan/ros2_lingua/pull/78)).
- `tag_filter` works from ROS callers, and replans use the same filter ([#79](https://github.com/purahan/ros2_lingua/pull/79)).
- The grounding node stays responsive while an LLM call is in flight ([#63](https://github.com/purahan/ros2_lingua/pull/63)).
- Plans run on a worker thread: cancellation works mid-step, and timeouts cancel the goal on the robot ([#61](https://github.com/purahan/ros2_lingua/pull/61)).
- The CLI receives `ExecutionStatus` instead of hanging until its timeout ([#70](https://github.com/purahan/ros2_lingua/pull/70)).
- Malformed LLM responses are rejected ([#55](https://github.com/purahan/ros2_lingua/pull/55)), and so are non-finite or bool values for numeric parameters.
- Layered LLM retries no longer multiply, and the Ollama and Anthropic settings are honoured ([#57](https://github.com/purahan/ros2_lingua/pull/57), [#60](https://github.com/purahan/ros2_lingua/pull/60)).
- The C++ mixin no longer spins from inside callbacks ([#76](https://github.com/purahan/ros2_lingua/pull/76)).
- Package metadata declares maintainers and dependencies, so `rosdep install` works ([#64](https://github.com/purahan/ros2_lingua/pull/64)).
- The README matches the code: every example was run against a fresh build ([#87](https://github.com/purahan/ros2_lingua/pull/87)).

### Testing

- The integration tests check what they claim: no assertion is skipped because a plan happened to be infeasible, and each test fails when its feature is broken ([#84](https://github.com/purahan/ros2_lingua/pull/84)).
- End-to-end tests drive the dispatcher and the mock robot ([#73](https://github.com/purahan/ros2_lingua/pull/73)).
- CI lints every Python package, runs the ROS tests on Humble and Jazzy, and checks the website ([#74](https://github.com/purahan/ros2_lingua/pull/74)).

## [0.1.0] - 2026-05-08

First release: the capability schema, registry, backward-chaining grounding engine and LLM backends, ROS 2 grounding and dispatcher nodes, mock robot nodes, a CLI and a web dashboard.

[0.3.0]: https://github.com/purahan/ros2_lingua/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/purahan/ros2_lingua/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/purahan/ros2_lingua/releases/tag/v0.1.0
