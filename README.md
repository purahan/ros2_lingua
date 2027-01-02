# ros2_lingua

> **Give your robot the ability to understand natural language on any ROS 2 platform.**

[![ROS 2](https://img.shields.io/badge/ROS%202-Humble%20%7C%20Jazzy%20%7C%20Lyrical-blue)](https://github.com/purahan/ros2_lingua/actions/workflows/integration-tests.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![C++](https://img.shields.io/badge/C%2B%2B-17-blue)](./ros2_lingua_cpp)
[![License](https://img.shields.io/badge/License-Apache%202.0-green)](./LICENSE)
[![Lint](https://img.shields.io/github/actions/workflow/status/purahan/ros2_lingua/lint.yml?branch=main&label=Lint)](https://github.com/purahan/ros2_lingua/actions)
[![Unit Tests](https://img.shields.io/github/actions/workflow/status/purahan/ros2_lingua/unit-tests.yml?branch=main&label=Unit%20Tests)](https://github.com/purahan/ros2_lingua/actions)
[![Integration Tests](https://img.shields.io/github/actions/workflow/status/purahan/ros2_lingua/integration-tests.yml?branch=main&label=Integration%20Tests)](https://github.com/purahan/ros2_lingua/actions)
[![Release](https://img.shields.io/github/v/release/purahan/ros2_lingua)](https://github.com/purahan/ros2_lingua/releases)
[![Issues](https://img.shields.io/github/issues/purahan/ros2_lingua)](https://github.com/purahan/ros2_lingua/issues)

📖 **[Full Documentation](https://purahan.github.io/ros2_lingua/)**

`ros2_lingua` is a ROS 2 library that bridges the gap between large language models (LLMs) and real robot control. Your nodes declare what they can do through a structured **capability schema**, and the grounding engine automatically translates natural language instructions into validated, dependency-aware execution plans that are dispatched over your existing ROS 2 actions and services.

```
User: "go pick up the bottle from the table"

        ┌──────────────────────────────┐
        │       Grounding Engine       │
        │   (+ Backward Chain Planner) │
        └──────────────────────────────┘
                       ↓
   Step 1 → stabilize_robot          [auto-chained prerequisite]
   Step 2 → navigate_to_location     { location_name: "table" }
   Step 3 → pick_up_object           { object_name: "bottle" }
                       ↓
        ┌──────────────────────────────┐
        │        Dispatcher Node       │
        │  ROS 2 Actions  │  Services  │
        └──────────────────────────────┘
```

---

## Table of Contents

- [Why ros2_lingua?](#why-ros2_lingua)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Capability Schema](#capability-schema)
- [Registry & State](#registry--state)
- [Grounding Engine](#grounding-engine)
- [Backward Chaining](#backward-chaining)
- [Integrating With Your Robot - Python](#integrating-with-your-robot---python)
- [Integrating With Your Robot - C++](#integrating-with-your-robot---c)
- [Reviewing Plans Before They Run](#reviewing-plans-before-they-run)
- [Multi-Robot Support](#multi-robot-support)
- [LLM Backends](#llm-backends)
- [Evaluating Grounding](#evaluating-grounding)
- [Recovery When a Step Fails](#recovery-when-a-step-fails)
- [Error Handling](#error-handling)
- [ROS 2 API Reference](#ros-2-api-reference)
- [Running Tests](#running-tests)
- [Trying It Without a Robot](#trying-it-without-a-robot)
- [Package Structure](#package-structure)
- [Citation](#citation)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

---

## Why ros2_lingua?

Most LLM-to-robot integrations today are one-off scripts i.e. they hardcode topic names, assume a fixed sequence of actions, and break the moment anything changes. There is no standard way for a ROS 2 node to tell the world what it can do, and no safe mechanism to validate what an LLM suggests before it executes on real hardware.

`ros2_lingua` solves this by introducing a **structured capability contract** between your nodes and the LLM. Nodes self-describe their abilities. Before a plan is sent anywhere, the engine checks every step the LLM suggests: the capability must be registered, its parameters must have the right types and stay within their limits, and its preconditions must be met or met by steps the engine inserts. (What this does and doesn't protect against is in the [trust model](#trust-model).)

---

## Key Features

- **Structured capability advertisement**: any ROS 2 node can declare what it can do, what it needs, and what it produces, in a schema the LLM understands
- **Automatic prerequisite chaining**: a backward-chaining planner resolves dependencies between capabilities automatically, so you never hardcode execution sequences
- **Hallucination protection**: every capability the LLM suggests is validated against the registered capability list before a single action is dispatched
- **Tag-based filtering**: annotate capabilities with standard tags (`Tags.LOCOMOTION`, `Tags.MANIPULATION`, etc.) and scope grounding to only relevant capability subsets
- **Parameter limits**: `minimum`, `maximum` and `enum` on parameters are shown to the LLM and enforced, so `speed=1e9` never reaches the robot
- **Machine-readable errors**: every infeasible plan carries an `ErrorCode` (`unknown_capability`, `invalid_parameters`, ...); call `raise_if_infeasible()` if you prefer exceptions
- **Recovery**: retry a failed step, replan from the robot's current state, or run a safe fallback, configured from the launch file
- **Human approval**: with `auto_execute:=false`, plans are shown first and run only when approved
- **Configurable retries**: `RetryConfig` with exponential back-off for flaky LLM backends or rate-limited APIs
- **Python and C++ support**: Python nodes use `LinguaMixin` and `LinguaActionServer`; C++ controller nodes get both from the header-only `ros2_lingua_cpp` package, no compilation overhead
- **Multi-robot namespace support**: run multiple grounding + dispatcher stacks in the same ROS 2 graph, each scoped to its own robot namespace
- **LLM-agnostic**: works with OpenAI, Anthropic Claude, local Ollama models, or any custom backend you implement
- **Robot-agnostic**: works on any ROS 2 robot: mobile manipulators, wheeled AMRs, robotic arms, drones, AUVs, humanoids
- **ROS-free core**: the schema, registry, and grounding engine have zero ROS 2 dependencies and can be unit tested independently (over 200 tests, run in a few seconds)
- **Mock package included**: `ros2_lingua_mock` ships full simulated nodes, a CLI tool, a web dashboard, and a one-command launch file so you can demo and develop without touching a real robot

---

## Architecture

`ros2_lingua` is split into two layers intentionally, the core logic is kept completely free of ROS 2 so it can be tested, extended, and reasoned about independently.

```
┌──────────────────────────────────────────────────────────────┐
│                    ros2_lingua_core                          │
│                  (No ROS 2 dependencies)                     │
│                                                              │
│   Capability / CapabilityParameter / Tags                    │
│   CapabilityRegistry    Backward Chain Planner               │
│   GroundingEngine       ActionPlan / ActionStep              │
│   LLM Backends          RetryConfig    LinguaError hierarchy │
└──────────────────────────────────────────────────────────────┘
                             ↕
┌──────────────────────────────────────────────────────────────┐
│                      ros2_lingua                             │
│                    (ROS 2 interface layer)                   │
│                                                              │
│   GroundingNode          DispatcherNode                      │
│   LinguaMixin (Python)   ros2_lingua_interfaces              │
└──────────────────────────────────────────────────────────────┘
         ↕                                    ↕
┌────────────────────────┐    ┌───────────────────────────────┐
│   ros2_lingua_cpp      │    │   ros2_lingua_mock (sim)      │
│   (header-only C++)    │    │   BalanceNode  NavNode        │
│   LinguaMixin for C++  │    │   ManipNode    SpeechNode     │
│   rclcpp nodes         │    │   CLI  Dashboard (port 8080)  │
└────────────────────────┘    └───────────────────────────────┘
                             ↕
┌──────────────────────────────────────────────────────────────┐
│                    Your Robot Nodes                          │
│   Python nodes  ·  C++ controller nodes  ·  Any combination  │
└──────────────────────────────────────────────────────────────┘
```

**`ros2_lingua_core`** handles all the intelligence i.e capability definitions, the registry, the grounding engine, backward chaining, LLM backends, retry logic, and the error hierarchy. Pure Python, no ROS.

**`ros2_lingua`** wraps the core in ROS 2 nodes and services i.e the `GroundingNode` exposes the engine as a service, the `DispatcherNode` executes plans on your robot, and `LinguaMixin` lets any Python node self-register its capabilities at boot.

**`ros2_lingua_cpp`** is a header-only C++ package that brings the same capability registration and `LinguaActionServer` to `rclcpp` nodes. Inherit `LinguaMixin` and add a `LinguaActionServer`, and your C++ controller can advertise its capabilities alongside Python nodes and run them when the dispatcher calls, with no runtime overhead.

**`ros2_lingua_mock`** is a fully functional simulation layer i.e mock robot nodes, a one-line CLI, a live web dashboard, and a launch file that starts the entire system in one command. Use it to explore the API without touching real hardware.

---

## Prerequisites

- ROS 2 Humble (Ubuntu 22.04), Jazzy (Ubuntu 24.04), or Lyrical (Ubuntu 26.04)
- Python 3.10+
- C++17 (included with ROS 2's toolchain, needed only for `ros2_lingua_cpp`)
- `rosbridge_suite` (for the web dashboard)
- At least one LLM backend:
  - [Ollama](https://ollama.com/), recommended for local use, no API key needed
  - OpenAI API key
  - Anthropic API key

Rolling is also tested in CI as an advisory check.

---

## Installation

```bash
# Create a ROS 2 workspace and clone the repository into it
mkdir -p ~/ros2_lingua_ws/src
cd ~/ros2_lingua_ws/src
git clone https://github.com/purahan/ros2_lingua.git

# Install the ROS dependencies (nlohmann-json for the C++ package,
# rosbridge for the web dashboard, test tools)
cd ~/ros2_lingua_ws
source /opt/ros/humble/setup.bash   # or use jazzy or lyrical in the path
sudo rosdep init                    # only the first time rosdep is used on this machine
rosdep update
rosdep install --from-paths src --ignore-src -y

# Install an LLM backend (pick one or more)
# Option A: Ollama (local, no API key, recommended)
curl -fsSL https://ollama.com/install.sh | sh
ollama pull granite4.1:8b

# Option B: OpenAI
pip install openai --break-system-packages

# Option C: Anthropic
pip install anthropic --break-system-packages

# Build
colcon build
source install/setup.bash
```

colcon finds all five packages inside the cloned repository, so there's nothing to copy.

### Only the core, without ROS

`ros2_lingua_core` is plain Python, so you can use it on its own in a simulator, a notebook or with other middleware. Releases after 0.2.0 are on PyPI:

```bash
pip install "ros2-lingua-core[ollama]"   # or [openai], [anthropic], [all]
```

0.2.0 isn't on PyPI. For the latest `main`, install from GitHub:

```bash
pip install "ros2-lingua-core[ollama] @ git+https://github.com/purahan/ros2_lingua.git#subdirectory=ros2_lingua_core"
```

In a ROS workspace, use the colcon build above instead: it includes the core.

---

## Quick Start

The fastest path to a running demo, no real robot required.

**Terminal 1: rosbridge**
```bash
ros2 launch rosbridge_server rosbridge_websocket_launch.xml
```

**Terminal 2: full demo stack**
```bash
ros2 launch ros2_lingua_mock demo.launch.py
```

**Terminal 3: send a natural language instruction**
```bash
ros2 run ros2_lingua_mock cli ground "go to the table and pick up the bottle"
```

Expected output:
```
✅  Plan generated, 3 step(s):

   1.  stabilize_robot        ← auto-chained prerequisite
   2.  navigate_to_location   params: {location_name: "table"}
   3.  pick_up_object         params: {object_name: "bottle"}

❓  Execute? [y/N] y

🚀  Dispatching to robot...
```

The CLI always shows the plan and asks before the robot moves. Pass `--yes` (or `-y`) to skip the question.

Open **http://localhost:8080** in your browser to see the live mission control dashboard: registered capabilities, the plan, and each step's real progress from `/lingua/execution_status`, including retries, replans, fallbacks, failures and cancellations. Plans started elsewhere, such as from the CLI, show up too.

The dashboard takes two optional settings in its URL: `ns` for a robot namespace, and `rosbridge` when rosbridge isn't on the machine serving the page (the default is port 9090 on that machine). For example: `http://localhost:8080/?ns=robot_1&rosbridge=ws://192.168.1.20:9090`.

To use a specific LLM backend with the demo, put the API key in the environment (it is never passed as a ROS parameter):
```bash
# OpenAI
export LINGUA_LLM_API_KEY=sk-...
ros2 launch ros2_lingua_mock demo.launch.py \
    llm_backend:=openai \
    llm_model:=gpt-6.2-sol

# Anthropic
export LINGUA_LLM_API_KEY=sk-ant-...
ros2 launch ros2_lingua_mock demo.launch.py \
    llm_backend:=anthropic \
    llm_model:=claude-sonnet-5-6
```

### Running only the grounding node (no mock stack)

```bash
# Ollama
ros2 run ros2_lingua grounding_node --ros-args \
    -p llm_backend:=ollama \
    -p llm_model:=granite4.1:8b

# OpenAI
export LINGUA_LLM_API_KEY=sk-...
ros2 run ros2_lingua grounding_node --ros-args \
    -p llm_backend:=openai \
    -p llm_model:=gpt-6.2-sol

# In a second terminal
ros2 run ros2_lingua dispatcher_node
```

### Sending a raw service call

```bash
ros2 service call /lingua/ground \
    ros2_lingua_interfaces/srv/GroundInstruction \
    "{instruction: 'go to the table and pick up the bottle'}"
```

To only offer the LLM capabilities with certain tags (untagged capabilities are always offered), pass `tag_filter`. An empty list means no filter. The filter is recorded in the plan, and replans use the same one.

```bash
ros2 service call /lingua/ground \
    ros2_lingua_interfaces/srv/GroundInstruction \
    "{instruction: 'go to the door', tag_filter: ['navigation']}"

# The same from the CLI (--tag is repeatable)
ros2 run ros2_lingua_mock cli ground --tag navigation "go to the door"
```

---

## Capability Schema

A `Capability` is the fundamental unit of `ros2_lingua` i.e the structured description of one thing a node can do.

```python
from ros2_lingua_core import Capability, CapabilityParameter, Tags

navigate = Capability(
    # Identity: used in plans and LLM prompts
    name="navigate_to_location",
    description="Moves the robot to a named location.",
    # ROS 2 interface: exactly one of these
    ros_action="robot/navigate_to_pose",  # or ros_service=
    # Input parameters
    parameters=[
        CapabilityParameter(
            name="location_name",
            type="string",
            description="Where to go",
            required=True,
            enum=["table", "door", "charging_dock"],  # only these values are accepted
        ),
        CapabilityParameter(
            name="speed",
            type="float",
            description="Speed as a fraction of maximum",
            required=False,
            default=0.5,
            minimum=0.1,  # inclusive bounds
            maximum=1.0,
        ),
    ],
    # Preconditions: must be true before this can run
    preconditions=["robot_is_balanced"],
    # Postconditions: become true after this runs; {location_name} is filled in
    # from the step's parameters, e.g. "at(table)"
    postconditions=["robot_at_location", "at({location_name})"],
    # Delete conditions: become false after this runs; {*} matches any value
    delete_conditions=["at({*})"],
    # Tags: for filtering and categorization
    tags=[Tags.LOCOMOTION, Tags.NAVIGATION],
)
```

> **Write `description` for the LLM, not for humans.** These fields are injected directly into the LLM prompt. Be specific. Mention example values. The more precise the description, the better the grounding quality.

**Parameter constraints are enforced, not just described.** `minimum` and `maximum` (for `float` and `int` parameters) and `enum` (for `string`, `float`, `int` and `bool` parameters) are shown to the LLM and checked by `ParameterValidator`. A value outside them makes the plan infeasible, so `speed=1e9` never reaches the robot. Registration fails if the constraints are malformed or the default doesn't satisfy them. In C++ the fields are `minimum`, `maximum` and `enum_values`.

### Standard Tags

| Constant | Value | Use for |
|---|---|---|
| `Tags.LOCOMOTION` | `"locomotion"` | Navigation, driving, walking |
| `Tags.MANIPULATION` | `"manipulation"` | Arms, grippers, pick/place |
| `Tags.BALANCE` | `"balance"` | Stabilization, posture |
| `Tags.SPEECH` | `"speech"` | TTS, STT, voice I/O |
| `Tags.PERCEPTION` | `"perception"` | Cameras, lidar, detection |
| `Tags.SAFETY` | `"safety"` | E-stop, collision avoidance |
| `Tags.INSPECTION` | `"inspection"` | ROVs, drones, industrial |

---

## Registry & State

The `CapabilityRegistry` is the single source of truth i.e it stores all registered capabilities and the robot's current symbolic state.

```python
from ros2_lingua_core import CapabilityRegistry

registry = CapabilityRegistry()

# --- Registration ---
registry.register(navigate)  # raises ValueError if it's malformed or already registered
registry.update(navigate)  # register or silently overwrite
registry.unregister("navigate_to_location")

# --- Querying ---
registry.get("navigate_to_location")
registry.get_all()
registry.get_by_tag("locomotion")
registry.get_by_tags(["locomotion", "manipulation"], match="any")  # default
registry.get_by_tags(["manipulation", "social"], match="all")
registry.get_all_tags()  # sorted unique tag list across all capabilities
registry.get_untagged()  # capabilities with no tags

# --- State management ---
registry.set_state("robot_is_balanced")
registry.clear_state("robot_is_balanced")
registry.get_state()  # returns current Set[str]
registry.is_satisfied(["robot_is_balanced"])
```

> **Design state token names carefully.** Use specific, unambiguous tokens. Prefer `"robot_is_balanced"` over `"ready"`. Each token should have exactly one capability that produces it to avoid ambiguous dependency resolution.

---

## Grounding Engine

Translates a natural language instruction into an `ActionPlan`. All LLM output is validated against registered capabilities before the plan is returned.

```python
from ros2_lingua_core import GroundingEngine, OllamaBackend, RetryConfig

retry = RetryConfig(
    max_retries=5,
    base_delay_sec=1.0,
    backoff_factor=2.0,
)

engine = GroundingEngine(
    registry=registry,
    backend=OllamaBackend(model="granite4.1:8b", retry=retry),
    auto_chain=True,  # insert prerequisites automatically (default: True)
)

# Ground an instruction
plan = engine.ground("go to the table and pick up the bottle")

# Ground with tag filter, only consider locomotion capabilities
plan = engine.ground("move to position A", tag_filter=["locomotion"])

# Inspect the result
if plan.feasible:
    for step in plan.steps:
        print(step.capability_name, step.parameters)
else:
    print("Not feasible:", plan.reason)
```

> **`ground()` never raises.** It returns an infeasible `ActionPlan` with a `reason` and a machine-readable `error_code`, which keeps the grounding node stable whatever the LLM returns. Call `plan.raise_if_infeasible()` if you'd rather get an exception. See [Error Handling](#error-handling).

### `ActionPlan` fields

| Field | Type | Description |
|---|---|---|
| `steps` | `List[ActionStep]` | Ordered steps to execute |
| `feasible` | `bool` | `False` if the instruction cannot be executed |
| `reason` | `str` | Why it's infeasible (if applicable) |
| `original_instruction` | `str` | The original input string |
| `error_code` | `str \| None` | Why it's infeasible, as an `ErrorCode` value (`None` if feasible) |
| `raise_if_infeasible()` | method | Raise the matching exception if the plan is infeasible |
| `tag_filter` | `List[str] \| None` | The tag filter it was grounded with |
| `plan_id` | `str` | Unique per `ground()` call (cache hits too); ignored when comparing plans |
| `to_json()` | method | Serialize the plan to a JSON string |

---

## Backward Chaining

The planner automatically resolves capability prerequisites without you hardcoding execution sequences. It works backward from the goal through the dependency graph.

```python
from ros2_lingua_core import Capability, CapabilityRegistry

registry = CapabilityRegistry()
registry.register(Capability(
    name="stabilize_robot", description="Balance the robot", ros_action="robot/stabilize",
    postconditions=["robot_is_balanced"],
))
registry.register(Capability(
    name="navigate", description="Go somewhere", ros_action="robot/navigate",
    preconditions=["robot_is_balanced"], postconditions=["robot_at_location"],
))
registry.register(Capability(
    name="pick_up_object", description="Pick something up", ros_action="robot/pick",
    preconditions=["robot_at_location", "arm_is_free"],
))

# The arm is free, but the robot isn't balanced yet
chain = registry.resolve_chain("pick_up_object", current_state={"arm_is_free"})
print([c.name for c in chain])
# ['stabilize_robot', 'navigate', 'pick_up_object']
```

`stabilize_robot` and `navigate` were inserted because `pick_up_object` needs `robot_at_location`, and `navigate` needs `robot_is_balanced`. A token nothing produces raises `UnsatisfiablePreconditionError`.

When `auto_chain=True` (the default) is set on `GroundingEngine`, this happens transparently every time you call `engine.ground()`.

An inserted step gets the parameters bound from the token it produces (see [State tokens with arguments](#state-tokens-with-arguments)), and defaults for the rest. `ground()` returns an infeasible plan instead of inserting a step in two cases:

- **The inserted step has a required parameter.** The reason names the step and the parameter. Only the LLM can supply the value, so the step has to be in its plan. This check runs even with `validate_params=False`.
- **The LLM's plan runs the producer too late.** For example, `[pick_up_object, navigate]` when `pick_up_object` needs `robot_at_location`. The engine doesn't reorder the plan, because moving a step can change what the plan does.

### State tokens with arguments

A plain token like `robot_at_location` can't say *where*: once it's true, it satisfies "place it on the shelf" even when the robot is at the table. A precondition, postcondition or delete condition can instead refer to the capability's own parameters:

```python
from ros2_lingua_core import Capability, CapabilityParameter, CapabilityRegistry

where = CapabilityParameter("location_name", "string", "Where", enum=["table", "shelf"])
registry = CapabilityRegistry()
registry.register(Capability(
    name="navigate", description="Go somewhere", ros_action="robot/navigate",
    parameters=[where],
    postconditions=["at({location_name})"],  # navigate(table) makes at(table) true
    delete_conditions=["at({*})"],           # ...and every other at(...) false
))
registry.register(Capability(
    name="place_object", description="Put the held object down", ros_action="robot/place",
    parameters=[CapabilityParameter("surface_name", "string", "Where to put it")],
    preconditions=["at({surface_name})"],    # place_object(shelf) needs at(shelf)
))
registry.set_state("at(table)")

steps = registry.resolve_steps("place_object", parameters={"surface_name": "shelf"})
print([(capability.name, parameters) for capability, parameters in steps])
# [('navigate', {'location_name': 'shelf'}), ('place_object', {'surface_name': 'shelf'})]
```

- **Filling in:** a step's templates are filled in with its parameters, so the state stays a set of plain strings (`at(table)`).
- **Binding:** to produce a missing `at(shelf)`, the chainer matches it against producers' templates and inserts `navigate` with `location_name="shelf"`. The bound value is validated like any other parameter, so an `enum` or limit can still make the plan infeasible.
- **Delete conditions:** these say what a step makes false. They're applied before its postconditions, so `navigate` clears `at({*})` and then sets the new location. The planner simulates this when it builds a plan, and the dispatcher applies it after each successful step. In `update_state`, a clear token containing `*` (like `at(*)`) clears every match, so avoid `*` in your own token names.
- **Checked at registration:** a template may only refer to the capability's parameters, and only to ones that always have a value (required, or with a default). `{*}` is allowed only in delete conditions.

Tokens without braces work exactly as before.

---

## Integrating With Your Robot - Python

Adding `ros2_lingua` to an existing Python node takes four incremental steps.

### Step 1: Declare capabilities

```python
# my_robot/capabilities.py
from ros2_lingua_core import Capability, CapabilityParameter, Tags

NAVIGATE = Capability(
    name="navigate_to_location",
    description="Drives the robot to a named location. Known: kitchen, office, dock.",
    ros_action="my_robot/navigate",
    parameters=[CapabilityParameter("location_name", "string", "Destination name")],
    preconditions=["robot_is_ready"],
    postconditions=["robot_at_location"],
    tags=[Tags.LOCOMOTION],
)
```

### Step 2: Add `LinguaMixin` to your node

```python
from rclpy.node import Node
from ros2_lingua import LinguaMixin
from my_robot.capabilities import NAVIGATE


class MyNavigationNode(LinguaMixin, Node):
    def __init__(self):
        Node.__init__(self, "my_navigation_node")
        LinguaMixin.__init__(self)
        # ... your existing __init__ code ...
        self.register_lingua_capability(NAVIGATE)  # ← this is all it takes
```

### Step 3: Connect your robot's actions to the dispatcher

Pick the first option that fits. Each one needs less work than the one after it.

**Your nodes serve `LinguaAction` or `LinguaService`**: nothing to do. The shipped `dispatcher_node` routes each step to the capability's `ros_action` or `ros_service`. `LinguaActionServer` is the quickest way to serve it from a Python node: it serves `<node name>/lingua`, so that is the `ros_action` to declare.

```python
from rclpy.node import Node
from ros2_lingua import LinguaActionServer


class MyNavigationNode(LinguaActionServer, Node):
    def __init__(self):
        Node.__init__(self, "my_navigation_node")
        LinguaActionServer.__init__(self, ["navigate_to_location"])  # serves my_navigation_node/lingua

    async def execute_capability(self, capability_name, parameters, goal_handle):
        # Run the capability; check goal_handle.is_cancel_requested while working.
        # Return (success, message, state tokens to set, state tokens to clear).
        return True, f"Arrived at {parameters['location_name']}", ["robot_at_location"], []
```

**Your robot already has typed actions or services** (Nav2, MoveIt, your own): map them in one Python file, then point the launch file at it. No custom node or entry point is needed.

```python
# my_robot/lingua_config.py
from nav2_msgs.action import NavigateToPose
from ros2_lingua import DispatchConfig

LOCATIONS = {"table": (1.5, 0.8), "door": (3.2, 0.0)}


def to_pose(params):
    goal = NavigateToPose.Goal()
    goal.pose.header.frame_id = "map"
    goal.pose.pose.position.x, goal.pose.pose.position.y = LOCATIONS[params["location_name"]]
    return goal


def make_dispatch_config(node):  # node: the DispatcherNode, for its logger or parameters
    config = DispatchConfig()
    config.register_action(
        capability_name="navigate_to_location",
        action_type=NavigateToPose,
        action_name="navigate_to_pose",
        goal_adapter=to_pose,
    )
    return config
```

```bash
ros2 launch ros2_lingua lingua.launch.py dispatch_config_module:=my_robot.lingua_config
```

The module must be importable (installed in your workspace). If it fails to import, or `make_dispatch_config()` doesn't return a `DispatchConfig`, the dispatcher refuses to start rather than run half-configured. The same file can also define `make_recovery_planner()` (see [Recovery When a Step Fails](#recovery-when-a-step-fails)).

**You need full control**: write your own entry point. Constructor arguments take precedence over `dispatch_config_module` and the `recovery.*` parameters. To call interfaces the dispatcher can't map, subclass it and override `_call_action_typed()` / `_call_service_typed()`, which run when no `LinguaAction` / `LinguaService` server answers.

```python
import rclpy
from rclpy.executors import MultiThreadedExecutor
from ros2_lingua.dispatcher_node import DispatcherNode
from ros2_lingua_core import RecoveryConfig, RecoveryPlanner

from my_robot.lingua_config import make_dispatch_config


class MyRobotDispatcher(DispatcherNode):
    def _call_action_typed(self, action_name, cap_name, params):
        ...  # call your robot; return True on success
        return super()._call_action_typed(action_name, cap_name, params)


def main():
    rclpy.init()
    node = MyRobotDispatcher()
    node.set_dispatch_config(make_dispatch_config(node))
    # remote_grounding lets the planner replan through the grounding node
    node.set_recovery_planner(
        RecoveryPlanner(
            RecoveryConfig(max_retries=1, safe_fallback="return_to_home"),
            grounding_engine=node.remote_grounding,
            registry=node.remote_grounding,
        )
    )
    executor = MultiThreadedExecutor()  # the dispatcher needs more than one thread
    executor.add_node(node)
    executor.spin()
```

### Step 4: Report state changes

```python
async def _execute_navigate(self, goal_handle):
    result = await self._do_navigation(goal_handle.request)
    if result.success:
        self.update_lingua_state(set_tokens=["robot_at_location"])
        goal_handle.succeed()
    else:
        self.update_lingua_state(clear_tokens=["robot_at_location"])
        goal_handle.abort()
```

---

## Integrating With Your Robot - C++

`ros2_lingua_cpp` is a **header-only** package. There is nothing to compile beyond your own node, just add the dependency and include the header.

### Step 1: Add the dependency

In your `package.xml`:
```xml
<depend>ros2_lingua_cpp</depend>
```

In your `CMakeLists.txt`:
```cmake
find_package(ros2_lingua_cpp REQUIRED)
ament_target_dependencies(my_node rclcpp ros2_lingua_cpp)
```

The header uses nlohmann-json, which `rosdep install` puts on the system include path.

### Step 2: Inherit `LinguaMixin` and register your capability

`lingua::LinguaMixin<NodeT>` derives from your node type (`rclcpp::Node` by default) and passes its constructor arguments through to it.

```cpp
#include <memory>

#include "rclcpp/rclcpp.hpp"
#include "ros2_lingua_cpp/lingua_mixin.hpp"

class MyNavigationNode : public lingua::LinguaMixin<rclcpp::Node>
{
public:
  MyNavigationNode()
  : LinguaMixin("my_navigation_node")  // arguments go to rclcpp::Node
  {
    lingua::CapabilityParameter location;
    location.name = "location_name";
    location.type = "string";
    location.description = "Destination name";
    location.enum_values = {"kitchen", "office", "dock"};

    lingua::Capability cap;
    cap.name = "navigate_to_location";
    cap.description = "Drives the robot to a named location.";
    cap.ros_action = "my_robot/navigate";
    cap.parameters.push_back(location);
    cap.preconditions = {"robot_is_ready"};
    cap.postconditions = {"robot_at_location"};
    cap.tags = {lingua::Tags::LOCOMOTION};

    register_capability(cap);  // waits for the grounding node (retries, then gives up)
  }

  void on_arrived()
  {
    update_state({"robot_at_location"}, {"robot_is_moving"});  // set, clear
  }
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<MyNavigationNode>());
  rclcpp::shutdown();
  return 0;
}
```

Called before the node spins (as in the constructor), `register_capability()` and `update_state()` wait for a reply. Once it's spinning they send asynchronously, so they're safe in callbacks. The mixin also re-registers its capabilities when a grounding node restarts and asks for them. The fields of `lingua::Capability` and `lingua::CapabilityParameter` are in `include/ros2_lingua_cpp/capability.hpp`.

### Step 3: Run your capabilities with `LinguaActionServer`

`lingua::LinguaActionServer` is the C++ version of Python's `LinguaActionServer`. It serves the generic `LinguaAction` on `<node name>/lingua`, so the dispatcher can run your capabilities with no typed action and no `DispatchConfig`. Give it one handler per capability. It rejects goals for any other capability.

```cpp
#include <memory>
#include <string>

#include "rclcpp/rclcpp.hpp"
#include "ros2_lingua_cpp/lingua_action_server.hpp"
#include "ros2_lingua_cpp/lingua_mixin.hpp"

class MyNavigationNode : public lingua::LinguaMixin<rclcpp::Node>
{
public:
  MyNavigationNode()
  : LinguaMixin("my_navigation_node")
  {
    // Start serving before registering, so no plan can reach the capability first
    lingua_server_ = std::make_unique<lingua::LinguaActionServer>(
      this, lingua::LinguaActionServer::Handlers{
        {"navigate_to_location",
          [this](const lingua::LinguaGoal & goal) {return navigate(goal);}},
      });

    lingua::Capability cap;
    cap.name = "navigate_to_location";
    cap.description = "Drives the robot to a named location.";
    cap.ros_action = lingua_server_->action_name();  // "my_navigation_node/lingua"
    // ... parameters, conditions and tags as in Step 2
    register_capability(cap);
  }

private:
  lingua::ActionResult navigate(const lingua::LinguaGoal & goal)
  {
    auto location = goal.parameters().at("location_name").get<std::string>();
    while (!at(location)) {
      if (goal.is_cancel_requested()) {  // plan cancelled or step timed out
        return {false, "Stopped before " + location, {}, {"robot_is_moving"}};
      }
      goal.publish_feedback("Driving to " + location, progress());
      step_towards(location);
    }
    // success, message, state tokens to set, state tokens to clear
    return {true, "Arrived at " + location, {"robot_at_location"}, {"robot_is_moving"}};
  }

  // Declared last, so it is destroyed (and its running goals finished) first
  std::unique_ptr<lingua::LinguaActionServer> lingua_server_;
};
```

- **Each goal runs on its own thread**, not the executor's, so a long step doesn't block your node's other callbacks and a cancel request reaches it mid-step. Handlers for different goals can run at the same time, so protect any state they share.
- **The goal's outcome follows the result:** `success` ends it SUCCEEDED, failure ends it ABORTED, and a goal the dispatcher cancelled ends CANCELED, whatever the handler returns.
- **Bad input and exceptions abort the goal without crashing the node:** `parameters_json` that isn't a JSON object, or a handler that throws, aborts the goal with the error as its message.
- **Destroying the server** makes `is_cancel_requested()` true for running handlers and waits for them to return.

---

## Reviewing Plans Before They Run

By default (`auto_execute:=true`), the grounding node sends every feasible plan to the dispatcher as soon as it is grounded, so the robot moves without anyone reviewing the plan. That keeps the demo and existing setups simple. **On a real robot, consider turning it off**:

```bash
ros2 launch ros2_lingua lingua.launch.py auto_execute:=false
```

With `auto_execute:=false`, `/lingua/ground` returns the plan (`dispatched: false`) and nothing runs until someone sends that `plan_json` to the `/lingua/execute` action. The grounding node logs which mode it is in at startup.

You can also choose per request, whatever the node's setting: `plan_only: true` on a `GroundInstruction` request returns the plan without running it. The CLI always does this, then asks `Execute? [y/N]`. A request can opt out of execution but never force it, so `auto_execute:=false` can't be bypassed through `/lingua/ground`.

A plan that isn't run straight away carries no `state` snapshot, because it could be out of date by the time the plan is approved. The dispatcher then tracks only the changes the plan itself makes.

The web dashboard has no approve button yet. With `auto_execute:=false`, instructions sent from it are planned and shown as "not executed", but not run. Plans run from the CLI still show their progress on it.

### Trust model

ros2_lingua trusts every process on its ROS 2 graph. Anything that can reach the graph can:

- register capabilities, or replace existing ones (`/lingua/register_capability`), and change the symbolic state (`/lingua/update_state`);
- run plans, by publishing to `/lingua/current_plan` or sending `/lingua/execute` goals, and cancel them (`/lingua/cancel`). A plan names the action or service each step goes to, so a hand-written plan can direct the dispatcher at any `LinguaAction` or `LinguaService` server.

`auto_execute:=false` puts a person between the language model and the robot. It is **not** access control: it does nothing about other processes publishing plans directly.

**The dispatcher checks every plan before it runs.** However a plan arrives (`/lingua/current_plan`, `/lingua/execute`, a replan or the safe fallback), the dispatcher checks it against the registry, as broadcast on `/lingua/capabilities`, before the first step moves the robot:
- every step must name a registered capability;
- any `ros_action`/`ros_service` the plan carries must match the registered one, so a hand-written plan can't route a step to some other server;
- parameters must have the right types and stay within their limits, with defaults filled in.

If anything fails, nothing runs: the plan ends `FAILED`, and the `/lingua/execute` result carries `error_code` (`unknown_capability`, `invalid_parameters`, `invalid_plan`, or `plan_too_long` from the limits below). A capability the dispatcher hasn't heard of yet is waited for for up to 2 seconds. Grounding also checks preconditions, which the dispatcher can't: it doesn't own the state. The check can be turned off with the dispatcher's `verify_plans:=false` parameter, which logs a warning.

This protects against malformed, edited, stale or hand-made plans. It doesn't stop a process that registers its own capability and then uses it.

**Every plan is also bounded as a whole.** Each step already has a timeout, but a plan made of valid steps can still be far bigger than anything the robot should do in one go. Two limits apply to every plan, however it arrives:

| Parameter | Default | When it's exceeded |
|---|---|---|
| `max_plan_steps` | `20` | The plan runs nothing and ends `FAILED` with `plan_too_long`. Auto-chained steps count, and a replan longer than the limit ends recovery. The grounding node takes the same parameter: it tells the LLM the limit and returns a longer plan as infeasible, so it isn't sent at all. |
| `max_plan_duration_sec` | `600.0` | Timed from the first step. The running step is cancelled on the robot, the safe fallback runs if one is set (`recovery.safe_fallback`), and the plan ends `FAILED` with `plan_timeout`. |

`0` turns either limit off. Both are launch arguments (`max_plan_steps:=30 max_plan_duration_sec:=1800.0`), which set `max_plan_steps` on the grounding node and the dispatcher together. Size them for the longest task your robot should do without a person stepping in.

To limit who can reach the graph:

- give each robot its own `ROS_DOMAIN_ID`;
- keep discovery on the machine when nothing else needs it: `ROS_LOCALHOST_ONLY=1` (Humble) or `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` (Jazzy and Lyrical);
- use [SROS2](https://docs.ros.org/en/humble/Tutorials/Advanced/Security/Introducing-ros2-security.html) to say which nodes may use the `/lingua/*` topics, services and actions.

The LLM API key is read from `LINGUA_LLM_API_KEY` in the grounding node's environment and is never exposed as a ROS parameter.

---

## Multi-Robot Support

Multiple robots can share a single ROS 2 graph. Each robot runs its own grounding + dispatcher stack under a unique namespace:

```bash
# Robot 1
ros2 launch ros2_lingua lingua.launch.py robot_namespace:=robot_1

# Robot 2
ros2 launch ros2_lingua lingua.launch.py robot_namespace:=robot_2
```

The argument is `robot_namespace` (the demo launch file takes it too). Launch files ignore arguments they don't declare, so a misspelt `namespace:=robot_1` starts everything in the root namespace without a warning.

Each namespace gets its own isolated set of services, topics and actions:

```
/robot_1/lingua/ground      /robot_2/lingua/ground
/robot_1/lingua/execute     /robot_2/lingua/execute
/robot_1/lingua/capabilities  ...
```

Send instructions per-robot:
```bash
ros2 run ros2_lingua_mock cli ground --namespace robot_1 "go to the table"
ros2 run ros2_lingua_mock cli ground --namespace robot_2 "charge at dock"
```

For the dashboard, add `?ns=robot_1` to its URL. Python and C++ nodes honour the namespace through the standard ROS 2 node namespace mechanism, so your nodes need no code changes. The mock robot nodes publish their own status on absolute `/mock/...` topics, which two demo stacks share.

---

## LLM Backends

`ros2_lingua` is LLM-agnostic. Swap backends without changing any other code.

```python
from ros2_lingua_core import (
    OllamaBackend,
    OpenAIBackend,
    AnthropicBackend,
    MockBackend,
    RetryConfig,
)

# Ollama: local, no API key
backend = OllamaBackend(model="granite4.1:8b")

# OpenAI
backend = OpenAIBackend(api_key="sk-...", model="gpt-6.2-sol")

# Anthropic
backend = AnthropicBackend(api_key="sk-ant-...", model="claude-sonnet-5-6")

# Mock: for testing and CI/CD, no LLM call made
backend = MockBackend()

# Any backend can receive a RetryConfig
retry = RetryConfig(max_retries=5, base_delay_sec=2.0, backoff_factor=2.0)
backend = OllamaBackend(model="granite4.1:8b", retry=retry)


# Custom backend: implement one method
class MyBackend:
    def complete(self, messages: list[dict]) -> str:
        return my_llm_call(messages)  # return the response string
```

### Structured output

The OpenAI, Anthropic and Ollama backends ask the provider for a reply that follows a JSON Schema of the plan, instead of asking for JSON in the prompt and hoping. The schema is built from the registry for every grounding call: each step must name one of the offered capabilities (the same ones the tag filter shows the LLM), with that capability's parameters, types, `minimum`/`maximum` and `enum`. That removes most `invalid_llm_response` failures, and the retries they cost.

| Backend | How the schema is sent |
|---|---|
| `OpenAIBackend` | Structured Outputs (`response_format` with `json_schema`; strict mode when every parameter has a JSON type) |
| `AnthropicBackend` | Structured outputs (`output_config.format`); plain JSON replies if a capability has a list or ROS message parameter |
| `OllamaBackend` | The `format` argument (needs Ollama 0.5 or later) |

The schema is a convenience, not a safety check. Every plan still goes through the same checks: registered capabilities, parameter types and limits, preconditions and, in the dispatcher, the registry check before anything moves.

If the provider rejects the schema (a model without structured output, an older Ollama server, a schema over the provider's size limits), the engine logs a warning and switches that backend to plain JSON replies. To turn it off yourself, pass `structured_output=False` to a backend or to `GroundingEngine`, or set the grounding node's `structured_output` parameter (launch argument `structured_output:=false`).

A custom backend can opt in by adding one method. It receives a `PlanSchema` (`schema.schema` is the JSON Schema; `schema.strict` says whether it fits strict modes such as OpenAI's) and returns the plan as a dict, or as JSON text. Every parameter is present in the reply; `null` means "use the default". Raise `StructuredOutputError` if your provider rejects the schema, and the engine falls back to `complete()`.

```python
from ros2_lingua_core import PlanSchema, StructuredOutputError


class MyBackend:
    def complete(self, messages: list[dict]) -> str:
        return my_llm_call(messages)

    def complete_structured(self, messages: list[dict], schema: PlanSchema) -> dict:
        return my_llm_call_with_schema(messages, schema.schema)  # the plan as a dict
```

`RetryConfig` controls provider retries for transient errors. The OpenAI and Anthropic SDK retries are disabled so they do not multiply this count. `GroundingEngine` uses `max_retries`, `retry_delay`, and `retry_backoff` only when a response is not valid JSON. Authentication and model-not-found errors are not retried; `ground()` returns an infeasible `ActionPlan` with the backend error in its reason.

| Backend | API Key | Best for |
|---|---|---|
| `OllamaBackend` | None required | Offline robots, privacy-sensitive |
| `OpenAIBackend` | OpenAI key | Best grounding quality |
| `AnthropicBackend` | Anthropic key | Complex multi-step instructions |
| `MockBackend` | None required | Testing, CI/CD |
| Custom | -- | Any other LLM |

---

## Error Handling

`GroundingEngine.ground()` never raises, so the grounding node stays up whatever the LLM returns. An infeasible plan says why in `reason` (text for people) and `error_code` (for code):

| `error_code` | When |
|---|---|
| `no_capabilities` | Nothing is registered |
| `llm_error` | The backend failed: timeout, auth, rate limit, unknown model |
| `invalid_llm_response` | The reply wasn't valid plan JSON |
| `llm_declined` | The LLM itself said the instruction isn't feasible |
| `unknown_capability` | The LLM named a capability that isn't registered |
| `invalid_parameters` | A parameter is the wrong type, missing, or outside its limits |
| `unsatisfied_precondition` | No capability produces a state token the plan needs |
| `circular_dependency` | The prerequisite chain loops, or is too deep |
| `out_of_order` | The plan produces a token it needs only in a later step |
| `invalid_plan` | (dispatcher) A plan is malformed, or routes a step differently from the registry |
| `plan_too_long` | The plan has more steps than `max_plan_steps` (grounding node or dispatcher) |
| `plan_timeout` | (dispatcher) The plan ran longer than `max_plan_duration_sec` |
| `internal_error` | Something unexpected went wrong |

The values are constants on `ErrorCode`. ROS callers get the same code in `GroundInstruction.Response.error_code` and in the plan JSON. When the dispatcher rejects a plan before running it, the `/lingua/execute` result's `error_code` uses the same values.

```python
from ros2_lingua_core import ErrorCode

plan = engine.ground("pick up the bottle")
if plan.error_code == ErrorCode.LLM_ERROR:
    print("LLM unavailable - check the backend:", plan.reason)
elif not plan.feasible:
    print("Can't do that:", plan.reason)
```

If you'd rather use exceptions, call `plan.raise_if_infeasible()`. It does nothing for a feasible plan, and otherwise raises the most specific error, with `.plan` and `.error_code` attached:

```python
from ros2_lingua_core import (
    LinguaError,  # base: catch all ros2_lingua errors
    LLMBackendError,  # llm_error (LLMTimeoutError, LLMAuthError, LLMRateLimitError, LLMModelNotFoundError)
    HallucinationError,  # unknown_capability
    ParameterValidationError,  # invalid_parameters
    UnsatisfiablePreconditionError,  # unsatisfied_precondition (also a ValueError)
    CircularDependencyError,  # circular_dependency (also a RecursionError)
    InfeasibleError,  # any other code
)

try:
    engine.ground("pick up the bottle").raise_if_infeasible()
except LLMBackendError as e:
    print(f"LLM connectivity issue: {e}")
except HallucinationError as e:
    print(f"The LLM made up '{e.capability_name}'")
except LinguaError as e:
    print(f"Not feasible ({e.error_code}): {e}")
```

`CapabilityRegistry.resolve_chain()` raises `UnsatisfiablePreconditionError` and `CircularDependencyError` directly. They subclass `ValueError` and `RecursionError`, which it raised before, so existing `except` clauses keep working.

Execution failures aren't exceptions: the dispatcher reports them on `/lingua/execution_status` and in the `/lingua/execute` result. `DispatchError`, `StepTimeoutError`, `StepFailedError` and `RecoveryExhaustedError` were never raised, are deprecated (importing them warns), and will be removed.

---

## Evaluating Grounding

The unit tests use `MockBackend`, so they check the code, not how well a model grounds instructions. `ros2_lingua_core.eval` does that: it runs a set of instructions for the mock robot through `GroundingEngine` with a real backend and scores the plans. Use it to see whether a model works with ros2_lingua, or whether a prompt or schema change made grounding better or worse. It needs no ROS and no robot.

```bash
cd ros2_lingua_core
pip install -e ".[eval,ollama]"     # PyYAML, plus the backend's SDK

python3 -m ros2_lingua_core.eval --backend ollama --model granite4.1:8b
LINGUA_LLM_API_KEY=sk-... python3 -m ros2_lingua_core.eval --backend openai --model gpt-6.2-sol --json results.json
```

Run it from `ros2_lingua_core/` or anywhere outside the repository. At the repository root, Python finds the `ros2_lingua_core/` folder before an editable install and the import fails. A ROS workspace install (`source install/setup.bash`) works from anywhere.

`--backend` is `openai`, `anthropic`, `ollama` or `mock`. The API key comes from `LINGUA_LLM_API_KEY`, or `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`. `--case ID` and `--category NAME` run a subset (both repeatable), `--no-structured-output` asks for plain JSON replies, `--json PATH` saves every plan and the summary, and `--fail-under PERCENT` exits with status 1 below a pass rate. Real backends cost money and give different answers from run to run, so they are never run in CI.

Each case is an instruction, the robot's state when it is given, and either the plan grounding should return after auto-chaining or "rejected". The cases ([`cases.yaml`](ros2_lingua_core/ros2_lingua_core/eval/cases.yaml)) use the mock robot's capabilities, copied into [`robot.py`](ros2_lingua_core/ros2_lingua_core/eval/robot.py) so no ROS is needed; a unit test fails if the copy and `ros2_lingua_mock` drift apart. They are grouped into categories:

| Category | What it checks |
|---|---|
| `simple` | One-step commands, including a parameter the instruction decides ("at full speed") |
| `multi_step` | Several steps in the right order |
| `paraphrase` | The same commands in other words ("head over to", "grab that") |
| `precondition` | Steps the engine adds or the LLM must order: balancing first, going to the right surface before placing |
| `unknown_target` | Places and objects the robot doesn't know, which must be rejected |
| `impossible` | Requests no capability can carry out, which must be rejected |

How a run is scored:

- A case **passes** if the plan has exactly the expected capabilities in order (auto-chained steps included) and every parameter the case lists; parameters it doesn't list aren't checked. A case can list several equally right plans (`return_to_home`, or `navigate_to_location` to `home`). For a case that must be rejected, any rejection passes, unless the case names the `error_code`s it accepts.
- A failed grounding (`invalid_llm_response`, `llm_error`, `internal_error`) is wrong for every case: it isn't a rejection.
- The summary gives the pass rate, **exact-plan accuracy** (feasible cases that got the right plan), **rejection accuracy**, **feasibility accuracy** (feasible or not, judged right), the **invalid-response rate**, the **hallucination rate** (plans naming a capability that doesn't exist; the engine rejects them, so they still pass on cases that must be rejected) and the mean and median latency per instruction.

The engine runs with the grounding node's defaults: auto-chaining, parameter checks, malformed-reply retries and `max_plan_steps` 20.

To add a case, append it to `cases.yaml`:

```yaml
  - id: bring-cup-table-to-shelf          # unique
    category: multi_step
    instruction: Bring the cup from the table to the shelf
    state: [arm_is_free, object_in_view]  # optional; this is the default
    # tags: [navigation]                  # optional tag filter
    expect:
      plan:                               # after auto-chaining
        - stabilize_robot
        - navigate_to_location: {location_name: table}
        - pick_up_object: {object_name: cup}
        - navigate_to_location: {location_name: shelf}
        - place_object: {surface_name: shelf}
```

Other forms are `expect: {any_of: [plan, plan, ...]}` and `expect: {feasible: false}` (optionally with `error_codes: [...]`). For free text, such as the message of `say`, write `"*"`: present, with any value. Give each case one clearly right answer; if an instruction is ambiguous, rewrite it.

Then run `python3 -m ros2_lingua_core.eval --backend mock`. The mock backend replies with each case's expected plan (or with the case's `mock_reply`), so every case must pass: it checks that the expected plan gets through the engine, not a model. CI runs it on every pull request.

### Results

One run per model, with structured output on. Results vary from run to run, so treat small differences as noise.

| Date | Model | Backend | Passed | Exact plan | Rejection | Feasibility | Invalid replies | Mean latency |
|---|---|---|---|---|---|---|---|---|
| 2026-12-13 | llama3.1 8B (Q4_K_M) | Ollama 0.19.0 | 26/54 (48%) | 60% | 14% | 76% | 0% | 7.8 s |
| 2027-01-02 | granite4.1 8B (Q4_K_M) | Ollama 0.19.0 | 43/54 (80%) | 88% | 57% | 81% | 0% | 14.8 s |

Both always reply with a valid plan. granite4.1 8B, the default, turned down every request that no capability can carry out, but none of the ones naming an unknown place or object: "go to the garage" sends the robot home. llama3.1 8B does that too, rejects less overall, and adds steps the current state already covers. The latencies don't compare: the granite4.1 run shared its GPU, and side by side on the `simple` cases the two took 12.6 s and 10.5 s. On a real robot, review plans before they run (`auto_execute:=false`). Add a row when you run another model: the date, the exact model and version, and the summary.

---

## Recovery When a Step Fails

By default a failed step ends the plan. Turn on recovery and the dispatcher tries, in order: **retry** the step, **replan** from the robot's current state, run a **safe fallback** capability, then give up.

```bash
ros2 launch ros2_lingua lingua.launch.py recovery:=true safe_fallback:=return_to_home
```

Replanning runs in the grounding node, where the LLM and the registry are: the dispatcher calls `/lingua/replan` with its view of the state, and the backward chainer skips work that is already done. The dispatcher never needs an API key. Each recovery step is reported on `/lingua/execution_status` (`STEP_RETRY`, `REPLANNING`, `FALLBACK`, `RECOVERY_FAILED`).

| Dispatcher parameter | Default | Meaning |
|---|---|---|
| `recovery.enabled` | `false` | Build a recovery planner from these parameters |
| `recovery.max_retries` | `2` | Retries per step |
| `recovery.enable_replan` | `true` | Replan through `/lingua/replan` after retries run out |
| `recovery.max_replans` | `1` | Replans per plan |
| `recovery.safe_fallback` | `""` | Capability to run before giving up, e.g. `return_to_home`; empty for none |
| `recovery.safe_fallback_params` | `"{}"` | The fallback's parameters, as a JSON object |
| `recovery.replan_timeout_sec` | `30.0` | How long to wait for `/lingua/replan` |

Recovery is off by default because retrying a failed physical action isn't always safe. Invalid values stop the dispatcher at startup.

**Your own policy.** Define `make_recovery_planner(node, grounding)` in your `dispatch_config_module` and return a `RecoveryPlanner`, or a subclass with your own `on_step_failed()`. Pass `grounding` as both its `grounding_engine` and `registry` so it can replan. It takes precedence over the `recovery.*` parameters.

```python
from ros2_lingua_core import RecoveryConfig, RecoveryPlanner


def make_recovery_planner(node, grounding):
    config = RecoveryConfig(max_retries=0, max_replans=2, safe_fallback="sit_down")
    return RecoveryPlanner(config, grounding_engine=grounding, registry=grounding)
```

---

## ROS 2 API Reference

### Services

| Service | Type | Description |
|---|---|---|
| `/lingua/ground` | `GroundInstruction` | Ground a natural language instruction; returns the plan and its `plan_id`, and runs it unless `plan_only` is set or `auto_execute` is off |
| `/lingua/register_capability` | `RegisterCapability` | Register a capability from any node |
| `/lingua/update_state` | `UpdateState` | Set or clear state tokens |
| `/lingua/cancel` | `std_srvs/Empty` | Cancel the running plan and any queued one |
| `/lingua/replan` | `Replan` | Ground again from a given state without publishing the plan (used by the dispatcher's recovery) |

### Actions

| Action | Type | Description |
|---|---|---|
| `/lingua/execute` | `ExecutePlan` | Run a plan (the `plan_json` from `/lingua/ground`) and get its outcome. Feedback mirrors `ExecutionStatus`; cancelling the goal cancels the plan |

### Topics

| Topic | Msg Type | QoS | Description |
|---|---|---|---|
| `/lingua/current_plan` | `std_msgs/String` | reliable, volatile | Each plan from `/lingua/ground` as JSON, with its `plan_id`, `state` (the symbolic state when it was published) and each step's `ros_action`, `ros_service` and `postconditions` |
| `/lingua/capabilities` | `std_msgs/String` | reliable, transient-local | All registered capabilities as JSON, on every registration and every 5 s |
| `/lingua/execution_status` | `ExecutionStatus` | reliable, volatile | Progress of each plan: `plan_id`, `status`, `current_step`, `step_index` (-1 for plan-level events) and `message` |

**Following a plan.** `/lingua/ground` publishes the plan (unless it is plan-only, see [Reviewing Plans Before They Run](#reviewing-plans-before-they-run)) and returns at once, before anything has run. To follow it, match `ExecutionStatus.plan_id` to the response's `plan_id`, or run the plan through `/lingua/execute` and wait for the result. Either way, a newer plan preempts the running one.

**Delivery.** `success` is `false`, with a message saying so, when a plan is feasible but nothing is subscribed to `/lingua/current_plan` to receive it. This check counts any subscriber, so a monitor listening to the topic hides a missing dispatcher. `/lingua/current_plan` is deliberately not transient-local: a dispatcher that starts late must not run an old plan. `/lingua/capabilities` is transient-local so a late subscriber gets the current list. If you publish to it yourself, use a transient-local publisher, or the dispatcher won't match it.

### Python API Summary

| Name | Type | Package | Description |
|---|---|---|---|
| `Capability` | dataclass | core | Describes one robot capability |
| `CapabilityParameter` | dataclass | core | One input parameter for a capability |
| `Tags` | class | core | Standard tag string constants |
| `CapabilityRegistry` | class | core | Stores capabilities and robot state |
| `GroundingEngine` | class | core | Translates instructions to plans |
| `ActionPlan` | dataclass | core | Ordered, validated execution plan |
| `ErrorCode` | class | core | Why a plan is infeasible (`ActionPlan.error_code`) |
| `ParameterValidator` | class | core | Checks parameter types, required fields and limits |
| `RetryConfig` | dataclass | core | Controls LLM retry behaviour |
| `RecoveryPlanner` / `RecoveryConfig` | class / dataclass | core | Retry, replan and fallback after a failed step |
| `LinguaError` | exception | core | Base class for all errors |
| `LinguaMixin` | mixin | ros2_lingua | Self-registration for ROS 2 nodes |
| `LinguaActionServer` | mixin | ros2_lingua | Serve the generic `LinguaAction` from a Python node |
| `lingua::LinguaMixin` | class template | ros2_lingua_cpp | Self-registration for C++ nodes |
| `lingua::LinguaActionServer` | class | ros2_lingua_cpp | Serve the generic `LinguaAction` from a C++ node |
| `DispatchConfig` | class | ros2_lingua | Map capabilities to your existing typed actions and services |
| `DispatcherNode` | Node | ros2_lingua | Executes plans; configure it with parameters, a `dispatch_config_module`, or a subclass |

---

## Running Tests

### Unit tests (no ROS 2 required)

The core library tests have no ROS 2 dependency and run with plain pytest:

```bash
cd ros2_lingua_core
python3 -m pytest tests/ -v
```

Over 200 tests cover the capability schema and parameter limits, the registry and tag filtering, backward chaining, the grounding engine and its error codes, retries, recovery and hallucination protection. They run in a few seconds.

### ROS 2 tests (no LLM needed)

```bash
cd ~/ros2_lingua_ws
colcon test --packages-select ros2_lingua ros2_lingua_mock ros2_lingua_cpp
colcon test-result --verbose
```

These use the mock LLM backend, so no Ollama or API key is needed. They cover the grounding and dispatcher nodes end to end (plan delivery, `lingua/execute`, recovery, state), the mock robot stack, the CLI, the dashboard's plan tracker (needs Node.js, skipped without it) and the C++ bindings, including the dispatcher running steps on a C++ `LinguaActionServer`.

---

## Trying It Without a Robot

The entire core library runs with zero ROS 2 setup. This is a good starting point to understand how the system works before integrating it with your robot:

```bash
cd examples/humanoid_demo
PYTHONPATH=../../ros2_lingua_core python3 humanoid_demo.py
```

Expected output (the start of it; the demo uses a mock LLM, so no backend is needed):
```
✅ Registered 5 capabilities.

🤖 Initial state: ['arm_is_free', 'object_in_view']

------------------------------------------------------------
📢 Instruction: "pick up the bottle from the table"
✅ Plan (3 steps):
   1. stabilize_robot [auto-chained]
      params: {}
      reason: Auto-inserted prerequisite for 'navigate_to_location'
   2. navigate_to_location
      params: {'location_name': 'table', 'speed': 0.5}
      reason: Must navigate to the table before picking up the bottle
   3. pick_up_object
      params: {'object_name': 'bottle', 'arm': 'right'}
      reason: Pick up the bottle with the right arm
```

You can also use the grounding engine directly in a Python script (no ROS 2 process needed):

```python
import sys

sys.path.insert(0, "path/to/ros2_lingua_core")

from ros2_lingua_core import (
    Capability,
    CapabilityParameter,
    CapabilityRegistry,
    GroundingEngine,
    OllamaBackend,
)

registry = CapabilityRegistry()
registry.register(
    Capability(
        name="navigate",
        description="Moves robot to named location",
        ros_action="robot/navigate",
        parameters=[CapabilityParameter("location", "string", "Destination name")],
    )
)

plan = GroundingEngine(registry, OllamaBackend("granite4.1:8b")).ground("go to the kitchen")
print(plan.to_json())
```

---

## Package Structure

```
ros2_lingua/
│
├── ros2_lingua_core/               # ROS-agnostic core: independently testable
│   ├── ros2_lingua_core/
│   │   ├── __init__.py             # Public API
│   │   ├── schema.py               # Capability, CapabilityParameter, Tags
│   │   ├── registry.py             # CapabilityRegistry + backward chain planner
│   │   ├── tokens.py               # State tokens with arguments: at({location_name})
│   │   ├── grounding.py            # GroundingEngine, ActionPlan, ActionStep
│   │   ├── validator.py            # ParameterValidator: types, required fields, limits
│   │   ├── recovery.py             # RecoveryPlanner, RecoveryConfig
│   │   ├── backends.py             # OpenAI, Anthropic, Ollama, Mock, RetryConfig
│   │   ├── errors.py               # ErrorCode and the LinguaError hierarchy
│   │   └── eval/                   # Grounding evaluation: cases.yaml, runner, mock robot
│   ├── tests/
│   │   ├── conftest.py             # Shared fixtures and helpers
│   │   ├── test_schema.py          # Capability schema, tags and parameters
│   │   ├── test_registry.py        # Registry, state tokens and backward chaining
│   │   ├── test_grounding.py       # Grounding engine, plan cache and structured output
│   │   ├── test_plan_schema.py     # Plan JSON schema tests
│   │   ├── test_validator.py       # Parameter validation and constraints
│   │   ├── test_recovery.py        # Recovery planner tests
│   │   ├── test_backends.py        # Backend clients, retries and structured replies
│   │   ├── test_errors.py          # Error model and exception messages
│   │   └── test_eval.py            # Tests for the evaluation runner and cases
│   ├── README.md                   # The package's page on PyPI
│   ├── package.xml
│   └── setup.py
│
├── ros2_lingua/                    # ROS 2 interface layer (Python)
│   ├── ros2_lingua/
│   │   ├── grounding_node.py       # Exposes GroundingEngine as ROS 2 services
│   │   ├── dispatcher_node.py      # DispatcherNode: parameters, ROS endpoints, plan intake
│   │   ├── dispatcher/             # The rest of the dispatcher, split up
│   │   │   ├── plan_check.py       # Parse plans, check steps against the registry (no ROS)
│   │   │   ├── config.py           # dispatch_config_module and the recovery.* parameters
│   │   │   ├── plan_queue.py       # Latest-wins plan queue, cancellation, time budget
│   │   │   ├── plan_runner.py      # PlanRunnerMixin: run a plan, recovery, outcomes
│   │   │   └── robot_calls.py      # RobotCallsMixin: LinguaAction/Service, DispatchConfig, Level 3
│   │   ├── dispatch_config.py      # DispatchConfig: map capabilities to typed actions/services
│   │   ├── remote_grounding.py     # Lets the dispatcher's recovery replan via lingua/replan
│   │   ├── lingua_action_server.py # LinguaActionServer: serve LinguaAction from a node
│   │   ├── node_runner.py          # run_node(): spin a node and shut it down cleanly on Ctrl-C
│   │   └── capability_mixin.py     # LinguaMixin for self-registering Python nodes
│   ├── launch/
│   │   └── lingua.launch.py        # Grounding node + dispatcher
│   ├── test/                       # ROS 2 integration tests, and unit tests for dispatcher/
│   ├── package.xml
│   └── setup.py
│
├── ros2_lingua_cpp/                # Header-only C++ bindings
│   ├── include/
│   │   └── ros2_lingua_cpp/
│   │       ├── capability.hpp      # lingua::Capability, lingua::CapabilityParameter, Tags
│   │       ├── lingua_action_server.hpp # lingua::LinguaActionServer: serve LinguaAction
│   │       └── lingua_mixin.hpp    # lingua::LinguaMixin for rclcpp nodes
│   ├── test/                       # gtests, and an end-to-end test with the dispatcher
│   ├── package.xml
│   └── CMakeLists.txt
│
├── ros2_lingua_interfaces/         # Custom ROS 2 service + message definitions
│   ├── srv/
│   │   ├── RegisterCapability.srv
│   │   ├── GroundInstruction.srv
│   │   ├── UpdateState.srv
│   │   ├── LinguaService.srv
│   │   └── Replan.srv
│   ├── msg/
│   │   └── ExecutionStatus.msg
│   └── action/
│       ├── LinguaAction.action
│       └── ExecutePlan.action
│
├── ros2_lingua_mock/               # Simulation layer: zero real hardware needed
│   ├── ros2_lingua_mock/
│   │   ├── balance_node.py         # Simulated balance / stabilization controller
│   │   ├── navigation_node.py      # Simulated locomotion node
│   │   ├── manipulation_node.py    # Simulated arm / gripper node
│   │   ├── speech_node.py          # Simulated TTS node
│   │   ├── robot_monitor.py        # Terminal view of the mock robot
│   │   ├── cli.py                  # CLI: ros2 run ros2_lingua_mock cli ground "instruction"
│   │   ├── dashboard_server.py     # HTTP server: live dashboard on port 8080
│   │   └── dashboard/              # The dashboard page and its plan tracker
│   ├── launch/
│   │   └── demo.launch.py          # Starts everything with one command
│   ├── test/                       # CLI and dashboard tests
│   ├── package.xml
│   └── setup.py
│
├── .github/
│   └── workflows/                  # CI: lint, unit tests, integration tests; releases and PyPI from tags
├── docs/                           # Source for purahan.github.io/ros2_lingua/
├── examples/
│   ├── humanoid_demo/
│   │   └── humanoid_demo.py        # Runnable demo, zero ROS 2 setup needed
│   └── integration_examples.py     # Integration patterns to copy and adapt (not runnable as-is)
├── scripts/
│   ├── bump_version.py             # Set or check the version in every package at once
│   └── release_notes.py            # A version's CHANGELOG.md section, for its GitHub release
├── ruff.toml                       # Python linting config
├── .gitignore
├── CHANGELOG.md                    # What changed in each release, and how to upgrade
├── CONTRIBUTING.md
├── RELEASING.md                    # How to make a release
├── LICENSE
└── README.md
```

---

## Citation

If you use `ros2_lingua` in your research or build on it, please cite:

```bibtex
@software{purahan2026ros2lingua,
  author    = {Gupta, Purahan},
  title     = {ros2\_lingua: A Structured LLM Grounding Engine for ROS 2 Robots},
  year      = {2026},
  version   = {0.2.0},
  publisher = {GitHub},
  journal   = {GitHub repository},
  url       = {https://github.com/purahan/ros2_lingua},
  note      = {Apache-2.0 License}
}
```

---

## Roadmap

- [x] **Launch files**:  start the full system with one command
- [x] **Mock robot nodes**: simulate a real robot for testing and demos
- [x] **CLI tool**: `ros2 run ros2_lingua_mock cli ground "your instruction"`
- [x] **Capability tagging**: filter capabilities by category (locomotion, manipulation, etc.)
- [x] **Web dashboard**: live visualization of capabilities, state, and execution plans
- [x] **C++ bindings**: header-only `ros2_lingua_cpp` for capability registration from rclcpp nodes
- [x] **C++ `LinguaActionServer`**: run capabilities from rclcpp nodes through the generic `LinguaAction`
- [x] **Multi-robot namespace support**: independent grounding stacks per robot in one graph
- [x] **Integration tests**: full ROS 2 pipeline testing with `launch_testing`
- [ ] **Voice input**: Whisper integration for spoken instructions
- [ ] **Capability versioning**: track schema changes across robot software updates
- [x] **Parameter validation**: types, required fields and `minimum`/`maximum`/`enum` limits, checked when a plan is grounded
- [x] **Error recovery planner**: retry, replan and safe fallback on step failure, configurable from launch files
- [x] **Plan-then-confirm**: review plans before the robot moves (`auto_execute:=false`)
- [x] **Plan checks in the dispatcher**: every plan, however it arrives, is checked against the registry before it runs
- [x] **Plan limits**: a maximum number of steps and a maximum running time for every plan
- [x] **Grounding evaluation**: a versioned set of instructions and a runner that scores any backend

---

## Contributing

This project is in active early development. Contributions, issues, and feedback are all welcome.

Have a question, an idea, or want to show off a robot running `ros2_lingua`? Check out [Discussions](https://github.com/purahan/ros2_lingua/discussions), it's the place for anything that isn't a bug report or a concrete feature request.

If you're using `ros2_lingua` on your robot, we'd love to hear about it. Post in [Show and Tell](https://github.com/purahan/ros2_lingua/discussions/categories/show-and-tell) or open an issue.

Please read [CONTRIBUTING.md](./CONTRIBUTING.md) before submitting a pull request.

---

## License

Apache 2.0, see [LICENSE](./LICENSE) for details.
