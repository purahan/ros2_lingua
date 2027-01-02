# ros2-lingua-core

Turn natural language instructions into plans your robot can actually run. You describe what the robot can do as **capabilities**; an LLM picks the steps, and every step is checked against those capabilities before you get the plan. A step that isn't a registered capability, or has wrong parameters, is rejected. Missing prerequisites are added for you.

This is the core of [ros2_lingua](https://github.com/purahan/ros2_lingua). It is plain Python and doesn't need ROS, so it also works in a simulator, a notebook or with other middleware. It plans; running the plan is up to you (on ROS 2, the other ros2_lingua packages do that).

## Install

```bash
pip install "ros2-lingua-core[ollama]"
```

Pick the extra for your LLM: `ollama`, `openai`, `anthropic`, or `all`. Without one you get no LLM SDK, which is enough for the mock backend or a backend of your own. The `eval` extra is for the [grounding evaluation](https://github.com/purahan/ros2_lingua#evaluating-grounding). Needs Python 3.10 or newer.

## Example

With [Ollama](https://ollama.com/) running and `ollama pull granite4.1:8b` done:

```python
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
        name="stabilize_robot",
        description="Balances the robot.",
        ros_action="robot/stabilize",
        postconditions=["robot_is_stable"],
    )
)
registry.register(
    Capability(
        name="navigate_to_location",
        description="Moves the robot to a named location.",
        ros_action="robot/navigate",
        parameters=[
            CapabilityParameter(
                name="location_name",
                type="string",
                description="Where to go",
                enum=["table", "door"],
            )
        ],
        preconditions=["robot_is_stable"],
    )
)

engine = GroundingEngine(registry, OllamaBackend(model="granite4.1:8b"))
plan = engine.ground("go to the table")

if plan.feasible:
    for step in plan.steps:
        print(step.capability_name, step.parameters)
else:
    print("Not feasible:", plan.reason)
```

```
stabilize_robot {}
navigate_to_location {'location_name': 'table'}
```

The LLM only has to ask for `navigate_to_location`; `stabilize_robot` is added because navigation needs a stable robot. `ros_action` (or `ros_service`) is just a name here: outside ROS, use it to look up your own function.

## More

- [Documentation](https://purahan.github.io/ros2_lingua/)
- [Changelog](https://github.com/purahan/ros2_lingua/blob/main/CHANGELOG.md)
- [Issues](https://github.com/purahan/ros2_lingua/issues)

Apache License 2.0.
