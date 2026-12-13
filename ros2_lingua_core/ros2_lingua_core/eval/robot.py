"""
The robot the evaluation cases are written for: the mock robot's capabilities
(ros2_lingua_mock), copied here so the evaluation runs without ROS.

Keep these in step with ros2_lingua_mock/ros2_lingua_mock/*_node.py. Routing
(ros_action / ros_service) is kept because the registry requires it; the
evaluation never calls the robot.
"""

from ..registry import CapabilityRegistry
from ..schema import Capability, CapabilityParameter

# navigation_node.LOCATION_WALK_TIMES
LOCATIONS = ["table", "door", "shelf", "charging_dock", "home", "kitchen", "window"]

# manipulation_node.OBJECT_PICK_TIMES
OBJECTS = ["bottle", "cup", "book", "box", "tool", "phone"]

# What the mock robot reports when it starts: not balanced, at no named
# location, arm free and an object in view (manipulation_node.lingua_current_state).
DEFAULT_STATE = ["arm_is_free", "object_in_view"]


def mock_robot_capabilities() -> list[Capability]:
    """The mock robot's capabilities, grouped by the node that registers them."""
    return [
        Capability(
            name="stabilize_robot",
            description=(
                "Activates the balance controller and stabilizes the robot. "
                "Must be called before any locomotion or manipulation."
            ),
            ros_action="mock_balance_node/lingua",
            parameters=[],
            preconditions=[],
            postconditions=["robot_is_balanced"],
            metadata={"estimated_duration_sec": 2.0},
            tags=["balance"],
        ),
        Capability(
            name="navigate_to_location",
            description=(
                "Moves the robot to a named location in the environment. "
                "The robot must be balanced before navigation can begin."
            ),
            ros_action="mock_navigation_node/lingua",
            parameters=[
                CapabilityParameter(
                    name="location_name",
                    type="string",
                    description="Name of the destination",
                    required=True,
                    enum=list(LOCATIONS),
                ),
                CapabilityParameter(
                    name="speed",
                    type="float",
                    description="Speed as a fraction of maximum",
                    required=False,
                    default=0.5,
                    minimum=0.1,
                    maximum=1.0,
                ),
            ],
            preconditions=["robot_is_balanced"],
            postconditions=["robot_at_location", "at({location_name})"],
            delete_conditions=["at({*})"],
            metadata={},
            tags=["locomotion", "navigation"],
        ),
        Capability(
            name="return_to_home",
            description="Returns the robot to its home/starting position.",
            ros_action="mock_navigation_node/lingua",
            parameters=[],
            preconditions=["robot_is_balanced"],
            postconditions=["robot_at_location", "at(home)"],
            delete_conditions=["at({*})"],
            metadata={},
            tags=["locomotion", "navigation"],
        ),
        Capability(
            name="pick_up_object",
            description=(
                "Picks up a named object using the robot's arm and gripper. "
                "The robot must be at the object's location before picking."
            ),
            ros_action="mock_manipulation_node/lingua",
            parameters=[
                CapabilityParameter(
                    name="object_name",
                    type="string",
                    description="Name of the object to pick up. Known objects: "
                    + ", ".join(OBJECTS),
                    required=True,
                ),
                CapabilityParameter(
                    name="arm",
                    type="string",
                    description="Which arm to use",
                    required=False,
                    default="auto",
                    enum=["left", "right", "auto"],
                ),
            ],
            preconditions=["robot_at_location", "object_in_view", "arm_is_free"],
            postconditions=["object_in_hand"],
            delete_conditions=["arm_is_free"],
            metadata={"max_payload_kg": 1.5},
            tags=["manipulation"],
        ),
        Capability(
            name="place_object",
            description=(
                "Places the currently held object on a named surface. "
                "The robot must be holding something and be at that surface."
            ),
            ros_action="mock_manipulation_node/lingua",
            parameters=[
                CapabilityParameter(
                    name="surface_name",
                    type="string",
                    description="Surface to place the object on",
                    required=True,
                    enum=["table", "shelf"],
                ),
            ],
            preconditions=["object_in_hand", "robot_at_location", "at({surface_name})"],
            postconditions=["object_placed", "arm_is_free"],
            delete_conditions=["object_in_hand"],
            metadata={},
            tags=["manipulation"],
        ),
        Capability(
            name="wave_hand",
            description="Waves at a person as a greeting gesture.",
            ros_action="mock_manipulation_node/lingua",
            parameters=[
                CapabilityParameter(
                    name="hand",
                    type="string",
                    description="Which hand to wave with",
                    required=False,
                    default="right",
                    enum=["left", "right"],
                ),
            ],
            preconditions=["robot_is_balanced", "arm_is_free"],
            postconditions=[],
            metadata={"social_gesture": True},
            tags=["manipulation", "social"],
        ),
        Capability(
            name="open_door",
            description="Opens a door.",
            ros_action="mock_manipulation_node/lingua",
            parameters=[
                CapabilityParameter(
                    name="door",
                    type="string",
                    description="Door to open.",
                    required=False,
                    default="nearest",
                ),
            ],
            preconditions=["arm_is_free"],
            postconditions=[],
            metadata={},
            tags=["manipulation"],
        ),
        Capability(
            name="say",
            description=(
                "Speaks a message aloud using the robot's text-to-speech system. "
                "Can be used to greet people, report status, or narrate actions."
            ),
            ros_service="mock_speech_node/lingua",
            parameters=[
                CapabilityParameter(
                    name="message",
                    type="string",
                    description="The message to speak aloud",
                    required=True,
                ),
            ],
            preconditions=[],
            postconditions=[],
            metadata={},
            tags=["speech", "social"],
        ),
    ]


def mock_robot_registry(state: list[str] | None = None) -> CapabilityRegistry:
    """A registry with the mock robot's capabilities and the given state (default DEFAULT_STATE)."""
    registry = CapabilityRegistry()
    for capability in mock_robot_capabilities():
        registry.register(capability)
    registry.update_state(set(DEFAULT_STATE if state is None else state))
    return registry
