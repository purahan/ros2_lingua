"""
ros2_lingua_mock/launch/demo.launch.py
----------------------------------------
Starts the complete ros2_lingua demo system with one command:

    ros2 launch ros2_lingua_mock demo.launch.py

Optional arguments:
    auto_execute : run plans as soon as they are grounded (default: True)
    llm_backend  : openai | anthropic | ollama (default: ollama)
    llm_model    : model name (default: the backend's own default)
    recovery     : retry/replan/fall back when a step fails (default: False)
    safe_fallback: capability to run before giving up, e.g. return_to_home

For OpenAI or Anthropic backends, export your API key first:
    export LINGUA_LLM_API_KEY=sk-...

Examples:
    # Local Ollama (no API key)
    ros2 launch ros2_lingua_mock demo.launch.py

    # OpenAI
    export LINGUA_LLM_API_KEY=sk-...
    ros2 launch ros2_lingua_mock demo.launch.py llm_backend:=openai

    # Smaller local model
    ros2 launch ros2_lingua_mock demo.launch.py llm_model:=granite4.1:3b
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():

    # --- Launch arguments ---
    robot_namespace_arg = DeclareLaunchArgument(
        "robot_namespace",
        default_value="",
        description="Namespace to apply to all nodes",
    )

    auto_execute_arg = DeclareLaunchArgument(
        "auto_execute",
        default_value="True",
        description="Run feasible plans as soon as they are grounded. Set False to "
        "review plans first and run them via lingua/execute (recommended on real robots).",
    )
    llm_backend_arg = DeclareLaunchArgument(
        "llm_backend",
        default_value="ollama",
        description="LLM backend to use: openai | anthropic | ollama",
    )
    llm_model_arg = DeclareLaunchArgument(
        "llm_model",
        default_value="",
        description="LLM model name. Empty uses the backend's default.",
    )
    dashboard_port_arg = DeclareLaunchArgument(
        "dashboard_port",
        default_value="8080",
        description="HTTP port for the dashboard server",
    )

    allow_demo_mode_arg = DeclareLaunchArgument(
        "allow_demo_mode",
        default_value="False",
        description="Simulate steps whose server is unavailable instead of failing them",
    )

    recovery_arg = DeclareLaunchArgument(
        "recovery",
        default_value="False",
        description="Retry, replan and fall back when a step fails (tune with recovery.* "
        "parameters on the dispatcher)",
    )

    safe_fallback_arg = DeclareLaunchArgument(
        "safe_fallback",
        default_value="",
        description="Capability to run before giving up on a failed plan, e.g. "
        "'return_to_home'. Used when recovery is on.",
    )

    dispatch_config_module_arg = DeclareLaunchArgument(
        "dispatch_config_module",
        default_value="",
        description="Python module with make_dispatch_config(node) and/or "
        "make_recovery_planner(node, grounding), e.g. 'my_robot.lingua_config'",
    )

    llm_backend = LaunchConfiguration("llm_backend")
    llm_model = LaunchConfiguration("llm_model")
    robot_namespace = LaunchConfiguration("robot_namespace")
    dashboard_port = LaunchConfiguration("dashboard_port")

    # --- Core nodes ---

    grounding_node = Node(
        package="ros2_lingua",
        executable="grounding_node",
        name="lingua_grounding_node",
        namespace=robot_namespace,
        parameters=[
            {
                "llm_backend": llm_backend,
                "llm_model": ParameterValue(llm_model, value_type=str),
                "auto_chain": True,
                "auto_execute": LaunchConfiguration("auto_execute"),
            }
        ],
        output="screen",
    )

    dispatcher_node = Node(
        package="ros2_lingua",
        executable="dispatcher_node",
        name="lingua_dispatcher_node",
        namespace=robot_namespace,
        parameters=[
            {
                "allow_demo_mode": LaunchConfiguration("allow_demo_mode"),
                "recovery.enabled": LaunchConfiguration("recovery"),
                "recovery.safe_fallback": ParameterValue(
                    LaunchConfiguration("safe_fallback"), value_type=str
                ),
                "dispatch_config_module": ParameterValue(
                    LaunchConfiguration("dispatch_config_module"), value_type=str
                ),
            }
        ],
        output="screen",
    )

    # --- Mock robot nodes ---
    # Delayed slightly to ensure grounding node is ready to receive registrations

    balance_node = TimerAction(
        period=1.5,
        actions=[
            Node(
                package="ros2_lingua_mock",
                executable="balance_node",
                name="mock_balance_node",
                namespace=robot_namespace,
                output="screen",
            )
        ],
    )

    navigation_node = TimerAction(
        period=2.0,
        actions=[
            Node(
                package="ros2_lingua_mock",
                executable="navigation_node",
                name="mock_navigation_node",
                namespace=robot_namespace,
                output="screen",
            )
        ],
    )

    manipulation_node = TimerAction(
        period=2.5,
        actions=[
            Node(
                package="ros2_lingua_mock",
                executable="manipulation_node",
                name="mock_manipulation_node",
                namespace=robot_namespace,
                output="screen",
            )
        ],
    )

    speech_node = TimerAction(
        period=3.0,
        actions=[
            Node(
                package="ros2_lingua_mock",
                executable="speech_node",
                name="mock_speech_node",
                namespace=robot_namespace,
                output="screen",
            )
        ],
    )

    # --- Monitor ---
    monitor_node = TimerAction(
        period=3.5,
        actions=[
            Node(
                package="ros2_lingua_mock",
                executable="robot_monitor",
                name="robot_monitor",
                namespace=robot_namespace,
                output="screen",
            )
        ],
    )

    # --- Dashboard ---
    dashboard_node = TimerAction(
        period=4.0,
        actions=[
            Node(
                package="ros2_lingua_mock",
                executable="dashboard_server",
                name="dashboard_server_node",
                namespace=robot_namespace,
                parameters=[{"port": dashboard_port}],
                output="screen",
            )
        ],
    )

    return LaunchDescription(
        [
            robot_namespace_arg,
            auto_execute_arg,
            llm_backend_arg,
            llm_model_arg,
            dashboard_port_arg,
            allow_demo_mode_arg,
            recovery_arg,
            safe_fallback_arg,
            dispatch_config_module_arg,
            LogInfo(msg="NOTE: For OpenAI/Anthropic, export LINGUA_LLM_API_KEY before launching."),
            LogInfo(msg="Starting ros2_lingua demo system..."),
            grounding_node,
            dispatcher_node,
            balance_node,
            navigation_node,
            manipulation_node,
            speech_node,
            monitor_node,
            dashboard_node,
            LogInfo(msg=["All nodes launched. Dashboard: http://localhost:", dashboard_port]),
        ]
    )
