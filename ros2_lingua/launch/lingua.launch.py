from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    # Launch Arguments
    robot_namespace_arg = DeclareLaunchArgument(
        "robot_namespace",
        default_value="",
        description="Namespace to apply to all lingua nodes (e.g. 'robot_1')",
    )

    auto_execute_arg = DeclareLaunchArgument(
        "auto_execute",
        default_value="True",
        description="Run feasible plans as soon as they are grounded. Set False to "
        "review plans first and run them via lingua/execute (recommended on real robots).",
    )

    llm_backend_arg = DeclareLaunchArgument(
        "llm_backend",
        default_value="openai",
        description="LLM backend to use: 'openai', 'anthropic', 'ollama', or 'mock'",
    )

    llm_model_arg = DeclareLaunchArgument(
        "llm_model",
        default_value="",
        description="LLM model override. Leave empty to use the selected backend's default.",
    )

    ollama_host_arg = DeclareLaunchArgument(
        "ollama_host",
        default_value="http://localhost:11434",
        description="URL for the Ollama server (if using ollama backend)",
    )

    auto_chain_arg = DeclareLaunchArgument(
        "auto_chain",
        default_value="True",
        description="Whether to automatically chain capabilities to satisfy preconditions",
    )

    cache_ttl_sec_arg = DeclareLaunchArgument(
        "cache_ttl_sec",
        default_value="0.0",
        description="Time to live (in seconds) for the plan cache. 0.0 disables caching.",
    )

    structured_output_arg = DeclareLaunchArgument(
        "structured_output",
        default_value="True",
        description="Ask the LLM for replies that follow the plan schema, where the backend "
        "supports it. Falls back to plain JSON replies if the provider rejects the schema.",
    )

    max_plan_steps_arg = DeclareLaunchArgument(
        "max_plan_steps",
        default_value="20",
        description="The most steps a plan may have, counting auto-chained ones. Longer plans "
        "are infeasible when grounded and rejected by the dispatcher. 0 means no limit.",
    )

    max_plan_duration_sec_arg = DeclareLaunchArgument(
        "max_plan_duration_sec",
        default_value="600.0",
        description="The longest a plan may run, in seconds. When it runs out the dispatcher "
        "cancels the running step, runs the safe fallback if one is set, and fails the plan. "
        "0 means no limit.",
    )

    allow_demo_mode_arg = DeclareLaunchArgument(
        "allow_demo_mode",
        default_value="False",
        description="Simulate steps whose server is unavailable instead of failing them. "
        "Never enable on a real robot.",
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

    # Nodes
    grounding_node = Node(
        package="ros2_lingua",
        executable="grounding_node",
        name="lingua_grounding_node",
        namespace=LaunchConfiguration("robot_namespace"),
        output="screen",
        parameters=[
            {
                "llm_backend": LaunchConfiguration("llm_backend"),
                "llm_model": ParameterValue(LaunchConfiguration("llm_model"), value_type=str),
                "ollama_host": LaunchConfiguration("ollama_host"),
                "auto_chain": LaunchConfiguration("auto_chain"),
                "cache_ttl_sec": LaunchConfiguration("cache_ttl_sec"),
                "structured_output": LaunchConfiguration("structured_output"),
                "max_plan_steps": ParameterValue(
                    LaunchConfiguration("max_plan_steps"), value_type=int
                ),
                "auto_execute": LaunchConfiguration("auto_execute"),
            }
        ],
    )

    dispatcher_node = Node(
        package="ros2_lingua",
        executable="dispatcher_node",
        name="lingua_dispatcher_node",
        namespace=LaunchConfiguration("robot_namespace"),
        output="screen",
        parameters=[
            {
                "allow_demo_mode": LaunchConfiguration("allow_demo_mode"),
                "max_plan_steps": ParameterValue(
                    LaunchConfiguration("max_plan_steps"), value_type=int
                ),
                "max_plan_duration_sec": ParameterValue(
                    LaunchConfiguration("max_plan_duration_sec"), value_type=float
                ),
                "recovery.enabled": LaunchConfiguration("recovery"),
                "recovery.safe_fallback": ParameterValue(
                    LaunchConfiguration("safe_fallback"), value_type=str
                ),
                "dispatch_config_module": ParameterValue(
                    LaunchConfiguration("dispatch_config_module"), value_type=str
                ),
            }
        ],
    )

    return LaunchDescription(
        [
            robot_namespace_arg,
            auto_execute_arg,
            llm_backend_arg,
            llm_model_arg,
            ollama_host_arg,
            auto_chain_arg,
            cache_ttl_sec_arg,
            structured_output_arg,
            max_plan_steps_arg,
            max_plan_duration_sec_arg,
            allow_demo_mode_arg,
            recovery_arg,
            safe_fallback_arg,
            dispatch_config_module_arg,
            grounding_node,
            dispatcher_node,
        ]
    )
