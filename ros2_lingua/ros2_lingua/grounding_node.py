"""
ros2_lingua.grounding_node
---------------------------
A ROS 2 Node that runs the GroundingEngine and exposes it as a service.

Other nodes register their capabilities with this node via the
/lingua/register_capability service. Users (or other nodes) send
natural language instructions via the /lingua/ground service, and
receive back a structured ActionPlan as JSON.

The node also publishes the current plan to /lingua/current_plan so
the dispatcher node can pick it up and execute it. Each published step
carries its capability's ros_action, ros_service and postconditions, so
the dispatcher does not depend on its capability cache being up to date.

/lingua/capabilities is published reliable + transient-local (the latest
list reaches subscribers that start later) on every registration and
every 5 seconds. /lingua/current_plan is deliberately NOT transient-local:
a dispatcher that starts late must not run an old plan.
"""

import json
import os
from contextlib import suppress

import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Empty, String

from ros2_lingua_core import (
    Capability,
    CapabilityRegistry,
    ErrorCode,
    GroundingEngine,
)
from ros2_lingua_core.backends import AnthropicBackend, OllamaBackend, OpenAIBackend
from ros2_lingua_interfaces.srv import (
    GroundInstruction,
    RegisterCapability,
    Replan,
    UpdateState,
)

# Latest capability list, kept for subscribers that start later
CAPABILITIES_QOS = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)


class GroundingNode(Node):
    """
    The central node of ros2_lingua.

    Responsibilities:
    - Maintain the CapabilityRegistry (receives registrations from other nodes)
    - Run the GroundingEngine when an instruction arrives
    - Publish the resulting ActionPlan for the DispatcherNode to execute
    - Track robot state updates from other nodes
    """

    def __init__(self, **kwargs):
        # kwargs go to rclpy.node.Node, e.g. parameter_overrides in tests
        super().__init__("lingua_grounding_node", **kwargs)

        # --- Parameters ---
        self.declare_parameter("llm_backend", "openai")  # openai | anthropic | ollama | mock
        self.declare_parameter("llm_model", "")
        self.declare_parameter("ollama_host", "http://localhost:11434")
        self.declare_parameter("auto_chain", True)
        self.declare_parameter("cache_ttl_sec", 0.0)
        # Ask the LLM for schema-constrained replies where the backend supports it
        # (falls back to plain JSON replies if the provider rejects the schema)
        self.declare_parameter("structured_output", True)
        # The most steps a plan may have, counting auto-chained ones; the LLM is
        # told the limit. Keep it equal to the dispatcher's. 0 means no limit.
        self.declare_parameter("max_plan_steps", 20)
        # Send feasible plans to the dispatcher straight away. When false, every
        # lingua/ground request is plan-only: plans run via lingua/execute.
        self.declare_parameter("auto_execute", True)
        # Fixed JSON reply for the mock backend (tests and demos); empty uses its default reply
        self.declare_parameter("mock_response", "")

        # --- Core objects ---
        self._registry = CapabilityRegistry()
        self._engine = self._build_engine()
        self._registry_callback_group = MutuallyExclusiveCallbackGroup()
        self._ground_callback_group = MutuallyExclusiveCallbackGroup()

        # --- Services ---
        self._register_srv = self.create_service(
            RegisterCapability,
            "lingua/register_capability",
            self._handle_register,
            callback_group=self._registry_callback_group,
        )
        self._ground_srv = self.create_service(
            GroundInstruction,
            "lingua/ground",
            self._handle_ground,
            callback_group=self._ground_callback_group,
        )
        # Recovery replanning for the dispatcher; shares the ground group so
        # grounding calls run one at a time
        self._replan_srv = self.create_service(
            Replan,
            "lingua/replan",
            self._handle_replan,
            callback_group=self._ground_callback_group,
        )
        self._state_srv = self.create_service(
            UpdateState,
            "lingua/update_state",
            self._handle_update_state,
            callback_group=self._registry_callback_group,
        )

        # --- Publishers ---
        self._plan_pub = self.create_publisher(String, "lingua/current_plan", 10)
        self._caps_pub = self.create_publisher(String, "lingua/capabilities", CAPABILITIES_QOS)

        # Publish capabilities periodically so new nodes can inspect them
        self._caps_timer = self.create_timer(5.0, self._publish_capabilities)

        # Re-registration trigger on startup
        self._reregister_pub = self.create_publisher(Empty, "lingua/request_reregister", 10)
        # Give nodes 2 seconds to initialize their subscribers before requesting
        self._startup_reregister_timer = self.create_timer(2.0, self._trigger_reregistration)

        self._auto_execute = self.get_parameter("auto_execute").value
        if self._auto_execute:
            self.get_logger().info(
                "auto_execute is on: feasible plans run as soon as they are grounded. "
                "On a real robot, consider auto_execute:=false to review plans first."
            )
        else:
            self.get_logger().info(
                "auto_execute is off: plans are returned, not run. "
                "Run one with the lingua/execute action."
            )

        self.get_logger().info("GroundingNode ready.")

    def _trigger_reregistration(self):
        """Trigger re-registration of capabilities and cancel the timer."""
        self.get_logger().info("Triggering capability re-registration for existing nodes.")
        self._reregister_pub.publish(Empty())
        self._startup_reregister_timer.cancel()

    def _build_engine(self) -> GroundingEngine:
        backend_name = self.get_parameter("llm_backend").value
        model = self.get_parameter("llm_model").value.strip()
        model_options = {"model": model} if model else {}
        auto_chain = self.get_parameter("auto_chain").value
        cache_ttl_sec = self.get_parameter("cache_ttl_sec").value
        structured_output = self.get_parameter("structured_output").value
        max_plan_steps = self.get_parameter("max_plan_steps").value

        # Read API key from environment — never expose via ROS 2 param server
        api_key = os.environ.get("LINGUA_LLM_API_KEY", "")
        if not api_key and backend_name in ("openai", "anthropic"):
            self.get_logger().warning(
                "LINGUA_LLM_API_KEY not set. "
                f"Backend '{backend_name}' requires an API key. "
                "Export it before launching: export LINGUA_LLM_API_KEY=sk-..."
            )

        if backend_name == "openai":
            backend = OpenAIBackend(api_key=api_key, **model_options)
        elif backend_name == "anthropic":
            backend = AnthropicBackend(api_key=api_key, **model_options)
        elif backend_name == "ollama":
            host = self.get_parameter("ollama_host").value
            backend = OllamaBackend(host=host, **model_options)
        elif backend_name == "mock":
            from ros2_lingua_core.backends import MockBackend

            backend = MockBackend(fixed_response=self.get_parameter("mock_response").value)
        else:
            raise ValueError(
                f"Unknown llm_backend '{backend_name}'. "
                "Choose from: openai, anthropic, ollama, mock"
            )

        return GroundingEngine(
            registry=self._registry,
            backend=backend,
            auto_chain=auto_chain,
            cache_ttl_sec=cache_ttl_sec,
            structured_output=structured_output,
            max_plan_steps=max_plan_steps,
        )

    def _handle_register(self, request, response):
        """Handle a capability registration request."""
        try:
            cap_dict = json.loads(request.capability_json)
            capability = Capability.from_dict(cap_dict)
            self._registry.update(capability)
            self.get_logger().info(f"Registered capability: '{capability.name}'")
            response.success = True
            response.message = f"Capability '{capability.name}' registered."
            self._publish_capabilities()
        except Exception as e:
            self.get_logger().error(f"Failed to register capability: {e}")
            response.success = False
            response.message = str(e)
        return response

    def _handle_ground(self, request, response):
        """Ground a natural language instruction into an ActionPlan."""
        instruction = request.instruction
        # An empty list means no filter (an empty filter would hide every tagged capability)
        tag_filter = list(request.tag_filter) or None
        filter_note = f" (tag_filter={tag_filter})" if tag_filter else ""
        self.get_logger().info(f"Grounding instruction: '{instruction}'{filter_note}")

        try:
            plan = self._engine.ground(instruction, tag_filter=tag_filter)
            response.plan_id = plan.plan_id

            if not plan.feasible:
                response.success = False
                response.plan_json = plan.to_json()
                response.message = plan.reason
                response.error_code = plan.error_code or ""
                self.get_logger().warning(f"Instruction not feasible: {plan.reason}")
                return response

            executable = self._executable_plan(plan)
            self.get_logger().info(f"Plan {plan.plan_id} generated: {len(plan.steps)} step(s).")

            if request.plan_only or not self._auto_execute:
                # It may run much later (after a person approves it), when this
                # snapshot could be stale. Without one, the dispatcher only
                # tracks the changes the plan itself makes, which is what
                # recovery sends to the registry as a diff anyway.
                del executable["state"]
                response.plan_json = json.dumps(executable, indent=2)
                response.success = True
                response.dispatched = False
                why = "plan_only was requested" if request.plan_only else "auto_execute is off"
                response.message = (
                    f"Plan ready, not executed ({why}). Run it with the lingua/execute action."
                )
                return response

            plan_json = json.dumps(executable, indent=2)
            response.plan_json = plan_json

            # Reliable delivery only reaches dispatchers that are already
            # subscribed, so say so instead of reporting a plan nobody runs.
            if self._plan_pub.get_subscription_count() == 0:
                response.success = False
                response.message = (
                    "Plan is feasible but was not executed: no dispatcher is "
                    "subscribed to lingua/current_plan."
                )
                self.get_logger().warning(response.message)
                return response

            msg = String()
            msg.data = plan_json
            self._plan_pub.publish(msg)
            response.success = True
            response.dispatched = True
            response.message = "OK"

        except Exception as e:
            self.get_logger().error(f"Grounding error: {e}")
            response.success = False
            response.plan_json = "{}"
            response.message = str(e)
            response.error_code = ErrorCode.INTERNAL_ERROR

        return response

    def _handle_replan(self, request, response):
        """
        Ground an instruction again from the dispatcher's view of the state.

        The state diff is applied to the registry first, so the backward
        chainer skips work that is already done. The plan is returned, never
        published: the caller is running the plan it replaces.
        """
        tag_filter = list(request.tag_filter) or None
        self.get_logger().info(
            f"Replanning '{request.instruction}' after '{request.failed_step}' failed"
        )
        try:
            self._registry.apply_state_changes(request.state_set, request.state_clear)
            plan = self._engine.ground(request.instruction, tag_filter=tag_filter)
            response.plan_id = plan.plan_id
            if plan.feasible:
                response.success = True
                response.plan_json = json.dumps(self._executable_plan(plan), indent=2)
                response.message = "OK"
                self.get_logger().info(f"Replan {plan.plan_id}: {len(plan.steps)} step(s).")
            else:
                response.success = False
                response.plan_json = plan.to_json()
                response.message = plan.reason
                response.error_code = plan.error_code or ""
                self.get_logger().warning(f"Replan not feasible: {plan.reason}")
        except Exception as e:
            self.get_logger().error(f"Replanning error: {e}")
            response.success = False
            response.plan_json = "{}"
            response.message = str(e)
            response.error_code = ErrorCode.INTERNAL_ERROR
        return response

    def _executable_plan(self, plan) -> dict:
        """
        The plan as the dispatcher runs it: a snapshot of the symbolic state, so
        the dispatcher's view of it starts from the real state, and each step's
        routing (ros_action, ros_service) and effects (postconditions and
        delete_conditions, filled in with the step's parameters).
        """
        published = plan.to_dict()
        published["state"] = sorted(self._registry.get_state())
        for step in published["steps"]:
            capability = self._registry.get(step["capability_name"])
            if capability is not None:
                step["ros_action"] = capability.ros_action
                step["ros_service"] = capability.ros_service
                # Filled in with this step's parameters: at({location_name}) -> at(table)
                post, deletes = CapabilityRegistry.effects(capability, step["parameters"])
                step["postconditions"] = post
                step["delete_conditions"] = deletes
        return published

    def _handle_update_state(self, request, response):
        """Update the robot's symbolic state."""
        try:
            state_data = json.loads(request.state_json)
            set_tokens = set(state_data.get("set", []))
            clear_tokens = set(state_data.get("clear", []))

            self._registry.apply_state_changes(set_tokens, clear_tokens)

            response.success = True
            response.message = f"State updated. Set: {set_tokens}, Cleared: {clear_tokens}"
        except Exception as e:
            response.success = False
            response.message = str(e)
        return response

    def _publish_capabilities(self):
        """Periodically broadcast all registered capabilities."""
        caps = [c.to_dict() for c in self._registry.get_all()]
        msg = String()
        msg.data = json.dumps(caps)
        self._caps_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = GroundingNode()
    executor = MultiThreadedExecutor(num_threads=2)
    try:
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        with suppress(Exception):
            rclpy.shutdown()


if __name__ == "__main__":
    main()
