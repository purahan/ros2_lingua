"""
ros2_lingua_mock.cli
---------------------
A clean CLI tool for sending natural language instructions to the robot,
and for listing currently registered robot capabilities.

Usage:
    ros2 run ros2_lingua_mock cli ground "go to the table and pick up the bottle"
    ros2 run ros2_lingua_mock cli ground --tag navigation --tag speech "go to the door and say hi"
    ros2 run ros2_lingua_mock cli ground --yes "wave"
    ros2 run ros2_lingua_mock cli list-capabilities [--namespace NS] [--tag TAG]

Prints the resulting plan in a human-readable format, asks "Execute? [y/N]"
(skipped with --yes), then runs it through the lingua/execute action and
shows live execution status as the dispatcher works through the steps.
"""

import argparse
import contextlib
import json
import math
import sys
import time

import rclpy
import rclpy.utilities
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from ros2_lingua_interfaces.action import ExecutePlan
from ros2_lingua_interfaces.msg import ExecutionStatus
from ros2_lingua_interfaces.srv import GroundInstruction

# Matches the grounding node's publisher, so the latest list arrives at once
CAPABILITIES_QOS = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)

BANNER = """
╔══════════════════════════════════════════╗
║         ros2_lingua  —  CLI Tool         ║
╚══════════════════════════════════════════╝
"""

DEFAULT_GROUNDING_TIMEOUT = 30.0


def _positive_timeout(value: str) -> float:
    try:
        timeout = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("timeout must be a positive number of seconds") from error
    if not math.isfinite(timeout) or timeout <= 0:
        raise argparse.ArgumentTypeError("timeout must be a positive number of seconds")
    return timeout


class LinguaCLI(Node):
    def __init__(
        self,
        instruction: str,
        namespace: str = "",
        grounding_timeout: float = DEFAULT_GROUNDING_TIMEOUT,
        tag_filter: list[str] | None = None,
        assume_yes: bool = False,
        input_fn=input,
    ) -> None:
        super().__init__("lingua_cli")
        if not math.isfinite(grounding_timeout) or grounding_timeout <= 0:
            raise ValueError("grounding_timeout must be a positive number of seconds")
        self._instruction = instruction
        self._tag_filter = list(tag_filter or [])
        self._grounding_timeout = grounding_timeout
        self._assume_yes = assume_yes
        self._input = input_fn
        self._done = False
        # Only statuses for this plan are shown. The dispatcher can report
        # before the grounding response arrives, so earlier ones are held.
        self._plan_id = ""
        self._early_statuses: list[ExecutionStatus] = []

        namespace = namespace.strip("/")
        prefix = f"/{namespace}" if namespace else ""
        self._service_name = f"{prefix}/lingua/ground"

        self._client = self.create_client(GroundInstruction, self._service_name)
        self._execute_name = f"{prefix}/lingua/execute"
        self._execute_client = ActionClient(self, ExecutePlan, self._execute_name)
        self._status_sub = self.create_subscription(
            ExecutionStatus, f"{prefix}/lingua/execution_status", self._handle_status, 10
        )

    def run(self) -> None:
        print(BANNER)
        print(f'📢  Instruction: "{self._instruction}"')
        if self._tag_filter:
            print(f"🏷️   Tags:        {', '.join(self._tag_filter)}")
        print()

        if not self._client.wait_for_service(timeout_sec=5.0):
            print(f"❌  {self._service_name} service not found.")
            print("    Is the grounding node running?")
            print("    Try: ros2 launch ros2_lingua_mock demo.launch.py")
            return

        request = GroundInstruction.Request()
        request.instruction = self._instruction
        request.tag_filter = self._tag_filter
        # Show the plan first; it runs only once confirmed, via lingua/execute
        request.plan_only = True

        print("⏳  Sending to grounding engine...")
        future = self._client.call_async(request)

        rclpy.spin_until_future_complete(self, future, timeout_sec=self._grounding_timeout)

        if future.result() is None:
            print("❌  Grounding timed out. Is the LLM backend running?")
            return

        result = future.result()

        if not result.success:
            feasible = False
            with contextlib.suppress(json.JSONDecodeError, AttributeError):
                feasible = json.loads(result.plan_json).get("feasible", False) is True
            if feasible:
                print(f"\n❌  {result.message}\n")
            else:
                code = f" ({result.error_code})" if result.error_code else ""
                print(f"\n❌  Not feasible{code}: {result.message}\n")
            return

        try:
            plan = json.loads(result.plan_json)
        except json.JSONDecodeError:
            print(f"❌  Invalid plan returned: {result.plan_json}")
            return

        steps = plan.get("steps", [])
        print(f"✅  Plan generated — {len(steps)} step(s):\n")
        for i, step in enumerate(steps, 1):
            auto = "  ← auto-chained" if "Auto-inserted" in step.get("rationale", "") else ""
            params_str = ""
            if step.get("parameters"):
                params_str = "  " + str(step["parameters"])
            print(f"   {i}.  {step['capability_name']}{auto}")
            if params_str:
                print(f"       params: {step['parameters']}")
            if step.get("rationale") and "Auto-inserted" not in step["rationale"]:
                print(f"       reason: {step['rationale']}")

        print()
        if not self._confirm():
            print("🛑  Not executed.\n")
            return
        self._execute(result.plan_json, result.plan_id)

    def _confirm(self) -> bool:
        """Ask before the robot moves, unless --yes was given. Anything but y/yes is no."""
        if self._assume_yes:
            return True
        try:
            answer = self._input("❓  Execute? [y/N] ")
        except EOFError:  # no terminal to ask on
            answer = ""
        return answer.strip().lower() in ("y", "yes")

    def _execute(self, plan_json: str, plan_id: str) -> None:
        """Run the plan via lingua/execute and report progress until it ends."""
        if not self._execute_client.wait_for_server(timeout_sec=5.0):
            print(f"❌  {self._execute_name} action not found. Is the dispatcher running?")
            return

        print("\n🚀  Dispatching to robot...\n")
        self._follow_plan(plan_id)
        send_future = self._execute_client.send_goal_async(ExecutePlan.Goal(plan_json=plan_json))
        rclpy.spin_until_future_complete(self, send_future, timeout_sec=10.0)
        handle = send_future.result()
        if handle is None or not handle.accepted:
            print("❌  The dispatcher did not accept the plan.")
            return

        result_future = handle.get_result_async()
        while not result_future.done():
            rclpy.spin_once(self, timeout_sec=0.5)
            if not self._execute_client.server_is_ready():
                print("❌  Lost the dispatcher while the plan was running.")
                return

        # Let the last status messages arrive, so they print in order
        deadline = time.time() + 1.0
        while not self._done and time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
        if not self._done:
            outcome = result_future.result().result
            if outcome.success:
                print("\n✅  Execution complete.\n")
            else:
                print(f"\n❌  Execution failed: {outcome.message}\n")

    def _follow_plan(self, plan_id: str) -> None:
        """Show statuses for plan_id from now on, including any already received."""
        self._plan_id = plan_id
        early, self._early_statuses = self._early_statuses, []
        for msg in early:
            self._handle_status(msg)

    def _handle_status(self, msg: ExecutionStatus):
        if not self._plan_id:
            self._early_statuses.append(msg)
            return
        if msg.plan_id != self._plan_id:
            return  # another caller's plan
        status = msg.status
        step = msg.current_step
        step_info = f" (step {step})" if step else ""
        if msg.message and status in ("FAILED", "RECOVERY_FAILED", "CANCELLED"):
            step_info += f": {msg.message}"
        if status == "COMPLETED":
            print(f"\n✅  Execution complete{step_info}.\n")
            self._done = True
        elif status == "FAILED":
            print(f"\n❌  Execution failed{step_info}.\n")
            self._done = True
        elif status == "STEP_COMPLETE":
            print(f"   ✓  Step complete{step_info}")
        elif status == "STARTED":
            print(f"\n🚀  Execution started{step_info}\n")
        elif status == "STEP_STARTED":
            print(f"   ▶  Step started{step_info}")
        elif status == "STEP_RETRY":
            print(f"   ↻  Step retry{step_info}")
        elif status == "REPLANNING":
            print(f"\n🔄  Replanning{step_info}\n")
        elif status == "FALLBACK":
            print(f"\n🔄  Fallback{step_info}\n")
        elif status == "RECOVERY_FAILED":
            print(f"\n❌  Recovery failed{step_info}.\n")
            self._done = True
        elif status == "CANCELLED":
            print(f"\n⚠️  Execution cancelled{step_info}.\n")
            self._done = True


class CapabilitiesListener(Node):
    """
    Subscribes briefly to lingua/capabilities, caches the first message
    received, then lets the caller print/filter it.
    """

    def __init__(self, namespace: str = ""):
        super().__init__("lingua_cli_list_capabilities")
        prefix = f"/{namespace}" if namespace else ""
        self._capabilities = None
        self._sub = self.create_subscription(
            String, f"{prefix}/lingua/capabilities", self._handle, CAPABILITIES_QOS
        )

    def _handle(self, msg: String):
        try:
            self._capabilities = json.loads(msg.data)
        except json.JSONDecodeError as e:
            self.get_logger().error(f"Failed to parse capabilities: {e}")

    def wait_for_capabilities(self, timeout_sec: float = 5.0) -> bool:
        """Spin until a capabilities message arrives or the timeout expires."""
        deadline = time.time() + timeout_sec
        while time.time() < deadline and self._capabilities is None:
            rclpy.spin_once(self, timeout_sec=0.5)
        return self._capabilities is not None


def _print_capabilities(caps: list, tag: str = None) -> None:
    """Pretty-print a list of capability dicts, optionally filtered by tag."""
    if tag:
        caps = [c for c in caps if tag in c.get("tags", [])]

    if not caps:
        print("No capabilities found." + (f" (tag='{tag}')" if tag else ""))
        return

    print(f"📋  {len(caps)} capabilit{'y' if len(caps) == 1 else 'ies'} registered:\n")
    for c in caps:
        print(f"  • {c.get('name', '<unnamed>')}")
        if c.get("description"):
            print(f"      description: {c['description']}")
        if c.get("ros_action"):
            print(f"      ros_action:  {c['ros_action']}")
        if c.get("ros_service"):
            print(f"      ros_service: {c['ros_service']}")
        print()


def main() -> None:
    rclpy.init()

    remaining_args = rclpy.utilities.remove_ros_args(sys.argv)

    parser = argparse.ArgumentParser(
        description="Send a natural language instruction to the ros2_lingua "
        "grounding engine, or list registered capabilities."
    )
    subparsers = parser.add_subparsers(dest="command")

    ground_parser = subparsers.add_parser(
        "ground", help="Send a natural language instruction to the robot"
    )
    ground_parser.add_argument(
        "--namespace",
        default="",
        metavar="NS",
        help="Robot namespace to prefix service and topic names (e.g. robot_1)",
    )
    ground_parser.add_argument(
        "--grounding-timeout",
        type=_positive_timeout,
        default=DEFAULT_GROUNDING_TIMEOUT,
        metavar="SECONDS",
        help="Maximum time to wait for the grounding service (default: 30 seconds)",
    )
    ground_parser.add_argument(
        "--tag",
        action="append",
        default=[],
        metavar="TAG",
        help="Only offer the LLM capabilities with this tag (repeatable; "
        "untagged capabilities are always offered)",
    )
    ground_parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Execute the plan without asking for confirmation",
    )
    ground_parser.add_argument(
        "instruction",
        nargs="+",
        help="Natural language instruction to send to the robot",
    )

    list_parser = subparsers.add_parser(
        "list-capabilities", help="List currently registered robot capabilities"
    )
    list_parser.add_argument(
        "--namespace",
        default="",
        metavar="NS",
        help="Robot namespace to prefix topic names (e.g. robot_1)",
    )
    list_parser.add_argument(
        "--tag",
        default=None,
        metavar="TAG",
        help="Only show capabilities that include this tag",
    )

    args = parser.parse_args(remaining_args[1:])

    if args.command == "list-capabilities":
        node = CapabilitiesListener(namespace=args.namespace)
        try:
            found = node.wait_for_capabilities(timeout_sec=5.0)
            if not found:
                print("❌  No capabilities received within 5s.")
                print("    Is the DispatcherNode running and broadcasting?")
            else:
                _print_capabilities(node._capabilities, tag=args.tag)
        finally:
            node.destroy_node()
            rclpy.try_shutdown()  # SIGINT may already have shut the context down
        return

    if args.command != "ground" or not args.instruction:
        print(
            "Usage: cli ground [--tag TAG] [--yes] <instruction>  |  cli list-capabilities [--tag TAG]"
        )
        rclpy.try_shutdown()  # SIGINT may already have shut the context down
        return

    instruction = " ".join(args.instruction)

    cli = LinguaCLI(
        instruction,
        namespace=args.namespace,
        grounding_timeout=args.grounding_timeout,
        tag_filter=args.tag,
        assume_yes=args.yes,
    )
    try:
        cli.run()
    except KeyboardInterrupt:
        pass
    finally:
        cli.destroy_node()
        rclpy.try_shutdown()  # SIGINT may already have shut the context down


if __name__ == "__main__":
    main()
