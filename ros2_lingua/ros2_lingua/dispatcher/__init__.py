"""
ros2_lingua.dispatcher
----------------------
DispatcherNode (ros2_lingua.dispatcher_node), split into parts that can be
read and tested on their own (issue #106):

  plan_check  Parsing plans and checking their steps against the registry.
  config      Loading dispatch_config_module and building the RecoveryPlanner
              from the recovery.* parameters.
  plan_queue  Which plan runs next, preemption, cancellation and the time
              budget (threading only).
  plan_runner PlanRunnerMixin: running a whole plan on the worker thread,
              recovery (retry, replan, safe fallback) and how a plan ends.
  robot_calls RobotCallsMixin: running one step on the robot through
              LinguaAction / LinguaService, a DispatchConfig mapping or the
              Level 3 override points, with timeouts and cancellation.

DispatcherNode is still the entry point and the only public API.
"""
