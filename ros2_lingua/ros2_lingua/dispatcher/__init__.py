"""
ros2_lingua.dispatcher
----------------------
The parts of DispatcherNode (ros2_lingua.dispatcher_node) that don't need
a running node, split out so they can be tested on their own (issue #106):

  plan_check  Parsing plans and checking their steps against the registry.
  config      Loading dispatch_config_module and building the RecoveryPlanner
              from the recovery.* parameters.
  plan_queue  Which plan runs next, preemption, cancellation and the time
              budget (threading only).

DispatcherNode is still the entry point and the only public API.
"""
