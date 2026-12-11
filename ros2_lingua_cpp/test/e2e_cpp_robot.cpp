// Copyright 2024 ros2_lingua contributors
// SPDX-License-Identifier: Apache-2.0
//
// The C++ robot for test_dispatch_cpp.py: registers its capabilities with
// LinguaMixin and runs them with LinguaActionServer. It publishes what each
// handler did on e2e_cpp/events, so the test can see it.
//
//   cpp_fetch(object_name) -> "fetch:<object_name>", sets cpp_holding
//   cpp_fail               -> fails with "gripper jammed"
//   cpp_hold               -> "hold:started", then runs until the dispatcher
//                             cancels it -> "hold:cancelled"

#include <chrono>
#include <memory>
#include <string>
#include <thread>

#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/string.hpp"
#include "ros2_lingua_cpp/lingua_action_server.hpp"
#include "ros2_lingua_cpp/lingua_mixin.hpp"

using namespace std::chrono_literals;

class E2ECppRobot : public lingua::LinguaMixin<rclcpp::Node>
{
public:
  E2ECppRobot()
  : LinguaMixin("e2e_cpp_robot")
  {
    events_ = create_publisher<std_msgs::msg::String>("e2e_cpp/events", 10);

    // Serve before registering, so a plan can never reach a capability
    // whose server isn't up yet
    lingua_server_ = std::make_unique<lingua::LinguaActionServer>(
      this, lingua::LinguaActionServer::Handlers{
        {"cpp_fetch", [this](const lingua::LinguaGoal & goal) {return fetch(goal);}},
        {"cpp_fail", [](const lingua::LinguaGoal &) {
            return lingua::ActionResult{false, "gripper jammed", {}, {}};
          }},
        {"cpp_hold", [this](const lingua::LinguaGoal & goal) {return hold(goal);}},
      });

    lingua::CapabilityParameter object_name;
    object_name.name = "object_name";
    object_name.type = "string";
    object_name.description = "Object to fetch";

    lingua::Capability fetch_cap;
    fetch_cap.name = "cpp_fetch";
    fetch_cap.description = "Fetches a named object";
    fetch_cap.ros_action = lingua_server_->action_name();
    fetch_cap.parameters.push_back(object_name);
    fetch_cap.postconditions = {"cpp_holding"};
    fetch_cap.tags = {"test"};
    register_capability(fetch_cap);

    lingua::Capability fail_cap;
    fail_cap.name = "cpp_fail";
    fail_cap.description = "Always fails";
    fail_cap.ros_action = lingua_server_->action_name();
    fail_cap.tags = {"test"};
    register_capability(fail_cap);

    lingua::Capability hold_cap;
    hold_cap.name = "cpp_hold";
    hold_cap.description = "Runs until cancelled";
    hold_cap.ros_action = lingua_server_->action_name();
    hold_cap.tags = {"test"};
    register_capability(hold_cap);
  }

private:
  lingua::ActionResult fetch(const lingua::LinguaGoal & goal)
  {
    auto name = goal.parameters().value("object_name", std::string("nothing"));
    goal.publish_feedback("fetching " + name, 0.5f);
    publish("fetch:" + name);
    return {true, "fetched " + name, {"cpp_holding"}, {}};
  }

  lingua::ActionResult hold(const lingua::LinguaGoal & goal)
  {
    publish("hold:started");
    auto deadline = std::chrono::steady_clock::now() + 30s;
    while (!goal.is_cancel_requested() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(20ms);
    }
    if (goal.is_cancel_requested()) {
      publish("hold:cancelled");
      return {false, "cancelled", {}, {}};
    }
    return {true, "held", {}, {}};
  }

  void publish(const std::string & event)
  {
    std_msgs::msg::String msg;
    msg.data = event;
    events_->publish(msg);
  }

  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr events_;
  // Declared last, so it is destroyed (and its goals joined) first
  std::unique_ptr<lingua::LinguaActionServer> lingua_server_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<E2ECppRobot>());
  rclcpp::shutdown();
  return 0;
}
