// Copyright 2024 ros2_lingua contributors
// SPDX-License-Identifier: Apache-2.0
//
// ros2_lingua_cpp/lingua_action_server.hpp
// ------------------------------------------
// C++ equivalent of Python's LinguaActionServer: serves the generic
// ros2_lingua_interfaces/action/LinguaAction on "<node name>/lingua", so
// the dispatcher can run a C++ node's capabilities with no typed action
// or DispatchConfig.
//
// Handlers are std::function objects, one per capability, rather than a
// virtual method to override:
//   - the server is a member of the node, not another base class, so it
//     works next to LinguaMixin<NodeT> with any node type and needs no
//     multiple inheritance;
//   - the capabilities the server accepts are exactly the ones it has a
//     handler for, so a goal can never be accepted and then find nothing
//     to run it.
//
// Each goal runs on its own thread, not on the executor, so a long step
// doesn't block the node's other callbacks and a cancel request can arrive
// while it runs. A handler that sees is_cancel_requested() should return
// promptly; the goal then ends CANCELED, as in the Python class.
//
// Usage:
//   class MyNode : public lingua::LinguaMixin<rclcpp::Node> {
//   public:
//     MyNode() : LinguaMixin("my_node") {
//       lingua_server_ = std::make_unique<lingua::LinguaActionServer>(
//         this, lingua::LinguaActionServer::Handlers{
//           {"do_something", [this](const lingua::LinguaGoal & goal) {
//               return do_something(goal);
//             }},
//         });
//       lingua::Capability cap;
//       cap.name = "do_something";
//       cap.description = "Does something cool";
//       cap.ros_action = "my_node/lingua";   // <- this server
//       register_capability(cap);
//     }
//   private:
//     lingua::ActionResult do_something(const lingua::LinguaGoal & goal);
//     // Declared last, so it is destroyed (and its goals joined) first
//     std::unique_ptr<lingua::LinguaActionServer> lingua_server_;
//   };

#ifndef ROS2_LINGUA_CPP__LINGUA_ACTION_SERVER_HPP_
#define ROS2_LINGUA_CPP__LINGUA_ACTION_SERVER_HPP_

#include <atomic>
#include <exception>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"

#include "ros2_lingua_interfaces/action/lingua_action.hpp"
#include <nlohmann/json.hpp>

namespace lingua {

/// What a capability handler returns: the LinguaAction result.
///
/// The dispatcher applies state_set and state_clear to the symbolic state.
struct ActionResult
{
  bool success = false;
  std::string message;
  std::vector<std::string> state_set;
  std::vector<std::string> state_clear;
};

/// One LinguaAction goal, as a capability handler sees it.
class LinguaGoal
{
public:
  using LinguaAction = ros2_lingua_interfaces::action::LinguaAction;
  using GoalHandle = rclcpp_action::ServerGoalHandle<LinguaAction>;

  LinguaGoal(
    std::shared_ptr<GoalHandle> goal_handle,
    nlohmann::json parameters,
    const std::atomic<bool> & stopping)
  : goal_handle_(std::move(goal_handle)),
    parameters_(std::move(parameters)),
    stopping_(stopping)
  {}

  /// The capability the dispatcher is running.
  const std::string & capability_name() const
  {
    return goal_handle_->get_goal()->capability_name;
  }

  /// The step's parameters (a JSON object; {} when the goal sent none).
  const nlohmann::json & parameters() const {return parameters_;}

  /// True once the dispatcher has asked to cancel this goal (on plan
  /// cancellation or step timeout), or the server is being destroyed.
  /// Check it while working and return early when it is set.
  bool is_cancel_requested() const
  {
    return goal_handle_->is_canceling() || stopping_.load();
  }

  /// Publish progress feedback (progress is 0.0 to 1.0).
  void publish_feedback(const std::string & status, float progress = 0.0f) const
  {
    auto feedback = std::make_shared<LinguaAction::Feedback>();
    feedback->status = status;
    feedback->progress = progress;
    goal_handle_->publish_feedback(feedback);
  }

  /// The underlying rclcpp_action goal handle, for anything not covered above.
  std::shared_ptr<GoalHandle> goal_handle() const {return goal_handle_;}

private:
  std::shared_ptr<GoalHandle> goal_handle_;
  nlohmann::json parameters_;
  const std::atomic<bool> & stopping_;
};

/// Runs one capability. Throwing aborts the goal; it doesn't crash the node.
using CapabilityHandler = std::function<ActionResult(const LinguaGoal &)>;

/// Serves ros2_lingua_interfaces/action/LinguaAction on "<node name>/lingua".
///
/// Reference it in your Capability with ros_action = "<node name>/lingua".
class LinguaActionServer
{
public:
  using LinguaAction = ros2_lingua_interfaces::action::LinguaAction;
  using GoalHandle = rclcpp_action::ServerGoalHandle<LinguaAction>;
  using Handlers = std::map<std::string, CapabilityHandler>;

  /// Create the server on @p node with one handler per capability name.
  ///
  /// @p node can be `this` inside the node's constructor. The node must
  /// outlive the server, so hold the server as a member of the node.
  ///
  /// @throws std::invalid_argument if @p handlers is empty or holds an
  ///         empty std::function
  template<typename NodeT>
  LinguaActionServer(NodeT * node, Handlers handlers)
  : handlers_(std::move(handlers)),
    logger_(node->get_logger()),
    action_name_(std::string(node->get_name()) + "/lingua")
  {
    if (handlers_.empty()) {
      throw std::invalid_argument("LinguaActionServer needs at least one capability handler");
    }
    for (const auto & entry : handlers_) {
      if (!entry.second) {
        throw std::invalid_argument(
                "LinguaActionServer: the handler for '" + entry.first + "' is empty");
      }
    }

    server_ = rclcpp_action::create_server<LinguaAction>(
      node->get_node_base_interface(),
      node->get_node_clock_interface(),
      node->get_node_logging_interface(),
      node->get_node_waitables_interface(),
      action_name_,
      [this](const rclcpp_action::GoalUUID &, std::shared_ptr<const LinguaAction::Goal> goal) {
        return handle_goal(*goal);
      },
      [](const std::shared_ptr<GoalHandle>) {
        return rclcpp_action::CancelResponse::ACCEPT;
      },
      [this](const std::shared_ptr<GoalHandle> goal_handle) {
        start_worker(goal_handle);
      });

    std::string names;
    for (const auto & name : capability_names()) {
      names += (names.empty() ? "" : ", ") + name;
    }
    RCLCPP_INFO(
      logger_, "LinguaActionServer ready on '%s' for: [%s]",
      action_name_.c_str(), names.c_str());
  }

  /// Same as above, for a node held in a std::shared_ptr.
  template<typename NodeT>
  LinguaActionServer(const std::shared_ptr<NodeT> & node, Handlers handlers)
  : LinguaActionServer(node.get(), std::move(handlers))
  {}

  LinguaActionServer(const LinguaActionServer &) = delete;
  LinguaActionServer & operator=(const LinguaActionServer &) = delete;

  /// Tells running handlers to stop (is_cancel_requested() turns true) and
  /// waits for them to return.
  ~LinguaActionServer()
  {
    stopping_.store(true);
    std::list<Worker> workers;
    {
      std::lock_guard<std::mutex> lock(workers_mutex_);
      workers.swap(workers_);
    }
    for (auto & worker : workers) {
      if (worker.thread.joinable()) {
        worker.thread.join();
      }
    }
  }

  /// The action name relative to the node's namespace: "<node name>/lingua".
  const std::string & action_name() const {return action_name_;}

  /// The capabilities this server handles, sorted.
  std::vector<std::string> capability_names() const
  {
    std::vector<std::string> names;
    for (const auto & entry : handlers_) {
      names.push_back(entry.first);
    }
    return names;
  }

private:
  struct Worker
  {
    std::thread thread;
    std::shared_ptr<std::atomic<bool>> done;
  };

  rclcpp_action::GoalResponse handle_goal(const LinguaAction::Goal & goal)
  {
    if (handlers_.count(goal.capability_name) == 0) {
      RCLCPP_WARN(
        logger_, "LinguaActionServer: rejecting unknown capability '%s'",
        goal.capability_name.c_str());
      return rclcpp_action::GoalResponse::REJECT;
    }
    if (stopping_.load()) {
      return rclcpp_action::GoalResponse::REJECT;
    }
    return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
  }

  void start_worker(const std::shared_ptr<GoalHandle> & goal_handle)
  {
    std::lock_guard<std::mutex> lock(workers_mutex_);
    if (stopping_.load()) {
      // The destructor has already collected the threads to join
      auto result = std::make_shared<LinguaAction::Result>();
      result->message = "LinguaActionServer is shutting down";
      finish(goal_handle, result, &GoalHandle::abort);
      return;
    }

    // Join the threads of goals that have finished since the last one
    for (auto it = workers_.begin(); it != workers_.end(); ) {
      if (it->done->load()) {
        it->thread.join();
        it = workers_.erase(it);
      } else {
        ++it;
      }
    }

    auto done = std::make_shared<std::atomic<bool>>(false);
    workers_.push_back(
      Worker{
        std::thread(
          [this, goal_handle, done]() {
            execute(goal_handle);
            done->store(true);
          }),
        done});
  }

  void execute(const std::shared_ptr<GoalHandle> & goal_handle)
  {
    const auto goal = goal_handle->get_goal();
    const std::string & cap_name = goal->capability_name;
    auto result = std::make_shared<LinguaAction::Result>();

    nlohmann::json parameters = nlohmann::json::object();
    if (!goal->parameters_json.empty()) {
      try {
        parameters = nlohmann::json::parse(goal->parameters_json);
      } catch (const nlohmann::json::parse_error &) {
        RCLCPP_ERROR(
          logger_, "LinguaActionServer: invalid JSON params for '%s': %s",
          cap_name.c_str(), goal->parameters_json.c_str());
        result->message = "Invalid JSON parameters: " + goal->parameters_json;
        finish(goal_handle, result, &GoalHandle::abort);
        return;
      }
      if (!parameters.is_object()) {
        RCLCPP_ERROR(
          logger_, "LinguaActionServer: params for '%s' are not a JSON object: %s",
          cap_name.c_str(), goal->parameters_json.c_str());
        result->message = "Parameters must be a JSON object: " + goal->parameters_json;
        finish(goal_handle, result, &GoalHandle::abort);
        return;
      }
    }

    RCLCPP_INFO(
      logger_, "LinguaActionServer executing: %s %s",
      cap_name.c_str(), parameters.dump().c_str());

    ActionResult outcome;
    try {
      outcome = handlers_.at(cap_name)(LinguaGoal(goal_handle, parameters, stopping_));
    } catch (const std::exception & e) {
      RCLCPP_ERROR(
        logger_, "LinguaActionServer: exception in the handler for '%s': %s",
        cap_name.c_str(), e.what());
      result->message = e.what();
      finish(goal_handle, result, &GoalHandle::abort);
      return;
    } catch (...) {
      RCLCPP_ERROR(
        logger_, "LinguaActionServer: unknown exception in the handler for '%s'",
        cap_name.c_str());
      result->message = "Unknown exception in the handler for '" + cap_name + "'";
      finish(goal_handle, result, &GoalHandle::abort);
      return;
    }

    result->success = outcome.success;
    result->message = outcome.message;
    result->state_set = outcome.state_set;
    result->state_clear = outcome.state_clear;

    // A goal the dispatcher cancelled must end as CANCELED, not SUCCEEDED/ABORTED
    if (goal_handle->is_canceling()) {
      result->success = false;
      finish(goal_handle, result, &GoalHandle::canceled);
    } else if (outcome.success) {
      finish(goal_handle, result, &GoalHandle::succeed);
    } else {
      finish(goal_handle, result, &GoalHandle::abort);
    }
  }

  /// End the goal, logging (not throwing) if that is no longer possible,
  /// e.g. because rclcpp has shut down.
  void finish(
    const std::shared_ptr<GoalHandle> & goal_handle,
    const std::shared_ptr<LinguaAction::Result> & result,
    void (GoalHandle::* terminal)(LinguaAction::Result::SharedPtr))
  {
    try {
      ((*goal_handle).*terminal)(result);
    } catch (const std::exception & e) {
      RCLCPP_WARN(
        logger_, "LinguaActionServer: could not report the result of '%s': %s",
        goal_handle->get_goal()->capability_name.c_str(), e.what());
    }
  }

  const Handlers handlers_;
  rclcpp::Logger logger_;
  const std::string action_name_;
  std::atomic<bool> stopping_{false};
  std::mutex workers_mutex_;
  std::list<Worker> workers_;
  // Declared last: destroyed first, which removes it from the node
  rclcpp_action::Server<LinguaAction>::SharedPtr server_;
};

}  // namespace lingua

#endif  // ROS2_LINGUA_CPP__LINGUA_ACTION_SERVER_HPP_
