// Copyright 2024 ros2_lingua contributors
// SPDX-License-Identifier: Apache-2.0
//
// lingua::LinguaActionServer (issue #96).
//
// A server node with one handler per behaviour (succeed, fail, throw, wait
// for cancellation) and a client node that sends LinguaAction goals the way
// the dispatcher does. The server node spins on a SingleThreadedExecutor,
// so a goal that is still running proves handlers run off the executor.
//
// Both nodes live in their own namespace so other tests running at the
// same time can't see them.

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "ros2_lingua_cpp/lingua_action_server.hpp"
#include "ros2_lingua_interfaces/action/lingua_action.hpp"
#include <nlohmann/json.hpp>

using namespace std::chrono_literals;
using LinguaAction = ros2_lingua_interfaces::action::LinguaAction;
using ClientGoalHandle = rclcpp_action::ClientGoalHandle<LinguaAction>;

namespace
{

const char * kNamespace = "/test_cpp_action_server";

/// Wait until predicate() is true or timeout expires.
template<typename Predicate>
bool wait_until(Predicate predicate, std::chrono::milliseconds timeout)
{
  auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (predicate()) {
      return true;
    }
    std::this_thread::sleep_for(10ms);
  }
  return predicate();
}

/// A robot node serving LinguaAction with handlers for each test case.
class ServerNode : public rclcpp::Node
{
public:
  ServerNode()
  : rclcpp::Node("cpp_lingua_server", kNamespace)
  {
    server_ = std::make_unique<lingua::LinguaActionServer>(
      this, lingua::LinguaActionServer::Handlers{
        {"echo", [this](const lingua::LinguaGoal & goal) {
            calls++;
            return lingua::ActionResult{
              true, goal.parameters().dump(), {"echoed"}, {"not_echoed"}};
          }},
        // rclcpp_action drops feedback that arrives before the client has
        // processed the goal response, so one message right away can be
        // lost. Keep publishing until the test has seen it.
        {"feedback", [this](const lingua::LinguaGoal & goal) {
            calls++;
            auto deadline = std::chrono::steady_clock::now() + 5s;
            while (!feedback_seen && std::chrono::steady_clock::now() < deadline) {
              goal.publish_feedback("working", 0.5f);
              std::this_thread::sleep_for(20ms);
            }
            return lingua::ActionResult{true, "done", {}, {}};
          }},
        {"fail", [this](const lingua::LinguaGoal &) {
            calls++;
            return lingua::ActionResult{false, "could not do it", {}, {"ready"}};
          }},
        {"throw", [this](const lingua::LinguaGoal &) -> lingua::ActionResult {
            calls++;
            throw std::runtime_error("handler blew up");
          }},
        {"throw_unknown", [this](const lingua::LinguaGoal &) -> lingua::ActionResult {
            calls++;
            throw 42;
          }},
        {"wait", [this](const lingua::LinguaGoal & goal) {
            calls++;
            waiting = true;
            while (!goal.is_cancel_requested()) {
              std::this_thread::sleep_for(10ms);
            }
            waiting = false;
            saw_cancel = true;
            return lingua::ActionResult{true, "stopped early", {"partial"}, {}};
          }},
      });
  }

  void destroy_server() {server_.reset();}

  std::atomic<int> calls{0};
  std::atomic<bool> waiting{false};
  std::atomic<bool> saw_cancel{false};
  std::atomic<bool> feedback_seen{false};

private:
  std::unique_ptr<lingua::LinguaActionServer> server_;
};

/// Sends goals the way the dispatcher does and waits for their outcome.
class ClientNode : public rclcpp::Node
{
public:
  ClientNode()
  : rclcpp::Node("cpp_lingua_client", kNamespace)
  {
    client_ = rclcpp_action::create_client<LinguaAction>(this, "cpp_lingua_server/lingua");
  }

  bool wait_for_server() {return client_->wait_for_action_server(5s);}

  /// Send a goal; nullptr if it was rejected or nothing answered.
  ClientGoalHandle::SharedPtr send(const std::string & capability, const std::string & params)
  {
    LinguaAction::Goal goal;
    goal.capability_name = capability;
    goal.parameters_json = params;

    rclcpp_action::Client<LinguaAction>::SendGoalOptions options;
    options.feedback_callback =
      [this](ClientGoalHandle::SharedPtr, const std::shared_ptr<const LinguaAction::Feedback> fb) {
        std::lock_guard<std::mutex> lock(mutex_);
        feedback_.push_back(fb->status);
      };
    auto future = client_->async_send_goal(goal, options);
    if (future.wait_for(5s) != std::future_status::ready) {
      return nullptr;
    }
    return future.get();
  }

  /// Wait for a goal's result.
  ClientGoalHandle::WrappedResult result(const ClientGoalHandle::SharedPtr & handle)
  {
    auto future = client_->async_get_result(handle);
    EXPECT_EQ(future.wait_for(5s), std::future_status::ready);
    return future.get();
  }

  void cancel(const ClientGoalHandle::SharedPtr & handle) {client_->async_cancel_goal(handle);}

  std::vector<std::string> feedback()
  {
    std::lock_guard<std::mutex> lock(mutex_);
    return feedback_;
  }

private:
  rclcpp_action::Client<LinguaAction>::SharedPtr client_;
  std::mutex mutex_;
  std::vector<std::string> feedback_;
};

class LinguaActionServerTest : public ::testing::Test
{
protected:
  static void SetUpTestSuite() {rclcpp::init(0, nullptr);}
  static void TearDownTestSuite() {rclcpp::shutdown();}

  void SetUp() override
  {
    server = std::make_shared<ServerNode>();
    client = std::make_shared<ClientNode>();
    // Single-threaded on purpose: a running handler must not block it
    server_executor.add_node(server);
    client_executor.add_node(client);
    server_thread = std::thread([this]() {server_executor.spin();});
    client_thread = std::thread([this]() {client_executor.spin();});
    ASSERT_TRUE(client->wait_for_server());
  }

  void TearDown() override
  {
    server_executor.cancel();
    client_executor.cancel();
    server_thread.join();
    client_thread.join();
    server_executor.remove_node(server);
    client_executor.remove_node(client);
    client.reset();
    server.reset();
  }

  std::shared_ptr<ServerNode> server;
  std::shared_ptr<ClientNode> client;
  rclcpp::executors::SingleThreadedExecutor server_executor;
  rclcpp::executors::SingleThreadedExecutor client_executor;
  std::thread server_thread;
  std::thread client_thread;
};

}  // namespace

TEST_F(LinguaActionServerTest, ServesOnNodeNameSlashLingua)
{
  auto node = std::make_shared<rclcpp::Node>("named_robot", kNamespace);
  lingua::LinguaActionServer named(
    node, {{"echo", [](const lingua::LinguaGoal &) {
        return lingua::ActionResult{true, "", {}, {}};
      }}});
  EXPECT_EQ(named.action_name(), "named_robot/lingua");
  EXPECT_EQ(named.capability_names(), std::vector<std::string>{"echo"});
}

TEST_F(LinguaActionServerTest, RejectsUnknownCapability)
{
  EXPECT_EQ(client->send("not_mine", "{}"), nullptr);
  EXPECT_EQ(server->calls, 0);
}

TEST_F(LinguaActionServerTest, SucceedsWithParametersAndState)
{
  auto handle = client->send("echo", R"({"location_name": "kitchen", "speed": 0.5})");
  ASSERT_NE(handle, nullptr);
  auto wrapped = client->result(handle);

  EXPECT_EQ(wrapped.code, rclcpp_action::ResultCode::SUCCEEDED);
  EXPECT_TRUE(wrapped.result->success);
  auto echoed = nlohmann::json::parse(wrapped.result->message);
  EXPECT_EQ(echoed["location_name"], "kitchen");
  EXPECT_DOUBLE_EQ(echoed["speed"].get<double>(), 0.5);
  EXPECT_EQ(wrapped.result->state_set, std::vector<std::string>{"echoed"});
  EXPECT_EQ(wrapped.result->state_clear, std::vector<std::string>{"not_echoed"});
}

TEST_F(LinguaActionServerTest, PublishesFeedback)
{
  auto handle = client->send("feedback", "{}");
  ASSERT_NE(handle, nullptr);
  EXPECT_TRUE(wait_until([&]() {return !client->feedback().empty();}, 3000ms));
  server->feedback_seen = true;
  auto wrapped = client->result(handle);
  EXPECT_EQ(wrapped.code, rclcpp_action::ResultCode::SUCCEEDED);
  for (const auto & status : client->feedback()) {
    EXPECT_EQ(status, "working");
  }
}

TEST_F(LinguaActionServerTest, EmptyParametersJsonIsAnEmptyObject)
{
  auto handle = client->send("echo", "");
  ASSERT_NE(handle, nullptr);
  auto wrapped = client->result(handle);
  EXPECT_EQ(wrapped.code, rclcpp_action::ResultCode::SUCCEEDED);
  EXPECT_EQ(wrapped.result->message, "{}");
}

TEST_F(LinguaActionServerTest, FailureAbortsWithTheHandlersResult)
{
  auto handle = client->send("fail", "{}");
  ASSERT_NE(handle, nullptr);
  auto wrapped = client->result(handle);
  EXPECT_EQ(wrapped.code, rclcpp_action::ResultCode::ABORTED);
  EXPECT_FALSE(wrapped.result->success);
  EXPECT_EQ(wrapped.result->message, "could not do it");
  EXPECT_EQ(wrapped.result->state_clear, std::vector<std::string>{"ready"});
}

TEST_F(LinguaActionServerTest, MalformedJsonAbortsWithoutCallingTheHandler)
{
  auto handle = client->send("echo", "{not json");
  ASSERT_NE(handle, nullptr);
  auto wrapped = client->result(handle);
  EXPECT_EQ(wrapped.code, rclcpp_action::ResultCode::ABORTED);
  EXPECT_FALSE(wrapped.result->success);
  EXPECT_EQ(wrapped.result->message, "Invalid JSON parameters: {not json");
  EXPECT_EQ(server->calls, 0);
}

TEST_F(LinguaActionServerTest, NonObjectJsonAbortsWithoutCallingTheHandler)
{
  auto handle = client->send("echo", "[1, 2]");
  ASSERT_NE(handle, nullptr);
  auto wrapped = client->result(handle);
  EXPECT_EQ(wrapped.code, rclcpp_action::ResultCode::ABORTED);
  EXPECT_EQ(wrapped.result->message, "Parameters must be a JSON object: [1, 2]");
  EXPECT_EQ(server->calls, 0);
}

TEST_F(LinguaActionServerTest, HandlerExceptionAbortsAndTheNodeKeepsServing)
{
  auto handle = client->send("throw", "{}");
  ASSERT_NE(handle, nullptr);
  auto wrapped = client->result(handle);
  EXPECT_EQ(wrapped.code, rclcpp_action::ResultCode::ABORTED);
  EXPECT_FALSE(wrapped.result->success);
  EXPECT_EQ(wrapped.result->message, "handler blew up");

  handle = client->send("throw_unknown", "{}");
  ASSERT_NE(handle, nullptr);
  wrapped = client->result(handle);
  EXPECT_EQ(wrapped.code, rclcpp_action::ResultCode::ABORTED);
  EXPECT_EQ(wrapped.result->message, "Unknown exception in the handler for 'throw_unknown'");

  handle = client->send("echo", "{}");
  ASSERT_NE(handle, nullptr);
  EXPECT_EQ(client->result(handle).code, rclcpp_action::ResultCode::SUCCEEDED);
}

TEST_F(LinguaActionServerTest, CancelMidStepEndsCanceledAndDoesNotBlockTheExecutor)
{
  auto waiting = client->send("wait", "{}");
  ASSERT_NE(waiting, nullptr);
  ASSERT_TRUE(wait_until([&]() {return server->waiting.load();}, 2000ms));

  // The handler is still running, yet the single-threaded executor serves another goal
  auto other = client->send("echo", "{}");
  ASSERT_NE(other, nullptr);
  EXPECT_EQ(client->result(other).code, rclcpp_action::ResultCode::SUCCEEDED);
  EXPECT_TRUE(server->waiting);

  client->cancel(waiting);
  auto wrapped = client->result(waiting);
  EXPECT_TRUE(server->saw_cancel);
  EXPECT_EQ(wrapped.code, rclcpp_action::ResultCode::CANCELED);
  EXPECT_FALSE(wrapped.result->success);
  EXPECT_EQ(wrapped.result->message, "stopped early");
  EXPECT_EQ(wrapped.result->state_set, std::vector<std::string>{"partial"});
}

TEST_F(LinguaActionServerTest, DestroyingTheServerStopsRunningHandlers)
{
  auto waiting = client->send("wait", "{}");
  ASSERT_NE(waiting, nullptr);
  ASSERT_TRUE(wait_until([&]() {return server->waiting.load();}, 2000ms));

  // Returns only once the handler has seen the stop request and returned
  server->destroy_server();
  EXPECT_TRUE(server->saw_cancel);
  EXPECT_FALSE(server->waiting);
}

TEST(LinguaActionServerConstruction, RejectsMissingHandlers)
{
  rclcpp::init(0, nullptr);
  auto node = std::make_shared<rclcpp::Node>("bad_server", kNamespace);
  EXPECT_THROW(lingua::LinguaActionServer(node, {}), std::invalid_argument);
  EXPECT_THROW(
    lingua::LinguaActionServer(node, {{"empty", lingua::CapabilityHandler{}}}),
    std::invalid_argument);
  node.reset();
  rclcpp::shutdown();
}
