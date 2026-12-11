cmake_minimum_required(VERSION 3.8)
project(ros2_lingua_cpp)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(std_msgs REQUIRED)
find_package(ros2_lingua_interfaces REQUIRED)
find_package(nlohmann_json REQUIRED)

add_library(${PROJECT_NAME} INTERFACE)
target_include_directories(${PROJECT_NAME} INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(${PROJECT_NAME} INTERFACE
  nlohmann_json::nlohmann_json
)
ament_target_dependencies(${PROJECT_NAME} INTERFACE
  rclcpp
  rclcpp_action
  std_msgs
  ros2_lingua_interfaces
)

install(
  DIRECTORY include/
  DESTINATION include
)

ament_export_include_directories(include)
ament_export_dependencies(
  rclcpp
  rclcpp_action
  std_msgs
  ros2_lingua_interfaces
  nlohmann_json
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)

  ament_add_gtest(test_capability test/test_capability.cpp)
  target_include_directories(test_capability PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  )
  target_link_libraries(test_capability
    nlohmann_json::nlohmann_json
  )
  ament_target_dependencies(test_capability
    rclcpp
    std_msgs
    ros2_lingua_interfaces
  )

  ament_add_gtest(test_reregistration test/test_reregistration.cpp TIMEOUT 60)
  target_include_directories(test_reregistration PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  )
  target_link_libraries(test_reregistration
    nlohmann_json::nlohmann_json
  )
  ament_target_dependencies(test_reregistration
    rclcpp
    std_msgs
    ros2_lingua_interfaces
  )

  ament_add_gtest(test_compilation test/test_compilation.cpp)
  target_include_directories(test_compilation PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  )
  target_link_libraries(test_compilation
    nlohmann_json::nlohmann_json
  )
  ament_target_dependencies(test_compilation
    rclcpp
    std_msgs
    ros2_lingua_interfaces
  )
  ament_add_gtest(test_lingua_action_server test/test_lingua_action_server.cpp TIMEOUT 60)
  target_include_directories(test_lingua_action_server PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  )
  target_link_libraries(test_lingua_action_server
    nlohmann_json::nlohmann_json
  )
  ament_target_dependencies(test_lingua_action_server
    rclcpp
    rclcpp_action
    ros2_lingua_interfaces
  )

  # End to end: the Python dispatcher runs steps on a C++ LinguaActionServer
  find_package(launch_testing_ament_cmake REQUIRED)
  add_executable(e2e_cpp_robot test/e2e_cpp_robot.cpp)
  target_include_directories(e2e_cpp_robot PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  )
  target_link_libraries(e2e_cpp_robot
    nlohmann_json::nlohmann_json
  )
  ament_target_dependencies(e2e_cpp_robot
    rclcpp
    rclcpp_action
    std_msgs
    ros2_lingua_interfaces
  )
  add_launch_test(test/test_dispatch_cpp.py
    TIMEOUT 120
    ARGS "robot_executable:=$<TARGET_FILE:e2e_cpp_robot>"
  )
endif()

ament_package()
