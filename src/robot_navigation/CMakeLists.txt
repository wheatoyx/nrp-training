
cmake_minimum_required(VERSION 3.8)
project(robot_navigation)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)

# Include directories
include_directories(include)

# RL navigation executable
add_executable(rl_navigation_node
    src/ros/main.cpp
    src/navigation/rl_navigation_node.cpp
    src/neural_network/native_inference.cpp
)

ament_target_dependencies(rl_navigation_node
    rclcpp
    sensor_msgs
    geometry_msgs
    nav_msgs
)

# Install executable
install(TARGETS
    rl_navigation_node
    DESTINATION lib/${PROJECT_NAME}
)

# Install headers
install(DIRECTORY include/
    DESTINATION include
)

# Testing and linting
if(BUILD_TESTING)
    find_package(ament_lint_auto REQUIRED)

    set(ament_cmake_copyright_FOUND TRUE)
    set(ament_cmake_cpplint_FOUND TRUE)

    ament_lint_auto_find_test_dependencies()
endif()

ament_package()

