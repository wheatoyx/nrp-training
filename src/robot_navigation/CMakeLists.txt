
cmake_minimum_required(VERSION 3.8)
project(robot_navigation)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)

include_directories(include)

# RL navigation
add_executable(rl_navigation_node
    src/ros/main.cpp
    src/navigation/rl_navigation_node.cpp
    src/neural_network/native_inference.cpp
)

ament_target_dependencies(rl_navigation_node
    rclcpp sensor_msgs geometry_msgs nav_msgs
)

# Topological navigation
add_executable(topological_navigation_node
    src/core/current_state.cpp
    src/ros/topological_main.cpp
    src/navigation/topological_navigation_node.cpp
    src/navigation/topological_navigation_manager.cpp
    src/perception/scan_processor.cpp
    src/perception/place_detector.cpp
    src/mapping/topological_graph.cpp
    src/mapping/graph_updater.cpp
    src/planning/graph_planner.cpp
    src/localisation/disjoint_set.cpp
    src/localisation/loop_recogniser.cpp
    src/localisation/odometry_corrector.cpp
)

ament_target_dependencies(topological_navigation_node
    rclcpp sensor_msgs geometry_msgs nav_msgs
)

install(TARGETS
    rl_navigation_node
    topological_navigation_node
    DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/
    DESTINATION include
)

if(BUILD_TESTING)
    find_package(ament_lint_auto REQUIRED)
    set(ament_cmake_copyright_FOUND TRUE)
    set(ament_cmake_cpplint_FOUND TRUE)
    ament_lint_auto_find_test_dependencies()
endif()

ament_package()
