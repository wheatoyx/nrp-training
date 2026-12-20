#pragma once

#include <rclcpp/rclcpp.hpp>

#include <sensor_msgs/msg/laser_scan.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>

#include "robot_navigation/core/types.hpp"

#include "robot_navigation/perception/scan_processor.hpp"
#include "robot_navigation/perception/place_detector.hpp"

#include "robot_navigation/mapping/topological_graph.hpp"
#include "robot_navigation/mapping/graph_builder.hpp"
#include "robot_navigation/mapping/graph_updater.hpp"

#include "robot_navigation/planning/graph_planner.hpp"

namespace robot_navigation
{

class TopologicalNavigationNode : public rclcpp::Node
{
public:
    TopologicalNavigationNode();

private:

    // ROS callbacks
    void scanCallback(
        const sensor_msgs::msg::LaserScan::SharedPtr msg
    );

    void odomCallback(
        const nav_msgs::msg::Odometry::SharedPtr msg
    );

    void goalCallback(
        const geometry_msgs::msg::PoseStamped::SharedPtr msg
    );

    // Main navigation logic
    void processLatestData();

    void planRoute();

    void publishNextWaypoint();

    void checkWaypointReached();

    // ROS message conversion
    LidarScan convertScan(
        const sensor_msgs::msg::LaserScan& msg
    ) const;

    Pose2D convertOdometry(
        const nav_msgs::msg::Odometry& msg
    ) const;


    // Algorithm components
    ScanProcessor scan_processor_;

    PlaceDetector place_detector_;

    TopologicalGraph graph_;

    GraphBuilder graph_builder_;

    GraphUpdater graph_updater_;

    GraphPlanner graph_planner_;


    // Current navigation state
    Pose2D current_pose_{};

    Pose2D goal_pose_{};

    PlannedPath current_path_{};

    std::size_t current_waypoint_index = 0;

    bool has_scan = false;

    bool has_odom = false;

    bool has_goal = false;


    // ROS subscriptions
    rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr
        scan_sub_;

    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr
        odom_sub_;

    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr
        goal_sub_;


    // ROS publisher
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr
        waypoint_pub_;


    // Timer
    rclcpp::TimerBase::SharedPtr navigation_timer_;
};

}
