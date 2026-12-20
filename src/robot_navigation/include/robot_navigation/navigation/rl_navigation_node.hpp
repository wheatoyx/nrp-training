#pragma once

#include "robot_navigation/neural_network/native_inference.hpp"

#include <rclcpp/rclcpp.hpp>
#include <rclcpp/create_timer.hpp>

#include <sensor_msgs/msg/laser_scan.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>

namespace robot_navigation
{

class RLNavigationNode : public rclcpp::Node
{
public:
    RLNavigationNode();

private:
	rclcpp::Time last_scan_time_;
	rclcpp::Time last_odom_time_;

    // Sensor callbacks
    void scanCallback(
        const sensor_msgs::msg::LaserScan::SharedPtr msg);

    void odomCallback(
        const nav_msgs::msg::Odometry::SharedPtr msg);

    // Control loop
    void controlLoop();

    // Neural network
    NeuralNetwork::State buildObservation();

    void publishCommand(
        const NeuralNetwork::Action& action);
        
    void goalCallback(
        const geometry_msgs::msg::PoseStamped::SharedPtr msg);

    // Neural network instance
    NativeInference network_;

    // ROS subscribers
    rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr
        scan_sub_;

    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr
        odom_sub_;

    // ROS publisher
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr
        cmd_pub_;

    // Control timer
    rclcpp::TimerBase::SharedPtr control_timer_;

    // Latest sensor data
    sensor_msgs::msg::LaserScan::SharedPtr latest_scan_;

    nav_msgs::msg::Odometry::SharedPtr latest_odom_;

    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr goal_sub_;
    geometry_msgs::msg::PoseStamped::SharedPtr latest_goal_;

};

} // namespace robot_navigation

