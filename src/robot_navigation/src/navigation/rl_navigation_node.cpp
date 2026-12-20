#include "robot_navigation/navigation/rl_navigation_node.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <functional>
#include <chrono>
#include <array>
#include <cstddef>

namespace
{
    constexpr std::size_t N_SECTORS = 16;
    constexpr float MAX_LIDAR_RANGE = 3.0f;

    std::array<float, N_SECTORS> processLidar(
        const sensor_msgs::msg::LaserScan& scan)
    {
        std::array<float, N_SECTORS> sectors;
        sectors.fill(1.0f);

        for (std::size_t i = 0; i < scan.ranges.size(); ++i)
        {
            const float angle =
                scan.angle_min + static_cast<float>(i) * scan.angle_increment;

            // Map angle from [-pi, pi) to sector [0, 15].
            float wrapped_angle = std::fmod(angle + static_cast<float>(M_PI),
                                            2.0f * static_cast<float>(M_PI));

            if (wrapped_angle < 0.0f)
                wrapped_angle += 2.0f * static_cast<float>(M_PI);

            const std::size_t sector = std::min(
                static_cast<std::size_t>(
                    wrapped_angle / (2.0f * static_cast<float>(M_PI)) * N_SECTORS),
                N_SECTORS - 1);

            float distance = scan.ranges[i];

            if (std::isnan(distance) || distance == INFINITY)
                distance = MAX_LIDAR_RANGE;
            else if (distance == -INFINITY)
                distance = 0.0f;

            distance = std::clamp(distance, 0.0f, MAX_LIDAR_RANGE);

            sectors[sector] = std::min(
                sectors[sector],
                distance / MAX_LIDAR_RANGE);
        }

        return sectors;
    }
}


namespace robot_navigation
{

constexpr float MAX_LINEAR_VELOCITY = 0.2f;
constexpr float MAX_ANGULAR_VELOCITY = 1.0f;
constexpr float MAX_GOAL_DISTANCE = 2.0f;
constexpr float GOAL_RADIUS = 0.06f;

RLNavigationNode::RLNavigationNode()
    : Node("rl_navigation_node")
{
    // Subscribers
    scan_sub_ = this->create_subscription<
        sensor_msgs::msg::LaserScan>(
        "/scan",
        10,
        std::bind(
            &RLNavigationNode::scanCallback,
            this,
            std::placeholders::_1));

    odom_sub_ = this->create_subscription<
        nav_msgs::msg::Odometry>(
        "/diff_drive_base_controller/odom",
        10,
        std::bind(
            &RLNavigationNode::odomCallback,
            this,
            std::placeholders::_1));

    // Publisher
    cmd_pub_ = this->create_publisher<
        geometry_msgs::msg::Twist>(
        "/diff_drive_base_controller/cmd_vel_unstamped",
        10);

    // Control loop: 10 Hz
    control_timer_ = rclcpp::create_timer(
        this,
        this->get_clock(),
        std::chrono::milliseconds(100),
        std::bind(&RLNavigationNode::controlLoop, this)
    );
    goal_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
		"/goal_pose", 10,
		std::bind(&RLNavigationNode::goalCallback, this, std::placeholders::_1));
}

void RLNavigationNode::scanCallback(
    const sensor_msgs::msg::LaserScan::SharedPtr msg)
{
    latest_scan_ = msg;
    last_scan_time_ = this->now();
}

void RLNavigationNode::odomCallback(
    const nav_msgs::msg::Odometry::SharedPtr msg)
{
    latest_odom_ = msg;
    last_odom_time_ = this->now();
}

void RLNavigationNode::goalCallback(
    const geometry_msgs::msg::PoseStamped::SharedPtr msg)
{
    latest_goal_ = msg;
}

NeuralNetwork::State RLNavigationNode::buildObservation()
{
    NeuralNetwork::State state{};

    // 1. Normalised robot velocities
    const float linear_velocity = latest_odom_->twist.twist.linear.x;
    const float angular_velocity = latest_odom_->twist.twist.angular.z;

    state[0] = std::clamp(
        linear_velocity / MAX_LINEAR_VELOCITY, -1.0f, 1.0f);

    state[1] = std::clamp(
        angular_velocity / MAX_ANGULAR_VELOCITY, -1.0f, 1.0f);

    // 2. Robot orientation (yaw) from odometry quaternion
    const auto& q = latest_odom_->pose.pose.orientation;

    const float yaw = std::atan2(
        2.0f * (q.w * q.z + q.x * q.y),
        1.0f - 2.0f * (q.y * q.y + q.z * q.z));

    // 3. Goal direction and distance
    const float robot_x = latest_odom_->pose.pose.position.x;
    const float robot_y = latest_odom_->pose.pose.position.y;

    const float goal_x = latest_goal_->pose.position.x;
    const float goal_y = latest_goal_->pose.position.y;

    const float dx = goal_x - robot_x;
    const float dy = goal_y - robot_y;

    const float goal_distance = std::sqrt(dx * dx + dy * dy);

    const float goal_angle = std::atan2(dy, dx);

    float goal_error = goal_angle - yaw;

    // Wrap angle into [-pi, pi]
    goal_error = std::atan2(
        std::sin(goal_error),
        std::cos(goal_error));

    state[2] = std::sin(goal_error);
    state[3] = std::cos(goal_error);

    state[4] = std::clamp(
        goal_distance / MAX_GOAL_DISTANCE, 0.0f, 1.0f);

    // 4. LiDAR sectors
    const auto lidar = processLidar(*latest_scan_);

    for (std::size_t i = 0; i < 16; ++i)
    {
        state[5 + i] = lidar[i];
    }

    return state;
}


void RLNavigationNode::publishCommand(
    const NeuralNetwork::Action& action)
{
    geometry_msgs::msg::Twist cmd;

    // Convert normalised network outputs into physical velocities
    const float linear = 0.5f * (action[0] + 1.0f)
                         * MAX_LINEAR_VELOCITY;

    const float angular = action[1] * MAX_ANGULAR_VELOCITY;

    cmd.linear.x = linear;
    cmd.angular.z = angular;

    cmd_pub_->publish(cmd);
}


void RLNavigationNode::controlLoop()
{
    // Wait until all required data is available
    if (!latest_scan_ || !latest_odom_ || !latest_goal_)
    {
        return;
    }
    
    const rclcpp::Time now = this->now();

	if ((now - last_scan_time_).seconds() > 0.5 ||
		(now - last_odom_time_).seconds() > 0.5)
	{
		geometry_msgs::msg::Twist stop_cmd;
		cmd_pub_->publish(stop_cmd);
		return;
	}
    
    const float robot_x = latest_odom_->pose.pose.position.x;
	const float robot_y = latest_odom_->pose.pose.position.y;

	const float goal_x = latest_goal_->pose.position.x;
	const float goal_y = latest_goal_->pose.position.y;

	const float dx = goal_x - robot_x;
	const float dy = goal_y - robot_y;

	const float distance = std::sqrt(dx * dx + dy * dy);

	if (distance <= GOAL_RADIUS)
	{
		geometry_msgs::msg::Twist stop_cmd;
		cmd_pub_->publish(stop_cmd);
		return;
	}

    // Build the 21-value observation
    const NeuralNetwork::State state = buildObservation();

    // Run neural network inference
    const NeuralNetwork::Action action = network_.predict(state);

    // Publish the resulting velocity command
    publishCommand(action);
}

} // namespace robot_navigation

